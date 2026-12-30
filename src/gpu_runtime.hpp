#pragma once

#include "gpu_sizes.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gpu {

struct DeviceCaps {
    std::string name;
    uint32_t device_id, eu_count, threads_per_eu, xe_cores;
    size_t vram_bytes, max_alloc_bytes, local_mem_bytes, max_work_group_size;
    std::vector<size_t> subgroup_sizes;
};

struct MemoryBudget {
    size_t free_bytes, reserved_bytes, available_bytes;
    size_t allocated_bytes, peak_bytes;
};

namespace detail {

inline sycl::device select_a750() {
    for (const auto& dev : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            dev.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
            dev.has(sycl::aspect::ext_intel_device_id) &&
            dev.get_info<sycl::ext::intel::info::device::device_id>() == 0x56a1)
            return dev;
    }
    throw std::runtime_error("Intel Arc A750 (8086:56a1) unavailable via Level Zero. "
                             "Check the driver, render node permissions and ONEAPI_DEVICE_SELECTOR");
}

inline DeviceCaps query_caps(const sycl::device& dev) {
    namespace intel = sycl::ext::intel::info::device;
    namespace info = sycl::info::device;
    if (!dev.has(sycl::aspect::usm_device_allocations) || !dev.has(sycl::aspect::usm_host_allocations) ||
        !dev.has(sycl::aspect::queue_profiling) || !dev.has(sycl::aspect::atomic64) ||
        !dev.has(sycl::aspect::ext_intel_free_memory))
        throw std::runtime_error("A750 requires device and host USM, profiling, atomic64 and free memory queries");

    uint32_t eus = dev.get_info<intel::gpu_eu_count>();
    uint32_t threads = dev.get_info<intel::gpu_hw_threads_per_eu>();
    uint32_t per_core = dev.get_info<intel::eus_per_xe_core>();
    if (!eus || !threads || !per_core || eus % per_core)
        throw std::runtime_error("invalid A750 EU topology reported by Level Zero");

    auto widths = dev.get_info<info::sub_group_sizes>();
    for (size_t width : {8, 16, 32})
        if (std::find(widths.begin(), widths.end(), width) == widths.end())
            throw std::runtime_error("A750 requires SIMD8, SIMD16 and SIMD32 subgroups");
    return {dev.get_info<info::name>(), dev.get_info<intel::device_id>(), eus, threads, eus / per_core,
            dev.get_info<info::global_mem_size>(), dev.get_info<info::max_mem_alloc_size>(),
            dev.get_info<info::local_mem_size>(), dev.get_info<info::max_work_group_size>(),
            std::move(widths)};
}

inline size_t vram_limit() {
    const char* text = std::getenv("GPUCC_VRAM_BUDGET_MB");
    if (!text) return SIZE_MAX;
    const char* end = text + std::strlen(text);
    size_t mb = 0;
    auto result = std::from_chars(text, end, mb);
    if (result.ec != std::errc{} || result.ptr != end || mb > (SIZE_MAX >> 20))
        throw std::invalid_argument("GPUCC_VRAM_BUDGET_MB must be an integer number of MiB");
    return mb << 20;
}

struct Runtime {
    static constexpr size_t initial_staging_bytes = 4u << 20;

    const sycl::device device = select_a750();
    const sycl::context context{device};
    const DeviceCaps caps = query_caps(device);
    const size_t limit = vram_limit();
    std::mutex allocation_mutex, error_mutex, staging_mutex;
    std::unordered_map<void*, size_t> allocations; // device bytes, zero for host USM
    size_t allocated = 0, peak = 0;
    std::exception_ptr pending_error;
    sycl::queue default_queue{context, device, [this](sycl::exception_list errors) {
        for (const auto& error : errors) record_error(error);
    }, {sycl::property::queue::in_order{}}};
    std::unique_ptr<sycl::queue> profiling_queue;
    bool profiling = false;
    uint8_t* staging_ptr = nullptr;
    size_t staging_capacity = 0;
    size_t staging_offset = 0;

    sycl::queue& active_queue() {
        return profiling ? *profiling_queue : default_queue;
    }

    void reset_staging() {
        std::lock_guard<std::mutex> lock(staging_mutex);
        staging_offset = 0;
    }

    void set_profiling(bool enabled) {
        if (enabled == profiling) return;
        active_queue().wait_and_throw();
        reset_staging();
        check_errors();
        if (enabled && !profiling_queue) {
            profiling_queue = std::make_unique<sycl::queue>(
                context, device,
                [this](sycl::exception_list errors) {
                    for (const auto& error : errors) record_error(error);
                },
                sycl::property_list{sycl::property::queue::in_order{},
                                    sycl::property::queue::enable_profiling{}});
        }
        profiling = enabled;
    }

    void upload_async(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
        if (!dst || !src) throw std::invalid_argument("null pointer in GPU copy");
        if (bytes > caps.max_alloc_bytes) {
            active_queue().memcpy(dst, src, bytes).wait_and_throw();
            reset_staging();
            check_errors();
            return;
        }
        const size_t aligned = align_up(bytes, 64);
        std::lock_guard<std::mutex> lock(staging_mutex);
        if (aligned > staging_capacity) {
            if (staging_offset) {
                active_queue().wait_and_throw();
                staging_offset = 0;
                check_errors();
            }
            const size_t prev_cap = staging_capacity;
            if (staging_ptr) {
                sycl::free(std::exchange(staging_ptr, nullptr), default_queue);
                staging_capacity = 0;
            }
            size_t target = std::max(aligned, initial_staging_bytes);
            if (prev_cap <= caps.max_alloc_bytes / 2)
                target = std::max(target, prev_cap * 2);
            target = std::min(align_up(target, 64), caps.max_alloc_bytes);
            if (target >= aligned) {
                try {
                    staging_ptr = static_cast<uint8_t*>(sycl::aligned_alloc_host(64, target, default_queue));
                } catch (const sycl::exception&) {
                    staging_ptr = nullptr;
                }
            }
            if (!staging_ptr) {
                active_queue().memcpy(dst, src, bytes).wait_and_throw();
                staging_offset = 0;
                check_errors();
                return;
            }
            staging_capacity = target;
        } else if (aligned > staging_capacity - staging_offset) {
            active_queue().wait_and_throw();
            staging_offset = 0;
            check_errors();
        }
        uint8_t* staged = staging_ptr + staging_offset;
        std::memcpy(staged, src, bytes);
        staging_offset += aligned;
        active_queue().memcpy(dst, staged, bytes);
    }

    void record_error(std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!pending_error) pending_error = error;
    }

    void check_errors() {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (pending_error) std::rethrow_exception(std::exchange(pending_error, nullptr));
    }

    // USM free is not ordered with earlier submissions. Drain work before
    // release, leaving asynchronous failures for the next explicit wait.
    void release(void* ptr) {
        active_queue().wait_and_throw();
        reset_staging();
        std::lock_guard<std::mutex> lock(allocation_mutex);
        auto it = allocations.find(ptr);
        if (it == allocations.end()) throw std::invalid_argument("unknown USM allocation");
        sycl::free(ptr, default_queue);
        allocated -= it->second;
        allocations.erase(it);
    }

    ~Runtime() {
        try {
            default_queue.wait_and_throw();
            if (profiling_queue) profiling_queue->wait_and_throw();
            if (staging_ptr) sycl::free(std::exchange(staging_ptr, nullptr), default_queue);
            staging_capacity = staging_offset = 0;
            check_errors();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "gpucc: SYCL shutdown: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "gpucc: unknown error during SYCL shutdown\n");
        }
    }

    MemoryBudget budget_locked() const {
        size_t reported = device.get_info<sycl::ext::intel::info::device::free_memory>();
        // The driver may report a delayed change after an allocation. Charge
        // our own live allocations once, even if the query already includes them.
        size_t free_bytes = std::min(reported, caps.vram_bytes - allocated);
        size_t reserve = std::max<size_t>(512u << 20, (caps.vram_bytes * 3 + 19) / 20);
#ifdef GPUCC_XE_MODULES
        // Native kernel handles allocate 512 MiB each for private stacks.
        // Reserve before planning waves, even if the daemon creates the
        // second handle on a later request. Explicit stacks use only USM.
        const char* parser = std::getenv("GPUCC_XE_PARSER");
        if (!parser || std::strcmp(parser, "stack"))
            reserve += size_t(parser && !std::strcmp(parser, "decl") ? 512 : 1024) << 20;
#endif
        size_t usable = free_bytes > reserve ? free_bytes - reserve : 0;
        return {free_bytes, reserve, std::min(usable, limit - allocated), allocated, peak};
    }
};

inline const std::shared_ptr<Runtime>& runtime_owner() {
    static const auto instance = std::make_shared<Runtime>();
    return instance;
}

inline Runtime& runtime() { return *runtime_owner(); }

} // namespace detail

inline sycl::queue& queue() { return detail::runtime().active_queue(); }
inline const DeviceCaps& caps() { return detail::runtime().caps; }
inline bool profiling_enabled() { return detail::runtime().profiling; }
inline void set_profiling(bool enabled) { detail::runtime().set_profiling(enabled); }

inline MemoryBudget memory_budget() {
    auto& r = detail::runtime();
    std::lock_guard<std::mutex> lock(r.allocation_mutex);
    return r.budget_locked();
}

inline void synchronize() {
    auto& r = detail::runtime();
    r.active_queue().wait_and_throw();
    r.reset_staging();
    r.check_errors();
}

inline void wait(sycl::event event) {
    event.wait_and_throw();
    auto& r = detail::runtime();
    r.reset_staging();
    r.check_errors();
}

inline sycl::event mark() {
    if (!profiling_enabled()) return sycl::event{};
    return sycl::ext::oneapi::experimental::submit_profiling_tag(queue());
}

inline double elapsed_ms(sycl::event first, sycl::event last) {
    gpu::wait(last);
    if (!profiling_enabled()) return 0.0;
    auto start = first.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = last.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (end < start) throw std::invalid_argument("GPU events out of order");
    return static_cast<double>(end - start) * 1e-6;
}

inline double elapsed_ms(sycl::event event) { return elapsed_ms(event, event); }

// Count execution of the kernels in one compiler stage. Two marker timestamps
// around the whole stage also include host work and potentially minutes of JIT.
// Such a span can even outlast the device timestamp counter.
class KernelTimer {
    inline static thread_local KernelTimer* current_ = nullptr;
    KernelTimer* previous_ = current_;
    std::vector<sycl::event> events_;
public:
    KernelTimer() { current_ = this; }
    KernelTimer(const KernelTimer&) = delete;
    KernelTimer& operator=(const KernelTimer&) = delete;
    ~KernelTimer() { current_ = previous_; }

    static sycl::event record(sycl::event event) {
        if (current_ && profiling_enabled()) current_->events_.push_back(event);
        return event;
    }

    double finish() const {
        if (!profiling_enabled()) return 0.0;
        synchronize();
        double total = 0;
        for (const auto& event : events_) total += elapsed_ms(event);
        return total;
    }
};

inline void upload_async(void* dst, const void* src, size_t bytes) {
    detail::runtime().upload_async(dst, src, bytes);
}

inline void memcpy(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    if (!dst || !src) throw std::invalid_argument("null pointer in GPU copy");
    gpu::wait(queue().memcpy(dst, src, bytes));
}

inline void memset(void* dst, int value, size_t bytes) {
    if (!bytes) return;
    if (!dst) throw std::invalid_argument("null pointer in GPU memset");
    gpu::wait(queue().memset(dst, value, bytes));
}

namespace detail {

template <typename T>
inline T* allocate(size_t count, size_t alignment, bool device) {
    if (alignment < alignof(T)) throw std::invalid_argument("insufficient USM alignment for type");
    size_t bytes = align_up(checked_bytes<T>(count), alignment);
    if (!bytes) return nullptr;
    auto& r = runtime();
    std::lock_guard<std::mutex> lock(r.allocation_mutex);
    if (bytes > r.caps.max_alloc_bytes)
        throw MemoryError("USM request for " + std::to_string(bytes) + " B exceeds single allocation limit " +
                          std::to_string(r.caps.max_alloc_bytes) + " B");
    if (device) {
        auto budget = r.budget_locked();
        if (bytes > budget.available_bytes)
            throw MemoryError("A750 VRAM budget exceeded, requested " + std::to_string(bytes) +
                              " B, available " + std::to_string(budget.available_bytes) +
                              " B, reserved " + std::to_string(budget.reserved_bytes) + " B");
    }
    alignment = std::max<size_t>(64, alignment);
    void* ptr = nullptr;
    try {
        ptr = device ? sycl::aligned_alloc_device(alignment, bytes, r.default_queue)
                     : sycl::aligned_alloc_host(alignment, bytes, r.default_queue);
    } catch (const sycl::exception& e) {
        throw MemoryError("USM allocation of " + std::to_string(bytes) + " B failed: " + e.what());
    }
    if (!ptr) throw MemoryError("USM allocation of " + std::to_string(bytes) + " B failed");
    try {
        r.allocations.emplace(ptr, device ? bytes : 0);
    } catch (...) {
        sycl::free(ptr, r.default_queue);
        throw;
    }
    if (device) {
        r.allocated += bytes;
        r.peak = std::max(r.peak, r.allocated);
    }
    return static_cast<T*>(ptr);
}

} // namespace detail

template <typename T>
inline T* malloc_device(size_t count, size_t alignment = alignof(T)) {
    return detail::allocate<T>(count, alignment, true);
}

template <typename T>
inline T* malloc_host(size_t count, size_t alignment = alignof(T)) {
    return detail::allocate<T>(count, alignment, false);
}

inline void free(void* ptr) {
    if (!ptr) return;
    auto& r = detail::runtime();
    r.release(ptr);
    r.check_errors();
}

// Reusable workspace. Growing discards old contents before allocating so the
// peak VRAM requirement does not include two copies of the same scratch array.
template <typename T, bool Host>
class UsmBuffer {
    // A global cache can predate the first runtime call and be destroyed last.
    std::shared_ptr<detail::Runtime> owner_;
    T* ptr_ = nullptr;
    size_t capacity_ = 0;
public:
    UsmBuffer() = default;
    UsmBuffer(const UsmBuffer&) = delete;
    UsmBuffer& operator=(const UsmBuffer&) = delete;
    ~UsmBuffer() {
        if (!ptr_) return;
        try { owner_->release(ptr_); }
        catch (...) { owner_->record_error(std::current_exception()); }
    }
    T* data() const { return ptr_; }
    size_t capacity() const { return capacity_; }
    T* ensure(size_t count) {
        if (count > capacity_) {
            release();
            if constexpr (Host) ptr_ = gpu::malloc_host<T>(count);
            else ptr_ = gpu::malloc_device<T>(count);
            owner_ = detail::runtime_owner();
            capacity_ = count;
        }
        return ptr_;
    }
    void release() {
        if (!ptr_) return;
        capacity_ = 0;
        auto owner = std::move(owner_);
        owner->release(std::exchange(ptr_, nullptr));
        owner->check_errors();
    }
};

template <typename T = uint8_t> using DeviceBuffer = UsmBuffer<T, false>;
template <typename T = uint8_t> using HostBuffer = UsmBuffer<T, true>;

// One worker is a work-group. This is a scheduling budget, never a guarantee
// that all groups are resident. Scratch is one slab shared across workers.
inline size_t worker_count(size_t tasks, size_t group_size, size_t subgroup_size,
                           size_t slm_per_group, size_t scratch_per_group, bool large_grf = false) {
    if (!tasks) return 0;
    const auto& c = caps();
    if (!group_size || group_size > c.max_work_group_size)
        throw std::invalid_argument("invalid A750 work-group size");
    if (std::find(c.subgroup_sizes.begin(), c.subgroup_sizes.end(), subgroup_size) == c.subgroup_sizes.end())
        throw std::invalid_argument("unsupported A750 subgroup size");
    if (slm_per_group > c.local_mem_bytes)
        throw std::invalid_argument("A750 SLM limit exceeded");
    size_t threads = c.threads_per_eu / (large_grf ? 2 : 1);
    size_t groups = (c.eu_count / c.xe_cores) * threads / ((group_size + subgroup_size - 1) / subgroup_size);
    if (slm_per_group) groups = std::min(groups, c.local_mem_bytes / slm_per_group);
    size_t count = std::min(tasks, groups * c.xe_cores);
    if (scratch_per_group) {
        size_t scratch = std::min(memory_budget().available_bytes, c.max_alloc_bytes);
        count = std::min(count, scratch / scratch_per_group);
    }
    if (!count) throw MemoryError("insufficient A750 resources for a single worker");
    return count;
}

} // namespace gpu
