#include "../src/gpu_runtime.hpp"
#include "../src/gpu_collectives.hpp"
#include "../src/gpu_xe_dispatch.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

// Constructed before the first runtime use. Its destructor must still have
// the queue and allocation bookkeeping needed to release outstanding work.
static gpu::DeviceBuffer<int> global_cache;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Error, typename F>
static void expect_error(F f, const char* text) {
    try {
        f();
    } catch (const Error& e) {
        if (std::strstr(e.what(), text)) return;
        throw;
    }
    throw std::runtime_error(std::string("missing diagnostic for ") + text);
}

static void test_limits() {
    check(gpu::checked_add(SIZE_MAX, 0) == SIZE_MAX, "add boundary");
    check(gpu::checked_mul(SIZE_MAX, 0) == 0, "multiply by zero");
    check(gpu::align_up(63, 64) == 64 && gpu::align_up(64, 64) == 64, "alignment");
    check(gpu::checked_offset(0x7fffffff, 0x7fffffff) == 0x7fffffff, "tagged offset");
    expect_error<std::overflow_error>([] { gpu::checked_add(SIZE_MAX, 1); }, "overflow");
    expect_error<std::overflow_error>([] { gpu::checked_bytes<uint32_t>(SIZE_MAX / 4 + 1); }, "overflow");
    expect_error<std::overflow_error>([] { gpu::align_up(SIZE_MAX, 64); }, "overflow");
    expect_error<std::overflow_error>([] { gpu::checked_offset(0x80000000, 0x7fffffff); }, "offset");
    expect_error<std::invalid_argument>([] { gpu::align_up(1, 0); }, "alignment");
    expect_error<std::invalid_argument>([] { gpu::malloc_device<int>(1, 6); }, "alignment");
    expect_error<std::invalid_argument>([] { gpu::malloc_host<uint64_t>(1, 4); }, "alignment");
    expect_error<std::invalid_argument>([] { gpu::memcpy(nullptr, nullptr, 1); }, "null");
    expect_error<std::invalid_argument>([] { gpu::upload_async(nullptr, nullptr, 1); }, "null");
    expect_error<std::invalid_argument>([] { gpu::memset(nullptr, 0, 1); }, "null");
    check(!gpu::malloc_device<int>(0) && !gpu::malloc_host<int>(0), "zero allocation");
    gpu::free(nullptr);
    gpu::memset(nullptr, 0, 0);
    gpu::memcpy(nullptr, nullptr, 0);
    gpu::upload_async(nullptr, nullptr, 0);
}

static void test_device() {
    auto& q = gpu::queue();
    const auto& c = gpu::caps();
    const auto& d = q.get_device();
    check(d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero, "Level Zero GPU");
    check(d.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
          d.get_info<sycl::ext::intel::info::device::device_id>() == 0x56a1 &&
          c.device_id == 0x56a1, "Arc A750 PCI ID");
    check(!gpu::profiling_enabled(), "profiling must be disabled by default");
    check(q.is_in_order() && !q.has_property<sycl::property::queue::enable_profiling>(),
          "default queue must be in-order without enable_profiling");
    check(c.eu_count == 448 && c.threads_per_eu == 8 && c.xe_cores == 28, "A750 execution resources");
    check(c.max_alloc_bytes == d.get_info<sycl::info::device::max_mem_alloc_size>() &&
          c.vram_bytes == d.get_info<sycl::info::device::global_mem_size>(), "memory limits");
    auto b = gpu::memory_budget();
    check(b.allocated_bytes == 0 && b.free_bytes <= c.vram_bytes, "initial memory accounting");
    check(b.reserved_bytes >= (512u << 20) && b.reserved_bytes * 20 >= c.vram_bytes * 3, "VRAM reserve");
    check(b.free_bytes >= b.reserved_bytes && b.available_bytes <= b.free_bytes - b.reserved_bytes,
          "available VRAM");
#ifdef GPUCC_XE_MODULES
    // No native handles have been created yet. The planner must leave
    // headroom for their stacks before allocating any worker buffers.
    const size_t base = std::max<size_t>(512u << 20, (c.vram_bytes * 3 + 19) / 20);
    for (const char* mode : {"stack", "decl", "native"}) {
        check(setenv("GPUCC_XE_PARSER", mode, 1) == 0, "setting parser mode");
        size_t handles = !strcmp(mode, "stack") ? 0 : !strcmp(mode, "decl") ? 1 : 2;
        check(gpu::memory_budget().reserved_bytes == base + handles * (512u << 20),
              "native stack reserve");
    }
    unsetenv("GPUCC_XE_PARSER");
    check(gpu::memory_budget().reserved_bytes == base + (1024u << 20), "automatic stack reserve");
#endif
    expect_error<gpu::MemoryError>([&] { gpu::malloc_device<uint8_t>(c.max_alloc_bytes + 1); },
                                   "single allocation");
    printf("%s, %u EUs, %zu MiB VRAM, %zu MiB free, single allocation <= %zu B\n",
           c.name.c_str(), c.eu_count, c.vram_bytes >> 20, b.free_bytes >> 20, c.max_alloc_bytes);
}

static void test_budget() {
    constexpr size_t budget = 1u << 20;
    check(gpu::memory_budget().available_bytes == budget, "forced VRAM budget");
    check(gpu::worker_count(50, 256, 32, 0, budget / 4) == 4, "worker scratch budget");
    auto* device = gpu::malloc_device<uint8_t>(budget - 1, 256);
    check((uintptr_t)device % 256 == 0, "explicit device alignment");
    check(gpu::memory_budget().available_bytes == 0, "aligned allocation budget");
    expect_error<gpu::MemoryError>([] { gpu::malloc_device<uint8_t>(1); }, "VRAM budget");
    check(gpu::memory_budget().allocated_bytes == budget, "failed allocation accounting");
    auto* host = gpu::malloc_host<int>(16);
    gpu::free(host);
    gpu::free(device);
    check(gpu::memory_budget().available_bytes == budget, "VRAM budget after free");
}

class RuntimeTransform;

static void test_transfers() {
    constexpr size_t count = 4096;
    constexpr size_t bytes = count * sizeof(int);
    int* host = gpu::malloc_host<int>(count, 256);
    check(sycl::get_pointer_type(host, gpu::queue().get_context()) == sycl::usm::alloc::host, "host USM");
    check(gpu::memory_budget().allocated_bytes == 0, "host allocation charged to VRAM");
    check((uintptr_t)host % 256 == 0, "host alignment");
    {
        gpu::DeviceBuffer<int> buffer;
        int* dev = buffer.ensure(count);
        check(sycl::get_pointer_type(dev, gpu::queue().get_context()) == sycl::usm::alloc::device, "device USM");
        check((uintptr_t)dev % 64 == 0, "device alignment");
        check(buffer.ensure(1) == dev && buffer.capacity() == count, "workspace reuse");
        check(gpu::memory_budget().allocated_bytes == bytes, "device allocation accounting");
        gpu::memset(dev, 0x7b, bytes);
        gpu::memcpy(host, dev, bytes);
        for (size_t i = 0; i < count; ++i) {
            check(host[i] == 0x7b7b7b7b, "byte fill and download");
            host[i] = (int)i;
        }
        gpu::memcpy(dev, host, bytes);
        // Verify default non-profiling path returns 0.0 without throwing.
        {
            gpu::KernelTimer timer;
            auto kernel = gpu::KernelTimer::record(gpu::queue().parallel_for<RuntimeTransform>(
                sycl::range<1>(count), [=](sycl::id<1> i) { dev[i] = dev[i] * 3 + 1; }));
            check(timer.finish() == 0.0, "KernelTimer::finish() must return 0.0 when profiling is off");
            check(gpu::elapsed_ms(kernel) == 0.0, "elapsed_ms() must return 0.0 when profiling is off");
        }
        gpu::memcpy(host, dev, bytes);
        for (size_t i = 0; i < count; ++i)
            check(host[i] == (int)i * 3 + 1, "in-order kernel and download");
        // Verify profiling mode uses a profiling-enabled in-order queue on the
        // same context and device, keeping existing USM allocations valid.
        const auto default_ctx = gpu::queue().get_context();
        const auto default_dev = gpu::queue().get_device();
        gpu::set_profiling(true);
        try {
            check(gpu::profiling_enabled(), "profiling_enabled() after set_profiling(true)");
            auto& pq = gpu::queue();
            check(pq.is_in_order() && pq.has_property<sycl::property::queue::enable_profiling>(),
                  "profiling queue properties");
            check(pq.get_context() == default_ctx && pq.get_device() == default_dev,
                  "profiling queue must share context and device");
            gpu::KernelTimer timer;
            const auto first = gpu::mark();
            auto kernel = gpu::KernelTimer::record(pq.parallel_for<RuntimeTransform>(
                sycl::range<1>(count), [=](sycl::id<1> i) { dev[i] = dev[i] + 2; }));
            const auto last = gpu::mark();
            const double timed = timer.finish();
            gpu::memcpy(host, dev, bytes);
            for (size_t i = 0; i < count; ++i)
                check(host[i] == (int)i * 3 + 3, "profiling queue kernel and download");
            check(gpu::elapsed_ms(kernel) > 0 && gpu::elapsed_ms(first, last) >= gpu::elapsed_ms(kernel),
                  "device event timestamps");
            check(timed >= gpu::elapsed_ms(kernel), "KernelTimer::finish() positive duration");
        } catch (...) {
            gpu::set_profiling(false);
            throw;
        }
        gpu::set_profiling(false);
        check(!gpu::profiling_enabled() &&
              !gpu::queue().has_property<sycl::property::queue::enable_profiling>(),
              "set_profiling(false) must restore non-profiling queue");
        buffer.ensure(count * 2);
        check(buffer.capacity() == count * 2 && gpu::memory_budget().allocated_bytes == bytes * 2,
              "workspace growth");
        gpu::queue().memset(buffer.data(), 0x42, bytes);
        gpu::queue().memcpy(host, buffer.data(), bytes);
    }
    check(host[count - 1] == 0x42424242, "release before outstanding work completed");
    gpu::free(host);
    auto b = gpu::memory_budget();
    check(b.allocated_bytes == 0 && b.peak_bytes >= bytes * 2, "workspace release and high-water mark");
}

static void test_workers() {
    const auto& c = gpu::caps();
    check(gpu::worker_count(0, 256, 32, 0, 0) == 0, "empty job list");
    check(gpu::worker_count(1, 256, 32, 0, 0) == 1, "single worker");
    size_t groups = gpu::worker_count(SIZE_MAX, 256, 32, 0, 0);
    check(groups == c.eu_count * c.threads_per_eu / 8, "hardware thread budget");
    check(gpu::worker_count(SIZE_MAX, 256, 16, 0, 0) == groups / 2, "SIMD16 budget");
    check(gpu::worker_count(SIZE_MAX, 256, 32, 0, 0, true) == groups / 2, "large GRF budget");
    check(gpu::worker_count(SIZE_MAX, 256, 32, c.local_mem_bytes, 0) == c.xe_cores, "SLM budget");
    expect_error<std::invalid_argument>([&] { gpu::worker_count(1, 256, 32, c.local_mem_bytes + 1, 0); },
                                         "SLM");
    expect_error<std::invalid_argument>([] { gpu::worker_count(1, 256, 7, 0, 0); }, "subgroup");
    expect_error<std::invalid_argument>([&] { gpu::worker_count(1, c.max_work_group_size + 1, 32, 0, 0); },
                                         "work-group");
    expect_error<gpu::MemoryError>([&] { gpu::worker_count(1, 256, 32, 0, c.max_alloc_bytes + 1); },
                                   "worker");
}

class ScalarDispatch;

static void test_scalar_dispatch() {
    check(gpu::scalar_groups(0) == 0, "empty scalar dispatch");
    const size_t workers = gpu::worker_count(SIZE_MAX, 1, 8, 0, 0);
    // Exercise a full pool with a partially occupied final iteration.
    const size_t tasks = workers + 17;
    gpu::DeviceBuffer<unsigned> counts;
    auto* visits = counts.ensure(tasks + 1);
    gpu::queue().fill(visits, 0u, tasks + 1);
    struct Work {
        unsigned* visits;
        size_t workers, tasks;
        void run(size_t index) const {
            if (index >= workers) {
                gpu::device_atomic(visits[tasks]).fetch_add(1u);
                return;
            }
            for (size_t i = index; i < tasks; i += workers)
                gpu::device_atomic(visits[i]).fetch_add(1u);
        }
    };
    const Work work{visits, workers, tasks};
    gpu::queue().parallel_for<ScalarDispatch>(sycl::nd_range<1>(gpu::scalar_groups(workers), 1),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(8)]] {
        gpu::run_scalar_group(it.get_group_linear_id(), work);
    });
    std::vector<unsigned> host(tasks + 1);
    gpu::memcpy(host.data(), visits, host.size() * sizeof(unsigned));
    check(host.back() == 0, "scalar dispatch exceeded its worker pool");
    for (size_t i = 0; i < tasks; ++i) check(host[i] == 1, "missing or duplicate scalar task");
}

static void test_upload_async_and_timer_no_drain() {
    check(!gpu::profiling_enabled(), "profiling must be off for async upload and no-drain tests");
    check(!gpu::queue().has_property<sycl::property::queue::enable_profiling>(),
          "regression: default queue must not enable_profiling");

    // 1. Verify upload_async copies from short-lived stack buffers that are
    //    immediately overwritten and destroyed before the GPU consumes them.
    constexpr size_t count = 4096;
    constexpr size_t bytes = count * sizeof(uint32_t);
    gpu::DeviceBuffer<uint32_t> dev_buf;
    uint32_t* dev = dev_buf.ensure(count);
    gpu::memset(dev, 0, bytes);
    {
        std::vector<uint32_t> transient(count);
        for (size_t i = 0; i < count; ++i) transient[i] = uint32_t(i * 2654435761u ^ 0xa5a55a5au);
        gpu::upload_async(dev, transient.data(), bytes);
        // Clobber source memory immediately before leaving scope.
        std::memset(transient.data(), 0xdd, bytes);
    }
    struct SmallPod { uint64_t a, b, c; };
    gpu::DeviceBuffer<SmallPod> pod_buf;
    SmallPod* dev_pod = pod_buf.ensure(1);
    {
        SmallPod local{0x1122334455667788ull, 0x99aabbccddeeff00ull, 0xdeadbeefcafebabeull};
        gpu::upload_async(dev_pod, &local, sizeof(local));
        local = {0, 0, 0};
    }
    std::vector<uint32_t> readback(count);
    SmallPod readback_pod{};
    gpu::memcpy(readback.data(), dev, bytes);
    gpu::memcpy(&readback_pod, dev_pod, sizeof(readback_pod));
    for (size_t i = 0; i < count; ++i)
        check(readback[i] == uint32_t(i * 2654435761u ^ 0xa5a55a5au), "upload_async vector corrupted");
    check(readback_pod.a == 0x1122334455667788ull &&
          readback_pod.b == 0x99aabbccddeeff00ull &&
          readback_pod.c == 0xdeadbeefcafebabeull, "upload_async stack struct corrupted");

    // 2. Back-to-back async uploads exceeding staging capacity must drain once
    //    and preserve all uploaded slices without corrupting earlier ones.
    constexpr size_t chunk_elems = 16384; // 64 KiB
    constexpr size_t chunk_bytes = chunk_elems * sizeof(uint32_t);
    constexpr size_t num_chunks = 80; // 5 MiB > 4 MiB initial staging
    gpu::DeviceBuffer<uint32_t> ring_dev;
    uint32_t* ring = ring_dev.ensure(chunk_elems);
    for (size_t c = 0; c < num_chunks; ++c) {
        std::vector<uint32_t> src(chunk_elems, uint32_t(0x50000000u + c));
        gpu::upload_async(ring, src.data(), chunk_bytes);
        std::fill(src.begin(), src.end(), 0u);
    }
    std::vector<uint32_t> ring_out(chunk_elems);
    gpu::memcpy(ring_out.data(), ring, chunk_bytes);
    for (size_t i = 0; i < chunk_elems; ++i)
        check(ring_out[i] == uint32_t(0x50000000u + num_chunks - 1), "upload_async staging wrap corrupted");

    // 3. Regression test: KernelTimer::finish() must return 0.0 WITHOUT
    //    synchronizing the queue when profiling is disabled.
    std::atomic<bool> completed{false};
    {
        gpu::KernelTimer timer;
        (void)gpu::KernelTimer::record(gpu::queue().submit([&](sycl::handler& h) {
            h.host_task([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                completed.store(true, std::memory_order_release);
            });
        }));
        check(timer.finish() == 0.0, "KernelTimer::finish() must return 0.0 when profiling is off");
        check(!completed.load(std::memory_order_acquire),
              "regression: KernelTimer::finish() synchronized while profiling was disabled");
    }
    gpu::synchronize();
    check(completed.load(std::memory_order_acquire), "host_task did not complete after synchronize");
}

static void test_async_errors() {
    auto fail = [] {
        return gpu::queue().submit([](sycl::handler& h) {
            h.host_task([] { throw std::runtime_error("async failure test"); });
        });
    };
    expect_error<std::exception>([&] { gpu::wait(fail()); }, "async failure test");
    {
        gpu::DeviceBuffer<int> temporary;
        temporary.ensure(1);
        fail();
    }
    expect_error<std::exception>([] { gpu::synchronize(); }, "async failure test");
    check(gpu::memory_budget().allocated_bytes == 0, "cleanup after asynchronous failure");
    gpu::synchronize();
}

int main() {
    try {
        check(setenv("GPUCC_VRAM_BUDGET_MB", "1", 1) == 0, "failed to set test budget");
        test_limits();
        test_device();
        test_budget();
        test_workers();
        test_scalar_dispatch();
        test_transfers();
        test_upload_async_and_timer_no_drain();
        test_async_errors();
        gpu::queue().memset(global_cache.ensure(32), 0x2a, 32 * sizeof(int));
        puts("SYCL runtime tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "SYCL runtime test failed: %s\n", e.what());
        return 1;
    }
}
