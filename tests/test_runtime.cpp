#include "../src/gpu_runtime.hpp"
#include "../src/gpu_collectives.hpp"
#include "../src/gpu_xe_dispatch.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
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
    expect_error<std::invalid_argument>([] { gpu::memset(nullptr, 0, 1); }, "null");
    check(!gpu::malloc_device<int>(0) && !gpu::malloc_host<int>(0), "zero allocation");
    gpu::free(nullptr);
    gpu::memset(nullptr, 0, 0);
    gpu::memcpy(nullptr, nullptr, 0);
}

static void test_device() {
    auto& q = gpu::queue();
    const auto& c = gpu::caps();
    const auto& d = q.get_device();
    check(d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero, "Level Zero GPU");
    check(d.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
          d.get_info<sycl::ext::intel::info::device::device_id>() == 0x56a1 &&
          c.device_id == 0x56a1, "Arc A750 PCI ID");
    check(q.is_in_order() && q.has_property<sycl::property::queue::enable_profiling>(), "queue properties");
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
    check(gpu::worker_count(50, 256, 32, 0, budget / 4, false, budget) == 4,
          "worker scratch budget credits reusable workspace");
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
        const auto start_stats = gpu::allocation_stats();
        gpu::DeviceBuffer<int> buffer;
        int* dev = buffer.ensure(count);
        const auto after_alloc = gpu::allocation_stats();
        check(after_alloc.allocations == start_stats.allocations + 1 &&
              after_alloc.releases == start_stats.releases, "allocation stats after initial ensure");
        check(sycl::get_pointer_type(dev, gpu::queue().get_context()) == sycl::usm::alloc::device, "device USM");
        check((uintptr_t)dev % 64 == 0, "device alignment");
        check(buffer.ensure(1) == dev && buffer.capacity() == count, "workspace reuse");
        const auto after_reuse = gpu::allocation_stats();
        check(after_reuse.allocations == after_alloc.allocations &&
              after_reuse.releases == after_alloc.releases, "allocation stats unchanged on reuse");
        check(gpu::memory_budget().allocated_bytes == bytes, "device allocation accounting");
        gpu::memset(dev, 0x7b, bytes);
        gpu::memcpy(host, dev, bytes);
        for (size_t i = 0; i < count; ++i) {
            check(host[i] == 0x7b7b7b7b, "byte fill and download");
            host[i] = (int)i;
        }
        gpu::memcpy(dev, host, bytes);
        const auto first = gpu::mark();
        auto kernel = gpu::queue().parallel_for<RuntimeTransform>(
            sycl::range<1>(count), [=](sycl::id<1> i) { dev[i] = dev[i] * 3 + 1; });
        const auto last = gpu::mark();
        gpu::memcpy(host, dev, bytes);
        for (size_t i = 0; i < count; ++i)
            check(host[i] == (int)i * 3 + 1, "in-order kernel and download");
        check(gpu::elapsed_ms(kernel) > 0 && gpu::elapsed_ms(first, last) >= gpu::elapsed_ms(kernel),
              "device event timestamps");
        buffer.ensure(count * 2);
        check(buffer.capacity() == count * 2 && gpu::memory_budget().allocated_bytes == bytes * 2,
              "workspace growth");
        const auto after_grow = gpu::allocation_stats();
        check(after_grow.allocations == after_alloc.allocations + 1 &&
              after_grow.releases == after_alloc.releases + 1, "allocation stats after growth");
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
        test_async_errors();
        gpu::queue().memset(global_cache.ensure(32), 0x2a, 32 * sizeof(int));
        puts("SYCL runtime tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "SYCL runtime test failed: %s\n", e.what());
        return 1;
    }
}
