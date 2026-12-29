#include "../src/gpu_collectives.hpp"
#include <cstdio>
#include <vector>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Error, typename F>
static void expect_error(F action, const char* message) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

class TestSlmLimit;

static void test_layout() {
    size_t limit = gpu::caps().local_mem_bytes;
    gpu::SlmLayout layout(limit, 16);
    auto tags = layout.add<uint8_t>(3);
    auto counts = layout.add<uint32_t>(1);
    auto heads = layout.add<uint16_t>(8, 16);
    check(tags.offset == 0 && counts.offset == 4 && heads.offset == 16 && layout.bytes() == 32,
          "incorrect SLM padding");
    layout.add<uint8_t>(limit - 48);
    check(layout.bytes() == limit - 16, "SLM failed to account for scratch");
    expect_error<std::length_error>([&] { layout.add<uint8_t>(1); }, "SLM overrun accepted");
    expect_error<std::length_error>([&] { gpu::SlmLayout bad(limit, limit + 1); },
                                    "excess scratch accepted");
    expect_error<std::length_error>([] { gpu::SlmLayout(15).add<uint8_t>(1); },
                                    "SLM trailing padding ignored");
    expect_error<std::invalid_argument>([&] { layout.add<uint32_t>(1, 2); },
                                        "misaligned SLM slot accepted");
    expect_error<std::overflow_error>([&] { layout.add<uint64_t>(SIZE_MAX); },
                                      "SLM byte count wrapped");

    gpu::SlmLayout full(limit);
    auto header = full.add<uint16_t>(1);
    size_t words = (limit - 16) / sizeof(uint32_t);
    auto table = full.add<uint32_t>(words, 16);
    check(full.bytes() == limit, "incorrect full SLM size");
    gpu::DeviceBuffer<uint32_t> buffer;
    auto output = buffer.ensure(words);
    gpu::queue().submit([&](sycl::handler& cgh) {
        auto storage = full.allocate(cgh);
        cgh.parallel_for<TestSlmLimit>(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> item) {
            uint32_t lane = item.get_local_linear_id();
            auto values = table.get(storage);
            if (lane == 0) *header.get(storage) = 5;
            for (size_t i = lane; i < words; i += 128) values[i] = i;
            gpu::barrier(item);
            for (size_t i = lane; i < words; i += 128)
                output[i] = values[words - i - 1] + *header.get(storage);
        });
    });
    std::vector<uint32_t> result(words);
    gpu::memcpy(result.data(), output, words * sizeof(uint32_t));
    for (size_t i = 0; i < words; ++i)
        check(result[i] == words - i + 4, "full SLM readback");
}

struct LaneResult {
    uint32_t width, vote, equal, up, down, partner;
    uint64_t reverse;
    int pop, first, leading, pop64, first64, leading64;
    uint32_t shifted, neighbor, count, any, none;
};

template <uint32_t Width> class TestCollectives;

template <uint32_t Width>
static void test_lanes() {
    constexpr uint32_t block = 128, total = 4 * block;
    gpu::DeviceBuffer<LaneResult> buffer;
    auto output = buffer.ensure(total);
    gpu::SlmLayout layout(gpu::caps().local_mem_bytes);
    auto counter = layout.add<uint32_t>(1);
    auto entries = layout.add<uint32_t>(block, 16);
    gpu::queue().submit([&](sycl::handler& cgh) {
        auto slm = layout.allocate(cgh);
        cgh.parallel_for<TestCollectives<Width>>(
            sycl::nd_range<1>(total, block),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(Width)]] {
                uint32_t i = item.get_global_linear_id(), tid = item.get_local_linear_id();
                sycl::sub_group sg = item.get_sub_group();
                uint32_t lane = sg.get_local_linear_id();
                LaneResult r;
                r.width = sg.get_local_linear_range();
                r.vote = gpu::ballot(sg, (lane & 1u) != 0);
                r.equal = gpu::match_any(sg, lane % 5);
                r.up = gpu::shuffle_up(sg, i, 3);
                r.down = gpu::shuffle_down(sg, i, 3);
                r.partner = gpu::shuffle_xor(sg, i, 1);
                r.reverse = gpu::shuffle(sg, (uint64_t(i) << 32) | i, Width - 1 - lane);

                uint32_t bits = tid < 32 ? 1u << tid : (tid < 64 ? 0u : ~tid);
                uint64_t wide = uint64_t(bits) << 32;
                r.pop = gpu::popcount(bits);
                r.first = gpu::first_set(bits);
                r.leading = gpu::leading_zeros(bits);
                r.pop64 = gpu::popcount(wide);
                r.first64 = gpu::first_set(wide);
                r.leading64 = gpu::leading_zeros(wide);
                r.shifted = gpu::funnel_shift_right(bits, 0xabcde123u, tid);

                auto count = counter.get(slm);
                auto values = entries.get(slm);
                if (tid == 0) gpu::local_atomic(*count).store(0);
                values[tid] = i;
                gpu::barrier(sg);
                r.neighbor = values[tid ^ 1];
                gpu::barrier(item);
                gpu::local_atomic(*count).fetch_add(1);
                r.any = gpu::barrier_any(item, tid == block - 1);
                r.count = gpu::local_atomic(*count).load();
                r.none = gpu::barrier_any(item, false);
                output[i] = r;
            });
    });
    std::vector<LaneResult> results(total);
    gpu::memcpy(results.data(), output, total * sizeof(LaneResult));
    for (uint32_t i = 0; i < total; ++i) {
        auto& r = results[i];
        uint32_t tid = i % block, lane = i % Width, equal = 0;
        for (uint32_t j = lane % 5; j < Width; j += 5) equal |= 1u << j;
        check(r.width == Width, "unexpected subgroup width");
        check(r.vote == (0xaaaaaaaau >> (32 - Width)) && r.equal == equal, "subgroup mask");
        check(r.up == (lane < 3 ? i : i - 3) && r.down == (lane + 3 >= Width ? i : i + 3),
              "subgroup shift");
        uint64_t reverse = i ^ (Width - 1);
        check(r.partner == (i ^ 1) && r.reverse == ((reverse << 32) | reverse), "subgroup shuffle");
        uint32_t bits = tid < 32 ? 1u << tid : (tid < 64 ? 0u : ~tid);
        uint64_t wide = uint64_t(bits) << 32;
        check(r.pop == __builtin_popcount(bits) && r.first == __builtin_ffs(bits) &&
              r.leading == (bits ? __builtin_clz(bits) : 32), "32-bit mask operations");
        check(r.pop64 == __builtin_popcountll(wide) && r.first64 == __builtin_ffsll(wide) &&
              r.leading64 == (wide ? __builtin_clzll(wide) : 64), "64-bit mask operations");
        check(r.shifted == uint32_t((0xabcde12300000000ull | bits) >> (tid % 32)), "funnel shift");
        check(r.neighbor == (i ^ 1) && r.count == block && r.any && !r.none, "SLM barriers");
    }
}

constexpr uint32_t groups = 1024;
struct Publication {
    uint64_t sum;
    uint32_t arrived, verified;
    uint32_t payload[groups], ready[groups];
};

class TestPublication;

static void test_publication() {
    gpu::DeviceBuffer<Publication> buffer;
    auto state = buffer.ensure(1);
    gpu::memset(state, 0, sizeof(Publication));
    gpu::queue().parallel_for<TestPublication>(
        sycl::nd_range<1>(groups * 32, 32), [=](sycl::nd_item<1> item) {
            if (item.get_local_linear_id() != 0) return;
            uint32_t group = item.get_group_linear_id();
            state->payload[group] = group + 1;
            gpu::store_release(state->ready[group], 1u);
            gpu::device_atomic(state->sum).fetch_add((uint64_t(1) << 32) + group);
            // The last arrival checks all earlier groups. Nobody waits for
            // a work-group that may not yet have been scheduled.
            auto prior = gpu::device_atomic(state->arrived).fetch_add(1, sycl::memory_order::acq_rel);
            if (prior == groups - 1) {
                uint32_t valid = 0;
                for (uint32_t j = 0; j < groups; ++j)
                    if (gpu::load_acquire(state->ready[j]) && state->payload[j] == j + 1) ++valid;
                uint32_t expected = 0;
                gpu::device_atomic(state->verified).compare_exchange_strong(expected, valid);
            }
        });
    Publication result;
    gpu::memcpy(&result, state, sizeof(result));
    check(result.arrived == groups && result.verified == groups, "device publication");
    check(result.sum == (uint64_t(groups) << 32) + groups * (groups - 1) / 2, "64-bit atomics");
}

int main() try {
    test_layout();
    test_lanes<16>();
    test_lanes<32>();
    test_publication();
    std::puts("SYCL collectives passed (SIMD16/32, SLM, device atomics)");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "SYCL collectives failed: %s\n", e.what());
    return 1;
}
