#include "../src/common.cuh"
#include "../src/gpu_algorithms.hpp"
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
static void check(const char* name, size_t index, T got, T expected) {
    if (got != expected) {
        throw std::runtime_error(std::string(name) + "[" + std::to_string(index)
            + "] got " + std::to_string(got) + ", expected " + std::to_string(expected));
    }
}

template <typename T>
static void test_sums(sycl::queue& q, gpu::AlgorithmScratch& scratch) {
    constexpr size_t limit = 65537;
    gpu::DeviceBuffer<T> in, ex, inc, sum;
    in.ensure(limit);
    ex.ensure(limit + 1);
    inc.ensure(limit + 1);
    sum.ensure(1);
    std::mt19937 rng(347);
    std::vector<T> data(limit), exclusive(limit + 1), inclusive(limit + 1);
    for (auto& x : data) x = std::is_signed_v<T> ? T(int(rng() % 7) - 3) : T(rng());
    q.copy(data.data(), in.data(), limit);
    for (size_t n : {0, 1, 15, 16, 17, 255, 256, 257, 65535, 65536, 65537}) {
        constexpr T sentinel = T(12345);
        q.fill(ex.data() + n, sentinel, 1);
        q.fill(inc.data() + n, sentinel, 1);
        q.fill(sum.data(), sentinel, 1);
        // Reuse the scratch in flight, including the intermediate partial sums.
        gpu::exclusive_scan(q, scratch, in.data(), ex.data(), n);
        gpu::inclusive_scan(q, scratch, in.data(), inc.data(), n);
        gpu::reduce_sum(q, scratch, in.data(), sum.data(), n);
        T reduced;
        q.copy(ex.data(), exclusive.data(), n + 1);
        q.copy(inc.data(), inclusive.data(), n + 1);
        gpu::wait(q.copy(sum.data(), &reduced, 1));
        T acc = 0;
        for (size_t i = 0; i < n; ++i) {
            check("exclusive", i, exclusive[i], acc);
            acc += data[i];
            check("inclusive", i, inclusive[i], acc);
        }
        check("exclusive boundary", n, exclusive[n], sentinel);
        check("inclusive boundary", n, inclusive[n], sentinel);
        check("reduce", n, reduced, acc);
    }
}

static void test_dfa(sycl::queue& q, gpu::AlgorithmScratch& scratch) {
    constexpr size_t n = 70003;
    std::mt19937 rng(4392);
    std::vector<uint64_t> data(n), exclusive(n), inclusive(n);
    // Random permutations keep all nine states distinct across deep scans.
    // Real character transitions alone quickly collapse to a single state.
    uint8_t states[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (auto& x : data) {
        std::shuffle(std::begin(states), std::end(states), rng);
        for (int s = 0; s < 9; ++s) x |= uint64_t(states[s]) << (4 * s);
    }
    const char tail[] = "/* comment */ \"escaped\\\"\" // end\n";
    for (size_t i = 0; i < sizeof(tail); ++i)
        data[n - sizeof(tail) + i] = dfa_char_trans(tail[i]);
    gpu::DeviceBuffer<uint64_t> in, ex;
    q.copy(data.data(), in.ensure(n), n);
    gpu::exclusive_scan(q, scratch, in.data(), ex.ensure(n), n, DfaComposeOp{}, DFA_IDENTITY);
    gpu::inclusive_scan(q, scratch, in.data(), in.data(), n, DfaComposeOp{}, DFA_IDENTITY);
    q.copy(ex.data(), exclusive.data(), n);
    gpu::wait(q.copy(in.data(), inclusive.data(), n));
    for (int s = 0; s < 9; ++s) {
        uint8_t state = s;
        for (size_t i = 0; i < n; ++i) {
            check("DFA exclusive", i, dfa_apply(exclusive[i], s), state);
            state = dfa_apply(data[i], state);
            check("DFA inclusive", i, dfa_apply(inclusive[i], s), state);
        }
    }
}

template <typename K>
static void test_sort(sycl::queue& q, gpu::AlgorithmScratch& scratch, size_t n,
                      unsigned begin_bit, unsigned end_bit, bool descending,
                      bool keys_only = false) {
    std::mt19937_64 rng(3435);
    std::vector<K> keys(n + 1), sorted(n + 1);
    std::vector<uint32_t> values(n + 1), result(n + 1);
    std::iota(values.begin(), values.end(), 0u);
    const K mask = end_bit - begin_bit == 8 * sizeof(K)
        ? ~K(0) : (K(1) << (end_bit - begin_bit)) - 1;
    auto digit = [&](K key) { return mask ? (key >> begin_bit) & mask : K(0); };
    for (size_t i = 0; i < n; ++i) {
        // Include full-width duplicates and ties that differ in ignored bits.
        keys[i] = (i % 5 == 0) ? ~K(0) : K(rng());
        if (mask && (i % 3 == 0)) keys[i] &= ~(mask << begin_bit);
    }
    gpu::DeviceBuffer<K> in, out;
    gpu::DeviceBuffer<uint32_t> vin, vout;
    q.copy(keys.data(), in.ensure(n + 1), n + 1);
    q.fill(out.ensure(n + 1), K(93), n + 1);
    if (keys_only) {
        gpu::radix_sort_keys(q, scratch, in.data(), out.data(), n, begin_bit, end_bit, descending);
    } else {
        q.copy(values.data(), vin.ensure(n + 1), n + 1);
        q.fill(vout.ensure(n + 1), UINT32_MAX, n + 1);
        gpu::radix_sort_pairs(q, scratch, in.data(), out.data(), vin.data(), vout.data(),
                              n, begin_bit, end_bit, descending);
        q.copy(vout.data(), result.data(), n + 1);
    }
    gpu::wait(q.copy(out.data(), sorted.data(), n + 1));
    std::stable_sort(values.begin(), values.begin() + n, [&](uint32_t a, uint32_t b) {
        return descending ? digit(keys[a]) > digit(keys[b]) : digit(keys[a]) < digit(keys[b]);
    });
    for (size_t i = 0; i < n; ++i) {
        check("radix key", i, sorted[i], keys[values[i]]);
        if (!keys_only) check("radix value", i, result[i], values[i]);
    }
    check("radix key boundary", n, sorted[n], K(93));
    if (!keys_only) check("radix value boundary", n, result[n], UINT32_MAX);
}

template <typename Error, typename F>
static void expect_error(F f, const char* failure) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(failure);
}

static void test_invalid_inputs(sycl::queue& q, gpu::AlgorithmScratch& scratch) {
    gpu::DeviceBuffer<uint32_t> data;
    auto* in = data.ensure(2);
    for (auto range : {std::pair{7u, 6u}, std::pair{0u, 33u}}) {
        expect_error<std::invalid_argument>([&] {
            gpu::radix_sort_keys(q, scratch, in, in + 1, 1, range.first, range.second);
        }, "accepted invalid radix bit range");
    }
    expect_error<std::overflow_error>([&] {
        gpu::radix_sort_keys(q, scratch, in, in + 1, size_t(UINT32_MAX) + 1);
    }, "accepted overflowing radix positions");
    expect_error<std::invalid_argument>([&] {
        gpu::radix_sort_keys(q, scratch, in, in, 2);
    }, "accepted aliased radix buffers");
    expect_error<std::overflow_error>([&] {
        gpu::exclusive_scan(q, scratch, in, in + 1, SIZE_MAX / sizeof(uint32_t) + 1);
    }, "accepted overflowing scan size");
    expect_error<std::invalid_argument>([&] {
        gpu::inclusive_scan<uint32_t>(q, scratch, nullptr, in, 1);
    }, "accepted null scan input");
    expect_error<std::invalid_argument>([&] {
        gpu::reduce_sum<uint32_t>(q, scratch, in, nullptr, 0);
    }, "accepted null empty reduction result");
    sycl::queue other(q.get_context(), q.get_device());
    expect_error<std::invalid_argument>([&] {
        gpu::inclusive_scan(other, scratch, in, in + 1, 1);
    }, "accepted an unordered queue");
}

int main() try {
    auto& q = gpu::queue();
    gpu::AlgorithmScratch scratch;
    test_sums<int32_t>(q, scratch);
    test_sums<uint32_t>(q, scratch);
    test_dfa(q, scratch);
    for (size_t n : {0, 1, 15, 16, 17, 255, 256, 257, 16385})
        test_sort<uint32_t>(q, scratch, n, 0, 21, false);
    test_sort<uint32_t>(q, scratch, 65537, 0, 32, true);
    test_sort<uint32_t>(q, scratch, 16385, 0, 32, false, true);
    test_sort<uint64_t>(q, scratch, 8193, 0, 64, false);
    test_sort<uint64_t>(q, scratch, 8193, 29, 64, true);
    test_sort<uint64_t>(q, scratch, 257, 64, 64, true);
    test_sort<uint32_t>(q, scratch, 1048577, 11, 14, false);
    const size_t high_water = scratch.capacity();
    test_sort<uint32_t>(q, scratch, 8193, 7, 11, true);
    check("scratch reuse", 0, scratch.capacity(), high_water);
    test_invalid_inputs(q, scratch);
    printf("GPU algorithms passed on %s\n",
           q.get_device().get_info<sycl::info::device::name>().c_str());
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "GPU algorithms failure: %s\n", e.what());
    return 1;
}
