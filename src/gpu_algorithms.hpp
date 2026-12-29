#pragma once

#include "gpu_collectives.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace gpu {

// All passes run on the runtime's in-order queue. Reuse one scratch buffer
// for successive submissions. DeviceBuffer waits before growing or freeing it.
using AlgorithmScratch = DeviceBuffer<uint8_t>;

namespace algorithms {

// A square tile gives each SIMD16 subgroup one row and each lane one
// column. The same shape covers the 16 buckets of a 4-bit radix pass.
constexpr unsigned width = 16;
constexpr unsigned tile = width * width;

inline void check_queue(const sycl::queue& q) {
    if (q != gpu::queue())
        throw std::invalid_argument("GPU algorithms require the runtime queue");
}

inline size_t blocks(size_t n) {
    return n / tile + (n % tile != 0);
}

// One entry per block at every level below the root. Reserve all levels
// up front so no live intermediate pointers are invalidated by growth.
inline size_t partial_count(size_t n) {
    size_t count = 0;
    for (n = blocks(n); n > 1; n = blocks(n)) count = checked_add(count, n);
    return count;
}

template <typename T>
T* partials(sycl::queue& q, AlgorithmScratch& scratch, const T* in, T* out, size_t n) {
    check_queue(q);
    checked_bytes<T>(n);
    if (n && (!in || !out))
        throw std::invalid_argument("null input or output for GPU scan or reduction");
    const size_t count = partial_count(n);
    return count ? reinterpret_cast<T*>(scratch.ensure(checked_bytes<T>(count))) : nullptr;
}

// SYCL's standard group scans accept a limited set of operators. Preserve
// left-to-right composition explicitly for the noncommutative lexical DFA.
template <typename T, typename Op>
inline T ordered_prefix(sycl::sub_group sg, T x, Op op) {
    for (unsigned delta = 1; delta < width; delta *= 2) {
        T left = sycl::shift_group_right(sg, x, delta);
        if (sg.get_local_linear_id() >= delta) x = op(left, x);
    }
    return x;
}

template <typename T, typename Op, bool Inclusive> class ScanBlocks;
template <typename T, typename Op, bool Inclusive> class ApplyPrefixes;
template <typename T> class ReduceBlocks;
template <typename K, bool Scatter> class RadixPass;

template <bool Inclusive, typename T, typename Op>
sycl::event scan(sycl::queue& q, T* sums, const T* in, T* out, size_t n, Op op, T identity) {
    if (!n) return gpu::mark();
    const size_t groups = blocks(n);
    const sycl::nd_range<1> range(checked_mul(groups, tile), tile);
    auto event = gpu::KernelTimer::record(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> rows(width, h);
        h.parallel_for<ScanBlocks<T, Op, Inclusive>>(range,
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const unsigned row = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
            const size_t block = it.get_group_linear_id();
            constexpr bool sum = std::is_same_v<Op, sycl::plus<T>>;
            const unsigned local = sum ? it.get_local_linear_id() : row * width + lane;
            const size_t i = block * tile + local;
            const T x = i < n ? in[i] : identity;
            T prefix;
            if constexpr (sum) {
                if constexpr (Inclusive)
                    prefix = sycl::inclusive_scan_over_group(it.get_group(), x, op);
                else
                    prefix = sycl::exclusive_scan_over_group(it.get_group(), x, op);
            } else {
                T value = ordered_prefix(sg, x, op);
                if (lane == width - 1) rows[row] = value;
                gpu::barrier(it);
                if (row == 0) rows[lane] = ordered_prefix(sg, rows[lane], op);
                gpu::barrier(it);
                if constexpr (!Inclusive) {
                    T prev = sycl::shift_group_right(sg, value, 1);
                    value = lane ? prev : identity;
                }
                prefix = row ? op(rows[row - 1], value) : value;
            }
            if (i < n) out[i] = prefix;
            if (groups > 1 && local == tile - 1)
                sums[block] = Inclusive ? prefix : op(prefix, x);
        });
    }));
    if (groups == 1) return event;
    // Host-side recursion. Each group scans only its own array segment, so
    // the next level can replace block totals with their exclusive prefixes.
    scan<false>(q, sums + groups, sums, sums, groups, op, identity);
    return gpu::KernelTimer::record(q.parallel_for<ApplyPrefixes<T, Op, Inclusive>>(sycl::range<1>(n), [=](sycl::id<1> id) {
        out[id[0]] = op(sums[id[0] / tile], out[id[0]]);
    }));
}

// The bucket-major histogram is scanned as a single flat array. Its prefix
// at (bucket, block) includes all earlier buckets and all earlier blocks
// of this bucket. Only the rank within this block remains to be added.
template <bool Scatter, typename K>
sycl::event radix_pass(sycl::queue& q, const K* in, K* out, const uint32_t* values,
                       uint32_t* result, size_t n, uint32_t* offsets, unsigned bit,
                       uint32_t mask, bool descending) {
    const size_t groups = blocks(n);
    const sycl::nd_range<1> range(checked_mul(groups, tile), tile);
    return gpu::KernelTimer::record(q.submit([&](sycl::handler& h) {
        constexpr unsigned stride = width + 1; // Pad the column-wise SLM accesses.
        sycl::local_accessor<uint32_t, 1> counts(width * stride, h);
        h.parallel_for<RadixPass<K, Scatter>>(range,
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const uint32_t row = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
            const size_t block = it.get_group_linear_id();
            const size_t i = block * tile + row * width + lane;
            const K key = i < n ? in[i] : 0;
            const uint32_t digit = (uint32_t(key >> bit) & mask) ^ (descending ? mask : 0);
            uint32_t bucket = gpu::ballot(sg, i < n);
            uint32_t peers = bucket;
            // Lane d counts digit d in this row. In the scatter pass each
            // lane also tracks which earlier lanes share its own digit.
            for (unsigned b = 1; b < width; b <<= 1) {
                uint32_t ones = gpu::ballot(sg, (digit & b) != 0);
                bucket &= (lane & b) ? ones : ~ones;
                peers &= (digit & b) ? ones : ~ones;
            }
            counts[row * stride + lane] = gpu::popcount(bucket);
            gpu::barrier(it);
            // Transpose to assign one subgroup per digit, in row order.
            const uint32_t count = counts[lane * stride + row];
            const size_t slot = row * groups + block;
            if constexpr (Scatter) {
                const uint32_t prior = sycl::exclusive_scan_over_group(sg, count, sycl::plus<uint32_t>());
                counts[lane * stride + row] = offsets[slot] + prior;
                gpu::barrier(it);
                if (i < n) {
                    const uint32_t rank = gpu::popcount(peers & ((1u << lane) - 1));
                    const uint32_t dest = counts[row * stride + digit] + rank;
                    out[dest] = key;
                    if (values) result[dest] = values[i];
                }
            } else {
                const uint32_t total = sycl::reduce_over_group(sg, count, sycl::plus<uint32_t>());
                if (lane == 0) offsets[slot] = total;
            }
        });
    }));
}

} // namespace algorithms

// In-place scans are supported. A custom operator must be associative
// and supplied with its two-sided identity, used to pad the last block.
template <typename T, typename Op = sycl::plus<T>>
sycl::event exclusive_scan(sycl::queue& q, AlgorithmScratch& scratch, const T* in, T* out,
                           size_t n, Op op = {}, T identity = {}) {
    T* sums = algorithms::partials(q, scratch, in, out, n);
    return algorithms::scan<false>(q, sums, in, out, n, op, identity);
}

template <typename T, typename Op = sycl::plus<T>>
sycl::event inclusive_scan(sycl::queue& q, AlgorithmScratch& scratch, const T* in, T* out,
                           size_t n, Op op = {}, T identity = {}) {
    T* sums = algorithms::partials(q, scratch, in, out, n);
    return algorithms::scan<true>(q, sums, in, out, n, op, identity);
}

template <typename T>
sycl::event reduce_sum(sycl::queue& q, AlgorithmScratch& scratch, const T* in, T* out, size_t n) {
    using namespace algorithms;
    if (!out) throw std::invalid_argument("null output for GPU reduction");
    T* sums = partials(q, scratch, in, out, n);
    if (!n) return q.fill(out, T{}, 1);
    for (;;) {
        const size_t groups = blocks(n);
        const sycl::nd_range<1> range(checked_mul(groups, tile), tile);
        T* dest = groups == 1 ? out : sums;
        auto event = gpu::KernelTimer::record(q.parallel_for<ReduceBlocks<T>>(range, [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            const T x = i < n ? in[i] : T{};
            const T total = sycl::reduce_over_group(it.get_group(), x, sycl::plus<T>());
            if (it.get_local_linear_id() == 0) dest[it.get_group_linear_id()] = total;
        }));
        if (groups == 1) return event;
        in = sums;
        sums += groups;
        n = groups;
    }
}

// Stable unsigned LSD radix sort on [begin_bit, end_bit). Input and output
// arrays must be disjoint. Values are the compiler's 32-bit indices.
template <typename K>
sycl::event radix_sort_pairs(sycl::queue& q, AlgorithmScratch& scratch,
                             const K* keys_in, K* keys_out, const uint32_t* values_in,
                             uint32_t* values_out, size_t n, unsigned begin_bit = 0,
                             unsigned end_bit = sizeof(K) * 8, bool descending = false) {
    using namespace algorithms;
    static_assert(std::is_same_v<K, uint32_t> || std::is_same_v<K, uint64_t>);
    check_queue(q);
    if (begin_bit > end_bit || end_bit > sizeof(K) * 8)
        throw std::invalid_argument("invalid radix bit range");
    if (n > UINT32_MAX) throw std::overflow_error("radix positions exceed 32 bits");
    if (!n) return gpu::mark();
    if (!keys_in || !keys_out || keys_in == keys_out || bool(values_in) != bool(values_out)
            || (values_in && values_in == values_out))
        throw std::invalid_argument("radix sort needs distinct input and output buffers");
    if (n == 1 || begin_bit == end_bit) {
        if (values_in) q.copy(values_in, values_out, n);
        return q.copy(keys_in, keys_out, n);
    }

    const unsigned passes = (end_bit - begin_bit + 3) / 4;
    const size_t slots = checked_mul(blocks(n), width);
    const size_t key_bytes = passes > 1 ? checked_bytes<K>(n) : 0;
    const size_t value_bytes = passes > 1 && values_in ? checked_bytes<uint32_t>(n) : 0;
    const size_t histogram = checked_add(key_bytes, value_bytes);
    const size_t count_bytes = checked_bytes<uint32_t>(checked_add(slots, partial_count(slots)));
    auto* base = scratch.ensure(checked_add(histogram, count_bytes));
    auto* keys_tmp = reinterpret_cast<K*>(base);
    auto* values_tmp = reinterpret_cast<uint32_t*>(base + key_bytes);
    auto* offsets = reinterpret_cast<uint32_t*>(base + histogram);

    sycl::event event;
    for (unsigned pass = 0; pass < passes; ++pass) {
        const unsigned bit = begin_bit + 4 * pass;
        const uint32_t mask = (1u << std::min(4u, end_bit - bit)) - 1u;
        // Choose the initial destination by parity so the final pass
        // always lands in caller storage without a device-to-device copy.
        const bool to_output = (passes - pass) % 2;
        K* keys = to_output ? keys_out : keys_tmp;
        uint32_t* values = values_in ? (to_output ? values_out : values_tmp) : nullptr;
        radix_pass<false>(q, keys_in, keys, values_in, values, n, offsets, bit, mask, descending);
        scan<false>(q, offsets + slots, offsets, offsets, slots, sycl::plus<uint32_t>(), 0u);
        event = radix_pass<true>(q, keys_in, keys, values_in, values, n, offsets, bit, mask, descending);
        keys_in = keys;
        values_in = values;
    }
    return event;
}

template <typename K>
sycl::event radix_sort_keys(sycl::queue& q, AlgorithmScratch& scratch, const K* in, K* out,
                            size_t n, unsigned begin_bit = 0, unsigned end_bit = sizeof(K) * 8,
                            bool descending = false) {
    return radix_sort_pairs(q, scratch, in, out, nullptr, nullptr, n, begin_bit, end_bit, descending);
}

} // namespace gpu
