#pragma once
#include <memory>

namespace gpu::index {

class Reduce;
class FillTu;
template <class Key> class Emit;
template <class Key> class Link;

struct Cache {
    AlgorithmScratch scratch;
    DeviceBuffer<int32_t> deltas, tu_bases;
    DeviceBuffer<uint32_t> counts, eof_positions, sorted_eofs, eof_status;
    DeviceBuffer<uint8_t> keys, sorted_keys;
    DeviceBuffer<uint32_t> values, sorted_values;

    void run(TokenStreamSoA& ts, TuDesc* tus, uint32_t num_tus, double& ms) {
        auto& q = gpu::queue();
        const uint32_t n = ts.total_tokens;
        const uint32_t blocks = (n + IDX_TILE - 1) / IDX_TILE;
        const sycl::nd_range<1> range(size_t(blocks) * IDX_THREADS, IDX_THREADS);
        auto* delta = deltas.ensure(blocks + 1);
        auto* count = counts.ensure(blocks + 1);
        auto* raw = eof_positions.ensure(num_tus);
        auto* status = eof_status.ensure(2);
        auto* bases = tu_bases.ensure(num_tus);
        KernelTimer timer;
        q.fill(status, 0u, 1);
        q.fill(delta + blocks, int32_t(0), 1);
        q.fill(count + blocks, 0u, 1);
        KernelTimer::record(q.parallel_for<Reduce>(range, [=](sycl::nd_item<1> item) {
            idx_block_reduce(item, ts.d_kind, n, delta, count, raw, status, num_tus);
        }));
        exclusive_scan(q, scratch, delta, delta, blocks + 1);
        exclusive_scan(q, scratch, count, count, blocks + 1);
        uint32_t eof_info[2], braces;
        gpu::memcpy(eof_info, status, sizeof(eof_info));
        idx_check_eofs(eof_info, num_tus);
        gpu::memcpy(&braces, count + blocks, sizeof(braces));
        auto* eofs = raw;
        if (num_tus > 1) {
            eofs = sorted_eofs.ensure(num_tus);
            radix_sort_keys(q, scratch, raw, eofs, num_tus, 0, idx_bits(n));
        }
        KernelTimer::record(q.parallel_for<FillTu>(sycl::range<1>(num_tus), [=](sycl::id<1> id) {
            idx_fill_tu_and_base_depth(id[0], eofs, num_tus, n, ts.d_kind, delta, tus, bases);
        }));

        const unsigned depth_bits = idx_bits(braces);
        const unsigned key_bits = depth_bits + idx_bits(num_tus);
        SlmLayout layout(caps().local_mem_bytes);
        auto tile = layout.add<IdxTileStorage>(1);
        auto emit_and_link = [&](auto key) {
            using Key = decltype(key);
            auto* input = reinterpret_cast<Key*>(keys.ensure(checked_bytes<Key>(braces)));
            auto* positions = values.ensure(braces);
            KernelTimer::record(q.submit([&](sycl::handler& h) {
                auto storage = layout.allocate(h);
                h.parallel_for<Emit<Key>>(range, [=](sycl::nd_item<1> item) {
                    idx_fused_emit(item, *tile.get(storage), ts.d_kind, n, eofs, num_tus,
                                   delta, count, bases, ts.d_depth, ts.d_match, input, positions, depth_bits);
                });
            }));
            if (braces < 2) return;
            auto* output = reinterpret_cast<Key*>(sorted_keys.ensure(checked_bytes<Key>(braces)));
            auto* sorted = sorted_values.ensure(braces);
            radix_sort_pairs(q, scratch, input, output, positions, sorted, braces, 0, key_bits);
            KernelTimer::record(q.parallel_for<Link<Key>>(sycl::range<1>(braces - 1),
                    [=](sycl::id<1> id) {
                idx_link_matched_braces(id[0], output, sorted, braces, ts.d_kind, ts.d_match);
            }));
        };
        if (key_bits <= 32) emit_and_link(uint32_t{});
        else emit_and_link(uint64_t{});
        ms = timer.finish();
    }
};

inline std::unique_ptr<Cache> cache;

} // namespace gpu::index

inline void idx_release_cache() { gpu::index::cache.reset(); }

inline void run_gpu_structural_indexer(TokenStreamSoA& ts, TuDesc* tus, uint32_t num_tus, double& ms) {
    ms = 0;
    if (!ts.total_tokens) return;
    idx_check_stream(ts, tus, num_tus);
    auto& cache = gpu::index::cache;
    try {
        if (!cache) cache = std::make_unique<gpu::index::Cache>();
        cache->run(ts, tus, num_tus, ms);
    } catch (...) {
        idx_release_cache();
        throw;
    }
}
