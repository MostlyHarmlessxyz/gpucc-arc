#pragma once
#include "gpu_pp_vfs.cuh"
#include "gpu_pp_conditions.hpp"
#include "gpu_pp_split.cuh"
#include "gpu_algorithms.hpp"

namespace gpu::pp {

class Conditions;

// Pass 0 runs once for the uploaded VFS. Only tables used by the template
// and TU passes live in the cache. Per-chunk and tile workspaces are transient.
struct Index {
    DeviceBuffer<VfsDirEntry> dirs;
    DeviceBuffer<IfBcInst> conditions;
    DeviceBuffer<uint32_t> first, last, base_line, predefs, global_bloom, gap_count, gap_offset;
    DeviceBuffer<uint8_t> pure_guard;
    DeviceBuffer<VfsMacroDef> defs;
    DeviceBuffer<VfsMacroParam> params;
    DeviceBuffer<VfsNrSeg> segments;
    DeviceBuffer<char> text;
    DeviceBuffer<VfsSubChunk> subchunks;
    uint32_t n_dirs = 0, n_predefs = 0, n_gaps = 0;

    void build(const GpuVfs& vfs, AlgorithmScratch& scratch);

private:
    static uint32_t prefix(AlgorithmScratch& scratch, uint32_t* counts, uint32_t* offsets, size_t n) {
        queue().fill(counts + n, 0u, 1);
        exclusive_scan(queue(), scratch, counts, offsets, n + 1);
        uint32_t total;
        gpu::memcpy(&total, offsets + n, sizeof(total));
        return total;
    }

    void macros(const GpuVfs& vfs, const int32_t* owner, uint32_t* undef, uint32_t* heavy);
    void split(const GpuVfs& vfs, AlgorithmScratch& scratch, const int32_t* owner,
               const uint32_t* heavy, const uint8_t* states, const uint32_t* lines);
};

inline void Index::build(const GpuVfs& vfs, AlgorithmScratch& scratch) {
    // The high bit of a cut position denotes a heavy-macro fragment.
    checked_offset(vfs.data_size, 0x7fffffffu);
    const uint32_t chunks = std::max(1u, (vfs.data_size + VFS_DFA_CHUNK - 1) / VFS_DFA_CHUNK);
    DeviceBuffer<uint32_t> lines;
    DeviceBuffer<uint8_t> states;
    DeviceBuffer<int32_t> owner;
    auto& q = queue();
    {
        DeviceBuffer<uint64_t> transitions;
        DeviceBuffer<uint32_t> counts, offsets, keys;
        transitions.ensure(chunks);
        lines.ensure(chunks + 1);
        states.ensure(chunks);
        counts.ensure(chunks + 1);
        offsets.ensure(chunks + 1);
        k_vfs_dfa_reduce(vfs.d_data, vfs.data_size, transitions.data(), lines.data(), chunks);
        exclusive_scan(q, scratch, transitions.data(), transitions.data(), chunks, DfaComposeOp{}, DFA_IDENTITY);
        q.fill(lines.data() + chunks, 0u, 1);
        exclusive_scan(q, scratch, lines.data(), lines.data(), chunks + 1);
        k_vfs_dir_count(vfs.d_data, vfs.data_size, transitions.data(), lines.data(),
                        counts.data(), states.data(), chunks);
        n_dirs = prefix(scratch, counts.data(), offsets.data(), chunks);
        n_gaps = checked_offset(checked_add(n_dirs, vfs.num_files));
        const size_t n = size_t(n_dirs) + 1;
        const size_t files = size_t(vfs.num_files) + 1;
        dirs.ensure(n);
        keys.ensure(n);
        owner.ensure(n);
        first.ensure(files);
        last.ensure(files);
        base_line.ensure(files);
        pure_guard.ensure(files);
        k_vfs_dir_emit(vfs.d_data, vfs.data_size, transitions.data(), lines.data(), counts.data(),
                       offsets.data(), chunks, dirs.data(), keys.data());
        k_vfs_map_file_dirs(vfs.d_files, vfs.num_files, keys.data(), n_dirs, lines.data(),
                            vfs.d_data, first.data(), last.data(), base_line.data());
        gpu::wait(k_vfs_dir_owner(vfs.d_files, vfs.num_files, keys.data(), n_dirs, owner.data()));
    }
    DeviceBuffer<uint32_t> undef, heavy;
    undef.ensure(PP_UBLOOM_WORDS);
    heavy.ensure(PP_HBLOOM_WORDS);
    macros(vfs, owner.data(), undef.data(), heavy.data());
    k_vfs_classify_gaps(vfs, dirs.data(), owner.data(), first.data(), n_dirs, global_bloom.data(), heavy.data());
    split(vfs, scratch, owner.data(), heavy.data(), states.data(), lines.data());
    gpu::wait(k_vfs_link_if_and_guards(vfs, dirs.data(), first.data(), last.data(), undef.data(), pure_guard.data()));

    // Fold only after include-guard detection. A negative global Bloom
    // lookup rules out a definition in every file and on the command line.
    const size_t slots = checked_mul(n_dirs, max_terms);
    if (!slots || checked_bytes<IfBcInst>(slots) > std::min(caps().max_alloc_bytes,
                                                            memory_budget().available_bytes / 8)) return;
    auto* code = conditions.ensure(slots);
    auto* entries = dirs.data();
    auto* bloom = global_bloom.data();
    KernelTimer::record(q.parallel_for<Conditions>(sycl::range<1>(n_dirs), [=](sycl::id<1> id) {
        auto& dir = entries[id[0]];
        if (dir.kind == DIR_IFDEF || dir.kind == DIR_IFNDEF) {
            if (!bloom_test(bloom, PP_GBLOOM_MASK, dir.arg_hash))
                dir.kind = dir.kind == DIR_IFDEF ? DIR_IF_0 : DIR_IF_1;
        } else if (dir.kind == DIR_IF || dir.kind == DIR_ELIF) {
            const uint32_t off = uint32_t(id[0] * max_terms);
            dir.macro_def_id = dir._pad[0] && compile_condition(dir, vfs.d_data, code + off)
                               ? off : UINT32_MAX;
        }
    }));
}

inline void Index::macros(const GpuVfs& vfs, const int32_t* owner, uint32_t* undef, uint32_t* heavy) {
    auto& q = queue();
    DeviceBuffer<uint32_t> counters;
    auto* c = counters.ensure(4);
    // Each CLI definition takes at least "#define x" and a separator.
    const uint32_t max_predefs = vfs.predefs_len / 10 + 1;
    const uint32_t max_defs = checked_offset(checked_add(n_dirs, max_predefs));
    uint32_t max_params = checked_offset(checked_mul(max_defs, 2));
    // Avoid duplicating a large source when it has few directives. Allow
    // one 256-byte chunk per directive initially and grow on demand.
    const size_t estimate = std::min<size_t>(vfs.data_size, checked_mul(n_dirs, VFS_DFA_CHUNK));
    uint32_t max_text = checked_offset(checked_add(checked_add(estimate, vfs.predefs_len), 65536));
    predefs.ensure(max_predefs);
    defs.ensure(max_defs);
    global_bloom.ensure(PP_GBLOOM_WORDS);
    uint32_t used[4];
    for (;;) {
        params.ensure(max_params);
        text.ensure(size_t(max_text) + 16);
        q.fill(c, 0u, 4);
        q.fill(global_bloom.data(), 0u, PP_GBLOOM_WORDS);
        q.fill(undef, 0u, PP_UBLOOM_WORDS);
        k_vfs_predecode_dirs(vfs, dirs.data(), owner, n_dirs, defs.data(), c, max_defs,
                             params.data(), c + 1, max_params, text.data(), c + 2, max_text,
                             global_bloom.data(), undef);
        k_vfs_parse_predefs(vfs.d_predefs, vfs.predefs_len, defs.data(), c, max_defs,
                            params.data(), c + 1, max_params, text.data(), c + 2, max_text,
                            global_bloom.data(), predefs.data(), c + 3, max_predefs);
        gpu::memcpy(used, c, sizeof(used));
        if (used[0] > max_defs || used[3] > max_predefs)
            throw std::overflow_error("VFS macro definition count exceeds capacity");
        if (used[1] == UINT32_MAX)
            throw std::overflow_error("VFS macro parameter limit exceeded");
        if (used[2] == UINT32_MAX)
            throw std::overflow_error("VFS macro text exceeds 32-bit offsets");
        if (used[1] <= max_params && used[2] <= max_text) break;
        // No consumer has seen the incomplete definitions. Rebuild them
        // using the observed high-water marks before classifying any macro.
        max_params = std::max(max_params, used[1]);
        max_text = std::max(max_text, used[2]);
    }
    n_predefs = used[3];
    q.fill(heavy, 0u, PP_HBLOOM_WORDS);
    const uint32_t count = used[0];
    if (!count) return;
    const uint32_t nseg = checked_offset(checked_add(checked_mul(count, 4), 4096));
    segments.ensure(nseg);
    q.fill(c, 0u, 1);
    k_vfs_classify_macros(defs.data(), count, params.data(), text.data(), global_bloom.data(),
                          heavy, segments.data(), c, nseg);
    DeviceBuffer<uint32_t> tmp;
    uint32_t* src = heavy;
    uint32_t* dst = tmp.ensure(PP_HBLOOM_WORDS);
    for (unsigned hop = 0; hop < 4; ++hop) {
        q.copy(src, dst, PP_HBLOOM_WORDS);
        k_vfs_propagate_heavy_macros(defs.data(), count, text.data(), src, dst);
        std::swap(src, dst);
    }
    gpu::synchronize();
}

inline void Index::split(const GpuVfs& vfs, AlgorithmScratch& scratch, const int32_t* owner,
                         const uint32_t* heavy, const uint8_t* states, const uint32_t* lines) {
    const uint32_t target = vfs.num_files > 400 || vfs.num_force_inc ? 1024u : 512u;
    const size_t gaps = size_t(n_gaps) + 1;
    DeviceBuffer<uint32_t> giant_ids, giant_count;
    gap_count.ensure(gaps);
    gap_offset.ensure(gaps);
    giant_ids.ensure(gaps);
    queue().fill(giant_count.ensure(1), 0u, 1);
    k_vfs_presplit_small_count(vfs, dirs.data(), owner, first.data(), last.data(), base_line.data(),
                               heavy, n_dirs, n_gaps, target, gap_count.data(), giant_ids.data(),
                               giant_count.data());
    uint32_t giants;
    gpu::memcpy(&giants, giant_count.data(), sizeof(giants));
    DeviceBuffer<uint32_t> tile_count, tile_offset, cut_count, cut_offset, flat;
    DeviceBuffer<GiantGapMeta> meta;
    DeviceBuffer<GiantTileDesc> desc;
    uint32_t tiles = 0;
    if (giants) {
        tile_count.ensure(size_t(giants) + 1);
        tile_offset.ensure(size_t(giants) + 1);
        meta.ensure(giants);
        k_vfs_giant_count_tiles(vfs, dirs.data(), owner, first.data(), last.data(), base_line.data(),
                                states, n_dirs, giant_ids.data(), giants, tile_count.data(), meta.data());
        tiles = prefix(scratch, tile_count.data(), tile_offset.data(), giants);
        DeviceBuffer<GiantTileScan> scans;
        DeviceBuffer<int> balance;
        DeviceBuffer<uint32_t> cuts;
        desc.ensure(tiles);
        scans.ensure(tiles);
        balance.ensure(tiles);
        cut_count.ensure(size_t(tiles) + 1);
        cut_offset.ensure(size_t(tiles) + 1);
        cuts.ensure(checked_mul(tiles, PP_MAX_TILE_CUTS));
        k_vfs_giant_build_tiles(giant_ids.data(), tile_count.data(), tile_offset.data(), meta.data(),
                                giants, desc.data());
        k_vfs_giant_tile_scan(vfs.d_data, states, global_bloom.data(), heavy, desc.data(),
                              meta.data(), tiles, scans.data());
        k_vfs_giant_reduce(tile_count.data(), tile_offset.data(), scans.data(), giants, target,
                           meta.data(), balance.data());
        k_vfs_giant_tile_split(vfs.d_data, states, heavy, desc.data(), meta.data(), balance.data(),
                               tiles, cut_count.data(), cuts.data());
        const uint32_t total = prefix(scratch, cut_count.data(), cut_offset.data(), tiles);
        flat.ensure(size_t(total) + 1);
        k_vfs_giant_compact_cuts(cut_count.data(), cut_offset.data(), cuts.data(), tiles, flat.data());
        k_vfs_giant_fill_gap_cnt(giant_ids.data(), tile_count.data(), tile_offset.data(), cut_offset.data(),
                                 giants, gap_count.data());
        gpu::synchronize();
    }
    const uint32_t pieces = prefix(scratch, gap_count.data(), gap_offset.data(), n_gaps);
    subchunks.ensure(size_t(pieces) + 1);
    k_vfs_presplit_small_emit(vfs, dirs.data(), owner, first.data(), last.data(), base_line.data(),
                              heavy, n_dirs, n_gaps, target, gap_offset.data(), subchunks.data());
    if (tiles)
        k_vfs_giant_tile_emit(vfs.d_data, lines, global_bloom.data(), desc.data(), meta.data(),
                              tile_count.data(), tile_offset.data(), cut_count.data(), cut_offset.data(),
                              flat.data(), gap_offset.data(), tiles, subchunks.data());
    gpu::synchronize();
}

} // namespace gpu::pp
