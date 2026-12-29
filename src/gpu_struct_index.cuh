#pragma once
#include "common.cuh"
#ifdef GPUCC_SYCL
#include "gpu_algorithms.hpp"
#else
#include <cub/cub.cuh>
#endif

// ============================================================
// Vectorized 2-Pass Data-Parallel GPU Structural Indexer
// ============================================================
// Cuts global memory traffic from 47 B/tok (7 full-stream passes) -> ~10 B/tok (2 vectorized uint4 passes)
// and eliminates d_delta, d_is_eof, d_is_brace, d_eof_prefix (~1.5 GB VRAM saved!):
//   Pass 1 (1 B/tok):  uint4 16-tok/thread scan -> block brace delta/count + atomic EOF gather
//   Middle: scan tile totals, sort EOF positions and assign TU ranges and base depths
//   Pass 2: emit depths and compact brace positions with (TU, depth) keys
//   Pass 3: stable radix sort on braces only, then link adjacent matched pairs

static constexpr uint32_t IDX_THREADS = 256;
static constexpr uint32_t IDX_EPT     = 16;
static constexpr uint32_t IDX_TILE    = IDX_THREADS * IDX_EPT; // 4096 tokens/block

// Every brace level is at most the number of preceding braces. Reserve
// enough bits even for an unbalanced TU, without truncating either field.
inline unsigned idx_bits(uint32_t count) {
    unsigned bits = 0;
    for (uint32_t v = count ? count - 1 : 0; v; v >>= 1) ++bits;
    return bits;
}

#ifdef GPUCC_SYCL
inline void idx_block_reduce(sycl::nd_item<1> item,
#else
__global__ void k_idx_block_reduce(
#endif
    const uint8_t* __restrict__ d_kind,
    uint32_t total_tokens,
    int32_t* __restrict__ d_blk_delta,
    uint32_t* __restrict__ d_blk_bcnt,
    uint32_t* __restrict__ d_eof_idx,
    uint32_t* __restrict__ d_num_eofs,
    uint32_t eof_cap)
{
#ifdef GPUCC_SYCL
    uint32_t bid = item.get_group_linear_id(), lane = item.get_local_linear_id();
#else
    using BlockReduceI = cub::BlockReduce<int32_t, IDX_THREADS>;
    using BlockReduceU = cub::BlockReduce<uint32_t, IDX_THREADS>;
    __shared__ union {
        typename BlockReduceI::TempStorage ri;
        typename BlockReduceU::TempStorage ru;
    } s_tmp;

    uint32_t bid = blockIdx.x, lane = threadIdx.x;
#endif
    uint32_t base = bid * IDX_TILE + lane * IDX_EPT;
    if (base == 0) d_num_eofs[1] = d_kind[total_tokens - 1] == TK_EOF;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;

    if (base + IDX_EPT <= total_tokens) {
        gpu::Uint4 v = *(const gpu::Uint4*)(d_kind + base);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) {
                    uint32_t pos = gpu::atomic_add(d_num_eofs, 1u);
                    if (pos < eof_cap) d_eof_idx[pos] = base + wi * 4u + (uint32_t)b;
                }
            }
        }
    } else if (base < total_tokens) {
        uint32_t lim = total_tokens - base;
        for (uint32_t b = 0; b < lim; b++) {
            uint8_t k = d_kind[base + b];
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) {
                uint32_t pos = gpu::atomic_add(d_num_eofs, 1u);
                if (pos < eof_cap) d_eof_idx[pos] = base + b;
            }
        }
    }

#ifdef GPUCC_SYCL
    int32_t blk_delta = sycl::reduce_over_group(item.get_group(), my_delta, sycl::plus<int32_t>());
    uint32_t blk_bcnt = sycl::reduce_over_group(item.get_group(), my_bcnt, sycl::plus<uint32_t>());
#else
    int32_t blk_delta = BlockReduceI(s_tmp.ri).Sum(my_delta);
    __syncthreads();
    uint32_t blk_bcnt = BlockReduceU(s_tmp.ru).Sum(my_bcnt);
#endif
    if (lane == 0) {
        d_blk_delta[bid] = blk_delta;
        d_blk_bcnt[bid]  = blk_bcnt;
    }
}

#ifdef GPUCC_SYCL
inline void idx_fill_tu_and_base_depth(uint32_t t,
#else
__global__ void k_idx_fill_tu_and_base_depth(
#endif
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t num_tus,
    uint32_t total_tokens,
    const uint8_t* __restrict__ d_kind,
    const int32_t* __restrict__ d_blk_delta_pre,
    TuDesc* __restrict__ d_tus,
    int32_t* __restrict__ d_tu_base_depth)
{
#ifndef GPUCC_SYCL
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
#endif
    if (t >= num_tus) return;
    uint32_t start = (t == 0) ? 0u : (d_eof_idx[t - 1u] + 1u);
    uint32_t end   = d_eof_idx[t];
    d_tus[t].tok_start = start;
    d_tus[t].tok_count = (end >= start) ? (end - start + 1u) : 0u;

    int32_t d = 0;
    if (start < total_tokens) {
        uint32_t bid = start >> 12;
        d = d_blk_delta_pre[bid];
        uint32_t b0 = bid << 12;
        for (uint32_t i = b0; i < start; i++) {
            uint8_t k = d_kind[i];
            if (k == TK_LBRACE) d++;
            else if (k == TK_RBRACE) d--;
        }
    }
    d_tu_base_depth[t] = d;
}

struct IdxTileStorage {
    alignas(16) int32_t depth[IDX_TILE];
    uint32_t tu0, has_eof, brace_base;
    int32_t depth_base, tu_depth;
};

template <typename KeyT>
#ifdef GPUCC_SYCL
inline void idx_fused_emit(sycl::nd_item<1> item, IdxTileStorage& tile,
#else
__global__ void k_idx_fused_emit(
#endif
    const uint8_t* __restrict__ d_kind,
    uint32_t total_tokens,
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t num_tus,
    const int32_t* __restrict__ d_blk_delta_pre,
    const uint32_t* __restrict__ d_blk_bcnt_pre,
    const int32_t* __restrict__ d_tu_base_depth,
    int32_t* __restrict__ d_depth,
    uint32_t* __restrict__ d_match,
    KeyT* __restrict__ d_keys_in,
    uint32_t* __restrict__ d_vals_in,
    unsigned depth_bits)
{
#ifdef GPUCC_SYCL
    uint32_t bid = item.get_group_linear_id(), lane = item.get_local_linear_id();
#else
    using BlockScanI = cub::BlockScan<int32_t, IDX_THREADS>;
    using BlockScanU = cub::BlockScan<uint32_t, IDX_THREADS>;
    __shared__ union {
        typename BlockScanI::TempStorage si;
        typename BlockScanU::TempStorage su;
    } s_tmp;
    __shared__ IdxTileStorage tile;
    uint32_t bid = blockIdx.x, lane = threadIdx.x;
#endif
    uint32_t block_base = bid * IDX_TILE;
    if (block_base >= total_tokens) return;
    uint32_t block_end = block_base + IDX_TILE;
    if (block_end > total_tokens) block_end = total_tokens;
    uint32_t block_len = block_end - block_base;

    if (lane == 0) {
        // Binary search first EOF >= block_base -> exact TU index at block_base!
        uint32_t lo = 0, hi = num_tus;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (d_eof_idx[mid] < block_base) lo = mid + 1u;
            else hi = mid;
        }
        tile.tu0 = lo;
        tile.has_eof = lo < num_tus && d_eof_idx[lo] < block_end;
        tile.depth_base = d_blk_delta_pre[bid];
        tile.brace_base = d_blk_bcnt_pre[bid];
        tile.tu_depth = (lo < num_tus) ? d_tu_base_depth[lo] : 0;
    }
#ifdef GPUCC_SYCL
    gpu::barrier(item);
#else
    __syncthreads();
#endif

    uint32_t tbase = block_base + lane * IDX_EPT;
    uint8_t  ks[IDX_EPT];
    uint32_t tcnt = 0;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;
    uint32_t my_eofs  = 0;

    if (tbase + IDX_EPT <= total_tokens) {
        tcnt = IDX_EPT;
        gpu::Uint4 v = *(const gpu::Uint4*)(d_kind + tbase);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                ks[wi * 4 + b] = k;
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) { my_eofs++; }
            }
        }
    } else if (tbase < total_tokens) {
        tcnt = total_tokens - tbase;
        for (uint32_t b = 0; b < tcnt; b++) {
            uint8_t k = d_kind[tbase + b];
            ks[b] = k;
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) { my_eofs++; }
        }
    }

    int32_t  t_d_off = 0;
    uint32_t t_b_off = 0;
    uint32_t t_e_off = 0;
#ifdef GPUCC_SYCL
    t_d_off = sycl::exclusive_scan_over_group(item.get_group(), my_delta, sycl::plus<int32_t>());
    t_b_off = sycl::exclusive_scan_over_group(item.get_group(), my_bcnt, sycl::plus<uint32_t>());
    if (tile.has_eof)
        t_e_off = sycl::exclusive_scan_over_group(item.get_group(), my_eofs, sycl::plus<uint32_t>());
#else
    BlockScanI(s_tmp.si).ExclusiveSum(my_delta, t_d_off);
    __syncthreads();
    BlockScanU(s_tmp.su).ExclusiveSum(my_bcnt, t_b_off);
    if (tile.has_eof) {
        __syncthreads();
        BlockScanU(s_tmp.su).ExclusiveSum(my_eofs, t_e_off);
    }
#endif
    int32_t  raw_d = tile.depth_base + t_d_off;
    uint32_t bpos  = tile.brace_base + t_b_off;
    uint32_t cur_tu = tile.tu0 + t_e_off;
    int32_t  tu_bd  = tile.has_eof ? ((cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0) : tile.tu_depth;
    uint32_t lbase  = lane * IDX_EPT;

    for (uint32_t b = 0; b < tcnt; b++) {
        uint8_t k = ks[b];
        int32_t norm_d = raw_d - tu_bd;
        tile.depth[lbase + b] = norm_d;
        if (k == TK_LBRACE || k == TK_RBRACE) {
            int32_t kd = (k == TK_RBRACE) ? (norm_d - 1) : norm_d;
            if (kd < 0) kd = 0;
            d_keys_in[bpos] = (KeyT(cur_tu) << depth_bits) | uint32_t(kd);
            d_vals_in[bpos] = tbase + b;
            bpos++;
            raw_d += (k == TK_LBRACE) ? 1 : -1;
        } else if (k == TK_EOF && tile.has_eof) {
            cur_tu++;
            tu_bd = (cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0;
        }
    }
#ifdef GPUCC_SYCL
    gpu::barrier(item);
    for (uint32_t i = lane; i < block_len; i += IDX_THREADS) {
        d_depth[block_base + i] = tile.depth[i];
        d_match[block_base + i] = UINT32_MAX;
    }
#else
    __syncthreads();
    uint32_t n4 = block_len >> 2;
    const int4* sd4 = (const int4*)tile.depth;
    int4*       gd4 = (int4*)(d_depth + block_base);
    uint4*      gm4 = (uint4*)(d_match + block_base);
    uint4       ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = threadIdx.x; i < n4; i += IDX_THREADS) {
        gd4[i] = sd4[i];
        gm4[i] = ff4;
    }
    for (uint32_t i = (n4 << 2) + threadIdx.x; i < block_len; i += IDX_THREADS) {
        d_depth[block_base + i] = tile.depth[i];
        d_match[block_base + i] = UINT32_MAX;
    }
#endif
}

template <typename KeyT>
#ifdef GPUCC_SYCL
inline void idx_link_matched_braces(uint32_t i,
#else
__global__ void k_link_matched_braces(
#endif
    const KeyT* __restrict__ d_sorted_keys,
    const uint32_t* __restrict__ d_sorted_vals,
    uint32_t num_braces,
    const uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_match)
{
#ifndef GPUCC_SYCL
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
#endif
    if (i + 1 >= num_braces) return;
    if (d_sorted_keys[i] == d_sorted_keys[i + 1]) {
        uint32_t a = d_sorted_vals[i];
        uint32_t b = d_sorted_vals[i + 1];
        if (d_kind[a] == TK_LBRACE && d_kind[b] == TK_RBRACE) {
            d_match[a] = b;
            d_match[b] = a;
        }
    }
}

inline void idx_check_stream(const TokenStreamSoA& ts, const TuDesc* tus, uint32_t count) {
    gpu::checked_offset(ts.total_tokens, 0x7fffffffu); // High bit marks a PCH reference.
    if (!count || count > ts.total_tokens || !tus || !ts.d_kind || !ts.d_depth || !ts.d_match)
        throw std::invalid_argument("invalid structural index input");
}

inline void idx_check_eofs(const uint32_t* status, uint32_t count) {
    if (status[0] != count || !status[1])
        throw std::runtime_error("structural index requires one trailing EOF per translation unit");
}

#ifdef GPUCC_SYCL
#include "gpu_struct_index_sycl.hpp"
#else
struct IdxDevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;
    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            cap = bytes;
        }
        return (T*)ptr;
    }
    void release() { if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; } }
};

struct GpuIdxCache {
    IdxDevBuf blk_delta, blk_delta_pre, blk_bcnt, blk_bcnt_pre;
    IdxDevBuf eof_raw, eof_sorted, num_eofs, tu_base_depth, cub_tmp;
    IdxDevBuf keys_in, keys_out, vals_in, vals_out, sort_tmp;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    void init_events() {
        if (!e0) CUDA_CHECK(cudaEventCreate(&e0));
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
    }
    void release_all() {
        blk_delta.release(); blk_delta_pre.release(); blk_bcnt.release(); blk_bcnt_pre.release();
        eof_raw.release(); eof_sorted.release(); num_eofs.release(); tu_base_depth.release(); cub_tmp.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release(); sort_tmp.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
    }
};
static GpuIdxCache g_idx_cache;
inline void idx_release_cache() { g_idx_cache.release_all(); }

inline void run_gpu_structural_indexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_ms)
{
    uint32_t N = ts.total_tokens;
    if (N == 0) { out_ms = 0; return; }

    idx_check_stream(ts, d_tus, num_tus);
    GpuIdxCache& I = g_idx_cache;
    I.init_events();

    uint32_t num_blocks = (N + IDX_TILE - 1u) / IDX_TILE;
    uint32_t eof_cap    = num_tus;

    int32_t*  d_blk_delta     = I.blk_delta.ensure<int32_t>(num_blocks + 1u);
    int32_t*  d_blk_delta_pre = I.blk_delta_pre.ensure<int32_t>(num_blocks + 1u);
    uint32_t* d_blk_bcnt      = I.blk_bcnt.ensure<uint32_t>(num_blocks + 1u);
    uint32_t* d_blk_bcnt_pre  = I.blk_bcnt_pre.ensure<uint32_t>(num_blocks + 1u);
    uint32_t* d_eof_raw       = I.eof_raw.ensure<uint32_t>(eof_cap);
    uint32_t* d_eof_sorted    = I.eof_sorted.ensure<uint32_t>(eof_cap);
    uint32_t* d_num_eofs      = I.num_eofs.ensure<uint32_t>(2u);
    int32_t*  d_tu_base_depth = I.tu_base_depth.ensure<int32_t>(num_tus + 1u);

    size_t tb1 = 0, tb2 = 0, tb3 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb1, d_blk_delta, d_blk_delta_pre, num_blocks + 1u));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb2, d_blk_bcnt,  d_blk_bcnt_pre,  num_blocks + 1u));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, tb3, d_eof_raw, d_eof_sorted, eof_cap));
    size_t tb = tb1;
    if (tb2 > tb) tb = tb2;
    if (tb3 > tb) tb = tb3;
    void* d_temp = I.cub_tmp.ensure<uint8_t>(tb + 16u);

    CUDA_CHECK(cudaEventRecord(I.e0));
    CUDA_CHECK(cudaMemset(d_num_eofs, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_blk_delta + num_blocks, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_blk_bcnt  + num_blocks, 0, sizeof(uint32_t)));

    // Pass 1 (1 B/tok): uint4 scan -> block aggregates + atomic EOF gather!
    k_idx_block_reduce<<<num_blocks, IDX_THREADS>>>(
        ts.d_kind, N, d_blk_delta, d_blk_bcnt, d_eof_raw, d_num_eofs, eof_cap);

    // Middle (<0.05ms): scan block aggregates + sort EOF indices + compute TU base depths!
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_temp, tb1, d_blk_delta, d_blk_delta_pre, num_blocks + 1u));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_temp, tb2, d_blk_bcnt,  d_blk_bcnt_pre,  num_blocks + 1u));

    uint32_t eof_status[2], num_braces = 0;
    CUDA_CHECK(cudaMemcpy(eof_status, d_num_eofs, sizeof(eof_status), cudaMemcpyDeviceToHost));
    idx_check_eofs(eof_status, num_tus);
    CUDA_CHECK(cudaMemcpy(&num_braces, d_blk_bcnt_pre + num_blocks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t* d_eofs_final = d_eof_raw;
    if (num_tus > 1u) {
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_temp, tb3, d_eof_raw, d_eof_sorted, num_tus));
        d_eofs_final = d_eof_sorted;
    }

    k_idx_fill_tu_and_base_depth<<<(num_tus + 63u) / 64u, 64u>>>(
        d_eofs_final, num_tus, N, ts.d_kind, d_blk_delta_pre, d_tus, d_tu_base_depth);

    const unsigned depth_bits = idx_bits(num_braces);
    const unsigned key_bits = depth_bits + idx_bits(num_tus);
    auto emit_and_link = [&](auto key) {
        using Key = decltype(key);
        Key* keys = I.keys_in.ensure<Key>(num_braces);
        auto vals = I.vals_in.ensure<uint32_t>(num_braces);
        k_idx_fused_emit<Key><<<num_blocks, IDX_THREADS>>>(
            ts.d_kind, N, d_eofs_final, num_tus, d_blk_delta_pre, d_blk_bcnt_pre,
            d_tu_base_depth, ts.d_depth, ts.d_match, keys, vals, depth_bits);
        if (num_braces < 2u) return;
        Key* sorted_keys = I.keys_out.ensure<Key>(num_braces);
        auto sorted_vals = I.vals_out.ensure<uint32_t>(num_braces);
        size_t temp_size = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, temp_size, keys, sorted_keys,
                   vals, sorted_vals, num_braces, 0, key_bits));
        auto temp = I.sort_tmp.ensure<uint8_t>(temp_size + 16u);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, temp_size, keys, sorted_keys,
                   vals, sorted_vals, num_braces, 0, key_bits));
        k_link_matched_braces<Key><<<(num_braces + 255u) / 256u, 256u>>>(
            sorted_keys, sorted_vals, num_braces, ts.d_kind, ts.d_match);
    };
    if (key_bits <= 32) emit_and_link(uint32_t{});
    else emit_and_link(uint64_t{});

    CUDA_CHECK(cudaEventRecord(I.e1));
    CUDA_CHECK(cudaEventSynchronize(I.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.e0, I.e1));
    out_ms = ms;
}
#endif
