#pragma once
#include "gpu_pp_expand.cuh"

// ============================================================
// Pass 0 Kernels (Run ONCE per invocation across entire VFS!)
// ============================================================
// CUDA kernels and SYCL launchers share the same per-item bodies. Only the
// two coalesced chunk scans need work-group local storage and a barrier.
#ifdef GPUCC_SYCL
namespace gpu {
#define GPUCC_VFS_KERNEL inline sycl::event
#else
#define GPUCC_VFS_KERNEL __global__ void
#endif

class VfsDfaReduce;
class VfsDirCount;
class VfsDirEmit;
class VfsMapFileDirs;
class VfsDirOwner;
class VfsPredecodeDirs;
class VfsParsePredefs;
class VfsClassifyMacros;
class VfsPropagateHeavyMacros;
class VfsClassifyGaps;
class VfsLinkIfAndGuards;

#ifdef GPUCC_SYCL
template <class Kernel, class Body>
inline sycl::event vfs_for(uint32_t count, Body body) {
    if (!count) return gpu::mark();
    if constexpr (std::is_same_v<Kernel, VfsParsePredefs>) {
        return gpu::KernelTimer::record(gpu::queue().single_task<Kernel>([=] { body(0); }));
    } else {
        return gpu::KernelTimer::record(gpu::queue().parallel_for<Kernel>(sycl::nd_range<1>(gpu::align_up(count, 64), 64),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t i = it.get_global_linear_id();
            if (i < count) body(static_cast<uint32_t>(i));
        }));
    }
}
#else
template <class Kernel, class Body>
GPUCC_INLINE void vfs_for(uint32_t count, Body body) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) body(i);
}
#endif

static constexpr uint32_t VFS_GROUP_CHUNKS = 64;
static constexpr uint32_t VFS_GROUP_BYTES = VFS_GROUP_CHUNKS * VFS_DFA_CHUNK;

template <class Body, class Barrier>
GPUCC_INLINE void vfs_process_chunks(const char* data, uint32_t n, uint32_t count,
                                     uint32_t block, uint32_t lane, uint32_t* words,
                                     Body body, Barrier barrier) {
    const uint32_t base = block * VFS_GROUP_BYTES;
    uint32_t rem = base < n ? n - base : 0;
    if (rem > VFS_GROUP_BYTES) rem = VFS_GROUP_BYTES;
    const uint32_t full = rem / 4;
    for (uint32_t w = lane; w < full; w += VFS_GROUP_CHUNKS)
        words[w] = reinterpret_cast<const uint32_t*>(data + base)[w];
    if (!lane && rem % 4) {
        uint32_t tail = 0;
        for (uint32_t k = 0; k < rem % 4; ++k)
            tail |= uint32_t((unsigned char)data[base + full * 4 + k]) << (k * 8);
        words[full] = tail;
    }
    barrier();

    const uint32_t cid = block * VFS_GROUP_CHUNKS + lane;
    if (cid >= count) return;
    const uint32_t start = cid * VFS_DFA_CHUNK;
    const uint32_t left = start < n ? n - start : 0;
    const auto* chunk = reinterpret_cast<const unsigned char*>(words) + lane * VFS_DFA_CHUNK;
    body(cid, chunk, left < VFS_DFA_CHUNK ? left : VFS_DFA_CHUNK);
}

#ifdef GPUCC_SYCL
template <class Kernel, class Body>
inline sycl::event vfs_for_chunks(const char* data, uint32_t n, uint32_t count, Body body) {
    if (!count) return gpu::mark();
    const sycl::nd_range<1> range(gpu::align_up(count, VFS_GROUP_CHUNKS), VFS_GROUP_CHUNKS);
    SlmLayout layout(caps().local_mem_bytes);
    const auto buffer = layout.add<uint32_t>(VFS_GROUP_BYTES / sizeof(uint32_t), alignof(uint64_t));
    return gpu::KernelTimer::record(gpu::queue().submit([&](sycl::handler& h) {
        auto slm = layout.allocate(h);
        h.parallel_for<Kernel>(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            vfs_process_chunks(data, n, count, it.get_group_linear_id(), it.get_local_linear_id(),
                               buffer.get(slm), body, [&] { gpu::barrier(it); });
        });
    }));
}
#else
template <class Kernel, class Body>
GPUCC_INLINE void vfs_for_chunks(const char* data, uint32_t n, uint32_t count, Body body) {
    __shared__ uint64_t words[VFS_GROUP_BYTES / sizeof(uint64_t)];
    vfs_process_chunks(data, n, count, blockIdx.x, threadIdx.x,
                       reinterpret_cast<uint32_t*>(words), body, [] { __syncthreads(); });
}
#endif

GPUCC_VFS_KERNEL k_vfs_dfa_reduce(
    const char* __restrict__ data, uint32_t n,
    uint64_t* __restrict__ chunk_trans,
    uint32_t* __restrict__ chunk_nl,
    uint32_t num_chunks)
{
    return vfs_for_chunks<VfsDfaReduce>(data, n, num_chunks,
            [=](uint32_t cid, const unsigned char* chunk, uint32_t len) {
        DfaComposeOp op;
        uint64_t acc = DFA_IDENTITY;
        uint32_t nl = 0;
        bool prev_def = false;
        for (uint32_t i = 0; i < len; i++) {
            unsigned char c = chunk[i];
            if (c > '\\' || (c != '/' && c != '*' && c != '"' && c != '\'' && c != '\\' && c != '\n' && c != '\0')) {
                if (!prev_def) {
                    acc = op(acc, dfa_char_trans(c));
                    prev_def = true;
                }
            } else {
                acc = op(acc, dfa_char_trans(c));
                prev_def = false;
                if (c == '\n') nl++;
            }
        }
        chunk_trans[cid] = acc;
        chunk_nl[cid] = nl;
    });
}

GPUCC_INLINE uint32_t vfs_scan_chunk_dirs(
    const char* __restrict__ data, uint32_t n,
    uint32_t cid, uint8_t entry_st, uint32_t entry_nl,
    bool emit, uint32_t out_base,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t e = n - s < VFS_DFA_CHUNK ? n : s + VFS_DFA_CHUNK;

    uint8_t st = entry_st;
    uint32_t nl = entry_nl;
    uint32_t cnt = 0;

    for (uint32_t i = s; i < e; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = i;
            bool ok = true;
            while (ls > 0) {
                char prev = data[ls - 1];
                if (prev == '\n' || prev == '\0') break;
                if (prev != ' ' && prev != '\t') { ok = false; break; }
                ls--;
            }
            if (ok && ls >= 2 && data[ls - 1] == '\n' && data[ls - 2] == '\\') ok = false;
            if (ok) {
                if (emit) {
                    uint32_t end_p = i + 1;
                    uint32_t end_nl = nl;
                    bool in_bcom = false, in_str = false, in_chr = false;
                    while (end_p < n && data[end_p] != '\0') {
                        char ch = data[end_p];
                        if (in_bcom) {
                            if (ch == '\n') end_nl++;
                            if (ch == '*' && end_p + 1 < n && data[end_p + 1] == '/') { in_bcom = false; end_p += 2; continue; }
                            end_p++; continue;
                        }
                        if (ch == '\\' && end_p + 1 < n && data[end_p + 1] == '\n') { end_nl++; end_p += 2; continue; }
                        if (ch == '\n') { end_nl++; end_p++; break; }
                        if (!in_str && !in_chr) {
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '*') { in_bcom = true; end_p += 2; continue; }
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '/') {
                                end_p += 2;
                                while (end_p < n && data[end_p] != '\n' && data[end_p] != '\0') {
                                    if (data[end_p] == '\\' && end_p + 1 < n && data[end_p + 1] == '\n') { end_nl++; end_p += 2; }
                                    else end_p++;
                                }
                                if (end_p < n && data[end_p] == '\n') { end_nl++; end_p++; }
                                break;
                            }
                            if (ch == '"') in_str = true;
                            else if (ch == '\'') in_chr = true;
                        } else if (in_str) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '"') in_str = false;
                        } else if (in_chr) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '\'') in_chr = false;
                        }
                        end_p++;
                    }
                    uint32_t idx = out_base + cnt;
                    VfsDirEntry d{};
                    d.global_start = ls;
                    d.global_hash  = i;
                    d.global_end   = end_p;
                    d.global_nl    = nl;
                    d.end_global_nl = end_nl;
                    d.resolved_fid = -1;
                    d.macro_def_id = UINT32_MAX;
                    out_dirs[idx] = d;
                    out_keys[idx] = ls;
                }
                cnt++;
            }
        }
        st = dfa_apply(dfa_char_trans(c), st);
        if (c == '\n') nl++;
    }
    return cnt;
}

GPUCC_VFS_KERNEL k_vfs_dir_count(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    uint32_t* __restrict__ chunk_dcnt,
    uint8_t* __restrict__ chunk_st_out,
    uint32_t num_chunks)
{
    return vfs_for_chunks<VfsDirCount>(data, n, num_chunks,
            [=](uint32_t cid, const unsigned char* chunk, uint32_t len) {
        uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
        chunk_st_out[cid] = st;

        // Reject full chunks without '#' before running the directive scanner.
        if (len == VFS_DFA_CHUNK) {
            const uint64_t* w64 = reinterpret_cast<const uint64_t*>(chunk);
            uint64_t has_h = 0ULL;
            for (uint32_t k = 0; k < 32u; k++) {
                uint64_t x = w64[k] ^ 0x2323232323232323ULL; // '#'
                has_h |= (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
            }
            if (has_h == 0ULL) {
                chunk_dcnt[cid] = 0u;
                return;
            }
        }
        chunk_dcnt[cid] = vfs_scan_chunk_dirs(data, n, cid, st, chunk_nl_pre[cid],
                                              false, 0, nullptr, nullptr);
    });
}

GPUCC_VFS_KERNEL k_vfs_dir_emit(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    const uint32_t* __restrict__ chunk_dcnt,
    const uint32_t* __restrict__ chunk_doff,
    uint32_t num_chunks,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    return vfs_for<VfsDirEmit>(num_chunks, [=](uint32_t cid) {
        if (chunk_dcnt[cid] == 0u) return; // Skip ~95% of chunks in 1 instruction!
        uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
        vfs_scan_chunk_dirs(data, n, cid, st, chunk_nl_pre[cid], true, chunk_doff[cid], out_dirs, out_keys);
    });
}

GPUCC_VFS_KERNEL k_vfs_map_file_dirs(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    const uint32_t* __restrict__ chunk_nl_pre,
    const char* __restrict__ data,
    uint32_t* __restrict__ file_dir_start,
    uint32_t* __restrict__ file_dir_end,
    uint32_t* __restrict__ file_base_nl)
{
    return vfs_for<VfsMapFileDirs>(num_files, [=](uint32_t fid) {
        uint32_t lo_off = files[fid].data_off;
        uint32_t hi_off = lo_off + files[fid].data_len;

        uint32_t l = 0, r = total_dirs;
        while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < lo_off) l = m + 1; else r = m; }
        uint32_t ds = l;
        r = total_dirs;
        while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < hi_off) l = m + 1; else r = m; }
        file_dir_start[fid] = ds;
        file_dir_end[fid]   = l;

        uint32_t cid = lo_off / VFS_DFA_CHUNK;
        uint32_t nl = chunk_nl_pre[cid];
        for (uint32_t i = cid * VFS_DFA_CHUNK; i < lo_off; i++) if (data[i] == '\n') nl++;
        file_base_nl[fid] = nl;
    });
}

GPUCC_VFS_KERNEL k_vfs_dir_owner(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    int32_t* __restrict__ dir_owner_fid)
{
    return vfs_for<VfsDirOwner>(total_dirs, [=](uint32_t did) {
        uint32_t key = dir_keys[did];
        uint32_t l = 0, r = num_files;
        while (l < r) {
            uint32_t m = (l + r) >> 1;
            if (files[m].data_off + files[m].data_len <= key) l = m + 1;
            else r = m;
        }
        int32_t fid = -1;
        if (l < num_files && key >= files[l].data_off && key < files[l].data_off + files[l].data_len) {
            fid = (int32_t)l;
        }
        dir_owner_fid[did] = fid;
    });
}

// Count the full requirement even after a pool fills. The host can retry
// with larger buffers. Saturation prevents a wraparound into live entries.
GPUCC_INLINE uint32_t vfs_reserve(uint32_t* counter, uint64_t size, uint32_t capacity) {
    uint32_t used = gpu::atomic_add(counter, 0u);
    while (used != UINT32_MAX) {
        uint32_t next = size < UINT32_MAX - used ? used + uint32_t(size) : UINT32_MAX;
        uint32_t seen = gpu::atomic_cas(counter, used, next);
        if (seen == used) return next != UINT32_MAX && next <= capacity ? used : UINT32_MAX;
        used = seen;
    }
    return UINT32_MAX;
}

// Parse one #define line into the shared VfsMacroDef pool (stack-lean, thread-safe!)
GPUCC_NOINLINE uint32_t vfs_parse_define_shared(
    const char* raw, uint32_t rlen,
    VfsMacroDef* d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* d_params, uint32_t* d_num_params, uint32_t max_params,
    char* d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* d_global_macro_bloom)
{
    // Fast-path: 92% of #defines have no '/' or '\' -> parse directly out of `raw` (ZERO local stack copy!)
    bool need_strip = false;
    for (uint32_t i = 0; i < rlen; i++) {
        char ch = raw[i];
        if (ch == '/' || ch == '\\') { need_strip = true; break; }
    }
    const char* clean = raw;
    uint32_t clen = rlen;
    uint32_t tmp_dtext_off = UINT32_MAX;
    char small_clean[256];
    if (!need_strip) {
        while (clen > 0 && (clean[clen - 1] == ' ' || clean[clen - 1] == '\t' || clean[clen - 1] == '\n' || clean[clen - 1] == '\r')) clen--;
    } else {
        char* dst = small_clean;
        uint32_t dcap = sizeof(small_clean);
        if (uint64_t(rlen) + 16 > dcap) {
            tmp_dtext_off = vfs_reserve(d_text_used, uint64_t(rlen) + 16, max_text);
            if (tmp_dtext_off == UINT32_MAX) return UINT32_MAX;
            dst = d_text + tmp_dtext_off;
            dcap = rlen + 16;
        }
        pp_strip_comments_and_splice(raw, rlen, dst, dcap, clen, true);
        clean = dst;
    }

    uint32_t p = 0;
    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    if (p >= clen || !is_ident_start_ch((unsigned char)clean[p])) return UINT32_MAX;
    uint32_t ns = p;
    while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
    uint32_t nlen = p - ns;

    int16_t num_params = -1;
    uint8_t is_variadic = 0, has_named_va = 0;
    int pcnt = 0;
    uint64_t params_txt_bytes = 0;
    uint32_t plist_start = p;

    // Pass A over param list: count params & text bytes with ZERO local stack arrays!
    if (p < clen && clean[p] == '(') {
        num_params = 0;
        p++;
        while (p < clen) {
            while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
            if (p < clen && clean[p] == ')') { p++; break; }
            if (p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.') {
                is_variadic = 1; p += 3;
                while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                if (p < clen && clean[p] == ')') p++;
                break;
            }
            if (p < clen && is_ident_start_ch((unsigned char)clean[p])) {
                uint32_t ps = p;
                while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
                uint32_t pl = p - ps;
                while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                if (pcnt >= (int)PP_MAX_PARAMS) {
                    gpu::atomic_max(d_num_params, UINT32_MAX);
                    return UINT32_MAX;
                }
                params_txt_bytes += pl + 1u;
                pcnt++;
                if (p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.') {
                    is_variadic = 1; has_named_va = 1;
                    p += 3;
                    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                    if (p < clen && clean[p] == ')') p++;
                    break;
                }
                num_params++;
            }
            while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
            if (p < clen && clean[p] == ',') { p++; continue; }
            if (p < clen && clean[p] == ')') { p++; break; }
            break;
        }
    }

    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    uint32_t blen = (p < clen) ? (clen - p) : 0;

    bool reuse_body = (tmp_dtext_off != UINT32_MAX && blen > 0);
    uint64_t total_txt = params_txt_bytes + nlen + 1u;
    if (blen && !reuse_body) total_txt += uint64_t(blen) + 1u;
    uint32_t tcur = vfs_reserve(d_text_used, total_txt, max_text);
    uint32_t pstart = pcnt ? vfs_reserve(d_num_params, pcnt, max_params) : 0;
    if (tcur == UINT32_MAX || pstart == UINT32_MAX) return UINT32_MAX;
    uint32_t def_id = gpu::atomic_add(d_num_defs, 1u);
    if (def_id >= max_defs) return UINT32_MAX;

    auto copy_txt = [&](const char* src, uint32_t l) -> uint32_t {
        uint32_t off = tcur;
        for (uint32_t i = 0; i < l; i++) d_text[off + i] = src[i];
        d_text[off + l] = '\0';
        tcur += l + 1u;
        return off;
    };

    uint64_t nh = fnv1a_hash(clean + ns, nlen);
    VfsMacroDef d{};
    d.name_hash    = nh;
    d.name_off     = copy_txt(clean + ns, nlen);
    d.name_len     = nlen;
    if (reuse_body) {
        d_text[tmp_dtext_off + clen] = '\0';
        d.body_off = tmp_dtext_off + p;
    } else {
        d.body_off = (blen > 0) ? copy_txt(clean + p, blen) : 0u;
    }
    d.body_len     = blen;
    d.num_params   = num_params;
    d.is_variadic  = is_variadic;
    d.has_named_va = has_named_va;
    d.flags        = (num_params < 0 && blen == 0) ? VMD_EMPTY : 0;

    // Pass B over param list (only when pcnt > 0): emit directly into d_params!
    if (pcnt > 0) {
        d.param_start = pstart;
        uint32_t q = plist_start + 1u;
        int k = 0;
        while (q < clen && k < pcnt) {
            while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
            if (q < clen && clean[q] == ')') break;
            if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
            if (q < clen && is_ident_start_ch((unsigned char)clean[q])) {
                uint32_t ps = q;
                while (q < clen && is_ident_cont_ch((unsigned char)clean[q])) q++;
                uint32_t pl = q - ps;
                d_params[pstart + k] = {fnv1a_hash(clean + ps, pl), copy_txt(clean + ps, pl), pl};
                k++;
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
            }
            while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
            if (q < clen && clean[q] == ',') { q++; continue; }
            break;
        }
    }
    d_defs[def_id] = d;
    bloom_set_atomic(d_global_macro_bloom, PP_GBLOOM_MASK, nh);
    return def_id;
}

// Parallel Pass 0b: Pre-decode EVERY directive across the entire VFS in parallel!
GPUCC_VFS_KERNEL k_vfs_predecode_dirs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_global_undef_bloom)
{
    return vfs_for<VfsPredecodeDirs>(total_dirs, [=](uint32_t did) {
        VfsDirEntry& d = d_dirs[did];
        int32_t fid = d_owner_fid[did];
        const char* data = vfs.d_data;
        uint32_t file_end = (fid >= 0) ? (vfs.d_files[fid].data_off + vfs.d_files[fid].data_len) : vfs.data_size;
        uint32_t g_end = (d.global_end > file_end) ? file_end : d.global_end;

        uint32_t dp = d.global_hash + 1;
        while (dp < g_end && (data[dp] == ' ' || data[dp] == '\t')) dp++;
        uint32_t kw_s = dp;
        while (dp < g_end && is_ident_cont_ch((unsigned char)data[dp])) dp++;
        uint32_t kw_l = dp - kw_s;
        uint32_t rest_s = dp, rest_e = g_end;
        if (rest_e > rest_s && data[rest_e - 1] == '\n') rest_e--;
        uint32_t rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0;

        if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "define")) {
            d.kind = DIR_DEFINE;
            uint32_t did_m = vfs_parse_define_shared(
                data + rest_s, rlen,
                d_defs, d_num_defs, max_defs,
                d_params, d_num_params, max_params,
                d_text, d_text_used, max_text,
                d_global_macro_bloom);
            d.macro_def_id = did_m;
            if (did_m != UINT32_MAX) d.arg_hash = d_defs[did_m].name_hash;
        } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "undef")) {
            d.kind = DIR_UNDEF;
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ns = k;
            while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
            if (k > ns) {
                d.arg_off  = ns;
                d.arg_len  = k - ns;
                d.arg_hash = fnv1a_hash(data + ns, k - ns);
                bloom_set_atomic(d_global_undef_bloom, PP_UBLOOM_MASK, d.arg_hash);
            }
        } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "ifdef")) {
            d.kind = DIR_IFDEF;
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ns = k;
            while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
            if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
        } else if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "ifndef")) {
            d.kind = DIR_IFNDEF;
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ns = k;
            while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
            if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
        } else if (kw_l == 2 && dev_streq_cstr(data + kw_s, 2, "if")) {
            d.kind = DIR_IF;
            // Fast-fold simple `#if 0`, `#if 1`, `#if defined(X)`, `#if !defined(X)`!
            char cl[256]; uint32_t cln = 0;
            if (rlen < 240) {
                pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
                uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                if (cln - k == 1 && cl[k] == '0') { d.kind = DIR_IF_0; return; }
                if (cln - k == 1 && cl[k] == '1') { d.kind = DIR_IF_1; return; }
                bool neg = false;
                if (k < cln && cl[k] == '!') { neg = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
                if (cln - k >= 8 && dev_streq_cstr(cl + k, 7, "defined") &&
                    !is_ident_cont_ch((unsigned char)cl[k + 7])) {
                    k += 7;
                    while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                    bool par = false;
                    if (k < cln && cl[k] == '(') { par = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
                    uint32_t ns = k;
                    while (k < cln && is_ident_cont_ch((unsigned char)cl[k])) k++;
                    uint32_t ne = k;
                    if (par) { while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; if (k < cln && cl[k] == ')') k++; }
                    while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                    if (k == cln && ne > ns) {
                        // Locate exact identifier substring in raw vfs.d_data (if simple)
                        uint32_t rk = rest_s;
                        while (rk + (ne - ns) <= rest_e) {
                            if (dev_streq(data + rk, ne - ns, cl + ns, ne - ns) &&
                                (rk == rest_s || !is_ident_cont_ch((unsigned char)data[rk - 1])) &&
                                (rk + (ne - ns) == rest_e || !is_ident_cont_ch((unsigned char)data[rk + (ne - ns)]))) {
                                d.kind = neg ? DIR_IFNDEF : DIR_IFDEF;
                                d.arg_off  = rk;
                                d.arg_len  = ne - ns;
                                d.arg_hash = fnv1a_hash(data + rk, ne - ns);
                                break;
                            }
                            rk++;
                        }
                    }
                }
            }
            if (d.kind == DIR_IF) {
                bool clean_expr = true;
                for (uint32_t q = rest_s; q < rest_e; q++) {
                    if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
                }
                d._pad[0] = clean_expr ? 1 : 0;
                d.arg_off = rest_s;
                d.arg_len = rlen;
            }
        } else if (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "elif")) {
            d.kind = DIR_ELIF;
            bool clean_expr = true;
            for (uint32_t q = rest_s; q < rest_e; q++) {
                if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
            }
            if (clean_expr) {
                uint32_t k = rest_s;
                while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
                uint32_t ke = rest_e;
                while (ke > k && (data[ke - 1] == ' ' || data[ke - 1] == '\t' || data[ke - 1] == '\r')) ke--;
                if (ke - k == 1 && data[k] == '0') { d.kind = DIR_ELIF_0; return; }
                if (ke - k == 1 && data[k] == '1') { d.kind = DIR_ELIF_1; return; }
            }
            d._pad[0] = clean_expr ? 1 : 0;
            d.arg_off = rest_s;
            d.arg_len = rlen;
        } else if (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "else")) {
            d.kind = DIR_ELSE;
        } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "endif")) {
            d.kind = DIR_ENDIF;
        } else if ((kw_l == 7 && dev_streq_cstr(data + kw_s, 7, "include")) ||
                   (kw_l == 12 && dev_streq_cstr(data + kw_s, 12, "include_next"))) {
            bool is_next = (kw_l == 12);
            d.kind = is_next ? DIR_INCLUDE_NEXT : DIR_INCLUDE;
            char cl[384]; uint32_t cln = 0;
            pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
            uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (k < cln && (cl[k] == '"' || cl[k] == '<')) {
                bool quoted = (cl[k] == '"');
                char close = quoted ? '"' : '>';
                uint32_t e = k + 1;
                while (e < cln && cl[e] != close) e++;
                if (e > k + 1 && e < cln) {
                    d.resolved_fid = vfs_resolve_include(vfs, fid, cl + k + 1, e - (k + 1), quoted, is_next);
                } else {
                    d.resolved_fid = -1;
                }
            } else {
                d.resolved_fid = -2; // computed `#include MACRO`
            }
        } else if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "pragma")) {
            char cl[128]; uint32_t cln = 0;
            pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
            uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "once")) d.kind = DIR_PRAGMA_ONCE;
            else if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "pack") &&
                     (cln - k == 4 || !is_ident_cont_ch((unsigned char)cl[k + 4]))) d.kind = DIR_PRAGMA_PACK;
        }
    });
}

// Parse CLI -D predefs into shared VfsMacroDef pool (single thread, <0.05ms)
GPUCC_VFS_KERNEL k_vfs_parse_predefs(
    const char* __restrict__ d_predefs, uint32_t predefs_len,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_predef_ids, uint32_t* d_num_predefs, uint32_t max_predefs)
{
    return vfs_for<VfsParsePredefs>(1, [=](uint32_t) {
        uint32_t cnt = 0;
        uint32_t p = 0;
        while (p < predefs_len) {
            uint32_t ls = p;
            while (p < predefs_len && d_predefs[p] != '\n') p++;
            uint32_t le = p;
            if (p < predefs_len) p++;
            if (le - ls > 8 && dev_streq_cstr(d_predefs + ls, 8, "#define ")) {
                uint32_t id = vfs_parse_define_shared(
                    d_predefs + ls + 8, le - ls - 8,
                    d_defs, d_num_defs, max_defs,
                    d_params, d_num_params, max_params,
                    d_text, d_text_used, max_text,
                    d_global_macro_bloom);
                if (id != UINT32_MAX) {
                    if (cnt >= max_predefs) { cnt = UINT32_MAX; break; }
                    d_predef_ids[cnt++] = id;
                }
            }
        }
        *d_num_predefs = cnt;
    });
}

// Classify VMD_SIMPLE_LIT, VMD_HAS_HASH, VMD_FUNC_NO_RESCAN, VMD_FUNC_CONST, VMD_PASTE_SUFFIX + heavy macro Bloom + VfsNrSeg templates!
GPUCC_VFS_KERNEL k_vfs_classify_macros(
    VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const VfsMacroParam* __restrict__ d_params,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_heavy_bloom,
    VfsNrSeg* __restrict__ d_nr_segs = nullptr,
    uint32_t* __restrict__ d_num_nr_segs = nullptr,
    uint32_t max_nr_segs = 0u,
    uint32_t* __restrict__ d_sheavy_bloom = nullptr)
{
    return vfs_for<VfsClassifyMacros>(num_defs, [=](uint32_t id) {
        VfsMacroDef& m = d_defs[id];
        if (m.body_len == 0) {
            if (m.num_params >= 0) m.flags |= VMD_FUNC_NO_RESCAN | VMD_FUNC_CONST;
            return;
        }
        const char* b = d_text + m.body_off;
        uint32_t bl = m.body_len;
        bool has_hash = false;
        bool simple = (m.num_params < 0);
        bool func_nr = (m.num_params >= 0);
        bool uses_param = false;
        bool is_repeater = false;
        uint64_t call_h[4] = {0, 0, 0, 0};
        int n_call_h = 0;
        int tot_p = (m.num_params >= 0) ? (m.num_params + (m.has_named_va ? 1 : 0)) : 0;

        uint32_t i = 0;
        while (i < bl) {
            if (!simple && !func_nr && bl >= 384u) {
                if (!has_hash) {
                    while (i < bl) {
                        if (b[i] == '#') { has_hash = true; break; }
                        i++;
                    }
                }
                break;
            }
            unsigned char c = (unsigned char)b[i];
            if (c == '#') { has_hash = true; simple = false; func_nr = false; i++; continue; }
            if (c == '\\' || (c == '/' && i + 1 < bl && (b[i+1] == '/' || b[i+1] == '*'))) {
                simple = false; func_nr = false; i++; continue;
            }
            if (c == '"' || c == '\'') {
                char q = (char)c; i++;
                while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
                if (i < bl) i++;
                continue;
            }
            if (is_digit_ch(c)) {
                bool hex = (c == '0' && i + 1 < bl && (b[i + 1] == 'x' || b[i + 1] == 'X'));
                i++;
                while (i < bl) {
                    unsigned char nc = (unsigned char)b[i];
                    if (is_ident_cont_ch(nc) || nc == '.') {
                        if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                            i++;
                            if (i < bl && (b[i] == '+' || b[i] == '-')) i++;
                            continue;
                        }
                        i++;
                    } else break;
                }
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= c; h *= 1099511628211ULL;
                uint32_t j = i + 1;
                while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                    h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
                }
                uint32_t ilen = j - i;
                bool is_spec = pp_is_special_builtin(b + i, ilen);
                bool in_gb = bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h);
                if (simple && (is_spec || in_gb)) {
                    simple = false;
                }
                if (m.num_params >= 0) {
                    bool is_param = false;
                    if (func_nr || !is_repeater) {
                        is_param = (m.is_variadic && !m.has_named_va && ilen == 11 && dev_streq_cstr(b + i, 11, "__VA_ARGS__"));
                        for (int k = 0; !is_param && k < tot_p; k++) {
                            const VfsMacroParam& pr = d_params[m.param_start + k];
                            if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + i, ilen)) {
                                is_param = true;
                            }
                        }
                    }
                    if (is_param) {
                        uses_param = true;
                        uint32_t q = j;
                        while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                        if (q < bl && b[q] == '(') func_nr = false;
                    } else {
                        if (is_spec || in_gb) {
                            func_nr = false;
                            // Detect multiplicative/repeater macros (e.g. CORE4 -> 2x CORE2, LUT8 -> 2x LUT4, UNI -> 3x FIELD_PREP)!
                            if (!is_repeater && in_gb) {
                                uint32_t q = j;
                                while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                                if (q < bl && b[q] == '(') {
                                    bool seen = false;
                                    for (int k = 0; k < n_call_h; k++) if (call_h[k] == h) { seen = true; break; }
                                    if (seen) is_repeater = true;
                                    else if (n_call_h < 4) call_h[n_call_h++] = h;
                                }
                            }
                        }
                    }
                }
                i = j; continue;
            }
            i++;
        }
        if (simple) {
            m.flags |= VMD_SIMPLE_LIT;
            // Detect trimmed literal "1" for Linux kconfig IS_ENABLED/IS_BUILTIN fast-path
            {
                uint32_t bs = 0, be = bl;
                while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
                while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
                if (be - bs == 1u && b[bs] == '1') m.extra_flags |= VMDX_IS_LIT_ONE;
            }
            // Pre-parse single (optionally parenthesized) integer literal -> VMD_SIMPLE_INT + simple_int_val!
            PpIfVal sv{0, false};
            if (pp_parse_simple_int_lit(b, bl, sv)) {
                m.flags |= VMD_SIMPLE_INT;
                m.simple_int_val = sv.val;
                if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
            }
        }
        if (has_hash) m.flags |= VMD_HAS_HASH;
        if (m.num_params < 0 && !simple && !has_hash && bl > 0) {
            uint32_t bs = 0, be = bl;
            while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
            while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
            if (bs < be && is_ident_start_ch((unsigned char)b[bs])) {
                uint32_t q = bs + 1u;
                while (q < be && is_ident_cont_ch((unsigned char)b[q])) q++;
                if (q == be) m.extra_flags |= VMDX_SINGLE_IDENT;
            }
        }
        if (func_nr) {
            m.flags |= VMD_FUNC_NO_RESCAN;
            if (!uses_param) {
                m.flags |= VMD_FUNC_CONST;
                PpIfVal sv{0, false};
                if (pp_parse_simple_int_lit(b, bl, sv)) {
                    m.simple_int_val = sv.val;
                    m.extra_flags |= VMDX_FUNC_CONST_INT;
                    if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
                }
            } else if (!m.is_variadic && m.num_params >= 1 && m.num_params <= 8 && bl >= 1u && bl <= 1024u) {
                // Detect VMDX_PAREN_ARG: trimmed body is literally `param_k` or `(param_k)` (e.g. AV_LE2NEC(s, x) -> (x)!)
                if (bl < 64u) {
                    uint32_t ps = 0, pe = bl;
                    while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                    while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                    bool has_par = false;
                    if (pe - ps >= 3u && b[ps] == '(' && b[pe - 1] == ')') {
                        has_par = true; ps++; pe--;
                        while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                        while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                    }
                    if (ps < pe && is_ident_start_ch((unsigned char)b[ps])) {
                        uint32_t q = ps + 1u;
                        while (q < pe && is_ident_cont_ch((unsigned char)b[q])) q++;
                        if (q == pe) {
                            uint32_t il = pe - ps;
                            uint64_t ih = fnv1a_hash(b + ps, il);
                            for (int k = 0; k < tot_p; k++) {
                                const VfsMacroParam& pr = d_params[m.param_start + k];
                                if (pr.hash == ih && pr.len == il && dev_streq(d_text + pr.off, pr.len, b + ps, il)) {
                                    m.extra_flags |= VMDX_PAREN_ARG;
                                    m.paste_sfx_off = (uint8_t)k;
                                    m.paste_sfx_len = has_par ? 1u : 0u;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (d_nr_segs && d_num_nr_segs && bl >= 3u && bl <= UINT16_MAX) {
                    // Pre-compile literal+param template segments so Pass 2 expands xda_le/xda_be/ENTRY in bulk 4B puts!
                    VfsNrSeg segs[48];
                    uint32_t nsegs = 0;
                    uint32_t lit_s = 0;
                    uint32_t p = 0;
                    bool ok_seg = true;
                    while (p < bl) {
                        unsigned char c = (unsigned char)b[p];
                        if (c == '"' || c == '\'') {
                            char q = (char)c; p++;
                            while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                            if (p < bl) p++;
                            continue;
                        }
                        if (is_digit_ch(c)) {
                            bool hex = (c == '0' && p + 1 < bl && (b[p + 1] == 'x' || b[p + 1] == 'X'));
                            p++;
                            while (p < bl) {
                                unsigned char nc = (unsigned char)b[p];
                                if (is_ident_cont_ch(nc) || nc == '.') {
                                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                        p++;
                                        if (p < bl && (b[p] == '+' || b[p] == '-')) p++;
                                        continue;
                                    }
                                    p++;
                                } else break;
                            }
                            continue;
                        }
                        if (is_ident_start_ch(c)) {
                            uint64_t h = 14695981039346656037ULL;
                            h ^= c; h *= 1099511628211ULL;
                            uint32_t j = p + 1;
                            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
                            }
                            uint32_t ilen = j - p;
                            int pidx = -1;
                            for (int k = 0; k < tot_p; k++) {
                                const VfsMacroParam& pr = d_params[m.param_start + k];
                                if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + p, ilen)) {
                                    pidx = k; break;
                                }
                            }
                            if (pidx >= 0) {
                                if (nsegs >= 47u) { ok_seg = false; break; }
                                segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(p - lit_s), (int16_t)pidx, 0u};
                                lit_s = j;
                            }
                            p = j; continue;
                        }
                        p++;
                    }
                    if (ok_seg && nsegs > 0) {
                        if (lit_s < bl) segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(bl - lit_s), (int16_t)-1, 0u};
                        uint32_t soff = vfs_reserve(d_num_nr_segs, nsegs, max_nr_segs);
                        if (soff != UINT32_MAX) {
                            for (uint32_t s = 0; s < nsegs; s++) d_nr_segs[soff + s] = segs[s];
                            m.nr_seg_off = soff;
                            m.nr_seg_cnt = (uint16_t)nsegs;
                        }
                    }
                }
            }
        }
        if (d_heavy_bloom && (is_repeater ||
                              (m.num_params >= 0 && !func_nr && bl >= 140u) ||
                              (m.num_params >= 5 && !func_nr && bl >= 48u) ||
                              (m.num_params >= 0 && bl >= 384u) ||
                              (m.num_params < 0 && !simple && bl >= 384u))) {
            bloom_set_atomic(d_heavy_bloom, PP_HBLOOM_MASK, m.name_hash);
        }
        if (d_sheavy_bloom && ((m.num_params >= 3 && !func_nr && bl >= 380u) ||
                               (m.num_params >= 0 && !func_nr && bl >= 512u) ||
                               (m.num_params < 0 && !simple && bl >= 1024u))) {
            bloom_set_atomic(d_sheavy_bloom, PP_HBLOOM_MASK, m.name_hash);
        }

        // Detect VMDX_SIMPLE_PASTE: 1-param template with single `PFX##P` or `P##SFX` and ZERO other macros/params!
        // (Crushes FFmpeg mov_chan.c `ID(_0) {.id = c_##_0}` & Linux `X86_FEATURE_##x` / `CONFIG_##x`!)
        if (has_hash && m.num_params == 1 && !m.is_variadic && bl > 2u && bl < 128u && m.nr_seg_cnt == 0u) {
            const VfsMacroParam& pr = d_params[m.param_start];
            int hh_cnt = 0;
            uint32_t hh_pos = 0u;
            bool bad_sp = false;
            for (uint32_t p = 0; p < bl && !bad_sp; ) {
                unsigned char ch = (unsigned char)b[p];
                if (ch == '"' || ch == '\'') {
                    char q = (char)ch; p++;
                    while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                    if (p < bl) p++;
                    continue;
                }
                if (ch == '\\' || (ch == '/' && p + 1 < bl && (b[p + 1] == '/' || b[p + 1] == '*'))) {
                    bad_sp = true; break;
                }
                if (ch == '#') {
                    if (p + 1 < bl && b[p + 1] == '#') {
                        hh_pos = p; hh_cnt++; p += 2;
                        if (hh_cnt > 1) { bad_sp = true; break; }
                        continue;
                    }
                    bad_sp = true; break;
                }
                p++;
            }
            if (!bad_sp && hh_cnt == 1) {
                uint32_t le = hh_pos;
                while (le > 0 && (b[le - 1] == ' ' || b[le - 1] == '\t')) le--;
                uint32_t ls = le;
                while (ls > 0 && is_ident_cont_ch((unsigned char)b[ls - 1])) ls--;
                uint32_t rs = hh_pos + 2u;
                while (rs < bl && (b[rs] == ' ' || b[rs] == '\t')) rs++;
                uint32_t re = rs;
                while (re < bl && is_ident_cont_ch((unsigned char)b[re])) re++;
                uint32_t ll = le - ls, rl = re - rs;
                bool l_is_p = (ll == pr.len && dev_streq(d_text + pr.off, pr.len, b + ls, ll));
                bool r_is_p = (rl == pr.len && dev_streq(d_text + pr.off, pr.len, b + rs, rl));
                if ((l_is_p ^ r_is_p) && ll > 0 && rl > 0 && (r_is_p ? is_ident_start_ch((unsigned char)b[ls]) : true)) {
                    // Verify NO other identifiers in body are param_0, special builtins, or global macros!
                    bool ok_rest = true;
                    for (uint32_t p = 0; p < bl && ok_rest; ) {
                        if (p == ls) { p = re; continue; }
                        unsigned char ch = (unsigned char)b[p];
                        if (ch == '"' || ch == '\'') {
                            char q = (char)ch; p++;
                            while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                            if (p < bl) p++;
                            continue;
                        }
                        if (is_digit_ch(ch)) {
                            p++;
                            while (p < bl && (is_ident_cont_ch((unsigned char)b[p]) || b[p] == '.')) p++;
                            continue;
                        }
                        if (is_ident_start_ch(ch)) {
                            uint64_t ih = 14695981039346656037ULL;
                            ih ^= ch; ih *= 1099511628211ULL;
                            uint32_t j = p + 1u;
                            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                                ih ^= (unsigned char)b[j++]; ih *= 1099511628211ULL;
                            }
                            uint32_t il = j - p;
                            if ((il == pr.len && ih == pr.hash && dev_streq(d_text + pr.off, pr.len, b + p, il)) ||
                                pp_is_special_builtin(b + p, il) ||
                                bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ih)) {
                                ok_rest = false; break;
                            }
                            p = j; continue;
                        }
                        p++;
                    }
                    if (ok_rest) {
                        uint32_t pre_len  = r_is_p ? le : ls;
                        uint32_t post_off = r_is_p ? re : rs;
                        uint32_t tok_off  = r_is_p ? ls : re;
                        uint32_t is_pfx   = r_is_p ? 1u : 0u;
                        m.extra_flags |= VMDX_SIMPLE_PASTE;
                        m.nr_seg_off = pre_len | (post_off << 8) | (tok_off << 16) | (is_pfx << 24);
                    }
                }
            }
        }

        // Detect 1-param `P ## SFX` (UINT64_C) AND `PFX ## P` (__GLIBC_USE) + kconfig/glibc #if fast-eval tags!
        if (has_hash && m.num_params == 1 && !m.is_variadic && bl < 200u) {
            uint32_t p = 0;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            uint32_t ns = p;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
            uint32_t nl = p - ns;
            const VfsMacroParam& pr = d_params[m.param_start];
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (p + 1 < bl && b[p] == '#' && b[p + 1] == '#') {
                p += 2;
                while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                uint32_t ss = p;
                while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
                uint32_t sl = p - ss;
                while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                if (p == bl) {
                    if (nl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ns, nl) && sl > 0 && sl < 64u && ss < 255u) {
                        m.flags |= VMD_PASTE_SUFFIX;
                        m.paste_sfx_off = (uint8_t)ss;
                        m.paste_sfx_len = (uint8_t)sl;
                    } else if (sl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ss, sl) && nl > 0 && nl < 64u && ns < 255u) {
                        m.if_kind = IFK_PREFIX_PASTE;
                        m.paste_sfx_off = (uint8_t)ns;
                        m.paste_sfx_len = (uint8_t)nl;
                    }
                }
            }
        }
        // Tag exact Linux kconfig.h & glibc features.h #if macros (100% body-verified!)
        if (m.if_kind == IFK_NONE && m.num_params == 1 && !m.is_variadic) {
            const char* nm = d_text + m.name_off;
            if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_ENABLED") &&
                bl == 43 && dev_streq_cstr(b, 43, "__or(IS_BUILTIN(option), IS_MODULE(option))")) {
                m.if_kind = IFK_IS_ENABLED;
            } else if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_BUILTIN") &&
                       bl == 20 && dev_streq_cstr(b, 20, "__is_defined(option)")) {
                m.if_kind = IFK_IS_BUILTIN;
            } else if (m.name_len == 9 && dev_streq_cstr(nm, 9, "IS_MODULE") &&
                       bl == 29 && dev_streq_cstr(b, 29, "__is_defined(option##_MODULE)")) {
                m.if_kind = IFK_IS_MODULE;
            } else if (m.name_len == 12 && dev_streq_cstr(nm, 12, "IS_REACHABLE") &&
                       bl >= 60 && dev_streq_cstr(b, 24, "__or(IS_BUILTIN(option),") &&
                       dev_streq_cstr(b + bl - 22, 22, "__is_defined(MODULE)))")) {
                m.if_kind = IFK_IS_REACHABLE;
            }
        } else if (m.if_kind == IFK_NONE && m.num_params == 2 && !m.is_variadic &&
                   m.name_len == 13 && dev_streq_cstr(d_text + m.name_off, 13, "__GNUC_PREREQ")) {
            uint32_t bs = 0, be = bl;
            while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
            while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
            if (be - bs == 60 && dev_streq_cstr(b + bs, 60, "((__GNUC__ << 16) + __GNUC_MINOR__ >= ((maj) << 16) + (min))")) {
                m.if_kind = IFK_GNUC_PREREQ;
            }
        }

        // Detect VMD_CALL_WRAPPER: function-like macro whose entire body is strictly `CALLEE(...)`
        // (collapses BUILD_BUG_ON -> BUILD_BUG_ON_MSG -> compiletime_assert -> _compiletime_assert -> __compiletime_assert!)
        if (m.num_params >= 0 && bl < 512u && !(m.flags & (VMD_FUNC_CONST | VMD_PASTE_SUFFIX)) && m.if_kind != IFK_PREFIX_PASTE) {
            uint32_t p = 0;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (p < bl && p < 255u && is_ident_start_ch((unsigned char)b[p])) {
                uint32_t cs = p;
                uint64_t ch = 14695981039346656037ULL;
                while (p < bl && is_ident_cont_ch((unsigned char)b[p])) {
                    ch ^= (unsigned char)b[p++]; ch *= 1099511628211ULL;
                }
                uint32_t cl = p - cs;
                while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                if (cl > 0 && cl < 64u && p < bl && b[p] == '(' &&
                    ch != m.name_hash && bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ch)) {
                    bool is_p = (m.is_variadic && !m.has_named_va && cl == 11 && dev_streq_cstr(b + cs, 11, "__VA_ARGS__"));
                    for (int k = 0; !is_p && k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == ch && pr.len == cl && dev_streq(d_text + pr.off, pr.len, b + cs, cl)) is_p = true;
                    }
                    if (!is_p) {
                        int pd = 1;
                        p++;
                        uint32_t a0_start = p;
                        while (p < bl && pd > 0) {
                            char ac = b[p];
                            if (ac == '"' || ac == '\'') {
                                char q = ac; p++;
                                while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                                if (p < bl) p++; continue;
                            }
                            if (ac == '(') pd++;
                            else if (ac == ')') pd--;
                            p++;
                        }
                        if (pd == 0) {
                            uint32_t a_end = p - 1u;
                            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                            if (p == bl) {
                                m.flags |= VMD_CALL_WRAPPER;
                                m.paste_sfx_off = (uint8_t)cs;
                                m.paste_sfx_len = (uint8_t)cl;
                                // For 1-param wrappers (e.g. AV_LE2NE64C(x) -> AV_LE2NEC(64, x)), check if arg K is literally p0!
                                if (m.num_params == 1 && !m.is_variadic && !has_hash) {
                                    const VfsMacroParam& p0 = d_params[m.param_start];
                                    uint32_t ap = a0_start;
                                    int aidx = 0, apd = 0;
                                    uint32_t cur_s = ap;
                                    while (ap <= a_end) {
                                        bool at_end = (ap == a_end);
                                        char ac = at_end ? ',' : b[ap];
                                        if (!at_end && ac == '(') { apd++; ap++; continue; }
                                        if (!at_end && ac == ')') { apd--; ap++; continue; }
                                        if (ac == ',' && apd == 0) {
                                            uint32_t ts = cur_s, te = ap;
                                            while (ts < te && is_space_ch((unsigned char)b[ts])) ts++;
                                            while (te > ts && is_space_ch((unsigned char)b[te - 1])) te--;
                                            if (te - ts == p0.len && dev_streq(d_text + p0.off, p0.len, b + ts, p0.len)) {
                                                if (aidx < 8) m._pad_vmd = (uint8_t)(aidx + 1);
                                                break;
                                            }
                                            aidx++;
                                            cur_s = ap + 1u;
                                        }
                                        ap++;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

// Propagate heavy-macro Bloom 1 hop (catches wrappers like raw_cpu_inc -> raw_cpu_add -> percpu_add_op!)
GPUCC_VFS_KERNEL k_vfs_propagate_heavy_macros(
    const VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_hbloom_in,
    uint32_t* __restrict__ d_hbloom_out)
{
    return vfs_for<VfsPropagateHeavyMacros>(num_defs, [=](uint32_t id) {
        const VfsMacroDef& m = d_defs[id];
        if (m.body_len == 0 || (m.flags & (VMD_EMPTY | VMD_SIMPLE_LIT | VMD_FUNC_NO_RESCAN))) return;
        if (m.num_params < 0 && m.body_len < 48u) return;
        if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, m.name_hash)) return;
        const char* b = d_text + m.body_off;
        uint32_t bl = m.body_len;
        uint32_t i = 0;
        while (i < bl) {
            unsigned char c = (unsigned char)b[i];
            if (c == '"' || c == '\'') {
                char q = (char)c; i++;
                while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
                if (i < bl) i++; continue;
            }
            if (is_ident_start_ch(c)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= c; h *= 1099511628211ULL;
                uint32_t j = i + 1;
                while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                    h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, h)) {
                    bloom_set_atomic(d_hbloom_out, PP_HBLOOM_MASK, m.name_hash);
                    return;
                }
                i = j; continue;
            }
            i++;
        }
    });
}

// Parallel 1-thread-per-directive gap classifier (fast even on 9MB single-file sqlite3.c!)
GPUCC_VFS_KERNEL k_vfs_classify_gaps(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_global_macro_bloom,
    const uint32_t* __restrict__ d_heavy_bloom)
{
    return vfs_for<VfsClassifyGaps>(total_dirs, [=](uint32_t did) {
        int32_t fid = d_owner_fid[did];
        if (fid < 0) return;

        const char* data = vfs.d_data;
        uint32_t ds = d_fdir_s[fid];
        uint32_t gs = (did == ds) ? vfs.d_files[fid].data_off : d_dirs[did - 1].global_end;
        uint32_t ge = d_dirs[did].global_start;
        uint8_t gf = 0;
        uint32_t glen = (ge > gs) ? (ge - gs) : 0u;
        if (glen == 0) {
            gf = GAP_WS_ONLY | GAP_RAW_COPY_SAFE;
        } else if (glen <= 4096u) {
            bool ws_only = true;
            bool raw_safe = true;
            bool has_heavy = false;
            int  pbal = 0;
            uint32_t p = gs;
            while (p < ge) {
                unsigned char c = (unsigned char)data[p];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
                if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                    raw_safe = false; p += 2;
                    while (p < ge && data[p] != '\n') p++;
                    continue;
                }
                if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                    raw_safe = false; p += 2;
                    while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                    if (p + 1 < ge) p += 2;
                    continue;
                }
                ws_only = false;
                if (c == '(') { pbal++; p++; continue; }
                if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
                if (c == '\\' && p + 1 < ge && data[p+1] == '\n') { raw_safe = false; p += 2; continue; }
                if (c == '"' || c == '\'') {
                    char q = (char)c; p++;
                    while (p < ge && data[p] != q) {
                        if (data[p] == '\\' && p + 1 < ge) {
                            if (data[p+1] == '\n') raw_safe = false;
                            p += 2;
                        } else p++;
                    }
                    if (p < ge) p++;
                    continue;
                }
                if ((raw_safe || !has_heavy) && is_ident_start_ch(c)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= c; h *= 1099511628211ULL;
                    uint32_t j = p + 1;
                    while (j < ge && is_ident_cont_ch((unsigned char)data[j])) {
                        h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                    }
                    if (raw_safe && (pp_is_special_builtin(data + p, j - p) ||
                                     bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h))) {
                        raw_safe = false;
                    }
                    if (!has_heavy && d_heavy_bloom && bloom_test_ldg(d_heavy_bloom, PP_HBLOOM_MASK, h)) {
                        has_heavy = true;
                    }
                    p = j; continue;
                }
                p++;
            }
            if (ws_only) gf |= GAP_WS_ONLY;
            if (raw_safe) gf |= GAP_RAW_COPY_SAFE;
            if (pbal > 0) {
                gf |= GAP_UNBAL_OPEN_PAREN;
                uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
                gf |= (uint8_t)(cl << 4);
            }
            if (has_heavy) gf |= GAP_HAS_HEAVY;
        } else if (glen <= 8192u) {
            uint8_t dk = d_dirs[did].kind;
            bool is_cond = (dk >= DIR_IFDEF && dk <= DIR_ENDIF) || dk == DIR_ELIF_0 || dk == DIR_ELIF_1;
            if (is_cond) {
                int pbal = 0;
                uint32_t p = gs;
                while (p < ge) {
                    unsigned char c = (unsigned char)data[p];
                    if (c == '(') { pbal++; p++; continue; }
                    if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
                    if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                        p += 2; while (p < ge && data[p] != '\n') p++; continue;
                    }
                    if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                        p += 2; while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                        if (p + 1 < ge) p += 2; continue;
                    }
                    if (c == '"' || c == '\'') {
                        char q = (char)c; p++;
                        while (p < ge && data[p] != q) { if (data[p] == '\\' && p + 1 < ge) p += 2; else p++; }
                        if (p < ge) p++; continue;
                    }
                    p++;
                }
                if (pbal > 0) {
                    gf |= GAP_UNBAL_OPEN_PAREN;
                    uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
                    gf |= (uint8_t)(cl << 4);
                }
            }
        }
        d_dirs[did].gap_flags = gf;
    });
}

// Per-file kernel: link O(1) #if/#elif/#else/#endif jump targets + detect pure include guards!
GPUCC_VFS_KERNEL k_vfs_link_if_and_guards(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_global_undef_bloom,
    uint8_t* __restrict__ d_file_pure_guard)
{
    return vfs_for<VfsLinkIfAndGuards>(vfs.num_files, [=](uint32_t fid) {
        uint32_t ds = d_fdir_s[fid];
        uint32_t de = d_fdir_e[fid];
        const VfsFileEntry& f = vfs.d_files[fid];
        const char* data = vfs.d_data;

        // Each unresolved branch links back to the previous open branch.
        // On #endif, replace these temporary links with the final jump,
        // stopping at the matching opener. No private stack or chain cap.
        uint32_t top = de;
        auto opens_group = [](uint8_t kind) {
            return kind == DIR_IF || kind == DIR_IF_0 || kind == DIR_IF_1 ||
                   kind == DIR_IFDEF || kind == DIR_IFNDEF;
        };
        for (uint32_t i = ds; i < de; ++i) {
            VfsDirEntry& d = d_dirs[i];
            uint8_t k = d.kind;
            if (k < DIR_IFDEF || k == DIR_PRAGMA_ONCE || k == DIR_PRAGMA_PACK) continue;
            d.alt_dir_idx = d.endif_dir_idx = de;
            if (opens_group(k)) {
                d.endif_dir_idx = top;
                top = i;
            } else if (top != de && (k == DIR_ELIF || k == DIR_ELIF_0 || k == DIR_ELIF_1 || k == DIR_ELSE)) {
                d_dirs[top].alt_dir_idx = i;
                d.endif_dir_idx = top;
                top = i;
            } else if (top != de && k == DIR_ENDIF) {
                d_dirs[top].alt_dir_idx = i;
                while (top != de) {
                    VfsDirEntry& branch = d_dirs[top];
                    top = branch.endif_dir_idx;
                    branch.endif_dir_idx = i;
                    if (opens_group(branch.kind)) break;
                }
            }
        }
        // Keep the end-of-file sentinel for unterminated conditionals.
        while (top != de) {
            VfsDirEntry& branch = d_dirs[top];
            top = branch.endif_dir_idx;
            branch.endif_dir_idx = de;
        }

        // Detect pure whole-file include guards for Pass 1.
        uint8_t pure = 0;
        if (de > ds && d_dirs[ds].kind == DIR_PRAGMA_ONCE && (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
            pure = 1;
        } else if (de > ds + 1 && d_dirs[ds].kind == DIR_IFNDEF && d_dirs[ds].endif_dir_idx == de - 1 &&
            (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
            bool trail_ws = true;
            uint32_t p = d_dirs[de - 1].global_end;
            uint32_t fend = f.data_off + f.data_len;
            while (p < fend) {
                unsigned char c = (unsigned char)data[p];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
                if (c == '/' && p + 1 < fend && data[p+1] == '/') { while (p < fend && data[p] != '\n') p++; continue; }
                if (c == '/' && p + 1 < fend && data[p+1] == '*') {
                    p += 2; while (p + 1 < fend && !(data[p] == '*' && data[p+1] == '/')) p++;
                    if (p + 1 < fend) p += 2; continue;
                }
                trail_ws = false; break;
            }
            if (trail_ws && d_dirs[ds].arg_hash != 0 &&
                !bloom_test(d_global_undef_bloom, PP_UBLOOM_MASK, d_dirs[ds].arg_hash)) {
                pure = 1;
            }
        }
        d_file_pure_guard[fid] = pure;
    });
}

#undef GPUCC_VFS_KERNEL
#ifdef GPUCC_SYCL
} // namespace gpu
#endif
