#pragma once
#include "common.cuh"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include <type_traits>

// ============================================================
// Parallel GPU ELF64 Relocatable Object (.o) Builder
// ============================================================
// Emits standard Linux x86-64 ELF64 `.o` object files directly in GPU VRAM!
// Supports arbitrary __attribute__((section("..."))) custom sections (code, rodata,
// data, nobits), STB_WEAK, __attribute__((alias("..."))), and per-section .rela.<sec>!
//
// Fully Parallel 3-Stage Architecture (256-thread/TU + Warp-Per-Function):
//   Stage 1 (k_elf_layout_tus <<<num_tus, 256>>>):
//     256-thread parallel function layout + reloc-offset scan, parallel custom data relocs,
//     and fused single-pass parallel symbol/strtab counting + alias resolution.
//   Stage 2A (k_elf_emit_tus <<<num_tus, 256>>>):
//     256-thread parallel .symtab + .strtab + sym_map via packed block prefix sum
//     with aligned 64-bit stores (three stores per Sym/Rela),
//     parallel .rela.data, and vectorized 128-bit gpu::Uint4 .rodata/.data copies.
//   Stage 2B (k_elf_emit_funcs <<<(num_jobs+3)/4, 128>>>):
//     Global 1-warp-per-function coalesced machine code copy & .rela.text emission.

struct __attribute__((packed)) Elf64_Ehdr_Dev {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct __attribute__((packed)) Elf64_Shdr_Dev {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

struct __attribute__((packed)) Elf64_Sym_Dev {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};

struct __attribute__((packed)) Elf64_Rela_Dev {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
};

// Base section indices (custom sections sit at 5 .. 5+nc-1)
enum ElfSecIdx : uint16_t {
    ELF_SHN_UNDEF  = 0,
    ELF_SEC_TEXT   = 1,
    ELF_SEC_RODATA = 2,
    ELF_SEC_DATA   = 3,
    ELF_SEC_BSS    = 4,
};

struct ElfOutputDesc {
    uint32_t out_off;           // byte offset in d_elf_buf (always 16B aligned!)
    uint32_t out_size;          // exact byte length of this TU's .o file (multiple of 16B!)
    uint32_t text_size;
    uint32_t text_reloc_count;
    uint32_t data_reloc_count;
    uint32_t sym_local_cnt;     // 5 + nc + STB_LOCAL symbols
    uint32_t sym_total_cnt;     // total ELF64 symbols
    uint32_t strtab_size;       // exact .strtab byte size
    uint32_t text_off;          // offset of .text within TU's ELF buffer
    uint32_t relat_off;         // offset of .rela.text within TU's ELF buffer
    uint32_t has_cust_exec;     // non-zero if TU has functions in custom sections
    uint32_t pad;
};

// Aligned 64-bit writers (three stores per record)
GPUCC_INLINE void elf_write_sym_64(
    Elf64_Sym_Dev* base, uint32_t idx,
    uint32_t st_name, uint8_t st_info, uint8_t st_other, uint16_t st_shndx,
    uint64_t st_value, uint64_t st_size)
{
    uint64_t* dst64 = (uint64_t*)(base + idx);
    uint64_t w0 = (uint64_t)st_name
                | ((uint64_t)st_info  << 32)
                | ((uint64_t)st_other << 40)
                | ((uint64_t)st_shndx << 48);
    dst64[0] = w0;
    dst64[1] = st_value;
    dst64[2] = st_size;
}

GPUCC_INLINE void elf_write_rela_64(
    Elf64_Rela_Dev* base, uint32_t idx,
    uint64_t r_offset, uint64_t r_info, int64_t r_addend)
{
    uint64_t* dst64 = (uint64_t*)(base + idx);
    dst64[0] = r_offset;
    dst64[1] = r_info;
    dst64[2] = (uint64_t)r_addend;
}

GPUCC_INLINE void elf_resolve_reloc(
    const RelocRec& rr, const uint32_t* __restrict__ sym_map,
    uint32_t& elf_sym, int64_t& addend)
{
    elf_sym = 0;
    addend = rr.addend;
    if (rr.target_kind == REL_SYM) {
        elf_sym = gpu::load(sym_map + rr.target_id);
    } else if (rr.target_kind == REL_RODATA) {
        elf_sym = ELF_SEC_RODATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_DATA) {
        elf_sym = ELF_SEC_DATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_BSS) {
        elf_sym = ELF_SEC_BSS;
        addend += (int64_t)rr.target_id;
    }
}

// A work-group copies TU sections, one subgroup copies a single function.
template <uint32_t bsz>
GPUCC_INLINE void elf_copy(
    uint32_t tid, uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t len)
{
    if (len == 0u) return;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        uint32_t n16 = len >> 4;
        gpu::Uint4* d4 = (gpu::Uint4*)dst;
        const gpu::Uint4* s4 = (const gpu::Uint4*)src;
        for (uint32_t i = tid; i < n16; i += bsz) d4[i] = s4[i];
        uint32_t rem = n16 << 4;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        const uint32_t* s1 = (const uint32_t*)src;
        for (uint32_t i = tid; i < n4; i += bsz) d1[i] = s1[i];
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else if (((uintptr_t)dst & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        for (uint32_t i = tid; i < n4; i += bsz) {
            const uint8_t* p = src + (i << 2);
            d1[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                  | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < len; i += bsz) dst[i] = src[i];
    }
}

struct ElfLayoutStorage {
    uint32_t warp[8];
    uint32_t text_off;
    uint32_t trelocs;
    uint32_t drelocs;
    uint32_t has_cust_exec;
    uint32_t csec_size[MAX_CUSTOM_SECS_TU];
    uint32_t csec_reloc[MAX_CUSTOM_SECS_TU];
    uint32_t csec_align[MAX_CUSTOM_SECS_TU];
    uint8_t  csec_exec[MAX_CUSTOM_SECS_TU];
    uint32_t fn_len[256];
    uint32_t fn_rcnt[256];
    uint32_t fn_off[256];
    uint32_t fn_roff[256];
    uint8_t  fn_sec[256];
    uint32_t cd_doff[MAX_CDATA_ITEMS_TU];
    uint32_t cd_idx[MAX_CDATA_ITEMS_TU];
    uint32_t cd_count;
    uint32_t cd_overflow;
    uint32_t asm_overflow;
    uint32_t tot_loc, tot_glb, tot_str;
};

static constexpr uint32_t ELF_ASM_HASH_PROBE_LIMIT = 128u;

GPUCC_INLINE int32_t elf_find_asm_linear(
    const TuEnv& env, const char* d_src, uint32_t nsyms, const char* name, uint32_t len)
{
    int32_t best = -1;
    for (uint32_t k = 0u; k < nsyms; ++k) {
        const SymRec& candidate = env.syms[k];
        if (candidate.asm_name_len == len &&
            dev_streq(tu_str_ptr(env, d_src, candidate.asm_name_off), len, name, len)) {
            if (!candidate.is_alias && candidate.is_defined) return (int32_t)k;
            if (best < 0) best = (int32_t)k;
        }
    }
    return best;
}

GPUCC_INLINE int32_t elf_find_asm_hash(
    const TuEnv& env, const char* d_src, uint64_t h, const char* name, uint32_t len)
{
    uint32_t mask = TU_SYM_HASH_CAP - 1u;
    uint32_t slot = (uint32_t)(h & mask);
    // Atomic insertion order varies across work-items. Match the linear
    // search's first definition, then its first remaining candidate.
    int32_t first_def = -1, first = -1;
    for (uint32_t p = 0u; p < ELF_ASM_HASH_PROBE_LIMIT; ++p) {
        int32_t cand = env.tag_hash[(slot + p) & mask];
        if (cand < 0) break;
        const SymRec& cs = env.syms[cand];
        if (cs.asm_name_len == len &&
            dev_streq(tu_str_ptr(env, d_src, cs.asm_name_off), len, name, len)) {
            if (!cs.is_alias && cs.is_defined && (first_def < 0 || cand < first_def))
                first_def = cand;
            if (first < 0 || cand < first) first = cand;
        }
    }
    return first_def >= 0 ? first_def : first;
}

struct ElfEmitStorage {
    uint32_t warp[8];
    uint32_t text_off, rodata_off, data_off;
    uint32_t csec_off[MAX_CUSTOM_SECS_TU];
    uint32_t crela_off[MAX_CUSTOM_SECS_TU];
    uint32_t csec_shname[MAX_CUSTOM_SECS_TU];
    uint32_t crela_shname[MAX_CUSTOM_SECS_TU];
    uint32_t crpos[MAX_CUSTOM_SECS_TU];
    uint32_t symtab_off, strtab_off;
    uint32_t relat_off, relad_off, shstr_off, shdr_off;
    uint8_t  dr_cidx[256];
    uint32_t dr_pos[256];
};

#ifdef GPUCC_SYCL
namespace gpu {
#define GPUCC_ELF_KERNEL inline sycl::event
#else
#define GPUCC_ELF_KERNEL static __global__ void
#endif

class ElfLayoutTus;
class ElfEmitTus;
class ElfEmitFuncs;

// A TU uses eight complete SIMD32 subgroups. Function emission uses four
// independent subgroups and needs neither SLM nor a work-group barrier.
struct ElfGroup {
#ifdef GPUCC_SYCL
    sycl::nd_item<1> item;

    uint32_t tid() const {
        auto sg = item.get_sub_group();
        return sg.get_group_linear_id() * 32u + sg.get_local_linear_id();
    }
    void sync() const { gpu::barrier(item); }
    bool any(bool predicate) const { return gpu::barrier_any(item, predicate); }
    uint32_t warp_sum(uint32_t value) const {
        return sycl::reduce_over_group(item.get_sub_group(), value, sycl::plus<uint32_t>());
    }
    uint32_t warp_max(uint32_t value) const {
        return sycl::reduce_over_group(item.get_sub_group(), value, sycl::maximum<uint32_t>());
    }
    uint32_t warp_prefix(uint32_t value) const {
        return sycl::inclusive_scan_over_group(item.get_sub_group(), value, sycl::plus<uint32_t>());
    }
    uint32_t group_count() const { return item.get_group_range(0); }
#else
    GPUCC_INLINE uint32_t group_count() const { return gridDim.x; }
    GPUCC_INLINE uint32_t tid() const { return threadIdx.x; }
    GPUCC_INLINE void sync() const { __syncthreads(); }
    GPUCC_INLINE bool any(bool predicate) const { return __syncthreads_or(predicate); }

    GPUCC_INLINE uint32_t warp_prefix(uint32_t v) const {
        uint32_t lane = threadIdx.x & 31u;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= (uint32_t)off) v += n;
        }
        return v;
    }

    GPUCC_INLINE uint32_t warp_sum(uint32_t v) const {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        return v;
    }

    GPUCC_INLINE uint32_t warp_max(uint32_t v) const {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t n = __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (n > v) v = n;
        }
        return v;
    }
#endif

    // Call sync() before reusing warp for another scan.
    GPUCC_INLINE uint32_t exclusive_sum(uint32_t value, uint32_t* warp, uint32_t& total) const {
        uint32_t lane = tid() & 31u, row = tid() >> 5;
        uint32_t inc = warp_prefix(value);
        if (lane == 31u) warp[row] = inc;
        sync();
        if (row == 0u) {
            uint32_t sum = warp_prefix(lane < 8u ? warp[lane] : 0u);
            if (lane < 8u) warp[lane] = sum;
        }
        sync();
        total = warp[7];
        return (inc - value) + (row ? warp[row - 1u] : 0u);
    }
};

#ifdef GPUCC_SYCL
inline void elf_add(uint32_t& dst, uint32_t value) { gpu::local_atomic(dst).fetch_add(value); }
inline void elf_max(uint32_t& dst, uint32_t value) { gpu::local_atomic(dst).fetch_max(value); }

template <class Kernel, class Storage, class Body>
inline sycl::event elf_groups(uint32_t count, Body body) {
    if (!count) return mark();
    constexpr uint32_t width = std::is_void_v<Storage> ? 128u : 256u;
    sycl::nd_range<1> range(size_t(count) * width, width);
    if constexpr (std::is_void_v<Storage>) {
        return KernelTimer::record(queue().parallel_for<Kernel>(
                range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            body(item.get_group_linear_id(), ElfGroup{item});
        }));
    } else {
        // The A750 compiler reserves an additional 32 bytes for the
        // work-group vote in both TU kernels (slm_size in .ze_info).
        SlmLayout layout(caps().local_mem_bytes, 32);
        auto slot = layout.add<Storage>(1);
        return KernelTimer::record(queue().submit([&](sycl::handler& cgh) {
            auto slm = layout.allocate(cgh);
            cgh.parallel_for<Kernel>(
                    range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                body(item.get_group_linear_id(), ElfGroup{item}, *slot.get(slm));
            });
        }));
    }
}
#else
GPUCC_INLINE void elf_add(uint32_t& dst, uint32_t value) { atomicAdd(&dst, value); }
GPUCC_INLINE void elf_max(uint32_t& dst, uint32_t value) { atomicMax(&dst, value); }

template <class Kernel, class Storage, class Body>
GPUCC_INLINE void elf_groups(uint32_t count, Body body) {
    if (blockIdx.x >= count) return;
    if constexpr (std::is_void_v<Storage>) {
        body(blockIdx.x, ElfGroup{});
    } else {
        __shared__ Storage local;
        body(blockIdx.x, ElfGroup{}, local);
    }
}
#endif

// ============================================================
// Stage 1: Block-Parallel Per-TU ELF64 Layout (<<<num_tus, 256>>>)
// ============================================================
GPUCC_ELF_KERNEL k_elf_layout_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    uint32_t* __restrict__ d_tu_elf_sizes)
{
    return elf_groups<ElfLayoutTus, ElfLayoutStorage>(num_tus,
            [=](uint32_t tu, ElfGroup group, ElfLayoutStorage& local) {
    uint32_t tid = group.tid();
    const TuDesc& td = d_tus[tu];
    TuEnv& env = d_envs[tu];
    if (env.has_real_asm == 2u) {
        if (tid == 0u) {
            d_out[tu] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            d_tu_elf_sizes[tu] = 0;
        }
        return;
    }

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    if (tid == 0u) {
        local.text_off = 0u;
        local.trelocs = 0u;
        local.drelocs = 0u;
        local.has_cust_exec = 0u;
        local.cd_count = 0u;
        local.cd_overflow = 0u;
        local.asm_overflow = 0u;
    }
    for (uint32_t c = tid; c < nc; c += 256u) {
        local.csec_size[c]  = 0u;
        local.csec_reloc[c] = 0u;
        local.csec_align[c] = env.custom_secs[c].align;
        local.csec_exec[c]  = env.custom_secs[c].is_exec;
    }
    group.sync();

    // 1. Assign 16-byte aligned code offsets & exact reloc offsets for all functions!
    uint32_t fc = td.func_count;
    uint32_t fs_base = td.func_start;
    for (uint32_t base = 0u; base < fc; base += 256u) {
        uint32_t j = base + tid;
        uint32_t sym_id = 0u;
        uint32_t clen = 0u;
        uint32_t rcnt = 0u;
        uint8_t  fsec = 0u; // 0=skip, 1=std .text, >=5=custom

        if (j < fc) {
            FuncJob& fj = d_jobs[fs_base + j];
            uint32_t ff = fj.func_flags;
            if (!(ff & 16u)) {
                sym_id = fj.sym_id;
                if (ff & 64u) {
                    // Hybrid GPU-ELF + Mini-GAS: Mini-GAS defines this FJ_HAS_ASM function!
                    env.syms[sym_id].is_defined = 0;
                    env.syms[sym_id].section = SEC_UNDEF;
                } else {
                    clen = fj.code_len;
                    rcnt = fj.reloc_count;
                    uint8_t sec = env.syms[sym_id].section;
                    if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) {
                        fsec = sec;
                    } else {
                        fsec = SEC_TEXT;
                    }
                }
            }
        }

        int any_cust = group.any(fsec >= SEC_FIRST_CUSTOM);
        if (!any_cust) {
            // Parallel path for ordinary .text functions.
            uint32_t cur_base     = (local.text_off + 15u) & ~15u;
            uint32_t trelocs_base = local.trelocs;
            uint32_t alen  = (fsec == SEC_TEXT) ? ((clen + 15u) & ~15u) : 0u;
            uint32_t rc_in = (fsec == SEC_TEXT) ? rcnt : 0u;
            uint32_t tot_a = 0u, tot_r = 0u;
            uint32_t ex_a = group.exclusive_sum(alen, local.warp, tot_a);
            group.sync();
            uint32_t ex_r = group.exclusive_sum(rc_in, local.warp, tot_r);
            group.sync();

            uint32_t my_end = 0u;
            if (fsec == SEC_TEXT) {
                uint32_t my_off = cur_base + ex_a;
                my_end = my_off + clen;
                FuncJob& fj = d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)(trelocs_base + ex_r); // exact .rela.text start slot!
                SymRec& fs = env.syms[sym_id];
                fs.val        = (int64_t)my_off;
                fs.section    = SEC_TEXT;
                fs.is_defined = 1;
            }
            // Exact text_off = max_{active}(my_off + clen) (handles code_len==0 bit-identically!)
            uint32_t wmax = group.warp_max(my_end);
            if ((tid & 31u) == 0u && wmax > 0u) elf_max(local.text_off, wmax);
            if (tid == 0u) local.trelocs = trelocs_base + tot_r;
            group.sync();
        } else {
            // Rare custom-exec chunk: local sequential scan for exact alignment
            local.fn_sec[tid]  = fsec;
            local.fn_len[tid]  = clen;
            local.fn_rcnt[tid] = rcnt;
            group.sync();
            if (tid == 0u) {
                uint32_t chunk_n = (fc - base < 256u) ? (fc - base) : 256u;
                uint32_t toff = local.text_off;
                uint32_t trel = local.trelocs;
                for (uint32_t k = 0u; k < chunk_n; k++) {
                    uint8_t sc = local.fn_sec[k];
                    if (sc == 0u) continue;
                    if (sc >= SEC_FIRST_CUSTOM) {
                        uint32_t cidx = (uint32_t)(sc - SEC_FIRST_CUSTOM);
                        uint32_t al = (local.csec_align[cidx] >= 16u) ? local.csec_align[cidx] : 16u;
                        uint32_t sz = (local.csec_size[cidx] + al - 1u) & ~(al - 1u);
                        local.fn_off[k]  = sz;
                        local.fn_roff[k] = local.csec_reloc[cidx];
                        local.csec_size[cidx]  = sz + local.fn_len[k];
                        local.csec_reloc[cidx] += local.fn_rcnt[k];
                        local.csec_exec[cidx]  = 1;
                        if (local.csec_align[cidx] < 16u) local.csec_align[cidx] = 16u;
                        local.has_cust_exec = 1u;
                    } else {
                        toff = (toff + 15u) & ~15u;
                        local.fn_off[k]  = toff;
                        local.fn_roff[k] = trel;
                        toff += local.fn_len[k];
                        trel += local.fn_rcnt[k];
                    }
                }
                local.text_off = toff;
                local.trelocs  = trel;
            }
            group.sync();
            if (fsec != 0u) {
                uint32_t my_off = local.fn_off[tid];
                FuncJob& fj = d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)local.fn_roff[tid];
                SymRec& fs = env.syms[sym_id];
                fs.val        = (int64_t)my_off;
                fs.section    = fsec;
                fs.is_defined = 1;
            }
            group.sync();
        }
    }

    // 2. Pack custom data/bss section items sequentially with alignment (ncd <= 512)
    //    and build a shared-memory index sorted by data_off for O(log ncd) reloc remapping.
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    if (ncd > 0u && tid == 0u) {
        uint32_t cd_n = 0u;
        for (uint32_t i = 0u; i < ncd; i++) {
            CustomDataItem& it = env.cdata_items[i];
            if (it.sec_idx >= nc) continue;
            uint32_t cidx = it.sec_idx;
            uint32_t al = it.align ? it.align : 1u;
            if (al > local.csec_align[cidx]) local.csec_align[cidx] = al;
            uint32_t sz = (local.csec_size[cidx] + al - 1u) & ~(al - 1u);
            it.sec_off = sz;
            if (it.sym_id < env.num_syms) {
                env.syms[it.sym_id].val = (int64_t)sz;
            }
            local.csec_size[cidx] = sz + it.size;
            if (it.data_off != UINT32_MAX && it.size > 0u) {
                if (cd_n < MAX_CDATA_ITEMS_TU) {
                    uint32_t doff = it.data_off;
                    if (cd_n == 0u || doff >= local.cd_doff[cd_n - 1u]) {
                        local.cd_doff[cd_n] = doff;
                        local.cd_idx[cd_n]  = i;
                    } else {
                        uint32_t pos = cd_n;
                        while (pos > 0u && local.cd_doff[pos - 1u] > doff) {
                            local.cd_doff[pos] = local.cd_doff[pos - 1u];
                            local.cd_idx[pos]  = local.cd_idx[pos - 1u];
                            --pos;
                        }
                        local.cd_doff[pos] = doff;
                        local.cd_idx[pos]  = i;
                    }
                    cd_n++;
                } else {
                    local.cd_overflow = 1u;
                }
            }
        }
        local.cd_count = cd_n;
    }
    group.sync();

    // 3. Count .rela.data vs custom section data relocs & map custom data reloc offsets!
    uint32_t ndr = env.num_data_relocs;
    if (nc == 0u) {
        if (tid == 0u) local.drelocs = ndr;
    } else if (ndr > 0u) {
        uint32_t cd_n = local.cd_count;
        bool cd_use_bsearch = (local.cd_overflow == 0u);
        uint32_t my_dr = 0u;
        for (uint32_t r = tid; r < ndr; r += 256u) {
            RelocRec& rr = env.data_relocs[r];
            if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                uint8_t cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                elf_add(local.csec_reloc[cidx], 1u);
                if (cd_use_bsearch) {
                    if (cd_n > 0u) {
                        uint32_t lo = 0u, hi = cd_n;
                        while (lo < hi) {
                            uint32_t mid = lo + ((hi - lo) >> 1);
                            if (local.cd_doff[mid] <= rr.offset) lo = mid + 1u;
                            else hi = mid;
                        }
                        if (lo > 0u) {
                            const CustomDataItem& it = env.cdata_items[local.cd_idx[lo - 1u]];
                            if (it.sec_idx == cidx && (rr.offset - it.data_off) < it.size) {
                                rr.offset = it.sec_off + (rr.offset - it.data_off);
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < ncd; i++) {
                        const CustomDataItem& it = env.cdata_items[i];
                        if (it.sec_idx == cidx && it.data_off != UINT32_MAX &&
                            rr.offset >= it.data_off && (rr.offset - it.data_off) < it.size) {
                            rr.offset = it.sec_off + (rr.offset - it.data_off);
                            break;
                        }
                    }
                }
            } else {
                my_dr++;
            }
        }
        uint32_t wdr = group.warp_sum(my_dr);
        if ((tid & 31u) == 0u && wdr > 0u) elf_add(local.drelocs, wdr);
    }
    group.sync();

    // Write back updated custom section descriptors
    for (uint32_t c = tid; c < nc; c += 256u) {
        env.custom_secs[c].size      = local.csec_size[c];
        env.custom_secs[c].reloc_cnt = local.csec_reloc[c];
        env.custom_secs[c].align     = local.csec_align[c];
        env.custom_secs[c].is_exec   = local.csec_exec[c];
    }

    // 4 & 5 FUSED: Parallel alias resolution + ELF symbol & strtab counting in ONE pass!
    uint32_t nsyms = env.num_syms;
    uint32_t my_loc = 0u, my_glb = 0u, my_str = 0u;
    bool my_asm_miss = false;
    for (uint32_t i = tid; i < nsyms; i += 256u) {
        SymRec& s = env.syms[i];
        if (s.is_alias && s.alias_len > 0u) {
            // Follow immutable alias names, never another lane's in-progress
            // definition. The symbol count bounds malformed cycles.
            const SymRec* target = &s;
            bool missed = false;
            for (uint32_t depth = 0u; depth < nsyms; ++depth) {
                const char* name = tu_str_ptr(env, d_src, target->alias_off);
                uint32_t len = target->alias_len;
                int32_t id = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(name, len), name, len);
                if (id < 0) {
                    missed = true;
                    break;
                }
                target = &env.syms[id];
                if (!target->is_alias || !target->alias_len) break;
            }
            if (missed) {
                my_asm_miss = true;
                s.is_defined = 0;
                s.section = SEC_UNDEF;
            } else if (target && (!target->is_alias || !target->alias_len) && target->is_defined) {
                s.section = target->section;
                s.val = target->val;
                s.is_defined = 1;
            } else {
                s.is_defined = 0;
                s.section = SEC_UNDEF;
            }
        }
        uint8_t kind = gpu::load(&s.kind);
        uint8_t link = gpu::load(&s.linkage);
        if ((kind != SYM_VAR && kind != SYM_FUNC) || link == LINK_LOCAL) continue;
        if (link == LINK_STATIC) my_loc++; else my_glb++;
        uint32_t alen = gpu::load(&s.asm_name_len);
        uint32_t nlen = (alen > 0u) ? alen : gpu::load(&s.name_len);
        my_str += nlen + 1u;
    }

    // Lazy O(S + A) asm_name resolution pass: only runs if an alias missed env.sym_hash.
    if (group.any(my_asm_miss)) {
        bool use_hash = (env.tag_hash != nullptr);
        if (use_hash) {
            uint32_t mask = TU_SYM_HASH_CAP - 1u;
            for (uint32_t slot = tid; slot < TU_SYM_HASH_CAP; slot += 256u) {
                env.tag_hash[slot] = -1;
            }
            if (tid == 0u) local.asm_overflow = 0u;
            group.sync();
            for (uint32_t k = tid; k < nsyms; k += 256u) {
                uint32_t alen = gpu::load(&env.syms[k].asm_name_len);
                if (alen > 0u) {
                    const char* anm = tu_str_ptr(env, d_src, gpu::load(&env.syms[k].asm_name_off));
                    uint32_t slot = (uint32_t)(fnv1a_hash(anm, alen) & mask);
                    bool inserted = false;
                    for (uint32_t p = 0u; p < ELF_ASM_HASH_PROBE_LIMIT; ++p) {
                        uint32_t idx = (slot + p) & mask;
                        if (gpu::atomic_cas(&env.tag_hash[idx], -1, (int32_t)k) == -1) {
                            inserted = true;
                            break;
                        }
                    }
                    if (!inserted) elf_add(local.asm_overflow, 1u);
                }
            }
            group.sync();
            if (local.asm_overflow != 0u) use_hash = false;
        }
        for (uint32_t i = tid; i < nsyms; i += 256u) {
            SymRec& s = env.syms[i];
            if (s.is_alias && s.alias_len > 0u && !s.is_defined) {
                const SymRec* target = &s;
                for (uint32_t depth = 0u; depth < nsyms; ++depth) {
                    const char* name = tu_str_ptr(env, d_src, target->alias_off);
                    uint32_t len = target->alias_len;
                    uint64_t h = fnv1a_hash(name, len);
                    int32_t id = tu_find_sym_ro(env, d_src, env.sym_hash, h, name, len);
                    if (id < 0) {
                        id = use_hash
                            ? elf_find_asm_hash(env, d_src, h, name, len)
                            : elf_find_asm_linear(env, d_src, nsyms, name, len);
                    }
                    target = id < 0 ? nullptr : &env.syms[id];
                    if (!target || !target->is_alias || !target->alias_len) break;
                }
                if (target && (!target->is_alias || !target->alias_len) && target->is_defined) {
                    s.section = target->section;
                    s.val = target->val;
                    s.is_defined = 1;
                } else {
                    s.is_defined = 0;
                    s.section = SEC_UNDEF;
                }
            }
        }
    }

    uint32_t w_loc = group.warp_sum(my_loc);
    uint32_t w_glb = group.warp_sum(my_glb);
    uint32_t w_str = group.warp_sum(my_str);

    if (tid == 0u) { local.tot_loc = 0u; local.tot_glb = 0u; local.tot_str = 0u; }
    group.sync();
    if ((tid & 31u) == 0u) {
        if (w_loc) elf_add(local.tot_loc, w_loc);
        if (w_glb) elf_add(local.tot_glb, w_glb);
        if (w_str) elf_add(local.tot_str, w_str);
    }
    group.sync();

    // 6. Compute shstrtab size and total ELF64 size (thread 0)
    if (tid == 0u) {
        uint32_t text_off   = local.text_off;
        uint32_t trelocs    = local.trelocs;
        uint32_t drelocs    = local.drelocs;
        uint32_t n_local    = 5u + nc + local.tot_loc;
        uint32_t n_elf_syms = n_local + local.tot_glb;
        uint32_t strtab_sz  = 1u + local.tot_str;

        uint64_t shstr_sz = 90u;
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            shstr_sz += env.custom_secs[c].name_len + 1u;
            if (local.csec_reloc[c] > 0u) {
                n_crelas++;
                shstr_sz += 5u + env.custom_secs[c].name_len + 1u;
            }
        }
        uint32_t num_elf_secs = 11u + nc + n_crelas;

        // A TU's code, data and relocation buffers can each fit their
        // fields while the combined ELF object overflows a 32-bit offset.
        auto align16 = [](uint64_t v) { return (v + 15u) & ~uint64_t(15); };
        uint64_t sz = sizeof(Elf64_Ehdr_Dev);
        sz = align16(sz) + text_off;
        sz = align16(sz) + env.rodata_size;
        sz = align16(sz) + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = local.csec_align[c];
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                sz = (sz + al - 1u) & ~uint64_t(al - 1u);
                sz += local.csec_size[c];
            }
        }
        sz = align16(sz) + n_elf_syms * sizeof(Elf64_Sym_Dev);
        sz = align16(sz) + strtab_sz;
        sz = align16(sz) + trelocs * sizeof(Elf64_Rela_Dev);
        sz = align16(sz) + drelocs * sizeof(Elf64_Rela_Dev);
        for (uint32_t c = 0u; c < nc; c++) {
            if (local.csec_reloc[c] > 0u) {
                sz = align16(sz) + local.csec_reloc[c] * sizeof(Elf64_Rela_Dev);
            }
        }
        sz = align16(sz) + shstr_sz;
        sz = align16(sz) + num_elf_secs * sizeof(Elf64_Shdr_Dev);

        ElfOutputDesc desc{};
        desc.out_off          = 0u;
        desc.out_size         = sz > UINT32_MAX ? UINT32_MAX : uint32_t(sz);
        desc.text_size        = text_off;
        desc.text_reloc_count = trelocs;
        desc.data_reloc_count = drelocs;
        desc.sym_local_cnt    = n_local;
        desc.sym_total_cnt    = n_elf_syms;
        desc.strtab_size      = strtab_sz;
        desc.text_off         = 0u;
        desc.relat_off        = 0u;
        desc.has_cust_exec    = local.has_cust_exec;
        desc.pad              = 0u;
        d_out[tu]             = desc;
        d_tu_elf_sizes[tu]    = desc.out_size;
    }
    });
}

// ============================================================
// Stage 2A: 256-Thread Block-Parallel Headers + .symtab + .strtab + .rela.data + Data/Rodata
// (Caller zeroes d_elf_buf via a device memset before launch!)
// ============================================================
GPUCC_ELF_KERNEL k_elf_emit_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    const uint32_t* __restrict__ d_tu_elf_offs,
    uint8_t* __restrict__ d_elf_buf,
    uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t emit_text_inline = 1u)
{
    return elf_groups<ElfEmitTus, ElfEmitStorage>(num_tus,
            [=](uint32_t tu, ElfGroup group, ElfEmitStorage& local) {
    uint32_t tid = group.tid();
    const TuDesc& td = d_tus[tu];
    const TuEnv& env = d_envs[tu];
    const ElfOutputDesc& eo = d_out[tu];
    uint32_t base_off = d_tu_elf_offs[tu];
    if (tid == 0u) d_out[tu].out_off = base_off;

    uint32_t total_sz = eo.out_size;
    if (total_sz == 0u) return;

    uint8_t* out = d_elf_buf + base_off;
    uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    auto align16 = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };

    // 1. Thread 0 computes exact section offsets and emits Ehdr, Shdr, shstrtab, and section syms
    if (tid == 0u) {
        uint32_t text_sz    = eo.text_size;
        uint32_t trelocs    = eo.text_reloc_count;
        uint32_t drelocs    = eo.data_reloc_count;
        uint32_t n_local    = eo.sym_local_cnt;
        uint32_t n_total    = eo.sym_total_cnt;
        uint32_t strtab_sz  = eo.strtab_size;
        uint32_t symtab_sz  = n_total * (uint32_t)sizeof(Elf64_Sym_Dev);

        uint32_t sec_symtab = 5u + nc;
        uint32_t sec_strtab = 6u + nc;
        uint32_t sec_relat  = 7u + nc;
        uint32_t sec_relad  = 8u + nc;
        uint32_t sec_shstr  = 9u + nc;
        uint32_t sec_gnustk = 10u + nc;

        uint32_t cur = sizeof(Elf64_Ehdr_Dev);
        local.text_off   = align16(cur); cur = local.text_off + text_sz;
        local.rodata_off = align16(cur); cur = local.rodata_off + env.rodata_size;
        local.data_off   = align16(cur); cur = local.data_off + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = env.custom_secs[c].align;
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                cur = (cur + al - 1u) & ~(al - 1u);
                local.csec_off[c] = cur;
                cur += env.custom_secs[c].size;
            } else {
                local.csec_off[c] = cur;
            }
            local.crpos[c] = 0u;
        }
        local.symtab_off = align16(cur); cur = local.symtab_off + symtab_sz;
        local.strtab_off = align16(cur); cur = local.strtab_off + strtab_sz;
        local.relat_off  = align16(cur); cur = local.relat_off  + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        local.relad_off  = align16(cur); cur = local.relad_off  + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                local.crela_off[c] = align16(cur);
                cur = local.crela_off[c] + env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev);
                n_crelas++;
            } else {
                local.crela_off[c] = 0u;
            }
        }

        local.shstr_off = align16(cur);
        const char base_shstr[] = "\0.text\0.rodata\0.data\0.bss\0.symtab\0.strtab\0.rela.text\0.rela.data\0.shstrtab\0.note.GNU-stack";
        uint32_t shstr_pos = (uint32_t)sizeof(base_shstr);
        for (uint32_t k = 0u; k < shstr_pos; k++) out[local.shstr_off + k] = (uint8_t)base_shstr[k];
        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            const char* cnm = tu_str_ptr(env, d_src, cs.name_off);
            local.csec_shname[c] = shstr_pos;
            for (uint32_t k = 0u; k < cs.name_len; k++) out[local.shstr_off + shstr_pos++] = (uint8_t)cnm[k];
            out[local.shstr_off + shstr_pos++] = 0;
            if (cs.reloc_cnt > 0u) {
                local.crela_shname[c] = shstr_pos;
                const char pfx[] = ".rela";
                for (int k = 0; k < 5; k++) out[local.shstr_off + shstr_pos++] = (uint8_t)pfx[k];
                for (uint32_t k = 0u; k < cs.name_len; k++) out[local.shstr_off + shstr_pos++] = (uint8_t)cnm[k];
                out[local.shstr_off + shstr_pos++] = 0;
            }
        }
        cur = local.shstr_off + shstr_pos;
        local.shdr_off = align16(cur);

        // Save .text and .rela.text offsets for Stage 2B (k_elf_emit_funcs)
        d_out[tu].text_off  = local.text_off;
        d_out[tu].relat_off = local.relat_off;

        uint32_t num_elf_secs = 11u + nc + n_crelas;

        // Emit ELF64 Header
        Elf64_Ehdr_Dev* eh = (Elf64_Ehdr_Dev*)out;
        eh->e_ident[0] = 0x7F; eh->e_ident[1] = 'E'; eh->e_ident[2] = 'L'; eh->e_ident[3] = 'F';
        eh->e_ident[4] = 2; eh->e_ident[5] = 1; eh->e_ident[6] = 1;
        eh->e_type      = 1;  // ET_REL
        eh->e_machine   = 62; // EM_X86_64
        eh->e_version   = 1;
        eh->e_shoff     = local.shdr_off;
        eh->e_ehsize    = sizeof(Elf64_Ehdr_Dev);
        eh->e_shentsize = sizeof(Elf64_Shdr_Dev);
        eh->e_shnum     = (uint16_t)num_elf_secs;
        eh->e_shstrndx  = (uint16_t)sec_shstr;

        // Emit Section Headers
        Elf64_Shdr_Dev* sh = (Elf64_Shdr_Dev*)(out + local.shdr_off);
        sh[1] = {1,  1, 6, 0, local.text_off,   text_sz,         0, 0, 16, 0};
        sh[2] = {7,  1, 2, 0, local.rodata_off, env.rodata_size, 0, 0, 16, 0};
        sh[3] = {15, 1, 3, 0, local.data_off,   env.data_size,   0, 0, 16, 0};
        sh[4] = {21, 8, 3, 0, local.data_off + env.data_size, env.bss_size, 0, 0, 16, 0};
        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            uint32_t shtype  = cs.is_nobits ? 8u : 1u;
            uint64_t shflags = cs.is_exec ? 6ULL : (cs.is_write ? 3ULL : 2ULL);
            uint64_t shalign = cs.align ? (uint64_t)cs.align : 1ULL;
            sh[5u + c] = {local.csec_shname[c], shtype, shflags, 0, local.csec_off[c], cs.size, 0, 0, shalign, 0};
        }
        sh[sec_symtab] = {26, 2, 0,    0, local.symtab_off, symtab_sz, sec_strtab, n_local, 8, sizeof(Elf64_Sym_Dev)};
        sh[sec_strtab] = {34, 3, 0,    0, local.strtab_off, strtab_sz, 0, 0, 1, 0};
        sh[sec_relat]  = {42, 4, 0x40, 0, local.relat_off,  trelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_TEXT, 8, sizeof(Elf64_Rela_Dev)};
        sh[sec_relad]  = {53, 4, 0x40, 0, local.relad_off,  drelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_DATA, 8, sizeof(Elf64_Rela_Dev)};
        sh[sec_shstr]  = {64, 3, 0,    0, local.shstr_off,  shstr_pos, 0, 0, 1, 0};
        sh[sec_gnustk] = {74, 1, 0,    0, local.shdr_off,   0,         0, 0, 1, 0};

        uint32_t rsec_idx = 11u + nc;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                sh[rsec_idx++] = {local.crela_shname[c], 4, 0x40, 0, local.crela_off[c],
                                  env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev),
                                  sec_symtab, 5u + c, 8, sizeof(Elf64_Rela_Dev)};
            }
        }

        // Section symbols 1 .. 4+nc (STT_SECTION = 3, STB_LOCAL = 0)
        Elf64_Sym_Dev* esyms = (Elf64_Sym_Dev*)(out + local.symtab_off);
        for (uint16_t sec = 1; sec < (uint16_t)(5u + nc); sec++) {
            elf_write_sym_64(esyms, sec, 0u, 3u, 0u, sec, 0ULL, 0ULL);
        }
    }
    group.sync();

    // 2. Parallel .symtab, .strtab and symbol-map construction.
    Elf64_Sym_Dev* esyms = (Elf64_Sym_Dev*)(out + local.symtab_off);
    char* strtab = (char*)(out + local.strtab_off);
    uint32_t nsyms = env.num_syms;
    uint32_t loc_cur = 5u + nc;
    uint32_t glb_cur = eo.sym_local_cnt;
    uint32_t str_cur = 1u;

    for (uint32_t base = 0u; base < nsyms; base += 256u) {
        uint32_t i = base + tid;
        bool keep = false;
        bool is_local = false;
        uint32_t nlen = 0u;
        uint32_t name_off_sel = 0u;
        uint8_t kind = 0u;
        if (i < nsyms) {
            const SymRec& s = env.syms[i];
            kind = gpu::load(&s.kind);
            uint8_t link = gpu::load(&s.linkage);
            if ((kind == SYM_VAR || kind == SYM_FUNC) && link != LINK_LOCAL) {
                keep = true;
                is_local = (link == LINK_STATIC);
                uint32_t alen = gpu::load(&s.asm_name_len);
                if (alen > 0u) {
                    name_off_sel = gpu::load(&s.asm_name_off);
                    nlen = alen;
                } else {
                    name_off_sel = gpu::load(&s.name_off);
                    nlen = gpu::load(&s.name_len);
                }
            }
        }

        uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
        uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
        uint32_t packed_tot = 0u, str_tot = 0u;
        uint32_t packed_ex = group.exclusive_sum(packed_in, local.warp, packed_tot);
        group.sync();
        uint32_t str_ex = group.exclusive_sum(slen_in, local.warp, str_tot);
        group.sync();

        if (i < nsyms) {
            if (!keep) {
                sym_map[i] = 0u;
            } else {
                const SymRec& s = env.syms[i];
                uint32_t eidx = is_local
                    ? (loc_cur + (packed_ex >> 16))
                    : (glb_cur + (packed_ex & 0xFFFFu));
                uint32_t name_idx = str_cur + str_ex;
                sym_map[i] = eidx;

                // Copy symbol name into .strtab in parallel across all 256 threads!
                const char* nm = tu_str_ptr(env, d_src, name_off_sel);
                char* dst_s = strtab + name_idx;
                for (uint32_t k = 0u; k < nlen; k++) dst_s[k] = gpu::load(nm + k);
                dst_s[nlen] = '\0';

                uint8_t is_def  = gpu::load(&s.is_defined);
                uint8_t is_weak = gpu::load(&s.is_weak);
                uint8_t sec     = gpu::load(&s.section);
                uint8_t bind = is_local ? 0u : (is_weak ? 2u : 1u);
                uint8_t stt  = is_def ? ((kind == SYM_FUNC) ? 2u : 1u) : 0u;
                uint16_t shndx = ELF_SHN_UNDEF;
                if (is_def) {
                    if (sec >= 1u && sec <= 4u) shndx = sec;
                    else if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) shndx = sec;
                }
                uint64_t st_val = is_def ? (uint64_t)s.val : 0ULL;
                uint64_t st_sz  = (is_def && kind == SYM_VAR && s.type_id < env.num_types)
                                  ? (uint64_t)gpu::load(&env.types[s.type_id].size) : 0ULL;

                elf_write_sym_64(esyms, eidx, name_idx, (uint8_t)((bind << 4) | stt), 0u, shndx, st_val, st_sz);
            }
        }
        loc_cur += (packed_tot >> 16);
        glb_cur += (packed_tot & 0xFFFFu);
        str_cur += str_tot;
    }
    group.sync();

    // 3. Emit custom-exec functions (or ALL functions when emit_text_inline == 1 for Arch A/B!)
    if (eo.has_cust_exec || emit_text_inline) {
        uint32_t fc = td.func_count;
        uint32_t fs_base = td.func_start;
        for (uint32_t j = 0u; j < fc; j++) {
            const FuncJob& fj = d_jobs[fs_base + j];
            if (fj.func_flags & (16u | 64u)) continue;
            uint8_t fsec = env.syms[fj.sym_id].section;
            bool is_cust = (fsec >= SEC_FIRST_CUSTOM && (uint32_t)(fsec - SEC_FIRST_CUSTOM) < nc);
            if (!emit_text_inline && !is_cust) continue;

            uint32_t base_sec_off = is_cust ? local.csec_off[fsec - SEC_FIRST_CUSTOM] : local.text_off;
            elf_copy<256>(tid, out + base_sec_off + fj.text_sec_off, d_code_arena + fj.code_off, fj.code_len);

            uint32_t rcnt = fj.reloc_count;
            if (rcnt > 0u) {
                uint32_t rbase_off = is_cust ? local.crela_off[fsec - SEC_FIRST_CUSTOM] : local.relat_off;
                uint32_t rsec_off = (uint32_t)fj.error_code;
                Elf64_Rela_Dev* rdst = (Elf64_Rela_Dev*)(out + rbase_off) + rsec_off;
                for (uint32_t k = tid; k < rcnt; k += 256u) {
                    const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                    uint32_t esym = 0u; int64_t add = 0;
                    elf_resolve_reloc(rr, sym_map, esym, add);
                    elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                      ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                }
                if (is_cust && tid == 0u) {
                    uint32_t cidx = fsec - SEC_FIRST_CUSTOM;
                    uint32_t end_p = rsec_off + rcnt;
                    if (end_p > local.crpos[cidx]) local.crpos[cidx] = end_p;
                }
            }
        }
        group.sync();
    }

    // 4. 256-Thread Parallel .rela.data & Custom Data Section Relocations
    uint32_t ndr = env.num_data_relocs;
    Elf64_Rela_Dev* rdata = (Elf64_Rela_Dev*)(out + local.relad_off);
    if (nc == 0u) {
        // Direct indexing when all data relocations belong to .rela.data.
        for (uint32_t k = tid; k < ndr; k += 256u) {
            const RelocRec rr = env.data_relocs[k];
            uint32_t esym = 0u; int64_t add = 0;
            elf_resolve_reloc(rr, sym_map, esym, add);
            elf_write_rela_64(rdata, k, (uint64_t)rr.offset,
                              ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
        }
    } else if (ndr > 0u) {
        uint32_t rdpos = 0u;
        for (uint32_t base = 0u; base < ndr; base += 256u) {
            uint32_t k = base + tid;
            uint8_t cidx = 0xFFu;
            bool is_std = false;
            RelocRec rr{};
            if (k < ndr) {
                rr = env.data_relocs[k];
                if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                    cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                } else {
                    is_std = true;
                }
            }
            int any_cust = group.any(cidx != 0xFFu);
            uint32_t std_tot = 0u;
            uint32_t std_ex = group.exclusive_sum(is_std ? 1u : 0u, local.warp, std_tot);
            group.sync();
            if (any_cust) {
                local.dr_cidx[tid] = cidx;
                group.sync();
                if (tid == 0u) {
                    uint32_t cn = (ndr - base < 256u) ? (ndr - base) : 256u;
                    for (uint32_t m = 0u; m < cn; m++) {
                        uint8_t ci = local.dr_cidx[m];
                        if (ci != 0xFFu) local.dr_pos[m] = local.crpos[ci]++;
                    }
                }
                group.sync();
            }
            if (k < ndr) {
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                if (is_std) {
                    elf_write_rela_64(rdata, rdpos + std_ex, (uint64_t)rr.offset,
                                      ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                } else {
                    Elf64_Rela_Dev* rcd = (Elf64_Rela_Dev*)(out + local.crela_off[cidx]);
                    elf_write_rela_64(rcd, local.dr_pos[tid], (uint64_t)rr.offset,
                                      ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                }
            }
            rdpos += std_tot;
            group.sync();
        }
    }

    // 5. Vectorized 128-bit Block Copy of .rodata, .data, and Custom Data Items
    elf_copy<256>(tid, out + local.rodata_off, env.rodata, env.rodata_size);
    elf_copy<256>(tid, out + local.data_off,   env.data,   env.data_size);
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    for (uint32_t m = 0u; m < ncd; m++) {
        const CustomDataItem& it = env.cdata_items[m];
        if (it.sec_idx >= nc || it.data_off == UINT32_MAX || env.custom_secs[it.sec_idx].is_nobits) continue;
        elf_copy<256>(tid, out + local.csec_off[it.sec_idx] + it.sec_off, env.data + it.data_off, it.size);
    }
    });
}

// ============================================================
// Stage 2B: Global 1-Warp-Per-Function Code Copy & .rela.text Emission!
// Launched as <<<min((num_jobs + 3) / 4, 65535), 128>>> (4 warps/block = 1 warp/func)
// ============================================================
GPUCC_ELF_KERNEL k_elf_emit_funcs(
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const ElfOutputDesc* __restrict__ d_out,
    uint8_t* __restrict__ d_elf_buf,
    const uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu)
{
    uint32_t groups = num_jobs / 4u + (num_jobs % 4u != 0u);
    if (groups > 65535u) groups = 65535u;
    return elf_groups<ElfEmitFuncs, void>(groups, [=](uint32_t block, ElfGroup group) {
    uint32_t tid = group.tid();
    uint32_t lane = tid & 31u;
    uint32_t w_stride = group.group_count() * 4u;
    for (uint32_t j = block * 4u + (tid >> 5); j < num_jobs; j += w_stride) {
        const FuncJob fj = d_jobs[j];
        if (fj.func_flags & (16u | 64u)) continue;
        uint32_t tu = fj.tu_id;
        const ElfOutputDesc eo = d_out[tu];
        if (eo.out_size == 0u) continue;
        const TuEnv& env = d_envs[tu];
        if (gpu::load(&env.syms[fj.sym_id].section) != SEC_TEXT) continue; // custom exec handled in Stage 2A

        uint8_t* out = d_elf_buf + eo.out_off;

        // Coalesced 32-lane machine code copy into .text
        elf_copy<32>(lane, out + eo.text_off + fj.text_sec_off,
                     d_code_arena + fj.code_off, fj.code_len);

        // Coalesced 32-lane .rela.text emission
        uint32_t rcnt = fj.reloc_count;
        if (rcnt > 0u) {
            uint32_t rsec_off = (uint32_t)fj.error_code;
            Elf64_Rela_Dev* rdst = (Elf64_Rela_Dev*)(out + eo.relat_off) + rsec_off;
            const uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;
            for (uint32_t k = lane; k < rcnt; k += 32u) {
                const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                  ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
            }
        }
    }
    });
}

#undef GPUCC_ELF_KERNEL
#ifdef GPUCC_SYCL
} // namespace gpu
#endif
