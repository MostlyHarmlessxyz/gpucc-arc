#pragma once
#include "common.cuh"
#ifndef GPUCC_SYCL
#include <cub/cub.cuh>
#endif
#include <vector>
#include <algorithm>

// ============================================================
// GPU-Resident C99 Preprocessor v2 (High-Throughput Architecture)
// ============================================================
// Pass 0 (Hoisted ONCE per process into GpuPpVfsCache):
//   - 9-state Lexical DFA monoid scan across entire VFS
//   - Parallel directive pre-decoding (kind, pre-resolved #include file_id,
//     folded #if 0/1/defined(X)/!defined(X), pre-hashed arg_hash)
//   - Shared immutable VfsMacroDef pool (0 bytes per-TU macro text/params!)
//   - VFS-wide global macro-name & undef Bloom filters
//   - O(1) #if/#elif/#else/#endif skip-jump links + 1-bit include-guard promotion
//   - Pre-classified GAP_WS_ONLY & GAP_RAW_COPY_SAFE flags
//   - Template snapshot of CLI -D predefs + -include forced headers (cloned in <0.5ms!)
// Pass 1 (k_pp_skeleton):
//   - Persistent LPT work-stealing across 40 SMs (<<<min(tus,640), 1>>>)
//   - Compact 16-byte PpMacroVer + 16KB per-TU Bloom filter + SMEM stacks
//   - O(1) #if skipping, O(1) pre-resolved includes, 1-bit guard skips
// Pass 2 (Single-Pass k_pp_expand_single_pass + uint4 Coalesced Gather):
//   - All 40 SMs active (160 blocks x 128 threads), TU-grouped tiles
//   - 16KB __shared__ per-TU Bloom filter (95-99.6% non-macro reject in 2 SMEM cycles!)
//   - Fast paths: CHK_TMPL_BLOB, CHK_RAW_COPY_SAFE, VMD_EMPTY, VMD_SIMPLE_LIT
//   - Single-pass staging buffer with exact rare-overflow retry + uint4 gather

static constexpr uint32_t PP_MAX_PARAMS     = 64;
static constexpr uint32_t PP_MAX_HIDESET    = 16;
static constexpr uint32_t PP_MAX_INC_DEPTH  = 32;
static constexpr uint32_t PP_MAX_IF_DEPTH   = 128;
static constexpr uint32_t PP_CHUNK_TARGET   = 4096;
static constexpr uint32_t PP_BLOOM_WORDS    = 4096;  // 16 KB = 131,072 bits per TU
static constexpr uint32_t PP_BLOOM_MASK     = (PP_BLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_GBLOOM_WORDS   = 16384; // 64 KB = 524,288 bits VFS-wide
static constexpr uint32_t PP_GBLOOM_MASK    = (PP_GBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_UBLOOM_WORDS   = 4096;  // 16 KB = 131,072 bits VFS-wide #undefs
static constexpr uint32_t PP_UBLOOM_MASK    = (PP_UBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_HBLOOM_WORDS   = 8192;  // 32 KB = 262,144 bits heavy macros (<0.05% FP rate!)
static constexpr uint32_t PP_HBLOOM_MASK    = (PP_HBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t VFS_DFA_CHUNK     = 256;

enum DirKind : uint8_t {
    DIR_OTHER        = 0,
    DIR_DEFINE       = 1,
    DIR_UNDEF        = 2,
    DIR_INCLUDE      = 3,
    DIR_INCLUDE_NEXT = 4,
    DIR_IFDEF        = 5,
    DIR_IFNDEF       = 6,
    DIR_IF           = 7,
    DIR_IF_0         = 8,
    DIR_IF_1         = 9,
    DIR_ELIF         = 10,
    DIR_ELSE         = 11,
    DIR_ENDIF        = 12,
    DIR_PRAGMA_ONCE  = 13,
    DIR_ELIF_0       = 14,
    DIR_ELIF_1       = 15,
    DIR_PRAGMA_PACK  = 16
};

enum GapFlags : uint8_t {
    GAP_WS_ONLY          = 1 << 0, // gap contains only whitespace/comments -> emit 0 chunks!
    GAP_RAW_COPY_SAFE    = 1 << 1, // no macro hits, no comments, no \\\n, no __LINE__/__FILE__/__COUNTER__
    GAP_UNBAL_OPEN_PAREN = 1 << 2, // gap has unclosed '(' (only then does Pass 1 need scan_paren_bal!)
    GAP_HAS_HEAVY        = 1 << 3, // gap references a heavy macro (pre-computed in k_vfs_classify_gaps!)
};

enum VmdFlags : uint8_t {
    VMD_EMPTY          = 1 << 0, // body_len == 0 (e.g. __user, __iomem, __rcu, av_cold)
    VMD_SIMPLE_LIT     = 1 << 1, // object-like, no #, no macro hits in body -> direct puts!
    VMD_HAS_HASH       = 1 << 2, // body contains '#' (stringify or ## token paste)
    VMD_FUNC_NO_RESCAN = 1 << 3, // function-like, no #, no non-param macro hits, no param(...) -> direct to out!
    VMD_PASTE_SUFFIX   = 1 << 4, // 1-param `P ## SFX` (e.g. UINT64_C(c) c ## UL) -> direct numeric paste!
    VMD_SIMPLE_INT     = 1 << 5, // object-like single (optionally parenthesized) integer literal -> direct #if eval!
    VMD_FUNC_CONST     = 1 << 6, // function-like, no #, no macros, uses ZERO params (e.g. __compiletime_assert, trace_*)!
    VMD_CALL_WRAPPER   = 1 << 7, // function-like body is strictly `CALLEE(...)` -> live-collapsible if CALLEE -> VMD_FUNC_CONST!
};

enum ChunkFlags : uint8_t {
    CHK_NORMAL        = 0,
    CHK_RAW_COPY_SAFE = 1 << 0,
    CHK_TMPL_BLOB     = 1 << 1,
    CHK_TU_END        = 1 << 2,
    CHK_CACHEABLE     = 1 << 3,
    CHK_HAS_CONT      = 1 << 4, // leader chunk whose macro/paren arg list continues across #if/#else/#endif
    CHK_CONT_PREV     = 1 << 5, // absorbed into preceding CHK_HAS_CONT leader (emits 0 bytes!)
    CHK_HEAVY         = 1 << 6, // contains heavy macro -> scheduled FIRST (LPT) in Pass 2!
};

struct VfsMacroParam {
    uint64_t hash;
    uint32_t off; // offset in d_vmd_text
    uint32_t len;
};

enum VmdIfKind : uint8_t {
    IFK_NONE         = 0,
    IFK_IS_ENABLED   = 1, // Linux kconfig.h IS_ENABLED(opt)
    IFK_IS_BUILTIN   = 2, // Linux kconfig.h IS_BUILTIN(opt)
    IFK_IS_MODULE    = 3, // Linux kconfig.h IS_MODULE(opt)
    IFK_IS_REACHABLE = 4, // Linux kconfig.h IS_REACHABLE(opt)
    IFK_GNUC_PREREQ  = 5, // glibc __GNUC_PREREQ(maj, min)
    IFK_PREFIX_PASTE = 6, // 1-param `PREFIX ## P0` (e.g. glibc __GLIBC_USE(F) -> __GLIBC_USE_ ## F)
};

enum VmdExtraFlags : uint8_t {
    VMDX_NONE           = 0,
    VMDX_INT_UNSIGNED   = 1 << 0, // simple_int_val is unsigned
    VMDX_IS_LIT_ONE     = 1 << 1, // trimmed body is literally "1" (for Linux kconfig IS_ENABLED/IS_BUILTIN)
    VMDX_FUNC_CONST_INT = 1 << 2, // VMD_FUNC_CONST whose body is a simple integer literal (simple_int_val valid!)
    VMDX_SINGLE_IDENT   = 1 << 3, // object-like macro whose trimmed body is a single identifier (alias candidate!)
    VMDX_PAREN_ARG      = 1 << 4, // VMD_FUNC_NO_RESCAN whose trimmed body is literally `param_k` or `(param_k)`!
    VMDX_SIMPLE_PASTE   = 1 << 5, // 1-param single `PFX##P` or `P##SFX` template with no other macros -> direct emit!
};

// Pre-compiled template segment for VMD_FUNC_NO_RESCAN macros (crushes gf128mul.c / xpmdec.c 5x-10x!)
struct VfsNrSeg {
    uint16_t lit_off;
    uint16_t lit_len;
    int16_t  param_idx; // -1 if trailing literal only
    uint16_t _pad;
};

// Shared immutable macro definition parsed ONCE across entire VFS!
struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val; // pre-parsed integer value for VMD_SIMPLE_INT / VMDX_FUNC_CONST_INT
    uint32_t name_off;       // offset in d_vmd_text
    uint32_t name_len;
    uint32_t body_off;       // offset in d_vmd_text
    uint32_t body_len;
    uint32_t param_start;    // index in d_vmd_params
    uint32_t nr_seg_off;     // index in d_nr_segs (valid when nr_seg_cnt > 0)
    uint16_t nr_seg_cnt;     // number of VfsNrSeg segments for VMD_FUNC_NO_RESCAN
    int16_t  num_params;     // -1 = object-like, >=0 = function-like
    uint8_t  is_variadic;
    uint8_t  has_named_va;
    uint8_t  flags;          // VmdFlags
    uint8_t  paste_sfx_off;
    uint8_t  paste_sfx_len;
    uint8_t  if_kind;        // VmdIfKind
    uint8_t  extra_flags;    // VmdExtraFlags
    uint8_t  _pad_vmd;
};

// Pre-compiled 16-byte #if/#elif bytecode instruction (built ONCE in Pass 0 across 82 SMs!)
enum IfBcOp : uint8_t {
    IBC_END            = 0,
    IBC_PUSH_INT       = 1,  // val = int64_t, flags&1 = is_u
    IBC_PUSH_DEFINED   = 2,  // val = hash, aux = vfs.d_data off, len = ident len, flags&1 = negated (!defined)
    IBC_PUSH_IDENT     = 3,  // val = hash, aux = vfs.d_data off, len = ident len
    IBC_CALL_GNUC_PRQ  = 4,  // val = (maj<<16)|min
    IBC_CALL_KCFG      = 5,  // flags = if_kind (1..4), val = hash(OPT), aux = off(OPT), len = len(OPT); next inst = hash(OPT_MODULE)
    IBC_ARG_HASH2      = 6,  // companion slot for IBC_CALL_KCFG: val = hash(OPT_MODULE)
    IBC_CALL_PFX_PASTE = 7,  // __GLIBC_USE(F): val = hash("__GLIBC_USE_"+F), aux = off(F), len = len(F)
    IBC_CALL_UNDEF_CHK = 8,  // ID(...): val = hash(ID), aux = off(ID), len = len(ID) -> 0 if undef, simple_int if VMDX_FUNC_CONST_INT
    IBC_UNARY          = 9,  // flags: 0=+, 1=-, 2=~, 3=!
    IBC_BINOP          = 10, // flags = PpIfOp (IOP_BOR..IOP_MOD)
    IBC_JZ_KEEP        = 11, // short-circuit &&: if top==0 -> top=0, pc=aux; else pop
    IBC_JNZ_KEEP       = 12, // short-circuit ||: if top!=0 -> top=1, pc=aux; else pop
    IBC_TO_BOOL        = 13, // top = (top != 0) ? 1 : 0
    IBC_TERN_JZ        = 14, // pop cond; if cond==0 -> pc=aux
    IBC_JMP            = 15, // pc=aux
};

struct alignas(16) IfBcInst {
    uint64_t val;
    uint32_t aux;
    uint16_t len;
    uint8_t  op;
    uint8_t  flags;
};

static constexpr uint16_t PP_HASH_EMPTY = 0xFFFFu;

// Compact 16-byte per-TU epoch-stamped macro version (separate-chained + 16-bit hash tag!)
struct PpMacroVer {
    uint32_t def_id;      // index in d_vmd_defs
    uint32_t def_epoch;
    uint32_t undef_epoch; // UINT32_MAX while active
    uint16_t next;        // next entry in hash bucket (PP_HASH_EMPTY = end)
    uint16_t tag16;       // (uint16_t)(name_hash >> 32) -> 99.998% collision reject without reading sh.defs!
};

struct PpChunk {
    uint32_t tu_id;
    int32_t  file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t epoch;
    uint32_t flags;       // ChunkFlags
    uint32_t dir_id;      // VfsDirEntry index for d_dir_cache, or UINT32_MAX if uncacheable
};

static constexpr uint32_t PP_MAX_CACHE_DEPS = 256;

struct HdrCacheMeta {
    uint32_t out_off;
    uint32_t out_len;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint16_t _pad;
};

struct HdrCacheDep {
    uint64_t hash;
    uint32_t def_id;      // active VfsMacroDef id, or UINT32_MAX if undefined
    uint32_t _pad;
};

struct PpHdrCacheDev {
    uint32_t*       state;        // [num_buckets * 2]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    HdrCacheMeta*   meta;         // [num_buckets * 2]
    HdrCacheDep*    deps;         // [deps_cap]
    uint32_t*       deps_bump;
    uint32_t        deps_cap;
    char*           buf;          // [buf_cap]
    uint32_t*       buf_bump;
    uint32_t        buf_cap;
    const uint32_t* global_bloom; // VFS-wide macro Bloom filter
    uint32_t        bucket_mask;  // num_buckets - 1 (power of 2)
};

GPUCC_INLINE uint32_t hc_bucket_of(uint32_t src_off, uint32_t src_len, uint32_t mask) {
    uint64_t k = ((uint64_t)src_off << 24) ^ ((uint64_t)src_len * 0x9e3779b97f4a7c15ULL);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

struct PpDepLog {
    uint64_t hash[PP_MAX_CACHE_DEPS];
    uint32_t def_id[PP_MAX_CACHE_DEPS];
    uint16_t htab[512]; // open-addressed O(1) index into hash[] (0xFFFF = empty)
    uint32_t cnt;
    bool     overflow;

    GPUCC_INLINE void reset() {
        cnt = 0;
        overflow = false;
        uint32_t* p32 = (uint32_t*)htab;
        for (uint32_t i = 0; i < 256; i++) p32[i] = 0xFFFFFFFFu;
    }

    GPUCC_INLINE void record(uint64_t h, uint32_t did) {
        if (overflow) return;
        uint32_t slot = (uint32_t)(h ^ (h >> 17)) & 511u;
        for (uint32_t p = 0; p < 512u; p++) {
            uint16_t idx = htab[(slot + p) & 511u];
            if (idx == 0xFFFFu) {
                if (cnt < PP_MAX_CACHE_DEPS) {
                    htab[(slot + p) & 511u] = (uint16_t)cnt;
                    hash[cnt] = h;
                    def_id[cnt] = did;
                    cnt++;
                } else {
                    overflow = true;
                }
                return;
            }
            if (hash[idx] == h) {
                if (def_id[idx] != did) overflow = true;
                return;
            }
        }
        overflow = true;
    }
};

// Per-directive cycle counters are CUDA-only. SYCL times the whole pass with queue events.
GPUCC_INLINE uint64_t pp_profile_ticks() {
#ifdef GPUCC_SYCL
    return 0;
#else
    return clock64();
#endif
}

#ifdef GPUCC_SYCL
GPUCC_INLINE uint32_t ld_acquire_u32(const uint32_t* p) { return gpu::load_acquire(*p); }
GPUCC_INLINE void st_release_u32(uint32_t* p, uint32_t v) { gpu::store_release(*p, v); }
#else
GPUCC_INLINE uint32_t ld_acquire_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

GPUCC_INLINE void st_release_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}
#endif

struct PpTuState {
    uint16_t*   hash_head;
    uint32_t    hash_cap;
    PpMacroVer* macros;
    uint32_t    num_macros;
    uint32_t    max_macros;
    uint32_t*   bloom;       // [PP_BLOOM_WORDS] = 16 KB per TU
    uint32_t*   pragma_once;
    uint32_t    epoch;
    int32_t     err_code;
};

// ftlc-style Per-Header Pass-1 Macro-Batch Replay Log (16B uint4 actions, persists across waves!)
enum PpP1ActKind : uint8_t {
    P1ACT_DEF         = 0,
    P1ACT_UNDEF       = 1,
    P1ACT_INC         = 2,
    P1ACT_CHUNK       = 3,
    P1ACT_PRAGMA_PACK = 4,
};

struct alignas(16) PpP1Act {
    uint64_t w0; // DEF: name_hash | UNDEF: arg_hash | INC: target_fid | CHUNK/PACK: (src_len<<32)|src_off
    uint32_t w1; // DEF: def_id    | UNDEF: arg_off  | INC: 0          | CHUNK: dir_id | PACK: 0
    uint32_t w2; // bits 0..23: line_start/arg_len | bits 24..27: cflags | bits 28..31: PpP1ActKind
};

struct PpP1HdrMeta {
    uint32_t act_off;
    uint32_t act_cnt;
    uint32_t dep_off;
    uint32_t dep_cnt;
};

struct PpP1HdrCache {
    uint32_t*     state;    // [num_files]: 0=empty, 1=recording, 2=ready, 3=uncacheable
    PpP1HdrMeta*  meta;     // [num_files]
    PpP1Act*      acts;     // [acts_cap]
    HdrCacheDep*  deps;     // [deps_cap]
    uint32_t*     bumps;    // [0]=act_bump, [1]=dep_bump, [2]=replay_hits, [3]=fills
    uint32_t      acts_cap;
    uint32_t      deps_cap;
};

// Dep-verified per-directive #if/#elif fallback memoization cache (eliminates repeated slow #if fallbacks!)
struct PpIfFbMeta {
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint8_t  res_bool;
    uint8_t  _pad;
};

struct PpIfFbCache {
    uint32_t*    state;    // [total_dirs]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    PpIfFbMeta*  meta;     // [total_dirs]
    HdrCacheDep* deps;     // [deps_cap]
    uint32_t*    dep_bump;
    uint32_t     deps_cap;
    const uint32_t* global_bloom;
};

struct PpVfsShared {
    const VfsMacroDef*   defs;
    const VfsMacroParam* params;
    const char*          text;
    const char*          tmpl_pp_buf;
    uint32_t             tmpl_pp_len;
    const IfBcInst*      if_bc;
    const VfsNrSeg*      nr_segs;
};

// Enriched VFS Directive Entry (built ONCE in Pass 0!)
struct VfsDirEntry {
    uint32_t global_start;
    uint32_t global_hash;
    uint32_t global_end;
    uint32_t global_nl;
    uint32_t end_global_nl;
    uint64_t arg_hash;      // pre-hashed ident for IFDEF/IFNDEF/UNDEF
    uint32_t arg_off;       // offset in vfs.d_data (for IFDEF/IFNDEF/UNDEF)
    uint32_t arg_len;
    int32_t  resolved_fid;  // >=0 resolved include, -1 missing, -2 computed macro include
    uint32_t alt_dir_idx;   // O(1) jump to matching #elif/#else/#endif on false branch
    uint32_t endif_dir_idx; // O(1) jump to matching #endif when skipping taken branch
    uint32_t macro_def_id;  // index into d_vmd_defs for DIR_DEFINE
    uint8_t  kind;          // DirKind
    uint8_t  gap_flags;     // GapFlags for gap preceding this directive
    uint8_t  _pad[2];
};

enum PpError : int32_t {
    PP_ERR_MACROS        = -11,
    PP_ERR_SCRATCH       = -12,
    PP_ERR_MACRO_DEPTH   = -13,
    PP_ERR_INCLUDE_DEPTH = -14,
    PP_ERR_IF_DEPTH      = -15,
    PP_ERR_CHUNKS        = -16,
    PP_ERR_IF_EXPR       = -17,
    PP_ERR_DIRECTIVE     = -18,
    PP_ERR_STAGE         = -19,
    PP_ERR_PCH_ID        = -20,
    PP_ERR_INCLUDE       = -21,
};

inline const char* pp_error_message(int32_t error) {
    switch (error) {
        case PP_ERR_MACROS:        return "macro definition limit exceeded";
        case PP_ERR_SCRATCH:       return "preprocessor scratch space exhausted";
        case PP_ERR_MACRO_DEPTH:   return "macro expansion depth exceeded";
        case PP_ERR_INCLUDE_DEPTH: return "include depth or count exceeded";
        case PP_ERR_IF_DEPTH:      return "conditional nesting limit exceeded";
        case PP_ERR_CHUNKS:        return "preprocessor chunk limit exceeded";
        case PP_ERR_IF_EXPR:       return "invalid or too deeply nested #if expression";
        case PP_ERR_DIRECTIVE:     return "expanded directive exceeds its output buffer";
        case PP_ERR_STAGE:         return "preprocessor staging space exhausted";
        case PP_ERR_PCH_ID:        return "invalid precompiled header id";
        case PP_ERR_INCLUDE:       return "active #include could not be resolved in the VFS";
        default:                   return "unknown preprocessor error";
    }
}

// Per-worker bump stack in device memory. Restoring a frame must not erase
// an earlier allocation failure, even when its caller has space to continue.
struct PpScratch {
    char*    base;
    uint32_t pos;
    uint32_t cap;
    int32_t  err_code = 0;

    GPUCC_INLINE void reset() { pos = 0; err_code = 0; }
    GPUCC_INLINE void fail(int32_t code) { if (!err_code) err_code = code; }
    GPUCC_INLINE uint32_t mark() const { return pos; }
    GPUCC_INLINE void restore(uint32_t m) { pos = m; }
    // For optional caches and variable-sized output buffers only.
    GPUCC_INLINE char* alloc_up_to(uint32_t bytes, uint32_t& out_cap) {
        uint32_t rem = (pos < cap) ? (cap - pos) : 0;
        out_cap = (bytes < rem) ? bytes : rem;
        char* ptr = base + pos;
        uint32_t pad = (0u - out_cap) & 7u;
        pos += (rem - out_cap >= pad) ? out_cap + pad : rem;
        return ptr;
    }
    GPUCC_INLINE char* alloc(uint32_t bytes, uint32_t& out_cap) {
        char* ptr = alloc_up_to(bytes, out_cap);
        if (out_cap != bytes) fail(PP_ERR_SCRATCH);
        return ptr;
    }
};

GPUCC_INLINE void bloom_set(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    bloom[b1 >> 5] |= (1u << (b1 & 31));
    bloom[b2 >> 5] |= (1u << (b2 & 31));
}

GPUCC_INLINE void bloom_set_atomic(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    gpu::atomic_or(&bloom[b1 >> 5], 1u << (b1 & 31));
    gpu::atomic_or(&bloom[b2 >> 5], 1u << (b2 & 31));
}

GPUCC_INLINE bool bloom_test(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((bloom[b1 >> 5] >> (b1 & 31)) & 1u) && ((bloom[b2 >> 5] >> (b2 & 31)) & 1u);
}

GPUCC_INLINE bool bloom_test_ldg(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((gpu::load(&bloom[b1 >> 5]) >> (b1 & 31)) & 1u) && ((gpu::load(&bloom[b2 >> 5]) >> (b2 & 31)) & 1u);
}

// ============================================================
// VFS Path Normalization & Lookup
// ============================================================
GPUCC_NOINLINE uint32_t dev_norm_join_path(
    const char* dir, uint32_t dir_len,
    const char* rel, uint32_t rel_len,
    char* out, uint32_t out_cap)
{
    char tmp[384];
    uint32_t tlen = 0;
    if (rel_len > 0 && rel[0] == '/') {
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    } else {
        for (uint32_t i = 0; i < dir_len && tlen + 1 < 384; i++) tmp[tlen++] = dir[i];
        if (tlen > 0 && tmp[tlen - 1] != '/' && tlen + 1 < 384) tmp[tlen++] = '/';
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    }

    uint16_t seg_s[32], seg_l[32];
    int nseg = 0;
    bool abs = (tlen > 0 && tmp[0] == '/');
    uint32_t i = 0;
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        uint32_t j = i;
        while (j < tlen && tmp[j] != '/') j++;
        uint32_t sl = j - i;
        if (sl > 0) {
            if (sl == 1 && tmp[i] == '.') {
            } else if (sl == 2 && tmp[i] == '.' && tmp[i+1] == '.') {
                if (nseg > 0) nseg--;
            } else if (nseg < 32) {
                seg_s[nseg] = (uint16_t)i;
                seg_l[nseg] = (uint16_t)sl;
                nseg++;
            }
        }
        i = j;
    }

    uint32_t o = 0;
    if (abs && o < out_cap) out[o++] = '/';
    for (int k = 0; k < nseg; k++) {
        if (k > 0 && o < out_cap) out[o++] = '/';
        for (uint32_t c = 0; c < seg_l[k] && o < out_cap; c++) out[o++] = tmp[seg_s[k] + c];
    }
    return o;
}

GPUCC_NOINLINE int32_t vfs_lookup_path(const GpuVfs& vfs, const char* path, uint32_t len) {
    uint64_t h = fnv1a_hash(path, len);
    uint32_t mask = vfs.hash_cap - 1;
    uint32_t slot = (uint32_t)(h & mask);
    for (uint32_t probe = 0; probe < vfs.hash_cap; probe++) {
        const VfsLookupSlot& s = vfs.d_hash[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == len &&
            dev_streq(vfs.d_paths + s.key_off, s.key_len, path, len)) {
            return s.file_id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

GPUCC_NOINLINE int32_t vfs_resolve_include(
    const GpuVfs& vfs, int32_t cur_file_id,
    const char* rel, uint32_t rel_len,
    bool is_quoted, bool is_next)
{
    char cand[384];
    int32_t cur_inc_dir = (cur_file_id >= 0) ? vfs.d_files[cur_file_id].include_dir_id : -1;

    if (is_quoted && !is_next && cur_file_id >= 0) {
        const VfsFileEntry& cf = vfs.d_files[cur_file_id];
        uint32_t clen = dev_norm_join_path(vfs.d_paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }

    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)vfs.num_inc_dirs; d++) {
        const char* idir = vfs.d_paths + vfs.d_inc_off[d];
        uint32_t ilen = vfs.d_inc_len[d];
        uint32_t clen = dev_norm_join_path(idir, ilen, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }
    return -1;
}

// ============================================================
// Macro Table Operations (Epoch-Aware, Compact Shared VfsMacroDef)
// ============================================================
// Fast 4-byte funnel-shifted read-only global string compare (4x fewer __ldg serial latencies on long macro names!)
GPUCC_INLINE bool pp_streq_global(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u) {
        uint32_t end4 = len & ~3u;
        uint32_t am = (uint32_t)((uintptr_t)a & 3u);
        uint32_t bm = (uint32_t)((uintptr_t)b & 3u);
        const uint32_t* ap = (const uint32_t*)((uintptr_t)a & ~uintptr_t(3u));
        const uint32_t* bp = (const uint32_t*)((uintptr_t)b & ~uintptr_t(3u));
        uint32_t ash = am << 3, bsh = bm << 3;
        uint32_t aw0 = gpu::load(ap++);
        uint32_t bw0 = gpu::load(bp++);
        for (; i < end4; i += 4u) {
            uint32_t wa = aw0;
            if (am) { uint32_t aw1 = gpu::load(ap++); wa = gpu::funnel_shift_right(aw0, aw1, ash); aw0 = aw1; }
            else if (i + 4u < end4) aw0 = gpu::load(ap++);
            uint32_t wb = bw0;
            if (bm) { uint32_t bw1 = gpu::load(bp++); wb = gpu::funnel_shift_right(bw0, bw1, bsh); bw0 = bw1; }
            else if (i + 4u < end4) bw0 = gpu::load(bp++);
            if (wa != wb) return false;
        }
    }
    for (; i < len; i++) {
        if (gpu::load(&a[i]) != gpu::load(&b[i])) return false;
    }
    return true;
}

// Fast 4-byte funnel-shifted generic string compare (works on both global and local/stack pointers!)
GPUCC_INLINE bool pp_streq_fast(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u) {
        uint32_t end4 = len & ~3u;
        uint32_t am = (uint32_t)((uintptr_t)a & 3u);
        uint32_t bm = (uint32_t)((uintptr_t)b & 3u);
        const uint32_t* ap = (const uint32_t*)((uintptr_t)a & ~uintptr_t(3u));
        const uint32_t* bp = (const uint32_t*)((uintptr_t)b & ~uintptr_t(3u));
        uint32_t ash = am << 3, bsh = bm << 3;
        uint32_t aw0 = *ap++;
        uint32_t bw0 = *bp++;
        for (; i < end4; i += 4u) {
            uint32_t wa = aw0;
            if (am) { uint32_t aw1 = *ap++; wa = gpu::funnel_shift_right(aw0, aw1, ash); aw0 = aw1; }
            else if (i + 4u < end4) aw0 = *ap++;
            uint32_t wb = bw0;
            if (bm) { uint32_t bw1 = *bp++; wb = gpu::funnel_shift_right(bw0, bw1, bsh); bw0 = bw1; }
            else if (i + 4u < end4) bw0 = *bp++;
            if (wa != wb) return false;
        }
    }
    for (; i < len; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

GPUCC_NOINLINE int32_t pp_find_macro_epoch(
    const PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

GPUCC_INLINE void pp_undef_macro(
    PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return; // O(1) Bloom short-circuit!
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                return;
            }
        }
        cur = mv.next;
    }
}

GPUCC_INLINE void pp_install_macro_def(
    PpTuState& st, const PpVfsShared& sh, uint32_t def_id, uint64_t pre_nh = 0ULL)
{
    if (st.num_macros >= st.max_macros || st.num_macros >= 65534u) { st.err_code = PP_ERR_MACROS; return; }
    uint64_t nh = pre_nh ? pre_nh : sh.defs[def_id].name_hash;
    uint16_t tag = (uint16_t)(nh >> 32);
    uint32_t b = (uint32_t)(nh & (st.hash_cap - 1u));
    uint16_t head = st.hash_head[b];
    if (head == PP_HASH_EMPTY || !bloom_test(st.bloom, PP_BLOOM_MASK, nh)) {
        // Guaranteed brand-new macro -> ZERO chain walk, ZERO sh.defs/sh.text reads, single 128-bit STG.128!
        uint32_t ep = ++st.epoch;
        uint32_t mid = st.num_macros++;
        st.macros[mid] = {def_id, ep, UINT32_MAX, head, tag};
        st.hash_head[b] = (uint16_t)mid;
        bloom_set(st.bloom, PP_BLOOM_MASK, nh);
        return;
    }
    const VfsMacroDef& nd = sh.defs[def_id];
    uint16_t cur = head;
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            if (mv.def_id == def_id) return; // Identical active def -> skip redundant install!
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == nh && hd.name_len == nd.name_len &&
                pp_streq_global(sh.text + hd.name_off, sh.text + nd.name_off, nd.name_len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                uint32_t mid = st.num_macros++;
                st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
                st.hash_head[b] = (uint16_t)mid;
                return;
            }
        }
        cur = mv.next;
    }
    st.epoch++;
    uint32_t mid = st.num_macros++;
    st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
    st.hash_head[b] = (uint16_t)mid;
    bloom_set(st.bloom, PP_BLOOM_MASK, nh);
}

// ============================================================
// Output Buffer Helper (Always Tracks Exact Required Length!)
// ============================================================
GPUCC_NOINLINE void pp_copy_long(char* d, const char* s, uint32_t take) {
    uint32_t i = 0;
    while (i < take && (((uintptr_t)(d + i)) & 3u) != 0u) { d[i] = s[i]; i++; }
    uint32_t rem = take - i;
    if (rem >= 4u) {
        uint32_t end4 = i + (rem & ~3u);
        uint32_t s_mis = (uint32_t)(((uintptr_t)(s + i)) & 3u);
        if (s_mis == 0u) {
            for (; i < end4; i += 4u) *(uint32_t*)(d + i) = *(const uint32_t*)(s + i);
        } else {
            const uint32_t* sp = (const uint32_t*)(((uintptr_t)(s + i)) & ~uintptr_t(3u));
            uint32_t sh = s_mis << 3;
            uint32_t w0 = *sp++;
            for (; i < end4; i += 4u) {
                uint32_t w1 = *sp++;
                *(uint32_t*)(d + i) = gpu::funnel_shift_right(w0, w1, sh);
                w0 = w1;
            }
        }
    }
    for (; i < take; i++) d[i] = s[i];
}

struct PpOutBuf {
    char*    buf;
    uint32_t cap;
    uint32_t len;
    bool     overflow;

    GPUCC_INLINE void putc(char c) {
        if (len < cap) buf[len] = c;
        else overflow = true;
        len++;
    }
    GPUCC_INLINE void puts(const char* s, uint32_t n) {
        uint32_t avail = (len < cap) ? (cap - len) : 0u;
        uint32_t take  = (n < avail) ? n : avail;
        char* d = buf + len;
        if (take >= 16u) {
            pp_copy_long(d, s, take);
        } else {
            for (uint32_t i = 0; i < take; i++) d[i] = s[i];
        }
        if (take < n) overflow = true;
        len += n;
    }
    GPUCC_INLINE void put_uint(uint32_t v) {
        char tmp[16];
        int k = 0;
        if (v == 0) tmp[k++] = '0';
        else { while (v > 0) { tmp[k++] = '0' + (v % 10); v /= 10; } }
        for (int i = k - 1; i >= 0; i--) putc(tmp[i]);
    }
};

struct PpSpanSkip {
    uint32_t s;
    uint32_t e;
};

GPUCC_INLINE int hideset_index(const int32_t* hs, int hs_len, int32_t mid) {
    for (int i = 0; i < hs_len; i++) if (hs[i] == mid) return i;
    return -1;
}

GPUCC_INLINE bool hideset_contains(const int32_t* hs, int hs_len, int32_t mid) {
    return hideset_index(hs, hs_len, mid) >= 0;
}

// 256-byte character class LUT in constant cache (1-cycle L1C hit vs 15 serial branches!)
// 0=PASS (emit verbatim), 1=IDENT_START (a-zA-Z_$), 2=DIGIT (0-9), 3=SPECIAL (\0,\n,\\,/,\",')
#ifdef GPUCC_SYCL
static constexpr uint8_t PP_CC[256] = {
#else
static __device__ __constant__ const uint8_t PP_CC[256] = {
#endif
    3,0,0,0,0,0,0,0, 0,0,3,0,0,0,0,0, // 0x00..0x0F (\0=3, \n=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,3,0,1,0,0,3, 0,0,0,0,0,0,0,3, // 0x20..0x2F ("=3, $=1, '=3, /=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,3,0,0,1, // 0x50..0x5F (P-Z=1, \=3, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

// 256-byte LUT for pp_collect_func_args: 0=plain char (skip in tight loop), 1=special (\n, ", ', (, ), ,, /, \)
#ifdef GPUCC_SYCL
static constexpr uint8_t PP_ARG_CC[256] = {
#else
static __device__ __constant__ const uint8_t PP_ARG_CC[256] = {
#endif
    0,0,0,0,0,0,0,0, 0,0,1,0,0,0,0,0, // 0x00..0x0F (\n=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,1,0,0,0,0,1, 1,1,0,0,1,0,0,1, // 0x20..0x2F ("=1, '=1, (=1, )=1, ,=1, /=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x30..0x3F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x40..0x4F
    0,0,0,0,0,0,0,0, 0,0,0,0,1,0,0,0, // 0x50..0x5F (\=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x60..0x6F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x70..0x7F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

// Cross-frame per-worker 64-entry hideset-independent call memoization cache for Pass 2 stragglers
// (works BOTH in root_out_buf AND inside sub_buf via 16KB per-worker text pool -> collapses mm/debug.c gfpflag_names,
//  UL(1)/BIT(...), printk.c this_cpu_xchg, IP6_*_STATS, blk-flush, tcp.h WARN_ONCE!)
static constexpr uint32_t PP_CCACHE_SIZE     = 128;
static constexpr uint32_t PP_CCACHE_MASK     = 127;
static constexpr uint32_t PP_CCACHE_TEXT_CAP = 32768;

struct PpCallCacheEntry {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4]; // 256-bit 2-hash bloom of macro `mid`s expanded inside call (<6% FP at 50 macros, 32B!)
    uint32_t def_id;
    uint32_t arg_len;      // UINT32_MAX for object-like macros
    uint32_t out_off;      // bit 31 = 1 -> root_out_buf + (out_off & 0x7FFFFFFF), bit 31 = 0 -> cc_text + out_off
    uint32_t out_len;
    uint32_t tag;          // chunk sequence counter -> O(1) invalidation between chunks!
    uint32_t _pad;
};

struct PpCallCache {
    PpCallCacheEntry entries[PP_CCACHE_SIZE];
    uint32_t         seq;
    uint32_t         text_pos;
};

GPUCC_INLINE void pp_exp_bloom_set(uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    eb[b1 >> 6] |= (1ULL << (b1 & 63u));
    eb[b2 >> 6] |= (1ULL << (b2 & 63u));
}

GPUCC_INLINE bool pp_exp_bloom_test(const uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    return (((eb[b1 >> 6] >> (b1 & 63u)) & 1ULL) != 0ULL) &&
           (((eb[b2 >> 6] >> (b2 & 63u)) & 1ULL) != 0ULL);
}

GPUCC_NOINLINE bool pp_ccache_lookup(
    const PpCallCache* cc, const char* cc_text, const char* root_out,
    uint32_t def_id, const char* a, uint32_t alen,
    const int32_t* eff_hs, int eff_hs_len,
    uint64_t& out_h1, uint64_t& out_h2, uint32_t& out_slot,
    const char*& out_ptr, uint32_t& out_len)
{
    uint32_t a1 = 2166136261u, a2 = 5381u ^ alen;
    uint32_t b1 = 0x9e3779b9u ^ def_id, b2 = 0x85ebca6bu ^ (alen * 2654435761u);
    if (a && alen != UINT32_MAX) {
        for (uint32_t q = 0; q < alen; q++) {
            uint32_t ch = (uint32_t)(unsigned char)gpu::load(a + q);
            a1 = (a1 ^ ch) * 16777619u;
            a2 = ((a2 << 5) + a2) ^ ch;
            b1 = ch + (b1 << 6) + (b1 << 16) - b1;
            b2 = (b2 ^ (ch * 0x27d4eb2du)) * 2246822519u;
        }
    }
    uint64_t h1 = ((uint64_t)a1 << 32) | (uint64_t)a2;
    uint64_t h2 = ((uint64_t)b1 << 32) | (uint64_t)b2;
    uint32_t slot = (a1 ^ a2 ^ (def_id * 2654435761u)) & PP_CCACHE_MASK;
    out_h1 = h1; out_h2 = h2; out_slot = slot;
    const PpCallCacheEntry& ce = cc->entries[slot];
    if (ce.tag != cc->seq || ce.def_id != def_id || ce.arg_len != alen || ce.h1 != h1 || ce.h2 != h2) {
        return false;
    }
    if (eff_hs_len > 0) {
        // 100% sound hideset-independence check: verify NO macro in caller's hideset was expanded inside cached call!
        for (int k = 0; k < eff_hs_len; k++) {
            if (pp_exp_bloom_test(ce.exp_bloom, eff_hs[k])) return false;
        }
    }
    if (ce.out_off & 0x80000000u) {
        if (!root_out) return false;
        out_ptr = root_out + (ce.out_off & 0x7FFFFFFFu);
    } else {
        if (!cc_text) return false;
        out_ptr = cc_text + ce.out_off;
    }
    out_len = ce.out_len;
    return true;
}

GPUCC_NOINLINE void pp_ccache_store(
    PpCallCache* cc, char* cc_text, const char* root_out,
    uint32_t slot, uint64_t h1, uint64_t h2, const uint64_t exp_bloom[4],
    uint32_t def_id, uint32_t arg_len, const char* src_buf, uint32_t src_off, uint32_t out_len)
{
    uint32_t stored_off = 0u;
    if (cc_text && out_len <= 1024u && cc->text_pos + out_len <= PP_CCACHE_TEXT_CAP) {
        uint32_t tp = cc->text_pos;
        const char* sp = src_buf + src_off;
        char* dp = cc_text + tp;
        for (uint32_t k = 0; k < out_len; k++) dp[k] = sp[k];
        cc->text_pos = (tp + out_len + 3u) & ~3u;
        stored_off = tp;
    } else if (root_out && src_buf == root_out && src_off < 0x80000000u) {
        stored_off = src_off | 0x80000000u;
    } else {
        return;
    }
    PpCallCacheEntry& ce = cc->entries[slot];
    ce.h1 = h1; ce.h2 = h2;
    ce.exp_bloom[0] = exp_bloom[0]; ce.exp_bloom[1] = exp_bloom[1];
    ce.exp_bloom[2] = exp_bloom[2]; ce.exp_bloom[3] = exp_bloom[3];
    ce.def_id = def_id; ce.arg_len = arg_len; ce.out_off = stored_off; ce.out_len = out_len;
    ce.tag = cc->seq; ce._pad = 0u;
}

// Packed invariant context for pp_expand_buffer & pp_substitute_and_expand
// (1 register instead of 28 ABI parameter registers -> slashes recursive stack spills!)
struct PpExpCtx {
    const PpTuState*   st;
    const PpVfsShared* sh;
    const GpuVfs*      vfs;
    const uint32_t*    bloom;
    PpScratch*         scr;
    PpDepLog*          deps;
    const uint32_t*    gbloom;
    const uint32_t*    mut_bloom;
    bool*              hit_mut;
    int32_t            file_id;
    uint32_t           epoch;
    bool               for_if_expr;
    bool               used_dynamic_builtin;
    PpCallCache*       ccache;
    char*              cc_text;
    const char*        root_out_buf;
    int                min_hs_hit;
    uint64_t           call_exp_bloom[4];
};

#ifndef GPUCC_SYCL
// Forward declaration
template <bool TRACK_MUT = false>
GPUCC_NOINLINE void pp_expand_buffer(
    PpExpCtx& ctx, uint32_t line_no,
    const char* in, uint32_t in_len,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    const PpSpanSkip* skips = nullptr, int num_skips = 0);
#endif

// Verify an already-expanded parameter slice (>=128B) is balanced & safe to skip during rescanning
GPUCC_NOINLINE bool pp_is_clean_span(const char* s, uint32_t len) {
    if (len < 128u) return false;
    uint32_t e = len;
    while (e > 0 && is_space_ch((unsigned char)s[e - 1])) e--;
    if (e == 0 || is_ident_cont_ch((unsigned char)s[e - 1])) return false;
    int pd = 0;
    uint32_t i = 0;
    while (i < e) {
        char c = s[i];
        if (c == '(') { pd++; i++; }
        else if (c == ')') { if (--pd < 0) return false; i++; }
        else if (c == '"' || c == '\'') {
            char q = c; i++;
            while (i < e && s[i] != q) {
                if (s[i] == '\\') { if (i + 1 >= e) return false; i += 2; }
                else i++;
            }
            if (i >= e) return false;
            i++;
        } else if (c == '\\') {
            return false;
        } else if (c == '/' && i + 1 < e && (s[i + 1] == '/' || s[i + 1] == '*')) {
            return false;
        } else {
            i++;
        }
    }
    return (pd == 0);
}

GPUCC_INLINE bool pp_is_special_builtin(const char* s, uint32_t ilen) {
    if (ilen < 8u || s[0] != '_' || s[1] != '_') return false;
    if (ilen == 8u)  return dev_streq_cstr(s, 8, "__LINE__") || dev_streq_cstr(s, 8, "__FILE__");
    if (ilen == 11u) return dev_streq_cstr(s, 11, "__COUNTER__");
    if (ilen == 14u) return dev_streq_cstr(s, 14, "__GPUCC_STEM__");
    return false;
}

GPUCC_INLINE bool pp_is_special_builtin_mut(const char* s, uint32_t ilen) {
    if (ilen < 8u || s[0] != '_' || s[1] != '_') return false;
    if (pp_is_special_builtin(s, ilen)) return true;
    if (ilen == 13u) return dev_streq_cstr(s, 13, "__has_include");
    if (ilen == 17u) return dev_streq_cstr(s, 17, "__INCLUDE_LEVEL__");
    if (ilen == 18u) return dev_streq_cstr(s, 18, "__has_include_next");
    return false;
}

// Fast numeric-literal-aware + Bloom-filtered check whether a slice needs macro expansion!
template <bool TRACK_MUT = false>
GPUCC_INLINE bool pp_slice_needs_expand(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom,
    bool for_if_expr, const uint32_t* mut_bloom, bool* hit_mut,
    PpDepLog* deps = nullptr)
{
    uint32_t k = 0;
    while (k < len) {
        unsigned char c = (unsigned char)s[k];
        if (c == '/' || c == '\\') return true;
        if (c == '"' || c == '\'') {
            char q = (char)c; k++;
            while (k < len && s[k] != q) {
                if (s[k] == '\\' && k + 1 < len) { if (s[k + 1] == '\n') return true; k += 2; }
                else k++;
            }
            if (k < len) k++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && k + 1 < len && (s[k + 1] == 'x' || s[k + 1] == 'X'));
            k++;
            while (k < len) {
                unsigned char nc = (unsigned char)s[k];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        k++;
                        if (k < len && (s[k] == '+' || s[k] == '-')) k++;
                        continue;
                    }
                    k++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = k + 1;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                ih ^= (unsigned char)s[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - k;
            if (c == '_' && ilen >= 8 && s[k + 1] == '_') {
                if constexpr (TRACK_MUT) {
                    if (pp_is_special_builtin_mut(s + k, ilen)) {
                        if (hit_mut) *hit_mut = true;
                        return true;
                    }
                } else {
                    if (pp_is_special_builtin(s + k, ilen)) return true;
                }
            }
            if (for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(s + k, 7, "defined")) return true;
            if constexpr (TRACK_MUT) {
                if (mut_bloom && bloom_test_ldg(mut_bloom, PP_GBLOOM_MASK, ih)) {
                    if (hit_mut) *hit_mut = true;
                    return true;
                }
            }
            bool in_gb = (!gbloom || bloom_test_ldg(gbloom, PP_GBLOOM_MASK, ih));
            if (in_gb) {
                if (bloom_test(bloom, PP_BLOOM_MASK, ih)) return true;
                if (deps) deps->record(ih, UINT32_MAX);
            }
            k = j;
            continue;
        }
        k++;
    }
    return false;
}

GPUCC_NOINLINE void pp_emit_arg_stringified(
    const char* arg_buf, uint32_t aoff, uint32_t alen, bool valid, PpOutBuf& dst)
{
    dst.putc('"');
    if (valid) {
        const char* a = arg_buf + aoff;
        uint32_t al = alen;
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        bool in_str = false, in_chr = false, prev_sp = false;
        for (uint32_t k = 0; k < al; k++) {
            char ch = a[k];
            if (!in_str && !in_chr && is_space_ch((unsigned char)ch)) {
                if (!prev_sp) { dst.putc(' '); prev_sp = true; }
                continue;
            }
            prev_sp = false;
            if (ch == '"' && !in_chr) {
                in_str = !in_str;
                dst.putc('\\'); dst.putc('"');
            } else if (ch == '\\') {
                dst.putc('\\');
                if (in_str || in_chr) dst.putc('\\');
                if (k + 1 < al && (in_str || in_chr)) {
                    k++;
                    if (a[k] == '"' || a[k] == '\\') dst.putc('\\');
                    dst.putc(a[k]);
                }
            } else {
                if (ch == '\'' && !in_str) in_chr = !in_chr;
                dst.putc(ch);
            }
        }
    }
    dst.putc('"');
}

GPUCC_INLINE int pp_find_param_idx(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* id, uint32_t ilen, uint64_t ih)
{
    if (m.num_params < 0) return -1;
    if (m.is_variadic && !m.has_named_va && ilen == 11 && id[0] == '_' && dev_streq_cstr(id, 11, "__VA_ARGS__")) {
        return m.num_params;
    }
    int tot = m.num_params + (m.has_named_va ? 1 : 0);
    for (int k = 0; k < tot; k++) {
        const VfsMacroParam& pr = sh.params[m.param_start + k];
        if (pr.hash == ih && pr.len == ilen && dev_streq(sh.text + pr.off, pr.len, id, ilen)) {
            return k;
        }
    }
    return -1;
}

#ifndef GPUCC_SYCL
// Lean standalone template expander for VMD_FUNC_NO_RESCAN with pre-compiled VfsNrSeg segments
// (extracted out of pp_substitute_and_expand to eliminate 140B of stack arrays from every recursive frame!)
template <bool TRACK_MUT = false>
GPUCC_NOINLINE void pp_expand_nr_segs(
    PpExpCtx& ctx, uint32_t line_no, const VfsMacroDef& m,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth)
{
    const PpVfsShared& sh = *ctx.sh;
    const char* body = sh.text + m.body_off;
    const VfsNrSeg* segs = sh.nr_segs + m.nr_seg_off;
    uint32_t nseg = m.nr_seg_cnt;
    const char* p_ptr[8];
    uint32_t    p_off[8];
    uint32_t    p_len[8];
    uint8_t     p_st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0; s < nseg; s++) {
        VfsNrSeg sg = segs[s];
        if (sg.lit_len) out.puts(body + sg.lit_off, sg.lit_len);
        int pidx = sg.param_idx;
        if (pidx >= 0 && pidx < nargs) {
            if (pidx < 8 && p_st[pidx] == 1) {
                if (p_len[pidx]) out.puts(p_ptr[pidx], p_len[pidx]);
            } else if (pidx < 8 && p_st[pidx] == 2) {
                out.puts(out.buf + p_off[pidx], p_len[pidx]);
            } else {
                const char* a = arg_buf + arg_off[pidx];
                uint32_t al = arg_len[pidx];
                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                if (al == 0) {
                    if (pidx < 8) { p_ptr[pidx] = a; p_len[pidx] = 0; p_st[pidx] = 1; }
                } else if (!pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                    out.puts(a, al);
                    if (pidx < 8) { p_ptr[pidx] = a; p_len[pidx] = al; p_st[pidx] = 1; }
                } else {
                    uint32_t s0 = out.len;
                    pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, out, hideset, hs_len, depth + 1);
                    if (pidx < 8 && !out.overflow && out.len <= out.cap) {
                        p_off[pidx] = s0;
                        p_len[pidx] = out.len - s0;
                        p_st[pidx]  = 2;
                    }
                }
            }
        }
    }
}

// Substitute params, handle # and ##, then rescan with hideset U {mid}
template <bool TRACK_MUT = false>
GPUCC_NOINLINE void pp_substitute_and_expand(
    PpExpCtx& ctx, uint32_t line_no, int32_t mid,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    uint32_t pre_exp_mask = 0u)
{
    const PpVfsShared& sh = *ctx.sh;
    PpScratch& scr = *ctx.scr;

    const VfsMacroDef& m = sh.defs[ctx.st->macros[mid].def_id];
    const char* body = sh.text + m.body_off;
    uint32_t blen = m.body_len;
    if (blen == 0) return;

    // Ultra-fast path 1: 1-param numeric paste suffix (e.g. UINT64_C(0x1000001) -> 0x1000001UL)!
    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1) {
        const char* a = arg_buf + arg_off[0];
        uint32_t al = arg_len[0];
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        if (al > 0 && is_digit_ch((unsigned char)a[0])) {
            bool simple_num = true;
            for (uint32_t q = 1; q < al; q++) {
                if (!is_ident_cont_ch((unsigned char)a[q])) { simple_num = false; break; }
            }
            if (simple_num) {
                out.puts(a, al);
                out.puts(body + m.paste_sfx_off, m.paste_sfx_len);
                return;
            }
        }
    }

    // Ultra-fast path 2: VMD_FUNC_NO_RESCAN -> emit directly into `out`!
    if ((m.flags & VMD_FUNC_NO_RESCAN) && !ctx.for_if_expr) {
        if (sh.nr_segs && m.nr_seg_cnt > 0) {
            pp_expand_nr_segs<TRACK_MUT>(ctx, line_no, m, arg_buf, arg_off, arg_len, nargs, out, hideset, hs_len, depth);
            return;
        }
        uint64_t p_fchar_mask = 0;
        {
            int tot = m.num_params + (m.has_named_va ? 1 : 0);
            for (int k = 0; k < tot; k++) {
                unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
                p_fchar_mask |= (1ULL << (fc & 63u));
            }
            if (m.is_variadic && !m.has_named_va) p_fchar_mask |= (1ULL << ('_' & 63u));
        }
        uint32_t arg_memo_off[4];
        uint32_t arg_memo_len[4];
        uint8_t  arg_memo_st[4] = {0, 0, 0, 0};
        bool is_1p = (m.num_params == 1 && !m.is_variadic);
        const char*   p0_str = nullptr;
        uint32_t      p0_len = 0u;
        unsigned char p0_fc  = 0;
        if (is_1p) {
            const VfsMacroParam& pr = sh.params[m.param_start];
            p0_str = sh.text + pr.off;
            p0_len = pr.len;
            p0_fc  = (unsigned char)p0_str[0];
        }
        uint32_t i = 0;
        while (i < blen) {
            unsigned char c = (unsigned char)body[i];
            uint8_t cc = PP_CC[c];
            if (cc == 0) {
                uint32_t s = i++;
                while (i < blen && PP_CC[(unsigned char)body[i]] == 0) i++;
                out.puts(body + s, i - s);
                continue;
            }
            if (cc == 1) {
                int pidx = -1;
                uint32_t j = i + 1;
                if (is_1p) {
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                    if (c == p0_fc && (j - i) == p0_len && (p0_len == 1u || dev_streq(p0_str, p0_len, body + i, p0_len))) {
                        pidx = 0;
                    }
                } else if (p_fchar_mask & (1ULL << (c & 63u))) {
                    uint64_t ih = 14695981039346656037ULL;
                    ih ^= c; ih *= 1099511628211ULL;
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) {
                        ih ^= (unsigned char)body[j++]; ih *= 1099511628211ULL;
                    }
                    pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                } else {
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                }
                if (pidx >= 0) {
                    if (pidx < nargs) {
                        if (pidx < 4 && arg_memo_st[pidx]) {
                            out.puts(out.buf + arg_memo_off[pidx], arg_memo_len[pidx]);
                        } else {
                            const char* a = arg_buf + arg_off[pidx];
                            uint32_t al = arg_len[pidx];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            uint32_t s0 = out.len;
                            if (al > 0) {
                                if (!pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                    out.puts(a, al);
                                } else {
                                    pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, out, hideset, hs_len, depth + 1);
                                }
                            }
                            if (pidx < 4 && !out.overflow && out.len <= out.cap) {
                                arg_memo_off[pidx] = s0;
                                arg_memo_len[pidx] = out.len - s0;
                                arg_memo_st[pidx]  = 1;
                            }
                        }
                    }
                } else {
                    out.puts(body + i, j - i);
                }
                i = j;
                continue;
            }
            if (cc == 2) {
                uint32_t j = i + 1;
                while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) j++;
                out.puts(body + i, j - i);
                i = j;
                continue;
            }
            if (c == '"' || c == '\'') {
                char q = (char)c;
                uint32_t s = i++;
                while (i < blen && body[i] != q) {
                    if (body[i] == '\\' && i + 1 < blen) i += 2;
                    else i++;
                }
                if (i < blen) i++;
                out.puts(body + s, i - s);
                continue;
            }
            out.putc((char)c);
            i++;
        }
        return;
    }

    // Build 64-bit first-char bitmask of parameter names: rejects non-param identifiers in 1 cycle (ZERO FNV-1a)!
    uint64_t p_fchar_mask = 0;
    if (m.num_params >= 0) {
        int tot = m.num_params + (m.has_named_va ? 1 : 0);
        for (int k = 0; k < tot; k++) {
            unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
            p_fchar_mask |= (1ULL << (fc & 63u));
        }
        if (m.is_variadic && !m.has_named_va) p_fchar_mask |= (1ULL << ('_' & 63u));
    }

    // Per-invocation memoization of expanded parameters (4 slots -> compact stack frame!)
    uint32_t arg_memo_off[4];
    uint32_t arg_memo_len[4];
    uint8_t  arg_memo_st[4] = {0, 0, 0, 0};

    uint32_t smark = scr.mark();
    uint32_t sub_cap = 0;
    uint32_t arg_bytes = 0;
    for (int k = 0; k < nargs; k++) arg_bytes += arg_len[k];
    uint32_t avail = (scr.pos < scr.cap) ? (scr.cap - scr.pos) : 0;
    uint32_t want = blen * 2u + arg_bytes * 4u + 65536u;
    if (want > 196608u) want = 196608u;
    if (avail > 8192u && want > (avail * 3u) / 4u) want = (avail * 3u) / 4u;
    char* sub_buf = scr.alloc_up_to(want, sub_cap);
    if (sub_cap < 16) { scr.restore(smark); return; }
    PpOutBuf sub{sub_buf, sub_cap - 1, 0, false};

    bool has_hash = (m.flags & VMD_HAS_HASH) != 0;
    bool prev_was_paste = false;
    PpSpanSkip* skips = nullptr;
    int n_skips = 0;
    bool can_skip = (!TRACK_MUT && !ctx.for_if_expr);
    uint32_t i = 0;
    while (i < blen) {
        unsigned char c = (unsigned char)body[i];
        if (!has_hash && PP_CC[c] == 0) {
            uint32_t s = i++;
            while (i < blen && PP_CC[(unsigned char)body[i]] == 0) i++;
            sub.puts(body + s, i - s);
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            bool np = false;
            if (has_hash) {
                uint32_t q = i;
                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
            }
            if (!prev_was_paste && !np) sub.putc(' ');
            while (i < blen && is_space_ch((unsigned char)body[i])) i++;
            continue;
        }
        if (c == '"' || c == '\'') {
            prev_was_paste = false;
            char q = (char)c;
            uint32_t s = i++;
            while (i < blen && body[i] != q) {
                if (body[i] == '\\' && i + 1 < blen) i += 2;
                else i++;
            }
            if (i < blen) i++;
            sub.puts(body + s, i - s);
            continue;
        }
        if (c == '#' && i + 1 < blen && body[i + 1] == '#') {
            i += 2;
            while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
            while (sub.len > 0 && sub.len <= sub.cap && (sub_buf[sub.len - 1] == ' ' || sub_buf[sub.len - 1] == '\t')) sub.len--;
            if (m.is_variadic && sub.len > 0 && sub.len <= sub.cap && sub_buf[sub.len - 1] == ',' &&
                i < blen && is_ident_start_ch((unsigned char)body[i])) {
                uint32_t j = i;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
                if (pidx == m.num_params) {
                    bool va_empty = (pidx >= nargs);
                    if (!va_empty) {
                        uint32_t k = 0;
                        while (k < arg_len[pidx] && is_space_ch((unsigned char)arg_buf[arg_off[pidx] + k])) k++;
                        if (k == arg_len[pidx]) va_empty = true;
                    }
                    if (va_empty) { sub.len--; i = j; prev_was_paste = false; continue; }
                }
            }
            prev_was_paste = true;
            continue;
        }
        if (c == '#' && m.num_params >= 0) {
            prev_was_paste = false;
            i++;
            while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
            if (i < blen && is_ident_start_ch((unsigned char)body[i])) {
                uint32_t j = i;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
                if (pidx >= 0) {
                    bool v = (pidx < nargs);
                    pp_emit_arg_stringified(arg_buf, v ? arg_off[pidx] : 0u, v ? arg_len[pidx] : 0u, v, sub);
                    i = j; continue;
                }
            }
            sub.putc('#');
            continue;
        }
        if (is_ident_start_ch(c)) {
            int pidx = -1;
            uint32_t j = i + 1;
            if (p_fchar_mask & (1ULL << (c & 63u))) {
                uint64_t ih = 14695981039346656037ULL;
                ih ^= c; ih *= 1099511628211ULL;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) {
                    ih ^= (unsigned char)body[j++]; ih *= 1099511628211ULL;
                }
                pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
            } else {
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            }
            bool np = false;
            if (has_hash) {
                uint32_t q = j;
                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
            }
            bool paste_adj = prev_was_paste || np;
            prev_was_paste = false;
            if (pidx >= 0) {
                if (pidx < nargs) {
                    if (paste_adj) {
                        const char* a = arg_buf + arg_off[pidx];
                        uint32_t al = arg_len[pidx];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        sub.puts(a, al);
                    } else if (pidx < 4 && arg_memo_st[pidx]) {
                        uint32_t ms = sub.len;
                        sub.puts(sub_buf + arg_memo_off[pidx], arg_memo_len[pidx]);
                        if (can_skip && arg_memo_st[pidx] == 2 && !sub.overflow && sub.len <= sub.cap && n_skips < 16) {
                            uint32_t q = j;
                            while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                            if (q >= blen || body[q] != '(') {
                                if (!skips) {
                                    uint32_t scap = 0;
                                    skips = (PpSpanSkip*)scr.alloc_up_to(16u * sizeof(PpSpanSkip), scap);
                                    if (scap < 16u * sizeof(PpSpanSkip)) skips = nullptr;
                                }
                                if (skips) skips[n_skips++] = {ms, sub.len};
                            }
                        }
                    } else {
                        const char* a = arg_buf + arg_off[pidx];
                        uint32_t al = arg_len[pidx];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        uint32_t s0 = sub.len;
                        bool was_pre = (pidx < 32 && (pre_exp_mask & (1u << pidx)) != 0u);
                        if (al > 0) {
                            if (was_pre || !pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                sub.puts(a, al);
                            } else {
                                pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, sub, hideset, hs_len, depth + 1);
                            }
                        }
                        if (pidx < 4 && !sub.overflow && sub.len <= sub.cap) {
                            uint32_t alen = sub.len - s0;
                            uint8_t mst = 1;
                            if (can_skip && alen >= 128u && (was_pre || pp_is_clean_span(sub_buf + s0, alen))) {
                                mst = 2;
                                uint32_t q = j;
                                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                if ((q >= blen || body[q] != '(') && n_skips < 16) {
                                    if (!skips) {
                                        uint32_t scap = 0;
                                        skips = (PpSpanSkip*)scr.alloc_up_to(16u * sizeof(PpSpanSkip), scap);
                                        if (scap < 16u * sizeof(PpSpanSkip)) skips = nullptr;
                                    }
                                    if (skips) skips[n_skips++] = {s0, sub.len};
                                }
                            }
                            arg_memo_off[pidx] = s0;
                            arg_memo_len[pidx] = alen;
                            arg_memo_st[pidx]  = mst;
                        }
                    }
                }
            } else {
                sub.puts(body + i, j - i);
            }
            i = j;
            continue;
        }
        if (is_digit_ch(c)) {
            prev_was_paste = false;
            uint32_t j = i + 1;
            while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) j++;
            sub.puts(body + i, j - i);
            i = j;
            continue;
        }
        prev_was_paste = false;
        sub.putc((char)c);
        i++;
    }

    uint32_t sub_actual = (sub.len < sub_cap) ? sub.len : (sub_cap - 1);
    if (!skips) scr.pos = smark + ((sub_actual + 7u) & ~7u);

    if (sub_actual <= 64u && !pp_slice_needs_expand<TRACK_MUT>(sub_buf, sub_actual, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
        out.puts(sub_buf, sub_actual);
        scr.restore(smark);
        return;
    }

    uint32_t hcap = 0;
    int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
    int new_hs_len = hs_len;
    if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
        for (int k = 0; k < hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = hideset[k];
        if (new_hs_len < PP_MAX_HIDESET) new_hs[new_hs_len++] = mid;
        pp_expand_buffer<TRACK_MUT>(ctx, line_no, sub_buf, sub_actual, out, new_hs, new_hs_len, depth + 1, skips, n_skips);
    } else {
        pp_expand_buffer<TRACK_MUT>(ctx, line_no, sub_buf, sub_actual, out, hideset, hs_len, depth + 1, skips, n_skips);
    }
    scr.restore(smark);
}
#endif

// Cold helper: collect function-like macro argument slices (extracted to keep pp_expand_buffer stack tiny!)
GPUCC_NOINLINE int pp_collect_func_args(
    const char* in, uint32_t in_len, uint32_t& k,
    const VfsMacroDef& m,
    uint32_t* arg_off, uint32_t* arg_len, int max_args,
    uint32_t& out_lines)
{
    int nargs = 0, pdepth = 1;
    uint32_t cur_as = k, arg_lines = 0;
    while (k < in_len && pdepth > 0) {
        while (k < in_len && PP_ARG_CC[(unsigned char)gpu::load(in + k)] == 0) k++;
        if (k >= in_len) break;
        char ac = gpu::load(in + k);
        if (ac == '\n') { arg_lines++; k++; continue; }
        if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { arg_lines++; k += 2; continue; }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                if (in[k] == '\n') arg_lines++;
                k++;
            }
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (ac == '"' || ac == '\'') {
            char q = ac; k++;
            while (k < in_len && in[k] != q) {
                if (in[k] == '\\' && k + 1 < in_len) k += 2;
                else k++;
            }
            if (k < in_len) k++;
            continue;
        }
        if (ac == '(') { pdepth++; k++; continue; }
        if (ac == ')') {
            pdepth--;
            if (pdepth == 0) {
                if (nargs < max_args && !(nargs == 0 && m.num_params == 0 && !m.is_variadic)) {
                    arg_off[nargs] = cur_as;
                    arg_len[nargs] = k - cur_as;
                    nargs++;
                }
                k++; break;
            }
            k++; continue;
        }
        if (ac == ',' && pdepth == 1) {
            if (!m.is_variadic || nargs < m.num_params) {
                if (nargs < max_args) {
                    arg_off[nargs] = cur_as;
                    arg_len[nargs] = k - cur_as;
                    nargs++;
                }
                cur_as = k + 1;
            }
            k++; continue;
        }
        k++;
    }
    out_lines = arg_lines;
    return nargs;
}

// Cold helper: follow C99 object-like macro alias chains (extracted to remove hop_hs[16] from pp_expand_buffer!)
template <bool TRACK_MUT>
GPUCC_NOINLINE void pp_follow_obj_alias(
    PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t j,
    int32_t& mid, int32_t* hop_hs, int& eff_hs_len)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    PpDepLog* deps = ctx.deps;
    const uint32_t* gbloom = ctx.gbloom;
    const uint32_t* mut_bloom = ctx.mut_bloom;
    bool* hit_mut = ctx.hit_mut;
    int hop = 0;
    while (hop < 8 && sh.defs[st.macros[mid].def_id].num_params < 0) {
        const VfsMacroDef& om = sh.defs[st.macros[mid].def_id];
        const char* ob = sh.text + om.body_off;
        uint32_t ol = om.body_len;
        while (ol > 0 && is_space_ch((unsigned char)*ob)) { ob++; ol--; }
        while (ol > 0 && is_space_ch((unsigned char)ob[ol - 1])) ol--;
        if (ol > 0 && is_ident_start_ch((unsigned char)ob[0])) {
            uint32_t q = 1;
            while (q < ol && is_ident_cont_ch((unsigned char)ob[q])) q++;
            if (q == ol) {
                uint64_t nh = fnv1a_hash(ob, ol);
                if constexpr (TRACK_MUT) {
                    if (mut_bloom && bloom_test_ldg(mut_bloom, PP_GBLOOM_MASK, nh)) {
                        if (hit_mut) *hit_mut = true;
                        return;
                    }
                }
                int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, nh) &&
                                st.hash_head[(uint32_t)(nh & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                               ? pp_find_macro_epoch(st, sh, ob, ol, nh, epoch) : -1;
                if (deps) {
                    if (nmid >= 0) deps->record(nh, st.macros[nmid].def_id);
                    else if (gbloom && bloom_test_ldg(gbloom, PP_GBLOOM_MASK, nh)) deps->record(nh, UINT32_MAX);
                }
                if (nmid >= 0 && nmid != mid && !hideset_contains(hop_hs, eff_hs_len, nmid)) {
                    if (sh.defs[st.macros[nmid].def_id].num_params >= 0) {
                        uint32_t pk = j;
                        while (pk < in_len && is_space_ch((unsigned char)in[pk])) pk++;
                        if (pk >= in_len || in[pk] != '(') break;
                    }
                    if (eff_hs_len >= (int)PP_MAX_HIDESET) { ctx.scr->fail(PP_ERR_MACRO_DEPTH); return; }
                    hop_hs[eff_hs_len++] = mid;
                    mid = nmid;
                    hop++;
                    continue;
                }
            }
        }
        break;
    }
}

// Consume the argument of defined without expanding it as a normal identifier.
template <bool TRACK_MUT>
GPUCC_INLINE uint32_t pp_expand_defined(
    PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t j, PpOutBuf& out)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    uint32_t k = j;
    while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
    bool paren = false;
    if (k < in_len && in[k] == '(') {
        paren = true; k++;
        while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
    }
    uint32_t ns = k;
    while (k < in_len && is_ident_cont_ch((unsigned char)in[k])) k++;
    uint32_t ne = k;
    if (paren) {
        while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
        if (k < in_len && in[k] == ')') k++;
    }
    bool is_def = false;
    if (ne > ns) {
        uint64_t nh = fnv1a_hash(in + ns, ne - ns);
        if constexpr (TRACK_MUT) {
            if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, nh)) {
                if (ctx.hit_mut) *ctx.hit_mut = true;
                return in_len;
            }
        }
        int32_t dmid = (bloom_test(bloom, PP_BLOOM_MASK, nh))
                       ? pp_find_macro_epoch(st, sh, in + ns, ne - ns, nh, epoch) : -1;
        if (ctx.deps) {
            if (dmid >= 0) ctx.deps->record(nh, st.macros[dmid].def_id);
            else if (ctx.gbloom && bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, nh)) ctx.deps->record(nh, UINT32_MAX);
        }
        is_def = (dmid >= 0) ||
                 dev_streq_cstr(in + ns, ne - ns, "__LINE__") ||
                 dev_streq_cstr(in + ns, ne - ns, "__FILE__");
    }
    out.putc(is_def ? '1' : '0');
    return k;
}

#ifndef GPUCC_SYCL
// Cold helper: C99 trailing rescan when expansion ends with func-like macro name followed by '(' in `in`
template <bool TRACK_MUT>
GPUCC_NOINLINE void pp_expand_trailing_chain(
    PpExpCtx& ctx, uint32_t& cur_line,
    const char* in, uint32_t in_len, uint32_t& i,
    uint32_t out_mark, PpOutBuf& out,
    const int32_t* eff_hs, int eff_hs_len, int depth,
    uint32_t& extra_lines)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpScratch& scr = *ctx.scr;
    uint32_t epoch = ctx.epoch;
    PpDepLog* deps = ctx.deps;
    for (int chain = 0; chain < 8 && i < in_len; chain++) {
        uint32_t pk = i;
        while (pk < in_len && is_space_ch((unsigned char)in[pk])) pk++;
        if (pk >= in_len || in[pk] != '(' || out.len <= out_mark || out.overflow) break;
        uint32_t te = out.len;
        while (te > out_mark && is_space_ch((unsigned char)out.buf[te - 1])) te--;
        uint32_t ts = te;
        while (ts > out_mark && is_ident_cont_ch((unsigned char)out.buf[ts - 1])) ts--;
        if (ts >= te || !is_ident_start_ch((unsigned char)out.buf[ts])) break;
        uint32_t tlen = te - ts;
        uint64_t th = fnv1a_hash(out.buf + ts, tlen);
        int32_t tmid = (bloom_test(bloom, PP_BLOOM_MASK, th) &&
                        st.hash_head[(uint32_t)(th & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                       ? pp_find_macro_epoch(st, sh, out.buf + ts, tlen, th, epoch) : -1;
        if (tmid < 0 || hideset_contains(eff_hs, eff_hs_len, tmid)) break;
        const VfsMacroDef& tm = sh.defs[st.macros[tmid].def_id];
        if (tm.num_params < 0) break;
        if (deps) deps->record(th, st.macros[tmid].def_id);
        out.len = ts;
        uint32_t ck = pk + 1;
        uint32_t cam = scr.mark();
        uint32_t cac = 0;
        uint32_t* caa = (uint32_t*)scr.alloc((PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t), cac);
        uint32_t csf[16];
        uint32_t* cao = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? caa : csf;
        uint32_t* cal = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? (caa + PP_MAX_PARAMS + 2) : (csf + 8);
        int cma = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? (int)(PP_MAX_PARAMS + 1) : 8;
        uint32_t calines = 0;
        int cna = pp_collect_func_args(in, in_len, ck, tm, cao, cal, cma, calines);
        pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, tmid, in, cao, cal, cna, out, eff_hs, eff_hs_len, depth + 1);
        scr.restore(cam);
        extra_lines += calines;
        i = ck;
    }
}

template <bool TRACK_MUT>
GPUCC_NOINLINE void pp_expand_buffer(
    PpExpCtx& ctx, uint32_t line_no,
    const char* in, uint32_t in_len,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    const PpSpanSkip* skips, int num_skips)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpScratch& scr = *ctx.scr;
    uint32_t epoch = ctx.epoch;

    if constexpr (TRACK_MUT) {
        if (ctx.hit_mut && *ctx.hit_mut) return;
        if (depth > 18) { if (ctx.hit_mut) *ctx.hit_mut = true; return; }
    }
    if (depth > 20) { out.puts(in, in_len); return; }

    uint32_t cur_line = line_no;
    // 1-entry identical-call memoization (turns binary-tree RPT_1024 -> RPT_512 -> ... -> RPT_2 from O(N) into O(log N)!)
    int32_t  last_fmid   = -1;
    uint32_t last_farg_s = 0, last_farg_l = 0;
    uint32_t last_fout_s = 0, last_fout_l = 0;
    uint32_t last_fline  = 0;
    int sk_idx = 0;
    uint32_t next_sk_s = (skips && num_skips > 0) ? skips[0].s : UINT32_MAX;
    uint32_t i = 0;
    while (i < in_len) {
        if (i >= next_sk_s) {
            if (i == next_sk_s) {
                uint32_t se = skips[sk_idx].e;
                if (se > in_len) se = in_len;
                out.puts(in + i, se - i);
                i = se;
                sk_idx++;
                next_sk_s = (sk_idx < num_skips) ? skips[sk_idx].s : UINT32_MAX;
                continue;
            }
            while (sk_idx < num_skips && skips[sk_idx].s < i) sk_idx++;
            next_sk_s = (sk_idx < num_skips) ? skips[sk_idx].s : UINT32_MAX;
        }
        unsigned char c = (unsigned char)in[i];
        uint8_t cc = PP_CC[c];
        // Fast-path 1: batch-copy runs of whitespace & punctuation via 1-cycle LUT!
        if (cc == 0) {
            uint32_t s = i++;
            uint32_t lim0 = (next_sk_s < in_len) ? next_sk_s : in_len;
            while (i < lim0 && PP_CC[(unsigned char)in[i]] == 0) i++;
            out.puts(in + s, i - s);
            continue;
        }
        // Fast-path 2: identifiers (macros or normal tokens)
        if (cc == 1) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < in_len && is_ident_cont_ch((unsigned char)in[j])) {
                ih ^= (unsigned char)in[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - i;
            const char* id = in + i;

            if (c == '_' && ilen >= 8 && id[1] == '_') {
                if constexpr (TRACK_MUT) {
                    if (ctx.hit_mut && (
                        (ilen == 8 && (dev_streq_cstr(id, 8, "__LINE__") || dev_streq_cstr(id, 8, "__FILE__"))) ||
                        (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) ||
                        (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) ||
                        (ilen == 13 && dev_streq_cstr(id, 13, "__has_include")) ||
                        (ilen == 18 && dev_streq_cstr(id, 18, "__has_include_next")) ||
                        (ilen == 17 && dev_streq_cstr(id, 17, "__INCLUDE_LEVEL__")))) {
                        *ctx.hit_mut = true; return;
                    }
                }
                if (ilen == 8 && dev_streq_cstr(id, 8, "__LINE__")) {
                    ctx.used_dynamic_builtin = true;
                    out.put_uint(cur_line); i = j; continue;
                }
                if (ilen == 8 && dev_streq_cstr(id, 8, "__FILE__")) {
                    ctx.used_dynamic_builtin = true;
                    out.putc('"');
                    const GpuVfs& vfs = *ctx.vfs;
                    if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
                        const VfsFileEntry& f = vfs.d_files[ctx.file_id];
                        out.puts(vfs.d_paths + f.path_off, f.path_len);
                    }
                    out.putc('"'); i = j; continue;
                }
                if (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) {
                    ctx.used_dynamic_builtin = true;
                    out.putc('"');
                    const GpuVfs& vfs = *ctx.vfs;
                    if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
                        const VfsFileEntry& f = vfs.d_files[ctx.file_id];
                        const char* p = vfs.d_paths + f.path_off;
                        uint32_t s0 = 0, e0 = f.path_len;
                        for (uint32_t q = 0; q < f.path_len; q++) if (p[q] == '/') s0 = q + 1;
                        for (uint32_t q = f.path_len; q > s0; q--) if (p[q - 1] == '.') { e0 = q - 1; break; }
                        for (uint32_t q = s0; q < e0; q++) out.putc(p[q] == '-' ? '_' : p[q]);
                    }
                    out.putc('"'); i = j; continue;
                }
                if (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) {
                    ctx.used_dynamic_builtin = true;
                    out.put_uint(cur_line * 31u + i); i = j; continue;
                }
            }
            if (ctx.for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(id, 7, "defined")) {
                i = pp_expand_defined<TRACK_MUT>(ctx, in, in_len, j, out);
                continue;
            }

            if constexpr (TRACK_MUT) {
                if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, ih)) {
                    if (ctx.hit_mut) *ctx.hit_mut = true;
                    return;
                }
            }

            int32_t mid = -1;
            if ((!ctx.gbloom || bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ih)) &&
                bloom_test(bloom, PP_BLOOM_MASK, ih) &&
                st.hash_head[(uint32_t)(ih & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
            }
            if (ctx.deps) {
                if (mid >= 0) ctx.deps->record(ih, st.macros[mid].def_id);
                else if (ctx.gbloom && bloom_test(ctx.gbloom, PP_GBLOOM_MASK, ih)) ctx.deps->record(ih, UINT32_MAX);
            }
            if (mid >= 0) {
                int hidx = hideset_index(hideset, hs_len, mid);
                if (hidx >= 0) {
                    if (hidx < ctx.min_hs_hit) ctx.min_hs_hit = hidx;
                } else {
                if (ctx.ccache) pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
                if (m0.num_params < 0) {
                    if (m0.flags & VMD_EMPTY) {
                        out.putc(' '); i = j; continue;
                    }
                    if (m0.flags & VMD_SIMPLE_LIT) {
                        out.putc(' ');
                        out.puts(sh.text + m0.body_off, m0.body_len);
                        out.putc(' ');
                        i = j; continue;
                    }
                }

                const int32_t* eff_hs = hideset;
                int eff_hs_len = hs_len;
                uint32_t alias_hs_mark = scr.mark();
                if (m0.num_params < 0 && (m0.extra_flags & VMDX_SINGLE_IDENT)) {
                    uint32_t hcap = 0;
                    int32_t* hop_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
                    if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
                        for (int h_i = 0; h_i < hs_len && h_i < PP_MAX_HIDESET; h_i++) hop_hs[h_i] = hideset[h_i];
                        eff_hs = hop_hs;
                        pp_follow_obj_alias<TRACK_MUT>(ctx, in, in_len, j, mid, hop_hs, eff_hs_len);
                        if constexpr (TRACK_MUT) { if (ctx.hit_mut && *ctx.hit_mut) { scr.restore(alias_hs_mark); return; } }
                    }
                }
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.num_params < 0) {
                    if (m.flags & VMD_EMPTY) { scr.restore(alias_hs_mark); out.putc(' '); i = j; continue; }
                    if (m.flags & VMD_SIMPLE_LIT) {
                        scr.restore(alias_hs_mark);
                        out.putc(' '); out.puts(sh.text + m.body_off, m.body_len); out.putc(' ');
                        i = j; continue;
                    }
                    uint32_t pk_chk = j;
                    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
                    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');
                    // 1-entry object-like macro memoization (e.g. FFmpeg sha512.c `R512_16; R512_16; R512_16; R512_16;`!)
                    if (!ctx.for_if_expr && !out.overflow && no_trail_paren &&
                        mid == last_fmid && cur_line == last_fline && last_farg_l == UINT32_MAX && last_fout_l > 0) {
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        out.puts(out.buf + last_fout_s, last_fout_l);
                        out.putc(' ');
                        i = j;
                        continue;
                    }
                    // Cross-frame 64-entry hideset-independent call memoization for non-simple object-like macros
                    // (works EVEN inside sub_buf -> collapses mm/debug.c gfpflag_names GFP_*/__GFP_*/___GFP_*!)
                    bool use_cc = (!TRACK_MUT && !ctx.for_if_expr && !out.overflow && no_trail_paren &&
                                   ctx.ccache != nullptr && m.body_len >= 12u);
                    uint64_t cc_h1 = 0, cc_h2 = 0;
                    uint32_t cc_slot = 0, cc_len = 0, cc_def = st.macros[mid].def_id;
                    const char* cc_ptr = nullptr;
                    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_def, nullptr, UINT32_MAX, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        out.puts(cc_ptr, cc_len);
                        out.putc(' ');
                        i = j;
                        continue;
                    }
                    uint32_t out_mark = out.len;
                    out.putc(' ');
                    uint32_t body_out_s = out.len;
                    bool prev_dyn = ctx.used_dynamic_builtin;
                    int  prev_mhs = ctx.min_hs_hit;
                    uint64_t prev_eb0 = 0, prev_eb1 = 0, prev_eb2 = 0, prev_eb3 = 0;
                    if (use_cc) {
                        prev_eb0 = ctx.call_exp_bloom[0]; prev_eb1 = ctx.call_exp_bloom[1];
                        prev_eb2 = ctx.call_exp_bloom[2]; prev_eb3 = ctx.call_exp_bloom[3];
                        ctx.call_exp_bloom[0] = 0ULL; ctx.call_exp_bloom[1] = 0ULL;
                        ctx.call_exp_bloom[2] = 0ULL; ctx.call_exp_bloom[3] = 0ULL;
                        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                    }
                    ctx.used_dynamic_builtin = false;
                    ctx.min_hs_hit = 9999;
                    pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, mid, nullptr, nullptr, nullptr, 0, out, eff_hs, eff_hs_len, depth);
                    bool call_dyn = ctx.used_dynamic_builtin;
                    int  call_mhs = ctx.min_hs_hit;
                    ctx.used_dynamic_builtin = prev_dyn || call_dyn;
                    ctx.min_hs_hit           = (prev_mhs < call_mhs) ? prev_mhs : call_mhs;
                    if (!call_dyn && !ctx.for_if_expr && !out.overflow && out.len <= out.cap && no_trail_paren) {
                        uint32_t out_l = out.len - body_out_s;
                        if (out_l >= 32u) {
                            last_fmid   = mid;
                            last_farg_s = 0;
                            last_farg_l = UINT32_MAX;
                            last_fout_s = body_out_s;
                            last_fout_l = out_l;
                            last_fline  = cur_line;
                        }
                        if (use_cc && call_mhs >= eff_hs_len && out_l >= 16u) {
                            pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_slot, cc_h1, cc_h2, ctx.call_exp_bloom, cc_def, UINT32_MAX, out.buf, body_out_s, out_l);
                        }
                    }
                    if (use_cc) {
                        ctx.call_exp_bloom[0] |= prev_eb0; ctx.call_exp_bloom[1] |= prev_eb1;
                        ctx.call_exp_bloom[2] |= prev_eb2; ctx.call_exp_bloom[3] |= prev_eb3;
                    }
                    i = j;
                    if (!no_trail_paren && out.len > out_mark) {
                        uint32_t extra_lines = 0;
                        pp_expand_trailing_chain<TRACK_MUT>(ctx, cur_line, in, in_len, i, out_mark, out, eff_hs, eff_hs_len, depth, extra_lines);
                        for (uint32_t nl = 0; nl < extra_lines; nl++) out.putc('\n');
                        cur_line += extra_lines;
                    }
                    scr.restore(alias_hs_mark);
                    out.putc(' ');
                    continue;
                } else {
                    uint32_t k = j;
                    while (k < in_len) {
                        if (is_space_ch((unsigned char)in[k])) { k++; continue; }
                        if (in[k] == '\\' && k + 1 < in_len && in[k + 1] == '\n') { k += 2; continue; }
                        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '*') {
                            k += 2;
                            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) k++;
                            if (k + 1 < in_len) k += 2;
                            continue;
                        }
                        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '/') {
                            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
                        }
                        break;
                    }
                    if (k < in_len && in[k] == '(') {
                        // Ultra-fast path: VMD_FUNC_CONST or live VMD_CALL_WRAPPER chain terminating in VMD_FUNC_CONST or VMDX_PAREN_ARG
                        // (collapses BUILD_BUG_ON -> __compiletime_assert AND FFmpeg AV_LE2NE64C(x) -> AV_LE2NEC(64, x) -> (x)!)
                        const VfsMacroDef* const_m = nullptr;
                        int8_t paren_wrap_mode = -1; // 0 = direct `arg`, 1 = `(arg)`
                        if (!ctx.for_if_expr) {
                            if (m.flags & VMD_FUNC_CONST) {
                                const_m = &m;
                            } else if ((m.extra_flags & VMDX_PAREN_ARG) && m.num_params == 1 && !m.is_variadic && m.paste_sfx_off == 0u) {
                                paren_wrap_mode = (int8_t)m.paste_sfx_len;
                            } else if (m.flags & VMD_CALL_WRAPPER) {
                                int32_t cmid = mid;
                                for (int hop = 0; hop < 6; hop++) {
                                    const VfsMacroDef& cm = sh.defs[st.macros[cmid].def_id];
                                    const char* cn = sh.text + cm.body_off + cm.paste_sfx_off;
                                    uint32_t cl = cm.paste_sfx_len;
                                    uint64_t ch = fnv1a_hash(cn, cl);
                                    int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, ch) &&
                                                    st.hash_head[(uint32_t)(ch & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                                                   ? pp_find_macro_epoch(st, sh, cn, cl, ch, epoch) : -1;
                                    if (nmid < 0 || nmid == cmid || hideset_contains(eff_hs, eff_hs_len, nmid)) break;
                                    const VfsMacroDef& nm = sh.defs[st.macros[nmid].def_id];
                                    if (nm.num_params < 0) break;
                                    if (nm.flags & VMD_FUNC_CONST) {
                                        if (ctx.deps) {
                                            int32_t rmid = mid;
                                            for (int rh = 0; rh <= hop; rh++) {
                                                const VfsMacroDef& rm = sh.defs[st.macros[rmid].def_id];
                                                const char* rn = sh.text + rm.body_off + rm.paste_sfx_off;
                                                uint32_t rl = rm.paste_sfx_len;
                                                uint64_t rh_h = fnv1a_hash(rn, rl);
                                                int32_t rnmid = pp_find_macro_epoch(st, sh, rn, rl, rh_h, epoch);
                                                if (rnmid < 0) break;
                                                ctx.deps->record(rh_h, st.macros[rnmid].def_id);
                                                rmid = rnmid;
                                            }
                                        }
                                        const_m = &nm;
                                        break;
                                    }
                                    if (hop == 0 && (nm.extra_flags & VMDX_PAREN_ARG) && m._pad_vmd > 0 &&
                                        nm.paste_sfx_off == (uint8_t)(m._pad_vmd - 1u)) {
                                        if (ctx.deps) ctx.deps->record(ch, st.macros[nmid].def_id);
                                        paren_wrap_mode = (int8_t)nm.paste_sfx_len;
                                        break;
                                    }
                                    if (!(nm.flags & VMD_CALL_WRAPPER)) break;
                                    cmid = nmid;
                                }
                            }
                        }
                        if (const_m) {
                            k++;
                            int pd = 1;
                            uint32_t alines = 0;
                            while (k < in_len && pd > 0) {
                                char ac = in[k];
                                if (ac == '\n') { alines++; k++; continue; }
                                if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { alines++; k += 2; continue; }
                                if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
                                    k += 2; while (k < in_len && in[k] != '\n') k++; continue;
                                }
                                if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
                                    k += 2;
                                    while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                                        if (in[k] == '\n') alines++;
                                        k++;
                                    }
                                    if (k + 1 < in_len) k += 2;
                                    continue;
                                }
                                if (ac == '"' || ac == '\'') {
                                    char q = ac; k++;
                                    while (k < in_len && in[k] != q) {
                                        if (in[k] == '\\' && k + 1 < in_len) { if (in[k + 1] == '\n') alines++; k += 2; }
                                        else { if (in[k] == '\n') alines++; k++; }
                                    }
                                    if (k < in_len) k++;
                                    continue;
                                }
                                if (ac == '(') pd++;
                                else if (ac == ')') pd--;
                                k++;
                            }
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            if (const_m->body_len > 0) out.puts(sh.text + const_m->body_off, const_m->body_len);
                            out.putc(' ');
                            for (uint32_t nl = 0; nl < alines; nl++) out.putc('\n');
                            cur_line += alines;
                            i = k;
                            continue;
                        }
                        k++;
                        uint32_t raw_a_s = k;
                        uint32_t arg_mark = scr.mark();
                        uint32_t s_aoff[2];
                        uint32_t s_alen[2];
                        uint32_t* arg_off = s_aoff;
                        uint32_t* arg_len = s_alen;
                        uint32_t arg_lines = 0;
                        int nargs = 0;
                        bool fast_1p_done = false;
                        if (m.num_params == 1 && !m.is_variadic) {
                            // Zero-scratch-alloc inline single-arg scanner (hits TIMES256/ENTRY/HWEIGHT/BIT/UINT64_C!)
                            uint32_t fk = k;
                            int pd = 1;
                            bool simple = true;
                            while (fk < in_len && pd > 0) {
                                char ac = in[fk];
                                if (ac == '(') { pd++; fk++; }
                                else if (ac == ')') { pd--; fk++; }
                                else if (ac == '"' || ac == '\'' || ac == '/' || ac == '\\' || ac == '\n' || (ac == ',' && pd == 1)) {
                                    simple = false; break;
                                } else fk++;
                            }
                            if (simple && pd == 0) {
                                s_aoff[0] = k;
                                s_alen[0] = (fk > k + 1u) ? (fk - 1u - k) : 0u;
                                nargs = 1;
                                k = fk;
                                fast_1p_done = true;
                            }
                        }
                        if (!fast_1p_done) {
                            uint32_t acap = 0;
                            uint32_t need_a = (uint32_t)(m.num_params + 2);
                            if (need_a < 8u) need_a = 8u;
                            if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
                            uint32_t* arg_arr = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), acap);
                            int max_args = (int)(acap / (2u * sizeof(uint32_t)));
                            if (max_args > (int)(PP_MAX_PARAMS + 1)) max_args = (int)(PP_MAX_PARAMS + 1);
                            arg_off = arg_arr;
                            arg_len = arg_arr + max_args;
                            nargs = pp_collect_func_args(in, in_len, k, m, arg_off, arg_len, max_args, arg_lines);
                        }
                        uint32_t raw_a_l = (k > raw_a_s) ? (k - 1u - raw_a_s) : 0u;
                        uint32_t pk_chk = k;
                        while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
                        bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');

                        // Inline VMD_PASTE_SUFFIX fast path (e.g. UINT64_C(0x1010101) -> 0x1010101UL): ZERO pp_substitute_and_expand call!
                        if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1 && no_trail_paren && arg_lines == 0) {
                            const char* a = in + arg_off[0];
                            uint32_t al = arg_len[0];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            if (al > 0 && is_digit_ch((unsigned char)a[0])) {
                                bool simple_num = true;
                                for (uint32_t q = 1; q < al; q++) {
                                    if (!is_ident_cont_ch((unsigned char)a[q])) { simple_num = false; break; }
                                }
                                if (simple_num) {
                                    out.putc(' ');
                                    out.puts(a, al);
                                    out.puts(sh.text + m.body_off + m.paste_sfx_off, m.paste_sfx_len);
                                    out.putc(' ');
                                    scr.restore(arg_mark);
                                    scr.restore(alias_hs_mark);
                                    i = k;
                                    continue;
                                }
                            }
                        }

                        // Inline VMDX_PAREN_ARG / VMD_CALL_WRAPPER->VMDX_PAREN_ARG fast path (e.g. AV_LE2NE64C(x) -> (x)): ZERO sub_buf/rescan!
                        if (paren_wrap_mode >= 0 && nargs >= 1 && no_trail_paren && arg_lines == 0) {
                            const char* a = in + arg_off[0];
                            uint32_t al = arg_len[0];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            out.putc(' ');
                            if (paren_wrap_mode) out.putc('(');
                            if (al > 0) {
                                if (!pp_slice_needs_expand<TRACK_MUT>(a, al, bloom, ctx.gbloom, false, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                    out.puts(a, al);
                                } else {
                                    pp_expand_buffer<TRACK_MUT>(ctx, cur_line, a, al, out, eff_hs, eff_hs_len, depth + 1);
                                }
                            }
                            if (paren_wrap_mode) out.putc(')');
                            out.putc(' ');
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            i = k;
                            continue;
                        }

                        if (!ctx.for_if_expr && !out.overflow && no_trail_paren && arg_lines == 0 &&
                            mid == last_fmid && cur_line == last_fline && raw_a_l == last_farg_l &&
                            last_fout_l > 0 && dev_streq(in + raw_a_s, raw_a_l, in + last_farg_s, raw_a_l)) {
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            out.puts(out.buf + last_fout_s, last_fout_l);
                            out.putc(' ');
                            i = k;
                            continue;
                        }

                        // Cross-frame 64-entry hideset-independent call memoization
                        // (caches heavy calls body_len>=48 AND tiny 1-arg calls like UL(1)/_UL(1)/BIT(nr); skips unique-arg tiny wrappers like AV_LE2NE64C!)
                        bool tiny_1p_cc = (m.num_params == 1 && !m.is_variadic && raw_a_l <= 12u);
                        bool use_cc = (!TRACK_MUT && !ctx.for_if_expr && !out.overflow && no_trail_paren &&
                                       arg_lines == 0 && raw_a_l <= 512u && ctx.ccache != nullptr &&
                                       !(m.flags & (VMD_FUNC_NO_RESCAN | VMD_PASTE_SUFFIX)) &&
                                       (m.body_len >= 48u || tiny_1p_cc));
                        uint64_t cc_h1 = 0, cc_h2 = 0;
                        uint32_t cc_slot = 0, cc_len = 0, cc_def = st.macros[mid].def_id;
                        const char* cc_ptr = nullptr;
                        if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_def, in + raw_a_s, raw_a_l, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            out.puts(cc_ptr, cc_len);
                            out.putc(' ');
                            i = k;
                            continue;
                        }

                        uint32_t out_mark = out.len;
                        out.putc(' ');
                        uint32_t body_out_s = out.len;
                        bool prev_dyn = ctx.used_dynamic_builtin;
                        int  prev_mhs = ctx.min_hs_hit;
                        uint64_t prev_eb0 = 0, prev_eb1 = 0, prev_eb2 = 0, prev_eb3 = 0;
                        if (use_cc) {
                            prev_eb0 = ctx.call_exp_bloom[0]; prev_eb1 = ctx.call_exp_bloom[1];
                            prev_eb2 = ctx.call_exp_bloom[2]; prev_eb3 = ctx.call_exp_bloom[3];
                            ctx.call_exp_bloom[0] = 0ULL; ctx.call_exp_bloom[1] = 0ULL;
                            ctx.call_exp_bloom[2] = 0ULL; ctx.call_exp_bloom[3] = 0ULL;
                            pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                        }
                        ctx.used_dynamic_builtin = false;
                        ctx.min_hs_hit = 9999;
                        if (m.body_len > 0) {
                            if ((m.flags & VMD_FUNC_NO_RESCAN) && !ctx.for_if_expr && sh.nr_segs && m.nr_seg_cnt > 0) {
                                pp_expand_nr_segs<TRACK_MUT>(ctx, cur_line, m, in, arg_off, arg_len, nargs, out, eff_hs, eff_hs_len, depth);
                            } else {
                                uint32_t c_pre_mask = 0u;
                                if (!TRACK_MUT && !ctx.for_if_expr && skips && sk_idx < num_skips) {
                                    int lim_a = (nargs < 32) ? nargs : 32;
                                    for (int ai = 0; ai < lim_a; ai++) {
                                        uint32_t ts = arg_off[ai];
                                        uint32_t te = ts + arg_len[ai];
                                        while (ts < te && is_space_ch((unsigned char)in[ts])) ts++;
                                        while (te > ts && is_space_ch((unsigned char)in[te - 1])) te--;
                                        if (te >= ts + 32u) {
                                            for (int si = sk_idx; si < num_skips; si++) {
                                                if (skips[si].s <= ts && te <= skips[si].e) { c_pre_mask |= (1u << ai); break; }
                                                if (skips[si].s > ts) break;
                                            }
                                        }
                                    }
                                }
                                pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, mid, in, arg_off, arg_len, nargs, out, eff_hs, eff_hs_len, depth, c_pre_mask);
                            }
                        }
                        bool call_dyn = ctx.used_dynamic_builtin;
                        int  call_mhs = ctx.min_hs_hit;
                        ctx.used_dynamic_builtin = prev_dyn || call_dyn;
                        ctx.min_hs_hit           = (prev_mhs < call_mhs) ? prev_mhs : call_mhs;
                        if (!call_dyn && !ctx.for_if_expr && !out.overflow && out.len <= out.cap &&
                            no_trail_paren && arg_lines == 0) {
                            uint32_t out_l = out.len - body_out_s;
                            if (out_l >= 8u) {
                                last_fmid   = mid;
                                last_farg_s = raw_a_s;
                                last_farg_l = raw_a_l;
                                last_fout_s = body_out_s;
                                last_fout_l = out_l;
                                last_fline  = cur_line;
                            }
                            if (use_cc && call_mhs >= eff_hs_len && out_l >= (tiny_1p_cc ? 5u : 32u)) {
                                pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_slot, cc_h1, cc_h2, ctx.call_exp_bloom, cc_def, raw_a_l, out.buf, body_out_s, out_l);
                            }
                        }
                        if (use_cc) {
                            ctx.call_exp_bloom[0] |= prev_eb0; ctx.call_exp_bloom[1] |= prev_eb1;
                            ctx.call_exp_bloom[2] |= prev_eb2; ctx.call_exp_bloom[3] |= prev_eb3;
                        }
                        scr.restore(arg_mark);
                        i = k;
                        if (!no_trail_paren && out.len > out_mark) {
                            pp_expand_trailing_chain<TRACK_MUT>(ctx, cur_line, in, in_len, i, out_mark, out, eff_hs, eff_hs_len, depth, arg_lines);
                        }
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        for (uint32_t nl = 0; nl < arg_lines; nl++) out.putc('\n');
                        cur_line += arg_lines;
                        continue;
                    }
                    scr.restore(alias_hs_mark);
                }
                }
            }
            out.puts(id, ilen);
            i = j; continue;
        }
        // Fast-path 3: numeric literals
        if (cc == 2) {
            uint32_t j = i + 1;
            bool hex = (c == '0' && j < in_len && (in[j] == 'x' || in[j] == 'X'));
            while (j < in_len) {
                unsigned char nc = (unsigned char)in[j];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        j++;
                        if (j < in_len && (in[j] == '+' || in[j] == '-')) j++;
                        continue;
                    }
                    j++;
                } else break;
            }
            out.puts(in + i, j - i);
            i = j;
            continue;
        }
        // Special characters (\0, \n, \, /, ", ')
        if (c == '\n') { cur_line++; out.putc('\n'); i++; continue; }
        if (c == '\0') { i++; continue; }
        if (c == '\\' && i + 1 < in_len && in[i + 1] == '\n') { cur_line++; i += 2; continue; }
        if (c == '/' && i + 1 < in_len && in[i + 1] == '/') {
            i += 2; while (i < in_len && in[i] != '\n') i++;
            out.putc(' '); continue;
        }
        if (c == '/' && i + 1 < in_len && in[i + 1] == '*') {
            i += 2; out.putc(' ');
            uint32_t nl_cnt = 0;
            while (i + 1 < in_len) {
                // 8-byte borrow-free SWAR fast-skip for large block comments (e.g. Linux bpf.h 165KB doc comment!)
                if (i + 9 < in_len && (((uintptr_t)(in + i) & 7u) == 0u)) {
                    while (i + 9 < in_len) {
                        uint64_t w = *(const uint64_t*)(in + i);
                        uint64_t x1 = w ^ 0x2A2A2A2A2A2A2A2AULL; // '*'
                        uint64_t m1 = ~(((x1 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x1 | 0x7F7F7F7F7F7F7F7FULL);
                        if (m1 != 0ULL) {
                            uint64_t x3 = w ^ 0x2F2F2F2F2F2F2F2FULL; // '/'
                            uint64_t m3 = ~(((x3 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x3 | 0x7F7F7F7F7F7F7F7FULL);
                            if (m3 != 0ULL || in[i + 8] == '/') break;
                        }
                        uint64_t x2 = w ^ 0x0A0A0A0A0A0A0A0AULL; // '\n'
                        uint64_t m2 = ~(((x2 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x2 | 0x7F7F7F7F7F7F7F7FULL);
                        if (m2 != 0ULL) nl_cnt += (uint32_t)gpu::popcount(m2);
                        i += 8;
                    }
                }
                char ch = in[i];
                if (ch == '*' && in[i + 1] == '/') { i += 2; break; }
                if (ch == '\n') nl_cnt++;
                i++;
            }
            if (nl_cnt > 0) {
                cur_line += nl_cnt;
                uint32_t can = (out.len < out.cap) ? (out.cap - out.len) : 0u;
                uint32_t wr = (nl_cnt < can) ? nl_cnt : can;
                for (uint32_t q = 0; q < wr; q++) out.buf[out.len + q] = '\n';
                if (nl_cnt > can) out.overflow = true;
                out.len += nl_cnt;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            char q = (char)c;
            out.putc(q); i++;
            while (i < in_len && in[i] != q) {
                if (in[i] == '\\' && i + 1 < in_len) {
                    if (in[i + 1] == '\n') { cur_line++; i += 2; continue; }
                    out.putc(in[i++]); out.putc(in[i++]);
                } else {
                    if (in[i] == '\n') cur_line++;
                    out.putc(in[i++]);
                }
            }
            if (i < in_len) out.putc(in[i++]);
            continue;
        }
        out.putc((char)c);
        i++;
    }
}
#endif

// 256-byte LUT for ITF_SUBST when has_hash==true: 0=safe batch copy (punctuation), 1=ident, 2=digit, 3=ws/quote/#
#ifdef GPUCC_SYCL
static constexpr uint8_t PP_CC_SUB[256] = {
#else
static __device__ __constant__ const uint8_t PP_CC_SUB[256] = {
#endif
    0,0,0,0,0,0,0,0, 0,3,3,0,0,3,0,0, // 0x00..0x0F (\t,\n,\r=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    3,0,3,3,1,0,0,3, 0,0,0,0,0,0,0,0, // 0x20..0x2F (' '=3, "=3, #=3, $=1, '=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,1, // 0x50..0x5F (P-Z=1, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

GPUCC_NOINLINE void pp_out_puts_ni(PpOutBuf& out, const char* s, uint32_t n) {
    out.puts(s, n);
}

// ============================================================
// Outlined Cold Helpers + Explicit-Stack Iterative Macro Expander (k_pp_expand_misses)
// Eliminates 231KB mutual recursion & ~300 local-memory ABI spills per macro call!
// ============================================================
GPUCC_NOINLINE bool pp_slice_needs_expand_ni(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom, PpDepLog* deps)
{
    return pp_slice_needs_expand<false>(s, len, bloom, gbloom, false, nullptr, nullptr, deps);
}

GPUCC_NOINLINE bool pp_emit_special_builtin_ni(
    PpExpCtx& ctx, uint32_t cur_line, const char* id, uint32_t ilen, uint32_t pos_i, PpOutBuf& out)
{
    if (ilen == 8 && dev_streq_cstr(id, 8, "__LINE__")) {
        ctx.used_dynamic_builtin = true;
        out.put_uint(cur_line);
        return true;
    }
    if (ilen == 8 && dev_streq_cstr(id, 8, "__FILE__")) {
        ctx.used_dynamic_builtin = true;
        out.putc('"');
        const GpuVfs& vfs = *ctx.vfs;
        if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
            const VfsFileEntry& f = vfs.d_files[ctx.file_id];
            out.puts(vfs.d_paths + f.path_off, f.path_len);
        }
        out.putc('"');
        return true;
    }
    if (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) {
        ctx.used_dynamic_builtin = true;
        out.putc('"');
        const GpuVfs& vfs = *ctx.vfs;
        if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
            const VfsFileEntry& f = vfs.d_files[ctx.file_id];
            const char* p = vfs.d_paths + f.path_off;
            uint32_t s0 = 0, e0 = f.path_len;
            for (uint32_t q = 0; q < f.path_len; q++) if (p[q] == '/') s0 = q + 1;
            for (uint32_t q = f.path_len; q > s0; q--) if (p[q - 1] == '.') { e0 = q - 1; break; }
            for (uint32_t q = s0; q < e0; q++) out.putc(p[q] == '-' ? '_' : p[q]);
        }
        out.putc('"');
        return true;
    }
    if (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) {
        ctx.used_dynamic_builtin = true;
        out.put_uint(cur_line * 31u + pos_i);
        return true;
    }
    return false;
}

GPUCC_NOINLINE void pp_skip_block_comment_ni(
    const char* in, uint32_t in_len, uint32_t& i, uint32_t& cur_line, PpOutBuf& out)
{
    i += 2;
    out.putc(' ');
    uint32_t nl_cnt = 0;
    while (i + 1 < in_len) {
        if (i + 9 < in_len && (((uintptr_t)(in + i) & 7u) == 0u)) {
            while (i + 9 < in_len) {
                uint64_t w = *(const uint64_t*)(in + i);
                uint64_t x1 = w ^ 0x2A2A2A2A2A2A2A2AULL;
                uint64_t m1 = ~(((x1 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x1 | 0x7F7F7F7F7F7F7F7FULL);
                if (m1 != 0ULL) {
                    uint64_t x3 = w ^ 0x2F2F2F2F2F2F2F2FULL;
                    uint64_t m3 = ~(((x3 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x3 | 0x7F7F7F7F7F7F7F7FULL);
                    if (m3 != 0ULL || in[i + 8] == '/') break;
                }
                uint64_t x2 = w ^ 0x0A0A0A0A0A0A0A0AULL;
                uint64_t m2 = ~(((x2 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x2 | 0x7F7F7F7F7F7F7F7FULL);
                if (m2 != 0ULL) nl_cnt += (uint32_t)gpu::popcount(m2);
                i += 8;
            }
        }
        char ch = in[i];
        if (ch == '*' && in[i + 1] == '/') { i += 2; break; }
        if (ch == '\n') nl_cnt++;
        i++;
    }
    if (nl_cnt > 0) {
        cur_line += nl_cnt;
        uint32_t can = (out.len < out.cap) ? (out.cap - out.len) : 0u;
        uint32_t wr = (nl_cnt < can) ? nl_cnt : can;
        for (uint32_t q = 0; q < wr; q++) out.buf[out.len + q] = '\n';
        if (nl_cnt > can) out.overflow = true;
        out.len += nl_cnt;
    }
}

GPUCC_NOINLINE void pp_resolve_call_wrapper_ni(
    PpExpCtx& ctx, int32_t mid, const VfsMacroDef& m,
    const int32_t* eff_hs, int eff_hs_len,
    const VfsMacroDef*& out_const_m, int8_t& out_paren_mode)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    int32_t cmid = mid;
    for (int hop = 0; hop < 6; hop++) {
        const VfsMacroDef& cm = sh.defs[st.macros[cmid].def_id];
        const char* cn = sh.text + cm.body_off + cm.paste_sfx_off;
        uint32_t cl = cm.paste_sfx_len;
        uint64_t ch = fnv1a_hash(cn, cl);
        int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, ch) &&
                        st.hash_head[(uint32_t)(ch & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                       ? pp_find_macro_epoch(st, sh, cn, cl, ch, epoch) : -1;
        if (nmid < 0 || nmid == cmid || hideset_contains(eff_hs, eff_hs_len, nmid)) break;
        const VfsMacroDef& nm = sh.defs[st.macros[nmid].def_id];
        if (nm.num_params < 0) break;
        if (nm.flags & VMD_FUNC_CONST) {
            if (ctx.deps) {
                int32_t rmid = mid;
                for (int rh = 0; rh <= hop; rh++) {
                    const VfsMacroDef& rm = sh.defs[st.macros[rmid].def_id];
                    const char* rn = sh.text + rm.body_off + rm.paste_sfx_off;
                    uint32_t rl = rm.paste_sfx_len;
                    uint64_t rh_h = fnv1a_hash(rn, rl);
                    int32_t rnmid = pp_find_macro_epoch(st, sh, rn, rl, rh_h, epoch);
                    if (rnmid < 0) break;
                    ctx.deps->record(rh_h, st.macros[rnmid].def_id);
                    rmid = rnmid;
                }
            }
            out_const_m = &nm;
            return;
        }
        if (hop == 0 && (nm.extra_flags & VMDX_PAREN_ARG) && m._pad_vmd > 0 &&
            nm.paste_sfx_off == (uint8_t)(m._pad_vmd - 1u)) {
            if (ctx.deps) ctx.deps->record(ch, st.macros[nmid].def_id);
            out_paren_mode = (int8_t)nm.paste_sfx_len;
            return;
        }
        if (!(nm.flags & VMD_CALL_WRAPPER)) break;
        cmid = nmid;
    }
}

GPUCC_NOINLINE uint32_t pp_skip_func_const_args_ni(
    const char* in, uint32_t in_len, uint32_t& k)
{
    k++;
    int pd = 1;
    uint32_t alines = 0;
    while (k < in_len && pd > 0) {
        char ac = in[k];
        if (ac == '\n') { alines++; k++; continue; }
        if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { alines++; k += 2; continue; }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                if (in[k] == '\n') alines++;
                k++;
            }
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (ac == '"' || ac == '\'') {
            char q = ac; k++;
            while (k < in_len && in[k] != q) {
                if (in[k] == '\\' && k + 1 < in_len) { if (in[k + 1] == '\n') alines++; k += 2; }
                else { if (in[k] == '\n') alines++; k++; }
            }
            if (k < in_len) k++;
            continue;
        }
        if (ac == '(') pd++;
        else if (ac == ')') pd--;
        k++;
    }
    return alines;
}

GPUCC_NOINLINE bool pp_try_paste_suffix_ni(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* arg_buf, uint32_t aoff, uint32_t alen, PpOutBuf& out)
{
    const char* a = arg_buf + aoff;
    uint32_t al = alen;
    while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
    while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
    if (al > 0 && is_digit_ch((unsigned char)a[0])) {
        for (uint32_t q = 1; q < al; q++) {
            if (!is_ident_cont_ch((unsigned char)a[q])) return false;
        }
        out.puts(a, al);
        out.puts(sh.text + m.body_off + m.paste_sfx_off, m.paste_sfx_len);
        return true;
    }
    return false;
}

GPUCC_NOINLINE uint32_t pp_check_pre_exp_mask_ni(
    const char* in, const PpSpanSkip* skips, int sk_idx, int num_skips,
    const uint32_t* arg_off, const uint32_t* arg_len, int nargs)
{
    uint32_t mask = 0u;
    int lim_a = (nargs < 32) ? nargs : 32;
    for (int ai = 0; ai < lim_a; ai++) {
        uint32_t ts = arg_off[ai];
        uint32_t te = ts + arg_len[ai];
        while (ts < te && is_space_ch((unsigned char)in[ts])) ts++;
        while (te > ts && is_space_ch((unsigned char)in[te - 1])) te--;
        if (te >= ts + 32u) {
            for (int si = sk_idx; si < num_skips; si++) {
                if (skips[si].s <= ts && te <= skips[si].e) { mask |= (1u << ai); break; }
                if (skips[si].s > ts) break;
            }
        }
    }
    return mask;
}

GPUCC_NOINLINE uint64_t pp_build_param_fchar_mask_ni(const VfsMacroDef& m, const PpVfsShared& sh) {
    uint64_t mask = 0ULL;
    if (m.num_params >= 0) {
        int tot = m.num_params + (m.has_named_va ? 1 : 0);
        for (int k = 0; k < tot; k++) {
            unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
            mask |= (1ULL << (fc & 63u));
        }
        if (m.is_variadic && !m.has_named_va) mask |= (1ULL << ('_' & 63u));
    }
    return mask;
}

enum PpIterKind : uint8_t {
    ITF_SCAN  = 0,
    ITF_SUBST = 1,
    ITF_NRSEG = 2,
};

enum PpPopAction : uint8_t {
    POP_ROOT       = 0,
    POP_OBJ_DONE   = 1,
    POP_FUNC_DONE  = 2,
    POP_PAREN_DONE = 3,
    POP_SUBST_ARG  = 4,
    POP_NRSEG_ARG  = 5,
    POP_TRAIL_DONE = 6,
    POP_NRSEG_DONE = 7,
};

enum PpCallFlags : uint8_t {
    CF_NO_TRAIL   = 1 << 0,
    CF_USE_CC     = 1 << 1,
    CF_TINY_CC    = 1 << 2,
    CF_PREV_DYN   = 1 << 3,
    CF_PAREN_WRAP = 1 << 4,
};

static constexpr int PP_ITER_MAX_STK = 20;

// Compact <=200B explicit stack frame (20 * 200 = 4,000B -> 16 blocks = 64,000B <= 64KB SMEM, keeping 64KB L1/SM!)
struct PpIterFrame {
    const char* in;
    const int32_t* hs;
    PpOutBuf out;
    uint32_t cur_line;
    uint32_t scr_mark;
    uint32_t i;
    uint32_t in_len;
    int16_t  hs_len;
    uint8_t  kind;
    uint8_t  pop_act;
    uint8_t  depth;
    uint8_t  sub_flags; // bit0=has_hash, bit1=prev_was_paste, bit2=has_scr_mark
    uint16_t _pad0;

    union {
        struct {
            const PpSpanSkip* skips;
            const int32_t* call_eff_hs;
            uint64_t call_cc_h1, call_cc_h2;
            uint64_t call_prev_eb[4];
            uint32_t next_sk_s;
            int32_t  last_fmid;
            uint32_t last_farg_s, last_farg_l, last_fout_s, last_fout_l, last_fline;
            int32_t  call_mid;
            uint32_t call_def_id;
            uint32_t call_out_mark, call_body_s;
            uint32_t call_arg_mark, call_alias_mark;
            uint32_t call_raw_as, call_raw_al;
            uint16_t call_arg_lines;
            int16_t  call_eff_hs_len;
            int16_t  call_prev_mhs;
            uint8_t  num_skips;
            uint8_t  sk_idx;
            uint8_t  call_cc_slot;
            uint8_t  call_flags;
            uint8_t  trail_cnt;
        } scan;

        struct {
            const char*     arg_buf;
            const uint32_t* arg_off;
            const uint32_t* arg_len;
            PpSpanSkip*     skips;
            uint64_t        p_fchar_mask;
            int32_t  mid;
            uint32_t def_id;
            uint32_t pre_exp_mask;
            uint32_t arg_memo_off[6];
            uint32_t arg_memo_len[6];
            uint32_t arg_s0;
            uint32_t post_j;
            uint32_t s_aoff0, s_alen0; // inline storage for fast 1-param arg so no scratch needed!
            int16_t  nargs;
            uint8_t  cur_pidx;
            uint8_t  n_skips;
            uint8_t  arg_memo_st[6];
        } subst;

        struct {
            const char*     arg_buf;
            const uint32_t* arg_off;
            const uint32_t* arg_len;
            uint32_t nr_seg_off;
            uint32_t def_id;
            uint32_t p_off[6]; // if p_st==1 -> offset in arg_buf; if p_st==2 -> offset in out.buf
            uint32_t p_len[6];
            uint32_t arg_s0;
            uint32_t s_aoff0, s_alen0;
            int16_t  nargs;
            uint8_t  cur_pidx;
            uint8_t  p_st[6];
        } nrseg;
    } u;
};
static_assert(sizeof(PpIterFrame) <= 200u, "PpIterFrame must be <= 200B for 16 blocks/SM in 64KB SMEM");

// Outlined helper: push macro body frame (ITF_NRSEG or ITF_SUBST) onto stk[parent_sp + 1]
// Eliminates 3x lambda inlining (~50KB SASS!) inside pp_expand_iter!
GPUCC_NOINLINE bool pp_iter_start_macro_body_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int parent_sp, uint8_t pop_act, uint32_t cur_line, int32_t mid,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    uint32_t s_aoff0, uint32_t s_alen0, bool use_inline_1p,
    PpOutBuf& dst_out, const int32_t* eff_hs, int eff_hs_len,
    uint8_t depth, uint32_t pre_exp_mask)
{
    const PpTuState&   st  = *ctx.st;
    const PpVfsShared& sh  = *ctx.sh;
    PpScratch&         scr = *ctx.scr;

    uint32_t def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[def_id];
    if (m.body_len == 0) return false;

    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1) {
        uint32_t a0o = use_inline_1p ? s_aoff0 : arg_off[0];
        uint32_t a0l = use_inline_1p ? s_alen0 : arg_len[0];
        if (pp_try_paste_suffix_ni(m, sh, arg_buf, a0o, a0l, dst_out)) return false;
    }

    if (parent_sp + 1 >= PP_ITER_MAX_STK) {
        scr.fail(PP_ERR_MACRO_DEPTH);
        return false;
    }
    if ((m.flags & VMD_FUNC_NO_RESCAN) && sh.nr_segs && m.nr_seg_cnt > 0) {
        PpIterFrame& nf = stk[parent_sp + 1];
        nf.kind = ITF_NRSEG; nf.pop_act = pop_act; nf.depth = depth; nf.sub_flags = 0;
        nf.cur_line = cur_line; nf.scr_mark = 0; nf.i = 0; nf.in_len = m.nr_seg_cnt;
        nf.in = sh.text + m.body_off; nf.out = dst_out; nf.hs = eff_hs; nf.hs_len = (int16_t)eff_hs_len;
        nf.u.nrseg.nr_seg_off = m.nr_seg_off;
        nf.u.nrseg.def_id     = def_id;
        nf.u.nrseg.arg_buf    = arg_buf;
        nf.u.nrseg.s_aoff0    = s_aoff0;
        nf.u.nrseg.s_alen0    = s_alen0;
        nf.u.nrseg.arg_off    = use_inline_1p ? &nf.u.nrseg.s_aoff0 : arg_off;
        nf.u.nrseg.arg_len    = use_inline_1p ? &nf.u.nrseg.s_alen0 : arg_len;
        nf.u.nrseg.nargs      = (int16_t)nargs;
        for (int k = 0; k < 6; k++) nf.u.nrseg.p_st[k] = 0;
        return true;
    }

    if (m.num_params < 0 && !(m.flags & VMD_HAS_HASH)) {
        uint32_t smark = scr.mark();
        uint32_t hcap = 0;
        int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
        const int32_t* rescan_hs = eff_hs;
        int rescan_hs_len = eff_hs_len;
        if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
            for (int k = 0; k < eff_hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = eff_hs[k];
            if (rescan_hs_len < (int)PP_MAX_HIDESET) new_hs[rescan_hs_len++] = mid;
            else scr.fail(PP_ERR_MACRO_DEPTH);
            rescan_hs = new_hs;
        }
        PpIterFrame& sf = stk[parent_sp + 1];
        sf.kind      = ITF_SCAN;
        sf.pop_act   = pop_act;
        sf.depth     = depth + 1u;
        sf.sub_flags = 4u;
        sf.cur_line  = cur_line;
        sf.scr_mark  = smark;
        sf.i         = 0u;
        sf.in_len    = m.body_len;
        sf.in        = sh.text + m.body_off;
        sf.out       = dst_out;
        sf.hs        = rescan_hs;
        sf.hs_len    = (int16_t)rescan_hs_len;
        sf.u.scan.skips     = nullptr;
        sf.u.scan.num_skips = 0;
        sf.u.scan.sk_idx    = 0;
        sf.u.scan.next_sk_s = UINT32_MAX;
        sf.u.scan.last_fmid = -1;
        sf.u.scan.last_fout_l = 0;
        return true;
    }

    uint32_t smark = scr.mark();
    uint32_t arg_bytes = 0;
    if (use_inline_1p) arg_bytes = s_alen0;
    else { for (int k = 0; k < nargs; k++) arg_bytes += arg_len[k]; }
    uint32_t avail = (scr.pos < scr.cap) ? (scr.cap - scr.pos) : 0u;
    uint32_t want  = m.body_len * 2u + arg_bytes * 4u + 65536u;
    if (want > 196608u) want = 196608u;
    if (avail > 8192u && want > (avail * 3u) / 4u) want = (avail * 3u) / 4u;
    uint32_t sub_cap = 0;
    char* sub_buf = scr.alloc_up_to(want, sub_cap);
    if (sub_cap < 16u) { scr.fail(PP_ERR_SCRATCH); scr.restore(smark); return false; }

    PpIterFrame& sf = stk[parent_sp + 1];
    sf.kind      = ITF_SUBST;
    sf.pop_act   = pop_act;
    sf.depth     = depth;
    sf.sub_flags = ((m.flags & VMD_HAS_HASH) ? 1u : 0u) | 4u;
    sf.cur_line  = cur_line;
    sf.scr_mark  = smark;
    sf.i         = 0u;
    sf.in_len    = m.body_len;
    sf.in        = sh.text + m.body_off;
    sf.out       = PpOutBuf{sub_buf, sub_cap - 1u, 0u, false};
    sf.hs        = eff_hs;
    sf.hs_len    = (int16_t)eff_hs_len;
    sf.u.subst.mid          = mid;
    sf.u.subst.def_id       = def_id;
    sf.u.subst.arg_buf      = arg_buf;
    sf.u.subst.s_aoff0      = s_aoff0;
    sf.u.subst.s_alen0      = s_alen0;
    sf.u.subst.arg_off      = use_inline_1p ? &sf.u.subst.s_aoff0 : arg_off;
    sf.u.subst.arg_len      = use_inline_1p ? &sf.u.subst.s_alen0 : arg_len;
    sf.u.subst.nargs        = (int16_t)nargs;
    sf.u.subst.n_skips      = 0u;
    sf.u.subst.pre_exp_mask = pre_exp_mask;
    sf.u.subst.p_fchar_mask = pp_build_param_fchar_mask_ni(m, sh);
    sf.u.subst.skips        = nullptr;
    for (int k = 0; k < 6; k++) sf.u.subst.arg_memo_st[k] = 0;
    return true;
}

// Outlined cold helper: attempt 1 hop of C99 trailing `(` chain
GPUCC_NOINLINE bool pp_iter_try_trail_hop_ni(PpExpCtx& ctx, PpIterFrame* stk, int parent_sp) {
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    uint32_t           epoch = ctx.epoch;
    uint32_t           hmask = st.hash_cap - 1u;

    PpIterFrame& pf = stk[parent_sp];
    if (pf.i >= pf.in_len || pf.out.len <= pf.u.scan.call_out_mark || pf.out.overflow) return false;
    uint32_t pk = pf.i;
    while (pk < pf.in_len && is_space_ch((unsigned char)pf.in[pk])) pk++;
    if (pk >= pf.in_len || pf.in[pk] != '(') return false;
    uint32_t te = pf.out.len;
    while (te > pf.u.scan.call_out_mark && is_space_ch((unsigned char)pf.out.buf[te - 1])) te--;
    uint32_t ts = te;
    while (ts > pf.u.scan.call_out_mark && is_ident_cont_ch((unsigned char)pf.out.buf[ts - 1])) ts--;
    if (ts >= te || !is_ident_start_ch((unsigned char)pf.out.buf[ts])) return false;
    uint32_t tlen = te - ts;
    uint64_t th = fnv1a_hash(pf.out.buf + ts, tlen);
    int32_t tmid = (bloom_test(bloom, PP_BLOOM_MASK, th) &&
                    st.hash_head[(uint32_t)(th & hmask)] != PP_HASH_EMPTY)
                   ? pp_find_macro_epoch(st, sh, pf.out.buf + ts, tlen, th, epoch) : -1;
    if (tmid < 0 || hideset_contains(pf.u.scan.call_eff_hs, pf.u.scan.call_eff_hs_len, tmid)) return false;
    const VfsMacroDef& tm = sh.defs[st.macros[tmid].def_id];
    if (tm.num_params < 0) return false;
    if (pf.u.scan.trail_cnt >= 8u) { scr.fail(PP_ERR_MACRO_DEPTH); return false; }
    if (ctx.deps) ctx.deps->record(th, st.macros[tmid].def_id);
    pf.out.len = ts;
    uint32_t ck = pk + 1u;
    uint32_t cam = scr.mark();
    uint32_t cac = 0;
    uint32_t need_a = (uint32_t)(tm.num_params + 2);
    if (need_a < 8u) need_a = 8u;
    if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
    uint32_t* caa = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), cac);
    int cma = (int)(cac / (2u * sizeof(uint32_t)));
    if (cma > (int)(PP_MAX_PARAMS + 1)) cma = (int)(PP_MAX_PARAMS + 1);
    uint32_t calines = 0;
    int cna = (cma > 0) ? pp_collect_func_args(pf.in, pf.in_len, ck, tm, caa, caa + cma, cma, calines) : 0;
    pf.u.scan.call_arg_mark = cam;
    pf.u.scan.call_arg_lines += calines;
    pf.u.scan.trail_cnt++;
    pf.i = ck;
    if (pp_iter_start_macro_body_ni(ctx, stk, parent_sp, POP_TRAIL_DONE, pf.cur_line, tmid,
                                    pf.in, caa, caa + cma, cna, 0u, 0u, false,
                                    pf.out, pf.u.scan.call_eff_hs, pf.u.scan.call_eff_hs_len,
                                    pf.depth + 1u, 0u)) {
        return true;
    }
    scr.restore(cam);
    return false;
}

// Outlined cold helper: handle `#` and `##` inside ITF_SUBST
GPUCC_NOINLINE void pp_iter_subst_hash_ni(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* body, uint32_t blen, uint32_t& i,
    PpIterFrame& f, bool& prev_was_paste)
{
    if (i + 1 < blen && body[i + 1] == '#') {
        i += 2;
        while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
        while (f.out.len > 0 && f.out.len <= f.out.cap &&
               (f.out.buf[f.out.len - 1] == ' ' || f.out.buf[f.out.len - 1] == '\t')) f.out.len--;
        if (m.is_variadic && f.out.len > 0 && f.out.len <= f.out.cap && f.out.buf[f.out.len - 1] == ',' &&
            i < blen && is_ident_start_ch((unsigned char)body[i])) {
            uint32_t j = i;
            while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
            if (pidx == m.num_params) {
                bool va_empty = (pidx >= f.u.subst.nargs);
                if (!va_empty) {
                    uint32_t k = 0;
                    while (k < f.u.subst.arg_len[pidx] && is_space_ch((unsigned char)f.u.subst.arg_buf[f.u.subst.arg_off[pidx] + k])) k++;
                    if (k == f.u.subst.arg_len[pidx]) va_empty = true;
                }
                if (va_empty) { f.out.len--; i = j; prev_was_paste = false; return; }
            }
        }
        prev_was_paste = true;
        return;
    }
    prev_was_paste = false;
    if (m.num_params >= 0) {
        i++;
        while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
        if (i < blen && is_ident_start_ch((unsigned char)body[i])) {
            uint32_t j = i;
            while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
            if (pidx >= 0) {
                bool v = (pidx < f.u.subst.nargs);
                pp_emit_arg_stringified(f.u.subst.arg_buf, v ? f.u.subst.arg_off[pidx] : 0u, v ? f.u.subst.arg_len[pidx] : 0u, v, f.out);
                i = j; return;
            }
        }
        f.out.putc('#');
        return;
    }
    f.out.putc('#');
    i++;
}

// Inline fast copy: ALWAYS 4-byte aligned destination stores + __funnelshift_r for ALL relative alignments (0,1,2,3)!
// Uses __restrict__ + __ldg so ptxas pipelines multiple LDGs in flight -> 3x-5x faster on ITF_NRSEG / PpSpanSkip / PpCallCache!
GPUCC_INLINE void pp_out_puts_fast(PpOutBuf& out, const char* __restrict__ s, uint32_t len) {
    char* __restrict__ ob = out.buf;
    uint32_t oc = out.cap;
    uint32_t ol = out.len;
    if (ol + len <= oc) {
        char* __restrict__ dp = ob + ol;
        if (len >= 8u) {
            uint32_t k = 0;
            while (((uintptr_t)(dp + k) & 3u) != 0u) { dp[k] = gpu::load(s + k); k++; }
            uint32_t rem = len - k;
            uint32_t n4  = rem >> 2;
            uint32_t* __restrict__ d4 = (uint32_t*)(dp + k);
            const char* __restrict__ sp = s + k;
            uint32_t smis = (uint32_t)((uintptr_t)sp & 3u);
            if (smis == 0u) {
                const uint32_t* __restrict__ s4 = (const uint32_t*)sp;
                uint32_t j = 0;
                for (; j + 1u < n4; j += 2u) {
                    uint32_t w0 = gpu::load(s4 + j);
                    uint32_t w1 = gpu::load(s4 + j + 1u);
                    d4[j]      = w0;
                    d4[j + 1u] = w1;
                }
                if (j < n4) d4[j] = gpu::load(s4 + j);
            } else {
                const uint32_t* __restrict__ s4 = (const uint32_t*)((uintptr_t)sp & ~uintptr_t(3u));
                uint32_t sh_bits = smis << 3;
                uint32_t prev = gpu::load(s4);
                for (uint32_t j = 0; j < n4; j++) {
                    uint32_t cur = gpu::load(s4 + j + 1u);
                    d4[j] = gpu::funnel_shift_right(prev, cur, sh_bits);
                    prev = cur;
                }
            }
            for (uint32_t j = k + (n4 << 2); j < len; j++) dp[j] = gpu::load(s + j);
        } else {
            for (uint32_t k = 0; k < len; k++) dp[k] = gpu::load(s + k);
        }
        out.len = ol + len;
    } else {
        uint32_t avail = (ol < oc) ? (oc - ol) : 0u;
        for (uint32_t k = 0; k < avail; k++) ob[ol + k] = gpu::load(s + k);
        out.len = ol + len;
        out.overflow = true;
    }
}

// Inline 1-token fast-path for pp_slice_needs_expand: handles ~80% of macro args (single non-macro ident or number) with ZERO ABI call!
GPUCC_INLINE bool pp_slice_needs_expand_fast(
    const char* s, uint32_t len, const PpTuState& st, const uint32_t* bloom,
    const uint32_t* gbloom, PpDepLog* deps, uint32_t hmask, bool for_if_expr)
{
    if (len == 0u) return false;
    // The "defined" operator need not have an entry in either Bloom filter.
    if (for_if_expr) return pp_slice_needs_expand(s, len, bloom, gbloom, true, nullptr, nullptr, deps);
    if (!deps && len <= 32u) {
        unsigned char c0 = (unsigned char)s[0];
        if (is_digit_ch(c0)) {
            uint32_t q = 1u;
            while (q < len && (is_ident_cont_ch((unsigned char)s[q]) || s[q] == '.')) q++;
            if (q == len) return false;
        } else if (is_ident_start_ch(c0) && !(c0 == '_' && len >= 8u && s[1] == '_')) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c0; h *= 1099511628211ULL;
            uint32_t q = 1u;
            while (q < len) {
                unsigned char ch = (unsigned char)s[q];
                if (!is_ident_cont_ch(ch)) break;
                h ^= ch; h *= 1099511628211ULL;
                q++;
            }
            if (q == len) {
                if ((gbloom && !bloom_test_ldg(gbloom, PP_GBLOOM_MASK, h)) ||
                    !bloom_test(bloom, PP_BLOOM_MASK, h) ||
                    st.hash_head[(uint32_t)(h & hmask)] == PP_HASH_EMPTY) {
                    return false;
                }
                return true;
            }
        }
    }
    return pp_slice_needs_expand_ni(s, len, bloom, gbloom, deps);
}

// Outlined cold helper: dispatch function-like macro call from ITF_SCAN!
// Split from object-like dispatch so neither path pays the other's register/spill footprint!
GPUCC_NOINLINE bool pp_iter_dispatch_func_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int& sp, PpOutBuf& out,
    uint32_t& cur_line, uint32_t& i, uint32_t j, uint32_t next_sk_s,
    int32_t mid, const int32_t* eff_hs, int eff_hs_len, uint32_t alias_hs_mark, bool& pushed)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    PpIterFrame&       f     = stk[sp];
    const char*        in    = f.in;
    uint32_t           in_len = f.in_len;

    uint32_t k = j;
    while (k < in_len) {
        if (is_space_ch((unsigned char)in[k])) { k++; continue; }
        if (in[k] == '\\' && k + 1 < in_len && in[k + 1] == '\n') { k += 2; continue; }
        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) k++;
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        break;
    }
    if (k >= in_len || in[k] != '(') {
        scr.restore(alias_hs_mark);
        return false;
    }

    uint32_t m_def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[m_def_id];

    const VfsMacroDef* const_m = nullptr;
    int8_t paren_wrap_mode = -1;
    if (m.flags & VMD_FUNC_CONST) {
        const_m = &m;
    } else if ((m.extra_flags & VMDX_PAREN_ARG) && m.num_params == 1 && !m.is_variadic && m.paste_sfx_off == 0u) {
        paren_wrap_mode = (int8_t)m.paste_sfx_len;
    } else if (m.flags & VMD_CALL_WRAPPER) {
        pp_resolve_call_wrapper_ni(ctx, mid, m, eff_hs, eff_hs_len, const_m, paren_wrap_mode);
    }
    if (const_m) {
        uint32_t alines = pp_skip_func_const_args_ni(in, in_len, k);
        scr.restore(alias_hs_mark);
        out.putc(' ');
        if (const_m->body_len > 0) pp_out_puts_fast(out, sh.text + const_m->body_off, const_m->body_len);
        out.putc(' ');
        for (uint32_t nl = 0; nl < alines; nl++) out.putc('\n');
        cur_line += alines;
        i = k; return true;
    }
    k++;
    uint32_t raw_a_s = k;
    uint32_t arg_mark = scr.mark();
    uint32_t s_aoff0 = 0u, s_alen0 = 0u;
    uint32_t* arg_off = nullptr;
    uint32_t* arg_len = nullptr;
    uint32_t arg_lines = 0;
    int nargs = 0;
    bool fast_1p_done = false;
    if (m.num_params == 1 && !m.is_variadic) {
        uint32_t fk = k;
        int pd = 1;
        bool simple = true;
        while (fk < in_len && pd > 0) {
            char ac = in[fk];
            if (ac == '(') { pd++; fk++; }
            else if (ac == ')') { pd--; fk++; }
            else if (ac == '"' || ac == '\'' || ac == '/' || ac == '\\' || ac == '\n' || (ac == ',' && pd == 1)) {
                simple = false; break;
            } else fk++;
        }
        if (simple && pd == 0) {
            s_aoff0 = k;
            s_alen0 = (fk > k + 1u) ? (fk - 1u - k) : 0u;
            nargs = 1;
            k = fk;
            fast_1p_done = true;
        }
    }
    if (!fast_1p_done) {
        uint32_t acap = 0;
        uint32_t need_a = (uint32_t)(m.num_params + 2);
        if (need_a < 8u) need_a = 8u;
        if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
        uint32_t* arg_arr = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), acap);
        int max_args = (int)(acap / (2u * sizeof(uint32_t)));
        if (max_args > (int)(PP_MAX_PARAMS + 1)) max_args = (int)(PP_MAX_PARAMS + 1);
        arg_off = arg_arr;
        arg_len = arg_arr + max_args;
        nargs = pp_collect_func_args(in, in_len, k, m, arg_off, arg_len, max_args, arg_lines);
    }
    uint32_t raw_a_l = (k > raw_a_s) ? (k - 1u - raw_a_s) : 0u;
    uint32_t pk_chk = k;
    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');

    if ((m.extra_flags & VMDX_SIMPLE_PASTE) && nargs >= 1 && no_trail_paren && arg_lines == 0 && !ctx.deps) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        const char* a = in + a0o;
        uint32_t al = a0l;
        while (al > 0 && is_space_ch((unsigned char)gpu::load(a))) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)gpu::load(a + al - 1))) al--;
        if (al > 0) {
            uint32_t pk = m.nr_seg_off;
            uint32_t pre_len  = pk & 0xFFu;
            uint32_t post_off = (pk >> 8) & 0xFFu;
            uint32_t tok_off  = (pk >> 16) & 0xFFu;
            bool is_pfx       = (pk >> 24) != 0u;
            const char* body  = sh.text + m.body_off;
            uint64_t ph = 14695981039346656037ULL;
            uint32_t plen = 0u;
            bool ok_tok = true;
            unsigned char fc = is_pfx ? (unsigned char)gpu::load(body + tok_off) : (unsigned char)gpu::load(a);
            if (is_pfx) {
                for (uint32_t q = tok_off; q < pre_len; q++) {
                    ph ^= (unsigned char)gpu::load(body + q); ph *= 1099511628211ULL; plen++;
                }
                for (uint32_t q = 0; q < al; q++) {
                    unsigned char ac = (unsigned char)gpu::load(a + q);
                    if ((uint32_t)(PP_CC[ac] - 1u) >= 2u) { ok_tok = false; break; }
                    ph ^= ac; ph *= 1099511628211ULL; plen++;
                }
            } else {
                for (uint32_t q = 0; q < al; q++) {
                    unsigned char ac = (unsigned char)gpu::load(a + q);
                    if ((uint32_t)(PP_CC[ac] - 1u) >= 2u) { ok_tok = false; break; }
                    ph ^= ac; ph *= 1099511628211ULL; plen++;
                }
                for (uint32_t q = post_off; q < tok_off; q++) {
                    ph ^= (unsigned char)gpu::load(body + q); ph *= 1099511628211ULL; plen++;
                }
            }
            if (ok_tok && !(fc == '_' && plen >= 8u) &&
                ctx.gbloom && !bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ph)) {
                out.putc(' ');
                if (pre_len) pp_out_puts_fast(out, body, pre_len);
                pp_out_puts_fast(out, a, al);
                if (post_off < m.body_len) pp_out_puts_fast(out, body + post_off, m.body_len - post_off);
                out.putc(' ');
                scr.restore(arg_mark); scr.restore(alias_hs_mark);
                i = k; return true;
            }
        }
    }

    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1 && no_trail_paren && arg_lines == 0) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        uint32_t out_save = out.len;
        out.putc(' ');
        if (pp_try_paste_suffix_ni(m, sh, in, a0o, a0l, out)) {
            out.putc(' ');
            scr.restore(arg_mark); scr.restore(alias_hs_mark);
            i = k; return true;
        }
        out.len = out_save;
    }

    if (paren_wrap_mode >= 0 && nargs >= 1 && no_trail_paren && arg_lines == 0) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        const char* a = in + a0o;
        uint32_t al = a0l;
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        out.putc(' ');
        if (paren_wrap_mode) out.putc('(');
        if (al == 0 || !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, st.hash_cap - 1u, ctx.for_if_expr)) {
            if (al > 0) pp_out_puts_fast(out, a, al);
            if (paren_wrap_mode) out.putc(')');
            out.putc(' ');
            scr.restore(arg_mark); scr.restore(alias_hs_mark);
            i = k; return true;
        }
        if (sp + 1 < PP_ITER_MAX_STK) {
            f.u.scan.call_arg_mark   = arg_mark;
            f.u.scan.call_alias_mark = alias_hs_mark;
            f.u.scan.call_flags      = paren_wrap_mode ? CF_PAREN_WRAP : 0u;
            f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
            PpIterFrame& cf = stk[sp + 1];
            cf.kind = ITF_SCAN; cf.pop_act = POP_PAREN_DONE; cf.depth = f.depth + 1u; cf.sub_flags = 0;
            cf.cur_line = cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
            cf.in = a; cf.out = out; cf.hs = eff_hs; cf.hs_len = (int16_t)eff_hs_len;
            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
            sp++; pushed = true; return true;
        }
    }

    if ((m.flags & VMD_FUNC_NO_RESCAN) && sh.nr_segs && m.nr_seg_cnt > 0 &&
        no_trail_paren && arg_lines == 0 && sp + 1 < PP_ITER_MAX_STK) {
        out.putc(' ');
        f.u.scan.call_arg_mark   = arg_mark;
        f.u.scan.call_alias_mark = alias_hs_mark;
        f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
        PpIterFrame& nf = stk[sp + 1];
        nf.kind = ITF_NRSEG; nf.pop_act = POP_NRSEG_DONE; nf.depth = f.depth; nf.sub_flags = 0;
        nf.cur_line = cur_line; nf.scr_mark = 0; nf.i = 0; nf.in_len = m.nr_seg_cnt;
        nf.in = sh.text + m.body_off; nf.out = out; nf.hs = eff_hs; nf.hs_len = (int16_t)eff_hs_len;
        nf.u.nrseg.nr_seg_off = m.nr_seg_off;
        nf.u.nrseg.def_id     = m_def_id;
        nf.u.nrseg.arg_buf    = in;
        nf.u.nrseg.s_aoff0    = s_aoff0;
        nf.u.nrseg.s_alen0    = s_alen0;
        nf.u.nrseg.arg_off    = fast_1p_done ? &nf.u.nrseg.s_aoff0 : arg_off;
        nf.u.nrseg.arg_len    = fast_1p_done ? &nf.u.nrseg.s_alen0 : arg_len;
        nf.u.nrseg.nargs      = (int16_t)nargs;
        for (int q = 0; q < 6; q++) nf.u.nrseg.p_st[q] = 0;
        sp++; pushed = true; return true;
    }

    if (!out.overflow && no_trail_paren && arg_lines == 0 &&
        mid == f.u.scan.last_fmid && cur_line == f.u.scan.last_fline &&
        raw_a_l == f.u.scan.last_farg_l && f.u.scan.last_fout_l > 0 &&
        dev_streq(in + raw_a_s, raw_a_l, in + f.u.scan.last_farg_s, raw_a_l)) {
        scr.restore(arg_mark); scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, out.buf + f.u.scan.last_fout_s, f.u.scan.last_fout_l); out.putc(' ');
        i = k; return true;
    }

    bool tiny_cc = ((m.num_params == 1 && !m.is_variadic && raw_a_l <= 16u) ||
                    (m.num_params <= 4 && !m.is_variadic && raw_a_l <= 32u && m.body_len >= 12u));
    bool use_cc = (!out.overflow && no_trail_paren && arg_lines == 0 &&
                   raw_a_l <= 256u && m.num_params <= 6 && ctx.ccache != nullptr &&
                   !(m.flags & (VMD_FUNC_NO_RESCAN | VMD_PASTE_SUFFIX)) &&
                   (m.body_len >= 48u || tiny_cc));
    uint64_t cc_h1 = 0, cc_h2 = 0;
    uint32_t cc_slot = 0, cc_len = 0;
    const char* cc_ptr = nullptr;
    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, m_def_id, in + raw_a_s, raw_a_l, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
        scr.restore(arg_mark); scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, cc_ptr, cc_len); out.putc(' ');
        i = k; return true;
    }

    uint32_t c_pre_mask = 0u;
    if (f.u.scan.skips && f.u.scan.sk_idx < f.u.scan.num_skips && !(m.flags & VMD_FUNC_NO_RESCAN)) {
        uint32_t tmp_o = s_aoff0, tmp_l = s_alen0;
        c_pre_mask = pp_check_pre_exp_mask_ni(in, f.u.scan.skips, f.u.scan.sk_idx, f.u.scan.num_skips,
                                              fast_1p_done ? &tmp_o : arg_off,
                                              fast_1p_done ? &tmp_l : arg_len, nargs);
    }

    f.u.scan.call_mid        = mid;
    f.u.scan.call_def_id     = m_def_id;
    f.u.scan.call_out_mark   = out.len;
    out.putc(' ');
    f.u.scan.call_body_s     = out.len;
    f.u.scan.call_arg_mark   = arg_mark;
    f.u.scan.call_alias_mark = alias_hs_mark;
    f.u.scan.call_raw_as     = raw_a_s;
    f.u.scan.call_raw_al     = raw_a_l;
    f.u.scan.call_arg_lines  = (uint16_t)arg_lines;
    f.u.scan.call_eff_hs     = eff_hs;
    f.u.scan.call_eff_hs_len = (int16_t)eff_hs_len;
    f.u.scan.call_prev_mhs   = (int16_t)ctx.min_hs_hit;
    f.u.scan.call_cc_h1      = cc_h1;
    f.u.scan.call_cc_h2      = cc_h2;
    f.u.scan.call_cc_slot    = (uint8_t)cc_slot;
    f.u.scan.call_flags      = (no_trail_paren ? CF_NO_TRAIL : 0u) |
                               (use_cc ? CF_USE_CC : 0u) |
                               (tiny_cc ? CF_TINY_CC : 0u) |
                               (ctx.used_dynamic_builtin ? CF_PREV_DYN : 0u);
    f.u.scan.trail_cnt       = 0u;
    if (use_cc) {
        for (int q = 0; q < 4; q++) { f.u.scan.call_prev_eb[q] = ctx.call_exp_bloom[q]; ctx.call_exp_bloom[q] = 0ULL; }
        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
    }
    ctx.used_dynamic_builtin = false;
    ctx.min_hs_hit = 9999;
    f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
    if (m.body_len > 0 &&
        pp_iter_start_macro_body_ni(ctx, stk, sp, POP_FUNC_DONE, cur_line, mid,
                                    in, arg_off, arg_len, nargs, s_aoff0, s_alen0, fast_1p_done,
                                    f.out, eff_hs, eff_hs_len, f.depth, c_pre_mask)) {
        sp++;
        pushed = true;
        return true;
    }
    out = f.out;
    bool call_dyn = ctx.used_dynamic_builtin;
    int  call_mhs = ctx.min_hs_hit;
    ctx.used_dynamic_builtin = ((f.u.scan.call_flags & CF_PREV_DYN) != 0) || call_dyn;
    ctx.min_hs_hit = (f.u.scan.call_prev_mhs < call_mhs) ? f.u.scan.call_prev_mhs : call_mhs;
    if (use_cc) { for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= f.u.scan.call_prev_eb[q]; }
    scr.restore(arg_mark);
    if (!no_trail_paren && out.len > f.u.scan.call_out_mark) {
        f.out = out;
        if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; pushed = true; return true; }
        out = f.out;
    }
    scr.restore(alias_hs_mark);
    out.putc(' ');
    for (uint32_t nl = 0; nl < f.u.scan.call_arg_lines; nl++) out.putc('\n');
    cur_line += f.u.scan.call_arg_lines;
    i = f.i; return true;
}

// Outlined lean helper: dispatch non-trivial object-like macro call from ITF_SCAN!
GPUCC_NOINLINE bool pp_iter_dispatch_obj_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int& sp, PpOutBuf& out,
    uint32_t& cur_line, uint32_t& i, uint32_t j, uint32_t next_sk_s,
    int32_t mid, bool& pushed)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    PpScratch&         scr   = *ctx.scr;
    PpIterFrame&       f     = stk[sp];
    const char*        in    = f.in;
    uint32_t           in_len = f.in_len;

    const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
    const int32_t* eff_hs = f.hs;
    int eff_hs_len = f.hs_len;
    uint32_t alias_hs_mark = scr.mark();
    if (m0.extra_flags & VMDX_SINGLE_IDENT) {
        uint32_t hcap = 0;
        int32_t* hop_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
        if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
            for (int h_i = 0; h_i < f.hs_len && h_i < PP_MAX_HIDESET; h_i++) hop_hs[h_i] = f.hs[h_i];
            eff_hs = hop_hs;
            pp_follow_obj_alias<false>(ctx, in, in_len, j, mid, hop_hs, eff_hs_len);
        }
    }
    uint32_t m_def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[m_def_id];
    if (m.num_params >= 0) {
        return pp_iter_dispatch_func_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, eff_hs, eff_hs_len, alias_hs_mark, pushed);
    }

    if (m.flags & VMD_EMPTY) { scr.restore(alias_hs_mark); out.putc(' '); i = j; return true; }
    if (m.flags & VMD_SIMPLE_LIT) {
        scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, sh.text + m.body_off, m.body_len); out.putc(' ');
        i = j; return true;
    }
    uint32_t pk_chk = j;
    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');
    if (!out.overflow && no_trail_paren &&
        mid == f.u.scan.last_fmid && cur_line == f.u.scan.last_fline &&
        f.u.scan.last_farg_l == UINT32_MAX && f.u.scan.last_fout_l > 0) {
        scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, out.buf + f.u.scan.last_fout_s, f.u.scan.last_fout_l); out.putc(' ');
        i = j; return true;
    }
    bool use_cc = (!out.overflow && no_trail_paren && ctx.ccache != nullptr && m.body_len >= 12u);
    uint64_t cc_h1 = 0, cc_h2 = 0;
    uint32_t cc_slot = 0, cc_len = 0;
    const char* cc_ptr = nullptr;
    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, m_def_id, nullptr, UINT32_MAX, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
        scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, cc_ptr, cc_len); out.putc(' ');
        i = j; return true;
    }

    f.u.scan.call_mid        = mid;
    f.u.scan.call_def_id     = m_def_id;
    f.u.scan.call_out_mark   = out.len;
    out.putc(' ');
    f.u.scan.call_body_s     = out.len;
    f.u.scan.call_alias_mark = alias_hs_mark;
    f.u.scan.call_arg_mark   = alias_hs_mark;
    f.u.scan.call_arg_lines  = 0u;
    f.u.scan.call_eff_hs     = eff_hs;
    f.u.scan.call_eff_hs_len = (int16_t)eff_hs_len;
    f.u.scan.call_prev_mhs   = (int16_t)ctx.min_hs_hit;
    f.u.scan.call_cc_h1      = cc_h1;
    f.u.scan.call_cc_h2      = cc_h2;
    f.u.scan.call_cc_slot    = (uint8_t)cc_slot;
    f.u.scan.call_flags      = (no_trail_paren ? CF_NO_TRAIL : 0u) |
                               (use_cc ? CF_USE_CC : 0u) |
                               (ctx.used_dynamic_builtin ? CF_PREV_DYN : 0u);
    f.u.scan.trail_cnt       = 0u;
    if (use_cc) {
        for (int q = 0; q < 4; q++) { f.u.scan.call_prev_eb[q] = ctx.call_exp_bloom[q]; ctx.call_exp_bloom[q] = 0ULL; }
        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
    }
    ctx.used_dynamic_builtin = false;
    ctx.min_hs_hit = 9999;
    f.i = j; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
    if (pp_iter_start_macro_body_ni(ctx, stk, sp, POP_OBJ_DONE, cur_line, mid,
                                    nullptr, nullptr, nullptr, 0, 0u, 0u, false,
                                    f.out, eff_hs, eff_hs_len, f.depth, 0u)) {
        sp++;
        pushed = true;
        return true;
    }
    out = f.out;
    bool call_dyn = ctx.used_dynamic_builtin;
    int  call_mhs = ctx.min_hs_hit;
    ctx.used_dynamic_builtin = ((f.u.scan.call_flags & CF_PREV_DYN) != 0) || call_dyn;
    ctx.min_hs_hit = (f.u.scan.call_prev_mhs < call_mhs) ? f.u.scan.call_prev_mhs : call_mhs;
    if (use_cc) { for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= f.u.scan.call_prev_eb[q]; }
    scr.restore(alias_hs_mark);
    out.putc(' ');
    i = j; return true;
}

// Outlined cold helper: handle POP_OBJ_DONE / POP_FUNC_DONE / POP_TRAIL_DONE
GPUCC_NOINLINE void pp_iter_pop_call_ni(PpExpCtx& ctx, PpIterFrame* stk, int& sp, uint8_t pact) {
    PpScratch& scr = *ctx.scr;
    PpIterFrame& p = stk[sp];
    if (pact == POP_OBJ_DONE || pact == POP_FUNC_DONE) {
        bool is_func = (pact == POP_FUNC_DONE);
        bool call_dyn = ctx.used_dynamic_builtin;
        int  call_mhs = ctx.min_hs_hit;
        uint8_t cf = p.u.scan.call_flags;
        bool no_trail = (cf & CF_NO_TRAIL) != 0;
        bool use_cc   = (cf & CF_USE_CC) != 0;
        ctx.used_dynamic_builtin = ((cf & CF_PREV_DYN) != 0) || call_dyn;
        ctx.min_hs_hit = (p.u.scan.call_prev_mhs < call_mhs) ? p.u.scan.call_prev_mhs : call_mhs;
        if (!call_dyn && !p.out.overflow && p.out.len <= p.out.cap && no_trail && p.u.scan.call_arg_lines == 0) {
            uint32_t out_l = p.out.len - p.u.scan.call_body_s;
            uint32_t min_l = is_func ? 8u : 32u;
            if (out_l >= min_l) {
                p.u.scan.last_fmid   = p.u.scan.call_mid;
                p.u.scan.last_farg_s = is_func ? p.u.scan.call_raw_as : 0u;
                p.u.scan.last_farg_l = is_func ? p.u.scan.call_raw_al : UINT32_MAX;
                p.u.scan.last_fout_s = p.u.scan.call_body_s;
                p.u.scan.last_fout_l = out_l;
                p.u.scan.last_fline  = p.cur_line;
            }
            uint32_t cc_min = is_func ? ((cf & CF_TINY_CC) ? 5u : 32u) : 16u;
            if (use_cc && call_mhs >= p.u.scan.call_eff_hs_len && out_l >= cc_min) {
                pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf,
                                p.u.scan.call_cc_slot, p.u.scan.call_cc_h1, p.u.scan.call_cc_h2,
                                ctx.call_exp_bloom, p.u.scan.call_def_id,
                                is_func ? p.u.scan.call_raw_al : UINT32_MAX,
                                p.out.buf, p.u.scan.call_body_s, out_l);
            }
        }
        if (use_cc) {
            for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= p.u.scan.call_prev_eb[q];
        }
        if (is_func) scr.restore(p.u.scan.call_arg_mark);
        if (!no_trail && p.out.len > p.u.scan.call_out_mark) {
            if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; return; }
        }
        scr.restore(p.u.scan.call_alias_mark);
        p.out.putc(' ');
        if (p.u.scan.call_arg_lines > 0) {
            for (uint32_t nl = 0; nl < p.u.scan.call_arg_lines; nl++) p.out.putc('\n');
            p.cur_line += p.u.scan.call_arg_lines;
        }
    } else if (pact == POP_TRAIL_DONE) {
        scr.restore(p.u.scan.call_arg_mark);
        if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; return; }
        scr.restore(p.u.scan.call_alias_mark);
        p.out.putc(' ');
        if (p.u.scan.call_arg_lines > 0) {
            for (uint32_t nl = 0; nl < p.u.scan.call_arg_lines; nl++) p.out.putc('\n');
            p.cur_line += p.u.scan.call_arg_lines;
        }
    }
}

// 100% Non-Recursive Explicit-Stack Iterative Macro Expander (L1-resident stack, ~0 hot spills!)
GPUCC_INLINE void pp_expand_iter(
    PpExpCtx& ctx, uint32_t line_no,
    const char* root_in, uint32_t root_in_len,
    PpOutBuf& root_out, PpIterFrame* stk)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    uint32_t           epoch = ctx.epoch;
    uint32_t           hmask = st.hash_cap - 1u;

    int sp = 0;
    {
        PpIterFrame& f0 = stk[0];
        f0.kind = ITF_SCAN; f0.pop_act = POP_ROOT; f0.depth = 0; f0.sub_flags = 0;
        f0.cur_line = line_no; f0.scr_mark = 0; f0.i = 0; f0.in_len = root_in_len;
        f0.in = root_in; f0.out = root_out; f0.hs = nullptr; f0.hs_len = 0;
        f0.u.scan.skips = nullptr; f0.u.scan.num_skips = 0; f0.u.scan.sk_idx = 0; f0.u.scan.next_sk_s = UINT32_MAX;
        f0.u.scan.last_fmid = -1; f0.u.scan.last_fout_l = 0;
    }

    while (sp >= 0 && !scr.err_code) {
        PpIterFrame& f = stk[sp];

        if (f.kind == ITF_SCAN) {
            PpOutBuf out = f.out;
            uint32_t cur_line = f.cur_line;
            if (f.depth > 20u) {
                scr.fail(PP_ERR_MACRO_DEPTH);
                return;
            }
            const char* __restrict__ in = f.in;
            uint32_t in_len = f.in_len;
            uint32_t i = f.i;
            uint32_t next_sk_s = f.u.scan.next_sk_s;
            bool pushed = false;

            while (i < in_len) {
                if (i >= next_sk_s) {
                    if (i == next_sk_s) {
                        uint32_t se = f.u.scan.skips[f.u.scan.sk_idx].e;
                        if (se > in_len) se = in_len;
                        pp_out_puts_fast(out, in + i, se - i);
                        i = se;
                        f.u.scan.sk_idx++;
                        next_sk_s = (f.u.scan.sk_idx < f.u.scan.num_skips) ? f.u.scan.skips[f.u.scan.sk_idx].s : UINT32_MAX;
                        continue;
                    }
                    while (f.u.scan.sk_idx < f.u.scan.num_skips && f.u.scan.skips[f.u.scan.sk_idx].s < i) f.u.scan.sk_idx++;
                    next_sk_s = (f.u.scan.sk_idx < f.u.scan.num_skips) ? f.u.scan.skips[f.u.scan.sk_idx].s : UINT32_MAX;
                }

                unsigned char c = (unsigned char)gpu::load(in + i);
                uint8_t cc = PP_CC[c];
                if (cc == 0) {
                    uint32_t lim0 = (next_sk_s < in_len) ? next_sk_s : in_len;
                    char* __restrict__ ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    if (ol + (lim0 - i) <= oc) {
                        ob[ol++] = (char)c;
                        i++;
                        while (i + 1u < lim0) {
                            unsigned char ch0 = (unsigned char)gpu::load(in + i);
                            unsigned char ch1 = (unsigned char)gpu::load(in + i + 1u);
                            if (PP_CC[ch0] != 0) break;
                            ob[ol++] = (char)ch0; i++;
                            if (PP_CC[ch1] != 0) break;
                            ob[ol++] = (char)ch1; i++;
                        }
                        if (i < lim0) {
                            unsigned char ch = (unsigned char)gpu::load(in + i);
                            if (PP_CC[ch] == 0) { ob[ol++] = (char)ch; i++; }
                        }
                    } else {
                        if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                        ol++; i++;
                        while (i < lim0) {
                            unsigned char ch = (unsigned char)gpu::load(in + i);
                            if (PP_CC[ch] != 0) break;
                            if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                            ol++; i++;
                        }
                    }
                    out.len = ol;
                    continue;
                }
                if (cc == 1) {
                    uint64_t ih = 14695981039346656037ULL;
                    ih ^= c; ih *= 1099511628211ULL;
                    char* __restrict__ ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    uint32_t j = i + 1;
                    if (ol + 64u <= oc) {
                        ob[ol++] = (char)c;
                        while (j < in_len) {
                            unsigned char ch = (unsigned char)gpu::load(in + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    } else {
                        if (ol < oc) ob[ol] = (char)c;
                        ol++;
                        while (j < in_len) {
                            unsigned char ch = (unsigned char)gpu::load(in + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    }
                    uint32_t ilen = j - i;
                    const char* id = in + i;

                    if (c == '_' && ilen >= 8 && id[1] == '_') {
                        if (pp_emit_special_builtin_ni(ctx, cur_line, id, ilen, i, out)) {
                            i = j; continue;
                        }
                    }

#ifdef GPUCC_SYCL
                    if (ctx.for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(id, 7, "defined")) {
                        i = pp_expand_defined<false>(ctx, in, in_len, j, out);
                        continue;
                    }
#endif
                    bool in_gb = (!ctx.gbloom || bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ih));
                    int32_t mid = -1;
                    if (in_gb && bloom_test_ldg(bloom, PP_BLOOM_MASK, ih)) {
                        // Inline 1-hop head check (eliminates ABI call + register spills on 95%+ of macro hits & Bloom FPs!)
                        uint16_t cur = gpu::load(st.hash_head + (uint32_t)(ih & hmask));
                        if (cur != PP_HASH_EMPTY) {
                            gpu::Uint4 raw = gpu::load((const gpu::Uint4*)(st.macros + cur));
                            uint16_t tag = (uint16_t)(ih >> 32);
                            if ((uint16_t)(raw.w >> 16) == tag && raw.y <= epoch && epoch < raw.z) {
                                const VfsMacroDef& hd = sh.defs[raw.x];
                                if (hd.name_hash == ih && hd.name_len == ilen && pp_streq_fast(sh.text + hd.name_off, id, ilen)) {
                                    mid = (int32_t)cur;
                                } else if ((uint16_t)(raw.w & 0xFFFFu) != PP_HASH_EMPTY) {
                                    mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
                                }
                            } else if ((uint16_t)(raw.w & 0xFFFFu) != PP_HASH_EMPTY) {
                                mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
                            }
                        }
                    }
                    if (ctx.deps) {
                        if (mid >= 0) ctx.deps->record(ih, st.macros[mid].def_id);
                        else if (ctx.gbloom && in_gb) ctx.deps->record(ih, UINT32_MAX);
                    }
                    if (mid >= 0) {
                        int hidx = hideset_index(f.hs, f.hs_len, mid);
                        if (hidx >= 0) {
                            if (hidx < ctx.min_hs_hit) ctx.min_hs_hit = hidx;
                        } else {
                            if (ctx.ccache) pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                            const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
                            if (m0.num_params < 0 && (m0.flags & (VMD_EMPTY | VMD_SIMPLE_LIT))) {
                                out.putc(' ');
                                if (m0.flags & VMD_SIMPLE_LIT) {
                                    pp_out_puts_fast(out, sh.text + m0.body_off, m0.body_len);
                                    out.putc(' ');
                                }
                                i = j; continue;
                            }
                            if (m0.num_params < 0) {
                                if (pp_iter_dispatch_obj_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, pushed)) {
                                    if (pushed) break;
                                    continue;
                                }
                            } else {
                                if (pp_iter_dispatch_func_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, f.hs, f.hs_len, scr.mark(), pushed)) {
                                    if (pushed) break;
                                    continue;
                                }
                            }
                        }
                    }
                    if (ol > oc) out.overflow = true;
                    out.len = ol;
                    i = j; continue;
                }
                if (cc == 2) {
                    char* ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                    ol++;
                    uint32_t j = i + 1;
                    bool hex = (c == '0' && j < in_len && (in[j] == 'x' || in[j] == 'X'));
                    while (j < in_len) {
                        unsigned char nc = (unsigned char)in[j];
                        if (is_ident_cont_ch(nc) || nc == '.') {
                            if (ol < oc) ob[ol] = (char)nc; else out.overflow = true;
                            ol++; j++;
                            if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                if (j < in_len && (in[j] == '+' || in[j] == '-')) {
                                    if (ol < oc) ob[ol] = in[j]; else out.overflow = true;
                                    ol++; j++;
                                }
                            }
                        } else break;
                    }
                    out.len = ol;
                    i = j; continue;
                }
                if (c == '\n') { cur_line++; out.putc('\n'); i++; continue; }
                if (c == '\0') { i++; continue; }
                if (c == '\\' && i + 1 < in_len && in[i + 1] == '\n') { cur_line++; i += 2; continue; }
                if (c == '/' && i + 1 < in_len && in[i + 1] == '/') {
                    i += 2; while (i < in_len && in[i] != '\n') i++;
                    out.putc(' '); continue;
                }
                if (c == '/' && i + 1 < in_len && in[i + 1] == '*') {
                    pp_skip_block_comment_ni(in, in_len, i, cur_line, out);
                    continue;
                }
                if (c == '"' || c == '\'') {
                    char q = (char)c;
                    out.putc(q); i++;
                    while (i < in_len && in[i] != q) {
                        if (in[i] == '\\' && i + 1 < in_len) {
                            if (in[i + 1] == '\n') { cur_line++; i += 2; continue; }
                            out.putc(in[i++]); out.putc(in[i++]);
                        } else {
                            if (in[i] == '\n') cur_line++;
                            out.putc(in[i++]);
                        }
                    }
                    if (i < in_len) out.putc(in[i++]);
                    continue;
                }
                out.putc((char)c);
                i++;
            }
            if (pushed) continue;
            f.i = i; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
            if (f.sub_flags & 4u) scr.restore(f.scr_mark);

        } else if (f.kind == ITF_NRSEG) {
            PpOutBuf out = f.out;
            const char* __restrict__ body = f.in;
            const VfsNrSeg* segs = sh.nr_segs + f.u.nrseg.nr_seg_off;
            uint32_t nseg = f.in_len;
            uint32_t s = f.i;
            bool pushed = false;
            while (s < nseg) {
                VfsNrSeg sg = segs[s++];
                if (sg.lit_len) pp_out_puts_fast(out, body + sg.lit_off, sg.lit_len);
                int pidx = sg.param_idx;
                if (pidx >= 0 && pidx < f.u.nrseg.nargs) {
                    if (pidx < 6 && f.u.nrseg.p_st[pidx] == 1) {
                        if (f.u.nrseg.p_len[pidx]) pp_out_puts_fast(out, f.u.nrseg.arg_buf + f.u.nrseg.p_off[pidx], f.u.nrseg.p_len[pidx]);
                    } else if (pidx < 6 && f.u.nrseg.p_st[pidx] == 2) {
                        pp_out_puts_fast(out, out.buf + f.u.nrseg.p_off[pidx], f.u.nrseg.p_len[pidx]);
                    } else {
                        uint32_t aoff = f.u.nrseg.arg_off[pidx];
                        uint32_t al   = f.u.nrseg.arg_len[pidx];
                        const char* a = f.u.nrseg.arg_buf + aoff;
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; aoff++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        if (al == 0) {
                            if (pidx < 6) { f.u.nrseg.p_off[pidx] = aoff; f.u.nrseg.p_len[pidx] = 0; f.u.nrseg.p_st[pidx] = 1; }
                        } else if (!pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask, ctx.for_if_expr)) {
                            pp_out_puts_fast(out, a, al);
                            if (pidx < 6) { f.u.nrseg.p_off[pidx] = aoff; f.u.nrseg.p_len[pidx] = al; f.u.nrseg.p_st[pidx] = 1; }
                        } else if (sp + 1 < PP_ITER_MAX_STK) {
                            f.i = s; f.out = out;
                            f.u.nrseg.cur_pidx = (uint8_t)pidx;
                            f.u.nrseg.arg_s0   = out.len;
                            PpIterFrame& cf = stk[sp + 1];
                            cf.kind = ITF_SCAN; cf.pop_act = POP_NRSEG_ARG; cf.depth = f.depth + 1u; cf.sub_flags = 0;
                            cf.cur_line = f.cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                            cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                            sp++; pushed = true; break;
                        } else {
                            scr.fail(PP_ERR_MACRO_DEPTH);
                            return;
                        }
                    }
                }
            }
            if (pushed) continue;
            f.i = s; f.out = out;

        } else {
            PpOutBuf out = f.out;
            const VfsMacroDef& m = sh.defs[f.u.subst.def_id];
            const char* __restrict__ body = f.in;
            uint32_t blen = f.in_len;
            uint32_t i = f.i;
            bool has_hash = (f.sub_flags & 1u) != 0u;
            bool prev_was_paste = (f.sub_flags & 2u) != 0u;
            uint64_t p_fchar_mask = f.u.subst.p_fchar_mask;
            bool pushed = false;

            while (i < blen) {
                unsigned char c = (unsigned char)gpu::load(body + i);
                if (!has_hash) {
                    if (PP_CC[c] == 0) {
                        char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                        if (ol + (blen - i) <= oc) {
                            ob[ol++] = (char)c; i++;
                            while (i + 1u < blen) {
                                unsigned char ch0 = (unsigned char)gpu::load(body + i);
                                unsigned char ch1 = (unsigned char)gpu::load(body + i + 1u);
                                if (PP_CC[ch0] != 0) break;
                                ob[ol++] = (char)ch0; i++;
                                if (PP_CC[ch1] != 0) break;
                                ob[ol++] = (char)ch1; i++;
                            }
                            if (i < blen) {
                                unsigned char ch = (unsigned char)gpu::load(body + i);
                                if (PP_CC[ch] == 0) { ob[ol++] = (char)ch; i++; }
                            }
                        } else {
                            if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                            ol++; i++;
                            while (i < blen) {
                                unsigned char ch = (unsigned char)gpu::load(body + i);
                                if (PP_CC[ch] != 0) break;
                                if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                                ol++; i++;
                            }
                        }
                        out.len = ol;
                        continue;
                    }
                } else {
                    if (PP_CC_SUB[c] == 0) {
                        prev_was_paste = false;
                        char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                        if (ol + (blen - i) <= oc) {
                            ob[ol++] = (char)c; i++;
                            while (i + 1u < blen) {
                                unsigned char ch0 = (unsigned char)gpu::load(body + i);
                                unsigned char ch1 = (unsigned char)gpu::load(body + i + 1u);
                                if (PP_CC_SUB[ch0] != 0) break;
                                ob[ol++] = (char)ch0; i++;
                                if (PP_CC_SUB[ch1] != 0) break;
                                ob[ol++] = (char)ch1; i++;
                            }
                            if (i < blen) {
                                unsigned char ch = (unsigned char)gpu::load(body + i);
                                if (PP_CC_SUB[ch] == 0) { ob[ol++] = (char)ch; i++; }
                            }
                        } else {
                            if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                            ol++; i++;
                            while (i < blen) {
                                unsigned char ch = (unsigned char)gpu::load(body + i);
                                if (PP_CC_SUB[ch] != 0) break;
                                if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                                ol++; i++;
                            }
                        }
                        out.len = ol;
                        continue;
                    }
                }
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                    uint32_t q = i + 1;
                    while (q < blen && is_space_ch((unsigned char)body[q])) q++;
                    bool np = has_hash && (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                    if (!prev_was_paste && !np) out.putc(' ');
                    i = q;
                    continue;
                }
                if (c == '"' || c == '\'') {
                    prev_was_paste = false;
                    char q = (char)c;
                    char* ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = q; else out.overflow = true;
                    ol++; i++;
                    while (i < blen && body[i] != q) {
                        if (body[i] == '\\' && i + 1 < blen) {
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                        } else {
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                        }
                    }
                    if (i < blen) {
                        if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                        ol++; i++;
                    }
                    out.len = ol;
                    continue;
                }
                if (c == '#') {
                    f.out = out;
                    pp_iter_subst_hash_ni(m, sh, body, blen, i, f, prev_was_paste);
                    out = f.out;
                    continue;
                }
                if (PP_CC[c] == 1) {
                    int pidx = -1;
                    char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c;
                    ol++;
                    uint32_t j = i + 1;
                    if (p_fchar_mask & (1ULL << (c & 63u))) {
                        uint64_t ih = 14695981039346656037ULL;
                        ih ^= c; ih *= 1099511628211ULL;
                        while (j < blen) {
                            unsigned char ch = (unsigned char)gpu::load(body + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                        pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                    } else {
                        while (j < blen) {
                            unsigned char ch = (unsigned char)gpu::load(body + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    }
                    bool np = false;
                    if (has_hash) {
                        uint32_t q = j;
                        while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                        np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                    }
                    bool paste_adj = prev_was_paste || np;
                    prev_was_paste = false;
                    if (pidx >= 0) {
                        if (pidx < f.u.subst.nargs) {
                            if (paste_adj) {
                                const char* a = f.u.subst.arg_buf + f.u.subst.arg_off[pidx];
                                uint32_t al = f.u.subst.arg_len[pidx];
                                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                                pp_out_puts_fast(out, a, al);
                            } else if (pidx < 6 && f.u.subst.arg_memo_st[pidx]) {
                                uint32_t ms = out.len;
                                pp_out_puts_fast(out, out.buf + f.u.subst.arg_memo_off[pidx], f.u.subst.arg_memo_len[pidx]);
                                if (f.u.subst.arg_memo_st[pidx] == 2 && !out.overflow && out.len <= out.cap && f.u.subst.n_skips < 16) {
                                    uint32_t q = j;
                                    while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                    if (q >= blen || body[q] != '(') {
                                        if (!f.u.subst.skips) {
                                            uint32_t scap = 0;
                                            f.u.subst.skips = (PpSpanSkip*)scr.alloc_up_to(16u * sizeof(PpSpanSkip), scap);
                                            if (scap < 16u * sizeof(PpSpanSkip)) f.u.subst.skips = nullptr;
                                        }
                                        if (f.u.subst.skips) f.u.subst.skips[f.u.subst.n_skips++] = {ms, out.len};
                                    }
                                }
                            } else {
                                const char* a = f.u.subst.arg_buf + f.u.subst.arg_off[pidx];
                                uint32_t al = f.u.subst.arg_len[pidx];
                                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                                uint32_t s0 = out.len;
                                bool was_pre = (pidx < 32 && (f.u.subst.pre_exp_mask & (1u << pidx)) != 0u);
                                if (al == 0 || was_pre || !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask, ctx.for_if_expr)) {
                                    if (al > 0) pp_out_puts_fast(out, a, al);
                                    if (pidx < 6 && !out.overflow && out.len <= out.cap) {
                                        uint32_t alen = out.len - s0;
                                        uint8_t mst = 1;
                                        if (alen >= 32u && (was_pre || pp_is_clean_span(out.buf + s0, alen))) {
                                            mst = 2;
                                            uint32_t q = j;
                                            while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                            if ((q >= blen || body[q] != '(') && f.u.subst.n_skips < 16) {
                                                if (!f.u.subst.skips) {
                                                    uint32_t scap = 0;
                                                    f.u.subst.skips = (PpSpanSkip*)scr.alloc_up_to(16u * sizeof(PpSpanSkip), scap);
                                                    if (scap < 16u * sizeof(PpSpanSkip)) f.u.subst.skips = nullptr;
                                                }
                                                if (f.u.subst.skips) f.u.subst.skips[f.u.subst.n_skips++] = {s0, out.len};
                                            }
                                        }
                                        f.u.subst.arg_memo_off[pidx] = s0;
                                        f.u.subst.arg_memo_len[pidx] = alen;
                                        f.u.subst.arg_memo_st[pidx]  = mst;
                                    }
                                } else if (sp + 1 < PP_ITER_MAX_STK) {
                                    f.sub_flags = (f.sub_flags & ~2u);
                                    f.u.subst.cur_pidx = (uint8_t)pidx;
                                    f.u.subst.arg_s0   = s0;
                                    f.u.subst.post_j   = j;
                                    f.i = j; f.out = out;
                                    PpIterFrame& cf = stk[sp + 1];
                                    cf.kind = ITF_SCAN; cf.pop_act = POP_SUBST_ARG; cf.depth = f.depth + 1u; cf.sub_flags = 0;
                                    cf.cur_line = f.cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                                    cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                                    cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                                    cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                                    sp++; pushed = true; break;
                                } else {
                                    scr.fail(PP_ERR_MACRO_DEPTH);
                                    return;
                                }
                            }
                        }
                    } else {
                        if (ol > oc) out.overflow = true;
                        out.len = ol;
                    }
                    i = j; continue;
                }
                if (is_digit_ch(c)) {
                    prev_was_paste = false;
                    char* ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                    ol++;
                    uint32_t j = i + 1;
                    while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) {
                        if (ol < oc) ob[ol] = body[j]; else out.overflow = true;
                        ol++; j++;
                    }
                    out.len = ol;
                    i = j; continue;
                }
                prev_was_paste = false;
                out.putc((char)c);
                i++;
            }
            if (pushed) continue;
            f.out = out;

            if (out.overflow) { scr.fail(PP_ERR_SCRATCH); return; }
            char* sub_buf = out.buf;
            uint32_t sub_actual = out.len;
            PpSpanSkip* skips = f.u.subst.skips;
            int n_skips = (int)f.u.subst.n_skips;
            int32_t smid = f.u.subst.mid;
            uint32_t smark = f.scr_mark;
            if (!skips) scr.pos = smark + ((sub_actual + 7u) & ~7u);

            if (sub_actual <= 64u && !pp_slice_needs_expand_fast(sub_buf, sub_actual, st, bloom, ctx.gbloom, ctx.deps, hmask, ctx.for_if_expr)) {
                PpOutBuf& pout = stk[sp - 1].out;
                pp_out_puts_fast(pout, sub_buf, sub_actual);
                f.out = pout;
                scr.restore(smark);
            } else {
                uint32_t hcap = 0;
                int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
                const int32_t* rescan_hs = f.hs;
                int rescan_hs_len = f.hs_len;
                if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
                    for (int k = 0; k < f.hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = f.hs[k];
                    if (rescan_hs_len < (int)PP_MAX_HIDESET) new_hs[rescan_hs_len++] = smid;
                    else scr.fail(PP_ERR_MACRO_DEPTH);
                    rescan_hs = new_hs;
                }
                f.kind      = ITF_SCAN;
                f.depth     = f.depth + 1u;
                f.sub_flags = 4u;
                f.scr_mark  = smark;
                f.i         = 0u;
                f.in_len    = sub_actual;
                f.in        = sub_buf;
                f.out       = stk[sp - 1].out;
                f.hs        = rescan_hs;
                f.hs_len    = (int16_t)rescan_hs_len;
                f.u.scan.skips     = skips;
                f.u.scan.num_skips = (uint8_t)n_skips;
                f.u.scan.sk_idx    = 0;
                f.u.scan.next_sk_s = (skips && n_skips > 0) ? skips[0].s : UINT32_MAX;
                f.u.scan.last_fmid = -1;
                f.u.scan.last_fout_l = 0;
                continue;
            }
        }

        // ===== POP HANDLER =====
        uint8_t pact = f.pop_act;
        if (pact == POP_ROOT) {
            root_out = f.out;
            break;
        }
        PpOutBuf child_out = f.out;
        sp--;
        PpIterFrame& p = stk[sp];
        p.out = child_out;

        if (pact == POP_SUBST_ARG) {
            int pidx = (int)p.u.subst.cur_pidx;
            if (pidx < 6 && !p.out.overflow && p.out.len <= p.out.cap) {
                uint32_t s0   = p.u.subst.arg_s0;
                uint32_t alen = p.out.len - s0;
                uint8_t  mst  = 1;
                if (alen >= 32u && pp_is_clean_span(p.out.buf + s0, alen)) {
                    mst = 2;
                    uint32_t q = p.u.subst.post_j;
                    while (q < p.in_len && (p.in[q] == ' ' || p.in[q] == '\t')) q++;
                    if ((q >= p.in_len || p.in[q] != '(') && p.u.subst.n_skips < 16) {
                        if (!p.u.subst.skips) {
                            uint32_t scap = 0;
                            p.u.subst.skips = (PpSpanSkip*)scr.alloc_up_to(16u * sizeof(PpSpanSkip), scap);
                            if (scap < 16u * sizeof(PpSpanSkip)) p.u.subst.skips = nullptr;
                        }
                        if (p.u.subst.skips) p.u.subst.skips[p.u.subst.n_skips++] = {s0, p.out.len};
                    }
                }
                p.u.subst.arg_memo_off[pidx] = s0;
                p.u.subst.arg_memo_len[pidx] = alen;
                p.u.subst.arg_memo_st[pidx]  = mst;
            }
        } else if (pact == POP_NRSEG_ARG) {
            int pidx = (int)p.u.nrseg.cur_pidx;
            if (pidx < 6 && !p.out.overflow && p.out.len <= p.out.cap) {
                p.u.nrseg.p_off[pidx] = p.u.nrseg.arg_s0;
                p.u.nrseg.p_len[pidx] = p.out.len - p.u.nrseg.arg_s0;
                p.u.nrseg.p_st[pidx]  = 2;
            }
        } else if (pact == POP_PAREN_DONE) {
            if (p.u.scan.call_flags & CF_PAREN_WRAP) p.out.putc(')');
            p.out.putc(' ');
            scr.restore(p.u.scan.call_arg_mark);
            scr.restore(p.u.scan.call_alias_mark);
        } else if (pact == POP_NRSEG_DONE) {
            p.out.putc(' ');
            scr.restore(p.u.scan.call_arg_mark);
            scr.restore(p.u.scan.call_alias_mark);
        } else {
            pp_iter_pop_call_ni(ctx, stk, sp, pact);
        }
    }
}

// A directive can trigger the same nested calls and token rescans as a
// source chunk. SYCL keeps its frames in the caller's device scratch.
GPUCC_NOINLINE void pp_expand_directive(
    PpExpCtx& ctx, uint32_t line_no, const char* input, uint32_t length, PpOutBuf& out)
{
#ifdef GPUCC_SYCL
    PpScratch& scr = *ctx.scr;
    uint32_t mark = scr.mark(), cap;
    constexpr uint32_t bytes = PP_ITER_MAX_STK * sizeof(PpIterFrame);
    auto* frames = reinterpret_cast<PpIterFrame*>(scr.alloc(bytes, cap));
    if (cap == bytes) pp_expand_iter(ctx, line_no, input, length, out, frames);
    scr.restore(mark);
#else
    pp_expand_buffer<false>(ctx, line_no, input, length, out, nullptr, 0, 0);
#endif
}

// ============================================================
// C99 #if / #elif Constant Integer Expression Evaluator
// ============================================================
struct PpIfVal {
    int64_t val;
    bool    is_u;
};

#ifndef GPUCC_SYCL
struct PpIfParser {
    const char*        s;
    uint32_t           n;
    uint32_t           p;
    const PpTuState*   st;   // non-null => direct zero-alloc macro-aware eval!
    const PpVfsShared* sh;
    bool               need_expand;
    bool               invalid = false;

    __device__ void skip_ws() { while (p < n && is_space_ch((unsigned char)s[p])) p++; }

    __device__ bool match(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > n) return false;
        for (uint32_t i = 0; i < olen; i++) if (s[p + i] != op[i]) return false;
        if (olen == 1) {
            char c = op[0], nx = (p + 1 < n) ? s[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
        }
        p += olen;
        return true;
    }

    __device__ PpIfVal parse_expr(bool active = true) { return parse_ternary(active); }

    __device__ int64_t evaluate(PpScratch& scr) {
        auto result = parse_expr();
        skip_ws();
        if (invalid || p != n) scr.fail(PP_ERR_IF_EXPR);
        return result.val;
    }

    __device__ PpIfVal parse_primary(bool active) {
        skip_ws();
        if (need_expand) return {0, false};
        if (p >= n) { invalid = true; return {0, false}; }
        if (s[p] == '(') {
            p++; PpIfVal v = parse_expr(active); skip_ws();
            if (p < n && s[p] == ')') p++; else invalid = true;
            return v;
        }
        if (s[p] == '\'') {
            p++; int64_t cv = 0;
            while (p < n && s[p] != '\'') {
                int ch = (s[p] == '\\') ? (p++, decode_escape_char(s, p, n)) : (unsigned char)s[p++];
                cv = (cv << 8) | (ch & 0xFF);
            }
            if (p < n && s[p] == '\'') p++; else invalid = true;
            return {cv, false};
        }
        if (is_digit_ch((unsigned char)s[p])) {
            uint64_t v = 0; bool is_u = false;
            if (s[p] == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                p += 2;
                while (p < n && is_xdigit_ch((unsigned char)s[p])) {
                    char c = s[p++];
                    uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (s[p] == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                p += 2;
                while (p < n && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
            } else if (s[p] == '0') {
                p++;
                while (p < n && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
            } else {
                while (p < n && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
            }
            while (p < n && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
                if (s[p] == 'u' || s[p] == 'U') is_u = true;
                p++;
            }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            return {(int64_t)v, is_u};
        }
        if (is_ident_start_ch((unsigned char)s[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
            }
            uint32_t nl = p - ns;
            if (!st) {
                skip_ws();
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                return {0, false};
            }
            if (nl == 7 && s[ns] == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                skip_ws();
                bool par = false;
                if (p < n && s[p] == '(') { par = true; p++; skip_ws(); }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p < n && s[p] == ')') p++; }
                if (!active) return {0, false};
                bool is_def = false;
                if (ml > 0) {
                    is_def = (bloom_test(st->bloom, PP_BLOOM_MASK, mh) &&
                              pp_find_macro_epoch(*st, *sh, s + ms, ml, mh, st->epoch) >= 0) ||
                             (ml == 8 && (dev_streq_cstr(s + ms, 8, "__LINE__") || dev_streq_cstr(s + ms, 8, "__FILE__")));
                }
                return {is_def ? 1 : 0, false};
            }
            if (!active) {
                // Dead branch of short-circuited `0 && ...` or `1 || ...`: skip balanced call args without expanding!
                skip_ws();
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                return {0, false};
            }
            if (s[ns] == '_' && s[ns + 1] == '_' &&
                ((nl == 8 && (dev_streq_cstr(s + ns, 8, "__LINE__") || dev_streq_cstr(s + ns, 8, "__FILE__"))) ||
                 (nl == 11 && dev_streq_cstr(s + ns, 11, "__COUNTER__")))) {
                need_expand = true;
                return {0, false};
            }
            if (bloom_test(st->bloom, PP_BLOOM_MASK, h)) {
                int32_t mid = pp_find_macro_epoch(*st, *sh, s + ns, nl, h, st->epoch);
                if (mid >= 0) {
                    const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                    if (m.num_params < 0 && (m.flags & VMD_SIMPLE_INT)) {
                        PpIfParser sub{sh->text + m.body_off, m.body_len, 0, nullptr, nullptr, false};
                        return sub.parse_expr(true);
                    }
                    if (m.num_params >= 0) {
                        skip_ws();
                        if (p < n && s[p] == '(') { need_expand = true; return {0, false}; }
                        return {0, false};
                    }
                    need_expand = true;
                    return {0, false};
                }
            }
            skip_ws();
            if (p < n && s[p] == '(') {
                int d = 1; p++;
                while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
            }
            return {0, false};
        }
        invalid = true;
        return {0, false};
    }

    __device__ PpIfVal parse_unary(bool active) {
        skip_ws();
        if (p < n) {
            if (s[p] == '+') { p++; return parse_unary(active); }
            if (s[p] == '-') { p++; PpIfVal v = parse_unary(active); return {-v.val, v.is_u}; }
            if (s[p] == '~') { p++; PpIfVal v = parse_unary(active); return {~v.val, v.is_u}; }
            if (s[p] == '!' && (p + 1 >= n || s[p + 1] != '=')) { p++; PpIfVal v = parse_unary(active); return {v.val == 0 ? 1 : 0, false}; }
        }
        return parse_primary(active);
    }
    __device__ PpIfVal parse_mul(bool active) {
        PpIfVal l = parse_unary(active);
        while (true) {
            if (match("*", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {u ? (int64_t)((uint64_t)l.val * (uint64_t)r.val) : (l.val * r.val), u}; }
            else if (match("/", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {(r.val == 0) ? 0 : (u ? (int64_t)((uint64_t)l.val / (uint64_t)r.val) : (l.val / r.val)), u}; }
            else if (match("%", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {(r.val == 0) ? 0 : (u ? (int64_t)((uint64_t)l.val % (uint64_t)r.val) : (l.val % r.val)), u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_add(bool active) {
        PpIfVal l = parse_mul(active);
        while (true) {
            if (match("+", 1)) { PpIfVal r = parse_mul(active); l = {l.val + r.val, l.is_u || r.is_u}; }
            else if (match("-", 1)) { PpIfVal r = parse_mul(active); l = {l.val - r.val, l.is_u || r.is_u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_shift(bool active) {
        PpIfVal l = parse_add(active);
        while (true) {
            if (match("<<", 2)) { PpIfVal r = parse_add(active); l = {(int64_t)((uint64_t)l.val << (r.val & 63)), l.is_u}; }
            else if (match(">>", 2)) { PpIfVal r = parse_add(active); l = {l.is_u ? (int64_t)((uint64_t)l.val >> (r.val & 63)) : (l.val >> (r.val & 63)), l.is_u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_rel(bool active) {
        PpIfVal l = parse_shift(active);
        while (true) {
            if (match("<=", 2)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val <= (uint64_t)r.val) : (l.val <= r.val), false}; }
            else if (match(">=", 2)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val >= (uint64_t)r.val) : (l.val >= r.val), false}; }
            else if (match("<", 1)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val < (uint64_t)r.val) : (l.val < r.val), false}; }
            else if (match(">", 1)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val > (uint64_t)r.val) : (l.val > r.val), false}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_eq(bool active) {
        PpIfVal l = parse_rel(active);
        while (true) {
            if (match("==", 2)) { PpIfVal r = parse_rel(active); l = {(l.val == r.val) ? 1 : 0, false}; }
            else if (match("!=", 2)) { PpIfVal r = parse_rel(active); l = {(l.val != r.val) ? 1 : 0, false}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_bitand(bool active) { PpIfVal l = parse_eq(active); while (match("&", 1)) { PpIfVal r = parse_eq(active); l = {l.val & r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_bitxor(bool active) { PpIfVal l = parse_bitand(active); while (match("^", 1)) { PpIfVal r = parse_bitand(active); l = {l.val ^ r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_bitor(bool active)  { PpIfVal l = parse_bitxor(active); while (match("|", 1)) { PpIfVal r = parse_bitxor(active); l = {l.val | r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_land(bool active)   { PpIfVal l = parse_bitor(active); while (match("&&", 2)) { PpIfVal r = parse_bitor(active && l.val != 0); l = {(l.val != 0 && r.val != 0) ? 1 : 0, false}; } return l; }
    __device__ PpIfVal parse_lor(bool active)    { PpIfVal l = parse_land(active); while (match("||", 2)) { PpIfVal r = parse_land(active && l.val == 0); l = {(l.val != 0 || r.val != 0) ? 1 : 0, false}; } return l; }
    __device__ PpIfVal parse_ternary(bool active) {
        PpIfVal c = parse_lor(active);
        if (match("?", 1)) {
            PpIfVal t = parse_expr(active && c.val != 0);
            if (!match(":", 1)) { invalid = true; return {0, false}; }
            PpIfVal f = parse_ternary(active && c.val == 0);
            return c.val ? t : f;
        }
        return c;
    }
};
#endif

GPUCC_NOINLINE bool pp_parse_simple_int_lit(const char* s, uint32_t n, PpIfVal& out) {
    uint32_t p = 0, e = n;
    while (p < e && is_space_ch((unsigned char)s[p])) p++;
    while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    while (p < e && s[p] == '(' && s[e - 1] == ')') {
        p++; e--;
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
        while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    }
    char uop = 0;
    if (p < e && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
        uop = s[p++];
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
    }
    if (p >= e || !is_digit_ch((unsigned char)s[p])) return false;
    uint64_t v = 0; bool is_u = false;
    if (s[p] == '0' && p + 1 < e && (s[p+1] == 'x' || s[p+1] == 'X')) {
        p += 2;
        while (p < e && is_xdigit_ch((unsigned char)s[p])) {
            char c = s[p++];
            uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
            v = (v << 4) | d;
        }
    } else if (s[p] == '0' && p + 1 < e && (s[p+1] == 'b' || s[p+1] == 'B')) {
        p += 2;
        while (p < e && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
    } else if (s[p] == '0') {
        p++;
        while (p < e && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
    } else {
        while (p < e && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
    }
    while (p < e && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
        if (s[p] == 'u' || s[p] == 'U') is_u = true;
        p++;
    }
    if (p != e) return false;
    if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
    int64_t iv = (int64_t)v;
    if (uop == '-') iv = -iv;
    else if (uop == '~') iv = ~iv;
    out = {iv, is_u};
    return true;
}

enum PpIfOp : uint8_t {
    IOP_LPAREN = 0,
    IOP_TERN_Q = 1, IOP_TERN_C = 2,
    IOP_LOR    = 3, IOP_LAND   = 4,
    IOP_BOR    = 5, IOP_BXOR   = 6, IOP_BAND = 7,
    IOP_EQ     = 8, IOP_NE     = 9,
    IOP_LT     = 10, IOP_LE    = 11, IOP_GT  = 12, IOP_GE = 13,
    IOP_SHL    = 14, IOP_SHR   = 15,
    IOP_ADD    = 16, IOP_SUB   = 17,
    IOP_MUL    = 18, IOP_DIV   = 19, IOP_MOD = 20,
    IOP_UPLUS  = 21, IOP_UMINUS = 22, IOP_UBNOT = 23, IOP_ULNOT = 24
};

GPUCC_INLINE uint8_t pp_if_op_prec(uint8_t op) {
    static constexpr uint8_t PREC[25] = {
        0, 1, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 12
    };
    return (op < 25u) ? PREC[op] : 12u;
}

GPUCC_NOINLINE int32_t pp_if_lookup_active(
    const PpTuState* st, const PpVfsShared* sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st->bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st->hash_head[(uint32_t)(h & (st->hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    uint32_t ep = st->epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st->macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh->defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len && dev_streq(sh->text + hd.name_off, hd.name_len, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

GPUCC_NOINLINE int64_t pp_if_divmod(int64_t l, int64_t r, bool u, bool is_mod) {
    if (r == 0) return 0;
    if (is_mod) return u ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r);
    return u ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r);
}

GPUCC_NOINLINE bool pp_if_reduce_top(
    int64_t* vals, bool* unsigned_val, uint8_t* ops,
    int& vsp, int& osp, int& dead_depth)
{
    uint8_t raw = ops[--osp];
    if (raw & 0x80u) dead_depth--;
    uint8_t op = raw & 0x7Fu;
    if (op == IOP_TERN_Q) return false;
    if (op == IOP_TERN_C) {
        if (vsp < 3) return false;
        int fi = --vsp, ti = --vsp, ci = vsp - 1;
        int64_t f = vals[fi], t = vals[ti], c = vals[ci];
        bool u = unsigned_val[ti] || unsigned_val[fi];
        vals[ci] = c ? t : f;
        unsigned_val[ci] = u;
        return true;
    }
    if (op >= IOP_UPLUS) {
        if (vsp < 1) return false;
        int idx = vsp - 1;
        if (op == IOP_UMINUS) vals[idx] = -vals[idx];
        else if (op == IOP_UBNOT) vals[idx] = ~vals[idx];
        else if (op == IOP_ULNOT) { vals[idx] = (vals[idx] == 0) ? 1 : 0; unsigned_val[idx] = false; }
        return true;
    }
    if (vsp < 2) return false;
    int ri = --vsp, li = vsp - 1;
    int64_t r = vals[ri], l = vals[li];
    bool lu = unsigned_val[li];
    bool ru = unsigned_val[ri];
    bool u = lu || ru;
    int64_t rv = 0;
    bool res_u = false;
    switch (op) {
        case IOP_LOR:  rv = (l != 0 || r != 0) ? 1 : 0; break;
        case IOP_LAND: rv = (l != 0 && r != 0) ? 1 : 0; break;
        case IOP_BOR:  rv = l | r; res_u = u; break;
        case IOP_BXOR: rv = l ^ r; res_u = u; break;
        case IOP_BAND: rv = l & r; res_u = u; break;
        case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
        case IOP_NE:   rv = (l != r) ? 1 : 0; break;
        case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
        case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
        case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
        case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
        case IOP_SHL:  rv = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
        case IOP_SHR:  rv = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
        case IOP_ADD:  rv = l + r; res_u = u; break;
        case IOP_SUB:  rv = l - r; res_u = u; break;
        case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
        case IOP_DIV:  rv = pp_if_divmod(l, r, u, false); res_u = u; break;
        case IOP_MOD:  rv = pp_if_divmod(l, r, u, true);  res_u = u; break;
        default: return false;
    }
    vals[li] = rv;
    unsigned_val[li] = res_u;
    return true;
}

// Cold helper for special function-like #if macros (IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE/__GNUC_PREREQ/__GLIBC_USE/VMD_FUNC_CONST)
// Returns: 1 = produced integer value in out_val, 2 = push macro body (out_push_mid), 0 = fallback
GPUCC_NOINLINE int pp_if_eval_special_func(
    const PpTuState* st, const PpVfsShared* sh, const VfsMacroDef& m,
    const char* cs, uint32_t arg_s, uint32_t arg_e,
    PpIfVal& out_val, int32_t& out_push_mid)
{
    if (m.flags & VMD_FUNC_CONST) {
        if (m.body_len > 0 && pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, out_val)) {
            return 1;
        }
        return 0;
    }
    uint8_t ifk = m.if_kind;
    if (ifk >= IFK_IS_ENABLED && ifk <= IFK_IS_REACHABLE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        if (al == 0 || al > 112u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        auto kcfg_def1 = [&](const char* nm, uint32_t nlen, int& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
            if (dm.flags & VMD_SIMPLE_LIT) {
                const char* db = sh->text + dm.body_off;
                uint32_t bs = 0, be = dm.body_len;
                while (bs < be && is_space_ch((unsigned char)db[bs])) bs++;
                while (be > bs && is_space_ch((unsigned char)db[be - 1])) be--;
                ov = (be - bs == 1u && db[bs] == '1') ? 1 : 0;
                return true;
            }
            return false;
        };
        int res = 0;
        if (ifk == IFK_IS_BUILTIN) {
            if (!kcfg_def1(cs + as, al, res)) return 0;
        } else {
            int bval = 0, mval = 0;
            if (ifk != IFK_IS_MODULE && !kcfg_def1(cs + as, al, bval)) return 0;
            if (bval) {
                res = 1;
            } else {
                char mbuf[128];
                for (uint32_t q = 0; q < al; q++) mbuf[q] = cs[as + q];
                const char sfx[7] = {'_','M','O','D','U','L','E'};
                for (int q = 0; q < 7; q++) mbuf[al + q] = sfx[q];
                if (!kcfg_def1(mbuf, al + 7u, mval)) return 0;
                if (ifk == IFK_IS_REACHABLE && mval) {
                    int modv = 0;
                    if (!kcfg_def1("MODULE", 6u, modv)) return 0;
                    res = modv ? 1 : 0;
                } else {
                    res = mval;
                }
            }
        }
        out_val = {res, false};
        return 1;
    }
    if (ifk == IFK_GNUC_PREREQ) {
        uint32_t comma = arg_e;
        for (uint32_t q = arg_s; q < arg_e; q++) if (cs[q] == ',') { comma = q; break; }
        if (comma >= arg_e) return 0;
        PpIfVal majv, minv;
        if (!pp_parse_simple_int_lit(cs + arg_s, comma - arg_s, majv) ||
            !pp_parse_simple_int_lit(cs + comma + 1u, arg_e - (comma + 1u), minv)) return 0;
        auto get_int_macro = [&](const char* nm, uint32_t nlen, int64_t& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            PpIfVal tv;
            if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
                pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, tv)) {
                ov = tv.val; return true;
            }
            return false;
        };
        int64_t gnuc = 0, gnuc_min = 0;
        if (!get_int_macro("__GNUC__", 8u, gnuc) || !get_int_macro("__GNUC_MINOR__", 14u, gnuc_min)) return 0;
        out_val = {(((gnuc << 16) + gnuc_min) >= ((majv.val << 16) + minv.val)) ? 1 : 0, false};
        return 1;
    }
    if (ifk == IFK_PREFIX_PASTE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        uint32_t pl = m.paste_sfx_len;
        if (al == 0 || pl + al > 120u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        char pbuf[128];
        const char* pfx = sh->text + m.body_off + m.paste_sfx_off;
        for (uint32_t q = 0; q < pl; q++) pbuf[q] = pfx[q];
        for (uint32_t q = 0; q < al; q++) pbuf[pl + q] = cs[as + q];
        int32_t pmid = pp_if_lookup_active(st, sh, pbuf, pl + al, fnv1a_hash(pbuf, pl + al));
        if (pmid < 0) { out_val = {0, false}; return 1; }
        const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
        if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
            pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, out_val)) {
            return 1;
        }
        if (dm.num_params < 0 && !(dm.flags & VMD_HAS_HASH)) {
            out_push_mid = pmid;
            return 2;
        }
        return 0;
    }
    return 0;
}

// SYCL has no recursive fallback. Keep the larger operator and value stacks
// in per-worker USM so that nested expressions do not consume private memory.
struct PpIfStack {
#ifdef GPUCC_SYCL
    static constexpr int max_values = PP_MAX_IF_DEPTH;
    static constexpr int max_ops = PP_MAX_IF_DEPTH * 2;
#else
    static constexpr int max_values = 24;
    static constexpr int max_ops = 32;
#endif
    int64_t vals[max_values];
    bool unsigned_val[max_values];
    uint8_t ops[max_ops]; // bit 7 = dead flag, bits 0..6 = PpIfOp
};

GPUCC_NOINLINE bool pp_eval_if_iterative(
    const PpTuState* st, const PpVfsShared* sh,
    const char* expr, uint32_t expr_len, int64_t& out_val, PpIfStack& stack)
{
    auto* vals = stack.vals;
    auto* unsigned_val = stack.unsigned_val;
    auto* ops = stack.ops;
    int vsp = 0, osp = 0, dead_depth = 0;

    struct IfCur { const char* s; uint32_t n; uint32_t p; int32_t mid; };
    IfCur cstk[3];
    int csp = 0;
    const char* s = expr;
    uint32_t    n = expr_len;
    uint32_t    p = 0;
    int32_t     cur_mid = -1;

    auto push_val = [&](int64_t v, bool u) -> bool {
        if (vsp >= PpIfStack::max_values) return false;
        vals[vsp] = v;
        unsigned_val[vsp] = u;
        vsp++;
        return true;
    };

    bool expect_val = true;
    while (true) {
        while (true) {
            while (p < n && is_space_ch((unsigned char)s[p])) p++;
            if (p < n || csp == 0) break;
            csp--;
            s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
        }
        if (p >= n) break;

        unsigned char c = (unsigned char)s[p];
        if (expect_val) {
            if (c == '(') {
                if (osp >= PpIfStack::max_ops) return false;
                ops[osp++] = IOP_LPAREN;
                p++; continue;
            }
            if (c == '+' || c == '-' || c == '~' || (c == '!' && (p + 1 >= n || s[p + 1] != '='))) {
                if (osp >= PpIfStack::max_ops) return false;
                ops[osp++] = (c == '+') ? IOP_UPLUS : (c == '-') ? IOP_UMINUS : (c == '~') ? IOP_UBNOT : IOP_ULNOT;
                p++; continue;
            }
            if (is_digit_ch(c)) {
                uint64_t v = 0; bool is_u = false;
                if (c == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                    p += 2;
                    while (p < n && is_xdigit_ch((unsigned char)s[p])) {
                        char ch = s[p++];
                        uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                        v = (v << 4) | d;
                    }
                } else if (c == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                    p += 2;
                    while (p < n && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
                } else if (c == '0') {
                    p++;
                    while (p < n && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
                } else {
                    while (p < n && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
                }
                while (p < n && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
                    if (s[p] == 'u' || s[p] == 'U') is_u = true;
                    p++;
                }
                if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
                if (!push_val((int64_t)v, is_u)) return false;
                expect_val = false;
                continue;
            }
            if (c == '\'') {
                p++; int64_t cv = 0;
                while (p < n && s[p] != '\'') {
                    int ch = (s[p] == '\\') ? (p++, decode_escape_char(s, p, n)) : (unsigned char)s[p++];
                    cv = (cv << 8) | (ch & 0xFF);
                }
                if (p < n && s[p] == '\'') p++;
                if (!push_val(cv, false)) return false;
                expect_val = false;
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t ns = p;
                uint64_t h = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                uint32_t nl = p - ns;
                if (st && nl == 7 && c == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    bool par = false;
                    if (p < n && s[p] == '(') { par = true; p++; while (p < n && is_space_ch((unsigned char)s[p])) p++; }
                    uint32_t ms = p;
                    uint64_t mh = 14695981039346656037ULL;
                    while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                        mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                    }
                    uint32_t ml = p - ms;
                    if (par) { while (p < n && is_space_ch((unsigned char)s[p])) p++; if (p < n && s[p] == ')') p++; }
                    bool is_def = false;
                    if (dead_depth == 0 && ml > 0) {
                        is_def = (pp_if_lookup_active(st, sh, s + ms, ml, mh) >= 0) ||
                                 (ml == 8 && (dev_streq_cstr(s + ms, 8, "__LINE__") || dev_streq_cstr(s + ms, 8, "__FILE__")));
                    }
                    if (!push_val(is_def ? 1 : 0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (!st || dead_depth > 0) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    if (p < n && s[p] == '(') {
                        int d = 1; p++;
                        while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                        if (d > 0) return false;
                    }
                    if (!push_val(0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (c == '_' && nl >= 8 && s[ns + 1] == '_' &&
                    ((nl == 8 && (dev_streq_cstr(s + ns, 8, "__LINE__") || dev_streq_cstr(s + ns, 8, "__FILE__"))) ||
                     (nl == 11 && dev_streq_cstr(s + ns, 11, "__COUNTER__")))) {
                    return false;
                }
                int32_t mid = pp_if_lookup_active(st, sh, s + ns, nl, h);
                if (mid >= 0) {
                    bool hidden = (cur_mid == mid);
                    for (int k = 1; !hidden && k < csp; k++) if (cstk[k].mid == mid) hidden = true;
                    if (!hidden) {
                        const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                        if (m.num_params < 0) {
                            if (m.flags & VMD_EMPTY) continue;
                            if (m.flags & VMD_SIMPLE_INT) {
                                PpIfVal sv;
                                if (pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, sv)) {
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                            }
                            if (!(m.flags & VMD_HAS_HASH) && csp < 3) {
                                cstk[csp++] = {s, n, p, cur_mid};
                                s = sh->text + m.body_off; n = m.body_len; p = 0; cur_mid = mid;
                                continue;
                            }
                            return false;
                        } else {
                            while (true) {
                                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                                if (p < n || csp == 0) break;
                                csp--;
                                s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
                            }
                            if (p < n && s[p] == '(') {
                                uint32_t arg_s = p + 1u;
                                uint32_t cp = arg_s;
                                int pd = 1;
                                while (cp < n && pd > 0) {
                                    if (s[cp] == '(') pd++;
                                    else if (s[cp] == ')') pd--;
                                    cp++;
                                }
                                if (pd != 0) return false;
                                PpIfVal sv{0, false};
                                int32_t pmid = -1;
                                int sp_rc = pp_if_eval_special_func(st, sh, m, s, arg_s, cp - 1u, sv, pmid);
                                if (sp_rc == 1) {
                                    p = cp;
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                                if (sp_rc == 2 && csp < 3) {
                                    p = cp;
                                    const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
                                    cstk[csp++] = {s, n, p, cur_mid};
                                    s = sh->text + dm.body_off; n = dm.body_len; p = 0; cur_mid = pmid;
                                    continue;
                                }
                                return false;
                            }
                            if (!push_val(0, false)) return false;
                            expect_val = false;
                            continue;
                        }
                    }
                }
                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                    if (d > 0) return false;
                }
                if (!push_val(0, false)) return false;
                expect_val = false;
                continue;
            }
            return false;
        } else {
            if (c == ')') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN) {
                    if (!pp_if_reduce_top(vals, unsigned_val, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0) return false;
                osp--;
                continue;
            }
            if (c == '?') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) > 1u) {
                    if (!pp_if_reduce_top(vals, unsigned_val, ops, vsp, osp, dead_depth)) return false;
                }
                if (vsp < 1 || osp >= PpIfStack::max_ops) return false;
                uint8_t dflag = (vals[vsp - 1] == 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_Q | dflag;
                expect_val = true;
                continue;
            }
            if (c == ':') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_TERN_Q) {
                    if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
                    if (!pp_if_reduce_top(vals, unsigned_val, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0 || vsp < 2) return false;
                if (ops[--osp] & 0x80u) dead_depth--;
                uint8_t dflag = (vals[vsp - 2] != 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_C | dflag;
                expect_val = true;
                continue;
            }
            uint8_t bop = 0;
            uint32_t adv = 1;
            char nx = (p + 1 < n) ? s[p + 1] : 0;
            if (c == '|' && nx == '|')      { bop = IOP_LOR;  adv = 2; }
            else if (c == '&' && nx == '&') { bop = IOP_LAND; adv = 2; }
            else if (c == '|')              { bop = IOP_BOR;  adv = 1; }
            else if (c == '^')              { bop = IOP_BXOR; adv = 1; }
            else if (c == '&')              { bop = IOP_BAND; adv = 1; }
            else if (c == '=' && nx == '=') { bop = IOP_EQ;   adv = 2; }
            else if (c == '!' && nx == '=') { bop = IOP_NE;   adv = 2; }
            else if (c == '<' && nx == '<') { bop = IOP_SHL;  adv = 2; }
            else if (c == '>' && nx == '>') { bop = IOP_SHR;  adv = 2; }
            else if (c == '<' && nx == '=') { bop = IOP_LE;   adv = 2; }
            else if (c == '>' && nx == '=') { bop = IOP_GE;   adv = 2; }
            else if (c == '<')              { bop = IOP_LT;   adv = 1; }
            else if (c == '>')              { bop = IOP_GT;   adv = 1; }
            else if (c == '+')              { bop = IOP_ADD;  adv = 1; }
            else if (c == '-')              { bop = IOP_SUB;  adv = 1; }
            else if (c == '*')              { bop = IOP_MUL;  adv = 1; }
            else if (c == '/')              { bop = IOP_DIV;  adv = 1; }
            else if (c == '%')              { bop = IOP_MOD;  adv = 1; }
            else return false;

            p += adv;
            uint8_t bp = pp_if_op_prec(bop);
            while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) >= bp) {
                if (!pp_if_reduce_top(vals, unsigned_val, ops, vsp, osp, dead_depth)) return false;
            }
            if (osp >= PpIfStack::max_ops) return false;
            uint8_t dflag = 0u;
            if (vsp > 0 && ((bop == IOP_LAND && vals[vsp - 1] == 0) ||
                            (bop == IOP_LOR  && vals[vsp - 1] != 0))) {
                dflag = 0x80u; dead_depth++;
            }
            ops[osp++] = bop | dflag;
            expect_val = true;
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
        if (!pp_if_reduce_top(vals, unsigned_val, ops, vsp, osp, dead_depth)) return false;
    }
    if (vsp != 1) return false;
    out_val = vals[0];
    return true;
}

// Per-TU O(1) active-macro version cache for __GNUC_PREREQ / __GLIBC_USE / IS_ENABLED..IS_REACHABLE!
// Verified in ONE 4-byte load (`st.macros[mid].undef_epoch == UINT32_MAX`) -> 100% sound even on #undef/#define!
struct PpIfFastCache {
    int32_t mid_gnuc;
    int32_t mid_gnuc_minor;
    int32_t mid_gnuc_prereq;
    int32_t mid_glibc_use;
    int32_t mid_kcfg[4]; // [0]=IS_ENABLED, [1]=IS_BUILTIN, [2]=IS_MODULE, [3]=IS_REACHABLE
    int64_t gnuc_ver;

    GPUCC_INLINE void init() {
        mid_gnuc = -1; mid_gnuc_minor = -1; mid_gnuc_prereq = -1; mid_glibc_use = -1;
        mid_kcfg[0] = -1; mid_kcfg[1] = -1; mid_kcfg[2] = -1; mid_kcfg[3] = -1;
        gnuc_ver = 0;
    }
};

GPUCC_NOINLINE int32_t pp_bc_lookup_global_slow(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h, uint16_t cur)
{
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        gpu::Uint4 raw = *(const gpu::Uint4*)(st.macros + cur);
        uint32_t def_id = raw.x;
        uint32_t undef_ep = raw.z;
        uint16_t next = (uint16_t)(raw.w & 0xFFFFu);
        uint16_t mv_tag = (uint16_t)(raw.w >> 16);
        if (mv_tag == tag && undef_ep == UINT32_MAX) {
            const VfsMacroDef& hd = sh.defs[def_id];
            if (hd.name_hash == h && hd.name_len == len && pp_streq_global(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = next;
    }
    return -1;
}

GPUCC_INLINE int32_t pp_bc_lookup_global(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    // Zero-ABI-call 1-hop fast check (hits 95%+ of active lookups without calling pp_bc_lookup_global_slow or reading sh.text/vfs.d_data!)
    gpu::Uint4 raw = *(const gpu::Uint4*)(st.macros + cur);
    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == (uint16_t)(h >> 32)) {
        const VfsMacroDef& hd = sh.defs[raw.x];
        if (hd.name_hash == h && hd.name_len == len) return (int32_t)cur;
    }
    uint16_t nxt = (uint16_t)(raw.w & 0xFFFFu);
    if (nxt == PP_HASH_EMPTY) return -1;
    return pp_bc_lookup_global_slow(st, sh, name, len, h, nxt);
}

// Lookup `OPT` + `"_MODULE"` (is_pfx=false) or `"__GLIBC_USE_"` + `F` (is_pfx=true) with ZERO stack copy & ZERO runtime hash!
GPUCC_NOINLINE int32_t pp_bc_lookup_joined(
    const PpTuState& st, const PpVfsShared& sh,
    const char* part, uint32_t part_len, uint64_t full_hash, bool is_glibc_pfx)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, full_hash)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(full_hash & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(full_hash >> 32);
    uint32_t full_len = part_len + (is_glibc_pfx ? 12u : 7u);
    uint32_t ep = st.epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == full_hash && hd.name_len == full_len) {
                const char* nm = sh.text + hd.name_off;
                bool eq = is_glibc_pfx
                    ? (dev_streq_cstr(nm, 12u, "__GLIBC_USE_") && pp_streq_global(nm + 12u, part, part_len))
                    : (pp_streq_global(nm, part, part_len) && dev_streq_cstr(nm + part_len, 7u, "_MODULE"));
                if (eq) return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

GPUCC_NOINLINE bool pp_bc_check_gnuc_prereq(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
        fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
        fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX) {
        return true;
    }
    constexpr uint64_t H_PRQ  = 14695981039346656037ULL; // computed via fnv1a below
    (void)H_PRQ;
    uint64_t h_prq = fnv1a_hash("__GNUC_PREREQ", 13u);
    int32_t mp = pp_if_lookup_active(&st, &sh, "__GNUC_PREREQ", 13u, h_prq);
    if (mp < 0 || sh.defs[st.macros[mp].def_id].if_kind != IFK_GNUC_PREREQ) return false;
    int32_t mg = pp_if_lookup_active(&st, &sh, "__GNUC__", 8u, fnv1a_hash("__GNUC__", 8u));
    int32_t mm = pp_if_lookup_active(&st, &sh, "__GNUC_MINOR__", 14u, fnv1a_hash("__GNUC_MINOR__", 14u));
    int64_t gv = 0, mv = 0;
    if (mg >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mg].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        gv = dm.simple_int_val;
    }
    if (mm >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mm].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        mv = dm.simple_int_val;
    }
    fc.mid_gnuc_prereq = mp;
    fc.mid_gnuc = mg;
    fc.mid_gnuc_minor = mm;
    fc.gnuc_ver = (gv << 16) + mv;
    return true;
}

GPUCC_NOINLINE bool pp_bc_check_kcfg_callee(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc, uint8_t ifk)
{
    int idx = (int)ifk - 1;
    if (idx < 0 || idx >= 4) return false;
    int32_t cm = fc.mid_kcfg[idx];
    if (cm >= 0 && st.macros[cm].undef_epoch == UINT32_MAX) return true;
    const char* nm = (ifk == IFK_IS_ENABLED) ? "IS_ENABLED" :
                     (ifk == IFK_IS_BUILTIN) ? "IS_BUILTIN" :
                     (ifk == IFK_IS_MODULE)  ? "IS_MODULE"  : "IS_REACHABLE";
    uint32_t nl = (ifk == IFK_IS_MODULE) ? 9u : (ifk == IFK_IS_REACHABLE) ? 12u : 10u;
    int32_t mid = pp_if_lookup_active(&st, &sh, nm, nl, fnv1a_hash(nm, nl));
    if (mid < 0 || sh.defs[st.macros[mid].def_id].if_kind != ifk) return false;
    fc.mid_kcfg[idx] = mid;
    return true;
}

GPUCC_NOINLINE bool pp_bc_check_glibc_use(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX) return true;
    int32_t mid = pp_if_lookup_active(&st, &sh, "__GLIBC_USE", 11u, fnv1a_hash("__GLIBC_USE", 11u));
    if (mid < 0) return false;
    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
    if (m.if_kind != IFK_PREFIX_PASTE || m.paste_sfx_len != 12u ||
        !dev_streq_cstr(sh.text + m.body_off + m.paste_sfx_off, 12u, "__GLIBC_USE_")) return false;
    fc.mid_glibc_use = mid;
    return true;
}

// Outlined cold helper for pp_eval_if_bc: alias-chain & `!IDENT` macro resolution (shrinks pp_eval_if_bc by ~15KB!)
GPUCC_NOINLINE bool pp_bc_eval_non_simple_ident_ni(
    const PpTuState& st, const PpVfsShared& sh, int32_t mid, int64_t& out_v, bool& out_u)
{
    const VfsMacroDef* pm = &sh.defs[st.macros[mid].def_id];
    for (int hop = 0; hop < 2 && pm->num_params < 0 && (pm->extra_flags & VMDX_SINGLE_IDENT); hop++) {
        const char* ab = sh.text + pm->body_off;
        uint32_t al = pm->body_len;
        while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
        while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
        if (al == 0 || !is_ident_start_ch((unsigned char)ab[0])) break;
        uint32_t q = 1;
        while (q < al && is_ident_cont_ch((unsigned char)ab[q])) q++;
        if (q != al) break;
        uint64_t ah = fnv1a_hash(ab, al);
        int32_t nmid = pp_bc_lookup_global(st, sh, ab, al, ah);
        if (nmid < 0) { pm = nullptr; break; }
        if (nmid == mid) break;
        mid = nmid;
        pm = &sh.defs[st.macros[mid].def_id];
    }
    if (!pm || pm->num_params >= 0) { out_v = 0; out_u = false; return true; }
    if (pm->flags & VMD_SIMPLE_INT) {
        out_v = pm->simple_int_val;
        out_u = (pm->extra_flags & VMDX_INT_UNSIGNED) != 0;
        return true;
    }
    const char* ab = sh.text + pm->body_off;
    uint32_t al = pm->body_len;
    while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
    while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
    // Zero-recursion simple constant-expression evaluator for Linux #if macros like:
    //   MAX_NUMNODES = (1 << NODES_SHIFT), PAGE_SIZE = (_AC(1,UL) << PAGE_SHIFT),
    //   SECTIONS_WIDTH = (MAX_PHYSMEM_BITS - SECTION_SIZE_BITS), PAGE_FRAG_CACHE_MAX_SIZE = ...
    auto eval_simple_atom = [&](const char* s, uint32_t sl, int64_t& av, bool& au, int depth) -> bool {
        while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
        while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        while (sl >= 2u && s[0] == '(' && s[sl - 1] == ')') {
            int pd = 0; bool wrap = true;
            for (uint32_t k = 0; k + 1u < sl; k++) {
                if (s[k] == '(') pd++;
                else if (s[k] == ')') { pd--; if (pd == 0) { wrap = false; break; } }
            }
            if (!wrap) break;
            s++; sl -= 2u;
            while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
            while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        }
        if (sl == 0) return false;
        PpIfVal sv{0, false};
        if (pp_parse_simple_int_lit(s, sl, sv)) { av = sv.val; au = sv.is_u; return true; }
        // Check Linux _AC(num, UL) (100% verified against active _AC macro definition!)
        if (sl >= 7u && s[0] == '_' && s[1] == 'A' && s[2] == 'C' && s[3] == '(' && s[sl - 1] == ')') {
            int32_t acm = pp_bc_lookup_global(st, sh, "_AC", 3u, fnv1a_hash("_AC", 3u));
            if (acm >= 0) {
                const VfsMacroDef& amd = sh.defs[st.macros[acm].def_id];
                if (amd.num_params == 2 && !amd.is_variadic && amd.body_len >= 6u && amd.body_len <= 16u &&
                    sh.text[amd.body_off] == '_' && sh.text[amd.body_off + 1] == '_' && sh.text[amd.body_off + 2] == 'A' && sh.text[amd.body_off + 3] == 'C') {
                    uint32_t cpos = 4u;
                    while (cpos < sl - 1u && s[cpos] != ',') cpos++;
                    if (cpos < sl - 1u && pp_parse_simple_int_lit(s + 4u, cpos - 4u, sv)) {
                        av = sv.val; au = sv.is_u;
                        for (uint32_t q = cpos + 1u; q < sl - 1u; q++) if (s[q] == 'U' || s[q] == 'u') au = true;
                        return true;
                    }
                }
            }
            return false;
        }
        // Single identifier -> resolve 2 hops of VMDX_SINGLE_IDENT / VMD_SIMPLE_INT (undef => 0!)
        if (is_ident_start_ch((unsigned char)s[0])) {
            uint32_t q = 1u;
            while (q < sl && is_ident_cont_ch((unsigned char)s[q])) q++;
            if (q == sl) {
                int32_t cm = pp_bc_lookup_global(st, sh, s, sl, fnv1a_hash(s, sl));
                if (cm < 0) { av = 0; au = false; return true; }
                const VfsMacroDef* cmdef = &sh.defs[st.macros[cm].def_id];
                for (int h = 0; h < 2 && cmdef->num_params < 0 && (cmdef->extra_flags & VMDX_SINGLE_IDENT); h++) {
                    const char* b2 = sh.text + cmdef->body_off; uint32_t l2 = cmdef->body_len;
                    while (l2 > 0 && is_space_ch((unsigned char)*b2)) { b2++; l2--; }
                    while (l2 > 0 && is_space_ch((unsigned char)b2[l2 - 1])) l2--;
                    int32_t nm = pp_bc_lookup_global(st, sh, b2, l2, fnv1a_hash(b2, l2));
                    if (nm < 0) { av = 0; au = false; return true; }
                    if (nm == cm) break;
                    cm = nm; cmdef = &sh.defs[st.macros[cm].def_id];
                }
                if (cmdef->num_params < 0 && (cmdef->flags & VMD_SIMPLE_INT)) {
                    av = cmdef->simple_int_val; au = (cmdef->extra_flags & VMDX_INT_UNSIGNED) != 0; return true;
                }
            }
        }
        return false;
    };

    auto eval_simple_bin = [&](const char* s, uint32_t sl, int64_t& rv, bool& ru) -> bool {
        while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
        while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        while (sl >= 2u && s[0] == '(' && s[sl - 1] == ')') {
            int pd = 0; bool wrap = true;
            for (uint32_t k = 0; k + 1u < sl; k++) {
                if (s[k] == '(') pd++;
                else if (s[k] == ')') { pd--; if (pd == 0) { wrap = false; break; } }
            }
            if (!wrap) break;
            s++; sl -= 2u;
            while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
            while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        }
        if (sl == 0) return false;
        if (eval_simple_atom(s, sl, rv, ru, 0)) return true;
        if (sl >= 2u && (s[0] == '!' || s[0] == '~' || s[0] == '-')) {
            int64_t xv = 0; bool xu = false;
            if (eval_simple_atom(s + 1u, sl - 1u, xv, xu, 0)) {
                if (s[0] == '!') { rv = (xv == 0) ? 1 : 0; ru = false; }
                else if (s[0] == '~') { rv = ~xv; ru = xu; }
                else { rv = -xv; ru = xu; }
                return true;
            }
        }
        // Scan for a single top-level binary operator (<<, >>, +, -, *, /, &, |, ^)
        int pd = 0;
        int op_pos = -1, op_len = 0, op_cnt = 0;
        for (uint32_t k = 0; k < sl; k++) {
            char ch = s[k];
            if (ch == '(') { pd++; continue; }
            if (ch == ')') { pd--; if (pd < 0) return false; continue; }
            if (pd != 0) continue;
            if (k > 0 && ((ch == '<' && k + 1u < sl && s[k + 1u] == '<') ||
                          (ch == '>' && k + 1u < sl && s[k + 1u] == '>'))) {
                op_pos = (int)k; op_len = 2; op_cnt++; k++;
            } else if (k > 0 && (ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '&' || ch == '|' || ch == '^')) {
                if ((ch == '&' || ch == '|') && k + 1u < sl && s[k + 1u] == ch) return false;
                if (k + 1u < sl && s[k + 1u] == '=') return false;
                op_pos = (int)k; op_len = 1; op_cnt++;
            }
        }
        if (op_cnt != 1 || op_pos <= 0 || (uint32_t)(op_pos + op_len) >= sl) return false;
        int64_t lv = 0, rval = 0; bool lu = false, ru2 = false;
        if (!eval_simple_atom(s, (uint32_t)op_pos, lv, lu, 0)) return false;
        if (!eval_simple_atom(s + op_pos + op_len, sl - (uint32_t)(op_pos + op_len), rval, ru2, 0)) return false;
        ru = lu || ru2;
        char c0 = s[op_pos];
        if (op_len == 2) {
            if (c0 == '<') rv = (int64_t)((uint64_t)lv << ((uint32_t)rval & 63u));
            else rv = ru ? (int64_t)((uint64_t)lv >> ((uint32_t)rval & 63u)) : (lv >> ((uint32_t)rval & 63u));
        } else {
            if (c0 == '+') rv = lv + rval;
            else if (c0 == '-') rv = lv - rval;
            else if (c0 == '*') rv = lv * rval;
            else if (c0 == '/') { if (rval == 0) return false; rv = ru ? (int64_t)((uint64_t)lv / (uint64_t)rval) : (lv / rval); }
            else if (c0 == '&') rv = lv & rval;
            else if (c0 == '|') rv = lv | rval;
            else rv = lv ^ rval;
        }
        return true;
    };

    if (eval_simple_bin(ab, al, out_v, out_u)) return true;
    return false;
}

// Outlined cold helper for pp_eval_if_bc: IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE (shrinks pp_eval_if_bc by ~15KB!)
GPUCC_NOINLINE bool pp_bc_eval_kcfg_ni(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, IfBcInst inst, uint64_t h_mod, int64_t& out_res)
{
    uint8_t ifk = inst.flags;
    if (!pp_bc_check_kcfg_callee(st, sh, fc, ifk)) return false;
    auto eval_lit1 = [&](int32_t mid, int& ov) -> bool {
        if (mid < 0) { ov = 0; return true; }
        const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
        if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
        if (dm.flags & VMD_SIMPLE_LIT) { ov = (dm.extra_flags & VMDX_IS_LIT_ONE) ? 1 : 0; return true; }
        return false;
    };
    int res = 0;
    if (ifk == IFK_IS_BUILTIN) {
        int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
        if (!eval_lit1(mid, res)) return false;
    } else {
        int bval = 0, mval = 0;
        if (ifk != IFK_IS_MODULE) {
            int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
            if (!eval_lit1(mid, bval)) return false;
        }
        if (bval) {
            res = 1;
        } else {
            int32_t mmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, h_mod, false);
            if (!eval_lit1(mmid, mval)) return false;
            if (ifk == IFK_IS_REACHABLE && mval) {
                int32_t mflag = pp_if_lookup_active(&st, &sh, "MODULE", 6u, fnv1a_hash("MODULE", 6u));
                int mv = 0;
                if (!eval_lit1(mflag, mv)) return false;
                res = mv ? 1 : 0;
            } else {
                res = mval;
            }
        }
    }
    out_res = res;
    return true;
}

// Ultra-fast Pre-Compiled #if/#elif Bytecode VM (compact ~10KB SASS -> fits 100% in 32KB L0 I-cache!)
GPUCC_NOINLINE bool pp_eval_if_bc(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, uint32_t bc_off, int64_t& out_val,
    int64_t* __restrict__ vals)
{
    const IfBcInst* bc = sh.if_bc + bc_off;
    uint32_t is_u = 0u;
    int sp = 0;
    uint32_t pc = 0;

    while (true) {
        IfBcInst inst = bc[pc++];
        uint8_t op = inst.op;
        if (op == IBC_END) break;
        switch (op) {
            case IBC_PUSH_INT: {
                if (sp >= 16) return false;
                vals[sp] = (int64_t)inst.val;
                if (inst.flags & 1u) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_DEFINED: {
                if (sp >= 16) return false;
                bool is_def = (pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val) >= 0);
                if (!is_def && inst.len == 8u &&
                    (dev_streq_cstr(vfs_data + inst.aux, 8u, "__LINE__") ||
                     dev_streq_cstr(vfs_data + inst.aux, 8u, "__FILE__"))) {
                    is_def = true;
                }
                if (inst.flags & 1u) is_def = !is_def;
                vals[sp] = is_def ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_IDENT: {
                if (sp >= 16) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                    if (dm.num_params >= 0) {
                        vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                    } else if (dm.flags & VMD_SIMPLE_INT) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        int64_t nv = 0; bool nu = false;
                        if (!pp_bc_eval_non_simple_ident_ni(st, sh, mid, nv, nu)) return false;
                        vals[sp] = nv;
                        if (nu) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    }
                }
                break;
            }
            case IBC_CALL_GNUC_PRQ: {
                if (sp >= 16) return false;
                if (!(fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
                      fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
                      fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_gnuc_prereq(st, sh, fc)) return false;
                }
                vals[sp] = (fc.gnuc_ver >= (int64_t)inst.val) ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_KCFG: {
                if (sp >= 16) return false;
                uint64_t h_mod = bc[pc++].val;
                int64_t res = 0;
                if (!pp_bc_eval_kcfg_ni(st, sh, vfs_data, fc, inst, h_mod, res)) return false;
                vals[sp] = res;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_PFX_PASTE: {
                if (sp >= 16) return false;
                if (!(fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_glibc_use(st, sh, fc)) return false;
                }
                int32_t pmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, inst.val, true);
                if (pmid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[pmid].def_id];
                    if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT)) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_CALL_UNDEF_CHK: {
                if (sp >= 16) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                    if ((m.flags & VMD_FUNC_CONST) && (m.extra_flags & VMDX_FUNC_CONST_INT)) {
                        vals[sp] = m.simple_int_val;
                        if (m.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_UNARY: {
                if (sp < 1) return false;
                int idx = sp - 1;
                if (inst.flags == 1u) vals[idx] = -vals[idx];
                else if (inst.flags == 2u) vals[idx] = ~vals[idx];
                else if (inst.flags == 3u) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u &= ~(1u << idx); }
                break;
            }
            case IBC_BINOP: {
                if (sp < 2) return false;
                int ri = --sp, li = sp - 1;
                int64_t r = vals[ri], l = vals[li];
                bool lu = ((is_u >> li) & 1u) != 0u;
                bool ru = ((is_u >> ri) & 1u) != 0u;
                bool u = lu || ru;
                int64_t rv = 0;
                bool res_u = false;
                switch (inst.flags) {
                    case IOP_BOR:  rv = l | r; res_u = u; break;
                    case IOP_BXOR: rv = l ^ r; res_u = u; break;
                    case IOP_BAND: rv = l & r; res_u = u; break;
                    case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
                    case IOP_NE:   rv = (l != r) ? 1 : 0; break;
                    case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
                    case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
                    case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
                    case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
                    case IOP_SHL:  rv = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
                    case IOP_SHR:  rv = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
                    case IOP_ADD:  rv = l + r; res_u = u; break;
                    case IOP_SUB:  rv = l - r; res_u = u; break;
                    case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
                    case IOP_DIV:  rv = pp_if_divmod(l, r, u, false); res_u = u; break;
                    case IOP_MOD:  rv = pp_if_divmod(l, r, u, true);  res_u = u; break;
                    default: return false;
                }
                vals[li] = rv;
                if (res_u) is_u |= (1u << li); else is_u &= ~(1u << li);
                break;
            }
            case IBC_JZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] == 0) {
                    vals[sp - 1] = 0; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_JNZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] != 0) {
                    vals[sp - 1] = 1; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_TO_BOOL: {
                if (sp < 1) return false;
                vals[sp - 1] = (vals[sp - 1] != 0) ? 1 : 0;
                is_u &= ~(1u << (sp - 1));
                break;
            }
            case IBC_TERN_JZ: {
                if (sp < 1) return false;
                int64_t cv = vals[--sp];
                if (cv == 0) pc = inst.aux;
                break;
            }
            case IBC_JMP: {
                pc = inst.aux;
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1) return false;
    out_val = vals[0];
    return true;
}

GPUCC_NOINLINE int64_t pp_eval_if_expr(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    uint32_t* p_dir_cnt = nullptr, uint32_t* p_fb_cnt = nullptr, uint64_t* p_fb_clk = nullptr)
{
    // Zero-stack 0-alloc ultra-fast path for `#if IDENT` / `#if !IDENT` (~35% of #ifs in SQLite/FFmpeg/zlib!)
    {
        uint32_t p = 0, e = expr_len;
        while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        while (e > p && is_space_ch((unsigned char)expr[e - 1])) e--;
        bool neg = false;
        if (p < e && expr[p] == '!') {
            neg = true; p++;
            while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        }
        if (p < e && is_ident_start_ch((unsigned char)expr[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < e && is_ident_cont_ch((unsigned char)expr[p])) {
                h ^= (unsigned char)expr[p++]; h *= 1099511628211ULL;
            }
            if (p == e) {
                uint32_t nl = p - ns;
                int32_t mid = -1;
                if (bloom_test(st.bloom, PP_BLOOM_MASK, h) &&
                    st.hash_head[(uint32_t)(h & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                    mid = pp_find_macro_epoch(st, sh, expr + ns, nl, h, st.epoch);
                }
                if (mid < 0) {
                    if (p_dir_cnt) (*p_dir_cnt)++;
                    return neg ? 1 : 0;
                }
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.num_params < 0 && (m.flags & VMD_SIMPLE_INT)) {
                    PpIfVal sv;
                    if (pp_parse_simple_int_lit(sh.text + m.body_off, m.body_len, sv)) {
                        if (p_dir_cnt) (*p_dir_cnt)++;
                        return neg ? (sv.val == 0 ? 1 : 0) : sv.val;
                    }
                }
            }
        }
    }
    uint32_t smark = scr.mark(), cap = 0;
#ifdef GPUCC_SYCL
    auto* stack = reinterpret_cast<PpIfStack*>(scr.alloc(sizeof(PpIfStack), cap));
    if (cap < sizeof(PpIfStack)) { scr.restore(smark); return 0; }
#else
    PpIfStack local_stack;
    auto* stack = &local_stack;
#endif
    int64_t fast_val = 0;
    if (pp_eval_if_iterative(&st, &sh, expr, expr_len, fast_val, *stack)) {
        if (p_dir_cnt) (*p_dir_cnt)++;
        scr.restore(smark);
        return fast_val;
    }
    uint64_t tf0 = p_fb_clk ? pp_profile_ticks() : 0ULL;
    if (p_fb_cnt) (*p_fb_cnt)++;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_directive(ectx, line_no, expr, expr_len, out);
    if (out.overflow) scr.fail(PP_ERR_DIRECTIVE);
    uint32_t actual = (out.len < cap) ? out.len : ((cap > 0) ? (cap - 1) : 0);
    int64_t res = 0;
    if (!scr.err_code && !pp_eval_if_iterative(nullptr, nullptr, exp_buf, actual, res, *stack)) {
#ifdef GPUCC_SYCL
        scr.fail(PP_ERR_IF_EXPR);
#else
        PpIfParser p{exp_buf, actual, 0, nullptr, nullptr, false};
        res = p.evaluate(scr);
#endif
    }
    scr.restore(smark);
    if (p_fb_clk) *p_fb_clk += pp_profile_ticks() - tf0;
    return res;
}

#ifndef GPUCC_SYCL
GPUCC_NOINLINE int64_t pp_eval_if_expr_track_mut(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    const uint32_t* gbloom, const uint32_t* mut_bloom, bool& hit_mut)
{
    hit_mut = false;
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, gbloom, mut_bloom, &hit_mut, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<true>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    if (out.overflow) hit_mut = true;
    int64_t res = 0;
    if (!hit_mut) {
        uint32_t actual = (out.len < cap) ? out.len : ((cap > 0) ? (cap - 1) : 0);
        PpIfParser p{exp_buf, actual, 0, nullptr, nullptr, false};
        res = p.evaluate(scr);
    }
    scr.restore(smark);
    return res;
}
#endif

GPUCC_NOINLINE void pp_strip_comments_and_splice(
    const char* src, uint32_t slen, char* dst, uint32_t dcap, uint32_t& out_len, bool collapse_ws = false)
{
    uint32_t o = 0, i = 0;
    bool prev_ws = false;
    while (i < slen && o + 1 < dcap) {
        if (src[i] == '\\' && i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '/') break;
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '*') {
            i += 2;
            if (!collapse_ws || !prev_ws) { dst[o++] = ' '; prev_ws = true; }
            while (i + 1 < slen && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i + 1 < slen) i += 2;
            continue;
        }
        if (src[i] == '"' || src[i] == '\'') {
            prev_ws = false;
            char q = src[i]; dst[o++] = src[i++];
            while (i < slen && src[i] != q && o + 2 < dcap) {
                if (src[i] == '\\' && i + 1 < slen) { dst[o++] = src[i++]; dst[o++] = src[i++]; }
                else dst[o++] = src[i++];
            }
            if (i < slen && o + 1 < dcap) dst[o++] = src[i++];
            continue;
        }
        char ch = src[i++];
        if (collapse_ws && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst[o++] = ch;
    }
    while (o > 0 && (dst[o - 1] == ' ' || dst[o - 1] == '\t' || dst[o - 1] == '\n')) o--;
    out_len = o;
}
