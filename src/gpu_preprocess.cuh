#pragma once
#include "gpu_pp_vfs.cuh"
#include "gpu_pp_skeleton.cuh"

#ifdef GPUCC_SYCL
#include "gpu_pp_sycl.hpp"
#else
__global__ void k_pp_build_template(
    GpuVfs vfs, PpVfsShared sh,
    PpTuState* __restrict__ d_tmpl_state,
    char* __restrict__ d_scr, uint32_t scr_sz,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* __restrict__ d_tmpl_chunks,
    uint32_t max_tmpl_chunks,
    uint32_t* __restrict__ d_tmpl_nchunks,
    uint32_t* __restrict__ d_tmpl_fids)
{
    __shared__ PpIncFrame inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t   if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ int64_t    s_if_vals[16];
    PpScratch scr{d_scr, 0, scr_sz};
    uint32_t nc = 0;
    run_pp_skeleton_one(0, -1, true, vfs, sh, d_tmpl_state[0], scr,
                        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_file_pure_guard,
                        d_predef_ids, num_predefs, d_tmpl_chunks, max_tmpl_chunks, nc,
                        inc_stk, if_endif_stk, d_tmpl_fids, false, nullptr, {}, s_if_vals);
    *d_tmpl_nchunks = nc;
}

// Pass 0.5a: Mark every macro #define'd or #undef'd outside template files into d_mut_bloom!
// Also detect if any non-guarded template file is #include'd from outside (conservative soundness).
__global__ void k_vfs_mark_mutable_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const PpTuState* __restrict__ d_tmpl_state,
    uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_reinc_tmpl)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    bool in_tmpl = (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) != 0;
    if (in_tmpl) return;

    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if (d.kind == DIR_UNDEF && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    } else if ((d.kind == DIR_INCLUDE || d.kind == DIR_INCLUDE_NEXT) && d.resolved_fid >= 0) {
        uint32_t tf = (uint32_t)d.resolved_fid;
        if ((d_tmpl_fids[tf >> 5] & (1u << (tf & 31))) &&
            !(d_tmpl_state[0].pragma_once[tf >> 5] & (1u << (tf & 31)))) {
            atomicOr(d_reinc_tmpl + (tf >> 5), 1u << (tf & 31));
        }
    }
}

__global__ void k_vfs_mark_reinc_tmpl_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_reinc_tmpl,
    uint32_t* __restrict__ d_mut_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (!(d_reinc_tmpl[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31)))) return;
    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if (d.kind == DIR_UNDEF && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    }
}

// Pass 0.5b: Parallel fold of DIR_IFDEF / DIR_IFNDEF whose symbol is immutable across all non-template files!
__global__ void k_vfs_fold_tmpl_ifdefs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_if_list,
    uint32_t* __restrict__ d_num_ifs,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) return;

    VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_IFDEF || d.kind == DIR_IFNDEF) {
        if (d.arg_len > 0 && !bloom_test_ldg(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash)) {
            const PpTuState& ts = d_tmpl_state[0];
            bool is_def = (bloom_test(ts.bloom, PP_BLOOM_MASK, d.arg_hash) &&
                           pp_find_macro_epoch(ts, sh, vfs.d_data + d.arg_off, d.arg_len, d.arg_hash, ts.epoch) >= 0);
            bool cond = (d.kind == DIR_IFDEF) ? is_def : !is_def;
            d.kind = cond ? DIR_IF_1 : DIR_IF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    } else if (d.kind == DIR_IF || d.kind == DIR_ELIF) {
        uint32_t pos = atomicAdd(d_num_ifs, 1u);
        d_if_list[pos] = did;
    }
}

// Pass 0.5c: Zero-divergence work-stealing evaluator folding template-pure #if/#elif (e.g. IS_ENABLED(CONFIG_*))!
__global__ __launch_bounds__(1, 16) void k_vfs_fold_tmpl_ifs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_mut_bloom,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    uint32_t* __restrict__ d_next_if,
    char* __restrict__ d_scr_all,
    uint32_t scr_per_worker,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scr_all + (size_t)wid * scr_per_worker, 0, scr_per_worker};
    const PpTuState& ts = d_tmpl_state[0];

    while (true) {
        uint32_t slot = atomicAdd(d_next_if, 1u);
        if (slot >= num_ifs) break;
        uint32_t did = d_if_list[slot];
        VfsDirEntry& d = d_dirs[did];
        int32_t fid = d_owner_fid[did];
        if (fid < 0) continue;

        const VfsFileEntry& f = vfs.d_files[fid];
        const char* s = vfs.d_data + f.data_off;
        uint32_t b_re = d.global_end - f.data_off;
        if (b_re > f.data_len) b_re = f.data_len;
        uint32_t dp = (d.global_hash - f.data_off) + 1;
        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
        uint32_t rest_e = b_re;
        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
        uint32_t rlen = (rest_e > dp) ? (rest_e - dp) : 0;

        scr.reset();
        uint32_t cap = 0;
        char* cl = scr.alloc(rlen + 32, cap);
        uint32_t cln = 0;
        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);

        bool hit_mut = false;
        int64_t val = pp_eval_if_expr_track_mut(ts, sh, vfs, fid, (d.global_nl - d_fbase_nl[fid]) + 1,
                                                cl, cln, scr, d_gbloom, d_mut_bloom, hit_mut);
        if (!hit_mut && !scr.err_code) {
            if (d.kind == DIR_IF) d.kind = (val != 0) ? DIR_IF_1 : DIR_IF_0;
            else if (d.kind == DIR_ELIF) d.kind = (val != 0) ? DIR_ELIF_1 : DIR_ELIF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    }
}

// Pass 0.5d: Parallel #if/#elif -> 16-byte Bytecode Compiler (runs ONCE across 82 SMs in <0.2ms!)
struct IfBcCompiler {
    const char* data;
    uint32_t    p;
    uint32_t    end;
    IfBcInst*   out;
    uint32_t    cnt;
    uint32_t    cap;
    bool        ok;

    __device__ void skip_ws() {
        while (p < end) {
            char c = data[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { p++; continue; }
            if (c == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
            if (c == '/' && p + 1 < end && data[p + 1] == '/') { p = end; break; }
            if (c == '/' && p + 1 < end && data[p + 1] == '*') {
                p += 2;
                while (p + 1 < end && !(data[p] == '*' && data[p + 1] == '/')) p++;
                if (p + 1 < end) p += 2;
                else { ok = false; break; }
                continue;
            }
            break;
        }
    }

    __device__ uint32_t emit(uint8_t op, uint8_t flags = 0, uint64_t val = 0, uint32_t aux = 0, uint16_t len = 0) {
        if (cnt >= cap) { ok = false; return 0; }
        uint32_t idx = cnt++;
        out[idx] = {val, aux, len, op, flags};
        return idx;
    }

    __device__ bool match_op(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > end) return false;
        for (uint32_t i = 0; i < olen; i++) if (data[p + i] != op[i]) return false;
        if (olen == 1u) {
            char c = op[0], nx = (p + 1 < end) ? data[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
        }
        p += olen;
        return true;
    }

    __device__ void parse_expr(int depth) {
        if (!ok || depth > 12) { ok = false; return; }
        parse_ternary(depth);
    }

    __device__ void parse_primary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        unsigned char c = (unsigned char)data[p];
        if (c == '(') {
            p++;
            parse_expr(depth + 1);
            skip_ws();
            if (p >= end || data[p] != ')') { ok = false; return; }
            p++;
            return;
        }
        if (c == '\'') {
            p++;
            int64_t cv = 0;
            if (p < end && data[p] == '\\') {
                p++;
                if (p >= end) { ok = false; return; }
                cv = (int64_t)decode_escape_char(data, p, end);
            } else if (p < end && data[p] != '\'') {
                cv = (unsigned char)data[p++];
            } else { ok = false; return; }
            if (p >= end || data[p] != '\'') { ok = false; return; }
            p++;
            emit(IBC_PUSH_INT, 0u, (uint64_t)cv);
            return;
        }
        if (is_digit_ch(c)) {
            uint64_t v = 0; bool is_u = false;
            if (c == '0' && p + 1 < end && (data[p + 1] == 'x' || data[p + 1] == 'X')) {
                p += 2;
                while (p < end && is_xdigit_ch((unsigned char)data[p])) {
                    char ch = data[p++];
                    uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (c == '0' && p + 1 < end && (data[p + 1] == 'b' || data[p + 1] == 'B')) {
                p += 2;
                while (p < end && (data[p] == '0' || data[p] == '1')) v = (v << 1) | (data[p++] - '0');
            } else if (c == '0') {
                p++;
                while (p < end && data[p] >= '0' && data[p] <= '7') v = (v << 3) | (data[p++] - '0');
            } else {
                while (p < end && is_digit_ch((unsigned char)data[p])) v = v * 10ULL + (data[p++] - '0');
            }
            while (p < end && (data[p] == 'u' || data[p] == 'U' || data[p] == 'l' || data[p] == 'L')) {
                if (data[p] == 'u' || data[p] == 'U') is_u = true;
                p++;
            }
            if (p < end && is_ident_cont_ch((unsigned char)data[p])) { ok = false; return; }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            emit(IBC_PUSH_INT, is_u ? 1u : 0u, v);
            return;
        }
        if (is_ident_start_ch(c)) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                h ^= (unsigned char)data[p++]; h *= 1099511628211ULL;
            }
            if (p < end && data[p] == '\\') { ok = false; return; } // line-spliced ident
            uint32_t nl = p - ns;
            if (nl > 65535u) { ok = false; return; }
            if (nl == 7u && c == 'd' && dev_streq_cstr(data + ns, 7u, "defined")) {
                skip_ws();
                bool par = false;
                if (p < end && data[p] == '(') { par = true; p++; skip_ws(); }
                if (p >= end || !is_ident_start_ch((unsigned char)data[p])) { ok = false; return; }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                    mh ^= (unsigned char)data[p++]; mh *= 1099511628211ULL;
                }
                if (p < end && data[p] == '\\') { ok = false; return; }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p >= end || data[p] != ')') { ok = false; return; } p++; }
                if (ml == 0 || ml > 65535u) { ok = false; return; }
                emit(IBC_PUSH_DEFINED, 0u, mh, ms, (uint16_t)ml);
                return;
            }
            if (c == '_' && nl >= 8u && data[ns + 1] == '_' &&
                ((nl == 8u && (dev_streq_cstr(data + ns, 8u, "__LINE__") || dev_streq_cstr(data + ns, 8u, "__FILE__"))) ||
                 (nl == 11u && dev_streq_cstr(data + ns, 11u, "__COUNTER__")))) {
                ok = false; return;
            }
            skip_ws();
            if (p < end && data[p] == '(') {
                uint32_t arg_s = ++p;
                int pd = 1;
                while (p < end && pd > 0) {
                    char ch = data[p];
                    if (ch == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
                    if (ch == '"' || ch == '\'' || ch == '\\' || ch == '/') { ok = false; return; }
                    if (ch == '(') pd++;
                    else if (ch == ')') pd--;
                    p++;
                }
                if (pd != 0) { ok = false; return; }
                uint32_t arg_e = p - 1u;

                // 1) __GNUC_PREREQ(maj, min)
                if (nl == 13u && dev_streq_cstr(data + ns, 13u, "__GNUC_PREREQ")) {
                    uint32_t comma = arg_e;
                    for (uint32_t q = arg_s; q < arg_e; q++) if (data[q] == ',') { comma = q; break; }
                    if (comma < arg_e) {
                        PpIfVal majv, minv;
                        if (pp_parse_simple_int_lit(data + arg_s, comma - arg_s, majv) &&
                            pp_parse_simple_int_lit(data + comma + 1u, arg_e - (comma + 1u), minv)) {
                            uint64_t ver = (uint64_t)((majv.val << 16) + minv.val);
                            emit(IBC_CALL_GNUC_PRQ, 0u, ver);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 2) Linux kconfig IS_ENABLED / IS_BUILTIN / IS_MODULE / IS_REACHABLE(OPT)
                uint8_t kcfg = 0;
                if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_ENABLED")) kcfg = IFK_IS_ENABLED;
                else if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_BUILTIN")) kcfg = IFK_IS_BUILTIN;
                else if (nl == 9u && dev_streq_cstr(data + ns, 9u, "IS_MODULE")) kcfg = IFK_IS_MODULE;
                else if (nl == 12u && dev_streq_cstr(data + ns, 12u, "IS_REACHABLE")) kcfg = IFK_IS_REACHABLE;
                if (kcfg) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t oh = 14695981039346656037ULL;
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            oh ^= ch; oh *= 1099511628211ULL;
                        }
                        if (all_id) {
                            uint64_t mh = oh;
                            const char sfx[7] = {'_','M','O','D','U','L','E'};
                            for (int q = 0; q < 7; q++) { mh ^= (unsigned char)sfx[q]; mh *= 1099511628211ULL; }
                            emit(IBC_CALL_KCFG, kcfg, oh, as, (uint16_t)al);
                            emit(IBC_ARG_HASH2, 0u, mh);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 3) glibc __GLIBC_USE(F)
                if (nl == 11u && dev_streq_cstr(data + ns, 11u, "__GLIBC_USE")) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t ph = 14695981039346656037ULL;
                        const char pfx[12] = {'_','_','G','L','I','B','C','_','U','S','E','_'};
                        for (int q = 0; q < 12; q++) { ph ^= (unsigned char)pfx[q]; ph *= 1099511628211ULL; }
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            ph ^= ch; ph *= 1099511628211ULL;
                        }
                        if (all_id) {
                            emit(IBC_CALL_PFX_PASTE, 0u, ph, as, (uint16_t)al);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 4) Other function-like call (e.g. __glibc_has_attribute(...), __glibc_clang_prereq(...), __has_builtin(...)):
                // emits IBC_CALL_UNDEF_CHK -> resolves in O(1) if undefined or VMDX_FUNC_CONST_INT, else clean fallback!
                emit(IBC_CALL_UNDEF_CHK, 0u, h, ns, (uint16_t)nl);
                return;
            }
            emit(IBC_PUSH_IDENT, 0u, h, ns, (uint16_t)nl);
            return;
        }
        ok = false;
    }

    __device__ void parse_unary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        char c = data[p];
        if (c == '+') { p++; parse_unary(depth + 1); return; }
        if (c == '-') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 1u); return; }
        if (c == '~') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 2u); return; }
        if (c == '!' && (p + 1 >= end || data[p + 1] != '=')) {
            p++;
            uint32_t before = cnt;
            parse_unary(depth + 1);
            // Fuse `!defined(X)` into single IBC_PUSH_DEFINED(flags^1)!
            if (ok && cnt == before + 1u && out[before].op == IBC_PUSH_DEFINED) {
                out[before].flags ^= 1u;
            } else {
                emit(IBC_UNARY, 3u);
            }
            return;
        }
        parse_primary(depth);
    }
    __device__ void parse_mul(int d) {
        parse_unary(d);
        while (ok) {
            if (match_op("*", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MUL); }
            else if (match_op("/", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_DIV); }
            else if (match_op("%", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MOD); }
            else break;
        }
    }
    __device__ void parse_add(int d) {
        parse_mul(d);
        while (ok) {
            if (match_op("+", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_ADD); }
            else if (match_op("-", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_SUB); }
            else break;
        }
    }
    __device__ void parse_shift(int d) {
        parse_add(d);
        while (ok) {
            if (match_op("<<", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHL); }
            else if (match_op(">>", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHR); }
            else break;
        }
    }
    __device__ void parse_rel(int d) {
        parse_shift(d);
        while (ok) {
            if (match_op("<=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_LE); }
            else if (match_op(">=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_GE); }
            else if (match_op("<", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_LT); }
            else if (match_op(">", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_GT); }
            else break;
        }
    }
    __device__ void parse_eq(int d) {
        parse_rel(d);
        while (ok) {
            if (match_op("==", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_EQ); }
            else if (match_op("!=", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_NE); }
            else break;
        }
    }
    __device__ void parse_bitand(int d) { parse_eq(d); while (ok && match_op("&", 1)) { parse_eq(d); emit(IBC_BINOP, IOP_BAND); } }
    __device__ void parse_bitxor(int d) { parse_bitand(d); while (ok && match_op("^", 1)) { parse_bitand(d); emit(IBC_BINOP, IOP_BXOR); } }
    __device__ void parse_bitor(int d)  { parse_bitxor(d); while (ok && match_op("|", 1)) { parse_bitxor(d); emit(IBC_BINOP, IOP_BOR); } }
    __device__ void parse_land(int d) {
        parse_bitor(d);
        while (ok && match_op("&&", 2)) {
            uint32_t jz = emit(IBC_JZ_KEEP);
            parse_bitor(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jz].aux = cnt;
        }
    }
    __device__ void parse_lor(int d) {
        parse_land(d);
        while (ok && match_op("||", 2)) {
            uint32_t jnz = emit(IBC_JNZ_KEEP);
            parse_land(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jnz].aux = cnt;
        }
    }
    __device__ void parse_ternary(int d) {
        parse_lor(d);
        if (ok && match_op("?", 1)) {
            uint32_t jz = emit(IBC_TERN_JZ);
            parse_expr(d + 1);
            if (!ok || !match_op(":", 1)) { ok = false; return; }
            uint32_t jmp = emit(IBC_JMP);
            if (ok) out[jz].aux = cnt;
            parse_ternary(d + 1);
            if (ok) out[jmp].aux = cnt;
        }
    }
};

__global__ void k_vfs_compile_ifs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    IfBcInst* __restrict__ d_if_bc,
    uint32_t* __restrict__ d_bc_bump,
    uint32_t max_if_bc)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ifs) return;
    uint32_t did = d_if_list[idx];
    VfsDirEntry& d = d_dirs[did];
    if (d.kind != DIR_IF && d.kind != DIR_ELIF) return;
    if (d.arg_len == 0 || d.arg_off + d.arg_len > vfs.data_size) return;

    IfBcInst tmp[48];
    IfBcCompiler comp{vfs.d_data, d.arg_off, d.arg_off + d.arg_len, tmp, 0u, 47u, true};
    comp.parse_expr(0);
    comp.skip_ws();
    if (!comp.ok || comp.p != comp.end || comp.cnt == 0) return;
    tmp[comp.cnt++] = {0ULL, 0u, 0u, IBC_END, 0u};

    uint32_t base = atomicAdd(d_bc_bump, comp.cnt);
    if (base + comp.cnt > max_if_bc) return;
    for (uint32_t k = 0; k < comp.cnt; k++) d_if_bc[base + k] = tmp[k];
    d.macro_def_id = base;
}

// Vectorized 240 GB/s template/PCH clone into all TUs in wave (1 block per TU!)
__global__ void k_pp_clone_template(
    const PpTuState* __restrict__ d_tmpl,
    const PpTuState* __restrict__ d_pch_states,
    const int8_t* __restrict__ d_tu_pch_id,
    PpTuState* __restrict__ d_states,
    uint32_t num_tus,
    uint32_t once_words,
    const uint32_t* __restrict__ d_tu_list = nullptr)
{
    uint32_t idx = blockIdx.x;
    if (idx >= num_tus) return;
    uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;
    int8_t pid = d_tu_pch_id ? d_tu_pch_id[tu] : -1;
    const PpTuState& src = (pid >= 0 && d_pch_states) ? d_pch_states[(uint32_t)pid] : d_tmpl[0];
    PpTuState& dst = d_states[tu];

    // Copy hash_head (uint4 vectorized)
    uint32_t h8 = src.hash_cap >> 3;
    const uint4* hs = (const uint4*)src.hash_head;
    uint4*       hd = (uint4*)dst.hash_head;
    for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

    // Copy active PpMacroVer entries (16B each == uint4!)
    uint32_t nm = src.num_macros;
    const uint4* ms = (const uint4*)src.macros;
    uint4*       md = (uint4*)dst.macros;
    for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

    // Copy 16KB Bloom filter (uint4 vectorized)
    uint32_t b4 = PP_BLOOM_WORDS >> 2;
    const uint4* bs = (const uint4*)src.bloom;
    uint4*       bd = (uint4*)dst.bloom;
    for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

    // Copy pragma_once bitset
    for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) dst.pragma_once[i] = src.pragma_once[i];

    if (threadIdx.x == 0) {
        dst.num_macros = src.num_macros;
        dst.epoch      = src.epoch;
        dst.err_code   = 0;
    }
}

// Save built PCH PpTuState snapshots into persistent cache (1 block per PCH!)
__global__ void k_pp_save_pch_states(
    const PpTuState* __restrict__ d_src_states,
    PpTuState* __restrict__ d_pch_states,
    uint32_t num_pchs,
    uint32_t once_words)
{
    uint32_t k = blockIdx.x;
    if (k >= num_pchs) return;
    const PpTuState& src = d_src_states[k];
    PpTuState& dst = d_pch_states[k];

    uint32_t h8 = src.hash_cap >> 3;
    const uint4* hs = (const uint4*)src.hash_head;
    uint4*       hd = (uint4*)dst.hash_head;
    for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

    uint32_t nm = (src.num_macros < dst.max_macros) ? src.num_macros : dst.max_macros;
    const uint4* ms = (const uint4*)src.macros;
    uint4*       md = (uint4*)dst.macros;
    for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

    uint32_t b4 = PP_BLOOM_WORDS >> 2;
    const uint4* bs = (const uint4*)src.bloom;
    uint4*       bd = (uint4*)dst.bloom;
    for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

    for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) dst.pragma_once[i] = src.pragma_once[i];

    if (threadIdx.x == 0) {
        dst.num_macros = nm;
        dst.epoch      = src.epoch;
        dst.err_code   = src.err_code;
    }
}

// Zero-recursion fast resolver for common computed `#include MACRO` patterns
// (1) Linux `#include TRACE_INCLUDE(TRACE_INCLUDE_FILE)` (2) `#include SINGLE_OBJ_MACRO` -> `"..."` or `<...>`
// Returns true and sets out_target if resolved soundly, else false (cleanly aborts to k_pp_skeleton).
__device__ __noinline__ bool pp_try_resolve_computed_inc_fast(
    const GpuVfs& vfs, const PpVfsShared& sh, const PpTuState& st,
    int32_t cur_fid, const VfsDirEntry& dir, uint32_t f_data_off, uint32_t f_len,
    bool is_next, int32_t& out_target)
{
    const char* s = vfs.d_data + f_data_off;
    uint32_t rel_end = dir.global_end - f_data_off;
    if (rel_end > f_len) rel_end = f_len;
    uint32_t dp = (dir.global_hash - f_data_off) + 1u;
    while (dp < rel_end && (s[dp] == ' ' || s[dp] == '\t')) dp++;
    while (dp < rel_end && is_ident_cont_ch((unsigned char)s[dp])) dp++;
    uint32_t pe = rel_end;
    while (pe > dp && (s[pe - 1] == '\n' || s[pe - 1] == '\r' || s[pe - 1] == ' ' || s[pe - 1] == '\t')) pe--;
    while (dp < pe && (s[dp] == ' ' || s[dp] == '\t')) dp++;
    if (dp >= pe) return false;
    // Reject comments or line splices conservatively
    for (uint32_t q = dp; q < pe; q++) if (s[q] == '/' || s[q] == '\\') return false;
    uint32_t elen = pe - dp;
    const char* expr = s + dp;

    // Pattern 1: Linux `TRACE_INCLUDE(TRACE_INCLUDE_FILE)`
    if (elen == 33u && dev_streq_cstr(expr, 33u, "TRACE_INCLUDE(TRACE_INCLUDE_FILE)")) {
        int32_t m_ti = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE", 13u, fnv1a_hash("TRACE_INCLUDE", 13u));
        int32_t m_ti2 = pp_bc_lookup_global(st, sh, "__TRACE_INCLUDE", 15u, fnv1a_hash("__TRACE_INCLUDE", 15u));
        int32_t m_tif = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE_FILE", 18u, fnv1a_hash("TRACE_INCLUDE_FILE", 18u));
        if (m_ti < 0 || m_ti2 < 0 || m_tif < 0) return false;
        const VfsMacroDef& d_ti = sh.defs[st.macros[m_ti].def_id];
        const VfsMacroDef& d_ti2 = sh.defs[st.macros[m_ti2].def_id];
        if (d_ti.num_params != 1 || d_ti2.num_params != 1) return false;
        const char* b_ti = sh.text + d_ti.body_off;
        uint32_t bl_ti = d_ti.body_len;
        while (bl_ti > 0 && is_space_ch((unsigned char)*b_ti)) { b_ti++; bl_ti--; }
        while (bl_ti > 0 && is_space_ch((unsigned char)b_ti[bl_ti - 1])) bl_ti--;
        if (bl_ti != 23u || !dev_streq_cstr(b_ti, 23u, "__TRACE_INCLUDE(system)")) return false;

        // Resolve TRACE_INCLUDE_FILE (follow up to 3 single-ident aliases, e.g. TRACE_INCLUDE_FILE -> TRACE_SYSTEM -> sched)
        int32_t cur_m = m_tif;
        const char* sys_s = nullptr;
        uint32_t sys_l = 0u;
        for (int hop = 0; hop < 4; hop++) {
            const VfsMacroDef& dm = sh.defs[st.macros[cur_m].def_id];
            if (dm.num_params >= 0) return false;
            const char* b = sh.text + dm.body_off;
            uint32_t bl = dm.body_len;
            while (bl > 0 && is_space_ch((unsigned char)*b)) { b++; bl--; }
            while (bl > 0 && is_space_ch((unsigned char)b[bl - 1])) bl--;
            if (bl == 0) return false;
            if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                int32_t nm = pp_bc_lookup_global(st, sh, b, bl, fnv1a_hash(b, bl));
                if (nm >= 0 && nm != cur_m && sh.defs[st.macros[nm].def_id].num_params < 0) { cur_m = nm; continue; }
            }
            // Verify simple path/ident token (no nested macros)
            for (uint32_t q = 0; q < bl; q++) {
                unsigned char ch = (unsigned char)b[q];
                if (!is_ident_cont_ch(ch) && ch != '/' && ch != '-' && ch != '.') return false;
            }
            sys_s = b; sys_l = bl;
            break;
        }
        if (!sys_s || sys_l == 0 || sys_l > 128u) return false;

        const char* b2 = sh.text + d_ti2.body_off;
        uint32_t bl2 = d_ti2.body_len;
        while (bl2 > 0 && is_space_ch((unsigned char)*b2)) { b2++; bl2--; }
        while (bl2 > 0 && is_space_ch((unsigned char)b2[bl2 - 1])) bl2--;

        char path[256];
        uint32_t plen = 0u;
        bool quoted = false;
        if (bl2 == 23u && dev_streq_cstr(b2, 23u, "<trace/events/system.h>")) {
            const char* pfx = "trace/events/";
            for (uint32_t q = 0; q < 13u; q++) path[plen++] = pfx[q];
            for (uint32_t q = 0; q < sys_l; q++) path[plen++] = sys_s[q];
            path[plen++] = '.'; path[plen++] = 'h';
            quoted = false;
        } else if (bl2 == 40u && dev_streq_cstr(b2, 40u, "__stringify(TRACE_INCLUDE_PATH/system.h)")) {
            int32_t m_tip = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE_PATH", 18u, fnv1a_hash("TRACE_INCLUDE_PATH", 18u));
            if (m_tip < 0) return false;
            const VfsMacroDef& d_tip = sh.defs[st.macros[m_tip].def_id];
            if (d_tip.num_params >= 0) return false;
            const char* ps = sh.text + d_tip.body_off;
            uint32_t pl = d_tip.body_len;
            while (pl > 0 && is_space_ch((unsigned char)*ps)) { ps++; pl--; }
            while (pl > 0 && is_space_ch((unsigned char)ps[pl - 1])) pl--;
            if (pl == 0 || pl + sys_l + 6u >= 256u) return false;
            for (uint32_t q = 0; q < pl; ) {
                unsigned char ch = (unsigned char)ps[q];
                if (is_ident_start_ch(ch)) {
                    uint32_t j = q + 1;
                    while (j < pl && is_ident_cont_ch((unsigned char)ps[j])) j++;
                    if (pp_bc_lookup_global(st, sh, ps + q, j - q, fnv1a_hash(ps + q, j - q)) >= 0) return false;
                    q = j;
                } else if (ch == '/' || ch == '.' || ch == '-' || is_digit_ch(ch)) {
                    q++;
                } else {
                    return false;
                }
            }
            // Exact match to pp_expand_buffer: object-like TRACE_INCLUDE_PATH emits trailing ' ' before '/'
            for (uint32_t q = 0; q < pl; q++) path[plen++] = ps[q];
            path[plen++] = ' ';
            path[plen++] = '/';
            for (uint32_t q = 0; q < sys_l; q++) path[plen++] = sys_s[q];
            path[plen++] = '.'; path[plen++] = 'h';
            quoted = true;
        } else {
            return false;
        }
        out_target = vfs_resolve_include(vfs, cur_fid, path, plen, quoted, is_next);
        return true;
    }

    // Pattern 2: Single identifier object-like macro expanding to `"..."` or `<...>`
    if (is_ident_start_ch((unsigned char)expr[0])) {
        uint32_t q = 1;
        while (q < elen && is_ident_cont_ch((unsigned char)expr[q])) q++;
        if (q == elen) {
            int32_t mid = pp_bc_lookup_global(st, sh, expr, elen, fnv1a_hash(expr, elen));
            for (int hop = 0; hop < 4 && mid >= 0; hop++) {
                const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                if (dm.num_params >= 0) return false;
                const char* b = sh.text + dm.body_off;
                uint32_t bl = dm.body_len;
                while (bl > 0 && is_space_ch((unsigned char)*b)) { b++; bl--; }
                while (bl > 0 && is_space_ch((unsigned char)b[bl - 1])) bl--;
                if (bl >= 3u && ((b[0] == '"' && b[bl - 1] == '"') || (b[0] == '<' && b[bl - 1] == '>'))) {
                    bool quoted = (b[0] == '"');
                    out_target = vfs_resolve_include(vfs, cur_fid, b + 1, bl - 2u, quoted, is_next);
                    return true;
                }
                if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                    int32_t nm = pp_bc_lookup_global(st, sh, b, bl, fnv1a_hash(b, bl));
                    if (nm >= 0 && nm != mid) { mid = nm; continue; }
                }
                break;
            }
        }
    }
    return false;
}

// Outlined cold helper for unbalanced-paren continuation scan (keeps k_pp_skeleton_fast hot loop tiny!)
__device__ __noinline__ int pp_scan_paren_bal(const char* s, uint32_t len, int bal, uint32_t& out_close_pos) {
    out_close_pos = UINT32_MAX;
    bool in_lcom = false, in_bcom = false, in_str = false, in_chr = false;
    for (uint32_t p = 0; p < len; p++) {
        char ch = s[p];
        if (in_lcom) { if (ch == '\n') in_lcom = false; continue; }
        if (in_bcom) { if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p++; } continue; }
        if (in_str || in_chr) {
            if (ch == '\\' && p + 1 < len) { p++; continue; }
            if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
            continue;
        }
        if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p++; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p++; continue; }
        if (ch == '"') { in_str = true; continue; }
        if (ch == '\'') { in_chr = true; continue; }
        if (ch == '(') { bal++; }
        else if (ch == ')') {
            if (bal > 0) {
                bal--;
                if (bal == 0 && out_close_pos == UINT32_MAX) {
                    uint32_t q = p + 1;
                    while (q < len && s[q] != '\n') q++;
                    if (q < len) q++;
                    out_close_pos = q;
                    return 0;
                }
            }
        }
    }
    return bal;
}

// 32-lane warp-parallel dep verification for cached p1hdr headers!
__device__ __forceinline__ bool pp_verify_deps_warp(
    uint32_t lane, const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    bool ok = true;
    uint32_t hmask = st.hash_cap - 1u;
    for (uint32_t k = lane; k < dc; k += 32u) {
        if (!ok) continue;
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        ok = false; break;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) { ok = false; continue; }
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) ok = false;
        }
    }
    return __all_sync(0xFFFFFFFFu, ok);
}

// Outlined cold Pass 1 recording helpers (keeps k_pp_skeleton_fast main directive loop <40KB for 32KB L0 I-cache!)
__device__ __forceinline__ void pp_rec_push_dep_h(
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, uint64_t dh, uint32_t ddid)
{
    if (!rec_ok) return;
    for (uint32_t k = 0; k < rec_ndeps; k++) {
        if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
    }
    if (rec_ndeps < max_deps) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
    else rec_ok = false;
}

__device__ __noinline__ void pp_rec_if_bc_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const char* vfs_data,
    const PpIfFastCache& if_fc, uint32_t bc_off, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok)
{
    const IfBcInst* bc = sh.if_bc + bc_off;
    for (uint32_t q = 0; rec_ok; q++) {
        IfBcInst bi = bc[q];
        if (bi.op == IBC_END) break;
        if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK) {
            int32_t mid = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (mid >= 0) {
                const VfsMacroDef& dm = sh.defs[lst.macros[mid].def_id];
                if (bi.op == IBC_PUSH_IDENT && dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT)) rec_ok = false;
                else if (lst.macros[mid].def_epoch <= rec_entry_epoch)
                    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[mid].def_id);
            } else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
        } else if (bi.op == IBC_CALL_GNUC_PRQ) {
            if (if_fc.mid_gnuc >= 0 && lst.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc].def_id].name_hash, lst.macros[if_fc.mid_gnuc].def_id);
            if (if_fc.mid_gnuc_minor >= 0 && lst.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc_minor].def_id].name_hash, lst.macros[if_fc.mid_gnuc_minor].def_id);
        } else if (bi.op == IBC_CALL_KCFG) {
            uint64_t h_mod = bc[++q].val;
            int32_t m1 = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
            int32_t m2 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, h_mod, false);
            if (m2 >= 0) { if (lst.macros[m2].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, lst.macros[m2].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, UINT32_MAX);
            if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
        } else if (bi.op == IBC_CALL_PFX_PASTE) {
            int32_t m1 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, bi.val, true);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
        }
    }
}

__device__ __noinline__ bool pp_check_if_fb_cache_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpIfFbCache& iffb, uint32_t b_idx,
    bool rec_this_if, bool rec_child_inc, bool rec_had_undef, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, bool& out_cond)
{
    if (!iffb.state) return false;
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t sl = b_idx * 2u + w;
        if (ld_acquire_u32(iffb.state + sl) != 2u) continue;
        PpIfFbMeta fm = iffb.meta[sl];
        if (pp_verify_dep_list_serial(lst, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) {
            out_cond = (fm.res_bool != 0);
            if (rec_this_if) {
                if (rec_child_inc || rec_had_undef) rec_ok = false;
                else {
                    for (uint32_t dk_i = 0; dk_i < fm.dep_cnt && rec_ok; dk_i++) {
                        HdrCacheDep dp = iffb.deps[fm.dep_off + dk_i];
                        if (dp.def_id == UINT32_MAX) {
                            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
                        } else {
                            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
                            uint16_t tag = (uint16_t)(dp.hash >> 32);
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(lst.macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                                    if (raw.y <= rec_entry_epoch)
                                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                                    break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                }
            }
            return true;
        }
    }
    return false;
}

__device__ __noinline__ bool pp_rec_child_p1_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpP1HdrCache& p1h,
    int32_t target, uint64_t guard_hash, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps,
    bool& rec_ok, bool& rec_had_undef)
{
    PpP1HdrMeta tm = p1h.meta[target];
    uint32_t tdc = tm.dep_cnt & 0x7FFFFFFFu;
    if (!pp_verify_dep_list_serial(lst, sh, p1h.deps, tm.dep_off, tdc)) return false;
    if (tm.dep_cnt & 0x80000000u) rec_had_undef = true;
    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, guard_hash, UINT32_MAX);
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t dk_i = 0; dk_i < tdc && rec_ok; dk_i++) {
        HdrCacheDep dp = p1h.deps[tm.dep_off + dk_i];
        if (dp.def_id == UINT32_MAX) {
            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
        } else {
            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
            uint16_t tag = (uint16_t)(dp.hash >> 32);
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(lst.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                    if (raw.y <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
        }
    }
    return true;
}

__device__ __noinline__ void pp_commit_p1hdr_ni(
    PpP1HdrCache p1h, int32_t rec_fid, const PpP1Act* rec_acts, uint32_t rec_nacts,
    const HdrCacheDep* rec_deps, uint32_t rec_ndeps, bool rec_had_undef)
{
    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
        p1h.meta[rec_fid] = {aoff, rec_nacts, doff, rec_ndeps | (rec_had_undef ? 0x80000000u : 0u)};
        __threadfence();
        st_release_u32(p1h.state + rec_fid, 2u);
        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
    } else {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
}

// ============================================================
// ULTRA-LEAN Pass 1 Fast Kernel (~30KB SASS vs 608KB! ZERO macro-expander bloat!
// 32-lane Warp-Parallel p1hdr DEF+CHUNK Batch Replay + Dep-Verified IfFbCache!)
// Any TU hitting computed #include MACRO or uncached #if fallback cleanly aborts to k_pp_skeleton!
// ============================================================
__global__ __launch_bounds__(32, 2) void k_pp_skeleton_fast(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t* d_p1_prof,
    PpP1HdrCache p1h,
    PpIfFbCache iffb,
    uint32_t once_words,
    uint32_t* __restrict__ d_fb_tus,
    uint32_t* __restrict__ d_num_fb,
    uint32_t* __restrict__ d_fb_diag = nullptr)
{
    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ int64_t              s_if_vals[16];
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ uint32_t             s_tu;
    __shared__ uint32_t             s_ctrl[8]; // [0]=inc_sp, [1]=nchunks, [2]=epoch, [3]=num_macros, [4]=err_code, [5]=abort_fb, [6]=pending_push_fid, [7]=warp_dep_ok

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t tu = s_tu;
        if (tu >= num_tus) break;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);
        if (!use_shash) {
            if (lane == 0) d_fb_tus[atomicAdd(d_num_fb, 1u)] = tu;
            __syncwarp();
            continue;
        }

        // 100% coalesced uint4 SMEM load
        {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
            }
        }
        __syncwarp();

        PpTuState lst = g_st;
        lst.hash_head = s_hash_head;
        lst.bloom     = s_bloom;
        if (use_sonce) lst.pragma_once = s_once;
        PpChunk* my_chunks = d_chunks + (size_t)tu * max_chunks_per_tu;
        int32_t  root_fid  = d_tus[tu].vfs_file_id;
        uint32_t chunk_lim = (max_chunks_per_tu > 0) ? (max_chunks_per_tu - 1u) : 0u;
        uint32_t hmask     = lst.hash_cap - 1u;

        // Per-TU scalar state (lane 0 owns during scalar mode; synced across warp via s_ctrl)
        uint64_t t_tu0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
        uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0;
        uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0;
        int      inc_sp = 0, if_sp = 0;
        uint32_t nchunks = 0, total_includes = 0;
        PpIfFastCache if_fc;
        if_fc.init();

        int      cont_pbal   = 0;
        int32_t  cont_fid    = -1;
        uint32_t cont_leader = UINT32_MAX;
        uint32_t cont_bytes  = 0;

        int32_t      rec_fid         = -1;
        int          rec_sp          = -1;
        int          rec_entry_if_sp = 0;
        uint32_t     rec_entry_epoch = 0;
        uint32_t     rec_smark       = 0;
        PpP1Act*     rec_acts        = nullptr;
        HdrCacheDep* rec_deps        = nullptr;
        uint32_t     rec_nacts       = 0;
        uint32_t     rec_ndeps       = 0;
        bool         rec_ok          = false;
        bool         rec_child_inc   = false;
        bool         rec_had_undef   = false;
        bool         rec_retry_child = false;
        static constexpr uint32_t P1_MAX_REC_ACTS = 4096u;
        static constexpr uint32_t P1_MAX_REC_DEPS = 192u;

        auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
            if (!rec_ok) return;
            if (rec_nacts < P1_MAX_REC_ACTS) rec_acts[rec_nacts++] = {w0, w1, w2};
            else rec_ok = false;
        };
        auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
            if (!rec_ok) return;
            for (uint32_t k = 0; k < rec_ndeps; k++) {
                if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
            }
            if (rec_ndeps < P1_MAX_REC_DEPS) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
            else rec_ok = false;
        };
        auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
            if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
            uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : chunk_lim;
            if (nchunks < limit) {
                PpChunk& c = my_chunks[nchunks++];
                c.tu_id = tu; c.file_id = fid; c.src_off = global_off; c.src_len = len;
                c.line_start = lstart; c.epoch = lst.epoch; c.flags = cflags; c.dir_id = cache_did;
            } else {
                scr.fail(PP_ERR_CHUNKS);
            }
        };
        auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
            if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
            const char* fdata = vfs.d_data + fr.data_off;
            if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                uint32_t close_rel = UINT32_MAX;
                int nbal = pp_scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, close_rel);
                if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                    for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                    rel_s += close_rel;
                    cur_did = UINT32_MAX; gflags = 0;
                    if (rel_s >= rel_e) return;
                } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = nbal;
                    cont_bytes += (rel_e - rel_s);
                    return;
                } else {
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                }
            }
            uint32_t prev_nc = nchunks;
            {
                uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
                bool is_hdr = (fr.file_id >= 0 && fr.file_id != root_fid);
                if (is_hdr && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
            }
            if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc && ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                PpChunk& lc = my_chunks[nchunks - 1];
                if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                    int b = (int)(gflags >> 4);
                    if (b == 0 || b >= 15) {
                        uint32_t dummy_close = UINT32_MAX;
                        b = pp_scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, dummy_close);
                        if (dummy_close != UINT32_MAX) {
                            uint32_t pos = dummy_close; b = 0;
                            while (pos < lc.src_len) {
                                uint32_t sub_c = UINT32_MAX;
                                b = pp_scan_paren_bal(vfs.d_data + lc.src_off + pos, lc.src_len - pos, 0, sub_c);
                                if (sub_c == UINT32_MAX) break;
                                pos += sub_c; b = 0;
                            }
                        }
                    }
                    if (b > 0) {
                        lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                        lc.dir_id = UINT32_MAX;
                        cont_pbal = b; cont_fid = fr.file_id; cont_leader = nchunks - 1; cont_bytes = lc.src_len;
                    }
                }
            }
            if (rec_ok && inc_sp - 1 == rec_sp && nchunks > prev_nc) {
                const PpChunk& ec = my_chunks[nchunks - 1];
                if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                    uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                    uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                    rec_push_act(w0, ec.dir_id, w2);
                } else {
                    rec_ok = false;
                }
            }
        };
        auto push_file_scalar = [&](int32_t fid, bool warp_checked_hit = false) {
            if (inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
                int same_cnt = 0;
                for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == fid) same_cnt++;
                if (same_cnt >= 2) { scr.fail(PP_ERR_INCLUDE_DEPTH); return; }
                total_includes++;
                const VfsFileEntry& f = vfs.d_files[fid];
                uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
                if (p1h.state && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                    uint32_t st_h = ld_acquire_u32(p1h.state + fid);
                    if (st_h == 2u) {
                        PpP1HdrMeta meta = p1h.meta[fid];
                        uint32_t dc = meta.dep_cnt & 0x7FFFFFFFu;
                        if (warp_checked_hit || pp_verify_dep_list_serial(lst, sh, p1h.deps, meta.dep_off, dc)) {
                            if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                            if (meta.act_cnt > 0) {
                                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt};
                            }
                            return;
                        }
                    } else if (st_h == 0u && rec_fid < 0 && (de - ds) >= 2u && atomicCAS(p1h.state + fid, 0u, 1u) == 0u) {
                        rec_smark = scr.mark();
                        uint32_t acap = 0, dcap = 0;
                        rec_acts = (PpP1Act*)scr.alloc_up_to(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                        rec_deps = (HdrCacheDep*)scr.alloc_up_to(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                        if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                            rec_fid = fid; rec_sp = inc_sp; rec_entry_if_sp = if_sp; rec_entry_epoch = lst.epoch;
                            rec_nacts = 0; rec_ndeps = 0; rec_ok = true; rec_child_inc = false; rec_had_undef = false; rec_retry_child = false;
                        } else {
                            scr.restore(rec_smark);
                            st_release_u32(p1h.state + fid, 3u);
                        }
                    }
                }
                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u};
            } else {
                scr.fail(PP_ERR_INCLUDE_DEPTH);
            }
        };

        if (lane == 0) {
            scr.reset();
            bool skip_tmpl = (d_tu_pch_id && d_tu_pch_id[tu] >= 0);
            if (!skip_tmpl && sh.tmpl_pp_len > 0) emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
            push_file_scalar(root_fid);
            s_ctrl[0] = (uint32_t)inc_sp;
            s_ctrl[1] = nchunks;
            s_ctrl[2] = lst.epoch;
            s_ctrl[3] = lst.num_macros;
            s_ctrl[4] = (uint32_t)lst.err_code;
            s_ctrl[5] = 0u; // abort_fb
            s_ctrl[6] = 0u; // warp_def_mode
        }
        __syncwarp();

        // Main warp-cooperative loop: uniform dispatch between Warp-Parallel p1hdr Replay, Warp-Parallel DIR_DEFINE Batch & Scalar VFS Directives!
        while (s_ctrl[0] > 0u && s_ctrl[5] == 0u) {
            int cur_sp = (int)s_ctrl[0];
            uint32_t top_aend = inc_stk[cur_sp - 1].act_end;

            if (s_ctrl[6] != 0u) {
                // ===== 32-LANE WARP-PARALLEL CONSECUTIVE DIR_DEFINE BATCH ENGINE (non-p1hdr files like sqlite3.c!) =====
                PpIncFrame& fr = inc_stk[cur_sp - 1];
                uint32_t didx   = fr.dir_idx;
                uint32_t dend   = fr.dir_end;
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                PpMacroVer* macros = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool first_batch = true;
                uint32_t last_did = UINT32_MAX;

                while (didx < dend) {
                    bool in_r = (didx + lane < dend);
                    VfsDirEntry d{};
                    bool is_def = false;
                    if (in_r) {
                        d = d_dirs[didx + lane];
                        is_def = (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX &&
                                  ((first_batch && lane == 0u) || (d.gap_flags & GAP_WS_ONLY)));
                    }
                    uint32_t non_def_m = __ballot_sync(0xFFFFFFFFu, !is_def);
                    uint32_t run = non_def_m ? (uint32_t)(__ffs(non_def_m) - 1) : 32u;
                    if (run < 2u) break;

                    uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                    bool active = (lane < run);
                    uint64_t nh = d.arg_hash;
                    uint32_t b  = (uint32_t)(nh & hmask);
                    uint16_t head = PP_HASH_EMPTY;
                    uint16_t tag  = (uint16_t)(nh >> 32);
                    bool bad_def = false;
                    if (active) {
                        head = s_hash_head[b];
                        if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                            uint16_t cur = head;
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                    bad_def = true; break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                    uint32_t bkey   = active ? b : (0x80000000u | lane);
                    uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                    uint32_t lt_m   = (1u << lane) - 1u;
                    bool dup_b      = active && ((same_b & lt_m) != 0u);
                    uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (!active) || bad_def || dup_b);
                    uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                    if (par_cnt == 0u || cur_nm + par_cnt > max_m) break;

                    if (lane < par_cnt) {
                        uint32_t ep  = cur_ep + 1u + lane;
                        uint32_t mid = cur_nm + lane;
                        *(uint4*)&macros[mid] = make_uint4(d.macro_def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                        s_hash_head[b] = (uint16_t)mid;
                        bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                    }
                    cur_ep += par_cnt;
                    cur_nm += par_cnt;
                    last_did = didx + par_cnt - 1u;
                    didx += par_cnt;
                    first_batch = false;
                    if (lane == 0 && d_p1_prof) {
                        t_def += clock64() - t0;
                        n_dirs_vis += par_cnt;
                    }
                    __syncwarp();
                    if (par_cnt < 32u) break;
                }
                if (lane == 0) {
                    if (last_did != UINT32_MAX) {
                        const VfsDirEntry& ld = d_dirs[last_did];
                        uint32_t rel_end = ld.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (ld.end_global_nl - fr.base_nl) + 1u;
                        fr.dir_idx = didx;
                    } else {
                        // Collision on very first define -> install serially so scalar loop makes progress!
                        uint32_t cur_did = fr.dir_idx++;
                        const VfsDirEntry& d0 = d_dirs[cur_did];
                        uint32_t rel_end = d0.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (d0.end_global_nl - fr.base_nl) + 1u;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm;
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        pp_install_macro_def(lst, sh, d0.macro_def_id, d0.arg_hash);
                        if (d_p1_prof) { t_def += clock64() - td0; n_dirs_vis++; }
                        cur_ep = lst.epoch; cur_nm = lst.num_macros;
                    }
                    lst.epoch = cur_ep; lst.num_macros = cur_nm;
                    s_ctrl[2] = cur_ep;
                    s_ctrl[3] = cur_nm;
                    s_ctrl[6] = 0u;
                }
                __syncwarp();
                continue;
            }

            if (top_aend > 0u) {
                // ===== 32-LANE WARP-PARALLEL p1hdr REPLAY ENGINE =====
                uint32_t aidx   = inc_stk[cur_sp - 1].act_idx;
                uint32_t aend   = top_aend;
                int32_t  rfid   = inc_stk[cur_sp - 1].file_id;
                uint32_t cur_nc = s_ctrl[1];
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                const PpP1Act* acts = p1h.acts;
                PpMacroVer* macros  = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool pushed_child = false;

                while (aidx < aend) {
                    // Coalesced 32-lane uint4 load of up to 32 consecutive PpP1Acts!
                    bool in_r = (aidx + lane < aend);
                    PpP1Act act = in_r ? acts[aidx + lane] : PpP1Act{0ULL, 0u, 0xF0000000u};
                    uint8_t ak  = in_r ? (uint8_t)(act.w2 >> 28) : 255u;
                    bool is_par = (ak == P1ACT_DEF || ak == P1ACT_CHUNK);
                    uint32_t non_par_m = __ballot_sync(0xFFFFFFFFu, !is_par);
                    uint32_t run = non_par_m ? (uint32_t)(__ffs(non_par_m) - 1) : 32u;

                    if (run >= 2u) {
                        uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        bool is_def = (lane < run && ak == P1ACT_DEF);
                        uint64_t nh = act.w0;
                        uint32_t b  = (uint32_t)(nh & hmask);
                        uint16_t head = PP_HASH_EMPTY;
                        uint16_t tag  = (uint16_t)(nh >> 32);
                        bool bad_def = false;
                        if (is_def) {
                            head = s_hash_head[b];
                            if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                                // Parallel chain tag check: rejects 99.998% of Bloom FPs without sh.defs loads!
                                uint16_t cur = head;
                                while (cur != PP_HASH_EMPTY) {
                                    uint4 raw = *(const uint4*)(macros + cur);
                                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                        bad_def = true; break;
                                    }
                                    cur = (uint16_t)(raw.w & 0xFFFFu);
                                }
                            }
                        }
                        // Intra-batch hash-bucket collision check via Ampere __match_any_sync!
                        uint32_t bkey   = is_def ? b : (0x80000000u | lane);
                        uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                        uint32_t lt_m   = (1u << lane) - 1u;
                        bool dup_b      = is_def && ((same_b & lt_m) != 0u);
                        uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (lane >= run) || bad_def || dup_b);
                        uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                        if (par_cnt >= 1u) {
                            uint32_t def_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_DEF);
                            uint32_t chk_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_CHUNK);
                            uint32_t tot_d = (uint32_t)__popc(def_m);
                            uint32_t tot_c = (uint32_t)__popc(chk_m);
                            if (cur_nm + tot_d <= max_m) {
                                uint32_t d_bef = (uint32_t)__popc(def_m & lt_m);
                                uint32_t c_bef = (uint32_t)__popc(chk_m & lt_m);
                                if (lane < par_cnt && ak == P1ACT_DEF) {
                                    uint32_t ep  = cur_ep + 1u + d_bef;
                                    uint32_t mid = cur_nm + d_bef;
                                    *(uint4*)&macros[mid] = make_uint4(act.w1, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                                    s_hash_head[b] = (uint16_t)mid;
                                    bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                                } else if (lane < par_cnt && ak == P1ACT_CHUNK) {
                                    uint32_t cidx = cur_nc + c_bef;
                                    if (cidx < chunk_lim) {
                                        PpChunk& c = my_chunks[cidx];
                                        c.tu_id      = tu;
                                        c.file_id    = rfid;
                                        c.src_off    = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                                        c.src_len    = (uint32_t)(act.w0 >> 32);
                                        c.line_start = act.w2 & 0xFFFFFFu;
                                        c.epoch      = cur_ep + d_bef;
                                        c.flags      = (act.w2 >> 24) & 0xFu;
                                        c.dir_id     = act.w1;
                                    }
                                }
                                cur_ep += tot_d;
                                cur_nm += tot_d;
                                if (cur_nc + tot_c <= chunk_lim) cur_nc += tot_c;
                                else { cur_nc = chunk_lim; if (lane == 0) scr.fail(PP_ERR_CHUNKS); }
                                aidx += par_cnt;
                                if (lane == 0 && d_p1_prof && tot_d > 0u) t_def += clock64() - t0;
                                __syncwarp();
                                continue;
                            }
                        }
                    }

                    // Scalar fallback for 1 action at `aidx` (P1ACT_INC, P1ACT_UNDEF, P1ACT_PRAGMA_PACK, or colliding DEF)
                    uint8_t ak0 = (uint8_t)(__shfl_sync(0xFFFFFFFFu, (uint32_t)ak, 0));
                    if (ak0 == P1ACT_INC) {
                        int32_t target = (int32_t)(uint32_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)act.w0, 0);
                        uint32_t w2_0  = __shfl_sync(0xFFFFFFFFu, act.w2, 0);
                        bool pre_verified = ((w2_0 & (1u << 27)) != 0u);
                        uint32_t need_push = 0u;
                        uint32_t p1_ready  = 0u;
                        uint32_t dep_off = 0u, dep_cnt = 0u;
                        uint64_t ti0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (d_p1_prof) n_inc_vis++;
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            if (pre_verified && !(lst.pragma_once[word] & bit)) {
                                // Parent p1hdr deps ALREADY proved target guard absent & all target deps match!
                                // Zero guard lookup, zero redundant warp dep-check!
                                if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                need_push = 2u; // 2 = push directly with warp_checked_hit=true!
                            } else if (!(lst.pragma_once[word] & bit)) {
                                const VfsFileEntry& tf = vfs.d_files[target];
                                bool guarded = (tf.guard_hash != 0 &&
                                                pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                                if (guarded) {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                } else {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                    need_push = 1u;
                                    if (p1h.state && cont_pbal == 0 && target >= 0 && target != root_fid && d_file_pure_guard[target] &&
                                        ld_acquire_u32(p1h.state + target) == 2u) {
                                        PpP1HdrMeta meta = p1h.meta[target];
                                        p1_ready = 1u; dep_off = meta.dep_off; dep_cnt = meta.dep_cnt & 0x7FFFFFFFu;
                                    }
                                }
                            }
                        }
                        need_push = __shfl_sync(0xFFFFFFFFu, need_push, 0);
                        aidx++;
                        if (need_push) {
                            bool dep_ok = (need_push == 2u);
                            if (!dep_ok) {
                                p1_ready = __shfl_sync(0xFFFFFFFFu, p1_ready, 0);
                                if (p1_ready) {
                                    dep_off = __shfl_sync(0xFFFFFFFFu, dep_off, 0);
                                    dep_cnt = __shfl_sync(0xFFFFFFFFu, dep_cnt, 0);
                                    dep_ok = (dep_cnt == 0u) ? true : pp_verify_deps_warp(lane, lst, sh, p1h.deps, dep_off, dep_cnt);
                                }
                            }
                            if (lane == 0) {
                                inc_stk[cur_sp - 1].act_idx = aidx;
                                push_file_scalar(target, dep_ok);
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                s_ctrl[0] = (uint32_t)inc_sp;
                                s_ctrl[1] = nchunks;
                                s_ctrl[2] = lst.epoch;
                                s_ctrl[3] = lst.num_macros;
                            }
                            __syncwarp();
                            pushed_child = true;
                            break;
                        } else {
                            if (lane == 0 && d_p1_prof) t_inc += clock64() - ti0;
                        }
                    } else {
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (ak0 == P1ACT_DEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_install_macro_def(lst, sh, act.w1, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_CHUNK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, (act.w2 >> 24) & 0xFu, act.w1);
                            } else if (ak0 == P1ACT_UNDEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_undef_macro(lst, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_PRAGMA_PACK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                            }
                            cur_ep = lst.epoch; cur_nm = lst.num_macros; cur_nc = nchunks;
                        }
                        cur_ep = __shfl_sync(0xFFFFFFFFu, cur_ep, 0);
                        cur_nm = __shfl_sync(0xFFFFFFFFu, cur_nm, 0);
                        cur_nc = __shfl_sync(0xFFFFFFFFu, cur_nc, 0);
                        aidx++;
                        __syncwarp();
                    }
                }
                if (!pushed_child) {
                    if (lane == 0) {
                        inc_sp--;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                        s_ctrl[0] = (uint32_t)inc_sp;
                        s_ctrl[1] = nchunks;
                        s_ctrl[2] = lst.epoch;
                        s_ctrl[3] = lst.num_macros;
                    }
                    __syncwarp();
                }
                continue;
            }

            // ===== SCALAR VFS DIRECTIVE LOOP (lane 0 runs until inc_sp==0, top becomes p1hdr, or fallback abort) =====
            if (lane == 0) {
                bool abort_fb = false;
                uint32_t fb_reason = 0u, fb_dir = 0u, fb_st = 0u;
                while (inc_sp > 0 && inc_stk[inc_sp - 1].act_end == 0u) {
                    PpIncFrame& fr = inc_stk[inc_sp - 1];
                    if (fr.dir_idx >= fr.dir_end) {
                        if (fr.pos < fr.len) {
                            uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                            emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
                        }
                        if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
                        if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                            if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                                pp_commit_p1hdr_ni(p1h, rec_fid, rec_acts, rec_nacts, rec_deps, rec_ndeps, rec_had_undef);
                            } else {
                                st_release_u32(p1h.state + rec_fid, rec_retry_child ? 0u : 3u);
                            }
                            scr.restore(rec_smark);
                            rec_fid = -1; rec_sp = -1; rec_ok = false; rec_retry_child = false;
                        }
                        inc_sp--;
                        continue;
                    }

                    uint32_t cur_did = fr.dir_idx++;
                    const VfsDirEntry& dir = d_dirs[cur_did];
                    uint32_t rel_ls  = dir.global_start - fr.data_off;
                    uint32_t rel_end = dir.global_end   - fr.data_off;
                    if (rel_end > fr.len) rel_end = fr.len;
                    uint32_t line_start_no = (dir.global_nl - fr.base_nl) + 1;
                    uint32_t end_line_no   = (dir.end_global_nl - fr.base_nl) + 1;
                    uint8_t dk = dir.kind;
                    bool is_cond_dir = (dk >= DIR_IFDEF && dk <= DIR_ENDIF) || dk == DIR_ELIF_0 || dk == DIR_ELIF_1;

                    if (rel_ls > fr.pos) {
                        uint64_t tg0 = d_p1_prof ? clock64() : 0ULL;
                        if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
                        emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, is_cond_dir);
                        if (d_p1_prof) t_gap += clock64() - tg0;
                    }
                    fr.pos  = rel_end;
                    fr.line = end_line_no;
                    if (d_p1_prof) n_dirs_vis++;

                    if (dk == DIR_DEFINE) {
                        if (rec_fid < 0 && cont_pbal == 0 && dir.macro_def_id != UINT32_MAX &&
                            cur_did + 3u < fr.dir_end) {
                            const VfsDirEntry& d1 = d_dirs[cur_did + 1u];
                            const VfsDirEntry& d2 = d_dirs[cur_did + 2u];
                            if (d1.kind == DIR_DEFINE && (d1.gap_flags & GAP_WS_ONLY) && d1.macro_def_id != UINT32_MAX &&
                                d2.kind == DIR_DEFINE && (d2.gap_flags & GAP_WS_ONLY) && d2.macro_def_id != UINT32_MAX) {
                                fr.dir_idx = cur_did;
                                if (d_p1_prof) n_dirs_vis--; // will be counted in warp batch
                                s_ctrl[6] = 1u;
                                break;
                            }
                        }
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.macro_def_id != UINT32_MAX) {
                            pp_install_macro_def(lst, sh, dir.macro_def_id, dir.arg_hash);
                            if (rec_ok && inc_sp - 1 == rec_sp) {
                                rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_UNDEF) {
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.arg_len > 0) {
                            pp_undef_macro(lst, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                            if (rec_ok && inc_sp - 1 == rec_sp) {
                                rec_had_undef = true;
                                if (dir.arg_len < 0x1000000u) {
                                    rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                                } else rec_ok = false;
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
                        uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
                        if (d_p1_prof) n_inc_vis++;
                        int32_t target = dir.resolved_fid;
                        if (target == -2) {
                            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                            if (!pp_try_resolve_computed_inc_fast(vfs, sh, lst, fr.file_id, dir, fr.data_off, fr.len, dk == DIR_INCLUDE_NEXT, target)) {
                                // Rare complex computed `#include MACRO` -> cleanly abort TU to k_pp_skeleton slow path!
                                abort_fb = true; fb_reason = 1u; fb_dir = cur_did; fb_st = 0u;
                                break;
                            }
                        }
                        if (target < 0) {
                            // Re-evaluate computed names in the full expander
                            // before reporting an unresolved active include.
                            abort_fb = true; fb_reason = 1u; fb_dir = cur_did; fb_st = 0u;
                            break;
                        } else {
                            bool rec_here = (rec_ok && inc_sp - 1 == rec_sp);
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            const VfsFileEntry& tf = vfs.d_files[target];
                            bool already_once = ((lst.pragma_once[word] & bit) != 0u);
                            int32_t gmid = -1;
                            bool guarded = false;
                            if (!already_once && tf.guard_hash != 0) {
                                gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                guarded = (gmid >= 0);
                            }
                            if (already_once || guarded) {
                                if (guarded && d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                if (rec_here) {
                                    // 100% sound guard dep propagation: omit skipped pure-guard P1ACT_INC completely!
                                    if (d_file_pure_guard[target] && tf.guard_hash != 0) {
                                        if (already_once) {
                                            gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                        }
                                        if (gmid >= 0) {
                                            if (lst.macros[gmid].def_epoch <= rec_entry_epoch) {
                                                rec_push_dep(tf.guard_hash, lst.macros[gmid].def_id);
                                            }
                                        } else {
                                            rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                            rec_child_inc = true;
                                        }
                                    } else {
                                        rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                        rec_child_inc = true;
                                    }
                                }
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                continue;
                            }
                            if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                            bool pre_p1_hit = false;
                            if (rec_here) {
                                if (p1h.state && cont_pbal == 0 && !rec_had_undef && target != root_fid &&
                                    d_file_pure_guard[target] && tf.guard_hash != 0) {
                                    uint32_t tst = ld_acquire_u32(p1h.state + target);
                                    if (tst == 2u) {
                                        if (pp_rec_child_p1_deps_ni(lst, sh, p1h, target, tf.guard_hash, rec_entry_epoch,
                                                                    rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, rec_had_undef)) {
                                            pre_p1_hit = true;
                                        } else {
                                            rec_child_inc = true;
                                        }
                                    } else if (tst == 0u || tst == 1u) {
                                        uint32_t cds = d_fdir_start[target], cde = d_fdir_end[target];
                                        if (tst == 0u && (cde - cds) >= 2u) {
                                            st_release_u32(p1h.state + rec_fid, 0u);
                                            scr.restore(rec_smark);
                                            rec_fid = -1; rec_sp = -1; rec_ok = false; rec_retry_child = false;
                                            rec_here = false;
                                        } else {
                                            rec_child_inc = true;
                                            rec_retry_child = true;
                                        }
                                    } else {
                                        rec_child_inc = true;
                                    }
                                } else {
                                    rec_child_inc = true;
                                }
                                if (rec_here && rec_ok) {
                                    // Bit 27 = pre_verified child p1hdr (replay skips guard & warp dep check!)
                                    rec_push_act((uint64_t)(uint32_t)target, 0u,
                                                 ((uint32_t)P1ACT_INC << 28) | (pre_p1_hit ? (1u << 27) : 0u));
                                }
                            }
                            push_file_scalar(target, pre_p1_hit);
                        }
                        if (d_p1_prof) t_inc += clock64() - ti0;
                        continue;
                    }
                    if (dk == DIR_PRAGMA_ONCE) {
                        uint32_t word = (uint32_t)fr.file_id >> 5;
                        lst.pragma_once[word] |= (1u << ((uint32_t)fr.file_id & 31));
                        continue;
                    }
                    if (dk == DIR_PRAGMA_PACK) {
                        uint32_t plen = dir.global_end - dir.global_start;
                        emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, CHK_RAW_COPY_SAFE, UINT32_MAX);
                        if (rec_ok && inc_sp - 1 == rec_sp) {
                            if (line_start_no < 0x1000000u) {
                                rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                             (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                            } else rec_ok = false;
                        }
                        continue;
                    }
                    if (dk == DIR_ENDIF) {
                        if (if_sp > 0) if_sp--;
                        continue;
                    }
                    if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELSE) {
                        if (if_sp > 0) {
                            uint32_t end_i = if_endif_stk[--if_sp];
                            if (end_i < fr.dir_end) {
                                const VfsDirEntry& ed = d_dirs[end_i];
                                uint32_t er = ed.global_end - fr.data_off;
                                if (er > fr.len) er = fr.len;
                                fr.pos = er;
                                fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = end_i + 1;
                            }
                        }
                        continue;
                    }
                    if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
                        uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
                        uint32_t b_idx = cur_did;
                        uint32_t end_i = dir.endif_dir_idx;
                        bool taken = false;
                        while (b_idx < end_i && b_idx < fr.dir_end) {
                            const VfsDirEntry& bd = d_dirs[b_idx];
                            uint8_t bk = bd.kind;
                            bool cond = false;
                            if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                                cond = true;
                            } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                                cond = false;
                            } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF) {
                                int32_t mid = (bd.arg_len > 0)
                                              ? pp_bc_lookup_global(lst, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                                cond = (bk == DIR_IFDEF) ? (mid >= 0) : (mid < 0);
                                if (rec_ok && inc_sp - 1 == rec_sp) {
                                    bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                                    if (!is_own_guard) {
                                        if (rec_child_inc || rec_had_undef) rec_ok = false;
                                        else if (mid >= 0) { if (lst.macros[mid].def_epoch <= rec_entry_epoch) rec_push_dep(bd.arg_hash, lst.macros[mid].def_id); }
                                        else rec_push_dep(bd.arg_hash, UINT32_MAX);
                                    }
                                }
                            } else if (bk == DIR_IF || bk == DIR_ELIF) {
                                bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                                int64_t bc_val = 0;
                                if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                                    pp_eval_if_bc(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                                    cond = (bc_val != 0);
                                    if (d_p1_prof) n_if_dir++;
                                    if (rec_this_if) {
                                        if (rec_child_inc || rec_had_undef) rec_ok = false;
                                        else pp_rec_if_bc_deps_ni(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, rec_entry_epoch,
                                                                  rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok);
                                    }
                                } else {
                                    bool hit_fb_cache = pp_check_if_fb_cache_ni(
                                        lst, sh, iffb, b_idx, rec_this_if, rec_child_inc, rec_had_undef,
                                        rec_entry_epoch, rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, cond);
                                    if (hit_fb_cache) {
                                        if (d_p1_prof) n_if_dir++;
                                    } else {
                                        abort_fb = true;
                                        fb_reason = 2u;
                                        fb_dir = b_idx;
                                        fb_st = iffb.state ? ld_acquire_u32(iffb.state + b_idx * 2u) : 99u;
                                        break;
                                    }
                                }
                            }
                            if (cond) {
                                uint32_t b_re = bd.global_end - fr.data_off;
                                if (b_re > fr.len) b_re = fr.len;
                                fr.pos = b_re;
                                fr.line = (bd.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = b_idx + 1;
                                if (if_sp < (int)PP_MAX_IF_DEPTH) if_endif_stk[if_sp++] = end_i;
                                else scr.fail(PP_ERR_IF_DEPTH);
                                taken = true;
                                break;
                            }
                            uint32_t next_b = bd.alt_dir_idx;
                            if (next_b <= b_idx || next_b >= end_i) break;
                            b_idx = next_b;
                        }
                        if (abort_fb) break;
                        if (!taken && end_i < fr.dir_end) {
                            const VfsDirEntry& ed = d_dirs[end_i];
                            uint32_t er = ed.global_end - fr.data_off;
                            if (er > fr.len) er = fr.len;
                            fr.pos = er;
                            fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                            fr.dir_idx = end_i + 1;
                        }
                        if (d_p1_prof) t_if += clock64() - tif0;
                        continue;
                    }
                }
                if (abort_fb) {
                    if (rec_fid >= 0 && p1h.state) st_release_u32(p1h.state + rec_fid, 0u);
                    uint32_t fpos = atomicAdd(d_num_fb, 1u);
                    d_fb_tus[fpos] = tu;
                    if (d_fb_diag && fpos == 0u) {
                        d_fb_diag[0] = (uint32_t)root_fid;
                        d_fb_diag[1] = fb_reason;
                        d_fb_diag[2] = fb_dir;
                        d_fb_diag[3] = fb_st;
                    }
                    d_tu_chunk_counts[tu] = 0u;
                    s_ctrl[5] = 1u;
                } else {
                    s_ctrl[0] = (uint32_t)inc_sp;
                    s_ctrl[1] = nchunks;
                    s_ctrl[2] = lst.epoch;
                    s_ctrl[3] = lst.num_macros;
                    s_ctrl[4] = (uint32_t)lst.err_code;
                }
            }
            __syncwarp();
        }

        if (s_ctrl[5] != 0u) {
            continue; // Aborted to fallback list; host will re-clone and run k_pp_skeleton on this TU!
        }

        if (lane == 0) {
            if (rec_fid >= 0 && p1h.state) st_release_u32(p1h.state + rec_fid, 3u);
            emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
            d_tu_chunk_counts[tu]   = nchunks;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code ? lst.err_code : scr.err_code;
            if (d_p1_prof) {
                uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
                uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
                if (dt_kclk > old_mx) {
                    d_p1_prof[1]  = (uint32_t)root_fid;
                    d_p1_prof[2]  = (uint32_t)(t_gap >> 10);
                    d_p1_prof[3]  = (uint32_t)(t_def >> 10);
                    d_p1_prof[4]  = (uint32_t)(t_inc >> 10);
                    d_p1_prof[5]  = (uint32_t)(t_if >> 10);
                    d_p1_prof[6]  = n_dirs_vis;
                    d_p1_prof[7]  = n_gap_bytes;
                    d_p1_prof[8]  = nchunks;
                    d_p1_prof[9]  = n_if_dir;
                    d_p1_prof[10] = 0u;
                    d_p1_prof[11] = 0u;
                    d_p1_prof[12] = 0u;
                    d_p1_prof[13] = 0u;
                    d_p1_prof[14] = 0u;
                    d_p1_prof[15] = 0u;
                }
            }
        }
        __syncwarp();

        // 100% coalesced uint4 SMEM flush back to global d_states[tu] for Pass 2!
        {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
            }
        }
        __syncwarp();
    }
}

// Persistent work-stealing Pass 1 kernel (full fallback with computed #include & arbitrary #if expansion)
// 1 warp (32 lanes) per block: all 32 lanes coalesced-uint4 load/flush SMEM in ~0.001ms; lane 0 runs at 20-cycle SMEM latency!
__global__ __launch_bounds__(32, 2) void k_pp_skeleton(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    const int8_t* __restrict__ d_tu_pch_id = nullptr,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    uint32_t once_words = 0u,
    PpIfFbCache iffb = {},
    const uint32_t* __restrict__ d_tu_list = nullptr)
{
    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ int64_t              s_if_vals[16];
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ uint32_t             s_tu;

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t idx = s_tu;
        if (idx >= num_tus) break;
        uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);

        // 100% coalesced 16-byte uint4 load of hash_head + bloom + pragma_once into on-chip SMEM!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
        }
        __syncwarp();

        if (lane == 0) {
            PpTuState lst = g_st;
            if (use_shash) lst.hash_head = s_hash_head;
            lst.bloom = s_bloom;
            if (use_sonce) lst.pragma_once = s_once;
            scr.reset();
            uint32_t nc = 0;
            bool skip_tmpl = (d_tu_pch_id && d_tu_pch_id[tu] >= 0);
            run_pp_skeleton_one(tu, d_tus[tu].vfs_file_id, false, vfs, sh, lst, scr,
                                d_dirs, total_dirs, d_fdir_start, d_fdir_end, d_fbase_nl, d_file_pure_guard,
                                nullptr, 0,
                                d_chunks + (size_t)tu * max_chunks_per_tu, max_chunks_per_tu, nc,
                                inc_stk, if_endif_stk, nullptr, skip_tmpl, d_p1_prof, p1h, s_if_vals, iffb);
            d_tu_chunk_counts[tu]   = nc;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code ? lst.err_code : scr.err_code;
        }
        __syncwarp();

        // 100% coalesced 16-byte uint4 flush back to global d_states[tu] for Pass 2!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
        }
        __syncwarp();
    }
}

// ============================================================
// Pass 2: Single-Pass Parallel Macro Expansion + SMEM Bloom + uint4 Gather!
// ============================================================
__global__ void k_pp_compact_chunks(
    const PpChunk* __restrict__ d_raw_chunks,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_chunks_per_tu,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    const PpChunk* src = d_raw_chunks + (size_t)tu * max_chunks_per_tu;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_chunks[dst_base + i] = src[i];
    }
}

#include "gpu_pp_split.cuh"

// Source tag in d_chunk_stage_off (upper 32 bits):
//   0x00000000: offset inside d_stage_buf
//   STAGE_TAG_VFS    (0x80000000): raw copy directly from vfs.d_data + lo32
//   STAGE_TAG_HCACHE (0xA0000000): dependency-verified cached header expansion in hc.buf + lo32
//   STAGE_TAG_TMPL   (0xC0000000): cached template blob sh.tmpl_pp_buf + 0
static constexpr uint32_t STAGE_TAG_VFS    = 0x80000000u;
static constexpr uint32_t STAGE_TAG_HCACHE = 0xA0000000u;
static constexpr uint32_t STAGE_TAG_TMPL   = 0xC0000000u;

struct PpTile {
    uint32_t tu_id;
    uint32_t chunk_start;
    uint32_t chunk_end;
};

__device__ __forceinline__ bool pp_hash_is_active_epoch(
    const PpTuState& st, const PpVfsShared& sh, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return false;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            if (sh.defs[mv.def_id].name_hash == h) return true;
        }
        cur = mv.next;
    }
    return false;
}

__device__ __forceinline__ bool pp_validate_hdr_cache(
    const PpTuState& st, const PpVfsShared& sh, const uint32_t* s_bloom,
    const PpChunk& c, const HdrCacheMeta& m, const HdrCacheDep* all_deps)
{
    if (m.src_off != c.src_off || m.src_len != c.src_len || m.line_start != c.line_start) return false;
    uint32_t d0 = m.dep_off;
    uint32_t dc = m.dep_cnt;
    uint32_t hmask = st.hash_cap - 1u;
    uint32_t ep = c.epoch;
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = all_deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                if (cur != PP_HASH_EMPTY) {
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        uint4 raw = *(const uint4*)(st.macros + cur);
                        if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z) {
                            if (sh.defs[raw.x].name_hash == dep.hash) return false;
                        }
                        cur = (uint16_t)(raw.w & 0xFFFFu);
                    }
                }
            }
        } else {
            if (!bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z && raw.x == dep.def_id) {
                    found = true;
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

// Phase 2a: High-throughput 20,480-thread fast-path & 2-way d_dir_cache resolver (ZERO recursion!)
// Resolves 93-98% of all chunks (TMPL, RAW_COPY_SAFE, d_dir_cache hits) using 16KB SMEM Bloom filter;
// appends only the ~2-7% cache misses to d_miss_cids for zero-divergence expansion in Phase 2b!
__global__ void k_pp_fast_resolve(
    PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const PpTile* __restrict__ d_tiles,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_next_tile,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_miss_cids,
    uint32_t* __restrict__ d_num_misses,
    uint32_t* __restrict__ d_hc_stats)
{
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS]; // 16 KB SMEM per-TU Bloom filter!
    __shared__ uint32_t s_tile_idx;
    uint32_t loaded_tu = UINT32_MAX;

    while (true) {
        if (threadIdx.x == 0) s_tile_idx = atomicAdd(d_next_tile, 1u);
        __syncthreads();
        uint32_t t_idx = s_tile_idx;
        if (t_idx >= num_tiles) break;

        PpTile tile = d_tiles[t_idx];
        if (tile.tu_id != loaded_tu) {
            const uint4* bsrc = (const uint4*)d_states[tile.tu_id].bloom;
            uint4*       bdst = (uint4*)s_bloom;
            for (uint32_t i = threadIdx.x; i < (PP_BLOOM_WORDS >> 2); i += blockDim.x) bdst[i] = bsrc[i];
            loaded_tu = tile.tu_id;
        }
        __syncthreads();

        const PpTuState& st = d_states[tile.tu_id];
        for (uint32_t cid = tile.chunk_start + threadIdx.x; cid < tile.chunk_end; cid += blockDim.x) {
            PpChunk c = d_chunks[cid];
            if (c.flags & CHK_TU_END) {
                d_chunk_out_len[cid] = 1;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_TMPL_BLOB) {
                d_chunk_out_len[cid] = c.src_len;
                d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32;
                continue;
            }
            if (c.flags & CHK_CONT_PREV) {
                d_chunk_out_len[cid] = 0;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_RAW_COPY_SAFE) {
                d_chunk_out_len[cid] = c.src_len + 1;
                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off;
                if (d_hc_stats) atomicAdd(d_hc_stats + 6, 1u);
                continue;
            }
            if (hc.state && (c.flags & CHK_CACHEABLE)) {
                uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
                bool hit = false;
                for (uint32_t p = 0; p < 4u && !hit; p++) {
                    uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                    for (uint32_t w = 0; w < 2u; w++) {
                        uint32_t slot = base + w;
                        uint32_t stv = ld_acquire_u32(hc.state + slot);
                        if (stv == 2u) {
                            HdrCacheMeta m = hc.meta[slot];
                            if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start &&
                                pp_validate_hdr_cache(st, sh, s_bloom, c, m, hc.deps)) {
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                        } else if (stv == 0u) {
                            p = 4u; break;
                        }
                    }
                }
                if (hit) continue;
            }
            uint32_t mpos = atomicAdd(d_num_misses, 1u);
            d_miss_cids[mpos] = cid;
        }
        __syncthreads();
    }
}

// Reservations count all required bytes even when the backing allocation
// is too small. Only a complete wave can proceed to the output scan.
struct PpStageProgress {
    unsigned long long bytes;
    int32_t error;
    uint32_t tu;
};

// Phase 2b: Zero-divergence 1-thread-per-warp TU-Sorted L2-Friendly Macro Expander (<<<min(misses, 984), 1>>>)!
// Zero __syncthreads() barrier stalls (100% worker utilization!), 64KB L1/SM, 100% pure LDS/STS SMEM s_stk,
// and TU-grouped d_sorted_cids keeps only ~10 TUs active at once -> bloom + hash_head + macros fit 100% in 6MB L2!
__global__ __launch_bounds__(1, 16) void k_pp_expand_misses(
    GpuVfs vfs, PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_sorted_cids, // nullptr => expand 0..total_work-1 directly
    uint32_t total_work,
    uint32_t* __restrict__ d_next_miss,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    char* __restrict__ d_worker_out_all,
    uint32_t worker_out_cap,
    char* __restrict__ d_stage_buf,
    PpStageProgress* __restrict__ progress,
    uint64_t stage_cap,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_hc_stats,
    PpCallCache* __restrict__ d_ccache_all = nullptr,
    char* __restrict__ d_cc_text_all = nullptr)
{
    __shared__ PpIterFrame s_stk[PP_ITER_MAX_STK];
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};
    char* w_out = d_worker_out_all + (size_t)wid * worker_out_cap;
    PpCallCache* my_cc = d_ccache_all ? (d_ccache_all + wid) : nullptr;
    char* my_cc_text = d_cc_text_all ? (d_cc_text_all + (size_t)wid * PP_CCACHE_TEXT_CAP) : nullptr;

    while (true) {
        uint32_t m_idx = atomicAdd(d_next_miss, 1u);
        if (m_idx >= total_work) break;

        uint32_t cid = d_sorted_cids ? d_sorted_cids[m_idx] : m_idx;
        PpChunk c = d_chunks[cid];
        if (c.flags & CHK_CONT_PREV) { d_chunk_out_len[cid] = 0; d_chunk_stage_off[cid] = 0; continue; }
        if (!d_sorted_cids) {
            if (c.flags & CHK_TU_END) { d_chunk_out_len[cid] = 1; d_chunk_stage_off[cid] = 0; continue; }
            if (c.flags & CHK_TMPL_BLOB) { d_chunk_out_len[cid] = c.src_len; d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32; continue; }
            if (c.flags & CHK_RAW_COPY_SAFE) { d_chunk_out_len[cid] = c.src_len + 1; d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off; continue; }
        }
        const PpTuState& st = d_states[c.tu_id];
        const uint32_t* bloom = st.bloom;

        // Re-check content-keyed 2-way open-addressed header cache (caches EVERY header & split sub-chunk!)
        bool claim_fill = false;
        uint32_t fill_slot = UINT32_MAX;
        if (hc.state && (c.flags & CHK_CACHEABLE)) {
            uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
            bool hit = false;
            bool saw_busy = false;
            int  same_key_ready = 0;
            uint32_t first_empty = UINT32_MAX;
            for (uint32_t p = 0; p < 4u && !hit; p++) {
                uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                for (uint32_t w = 0; w < 2u; w++) {
                    uint32_t slot = base + w;
                    uint32_t stv = ld_acquire_u32(hc.state + slot);
                    if (stv == 2u) {
                        HdrCacheMeta m = hc.meta[slot];
                        if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                            if (pp_validate_hdr_cache(st, sh, bloom, c, m, hc.deps)) {
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                            same_key_ready++;
                        }
                    } else if (stv == 1u) {
                        saw_busy = true;
                    } else if (stv == 0u) {
                        if (first_empty == UINT32_MAX) first_empty = slot;
                        p = 4u; break;
                    }
                }
            }
            if (hit) continue;
            if (!saw_busy && same_key_ready < 4 && first_empty != UINT32_MAX) {
                if (atomicCAS(hc.state + first_empty, 0u, 1u) == 0u) {
                    claim_fill = true;
                    fill_slot = first_empty;
                } else if (d_hc_stats) {
                    atomicAdd(d_hc_stats + 7, 1u);
                }
            } else if (d_hc_stats) {
                if (saw_busy) atomicAdd(d_hc_stats + 7, 1u);
                else if (same_key_ready >= 4) atomicAdd(d_hc_stats + 2, 1u);
            }
        } else if (d_hc_stats) {
            atomicAdd(d_hc_stats + 5, 1u);
        }

        uint64_t t_clk0 = d_hc_stats ? clock64() : 0ULL;
        scr.reset();
        PpDepLog* dlog = nullptr;
        if (claim_fill) {
            uint32_t lcap = 0;
            char* lptr = scr.alloc_up_to((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
            if (lcap >= sizeof(PpDepLog)) {
                dlog = (PpDepLog*)lptr;
                dlog->reset();
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                claim_fill = false;
            }
        }
        const char* in_ptr = vfs.d_data + c.src_off;
        uint32_t    in_len = c.src_len;
        if (c.flags & CHK_HAS_CONT) {
            uint32_t tot = c.src_len + 1u;
            uint32_t k = cid + 1u;
            // Ordinary TUs have an end sentinel. A forced header can end
            // in a continuation without a sentinel in the unsorted list.
            while ((d_sorted_cids || k < total_work) &&
                   (d_chunks[k].flags & CHK_CONT_PREV) && d_chunks[k].tu_id == c.tu_id) {
                tot += d_chunks[k].src_len + 1u;
                k++;
            }
            uint32_t jcap = 0;
            char* jbuf = scr.alloc(tot + 16u, jcap);
            if (jbuf && jcap >= tot) {
                uint32_t wp = 0;
                const char* s0 = vfs.d_data + c.src_off;
                for (uint32_t i = 0; i < c.src_len; i++) jbuf[wp++] = s0[i];
                jbuf[wp++] = '\n';
                for (uint32_t ci = cid + 1u; ci < k; ci++) {
                    const char* sk = vfs.d_data + d_chunks[ci].src_off;
                    uint32_t lk = d_chunks[ci].src_len;
                    for (uint32_t i = 0; i < lk; i++) jbuf[wp++] = sk[i];
                    jbuf[wp++] = '\n';
                }
                in_ptr = jbuf;
                in_len = wp;
            }
        }
        uint32_t exp_mark = scr.mark();
        if (my_cc) { my_cc->seq++; my_cc->text_pos = 0u; }
        // Expand ONCE into worker's 384KB private output buffer via SMEM explicit-stack iterative state machine!
        // Single pp_expand_iter call site (2-pass loop for rare >384KB overflow) -> 100% pure LDS/STS SMEM stack, 1 copy in SASS!
        uint64_t soff = 0;
        bool fits = false;
        const char* final_src = w_out;
        PpOutBuf out{w_out, worker_out_cap - 1u, 0, false};
        PpExpCtx ectx{&st, &sh, &vfs, bloom, &scr, dlog, hc.global_bloom, nullptr, nullptr, c.file_id, c.epoch, false, false, my_cc, my_cc_text, w_out, 9999, {}};
        for (int attempt = 0; attempt < 2; attempt++) {
            pp_expand_iter(ectx, c.line_start, in_ptr, in_len, out, s_stk);
            out.putc('\n');
            if (scr.err_code) break;
            if (out.len > INT32_MAX - 16u || (out.overflow && (attempt || out.len <= out.cap))) {
                scr.fail(PP_ERR_STAGE);
                break;
            }
            if (attempt == 0) {
                if (!out.overflow) {
                    uint32_t exact = out.len;
                    soff = atomicAdd(&progress->bytes, (exact + 15ULL) & ~15ULL);
                    if (soff + exact <= stage_cap) {
                        char* dst = d_stage_buf + soff;
                        uint32_t n16 = exact >> 4;
                        const uint4* s16 = (const uint4*)w_out;
                        uint4*       d16 = (uint4*)dst;
                        for (uint32_t k = 0; k < n16; k++) d16[k] = s16[k];
                        for (uint32_t k = n16 << 4; k < exact; k++) dst[k] = w_out[k];
                        final_src = dst;
                        fits = true;
                    }
                    break;
                }
                // Truly huge >384KB chunk: retry ONCE directly into d_stage_buf with exact size!
                uint32_t exact = out.len + 16u;
                soff = atomicAdd(&progress->bytes, (exact + 15ULL) & ~15ULL);
                if (soff + exact <= stage_cap) {
                    scr.restore(exp_mark);
                    if (dlog) { dlog->cnt = 0; dlog->overflow = false; }
                    ectx.ccache = nullptr;
                    ectx.cc_text = nullptr;
                    ectx.root_out_buf = nullptr;
                    out = PpOutBuf{d_stage_buf + soff, exact - 1u, 0, false};
                    final_src = d_stage_buf + soff;
                    fits = true;
                } else {
                    break;
                }
            }
        }

        if (!fits || scr.err_code) {
            if (claim_fill) st_release_u32(hc.state + fill_slot, 0u);
            if (scr.err_code && atomicCAS(&progress->error, 0, scr.err_code) == 0)
                progress->tu = c.tu_id;
            continue;
        }
        if (claim_fill) {
            bool ok = (dlog && !dlog->overflow && !out.overflow && out.len > 0 && out.len <= 1048576u);
            if (ok) {
                uint32_t h_off = atomicAdd(hc.buf_bump, (out.len + 15u) & ~15u);
                uint32_t d_off = (dlog->cnt > 0) ? atomicAdd(hc.deps_bump, dlog->cnt) : 0u;
                if (h_off + out.len <= hc.buf_cap && d_off + dlog->cnt <= hc.deps_cap) {
                    char* dp = hc.buf + h_off;
                    uint32_t n4 = out.len >> 2;
                    const uint32_t* s4 = (const uint32_t*)final_src;
                    uint32_t*       d4 = (uint32_t*)dp;
                    for (uint32_t k = 0; k < n4; k++) d4[k] = s4[k];
                    for (uint32_t k = n4 << 2; k < out.len; k++) dp[k] = final_src[k];
                    for (uint32_t k = 0; k < dlog->cnt; k++) {
                        hc.deps[d_off + k] = {dlog->hash[k], dlog->def_id[k], 0u};
                    }
                    hc.meta[fill_slot] = {h_off, out.len, c.src_off, c.src_len, c.line_start, d_off, (uint16_t)dlog->cnt, 0u};
                    __threadfence();
                    st_release_u32(hc.state + fill_slot, 2u);
                    if (d_hc_stats) atomicAdd(d_hc_stats + 1, 1u);
                } else {
                    st_release_u32(hc.state + fill_slot, 3u);
                }
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                if (d_hc_stats && dlog && dlog->overflow) atomicAdd(d_hc_stats + 3, 1u);
            }
        }

        d_chunk_out_len[cid]   = out.len;
        d_chunk_stage_off[cid] = soff;
        if (d_hc_stats) {
            uint32_t dt_kclk = (uint32_t)((clock64() - t_clk0) >> 10);
            uint32_t old_mx = atomicMax(d_hc_stats + 8, dt_kclk);
            if (dt_kclk > old_mx) {
                d_hc_stats[9]  = (uint32_t)c.file_id;
                d_hc_stats[10] = c.src_len;
                d_hc_stats[11] = out.len;
                d_hc_stats[12] = c.line_start;
            }
        }
    }
}

// Fast 2-pass GPU TU-grouper: places ALL super-heavy chunks at [0..n_h) (TU-sorted, t=0.00ms LPT!)
// and ALL remaining chunks at [n_h..tot) strictly TU-sorted so only ~10 TUs are active in 6MB L2 at once!
__global__ void k_pp_count_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    uint32_t* __restrict__ d_tu_hcnt,
    uint32_t* __restrict__ d_tu_ucnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    if (is_h) atomicAdd(d_tu_hcnt + tu, 1u);
    else      atomicAdd(d_tu_ucnt + tu, 1u);
}

__global__ void k_pp_scatter_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    const uint32_t* __restrict__ d_tu_hoff,
    const uint32_t* __restrict__ d_tu_uoff,
    uint32_t* __restrict__ d_tu_hpos,
    uint32_t* __restrict__ d_tu_upos,
    uint32_t* __restrict__ d_sorted_cids)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    uint32_t dst = is_h
        ? (d_tu_hoff[tu] + atomicAdd(d_tu_hpos + tu, 1u))
        : (n_h + d_tu_uoff[tu] + atomicAdd(d_tu_upos + tu, 1u));
    d_sorted_cids[dst] = cid;
}

// Warp-per-chunk coalesced gather into contiguous ts.d_src!
__global__ void k_pp_gather_chunks(
    const char* __restrict__ d_vfs_data,
    const char* __restrict__ d_tmpl_pp,
    const char* __restrict__ d_hcache_buf,
    const char* __restrict__ d_stage_buf,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_chunk_out_len,
    const uint32_t* __restrict__ d_chunk_out_off,
    const uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t total_chunks,
    char* __restrict__ d_pp_buf)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31;
    uint32_t nwarps  = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t cid = warp_id; cid < total_chunks; cid += nwarps) {
        uint32_t len = d_chunk_out_len[cid];
        uint32_t dst_off = d_chunk_out_off[cid];
        char* dst = d_pp_buf + dst_off;
        if (d_chunks[cid].flags & CHK_TU_END) {
            if (lane == 0) dst[0] = '\0';
            continue;
        }
        if (len == 0) continue;
        uint64_t stag = d_chunk_stage_off[cid];
        uint32_t hi   = (uint32_t)(stag >> 32);
        const char* src = nullptr;
        bool append_nl = false;
        uint32_t copy_len = len;
        if (hi == STAGE_TAG_TMPL) {
            src = d_tmpl_pp;
        } else if (hi == STAGE_TAG_VFS) {
            src = d_vfs_data + (uint32_t)(stag & 0xFFFFFFFFULL);
            copy_len = (len > 0) ? (len - 1) : 0;
            append_nl = true;
        } else if (hi == STAGE_TAG_HCACHE) {
            src = d_hcache_buf + (uint32_t)(stag & 0xFFFFFFFFULL);
        } else {
            src = d_stage_buf + stag;
        }

        if (copy_len >= 64u) {
            uint32_t head = (uint32_t)((4u - ((uintptr_t)dst & 3u)) & 3u);
            if (lane < head) dst[lane] = src[lane];
            uint32_t rem = copy_len - head;
            char* d_al = dst + head;
            const char* s_al = src + head;
            uint32_t smis = (uint32_t)((uintptr_t)s_al & 3u);
            if (smis == 0u && rem >= 128u && ((((uintptr_t)d_al | (uintptr_t)s_al) & 15u) == 0u)) {
                uint32_t n16 = rem >> 4;
                const uint4* s16 = (const uint4*)s_al;
                uint4*       d16 = (uint4*)d_al;
                for (uint32_t i = lane; i < n16; i += 32) d16[i] = s16[i];
                for (uint32_t i = (n16 << 4) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else if (smis == 0u) {
                uint32_t n4 = rem >> 2;
                const uint32_t* s4 = (const uint32_t*)s_al;
                uint32_t*       d4 = (uint32_t*)d_al;
                for (uint32_t i = lane; i < n4; i += 32) d4[i] = s4[i];
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else {
                uint32_t n4 = rem >> 2;
                const uint32_t* sp = (const uint32_t*)((uintptr_t)s_al & ~uintptr_t(3u));
                uint32_t*       d4 = (uint32_t*)d_al;
                uint32_t sh = smis << 3;
                for (uint32_t i = lane; i < n4; i += 32) {
                    d4[i] = __funnelshift_r(__ldg(sp + i), __ldg(sp + i + 1u), sh);
                }
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            }
        } else {
            for (uint32_t i = lane; i < copy_len; i += 32) dst[i] = src[i];
        }
        if (append_nl && lane == 0) dst[copy_len] = '\n';
    }
}

__global__ void k_pp_fill_tu_offsets(
    const uint32_t* __restrict__ d_tu_chunk_off,
    const uint32_t* __restrict__ d_tu_chunk_cnt,
    const uint32_t* __restrict__ d_chunk_out_off,
    uint32_t num_tus,
    TuDesc* __restrict__ d_tus)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t c_start = d_tu_chunk_off[tu];
    uint32_t c_end   = c_start + d_tu_chunk_cnt[tu];
    uint32_t b_start = d_chunk_out_off[c_start];
    uint32_t b_end   = d_chunk_out_off[c_end];
    d_tus[tu].pp_off = b_start;
    d_tus[tu].pp_len = (b_end > b_start) ? (b_end - b_start) : 0;
}

// ============================================================
// Persistent VFS Pass-0 Cache + Wave Scratch Pool (Run Pass 0 ONCE!)
// ============================================================
struct PpDevBuf {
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

// Two-stage miss deduplication + TRUE super-heavy-first LPT bucketing (top ~1% stragglers launch at t=0.00ms!)
__global__ void k_pp_dedup_misses(
    const char* __restrict__ d_vfs_data,
    const uint32_t* __restrict__ d_sheavy_bloom,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_miss_cids,
    uint32_t num_misses,
    uint32_t* __restrict__ d_dedup_ht, // [65536] initialized to 0
    uint32_t* __restrict__ d_heavy_cids,
    uint32_t* __restrict__ d_heavy_cnt,
    uint32_t* __restrict__ d_uniq_cids,
    uint32_t* __restrict__ d_uniq_cnt,
    uint32_t* __restrict__ d_dup_cids,
    uint32_t* __restrict__ d_dup_cnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_misses) return;
    uint32_t cid = d_miss_cids[idx];
    PpChunk c = d_chunks[cid];
    if (c.flags & CHK_CACHEABLE) {
        uint32_t slot = hc_bucket_of(c.src_off, c.src_len, 65535u);
        uint32_t key = (c.src_off ^ (c.src_len * 2654435761u)) | 1u;
        uint32_t prev = atomicCAS(d_dedup_ht + slot, 0u, key);
        if (prev == key) {
            d_dup_cids[atomicAdd(d_dup_cnt, 1u)] = cid;
            return;
        }
    }
    bool is_super_heavy = false;
    if ((c.flags & CHK_HEAVY) && d_sheavy_bloom && d_vfs_data && c.src_len <= 1024u) {
        const char* s = d_vfs_data + c.src_off;
        uint32_t n = c.src_len;
        uint32_t p = 0;
        while (p < n) {
            unsigned char ch = (unsigned char)s[p];
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                p++;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_sheavy_bloom, PP_HBLOOM_MASK, h)) {
                    is_super_heavy = true;
                    break;
                }
                continue;
            }
            p++;
        }
    } else if (c.flags & CHK_HEAVY) {
        is_super_heavy = (c.src_len > 1024u);
    }
    if (is_super_heavy) {
        d_heavy_cids[atomicAdd(d_heavy_cnt, 1u)] = cid;
    } else {
        d_uniq_cids[atomicAdd(d_uniq_cnt, 1u)] = cid;
    }
}

__global__ void k_pp_recheck_dups(
    PpVfsShared sh,
    PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_dup_cids,
    uint32_t num_dups,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_rem_cids,
    uint32_t* __restrict__ d_rem_cnt,
    uint32_t* __restrict__ d_hc_stats)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dups) return;
    uint32_t cid = d_dup_cids[idx];
    PpChunk c = d_chunks[cid];
    const PpTuState& st = d_states[c.tu_id];
    uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
    for (uint32_t p = 0; p < 4u; p++) {
        uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
        for (uint32_t w = 0; w < 2u; w++) {
            uint32_t slot = base + w;
            uint32_t stv = ld_acquire_u32(hc.state + slot);
            if (stv == 2u) {
                HdrCacheMeta m = hc.meta[slot];
                if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                    if (pp_validate_hdr_cache(st, sh, st.bloom, c, m, hc.deps)) {
                        d_chunk_out_len[cid]   = m.out_len;
                        d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                        if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                        return;
                    }
                }
            } else if (stv == 0u) {
                p = 4u; break;
            }
        }
    }
    d_rem_cids[atomicAdd(d_rem_cnt, 1u)] = cid;
}

struct GpuPpCache {
    const char* cached_vfs_data = nullptr;
    uint32_t    cached_num_files = 0;
    uint32_t    cached_predefs_len = 0;

    // Pass 0 VFS-wide artifacts (built ONCE per process!)
    uint32_t total_dirs = 0;
    uint32_t num_vfs_gaps = 0;
    uint32_t num_vmd_defs = 0;
    uint32_t tmpl_hash_cap = 0;
    uint32_t tmpl_once_words = 0;
    uint32_t tmpl_pp_len = 0;
    PpDevBuf dirs, fdir_s, fdir_e, fbase_nl, file_pure_guard, chunk_st, chunk_nl;
    PpDevBuf gap_sub_cnt, gap_sub_off, vfs_subchunks;
    PpDevBuf gtile_cnt, gtile_off, gtile_desc, gtile_scan, gtile_pbal, ggap_meta, gtile_ccnt, gtile_coff, gtile_cuts, gflat_cuts;
    PpDevBuf vmd_defs, vmd_params, vmd_text, vmd_nr_segs, global_bloom, undef_bloom, mut_bloom, heavy_bloom, heavy_bloom2, sheavy_bloom, predef_ids, if_bc;
    PpDevBuf tmpl_hash, tmpl_macros, tmpl_bloom, tmpl_once, tmpl_state, tmpl_pp_buf;
    // Persistent ftlc-style Pass-1 per-header macro-batch replay cache
    PpDevBuf p1_hdr_state, p1_hdr_meta, p1_hdr_acts, p1_hdr_deps, p1_hdr_bumps;
    uint32_t p1_hdr_acts_cap = 0;
    uint32_t p1_hdr_deps_cap = 0;
    // Persistent dep-verified per-directive #if fallback cache
    PpDevBuf if_fb_state, if_fb_meta, if_fb_deps, if_fb_bump;
    uint32_t if_fb_deps_cap = 0;
    PpDevBuf fb_tus;
    // Persistent Multi-PCH PpTuState snapshots (K <= 4, cloned in ~0.5ms per wave!)
    uint32_t num_pch_states = 0;
    PpDevBuf pch_hash, pch_macros, pch_bloom, pch_once, pch_states;
    // Persistent cross-wave content-keyed 2-way header expansion cache
    PpDevBuf hcache_state, hcache_meta, hcache_deps, hcache_buf, hcache_bumps;
    uint32_t hcache_buckets  = 0;
    uint32_t hcache_deps_cap = 0;
    uint32_t hcache_buf_cap  = 0;

    // Reusable per-wave buffers (0 per-wave cudaMalloc/cudaFree!)
    PpDevBuf all_hash, all_macros, all_bloom, all_once, states;
    PpDevBuf skel_scr, raw_chunks, tu_ccnt, tu_coff, raw_flat_chunks, split_cnt, split_off, giant_rids, tu_ccnt_final, tu_coff_final, flat_chunks;
    PpDevBuf tiles, miss_cids, dedup_ht, heavy_cids, uniq_cids, dup_cids, rem_cids, cout_len, cout_off, stage_off, stage_buf, exp_scr, worker_out, exp_ccache, exp_cc_text;
    PpDevBuf tu_mcnt, tu_hcnt, tu_moff, tu_hoff, tu_hpos, tu_upos, sorted_cids;
    PpDevBuf cub_tmp, counters, stage_progress;
    cudaEvent_t e0 = nullptr, e1 = nullptr;

    void init_events() {
        if (!e0) {
            CUDA_CHECK(cudaEventCreate(&e0));
            gpu_prefer_max_l1(k_vfs_fold_tmpl_ifs);
            cudaFuncSetAttribute(k_pp_skeleton_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_pp_skeleton, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_pp_fast_resolve, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_pp_expand_misses, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        }
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
    }

    void release_all() {
        cached_vfs_data = nullptr;
        dirs.release(); fdir_s.release(); fdir_e.release(); fbase_nl.release(); file_pure_guard.release();
        chunk_st.release(); chunk_nl.release();
        gap_sub_cnt.release(); gap_sub_off.release(); vfs_subchunks.release();
        gtile_cnt.release(); gtile_off.release(); gtile_desc.release(); gtile_scan.release();
        gtile_pbal.release(); ggap_meta.release(); gtile_ccnt.release(); gtile_coff.release();
        gtile_cuts.release(); gflat_cuts.release();
        vmd_defs.release(); vmd_params.release(); vmd_text.release(); vmd_nr_segs.release();
        global_bloom.release(); undef_bloom.release(); mut_bloom.release(); heavy_bloom.release(); heavy_bloom2.release(); sheavy_bloom.release(); predef_ids.release(); if_bc.release();
        tmpl_hash.release(); tmpl_macros.release(); tmpl_bloom.release();
        tmpl_once.release(); tmpl_state.release(); tmpl_pp_buf.release();
        p1_hdr_state.release(); p1_hdr_meta.release(); p1_hdr_acts.release(); p1_hdr_deps.release(); p1_hdr_bumps.release();
        if_fb_state.release(); if_fb_meta.release(); if_fb_deps.release(); if_fb_bump.release(); fb_tus.release();
        num_pch_states = 0;
        pch_hash.release(); pch_macros.release(); pch_bloom.release(); pch_once.release(); pch_states.release();
        hcache_state.release(); hcache_meta.release(); hcache_deps.release();
        hcache_buf.release(); hcache_bumps.release();
        all_hash.release(); all_macros.release(); all_bloom.release(); all_once.release(); states.release();
        skel_scr.release(); raw_chunks.release(); tu_ccnt.release(); tu_coff.release();
        raw_flat_chunks.release(); split_cnt.release(); split_off.release(); giant_rids.release();
        tu_ccnt_final.release(); tu_coff_final.release(); flat_chunks.release();
        tiles.release(); miss_cids.release(); dedup_ht.release(); heavy_cids.release(); uniq_cids.release(); dup_cids.release(); rem_cids.release(); cout_len.release(); cout_off.release(); stage_off.release(); stage_buf.release(); exp_scr.release(); worker_out.release(); exp_ccache.release(); exp_cc_text.release();
        tu_mcnt.release(); tu_hcnt.release(); tu_moff.release(); tu_hoff.release(); tu_hpos.release(); tu_upos.release(); sorted_cids.release();
        cub_tmp.release(); counters.release(); stage_progress.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
    }
};

static GpuPpCache g_pp_cache;

template <int N>
struct PpTraceEvents {
    cudaEvent_t events[N] = {};
    explicit PpTraceEvents(bool enabled) {
        if (enabled) for (auto& e : events) CUDA_CHECK(cudaEventCreate(&e));
    }
    ~PpTraceEvents() { for (auto e : events) if (e) cudaEventDestroy(e); }
};

inline void pp_check_states(const PpTuState* states, uint32_t count, const char* pass) {
    std::vector<PpTuState> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), states, sizeof(PpTuState) * count, cudaMemcpyDeviceToHost));
    for (uint32_t t = 0; t < count; ++t) {
        if (host[t].err_code)
            throw std::runtime_error(std::string(pass) + " TU " + std::to_string(t) +
                                     ": " + pp_error_message(host[t].err_code));
    }
}

// A retry discards every previous offset into this buffer. Independent
// header-cache entries remain valid because they own their output bytes.
inline bool pp_retry_stage(PpStageProgress* device, PpDevBuf& stage, char*& data, const char* pass) {
    PpStageProgress result{};
    CUDA_CHECK(cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost));
    if (result.error)
        throw std::runtime_error(std::string(pass) + " TU " + std::to_string(result.tu) +
                                 ": " + pp_error_message(result.error));
    if (result.bytes <= stage.cap) return false;
    if (result.bytes > UINT32_MAX)
        throw gpu::MemoryError(std::string(pass) + " exceeds the 32-bit staging limit");
    stage.release();
    cudaError_t err = cudaMalloc(&stage.ptr, result.bytes);
    if (err != cudaSuccess)
        throw gpu::MemoryError(std::string(pass) + " cannot allocate " + std::to_string(result.bytes) +
                               " staging bytes: " + cudaGetErrorString(err));
    stage.cap = result.bytes;
    data = static_cast<char*>(stage.ptr);
    CUDA_CHECK(cudaMemset(device, 0, sizeof(*device)));
    return true;
}

// Include raw copies and cache hits in the size check. Saturation makes
// the final total unambiguous even when several TUs would wrap a uint32_t.
struct PpByteSum {
    __host__ __device__ uint32_t operator()(uint32_t a, uint32_t b) const {
        return a > UINT32_MAX - b ? UINT32_MAX : a + b;
    }
};

inline uint32_t pp_scan_lengths(PpDevBuf& temp, const uint32_t* lengths,
                                uint32_t* offsets, uint32_t count, const char* pass) {
    if (count >= INT32_MAX) throw gpu::MemoryError(std::string(pass) + " has too many chunks");
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(nullptr, bytes, lengths, offsets, PpByteSum{}, 0u, count + 1));
    auto* work = temp.ensure<uint8_t>(bytes + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(work, bytes, lengths, offsets, PpByteSum{}, 0u, count + 1));
    uint32_t total;
    CUDA_CHECK(cudaMemcpy(&total, offsets + count, sizeof(total), cudaMemcpyDeviceToHost));
    if (total > INT32_MAX - 64u) throw gpu::MemoryError(std::string(pass) + " exceeds the source offset limit");
    return total;
}

inline void pp_invalidate_cache() {
    g_pp_cache.cached_vfs_data = nullptr;
    g_pp_cache.cached_num_files = 0;
    g_pp_cache.cached_predefs_len = 0;
    g_pp_cache.num_pch_states = 0;
}

inline void pp_release_cache() {
    g_pp_cache.release_all();
}

inline void pp_ensure_vfs_pass0(const GpuVfs& vfs, bool heavy_hdrs, bool linux_hdrs) {
    GpuPpCache& C = g_pp_cache;
    uint32_t want_hash_cap = linux_hdrs ? 8192u : 4096u;
    if (C.cached_vfs_data == vfs.d_data && C.cached_num_files == vfs.num_files &&
        C.cached_predefs_len == vfs.predefs_len && C.tmpl_hash_cap == want_hash_cap) {
        return; // Pass 0 + Template ALREADY CACHED!
    }
    bool tr0 = (getenv("GPUCC_TRACE") != nullptr);
    pp_invalidate_cache();
    PpTraceEvents<13> trace(tr0);
    auto* p0e = trace.events;
    auto* p0c = p0e + 8;
    if (tr0) cudaEventRecord(p0e[0]);

    uint32_t vn = vfs.data_size;
    uint32_t vchunks = (vn + VFS_DFA_CHUNK - 1) / VFS_DFA_CHUNK;
    if (vchunks < 1) vchunks = 1;

    uint64_t *d_vdfa = nullptr, *d_vdfa_pre = nullptr;
    uint32_t *d_vnl = nullptr, *d_vdcnt = nullptr, *d_vdoff = nullptr;
    uint32_t *d_vnl_pre = C.chunk_nl.ensure<uint32_t>(vchunks + 1);
    uint8_t  *d_chunk_st = C.chunk_st.ensure<uint8_t>(vchunks + 1);
    CUDA_CHECK(cudaMalloc(&d_vdfa,     sizeof(uint64_t) * vchunks));
    CUDA_CHECK(cudaMalloc(&d_vdfa_pre, sizeof(uint64_t) * vchunks));
    CUDA_CHECK(cudaMalloc(&d_vnl,      sizeof(uint32_t) * (vchunks + 1)));
    CUDA_CHECK(cudaMalloc(&d_vdcnt,    sizeof(uint32_t) * (vchunks + 1)));
    CUDA_CHECK(cudaMalloc(&d_vdoff,    sizeof(uint32_t) * (vchunks + 1)));
    CUDA_CHECK(cudaMemset(d_vnl + vchunks, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_vdcnt + vchunks, 0, sizeof(uint32_t)));

    uint32_t vgrid64 = (vchunks + 63u) / 64u;
    uint32_t vgrid   = (vchunks + 255u) / 256u;
    k_vfs_dfa_reduce<<<vgrid64, 64>>>(vfs.d_data, vn, d_vdfa, d_vnl, vchunks);

    DfaComposeOp dfa_op;
    size_t tb1 = 0, tb2 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(nullptr, tb1, d_vdfa, d_vdfa_pre, dfa_op, DFA_IDENTITY, vchunks));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb2, d_vnl, d_vnl_pre, vchunks + 1));
    void* d_vtmp = C.cub_tmp.ensure<uint8_t>((tb1 > tb2 ? tb1 : tb2) + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(d_vtmp, tb1, d_vdfa, d_vdfa_pre, dfa_op, DFA_IDENTITY, vchunks));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_vtmp, tb2, d_vnl, d_vnl_pre, vchunks + 1));

    k_vfs_dir_count<<<vgrid64, 64>>>(vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_chunk_st, vchunks);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_vtmp, tb2, d_vdcnt, d_vdoff, vchunks + 1));
    uint32_t total_dirs = 0;
    CUDA_CHECK(cudaMemcpy(&total_dirs, d_vdoff + vchunks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C.total_dirs = total_dirs;

    VfsDirEntry* d_dirs = C.dirs.ensure<VfsDirEntry>(total_dirs + 1);
    uint32_t* d_fdir_s  = C.fdir_s.ensure<uint32_t>(vfs.num_files + 1);
    uint32_t* d_fdir_e  = C.fdir_e.ensure<uint32_t>(vfs.num_files + 1);
    uint32_t* d_fbase_nl = C.fbase_nl.ensure<uint32_t>(vfs.num_files + 1);
    uint8_t*  d_pure_g  = C.file_pure_guard.ensure<uint8_t>(vfs.num_files + 1);

    uint32_t* d_dir_keys = nullptr;
    int32_t*  d_owner_fid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dir_keys,  sizeof(uint32_t) * (total_dirs + 1)));
    CUDA_CHECK(cudaMalloc(&d_owner_fid, sizeof(int32_t)  * (total_dirs + 1)));
    CUDA_CHECK(cudaMemset(d_owner_fid, 0xFF, sizeof(int32_t) * (total_dirs + 1)));

    k_vfs_dir_emit<<<vgrid, 256>>>(vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_vdoff, vchunks, d_dirs, d_dir_keys);
    k_vfs_map_file_dirs<<<(vfs.num_files + 255) / 256, 256>>>(
        vfs.d_files, vfs.num_files, d_dir_keys, total_dirs, d_vnl_pre, vfs.d_data,
        d_fdir_s, d_fdir_e, d_fbase_nl);
    if (total_dirs > 0) {
        k_vfs_dir_owner<<<(total_dirs + 255) / 256, 256>>>(
            vfs.d_files, vfs.num_files, d_dir_keys, total_dirs, d_owner_fid);
    }
    if (tr0) cudaEventRecord(p0e[1]);

    cudaFree(d_vdfa); cudaFree(d_vdfa_pre); cudaFree(d_vnl);
    cudaFree(d_vdcnt); cudaFree(d_vdoff); cudaFree(d_dir_keys);

    // Build shared immutable VfsMacroDef pool + global Bloom filters!
    uint32_t max_defs   = total_dirs + 2048u;
    uint32_t max_params = max_defs * 2u + 4096u;
    uint32_t max_text   = vfs.data_size + vfs.predefs_len + 65536u;
    if (max_text < 4 * 1024 * 1024u) max_text = 4 * 1024 * 1024u;

    VfsMacroDef*   d_defs   = C.vmd_defs.ensure<VfsMacroDef>(max_defs);
    VfsMacroParam* d_params = C.vmd_params.ensure<VfsMacroParam>(max_params);
    char*          d_text   = C.vmd_text.ensure<char>(max_text + 16u);
    uint32_t*      d_gbloom = C.global_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
    uint32_t*      d_ubloom = C.undef_bloom.ensure<uint32_t>(PP_UBLOOM_WORDS);
    uint32_t*      d_hbloom  = C.heavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    uint32_t*      d_shbloom = C.sheavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    uint32_t*      d_pids    = C.predef_ids.ensure<uint32_t>(2048);
    uint32_t*      d_cnts    = C.counters.ensure<uint32_t>(16); // [0]=ndefs,[1]=nparams,[2]=txt,[3]=npdefs,[4]=tmpl_nc
    CUDA_CHECK(cudaMemset(d_gbloom,  0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_ubloom,  0, PP_UBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hbloom,  0, PP_HBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_shbloom, 0, PP_HBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts,    0, 16 * sizeof(uint32_t)));

    if (total_dirs > 0) {
        k_vfs_predecode_dirs<<<(total_dirs + 255) / 256, 256>>>(
            vfs, d_dirs, d_owner_fid, total_dirs,
            d_defs, d_cnts + 0, max_defs,
            d_params, d_cnts + 1, max_params,
            d_text, d_cnts + 2, max_text,
            d_gbloom, d_ubloom);
    }

    k_vfs_parse_predefs<<<1, 1>>>(
        vfs.d_predefs, vfs.predefs_len,
        d_defs, d_cnts + 0, max_defs,
        d_params, d_cnts + 1, max_params,
        d_text, d_cnts + 2, max_text,
        d_gbloom, d_pids, d_cnts + 3, 2048);

    uint32_t h_cnts[4] = {};
    CUDA_CHECK(cudaMemcpy(h_cnts, d_cnts, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
    if (tr0) cudaEventRecord(p0e[2]);
    if (h_cnts[0] > max_defs || h_cnts[1] > max_params ||
        h_cnts[2] > max_text || h_cnts[3] > 2048u) {
        cudaFree(d_owner_fid);
        throw gpu::MemoryError("preprocessor VFS macro definition, parameter, text or predefined macro pool exhausted");
    }
    C.num_vmd_defs = h_cnts[0];
    uint32_t num_predefs = h_cnts[3];

    if (C.num_vmd_defs > 0) {
        uint32_t mgrid = (C.num_vmd_defs + 255) / 256;
        uint32_t max_nr_segs = C.num_vmd_defs * 4u + 4096u;
        VfsNrSeg* d_nr_segs = C.vmd_nr_segs.ensure<VfsNrSeg>(max_nr_segs);
        CUDA_CHECK(cudaMemset(d_cnts + 5, 0, sizeof(uint32_t)));
        k_vfs_classify_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_params, d_text, d_gbloom, d_hbloom,
                                              d_nr_segs, d_cnts + 5, max_nr_segs, d_shbloom);
        // Propagate heavy-macro Bloom 4 hops + super-heavy Bloom 4 hops (catches percpu_add_op -> __IP6_ADD_STATS & ALTERNATIVE_2 -> cpu_feature_enabled!)
        uint32_t* d_hbloom2 = C.heavy_bloom2.ensure<uint32_t>(PP_HBLOOM_WORDS);
        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_shbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_shbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_shbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_shbloom);
        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_shbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_shbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_shbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_shbloom);

        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_hbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_hbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_hbloom);
        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_hbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_hbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_hbloom);
    }
    if (tr0) cudaEventRecord(p0c[0]);
    if (total_dirs > 0) {
        k_vfs_classify_gaps<<<(total_dirs + 255) / 256, 256>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, total_dirs, d_gbloom, d_hbloom);
    }
    if (tr0) cudaEventRecord(p0c[1]);
    // Pre-split ALL static VFS gaps ONCE across 82 SMs (makes Pass 1.5 an O(1) zero-scan table lookup!)
    uint32_t num_vfs_gaps = total_dirs + vfs.num_files;
    C.num_vfs_gaps = num_vfs_gaps;
    if (num_vfs_gaps > 0) {
        uint32_t norm_tgt = heavy_hdrs ? 1024u : 512u;
        uint32_t* d_gcnt = C.gap_sub_cnt.ensure<uint32_t>(num_vfs_gaps + 1);
        uint32_t* d_goff = C.gap_sub_off.ensure<uint32_t>(num_vfs_gaps + 1);
        uint32_t* d_ggid = C.giant_rids.ensure<uint32_t>(num_vfs_gaps + 1);
        CUDA_CHECK(cudaMemset(d_gcnt + num_vfs_gaps, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_cnts + 6, 0, sizeof(uint32_t)));
        uint32_t ggrid = (num_vfs_gaps + 255u) / 256u;
        k_vfs_presplit_small_count<<<ggrid, 256u>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
            total_dirs, num_vfs_gaps, norm_tgt, d_gcnt, d_ggid, d_cnts + 6);
        uint32_t num_vfs_giants = 0;
        CUDA_CHECK(cudaMemcpy(&num_vfs_giants, d_cnts + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (tr0) cudaEventRecord(p0c[2]);
        uint32_t total_gtiles = 0;
        uint32_t*      d_gt_cnt  = nullptr;
        uint32_t*      d_gt_off  = nullptr;
        GiantGapMeta*  d_gg_meta = nullptr;
        GiantTileDesc* d_gt_desc = nullptr;
        uint32_t*      d_gt_ccnt = nullptr;
        uint32_t*      d_gt_coff = nullptr;
        uint32_t*      d_gflat   = nullptr;
        if (num_vfs_giants > 0) {
            d_gt_cnt  = C.gtile_cnt.ensure<uint32_t>(num_vfs_giants + 1);
            d_gt_off  = C.gtile_off.ensure<uint32_t>(num_vfs_giants + 1);
            d_gg_meta = C.ggap_meta.ensure<GiantGapMeta>(num_vfs_giants);
            CUDA_CHECK(cudaMemset(d_gt_cnt + num_vfs_giants, 0, sizeof(uint32_t)));
            uint32_t gng = (num_vfs_giants + 63u) / 64u;
            k_vfs_giant_count_tiles<<<gng, 64u>>>(
                vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_chunk_st,
                total_dirs, d_ggid, num_vfs_giants, d_gt_cnt, d_gg_meta);
            size_t tbt = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbt, d_gt_cnt, d_gt_off, num_vfs_giants + 1));
            void* d_ttmp = C.cub_tmp.ensure<uint8_t>(tbt + 16);
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_ttmp, tbt, d_gt_cnt, d_gt_off, num_vfs_giants + 1));
            CUDA_CHECK(cudaMemcpy(&total_gtiles, d_gt_off + num_vfs_giants, sizeof(uint32_t), cudaMemcpyDeviceToHost));

            d_gt_desc = C.gtile_desc.ensure<GiantTileDesc>(total_gtiles + 1);
            GiantTileScan* d_gt_scan = C.gtile_scan.ensure<GiantTileScan>(total_gtiles + 1);
            int*           d_gt_pbal = C.gtile_pbal.ensure<int>(total_gtiles + 1);
            d_gt_ccnt = C.gtile_ccnt.ensure<uint32_t>(total_gtiles + 1);
            d_gt_coff = C.gtile_coff.ensure<uint32_t>(total_gtiles + 1);
            uint32_t* d_gt_cuts = C.gtile_cuts.ensure<uint32_t>((size_t)total_gtiles * PP_MAX_TILE_CUTS + 16);
            CUDA_CHECK(cudaMemset(d_gt_ccnt + total_gtiles, 0, sizeof(uint32_t)));

            k_vfs_giant_build_tiles<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gg_meta, num_vfs_giants, d_gt_desc);
            k_vfs_giant_tile_scan<<<total_gtiles, 256u>>>(
                vfs.d_data, d_chunk_st, d_gbloom, d_hbloom, d_gt_desc, d_gg_meta, total_gtiles, d_gt_scan);
            k_vfs_giant_reduce<<<gng, 64u>>>(
                d_gt_cnt, d_gt_off, d_gt_scan, num_vfs_giants, norm_tgt, d_gg_meta, d_gt_pbal);
            k_vfs_giant_tile_split<<<total_gtiles, 256u>>>(
                vfs.d_data, d_chunk_st, d_hbloom, d_gt_desc, d_gg_meta, d_gt_pbal, total_gtiles, d_gt_ccnt, d_gt_cuts);

            size_t tbc = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbc, d_gt_ccnt, d_gt_coff, total_gtiles + 1));
            void* d_ctmp = C.cub_tmp.ensure<uint8_t>(tbc + 16);
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_ctmp, tbc, d_gt_ccnt, d_gt_coff, total_gtiles + 1));
            uint32_t total_gcuts = 0;
            CUDA_CHECK(cudaMemcpy(&total_gcuts, d_gt_coff + total_gtiles, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            d_gflat = C.gflat_cuts.ensure<uint32_t>(total_gcuts + 1);
            k_vfs_giant_compact_cuts<<<total_gtiles, 128u>>>(d_gt_ccnt, d_gt_coff, d_gt_cuts, total_gtiles, d_gflat);
            k_vfs_giant_fill_gap_cnt<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gt_coff, num_vfs_giants, d_gcnt);
        }
        if (tr0) cudaEventRecord(p0c[3]);
        size_t tbg = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbg, d_gcnt, d_goff, num_vfs_gaps + 1));
        void* d_gtmp = C.cub_tmp.ensure<uint8_t>(tbg + 16);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_gtmp, tbg, d_gcnt, d_goff, num_vfs_gaps + 1));
        uint32_t total_vfs_sub = 0;
        CUDA_CHECK(cudaMemcpy(&total_vfs_sub, d_goff + num_vfs_gaps, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        VfsSubChunk* d_vsub = C.vfs_subchunks.ensure<VfsSubChunk>(total_vfs_sub + 1);
        k_vfs_presplit_small_emit<<<ggrid, 256u>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
            total_dirs, num_vfs_gaps, norm_tgt, d_goff, d_vsub);
        if (tr0) cudaEventRecord(p0c[4]);
        if (total_gtiles > 0) {
            k_vfs_giant_tile_emit<<<total_gtiles, 128u>>>(
                vfs.d_data, d_vnl_pre, d_gbloom, d_gt_desc, d_gg_meta, d_gt_cnt, d_gt_off,
                d_gt_ccnt, d_gt_coff, d_gflat, d_goff, total_gtiles, d_vsub);
        }
    } else if (tr0) {
        cudaEventRecord(p0c[2]); cudaEventRecord(p0c[3]); cudaEventRecord(p0c[4]);
    }
    if (tr0) cudaEventRecord(p0e[3]);
    k_vfs_link_if_and_guards<<<(vfs.num_files + 255) / 256, 256>>>(
        vfs, d_dirs, d_fdir_s, d_fdir_e, d_ubloom, d_pure_g);
    if (tr0) cudaEventRecord(p0e[4]);

    // Build Template Snapshot (CLI -D predefs + -include forced headers ONCE!)
    uint32_t once_words = (vfs.num_files + 31) / 32 + 1;
    uint32_t tmpl_max_macros = linux_hdrs ? 49152u : 16384u;
    C.tmpl_hash_cap   = want_hash_cap;
    C.tmpl_once_words = once_words;

    uint16_t*   d_thash   = C.tmpl_hash.ensure<uint16_t>(want_hash_cap);
    PpMacroVer* d_tmacros = C.tmpl_macros.ensure<PpMacroVer>(tmpl_max_macros);
    uint32_t*   d_tbloom  = C.tmpl_bloom.ensure<uint32_t>(PP_BLOOM_WORDS);
    uint32_t*   d_tonce   = C.tmpl_once.ensure<uint32_t>(once_words);
    PpTuState*  d_tstate  = C.tmpl_state.ensure<PpTuState>(1);
    CUDA_CHECK(cudaMemset(d_thash,  0xFF, want_hash_cap * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(d_tbloom, 0,    PP_BLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_tonce,  0,    once_words * sizeof(uint32_t)));

    PpTuState h_ts{};
    h_ts.hash_head   = d_thash;
    h_ts.hash_cap    = want_hash_cap;
    h_ts.macros      = d_tmacros;
    h_ts.max_macros  = tmpl_max_macros;
    h_ts.bloom       = d_tbloom;
    h_ts.pragma_once = d_tonce;
    CUDA_CHECK(cudaMemcpy(d_tstate, &h_ts, sizeof(PpTuState), cudaMemcpyHostToDevice));

    uint32_t* d_tmpl_fids = nullptr;
    uint32_t* d_reinc_tmpl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmpl_fids,  once_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_reinc_tmpl, once_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_tmpl_fids,  0, once_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_reinc_tmpl, 0, once_words * sizeof(uint32_t)));

    PpVfsShared sh{d_defs, d_params, d_text, nullptr, 0, nullptr, (const VfsNrSeg*)C.vmd_nr_segs.ptr};
    char* d_tscr = C.skel_scr.ensure<char>(65536);
    PpChunk* d_tchunks = C.raw_chunks.ensure<PpChunk>(4096);
    k_pp_build_template<<<1, 1>>>(
        vfs, sh, d_tstate, d_tscr, 65536,
        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        d_pids, num_predefs, d_tchunks, 4096, d_cnts + 4, d_tmpl_fids);
    if (tr0) cudaEventRecord(p0e[5]);

    // Pass 0.5: Fold ALL template-constant #ifdef/#ifndef/#if/#elif (e.g. Linux IS_ENABLED(CONFIG_*)) ONCE in parallel!
    uint32_t h_folded = 0, h_num_ifs = 0;
    if (total_dirs > 0) {
        uint32_t* d_mbloom = C.mut_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
        CUDA_CHECK(cudaMemset(d_mbloom, 0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
        uint32_t dgrid = (total_dirs + 255) / 256;
        k_vfs_mark_mutable_macros<<<dgrid, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_tmpl_fids, d_tstate, d_mbloom, d_reinc_tmpl);
        k_vfs_mark_reinc_tmpl_macros<<<dgrid, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_reinc_tmpl, d_mbloom);

        uint32_t* d_if_list = C.miss_cids.ensure<uint32_t>(total_dirs + 1);
        // d_cnts[12]=num_ifs, d_cnts[13]=next_if, d_cnts[14]=folded_cnt
        CUDA_CHECK(cudaMemset(d_cnts + 12, 0, 4 * sizeof(uint32_t)));
        k_vfs_fold_tmpl_ifdefs<<<dgrid, 256>>>(
            vfs, sh, d_tstate, d_dirs, d_owner_fid, total_dirs, d_tmpl_fids, d_mbloom,
            d_if_list, d_cnts + 12, d_cnts + 14);
        CUDA_CHECK(cudaMemcpy(&h_num_ifs, d_cnts + 12, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_num_ifs > 0) {
            uint32_t max_fw = (uint32_t)gpu_dev_info().sm_count * 16u;
            uint32_t fw = (h_num_ifs < max_fw) ? h_num_ifs : max_fw;
            const uint32_t fscr_sz = 16384u;
            char* d_fscr = C.skel_scr.ensure<char>((size_t)fw * fscr_sz);
            k_vfs_fold_tmpl_ifs<<<fw, 1>>>(
                vfs, sh, d_tstate, d_dirs, d_owner_fid, d_fbase_nl, d_gbloom, d_mbloom,
                d_if_list, h_num_ifs, d_cnts + 13, d_fscr, fscr_sz, d_cnts + 14);
            // Pass 0.5d: Pre-compile remaining unfolded #if/#elif into 16B bytecode!
            uint32_t max_if_bc = h_num_ifs * 16u + 4096u;
            IfBcInst* d_if_bc = C.if_bc.ensure<IfBcInst>(max_if_bc);
            CUDA_CHECK(cudaMemset(d_cnts + 15, 0, sizeof(uint32_t)));
            k_vfs_compile_ifs<<<(h_num_ifs + 127u) / 128u, 128u>>>(
                vfs, d_dirs, d_if_list, h_num_ifs, d_if_bc, d_cnts + 15, max_if_bc);
        }
        if (getenv("GPUCC_TRACE")) {
            CUDA_CHECK(cudaMemcpy(&h_folded, d_cnts + 14, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
    }
    cudaFree(d_owner_fid);
    cudaFree(d_tmpl_fids);
    cudaFree(d_reinc_tmpl);

    pp_check_states(d_tstate, 1, "preprocessor forced headers");
    uint32_t tmpl_nc = 0;
    CUDA_CHECK(cudaMemcpy(&tmpl_nc, d_cnts + 4, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C.tmpl_pp_len = 0;
    if (tmpl_nc > 0) {
        // Expand template forced-header chunks ONCE into C.tmpl_pp_buf!
        PpTile h_tile{0, 0, tmpl_nc};
        PpTile* d_tile = C.tiles.ensure<PpTile>(1);
        CUDA_CHECK(cudaMemcpy(d_tile, &h_tile, sizeof(PpTile), cudaMemcpyHostToDevice));
        uint32_t* d_clen = C.cout_len.ensure<uint32_t>(tmpl_nc + 1);
        uint32_t* d_coff = C.cout_off.ensure<uint32_t>(tmpl_nc + 1);
        uint64_t* d_soff = C.stage_off.ensure<uint64_t>(tmpl_nc + 1);
        char* d_sbuf = C.stage_buf.ensure<char>(8 * 1024 * 1024);
        PpHdrCacheDev no_hc{};
        uint32_t tw = (tmpl_nc < 64u) ? tmpl_nc : 64u;
        char* d_escr = C.exp_scr.ensure<char>((size_t)tw * 262144u);
        char* d_wout = C.worker_out.ensure<char>((size_t)tw * 262144u);
        auto* progress = C.stage_progress.ensure<PpStageProgress>(1);
        CUDA_CHECK(cudaMemset(progress, 0, sizeof(*progress)));
        CUDA_CHECK(cudaMemset(d_clen + tmpl_nc, 0, sizeof(uint32_t)));
        do {
            CUDA_CHECK(cudaMemset(d_cnts + 5, 0, sizeof(uint32_t)));
            k_pp_expand_misses<<<tw, 1>>>(
                vfs, sh, no_hc, d_tstate, d_tchunks, nullptr, tmpl_nc, d_cnts + 5,
                d_escr, 262144u, d_wout, 262144u, d_sbuf, progress, C.stage_buf.cap, d_clen, d_soff, nullptr);
        } while (pp_retry_stage(progress, C.stage_buf, d_sbuf, "preprocessor forced headers"));

        uint32_t tbytes = pp_scan_lengths(C.cub_tmp, d_clen, d_coff, tmpl_nc, "preprocessor forced headers");
        C.tmpl_pp_len = tbytes;
        if (tbytes > 0) {
            char* d_tpp = C.tmpl_pp_buf.ensure<char>(tbytes + 16);
            k_pp_gather_chunks<<<16, 128>>>(vfs.d_data, nullptr, nullptr, d_sbuf, d_tchunks, d_clen, d_coff, d_soff, tmpl_nc, d_tpp);
        }
    }

    // Initialize persistent cross-wave content-keyed 2-way open-addressed header cache!
    C.hcache_buckets  = heavy_hdrs ? 131072u : 16384u;
    C.hcache_deps_cap = heavy_hdrs ? 6000000u : 500000u;
    C.hcache_buf_cap  = heavy_hdrs ? (192u * 1024 * 1024) : (16u * 1024 * 1024);
    size_t hc_slots = (size_t)C.hcache_buckets * 2u;
    uint32_t* d_hcs = C.hcache_state.ensure<uint32_t>(hc_slots);
    C.hcache_meta.ensure<HdrCacheMeta>(hc_slots);
    C.hcache_deps.ensure<HdrCacheDep>(C.hcache_deps_cap);
    C.hcache_buf.ensure<char>(C.hcache_buf_cap);
    uint32_t* d_hcb = C.hcache_bumps.ensure<uint32_t>(16);
    CUDA_CHECK(cudaMemset(d_hcs, 0, sizeof(uint32_t) * hc_slots));
    CUDA_CHECK(cudaMemset(d_hcb, 0, sizeof(uint32_t) * 16));

    // Initialize persistent ftlc-style Pass-1 per-header macro-batch replay cache!
    C.p1_hdr_acts_cap = heavy_hdrs ? 1572864u : 262144u;
    C.p1_hdr_deps_cap = heavy_hdrs ? 262144u  : 32768u;
    uint32_t* d_p1s = C.p1_hdr_state.ensure<uint32_t>(vfs.num_files + 1);
    C.p1_hdr_meta.ensure<PpP1HdrMeta>(vfs.num_files + 1);
    C.p1_hdr_acts.ensure<PpP1Act>(C.p1_hdr_acts_cap);
    C.p1_hdr_deps.ensure<HdrCacheDep>(C.p1_hdr_deps_cap);
    uint32_t* d_p1b = C.p1_hdr_bumps.ensure<uint32_t>(8);
    CUDA_CHECK(cudaMemset(d_p1s, 0, sizeof(uint32_t) * (vfs.num_files + 1)));
    CUDA_CHECK(cudaMemset(d_p1b, 0, sizeof(uint32_t) * 8));

    // Initialize persistent 2-way dep-verified per-directive #if fallback cache!
    C.if_fb_deps_cap = heavy_hdrs ? 32768u : 8192u;
    size_t iffb_slots = ((size_t)total_dirs + 1u) * 2u;
    uint32_t* d_iffbs = C.if_fb_state.ensure<uint32_t>(iffb_slots);
    C.if_fb_meta.ensure<PpIfFbMeta>(iffb_slots);
    C.if_fb_deps.ensure<HdrCacheDep>(C.if_fb_deps_cap);
    uint32_t* d_iffbb = C.if_fb_bump.ensure<uint32_t>(4);
    CUDA_CHECK(cudaMemset(d_iffbs, 0, sizeof(uint32_t) * iffb_slots));
    CUDA_CHECK(cudaMemset(d_iffbb, 0, sizeof(uint32_t) * 4));

    if (tr0) {
        cudaEventRecord(p0e[6]);
        CUDA_CHECK(cudaDeviceSynchronize());
        float dfa_ms=0, pre_ms=0, cls_ms=0, lnk_ms=0, tmp_ms=0, fld_ms=0;
        float cm_ms=0, cg_ms=0, psc_ms=0, pgc_ms=0, pse_ms=0, pge_ms=0;
        cudaEventElapsedTime(&dfa_ms, p0e[0], p0e[1]);
        cudaEventElapsedTime(&pre_ms, p0e[1], p0e[2]);
        cudaEventElapsedTime(&cls_ms, p0e[2], p0e[3]);
        cudaEventElapsedTime(&lnk_ms, p0e[3], p0e[4]);
        cudaEventElapsedTime(&tmp_ms, p0e[4], p0e[5]);
        cudaEventElapsedTime(&fld_ms, p0e[5], p0e[6]);
        cudaEventElapsedTime(&cm_ms,  p0e[2], p0c[0]);
        cudaEventElapsedTime(&cg_ms,  p0c[0], p0c[1]);
        cudaEventElapsedTime(&psc_ms, p0c[1], p0c[2]);
        cudaEventElapsedTime(&pgc_ms, p0c[2], p0c[3]);
        cudaEventElapsedTime(&pse_ms, p0c[3], p0c[4]);
        cudaEventElapsedTime(&pge_ms, p0c[4], p0e[3]);
        fprintf(stderr, "[TRACE-PP] Pass0+Template cached ONCE (vfs_files=%u dirs=%u vmd_defs=%u folded_ifs=%u/%u tmpl_nc=%u tmpl_pp=%uB) [dfa=%.2f pre=%.2f cls=%.2f(cm=%.2f cg=%.2f psc=%.2f pgc=%.2f pse=%.2f pge=%.2f) lnk=%.2f tmpl=%.2f fold=%.2f]\n",
                vfs.num_files, total_dirs, C.num_vmd_defs, h_folded, h_num_ifs, tmpl_nc, C.tmpl_pp_len,
                dfa_ms, pre_ms, cls_ms, cm_ms, cg_ms, psc_ms, pgc_ms, pse_ms, pge_ms, lnk_ms, tmp_ms, fld_ms);
        fflush(stderr);
    }

    C.cached_vfs_data    = vfs.d_data;
    C.cached_num_files   = vfs.num_files;
    C.cached_predefs_len = vfs.predefs_len;
}

// ============================================================
// Main Entry Point: run_gpu_preprocessor
// ============================================================
inline void run_gpu_preprocessor(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    double& out_ms,
    bool save_as_pchs = false,
    const int8_t* d_tu_pch_id = nullptr)
{
    GpuPpCache& C = g_pp_cache;
    C.init_events();

    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    CUDA_CHECK(cudaEventRecord(C.e0));

    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    PpTraceEvents<6> trace(tr);
    auto et0 = trace.events[0], et1 = trace.events[1], et2 = trace.events[2], et3 = trace.events[3];

    // Pass 0 (cached across all waves!)
    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs);
    if (tr) cudaEventRecord(et0);

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = linux_hdrs ? 49152u : 16384u;
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = (num_tus <= 16u) ? 65536u : (linux_hdrs ? 16384u : 8192u);
    const uint32_t sm_cnt            = (uint32_t)gpu_dev_info().sm_count;
    const uint32_t max_w2            = sm_cnt * 2u;
    const uint32_t max_w16           = sm_cnt * 16u;
    const uint32_t max_exp_w         = (gpu_dev_info().vram_bytes >= (20ULL << 30)) ? max_w16 : ((sm_cnt * 8u < 512u) ? (sm_cnt * 8u) : 512u);
    const uint32_t skel_workers      = (num_tus < max_w2) ? num_tus : max_w2;
    const uint32_t skel_scratch_sz   = 98304u;

    uint16_t*   d_all_hash   = C.all_hash.ensure<uint16_t>((size_t)num_tus * hash_cap_per_tu);
    PpMacroVer* d_all_macros = C.all_macros.ensure<PpMacroVer>((size_t)num_tus * max_macros_per_tu);
    uint32_t*   d_all_bloom  = C.all_bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
    uint32_t*   d_all_once   = C.all_once.ensure<uint32_t>((size_t)num_tus * once_words);
    PpTuState*  d_states     = C.states.ensure<PpTuState>(num_tus);
    char*       d_skel_scr   = C.skel_scr.ensure<char>((size_t)skel_workers * skel_scratch_sz);
    PpChunk*    d_raw_chunks = C.raw_chunks.ensure<PpChunk>((size_t)num_tus * max_chunks_per_tu);
    uint32_t*   d_tu_ccnt    = C.tu_ccnt.ensure<uint32_t>(num_tus + 1);
    uint32_t*   d_tu_coff    = C.tu_coff.ensure<uint32_t>(num_tus + 1);
    uint32_t*   d_cnts       = C.counters.ensure<uint32_t>(40);

    CUDA_CHECK(cudaMemset(d_tu_ccnt, 0, (num_tus + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 15 * sizeof(uint32_t)));

    std::vector<PpTuState> h_states(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        PpTuState& s = h_states[t];
        memset(&s, 0, sizeof(s));
        s.hash_head   = d_all_hash   + (size_t)t * hash_cap_per_tu;
        s.hash_cap    = hash_cap_per_tu;
        s.macros      = d_all_macros + (size_t)t * max_macros_per_tu;
        s.max_macros  = max_macros_per_tu;
        s.bloom       = d_all_bloom  + (size_t)t * PP_BLOOM_WORDS;
        s.pragma_once = d_all_once   + (size_t)t * once_words;
    }
    CUDA_CHECK(cudaMemcpy(d_states, h_states.data(), sizeof(PpTuState) * num_tus, cudaMemcpyHostToDevice));

    // Clone pre-expanded -D + -include template (or Multi-PCH snapshot!) into all TUs in wave (~0.3ms!)
    const PpTuState* d_pch_st = (!save_as_pchs && C.num_pch_states > 0 && d_tu_pch_id)
                                ? (const PpTuState*)C.pch_states.ptr : nullptr;
    k_pp_clone_template<<<num_tus, 256>>>(
        (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
        d_states, num_tus, once_words);

    PpVfsShared sh{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        (const char*)C.tmpl_pp_buf.ptr,
        C.tmpl_pp_len,
        (const IfBcInst*)C.if_bc.ptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr
    };

    PpP1HdrCache p1h{
        (uint32_t*)C.p1_hdr_state.ptr,
        (PpP1HdrMeta*)C.p1_hdr_meta.ptr,
        (PpP1Act*)C.p1_hdr_acts.ptr,
        (HdrCacheDep*)C.p1_hdr_deps.ptr,
        (uint32_t*)C.p1_hdr_bumps.ptr,
        C.p1_hdr_acts_cap,
        C.p1_hdr_deps_cap
    };

    PpIfFbCache iffb{
        (uint32_t*)C.if_fb_state.ptr,
        (PpIfFbMeta*)C.if_fb_meta.ptr,
        (HdrCacheDep*)C.if_fb_deps.ptr,
        (uint32_t*)C.if_fb_bump.ptr,
        C.if_fb_deps_cap,
        (const uint32_t*)C.global_bloom.ptr
    };
    uint32_t* d_fb_tus = C.fb_tus.ensure<uint32_t>(num_tus + 1);

    // Pass 1: Lean ~30KB SASS k_pp_skeleton_fast (32-lane warp-parallel p1hdr replay) + exact fallback for rare TUs!
    uint32_t* d_p1_prof = nullptr;
    uint32_t* d_fb_diag = nullptr;
    if (tr) {
        d_p1_prof = d_cnts + 20;
        d_fb_diag = d_cnts + 36;
        CUDA_CHECK(cudaMemset(d_p1_prof, 0, 20 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset((uint32_t*)C.p1_hdr_bumps.ptr + 2, 0, 2 * sizeof(uint32_t)));
    }
    // d_cnts[5]=next_tu_fast, d_cnts[16]=num_fb, d_cnts[17]=next_tu_slow
    k_pp_skeleton_fast<<<skel_workers, 32>>>(
        vfs, sh, d_tus, num_tus, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
        d_p1_prof, p1h, iffb, once_words, d_fb_tus, d_cnts + 16, d_fb_diag);
    uint32_t h_num_fb = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_fb, d_cnts + 16, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (tr && d_fb_diag) {
        if (h_num_fb > 0) {
            uint32_t fd[4] = {};
            CUDA_CHECK(cudaMemcpy(fd, d_fb_diag, sizeof(fd), cudaMemcpyDeviceToHost));
            char dtxt[96] = "";
            if (fd[2] < C.total_dirs) {
                VfsDirEntry de{};
                CUDA_CHECK(cudaMemcpy(&de, (const VfsDirEntry*)C.dirs.ptr + fd[2], sizeof(de), cudaMemcpyDeviceToHost));
                uint32_t dl = (de.global_end > de.global_start) ? (de.global_end - de.global_start) : 0;
                if (dl > 95) dl = 95;
                if (de.global_start + dl <= vfs.data_size) {
                    CUDA_CHECK(cudaMemcpy(dtxt, vfs.d_data + de.global_start, dl, cudaMemcpyDeviceToHost));
                    for (uint32_t q = 0; q < dl; q++) if (dtxt[q] == '\n' || dtxt[q] == '\r') dtxt[q] = ' ';
                    dtxt[dl] = '\0';
                }
            }
            fprintf(stderr, "[TRACE-PP-P1-FB] h_num_fb=%u/%u first(fid=%u reason=%u dir=%u iffb_st=%u txt=\"%s\")\n",
                    h_num_fb, num_tus, fd[0], fd[1], fd[2], fd[3], dtxt);
        }
    }
    if (h_num_fb > 0) {
        k_pp_clone_template<<<h_num_fb, 256>>>(
            (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
            d_states, h_num_fb, once_words, d_fb_tus);
        uint32_t fb_workers = (h_num_fb < max_w2) ? h_num_fb : max_w2;
        k_pp_skeleton<<<fb_workers, 32>>>(
            vfs, sh, d_tus, h_num_fb, d_cnts + 17, d_states, d_skel_scr, skel_scratch_sz,
            (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
            (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
            (const uint8_t*)C.file_pure_guard.ptr,
            d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
            d_p1_prof, p1h, once_words, iffb, d_fb_tus);
    }
    pp_check_states(d_states, num_tus, "preprocessor skeleton");
    if (save_as_pchs && num_tus > 0) {
        // Persist post-skeleton PCH macro & pragma_once states in VRAM for all subsequent waves!
        uint16_t*   dp_hash   = C.pch_hash.ensure<uint16_t>((size_t)num_tus * hash_cap_per_tu);
        PpMacroVer* dp_macros = C.pch_macros.ensure<PpMacroVer>((size_t)num_tus * max_macros_per_tu);
        uint32_t*   dp_bloom  = C.pch_bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
        uint32_t*   dp_once   = C.pch_once.ensure<uint32_t>((size_t)num_tus * once_words);
        PpTuState*  dp_states = C.pch_states.ensure<PpTuState>(num_tus);
        std::vector<PpTuState> hp_st(num_tus);
        for (uint32_t k = 0; k < num_tus; k++) {
            memset(&hp_st[k], 0, sizeof(PpTuState));
            hp_st[k].hash_head   = dp_hash   + (size_t)k * hash_cap_per_tu;
            hp_st[k].hash_cap    = hash_cap_per_tu;
            hp_st[k].macros      = dp_macros + (size_t)k * max_macros_per_tu;
            hp_st[k].max_macros  = max_macros_per_tu;
            hp_st[k].bloom       = dp_bloom  + (size_t)k * PP_BLOOM_WORDS;
            hp_st[k].pragma_once = dp_once   + (size_t)k * once_words;
        }
        CUDA_CHECK(cudaMemcpy(dp_states, hp_st.data(), sizeof(PpTuState) * num_tus, cudaMemcpyHostToDevice));
        k_pp_save_pch_states<<<num_tus, 256>>>(d_states, dp_states, num_tus, once_words);
        C.num_pch_states = num_tus;
    }
    if (tr) cudaEventRecord(et1);

    size_t tb = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb, d_tu_ccnt, d_tu_coff, num_tus + 1));
    void* d_tmp = C.cub_tmp.ensure<uint8_t>(tb + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_tu_ccnt, d_tu_coff, num_tus + 1));

    uint32_t raw_total = 0;
    CUDA_CHECK(cudaMemcpy(&raw_total, d_tu_coff + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    PpChunk*  d_raw_flat  = C.raw_flat_chunks.ensure<PpChunk>(raw_total + 1);
    uint32_t* d_split_cnt = C.split_cnt.ensure<uint32_t>(raw_total + 1);
    uint32_t* d_split_off = C.split_off.ensure<uint32_t>(raw_total + 1);
    uint32_t* d_tu_ccnt_f = C.tu_ccnt_final.ensure<uint32_t>(num_tus + 1);
    uint32_t* d_tu_coff_f = C.tu_coff_final.ensure<uint32_t>(num_tus + 1);
    CUDA_CHECK(cudaMemset(d_split_cnt + raw_total, 0, sizeof(uint32_t)));

    k_pp_compact_chunks<<<num_tus, 128>>>(d_raw_chunks, d_tu_ccnt, d_tu_coff, num_tus, max_chunks_per_tu, d_raw_flat);

    // Zero-scan O(1) Pass 1.5: expand raw gaps via Pass 0's pre-split VfsSubChunk table! (<0.6ms on Linux 695!)
    if (raw_total > 0) {
        uint32_t rgrid = (raw_total + 255u) / 256u;
        k_pp_presplit_count<<<rgrid, 256u>>>(
            d_raw_flat, raw_total, (const uint32_t*)C.gap_sub_cnt.ptr, C.num_vfs_gaps, d_split_cnt);
        size_t tbs = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbs, d_split_cnt, d_split_off, raw_total + 1));
        d_tmp = C.cub_tmp.ensure<uint8_t>(tbs + 16);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tbs, d_split_cnt, d_split_off, raw_total + 1));

        uint32_t total_chunks_tmp = 0;
        CUDA_CHECK(cudaMemcpy(&total_chunks_tmp, d_split_off + raw_total, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        PpChunk* d_fc_tmp = C.flat_chunks.ensure<PpChunk>(total_chunks_tmp + 1);
        k_pp_presplit_emit<<<rgrid, 256u>>>(
            d_raw_flat, raw_total, (const uint32_t*)C.gap_sub_off.ptr, (const uint32_t*)C.gap_sub_cnt.ptr,
            (const VfsSubChunk*)C.vfs_subchunks.ptr, C.num_vfs_gaps, d_split_off, d_fc_tmp);
        k_pp_remap_tu_chunks<<<(num_tus + 64u) / 64u, 64u>>>(d_tu_coff, d_split_off, num_tus, d_tu_coff_f, d_tu_ccnt_f);
    } else {
        CUDA_CHECK(cudaMemset(d_tu_coff_f, 0, sizeof(uint32_t) * (num_tus + 1)));
        CUDA_CHECK(cudaMemset(d_tu_ccnt_f, 0, sizeof(uint32_t) * (num_tus + 1)));
    }
    if (tr) cudaEventRecord(et3);

    std::vector<uint32_t> h_tu_coff(num_tus + 1);
    CUDA_CHECK(cudaMemcpy(h_tu_coff.data(), d_tu_coff_f, sizeof(uint32_t) * (num_tus + 1), cudaMemcpyDeviceToHost));
    uint32_t total_chunks = h_tu_coff[num_tus];

    PpChunk*  d_flat_chunks = C.flat_chunks.ensure<PpChunk>(total_chunks + 1);
    uint32_t* d_cout_len    = C.cout_len.ensure<uint32_t>(total_chunks + 1);
    uint32_t* d_cout_off    = C.cout_off.ensure<uint32_t>(total_chunks + 1);
    uint64_t* d_stage_off   = C.stage_off.ensure<uint64_t>(total_chunks + 1);
    CUDA_CHECK(cudaMemset(d_cout_len, 0, sizeof(uint32_t) * (total_chunks + 1)));
    d_tu_coff = d_tu_coff_f;
    d_tu_ccnt = d_tu_ccnt_f;

    // Build TU-grouped tiles (128 chunks/tile -> each block loads 16KB SMEM Bloom filter ONCE per tile!)
    std::vector<PpTile> h_tiles;
    h_tiles.reserve(total_chunks / 64 + num_tus);
    const uint32_t TILE_CHUNKS = 128;
    for (uint32_t t = 0; t < num_tus; t++) {
        uint32_t cs = h_tu_coff[t], ce = h_tu_coff[t + 1];
        for (uint32_t p = cs; p < ce; p += TILE_CHUNKS) {
            h_tiles.push_back({t, p, (p + TILE_CHUNKS < ce) ? (p + TILE_CHUNKS) : ce});
        }
    }
    uint32_t num_tiles = (uint32_t)h_tiles.size();
    PpTile* d_tiles = C.tiles.ensure<PpTile>(num_tiles ? num_tiles : 1);
    if (num_tiles > 0) CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles.data(), sizeof(PpTile) * num_tiles, cudaMemcpyHostToDevice));

    // Pass 2: 2-Phase Expansion!
    //   2a: 20,480-thread fast-path & 2-way d_dir_cache resolver (16KB SMEM Bloom, 0 recursion!)
    //   2b: Zero-divergence <<<min(misses, 640), 1>>> persistent expander (16 warps/SM, 64KB scratch/warp!)
    uint32_t max_wb  = sm_cnt * 6u;
    uint32_t wblocks = (num_tiles < max_wb) ? num_tiles : max_wb;
    if (wblocks < 1) wblocks = 1;
    uint32_t* d_miss_cids = C.miss_cids.ensure<uint32_t>(total_chunks + 1);
    // d_cnts[6]=next_tile, d_cnts[7]=num_misses, d_cnts[10]=next_miss
    CUDA_CHECK(cudaMemset(d_cnts + 6, 0, 10 * sizeof(uint32_t)));

    uint32_t* d_hcb = (uint32_t*)C.hcache_bumps.ptr;
    PpHdrCacheDev hc{
        (uint32_t*)C.hcache_state.ptr,
        (HdrCacheMeta*)C.hcache_meta.ptr,
        (HdrCacheDep*)C.hcache_deps.ptr,
        d_hcb + 1,
        C.hcache_deps_cap,
        (char*)C.hcache_buf.ptr,
        d_hcb + 0,
        C.hcache_buf_cap,
        (const uint32_t*)C.global_bloom.ptr,
        C.hcache_buckets - 1u
    };
    if (tr) CUDA_CHECK(cudaMemset(d_hcb + 2, 0, sizeof(uint32_t) * 14));

    uint32_t num_misses = 0;
    uint32_t tr_nh = 0, tr_nu = 0, tr_nd = 0, tr_nr = 0;
    auto et_fr = trace.events[4], et_exp1 = trace.events[5];
    char* d_stage_buf = (char*)C.stage_buf.ptr;
    if (num_tiles > 0) {
        k_pp_fast_resolve<<<wblocks, 128>>>(
            sh, hc, d_states, d_flat_chunks, d_tiles, num_tiles, d_cnts + 6,
            d_cout_len, d_stage_off, d_miss_cids, d_cnts + 7, tr ? (d_hcb + 2) : nullptr);
        if (tr) cudaEventRecord(et_fr);
        CUDA_CHECK(cudaMemcpy(&num_misses, d_cnts + 7, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (num_misses > 0) {
            uint64_t stage_cap = (uint64_t)num_misses * 8192ULL + (64ULL * 1024 * 1024);
            if (stage_cap < 128ULL * 1024 * 1024) stage_cap = 128ULL * 1024 * 1024;
            if (stage_cap > 512ULL * 1024 * 1024) stage_cap = 512ULL * 1024 * 1024;
            d_stage_buf = C.stage_buf.ensure<char>(stage_cap);
            auto* progress = C.stage_progress.ensure<PpStageProgress>(1);
            CUDA_CHECK(cudaMemset(progress, 0, sizeof(*progress)));
            const uint32_t exp_scratch_sz  = 524288u;
            const uint32_t worker_out_cap  = 393216u;

            auto launch_expand_tu_sorted = [&](const uint32_t* d_h, uint32_t n_h,
                                               const uint32_t* d_u, uint32_t n_u,
                                               const uint32_t* d_e, uint32_t n_e,
                                               uint32_t* d_next_m) {
                uint32_t tot_m = n_h + n_u + n_e;
                if (tot_m == 0u) return;
                const uint32_t* d_feed = d_u;
                if (num_tus > 1u && tot_m > 256u) {
                    // 100% GPU-resident 2-pass TU sort (ZERO host sync!):
                    // [0..n_h) = TU-sorted super-heavy stragglers (launch at t=0.00ms!)
                    // [n_h..tot_m) = TU-sorted bulk chunks (~10 active TUs in 6MB L2 at any instant!)
                    uint32_t* d_hcnt = C.tu_hcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_ucnt = C.tu_mcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hoff = C.tu_hoff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_uoff = C.tu_moff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hpos = C.tu_hpos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_upos = C.tu_upos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    CUDA_CHECK(cudaMemset(d_hcnt, 0, sizeof(uint32_t) * (num_tus + 1)));
                    CUDA_CHECK(cudaMemset(d_ucnt, 0, sizeof(uint32_t) * (num_tus + 1)));
                    CUDA_CHECK(cudaMemset(d_hpos, 0, sizeof(uint32_t) * (num_tus + 1)));
                    CUDA_CHECK(cudaMemset(d_upos, 0, sizeof(uint32_t) * (num_tus + 1)));

                    uint32_t mgrid = (tot_m + 127u) / 128u;
                    k_pp_count_tu_misses<<<mgrid, 128u>>>(d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hcnt, d_ucnt);
                    size_t tbm = 0;
                    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbm, d_ucnt, d_uoff, num_tus + 1));
                    void* d_tmpm = C.cub_tmp.ensure<uint8_t>(tbm + 16);
                    if (n_h > 0u) CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmpm, tbm, d_hcnt, d_hoff, num_tus + 1));
                    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmpm, tbm, d_ucnt, d_uoff, num_tus + 1));
                    k_pp_scatter_tu_misses<<<mgrid, 128u>>>(d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hoff, d_uoff, d_hpos, d_upos, d_scid);
                    d_feed = d_scid;
                } else if (n_h > 0u || n_e > 0u) {
                    // Small single-TU merge into sorted_cids without CUB
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    if (n_h > 0u) CUDA_CHECK(cudaMemcpy(d_scid, d_h, sizeof(uint32_t) * n_h, cudaMemcpyDeviceToDevice));
                    if (n_u > 0u) CUDA_CHECK(cudaMemcpy(d_scid + n_h, d_u, sizeof(uint32_t) * n_u, cudaMemcpyDeviceToDevice));
                    if (n_e > 0u) CUDA_CHECK(cudaMemcpy(d_scid + n_h + n_u, d_e, sizeof(uint32_t) * n_e, cudaMemcpyDeviceToDevice));
                    d_feed = d_scid;
                }

                uint32_t ew = (tot_m < max_exp_w) ? tot_m : max_exp_w;
                char* d_exp_scr   = C.exp_scr.ensure<char>((size_t)ew * exp_scratch_sz);
                char* d_wout      = C.worker_out.ensure<char>((size_t)ew * worker_out_cap);
                PpCallCache* d_cc = C.exp_ccache.ensure<PpCallCache>(ew);
                char* d_cct       = C.exp_cc_text.ensure<char>((size_t)ew * PP_CCACHE_TEXT_CAP);
                CUDA_CHECK(cudaMemset(d_cc, 0, sizeof(PpCallCache) * ew));
                k_pp_expand_misses<<<ew, 1>>>(
                    vfs, sh, hc, d_states, d_flat_chunks, d_feed, tot_m, d_next_m,
                    d_exp_scr, exp_scratch_sz, d_wout, worker_out_cap, d_stage_buf, progress, C.stage_buf.cap,
                    d_cout_len, d_stage_off, tr ? (d_hcb + 2) : nullptr, d_cc, d_cct);
            };

            if (num_misses > 256u) {
                uint32_t* d_dht   = C.dedup_ht.ensure<uint32_t>(65536u);
                uint32_t* d_heavy = C.heavy_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_uniq  = C.uniq_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_dup   = C.dup_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_rem   = C.rem_cids.ensure<uint32_t>(num_misses);
                CUDA_CHECK(cudaMemset(d_dht, 0, 65536u * sizeof(uint32_t)));
                CUDA_CHECK(cudaMemset(d_cnts + 11, 0, 6 * sizeof(uint32_t))); // [11]=uniq,[12]=dup,[13]=rem,[14]=next2,[15]=heavy

                k_pp_dedup_misses<<<(num_misses + 127u) / 128u, 128u>>>(
                    vfs.d_data, (const uint32_t*)C.sheavy_bloom.ptr,
                    d_flat_chunks, d_miss_cids, num_misses, d_dht,
                    d_heavy, d_cnts + 15, d_uniq, d_cnts + 11, d_dup, d_cnts + 12);
                uint32_t h_ud[5] = {};
                CUDA_CHECK(cudaMemcpy(h_ud, d_cnts + 11, sizeof(uint32_t) * 5, cudaMemcpyDeviceToHost));
                uint32_t n_uniq = h_ud[0], n_dup = h_ud[1], n_heavy = h_ud[4];
                tr_nh = n_heavy; tr_nu = n_uniq; tr_nd = n_dup;

                bool two_stage_dup = (n_dup >= 2048u);
                uint32_t n_extra1 = two_stage_dup ? 0u : n_dup;
                launch_expand_tu_sorted(d_heavy, n_heavy, d_uniq, n_uniq, n_extra1 ? d_dup : nullptr, n_extra1, d_cnts + 10);
                if (tr) cudaEventRecord(et_exp1);
                if (two_stage_dup) {
                    k_pp_recheck_dups<<<(n_dup + 127u) / 128u, 128u>>>(
                        sh, hc, d_states, d_flat_chunks, d_dup, n_dup,
                        d_cout_len, d_stage_off, d_rem, d_cnts + 13, tr ? (d_hcb + 2) : nullptr);
                    uint32_t n_rem = 0;
                    CUDA_CHECK(cudaMemcpy(&n_rem, d_cnts + 13, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    tr_nr = n_rem;
                    if (n_rem > 0) {
                        launch_expand_tu_sorted(nullptr, 0u, d_rem, n_rem, nullptr, 0u, d_cnts + 14);
                    }
                }
            } else {
                launch_expand_tu_sorted(nullptr, 0u, d_miss_cids, num_misses, nullptr, 0u, d_cnts + 10);
                if (tr) cudaEventRecord(et_exp1);
            }
            // Both dedup passes may have written to the old allocation.
            // Revisit every original miss after growth, including duplicates.
            while (pp_retry_stage(progress, C.stage_buf, d_stage_buf, "preprocessor expansion")) {
                CUDA_CHECK(cudaMemset(d_cnts + 10, 0, sizeof(uint32_t)));
                launch_expand_tu_sorted(nullptr, 0u, d_miss_cids, num_misses, nullptr, 0u, d_cnts + 10);
            }
        } else {
            if (tr) cudaEventRecord(et_exp1);
        }
    } else {
        if (tr) { cudaEventRecord(et_fr); cudaEventRecord(et_exp1); }
    }
    if (tr) cudaEventRecord(et2);

    uint32_t total_pp_bytes = pp_scan_lengths(C.cub_tmp, d_cout_len, d_cout_off, total_chunks, "preprocessor output");

    if (total_pp_bytes + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = total_pp_bytes + (total_pp_bytes >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = total_pp_bytes;

    // Coalesced warp-per-chunk gather into contiguous ts.d_src!
    if (total_chunks > 0) {
        k_pp_gather_chunks<<<sm_cnt * 4u, 128>>>(
            vfs.d_data, sh.tmpl_pp_buf, hc.buf, d_stage_buf,
            d_flat_chunks, d_cout_len, d_cout_off, d_stage_off, total_chunks, ts.d_src);
    }
    k_pp_fill_tu_offsets<<<(num_tus + 63) / 64, 64>>>(d_tu_coff, d_tu_ccnt, d_cout_off, num_tus, d_tus);

    CUDA_CHECK(cudaEventRecord(C.e1));
    CUDA_CHECK(cudaEventSynchronize(C.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, C.e0, C.e1));
    if (tr) {
        float m0 = 0, m1 = 0, m15 = 0, m2 = 0, m3 = 0, m2_fr = 0, m2_e1 = 0, m2_e2 = 0;
        cudaEventElapsedTime(&m0, C.e0, et0);
        cudaEventElapsedTime(&m1, et0, et1);
        cudaEventElapsedTime(&m15, et1, et3);
        cudaEventElapsedTime(&m2, et3, et2);
        cudaEventElapsedTime(&m2_fr, et3, et_fr);
        cudaEventElapsedTime(&m2_e1, et_fr, et_exp1);
        cudaEventElapsedTime(&m2_e2, et_exp1, et2);
        cudaEventElapsedTime(&m3, et2, C.e1);
        uint32_t hcs[16] = {};
        CUDA_CHECK(cudaMemcpy(hcs, d_hcb, sizeof(uint32_t) * 16, cudaMemcpyDeviceToHost));
        char slow_path[256] = "?";
        if (hcs[11] < vfs.num_files) {
            VfsFileEntry fe{};
            CUDA_CHECK(cudaMemcpy(&fe, vfs.d_files + hcs[11], sizeof(fe), cudaMemcpyDeviceToHost));
            uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
            CUDA_CHECK(cudaMemcpy(slow_path, vfs.d_paths + fe.path_off, pl, cudaMemcpyDeviceToHost));
            slow_path[pl] = '\0';
        }
        fprintf(stderr, "[TRACE-PP-SPLIT] Pass0=%.2fms | Pass1=%.2fms | Pass1.5=%.2fms | Pass2=%.2fms[fr=%.2f e1=%.2f e2=%.2f H=%u U=%u D=%u R=%u] | Gather=%.2fms (chunks=%u pp=%uB hit=%u fill=%u raw=%u vfail=%u dovf=%u st3=%u nhdr=%u busy=%u slow=%uKclk@fid=%u:%u(%u->%uB)[%s] buf=%.1fMB deps=%u)\n",
                m0, m1, m15, m2, m2_fr, m2_e1, m2_e2, tr_nh, tr_nu, tr_nd, tr_nr, m3, total_chunks, total_pp_bytes,
                hcs[2], hcs[3], hcs[8], hcs[4], hcs[5], hcs[6], hcs[7], hcs[9],
                hcs[10], hcs[11], hcs[14], hcs[12], hcs[13], slow_path,
                hcs[0] / 1048576.0, hcs[1]);
        if (d_p1_prof) {
            uint32_t p1[16] = {};
            CUDA_CHECK(cudaMemcpy(p1, d_p1_prof, sizeof(p1), cudaMemcpyDeviceToHost));
            char p1_path[256] = "?";
            if (p1[1] < vfs.num_files) {
                VfsFileEntry fe{};
                CUDA_CHECK(cudaMemcpy(&fe, vfs.d_files + p1[1], sizeof(fe), cudaMemcpyDeviceToHost));
                uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
                CUDA_CHECK(cudaMemcpy(p1_path, vfs.d_paths + fe.path_off, pl, cudaMemcpyDeviceToHost));
                p1_path[pl] = '\0';
            }
            char fb_txt[96] = "";
            if (p1[12] > 0 && p1[13] < vfs.data_size && p1[14] > 0) {
                uint32_t fl = p1[14] < 95 ? p1[14] : 95;
                if (p1[13] + fl > vfs.data_size) fl = vfs.data_size - p1[13];
                CUDA_CHECK(cudaMemcpy(fb_txt, vfs.d_data + p1[13], fl, cudaMemcpyDeviceToHost));
                for (uint32_t k = 0; k < fl; k++) if (fb_txt[k] == '\n' || fb_txt[k] == '\r') fb_txt[k] = ' ';
                fb_txt[fl] = '\0';
            }
            uint32_t p1b[4] = {};
            if (C.p1_hdr_bumps.ptr) CUDA_CHECK(cudaMemcpy(p1b, C.p1_hdr_bumps.ptr, sizeof(p1b), cudaMemcpyDeviceToHost));
            fprintf(stderr, "[TRACE-PP-P1] slow_tu=%uKclk@fid=%u[%s] (gap=%uKclk def=%uKclk inc=%uKclk if=%uKclk[dir=%u fb=%u fbKclk=%u maxFb=%uKclk:\"%s\"] dirs=%u gapB=%u chunks=%u p1hdr[hit=%u fill=%u acts=%u])\n",
                    p1[0], p1[1], p1_path, p1[2], p1[3], p1[4], p1[5], p1[9], p1[10], p1[11], p1[12], fb_txt, p1[6], p1[7], p1[8], p1b[2], p1b[3], p1b[0]);
        }
        fflush(stderr);
    }
    out_ms = ms;
}

// Fast Tier-2 PCH macro-state refresh (when .c files changed while PCH headers are unchanged):
// Runs ONLY Pass 0 + Pass 1 on the K synthetic PCH files to populate C.pch_states with the new VFS's
// vmd_defs & file_ids, skipping Pass 1.5, Pass 2, Gather, Lex, Idx, and ALL of PCH Decl!
inline void run_gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    double& out_ms)
{
    out_ms = 0.0;
    if (num_pchs == 0) return;
    GpuPpCache& C = g_pp_cache;
    C.init_events();

    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    CUDA_CHECK(cudaEventRecord(C.e0));

    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs);

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = linux_hdrs ? 49152u : 16384u;
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = 65536u;
    const uint32_t skel_scratch_sz   = 65536u;

    uint16_t*   d_all_hash   = C.all_hash.ensure<uint16_t>((size_t)num_pchs * hash_cap_per_tu);
    PpMacroVer* d_all_macros = C.all_macros.ensure<PpMacroVer>((size_t)num_pchs * max_macros_per_tu);
    uint32_t*   d_all_bloom  = C.all_bloom.ensure<uint32_t>((size_t)num_pchs * PP_BLOOM_WORDS);
    uint32_t*   d_all_once   = C.all_once.ensure<uint32_t>((size_t)num_pchs * once_words);
    PpTuState*  d_states     = C.states.ensure<PpTuState>(num_pchs);
    char*       d_skel_scr   = C.skel_scr.ensure<char>((size_t)num_pchs * skel_scratch_sz);
    PpChunk*    d_raw_chunks = C.raw_chunks.ensure<PpChunk>((size_t)num_pchs * max_chunks_per_tu);
    uint32_t*   d_tu_ccnt    = C.tu_ccnt.ensure<uint32_t>(num_pchs + 1);
    uint32_t*   d_cnts       = C.counters.ensure<uint32_t>(40);

    CUDA_CHECK(cudaMemset(d_tu_ccnt, 0, (num_pchs + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 15 * sizeof(uint32_t)));

    std::vector<PpTuState> h_states(num_pchs);
    for (uint32_t t = 0; t < num_pchs; t++) {
        PpTuState& s = h_states[t];
        memset(&s, 0, sizeof(s));
        s.hash_head   = d_all_hash   + (size_t)t * hash_cap_per_tu;
        s.hash_cap    = hash_cap_per_tu;
        s.macros      = d_all_macros + (size_t)t * max_macros_per_tu;
        s.max_macros  = max_macros_per_tu;
        s.bloom       = d_all_bloom  + (size_t)t * PP_BLOOM_WORDS;
        s.pragma_once = d_all_once   + (size_t)t * once_words;
    }
    CUDA_CHECK(cudaMemcpy(d_states, h_states.data(), sizeof(PpTuState) * num_pchs, cudaMemcpyHostToDevice));

    k_pp_clone_template<<<num_pchs, 256>>>(
        (const PpTuState*)C.tmpl_state.ptr, nullptr, nullptr,
        d_states, num_pchs, once_words);

    PpVfsShared sh{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        (const char*)C.tmpl_pp_buf.ptr,
        C.tmpl_pp_len,
        (const IfBcInst*)C.if_bc.ptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr
    };

    PpP1HdrCache p1h{
        (uint32_t*)C.p1_hdr_state.ptr,
        (PpP1HdrMeta*)C.p1_hdr_meta.ptr,
        (PpP1Act*)C.p1_hdr_acts.ptr,
        (HdrCacheDep*)C.p1_hdr_deps.ptr,
        (uint32_t*)C.p1_hdr_bumps.ptr,
        C.p1_hdr_acts_cap,
        C.p1_hdr_deps_cap
    };

    PpIfFbCache iffb{
        (uint32_t*)C.if_fb_state.ptr,
        (PpIfFbMeta*)C.if_fb_meta.ptr,
        (HdrCacheDep*)C.if_fb_deps.ptr,
        (uint32_t*)C.if_fb_bump.ptr,
        C.if_fb_deps_cap,
        (const uint32_t*)C.global_bloom.ptr
    };
    k_pp_skeleton<<<num_pchs, 32>>>(
        vfs, sh, d_pch_tus, num_pchs, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, nullptr, nullptr, p1h, once_words, iffb);

    pp_check_states(d_states, num_pchs, "preprocessor PCH refresh");
    uint16_t*   dp_hash   = C.pch_hash.ensure<uint16_t>((size_t)num_pchs * hash_cap_per_tu);
    PpMacroVer* dp_macros = C.pch_macros.ensure<PpMacroVer>((size_t)num_pchs * max_macros_per_tu);
    uint32_t*   dp_bloom  = C.pch_bloom.ensure<uint32_t>((size_t)num_pchs * PP_BLOOM_WORDS);
    uint32_t*   dp_once   = C.pch_once.ensure<uint32_t>((size_t)num_pchs * once_words);
    PpTuState*  dp_states = C.pch_states.ensure<PpTuState>(num_pchs);
    std::vector<PpTuState> hp_st(num_pchs);
    for (uint32_t k = 0; k < num_pchs; k++) {
        memset(&hp_st[k], 0, sizeof(PpTuState));
        hp_st[k].hash_head   = dp_hash   + (size_t)k * hash_cap_per_tu;
        hp_st[k].hash_cap    = hash_cap_per_tu;
        hp_st[k].macros      = dp_macros + (size_t)k * max_macros_per_tu;
        hp_st[k].max_macros  = max_macros_per_tu;
        hp_st[k].bloom       = dp_bloom  + (size_t)k * PP_BLOOM_WORDS;
        hp_st[k].pragma_once = dp_once   + (size_t)k * once_words;
    }
    CUDA_CHECK(cudaMemcpy(dp_states, hp_st.data(), sizeof(PpTuState) * num_pchs, cudaMemcpyHostToDevice));
    k_pp_save_pch_states<<<num_pchs, 256>>>(d_states, dp_states, num_pchs, once_words);
    C.num_pch_states = num_pchs;

    CUDA_CHECK(cudaEventRecord(C.e1));
    CUDA_CHECK(cudaEventSynchronize(C.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, C.e0, C.e1));
    out_ms = ms;
}

#endif // GPUCC_SYCL
