#pragma once
#include "gpu_pp_expand.cuh"
#ifdef GPUCC_SYCL
#include "gpu_pp_conditions.hpp"
#endif

// ============================================================
// Pass 1: Persistent Work-Stealing O(1) Directive-Jumping Skeleton
// ============================================================
struct PpIncFrame {
    int32_t  file_id;
    uint32_t data_off;
    uint32_t len;
    uint32_t pos;
    uint32_t line;
    uint32_t dir_idx;
    uint32_t dir_end;
    uint32_t base_nl;
    uint32_t act_idx; // non-zero act_end => ftlc-style Pass-1 header replay frame!
    uint32_t act_end;
};

// Evaluate cache dependencies on a copy of the scratch cursor. Insufficient
// room to record the optimization must not invalidate the computed result.
GPUCC_NOINLINE void pp_eval_and_record_if_fb(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch scr,
    PpIfFbCache iffb, uint32_t dir_idx, int64_t res_val)
{
    if (!iffb.state || !iffb.global_bloom) return;
    // 2-way associative per-directive cache (handles directives evaluated under 2 macro contexts!)
    uint32_t slot = UINT32_MAX;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t s = dir_idx * 2u + w;
        uint32_t stv = ld_acquire_u32(iffb.state + s);
        if (stv == 0u) {
            if (gpu::atomic_cas(iffb.state + s, 0u, 1u) == 0u) { slot = s; break; }
        }
    }
    if (slot == UINT32_MAX) return;
    uint32_t lcap = 0, ecap = 0;
    char* lptr = scr.alloc_up_to((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
    char* exp_buf = scr.alloc_up_to(4096u, ecap);
    if (lcap < sizeof(PpDepLog) || ecap < 64u) {
        st_release_u32(iffb.state + slot, 3u);
        return;
    }
    PpDepLog* dlog = (PpDepLog*)lptr;
    dlog->reset();
    PpOutBuf out{exp_buf, ecap - 1u, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, dlog, iffb.global_bloom, nullptr, nullptr, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_directive(ectx, line_no, expr, expr_len, out);
    bool ok = (!scr.err_code && !out.overflow && !dlog->overflow && !ectx.used_dynamic_builtin && dlog->cnt <= PP_MAX_CACHE_DEPS);
    if (ok) {
        uint32_t doff = (dlog->cnt > 0) ? gpu::atomic_add(iffb.dep_bump, dlog->cnt) : 0u;
        if (doff + dlog->cnt <= iffb.deps_cap) {
            for (uint32_t k = 0; k < dlog->cnt; k++) {
                iffb.deps[doff + k] = {dlog->hash[k], dlog->def_id[k], 0u};
            }
            iffb.meta[slot] = {doff, (uint16_t)dlog->cnt, (uint8_t)(res_val != 0 ? 1 : 0), 0u};
#ifndef GPUCC_SYCL
            __threadfence();
#endif
            st_release_u32(iffb.state + slot, 2u);
        } else {
            st_release_u32(iffb.state + slot, 3u);
        }
    } else {
        st_release_u32(iffb.state + slot, 3u);
    }
}

GPUCC_NOINLINE bool pp_verify_dep_list_serial(
    const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    gpu::Uint4 raw = *(const gpu::Uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        return false;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                gpu::Uint4 raw = *(const gpu::Uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

GPUCC_NOINLINE void run_pp_skeleton_one(
    uint32_t tu,
    int32_t root_fid,
    bool is_template_build,
    const GpuVfs& vfs,
    const PpVfsShared& sh,
    PpTuState& st,
    PpScratch& scr,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* my_chunks,
    uint32_t max_chunks_per_tu,
    uint32_t& out_nchunks,
    PpIncFrame* inc_stk,
    uint32_t* if_endif_stk,
#ifdef GPUCC_SYCL
    bool skip_tmpl_blob)
{
    // The SYCL path reuses the whole wave's directive plan. Keep CUDA's
    // optional recording, counters and bytecode out of this scalar kernel.
    constexpr uint32_t* d_p1_prof = nullptr;
    constexpr uint32_t* d_tmpl_fids = nullptr;
    constexpr PpP1HdrCache p1h{};
    constexpr PpIfFbCache iffb{};
#else
    uint32_t* d_tmpl_fids = nullptr,
    bool skip_tmpl_blob = false,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    int64_t* s_if_vals = nullptr,
    PpIfFbCache iffb = {})
{
#endif
    uint32_t nchunks = 0;
    uint64_t t_tu0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
    uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0, t_if_fb = 0;
    uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0, n_if_fb = 0;
    uint32_t max_fb_kclk = 0, max_fb_off = 0, max_fb_len = 0, max_fb_fid = 0;

    // ftlc-style Per-Header Pass-1 recording state (records 1 pure-guarded header at a time!)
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
    static constexpr uint32_t P1_MAX_REC_ACTS = 2048u;
    static constexpr uint32_t P1_MAX_REC_DEPS = 64u;

    auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
        if (!rec_ok) return;
        if (rec_nacts < P1_MAX_REC_ACTS) {
            rec_acts[rec_nacts++] = {w0, w1, w2};
        } else {
            rec_ok = false;
        }
    };
    auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
        if (!rec_ok) return;
        for (uint32_t k = 0; k < rec_ndeps; k++) {
            if (rec_deps[k].hash == dh) {
                if (rec_deps[k].def_id != ddid) rec_ok = false;
                return;
            }
        }
        if (rec_ndeps < P1_MAX_REC_DEPS) {
            rec_deps[rec_ndeps++] = {dh, ddid, 0u};
        } else {
            rec_ok = false;
        }
    };

    auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
        if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
        uint32_t limit = (is_template_build || (cflags & CHK_TU_END)) ? max_chunks_per_tu
                         : (max_chunks_per_tu > 0 ? max_chunks_per_tu - 1 : 0);
        if (nchunks < limit) {
            PpChunk& c = my_chunks[nchunks++];
            c.tu_id      = tu;
            c.file_id    = fid;
            c.src_off    = global_off;
            c.src_len    = len;
            c.line_start = lstart;
            c.epoch      = st.epoch;
            c.flags      = cflags;
            c.dir_id     = cache_did;
        } else {
            scr.fail(PP_ERR_CHUNKS);
        }
    };

    // O(1) gap emission! ZERO byte scanning in Pass 1 — all chunk splitting runs in parallel Pass 1.5 across 82 SMs!
    auto emit_active_gap = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
        bool is_hdr = (fr.file_id >= 0 && fr.file_id != root_fid);
        if (is_hdr && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
        emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
    };

    int inc_sp = 0;
    int if_sp  = 0;
    uint32_t total_includes = 0;
#ifndef GPUCC_SYCL
    PpIfFastCache if_fc;
    if_fc.init();
#endif

    // Cross-#if/#else/#endif unbalanced-paren macro continuation state (e.g. malloc(\n#ifdef...\n#else...\n#endif\n);)
    int      cont_pbal   = 0;
    int32_t  cont_fid    = -1;
    uint32_t cont_leader = UINT32_MAX;
    uint32_t cont_bytes  = 0;

    auto scan_paren_bal = [&](const char* s, uint32_t len, int bal, uint32_t& out_close_pos) -> int {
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
    };

    auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        const char* fdata = vfs.d_data + fr.data_off;
        if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            uint32_t close_rel = UINT32_MAX;
            int nbal = scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, close_rel);
            if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                rel_s += close_rel;
                cur_did = UINT32_MAX;
                gflags = 0;
                if (rel_s >= rel_e) return;
                // Fall through to emit remainder normally (and check if it opens a new unbalanced paren!)
            } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = nbal;
                cont_bytes += (rel_e - rel_s);
                return;
            } else {
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
            }
        }
        uint32_t prev_nc = nchunks;
        emit_active_gap(fr, rel_s, rel_e, line_s, gflags, cur_did);
        if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc &&
            ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            PpChunk& lc = my_chunks[nchunks - 1];
            if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                // O(1) exact pbal from k_vfs_classify_gaps upper 4 bits (eliminates 5M+ clk scan_paren_bal on sqlite3.c!)
                int b = (int)(gflags >> 4);
                if (b == 0 || b >= 15) {
                    uint32_t dummy_close = UINT32_MAX;
                    b = scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, dummy_close);
                    if (dummy_close != UINT32_MAX) {
                        uint32_t pos = dummy_close;
                        b = 0;
                        while (pos < lc.src_len) {
                            uint32_t sub_c = UINT32_MAX;
                            b = scan_paren_bal(vfs.d_data + lc.src_off + pos, lc.src_len - pos, 0, sub_c);
                            if (sub_c == UINT32_MAX) break;
                            pos += sub_c;
                            b = 0;
                        }
                    }
                }
                if (b > 0) {
                    lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                    lc.dir_id = UINT32_MAX;
                    cont_pbal   = b;
                    cont_fid    = fr.file_id;
                    cont_leader = nchunks - 1;
                    cont_bytes  = lc.src_len;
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

    auto verify_p1_deps = [&](const PpP1HdrMeta& meta) -> bool {
        uint32_t d0 = meta.dep_off, dc = meta.dep_cnt & 0x7FFFFFFFu;
        for (uint32_t k = 0; k < dc; k++) {
            HdrCacheDep dep = p1h.deps[d0 + k];
            if (dep.def_id == UINT32_MAX) {
                if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                    uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        const PpMacroVer& mv = st.macros[cur];
                        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && sh.defs[mv.def_id].name_hash == dep.hash) {
                            return false;
                        }
                        cur = mv.next;
                    }
                }
            } else {
                if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                bool found = false;
                while (cur != PP_HASH_EMPTY) {
                    const PpMacroVer& mv = st.macros[cur];
                    if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && mv.def_id == dep.def_id) {
                        found = true; break;
                    }
                    cur = mv.next;
                }
                if (!found) return false;
            }
        }
        return true;
    };

    auto push_file = [&](int32_t fid) {
        if (inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
            int same_cnt = 0;
            for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == fid) same_cnt++;
            if (same_cnt >= 2) { scr.fail(PP_ERR_INCLUDE_DEPTH); return; }
            total_includes++;
            if (d_tmpl_fids && fid >= 0) d_tmpl_fids[(uint32_t)fid >> 5] |= (1u << ((uint32_t)fid & 31));
            const VfsFileEntry& f = vfs.d_files[fid];
            uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
            if (!is_template_build && p1h.state && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                uint32_t st_h = ld_acquire_u32(p1h.state + fid);
                if (st_h == 2u) {
                    PpP1HdrMeta meta = p1h.meta[fid];
                    if (verify_p1_deps(meta)) {
                        if (p1h.bumps) gpu::atomic_add(p1h.bumps + 2, 1u);
                        if (meta.act_cnt > 0) {
                            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt};
                        }
                        return;
                    }
                } else if (st_h == 0u && rec_fid < 0 && (de - ds) >= 8u && gpu::atomic_cas(p1h.state + fid, 0u, 1u) == 0u) {
                    rec_smark = scr.mark();
                    uint32_t acap = 0, dcap = 0;
                    rec_acts = (PpP1Act*)scr.alloc_up_to(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                    rec_deps = (HdrCacheDep*)scr.alloc_up_to(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                    if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                        rec_fid         = fid;
                        rec_sp          = inc_sp;
                        rec_entry_if_sp = if_sp;
                        rec_entry_epoch = st.epoch;
                        rec_nacts       = 0;
                        rec_ndeps       = 0;
                        rec_ok          = true;
                        rec_child_inc   = false;
                        rec_had_undef   = false;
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

    if (is_template_build) {
        for (uint32_t i = 0; i < num_predefs; i++) {
            pp_install_macro_def(st, sh, d_predef_ids[i]);
        }
        for (int fi = (int)vfs.num_force_inc - 1; fi >= 0; fi--) {
            if (vfs.force_inc_fids[fi] >= 0) push_file(vfs.force_inc_fids[fi]);
        }
    } else {
        // Emit cached pre-expanded forced-header blob as chunk 0 (skipped if cloned from a Multi-PCH!)
        if (!skip_tmpl_blob && sh.tmpl_pp_len > 0) {
            emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
        }
        push_file(root_fid);
    }

    while (inc_sp > 0 && !scr.err_code && !st.err_code) {
        PpIncFrame& fr = inc_stk[inc_sp - 1];

#ifndef GPUCC_SYCL
        // Ultra-fast tight-loop ftlc-style header macro-batch replay (ZERO d_dirs reads, ZERO #if evals!)
        if (fr.act_end > 0u) {
            uint32_t aidx = fr.act_idx;
            uint32_t aend = fr.act_end;
            int32_t  rfid = fr.file_id;
            const PpP1Act* acts = p1h.acts;
            bool pushed_child = false;
            while (aidx < aend) {
                PpP1Act act = acts[aidx++];
                uint8_t ak = (uint8_t)(act.w2 >> 28);
                if (ak == P1ACT_DEF) {
                    uint64_t td0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
                    pp_install_macro_def(st, sh, act.w1, act.w0);
                    if (d_p1_prof) t_def += pp_profile_ticks() - td0;
                } else if (ak == P1ACT_CHUNK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    uint32_t lstart  = act.w2 & 0xFFFFFFu;
                    uint32_t cflags  = (act.w2 >> 24) & 0xFu;
                    emit_chunk(rfid, src_off, src_len, lstart, cflags, act.w1);
                } else if (ak == P1ACT_INC) {
                    uint64_t ti0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
                    if (d_p1_prof) n_inc_vis++;
                    int32_t target = (int32_t)(uint32_t)act.w0;
                    uint32_t word = (uint32_t)target >> 5;
                    uint32_t bit  = 1u << ((uint32_t)target & 31);
                    if (!(st.pragma_once[word] & bit)) {
                        const VfsFileEntry& tf = vfs.d_files[target];
                        bool guarded = (tf.guard_hash != 0 &&
                                        pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                        if (guarded) {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                        } else {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                            fr.act_idx = aidx;
                            push_file(target);
                            if (d_p1_prof) t_inc += pp_profile_ticks() - ti0;
                            pushed_child = true;
                            break;
                        }
                    }
                    if (d_p1_prof) t_inc += pp_profile_ticks() - ti0;
                } else if (ak == P1ACT_UNDEF) {
                    uint64_t td0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
                    pp_undef_macro(st, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                    if (d_p1_prof) t_def += pp_profile_ticks() - td0;
                } else if (ak == P1ACT_PRAGMA_PACK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    emit_chunk(rfid, src_off, src_len, act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                }
            }
            if (!pushed_child) inc_sp--;
            continue;
        }

#endif
        if (fr.dir_idx >= fr.dir_end) {
            if (fr.pos < fr.len) {
                uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
            }
            if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
            if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                    uint32_t aoff = (rec_nacts > 0) ? gpu::atomic_add(p1h.bumps + 0, rec_nacts) : 0u;
                    uint32_t doff = (rec_ndeps > 0) ? gpu::atomic_add(p1h.bumps + 1, rec_ndeps) : 0u;
                    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
                        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
                        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
                        p1h.meta[rec_fid] = {aoff, rec_nacts, doff, rec_ndeps};
#ifndef GPUCC_SYCL
                        __threadfence();
#endif
                        st_release_u32(p1h.state + rec_fid, 2u);
                        if (p1h.bumps) gpu::atomic_add(p1h.bumps + 3, 1u);
                    } else {
                        st_release_u32(p1h.state + rec_fid, 3u);
                    }
                } else {
                    st_release_u32(p1h.state + rec_fid, 3u);
                }
                scr.restore(rec_smark);
                rec_fid = -1; rec_sp = -1; rec_ok = false;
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
            uint64_t tg0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
            if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
            emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, is_cond_dir);
            if (d_p1_prof) t_gap += pp_profile_ticks() - tg0;
        }
        fr.pos  = rel_end;
        fr.line = end_line_no;
        if (d_p1_prof) n_dirs_vis++;

        // O(1) fast path: #define installs pre-parsed shared VfsMacroDef in 1 global load!
        if (dk == DIR_DEFINE) {
            uint64_t td0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
            if (dir.macro_def_id != UINT32_MAX) {
                pp_install_macro_def(st, sh, dir.macro_def_id, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                }
            }
            if (d_p1_prof) t_def += pp_profile_ticks() - td0;
            continue;
        }
        if (dk == DIR_UNDEF) {
            uint64_t td0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
            if (dir.arg_len > 0) {
                pp_undef_macro(st, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_had_undef = true;
                    if (dir.arg_len < 0x1000000u) {
                        rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                    } else rec_ok = false;
                }
            }
            if (d_p1_prof) t_def += pp_profile_ticks() - td0;
            continue;
        }
        if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
            uint64_t ti0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
            if (d_p1_prof) n_inc_vis++;
            int32_t target = dir.resolved_fid;
            if (target == -2) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                // Rare computed `#include MACRO`
                const char* s = vfs.d_data + fr.data_off;
                uint32_t dp = (dir.global_hash - fr.data_off) + 1;
                while (dp < rel_end && (s[dp] == ' ' || s[dp] == '\t')) dp++;
                while (dp < rel_end && is_ident_cont_ch((unsigned char)s[dp])) dp++;
                uint32_t rest_e = rel_end;
                if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
                uint32_t rlen = rest_e - dp;
                uint32_t sm = scr.mark(), cap = 0, cap2 = 0;
                char* cl = scr.alloc(rlen + 32, cap);
                char* exp_inc = scr.alloc(512, cap2);
                uint32_t cln = 0;
                pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);
                uint32_t k = 0; while (k < cln && is_space_ch((unsigned char)cl[k])) k++;
                PpOutBuf ob{exp_inc, cap2 > 0 ? (cap2 - 1) : 0, 0, false};
                PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, fr.file_id, st.epoch, false, false, nullptr, nullptr, nullptr, 9999, {}};
                pp_expand_directive(ectx, line_start_no, cl + k, cln - k, ob);
                if (ob.overflow) scr.fail(PP_ERR_DIRECTIVE);
                uint32_t inc_l = (ob.len < cap2) ? ob.len : (cap2 > 0 ? cap2 - 1 : 0);
                uint32_t z = 0; while (z < inc_l && is_space_ch((unsigned char)exp_inc[z])) z++;
                const char* inc_s = exp_inc + z; inc_l -= z;
                if (inc_l >= 2 && (inc_s[0] == '"' || inc_s[0] == '<')) {
                    bool quoted = (inc_s[0] == '"');
                    char close = quoted ? '"' : '>';
                    uint32_t e = 1; while (e < inc_l && inc_s[e] != close) e++;
                    if (e > 1) target = vfs_resolve_include(vfs, fr.file_id, inc_s + 1, e - 1, quoted, dk == DIR_INCLUDE_NEXT);
                }
                scr.restore(sm);
            }
            if (target < 0) {
                scr.fail(PP_ERR_INCLUDE);
                break;
            } else {
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                }
                uint32_t word = (uint32_t)target >> 5;
                uint32_t bit  = 1u << ((uint32_t)target & 31);
                if (st.pragma_once[word] & bit) {
                    if (d_p1_prof) t_inc += pp_profile_ticks() - ti0;
                    continue; // 1-bit O(1) skip!
                }
                const VfsFileEntry& tf = vfs.d_files[target];
                bool guarded = (tf.guard_hash != 0 &&
                                pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                if (guarded) {
                    if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                    if (d_p1_prof) t_inc += pp_profile_ticks() - ti0;
                    continue;
                }
                if (d_file_pure_guard[target]) st.pragma_once[word] |= bit; // promote pure guard to 1-bit!
                if (rec_ok && inc_sp - 1 == rec_sp) rec_child_inc = true;
                push_file(target);
            }
            if (d_p1_prof) t_inc += pp_profile_ticks() - ti0;
            continue;
        }
        if (dk == DIR_PRAGMA_ONCE) {
            uint32_t word = (uint32_t)fr.file_id >> 5;
            uint32_t bit  = 1u << ((uint32_t)fr.file_id & 31);
            st.pragma_once[word] |= bit;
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
            // We were executing the TAKEN branch! Jump O(1) directly past matching #endif!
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
            uint64_t tif0 = d_p1_prof ? pp_profile_ticks() : 0ULL;
            // Evaluate branch chain iteratively with O(1) alt_dir_idx jumps when false!
            uint32_t b_idx = cur_did;
            uint32_t end_i = dir.endif_dir_idx;
            bool taken = false;
            while (b_idx < end_i && b_idx < fr.dir_end && !scr.err_code) {
                const VfsDirEntry& bd = d_dirs[b_idx];
                uint8_t bk = bd.kind;
                bool cond = false;
                if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                    cond = true;
                } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                    cond = false;
                } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF) {
                    int32_t mid = (bd.arg_len > 0)
                                  ? pp_bc_lookup_global(st, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                    cond = (bk == DIR_IFDEF) ? (mid >= 0) : (mid < 0);
                    if (rec_ok && inc_sp - 1 == rec_sp) {
                        bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                        if (!is_own_guard) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else if (mid >= 0) {
                                if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                    rec_push_dep(bd.arg_hash, st.macros[mid].def_id);
                                }
                            } else {
                                rec_push_dep(bd.arg_hash, UINT32_MAX);
                            }
                        }
                    }
                } else if (bk == DIR_IF || bk == DIR_ELIF) {
                    bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                    uint32_t* p_dc = d_p1_prof ? &n_if_dir : nullptr;
                    uint32_t* p_fc = d_p1_prof ? &n_if_fb  : nullptr;
                    uint64_t* p_fk = d_p1_prof ? &t_if_fb  : nullptr;
                    uint64_t prev_fk = t_if_fb;
#ifndef GPUCC_SYCL
                    int64_t bc_val = 0;
                    if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                        pp_eval_if_bc(st, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                        cond = (bc_val != 0);
                        if (p_dc) (*p_dc)++;
                        if (rec_this_if) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else {
                                // Record external macro dependencies of all bytecode ops in this #if!
                                const IfBcInst* bc = sh.if_bc + bd.macro_def_id;
                                for (uint32_t q = 0; rec_ok; q++) {
                                    IfBcInst bi = bc[q];
                                    if (bi.op == IBC_END) break;
                                    if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK) {
                                        int32_t mid = pp_bc_lookup_global(st, sh, vfs.d_data + bi.aux, bi.len, bi.val);
                                        if (mid >= 0) {
                                            const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                                            if (bi.op == IBC_PUSH_IDENT && dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT)) {
                                                rec_ok = false; // alias chain -> abort conservatively
                                            } else if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                                rec_push_dep(bi.val, st.macros[mid].def_id);
                                            }
                                        } else {
                                            rec_push_dep(bi.val, UINT32_MAX);
                                        }
                                    } else if (bi.op == IBC_CALL_GNUC_PRQ) {
                                        // __GNUC__ / __GNUC_MINOR__ / __GNUC_PREREQ are constant in glibc/Linux headers, still verify!
                                        if (if_fc.mid_gnuc >= 0 && st.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                                            rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc].def_id].name_hash, st.macros[if_fc.mid_gnuc].def_id);
                                        if (if_fc.mid_gnuc_minor >= 0 && st.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                                            rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc_minor].def_id].name_hash, st.macros[if_fc.mid_gnuc_minor].def_id);
                                    } else if (bi.op == IBC_CALL_KCFG) {
                                        uint64_t h_mod = bc[++q].val;
                                        int32_t m1 = pp_bc_lookup_global(st, sh, vfs.d_data + bi.aux, bi.len, bi.val);
                                        if (m1 >= 0) { if (st.macros[m1].def_epoch <= rec_entry_epoch) rec_push_dep(bi.val, st.macros[m1].def_id); }
                                        else rec_push_dep(bi.val, UINT32_MAX);
                                        int32_t m2 = pp_bc_lookup_joined(st, sh, vfs.d_data + bi.aux, bi.len, h_mod, false);
                                        if (m2 >= 0) { if (st.macros[m2].def_epoch <= rec_entry_epoch) rec_push_dep(h_mod, st.macros[m2].def_id); }
                                        else rec_push_dep(h_mod, UINT32_MAX);
                                        if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
                                    } else if (bi.op == IBC_CALL_PFX_PASTE) {
                                        int32_t m1 = pp_bc_lookup_joined(st, sh, vfs.d_data + bi.aux, bi.len, bi.val, true);
                                        if (m1 >= 0) { if (st.macros[m1].def_epoch <= rec_entry_epoch) rec_push_dep(bi.val, st.macros[m1].def_id); }
                                        else rec_push_dep(bi.val, UINT32_MAX);
                                    }
                                }
                            }
                        }
                    } else
#else
                    if (gpu::pp::test_condition(bd, st, sh, vfs.d_data, cond)) {
                        // A complete chain was evaluated against the active definitions.
                    } else
#endif
                    if (bd._pad[0] != 0) {
                        if (rec_this_if) rec_ok = false;
                        // Clean single-line #if/#elif (no comments, no \\\n): ZERO scr.alloc, ZERO pp_strip_comments_and_splice!
                        int64_t ev = pp_eval_if_expr(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1,
                                                     vfs.d_data + bd.arg_off, bd.arg_len, scr, p_dc, p_fc, p_fk);
                        cond = (ev != 0);
                        if (!is_template_build && iffb.state) {
                            bool already = false;
                            for (uint32_t w = 0; w < 2u; w++) {
                                uint32_t sl = b_idx * 2u + w;
                                if (ld_acquire_u32(iffb.state + sl) == 2u) {
                                    PpIfFbMeta fm = iffb.meta[sl];
                                    if (pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) { already = true; break; }
                                }
                            }
                            if (!already) {
                                pp_eval_and_record_if_fb(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1,
                                                         vfs.d_data + bd.arg_off, bd.arg_len, scr, iffb, b_idx, ev);
                            }
                        }
                    } else {
                        if (rec_this_if) rec_ok = false;
                        const char* s = vfs.d_data + fr.data_off;
                        uint32_t b_re = bd.global_end - fr.data_off;
                        if (b_re > fr.len) b_re = fr.len;
                        uint32_t dp = (bd.global_hash - fr.data_off) + 1;
                        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
                        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
                        uint32_t rest_e = b_re;
                        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
                        uint32_t rlen = rest_e - dp;
                        uint32_t sm = scr.mark(), cap = 0;
                        char* cl = scr.alloc(rlen + 32, cap);
                        uint32_t cln = 0;
                        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);
                        int64_t ev = pp_eval_if_expr(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1, cl, cln, scr, p_dc, p_fc, p_fk);
                        cond = (ev != 0);
                        if (!is_template_build && iffb.state) {
                            bool already = false;
                            for (uint32_t w = 0; w < 2u; w++) {
                                uint32_t sl = b_idx * 2u + w;
                                if (ld_acquire_u32(iffb.state + sl) == 2u) {
                                    PpIfFbMeta fm = iffb.meta[sl];
                                    if (pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) { already = true; break; }
                                }
                            }
                            if (!already) {
                                pp_eval_and_record_if_fb(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1, cl, cln, scr, iffb, b_idx, ev);
                            }
                        }
                        scr.restore(sm);
                    }
                    if (d_p1_prof && t_if_fb > prev_fk) {
                        uint32_t dfk = (uint32_t)((t_if_fb - prev_fk) >> 10);
                        if (dfk > max_fb_kclk) {
                            max_fb_kclk = dfk;
                            max_fb_off  = bd.arg_off;
                            max_fb_len  = bd.arg_len;
                            max_fb_fid  = (uint32_t)fr.file_id;
                        }
                    }
                }
                if (cond) {
                    // Enter taken branch!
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
                // False -> O(1) jump straight to next #elif / #else / #endif!
                uint32_t next_b = bd.alt_dir_idx;
                if (next_b <= b_idx || next_b >= end_i) break;
                b_idx = next_b;
            }
            if (!taken && end_i < fr.dir_end) {
                // Entire #if..#endif block skipped in O(1)!
                const VfsDirEntry& ed = d_dirs[end_i];
                uint32_t er = ed.global_end - fr.data_off;
                if (er > fr.len) er = fr.len;
                fr.pos = er;
                fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                fr.dir_idx = end_i + 1;
            }
            if (d_p1_prof) t_if += pp_profile_ticks() - tif0;
            continue;
        }
    }

    if (rec_fid >= 0 && p1h.state) {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
    if (!is_template_build) {
        emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
    }
    if (!st.err_code) st.err_code = scr.err_code;
    out_nchunks = nchunks;
    if (d_p1_prof) {
        uint32_t dt_kclk = (uint32_t)((pp_profile_ticks() - t_tu0) >> 10);
        uint32_t old_mx = gpu::atomic_max(d_p1_prof + 0, dt_kclk);
        if (dt_kclk > old_mx) {
            d_p1_prof[1] = (uint32_t)root_fid;
            d_p1_prof[2] = (uint32_t)(t_gap >> 10);
            d_p1_prof[3] = (uint32_t)(t_def >> 10);
            d_p1_prof[4] = (uint32_t)(t_inc >> 10);
            d_p1_prof[5] = (uint32_t)(t_if >> 10);
            d_p1_prof[6] = n_dirs_vis;
            d_p1_prof[7] = n_gap_bytes;
            d_p1_prof[8] = nchunks;
            d_p1_prof[9] = n_if_dir;
            d_p1_prof[10] = n_if_fb;
            d_p1_prof[11] = (uint32_t)(t_if_fb >> 10);
            d_p1_prof[12] = max_fb_kclk;
            d_p1_prof[13] = max_fb_off;
            d_p1_prof[14] = max_fb_len;
            d_p1_prof[15] = max_fb_fid;
        }
    }
}
