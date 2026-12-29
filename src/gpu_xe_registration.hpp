#pragma once
#include "gpu_xe_signature.hpp"

namespace gpu::d::registration {

// Any other use outside a matched function, or a collision between
// different names, keeps the whole bucket in the source-order parser.
struct Name {
    uint32_t inverse_first, definition, blocked, empty;
    uint32_t first() const { return ~inverse_first; }
};

struct Runs {
    TokenStreamSoA ts;
    TuDesc* tus;
    uint32_t n, buckets;
    uint32_t* plans;
    uint32_t* spans;
    uint32_t* ranks;
    Name* names;

    uint32_t owner(uint32_t p) const {
        uint32_t lo = 0, hi = n;
        while (lo + 1 < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (p < tus[mid].tok_start) hi = mid;
            else lo = mid;
        }
        return lo;
    }
    Name& bucket(uint32_t tu, uint32_t name) const {
        return names[size_t(tu) * (buckets + 1) + (ts.d_val[name] & (buckets - 1))];
    }
    Name& control(uint32_t tu) const { return names[size_t(tu) * (buckets + 1) + buckets]; }
    uint32_t name_at(uint32_t p) const { return p + ((plans[p + 1] >> 16) & 255); }
    uint32_t end_at(uint32_t p) const { return p + (plans[p] & 255); }

    void mark(uint32_t p) const {
        const uint32_t name = name_at(p), end = end_at(p);
        const uint32_t tu = owner(p);
        auto& slot = bucket(tu, name);
        device_atomic(slot.inverse_first).fetch_max(~p);
        spans[name] = 1;
        if (ts.d_kind[end] == TK_LBRACE) {
            spans[end] = 1;
            device_atomic(slot.definition).fetch_max(p + 1);
            const uint32_t right = ts.d_match[end];
            if (right <= end || right >= tus[tu].tok_start + tus[tu].tok_count)
                device_atomic(control(tu).blocked).store(1);
            else if (right == end + 1) device_atomic(slot.empty).store(1);
        }
    }

    void dependencies(uint32_t p) const {
        if (ts.d_depth[p]) return;
        const auto k = ts.d_kind[p];
        if (k == TK_IDENT && !spans[p]) {
            device_atomic(bucket(owner(p), p).blocked).store(1);
        } else if (k == TK_LBRACE && !spans[p]) {
            const auto tu = owner(p);
            const auto end = ts.d_match[p];
            if (end <= p || end >= tus[tu].tok_start + tus[tu].tok_count) {
                device_atomic(control(tu).blocked).store(1);
                return;
            }
            for (uint32_t i = p + 1; i < end; ++i)
                if (ts.d_kind[i] == TK_IDENT) device_atomic(bucket(tu, i).blocked).store(1);
        } else if (k == TK_ASM) {
            // Top-level assembly can reference symbols by string.
            device_atomic(control(owner(p)).blocked).store(1);
        }
        if (!(plans[p] & signature_bit)) return;
        const uint32_t name = name_at(p);
        auto& slot = bucket(owner(p), name);
        if (slot.first() == p) return;
        const auto other = name_at(slot.first());
        if (ts.d_val[name] != ts.d_val[other] ||
            !dev_streq(ts.d_src + ts.d_off[name], ts.d_len[name],
                       ts.d_src + ts.d_off[other], ts.d_len[other]))
            device_atomic(slot.blocked).store(1);
    }

    // Each header has one successor. An incoming edge distinguishes
    // non-leaders without any backwards walks.
    void link(uint32_t p) const {
        if (!(plans[p] & signature_bit)) return;
        const uint32_t t = owner(p);
        const auto& slot = bucket(t, name_at(p));
        if (control(t).blocked || slot.blocked) return;
        const auto end = end_at(p);
        const bool def = ts.d_kind[end] == TK_LBRACE;
        const uint32_t next = (def ? ts.d_match[end] : end) + 1;
        ranks[p] = next;
        const uint32_t nested = nested_arity(plans[p]);
        ranks[p + type_base] = nested ? 3 : 1;
        ranks[p + symbol_base] = slot.first() == p;
        ranks[p + param_base] = ((plans[p] >> 8) & 15) + (nested ? nested - 1 : 0);
        ranks[p + job_base] = def;
        plans[p] |= run_bit;
        if (next < ts.total_tokens) spans[next] = 1;
    }

    void prefix(uint32_t p) const {
        constexpr auto mask = signature_bit | run_bit;
        if ((plans[p] & mask) != mask || spans[p]) return;
        uint32_t types = 0, syms = 0, params = 0, jobs = 0;
        uint32_t i = p;
        do {
            auto* r = ranks + i;
            const auto next = r[0];
            r[0] = p;
            const uint32_t size = r[type_base];
            r[type_base] = types;
            types += size;
            const uint32_t s = r[symbol_base], a = r[param_base], j = r[job_base];
            r[symbol_base] = syms;
            r[param_base] = params;
            r[job_base] = jobs;
            syms += s;
            params += a;
            jobs += j;
            i = next;
        } while (i < ts.total_tokens && (plans[i] & mask) == mask);
        auto* run = spans + p;
        run[next_decl] = i;
        run[type_base] = types;
        run[symbol_base] = syms;
        run[param_base] = params;
        run[job_base] = jobs;
    }

    uint32_t index(uint32_t p, RunWord field) const {
        return spans[ranks[p] + field] + ranks[p + field];
    }

    // Only the serial parser knows which candidate headers it reached.
    // Validate every assumption before following a cross-run reference.
    void validate(uint32_t p) const {
        const auto h = plans[p];
        if (!(h & signature_bit)) return;
        const auto t = owner(p);
        if (control(t).blocked) return;
        const bool accepted = h & run_bit ? (plans[ranks[p]] & committed_bit)
                                          : (h & (parameter_bit | committed_bit));
        if (!accepted) device_atomic(tus[t].error_code).store(retry_parameters);
    }

    bool publish(uint32_t t, uint32_t p, TuEnv& e, FuncJob* jobs, uint32_t capacity) const {
        const auto* words = plans + p;
        const uint32_t ret = words[1];
        uint32_t id = ret & 255;
        if (id == TID_FIRST_CUSTOM) {
            const auto tok = p + (ret >> 24);
            const int32_t sid = tu_find_sym_ro(e, ts.d_src, e.sym_hash, ts.d_val[tok],
                                                ts.d_src + ts.d_off[tok], ts.d_len[tok]);
            if (sid < 0 || uint32_t(sid) >= index(p, symbol_base) || e.syms[sid].kind != SYM_TYPEDEF)
                return false;
            id = e.syms[sid].type_id;
        }
        // Do not allocate here. Racing tu_make_ptr calls can consume a
        // slot even when another work-item won the pointer-cache CAS.
        uint32_t stars = (ret >> 8) & 255;
        while (stars && e.types[id].ptr_tid < e.num_types) {
            id = e.types[id].ptr_tid;
            --stars;
        }
        const uint32_t tid = index(p, type_base);
        TypeRec fn{};
        fn.kind = TY_FUNC;
        fn.is_complete = 1;
        fn.size = fn.align = 8;
        fn.base = id | (stars << 30);
        fn.is_variadic = (words[0] & variadic_bit) != 0;
        fn.members_count = (words[0] >> 8) & 15;
        fn.members_start = fn.members_count ? index(p, param_base) : 0;
        fn.ptr_tid = UINT32_MAX;
        e.types[tid] = fn;

        const uint32_t name = name_at(p), end = end_at(p);
        const auto& slot = bucket(t, name);
        const uint32_t sid = index(slot.first(), symbol_base);
        const bool def = ts.d_kind[end] == TK_LBRACE;
        const uint32_t flags = words[0] >> 16;
        const bool local = (flags & SF_STATIC) || (def && (flags & SF_EXTERN) && (flags & SF_INLINE));
        if (p == (slot.definition ? slot.definition - 1 : slot.first())) {
            auto& sym = e.syms[sid];
            const auto first = name_at(slot.first());
            sym = {};
            sym.name_hash = ts.d_val[first];
            sym.name_off = ts.d_off[first];
            sym.name_len = ts.d_len[first];
            sym.type_id = tid;
            sym.kind = SYM_FUNC;
            sym.linkage = local ? LINK_STATIC : def ? LINK_GLOBAL : LINK_EXTERN;
            sym.section = def ? SEC_TEXT : SEC_UNDEF;
            sym.is_defined = def;
            sym.is_inline_asm = slot.empty ? 3 : 0;
            auto head = device_atomic(e.sym_hash[sym.name_hash & (TU_SYM_HASH_CAP - 1)]);
            sym.next_hash = head.load();
            while (!head.compare_exchange_strong(sym.next_hash, int32_t(sid), memory_order::acq_rel)) {}
        }
        if (def) {
            const bool inl = local && (flags & SF_INLINE);
            const uint32_t j = index(p, job_base);
            if (inl && capacity > 4096 && j >= capacity - 4096) return false;
            auto& job = jobs[j];
            job = {};
            job.tu_id = t;
            job.sym_id = sid;
            job.type_id = tid;
            job.body_start = end;
            job.body_end = ts.d_match[end];
            job.tok_len = job.body_end - end + 1;
            job.func_flags = (inl ? 1u : 0u) | (local ? 128u : 0u);
        }
        return true;
    }
};
} // namespace gpu::d::registration
