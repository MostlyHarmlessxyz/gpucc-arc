#pragma once
#include "gpu_types.cuh"

// Implemented in arch_d.cu. Keep the full declaration evaluator out of the
// fast-path header, including when a kernel only needs the split planner.
GPUCC_NOINLINE int cand_try_fast_arith(
    const uint8_t*, const uint32_t*, const uint32_t*, const uint64_t*, const char*,
    const uint32_t*, const char*, const TuEnv&, uint32_t, uint32_t, int64_t&);
GPUCC_NOINLINE bool cand_fallback_const_eval(
    const TokenStreamSoA&, TuEnv&, uint32_t, uint32_t, int, int64_t&);
GPUCC_INLINE void icf_mix(uint64_t&, uint64_t&, uint64_t);

GPUCC_INLINE void trim_const_atom(const uint8_t* f_kind, uint32_t& s, uint32_t& e) {
    while (s + 1 < e && gpu::load(f_kind + s) == TK_BANG) s++;
    while (s + 1 < e && gpu::load(f_kind + s) == TK_LPAREN && gpu::load(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = gpu::load(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }
}

// A nested short-circuit operand is tested as a leaf, never split again.
GPUCC_INLINE bool const_atom_leaf(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env, uint32_t s, uint32_t e)
{
    for (uint32_t p = s; p < e; p++) {
        uint8_t tk = gpu::load(f_kind + p);
        if (tk == TK_IDENT) {
            uint64_t h  = gpu::load(f_val + p);
            uint32_t ln = gpu::load(f_len + p);
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, f_src + gpu::load(f_off + p), ln);
            if (sid < 0) return false;
            uint8_t sk = gpu::load(&env.syms[sid].kind);
            if (sk == SYM_ENUMVAL || sk == SYM_TYPEDEF) continue;
            if (sk == SYM_FUNC && gpu::load(&env.syms[sid].is_inline_asm) == 2 &&
                p + 1 < e && gpu::load(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = gpu::load(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
                continue;
            }
            return false;
        } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                   tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P) {
            if (p + 1 < e && gpu::load(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = gpu::load(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
            }
        } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                   tk == TK_LBRACK || tk == TK_LBRACE || tk == TK_SEMI ||
                   (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
            return false;
        }
    }
    return true;
}

GPUCC_INLINE bool fast_atom_may_be_const(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, bool allow_nested_sc)
{
    if (s >= e) return false;
    trim_const_atom(f_kind, s, e);
    if (allow_nested_sc) {
        // Handle 1 nested level of || / && (e.g. `(c>='0' && c<='9') || ...`) without deferring!
        int pd = 0, bd = 0, sd = 0;
        uint32_t n_lor = UINT32_MAX, n_land = UINT32_MAX;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = gpu::load(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST || tk == TK_AMP) return true;
                if (tk == TK_LOR && n_lor == UINT32_MAX) n_lor = p;
                if (tk == TK_LAND && n_land == UINT32_MAX) n_land = p;
            }
        }
        if (n_lor != UINT32_MAX || n_land != UINT32_MAX) {
            uint8_t want = (n_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? n_lor : n_land;
            pd = 0; bd = 0; sd = 0;
            while (true) {
                if (seg_s < p) {
                    uint32_t first = seg_s, last = p;
                    trim_const_atom(f_kind, first, last);
                    if (const_atom_leaf(f_kind, f_off, f_len, f_val, f_src, wave_src, env, first, last))
                        return true;
                }
                if (p >= e) return false;
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = gpu::load(f_kind + p);
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
    }
    return const_atom_leaf(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, e);
}

// Follow a match only when it is a forward jump within the current range.
GPUCC_INLINE uint32_t next_const_segment(
    const uint8_t* kinds, const uint32_t* match, uint32_t p, uint32_t end, uint8_t op)
{
    int pd = 0, bd = 0, sd = 0;
    for (; p < end; ++p) {
        uint8_t tk = gpu::load(kinds + p);
        if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
            if (match) {
                uint32_t m = gpu::load(match + p);
                if (m > p && m < end) { p = m; continue; }
            }
            if (tk == TK_LPAREN) ++pd;
            else if (tk == TK_LBRACE) ++bd;
            else ++sd;
        } else if (tk == TK_RPAREN) --pd;
        else if (tk == TK_RBRACE) --bd;
        else if (tk == TK_RBRACK) --sd;
        else if (!pd && !bd && !sd && tk == op) break;
    }
    return p;
}

GPUCC_INLINE bool const_segment_has_effects(const uint8_t* kinds, uint32_t s, uint32_t e) {
    for (uint32_t p = s; p < e; ++p) {
        uint8_t tk = gpu::load(kinds + p);
        if (tk == TK_INC || tk == TK_DEC || tk == TK_ASM || tk == TK_LBRACE ||
            (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN) ||
            (tk == TK_IDENT && p + 1 < e && gpu::load(kinds + p + 1) == TK_LPAREN))
            return true;
    }
    return false;
}

// Classifying a candidate is optional. A failed evaluation leaves the job
// available to the normal parser and must not substitute a guessed constant.
static GPUCC_NOINLINE bool eval_const_cand_range(
    const TokenStreamSoA& fts, const char* wave_src, TuEnv& env,
    uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    constexpr int max_depth = 48;
    struct Pending {
        uint32_t start, split, end;
        uint8_t op, depth;
        bool invert, all_constant;
    };
    Pending pending[max_depth + 1];
    int sp = 0;
    if (cdep < 0) return false;
    const uint8_t*  f_kind = fts.d_kind;
    const uint32_t* f_off  = fts.d_off;
    const uint32_t* f_len  = fts.d_len;
    const uint64_t* f_val  = fts.d_val;
    const char*     f_src  = fts.d_src;
    const uint32_t* dm     = fts.d_match;

    bool invert = false;
    bool known = false;
    int64_t value = 0;

    // Each pass either descends into one subexpression or returns a result.
    // Ternary arms and unary negation reuse the current frame.
    auto evaluate = [&]() -> bool {
        if (cdep > max_depth || s >= e || e - s > 16384u) {
            known = false;
            return true;
        }
        // Peel matched parentheses before checking the outermost operator.
        while (s + 1 < e && gpu::load(f_kind + s) == TK_LPAREN && gpu::load(f_kind + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = gpu::load(dm + s);
                if (m == e - 1) { s++; e--; continue; }
                break;
            }
            int d = 0; bool enc = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t tk = gpu::load(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { s++; e--; } else break;
        }

        // Linux BUILD_BUG_ON_ZERO uses an anonymous zero-width bitfield.
        if (dm && e - s >= 8u) {
            uint32_t ps = s, pe = e;
            if (gpu::load(f_kind + ps) == TK_LPAREN && gpu::load(f_kind + ps + 1) == TK_INT_KW &&
                gpu::load(f_kind + ps + 2) == TK_RPAREN) {
                ps += 3;
                while (ps + 1 < pe && gpu::load(f_kind + ps) == TK_LPAREN && gpu::load(dm + ps) == pe - 1) { ps++; pe--; }
            }
            if (pe - ps >= 8u && gpu::load(f_kind + ps) == TK_SIZEOF &&
                gpu::load(f_kind + ps + 1) == TK_LPAREN && gpu::load(dm + ps + 1) == pe - 1 &&
                gpu::load(f_kind + ps + 2) == TK_STRUCT && gpu::load(f_kind + ps + 3) == TK_LBRACE) {
                uint32_t rb = gpu::load(dm + ps + 3);
                if (rb == pe - 2 && gpu::load(f_kind + ps + 4) == TK_INT_KW &&
                    gpu::load(f_kind + ps + 5) == TK_COLON && gpu::load(f_kind + rb - 1) == TK_SEMI) {
                    known = true; value = 0;
                    return true;
                }
            }
        }

        if (dm && e - s >= 4u && gpu::load(f_kind + s) == TK_BUILTIN_CONSTANT_P &&
            gpu::load(f_kind + s + 1) == TK_LPAREN && gpu::load(dm + s + 1) == e - 1) {
            pending[sp++] = {0, 0, 0, TK_BUILTIN_CONSTANT_P, (uint8_t)cdep, invert, true};
            s += 2; --e; ++cdep;
            invert = false;
            return false;
        }

        // Ignore operators inside matched groups.
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        bool has_top_amp = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t tk = gpu::load(f_kind + p);
                if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = gpu::load(dm + p);
                        if (m > p && m < e) { p = m; continue; }
                    }
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                } else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (tk == TK_AMP && p > s) has_top_amp = true;
                }
            }
        }

        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            pending[sp++] = {qpos, cpos, e, TK_QUEST, (uint8_t)cdep, invert, true};
            e = qpos;
        } else if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t op = first_lor != UINT32_MAX ? TK_LOR : TK_LAND;
            uint32_t split = op == TK_LOR ? first_lor : first_land;
            pending[sp++] = {s, split, e, op, (uint8_t)cdep, invert, true};
            e = split;
        } else if (s + 1 < e && gpu::load(f_kind + s) == TK_BANG) {
            invert = !invert;
            ++s; ++cdep;
            return false;
        } else {
            int fast = cand_try_fast_arith(f_kind, f_off, f_len, f_val, f_src, dm,
                                           wave_src, env, s, e, value);
            known = fast == 1 || ((fast != 0 || has_top_amp) &&
                                  cand_fallback_const_eval(fts, env, s, e, cdep, value));
            return true;
        }
        invert = false;
        ++cdep;
        return false;
    };

    for (;;) {
        if (!evaluate()) continue;
        while (true) {
            if (known && invert) value = value == 0;
            if (!sp) {
                if (known) out_val = value;
                return known;
            }
            Pending& parent = pending[--sp];
            invert = parent.invert;
            cdep = parent.depth + 1;
            if (parent.op == TK_BUILTIN_CONSTANT_P) {
                value = known;
                known = true;
                continue;
            }
            if (parent.op == TK_QUEST) {
                if (!known) continue;
                if (value && parent.start + 1 == parent.split) continue; // GNU a ?: b
                s = value ? parent.start + 1 : parent.split + 1;
                e = value ? parent.split : parent.end;
                break;
            }

            bool is_or = parent.op == TK_LOR;
            if (known && (value != 0) == is_or) {
                value = is_or;
                continue;
            }
            if (!known) {
                if (const_segment_has_effects(f_kind, parent.start, parent.split)) continue;
                parent.all_constant = false;
            }
            if (parent.split == parent.end) {
                known = parent.all_constant;
                value = !is_or;
                continue;
            }
            s = parent.start = parent.split + 1;
            e = parent.split = next_const_segment(f_kind, dm, s, parent.end, parent.op);
            ++sp; // Reuse the enclosing logical operator for the next operand.
            invert = false;
            break;
        }
    }
}

GPUCC_INLINE bool icf_hash_type_deep(
    const TuEnv& env, uint32_t tid, int depth, uint64_t& h0, uint64_t& h1)
{
    constexpr int max_depth = 2;
    struct Members { uint32_t next, end; int depth; };
    Members stack[max_depth + 1];
    int sp = 0;
    for (;;) {
        if (tid >= env.max_types || depth < 0 || depth > max_depth) return false;
        const TypeRec& t = env.types[tid];
        uint64_t meta = (uint64_t)t.kind | ((uint64_t)t.is_unsigned << 8) |
                        ((uint64_t)t.addr_space << 16) | ((uint64_t)t.is_variadic << 24) |
                        ((uint64_t)t.size << 32);
        icf_mix(h0, h1, meta);
        icf_mix(h0, h1, ((uint64_t)t.align << 32) | t.members_count);
        if (t.kind == TY_PTR || t.kind == TY_ARRAY) {
            if (t.kind == TY_ARRAY) icf_mix(h0, h1, (uint64_t)t.array_len ^ 0xA11AULL);
            tid = t.base;
            ++depth;
            continue;
        }
        if (t.kind == TY_FUNC) return false;
        if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            if (t.members_count > 48 || !t.size || t.members_start > env.max_fields ||
                t.members_count > env.max_fields - t.members_start) return false;
            stack[sp++] = {t.members_start, t.members_start + t.members_count, depth};
        }

        // Preserve the recursive preorder: field metadata immediately precedes
        // the full child signature, including all nested fields.
        while (sp && stack[sp - 1].next == stack[sp - 1].end) --sp;
        if (!sp) return true;
        Members& parent = stack[sp - 1];
        const FieldRec& f = env.fields[parent.next++];
        icf_mix(h0, h1, f.name_hash);
        icf_mix(h0, h1, (uint64_t)f.offset | ((uint64_t)f.bit_offset << 32) |
                        ((uint64_t)f.bit_width << 48));
        tid = f.type_id;
        depth = parent.depth + 1;
    }
}

GPUCC_INLINE bool par_advance_stmt(
    const uint8_t* __restrict__ kinds, const uint32_t* __restrict__ match,
    uint32_t& p, uint32_t be, int depth)
{
    constexpr int max_depth = 32;
    uint8_t parents[max_depth];
    int sp = 0;
    if (depth < 0 || depth > max_depth) return false;

    auto skip_group = [&]() {
        if (!match || p >= be) return false;
        uint32_t end = gpu::load(match + p);
        if (end <= p || end >= be) return false;
        p = end + 1;
        return true;
    };
    auto condition = [&]() {
        return p < be && gpu::load(kinds + p) == TK_LPAREN && skip_group();
    };

    for (;;) {
        if (p >= be) return false;
        while (p + 1 < be && gpu::load(kinds + p) == TK_IDENT && gpu::load(kinds + p + 1) == TK_COLON)
            p += 2;
        if (p < be) {
            uint8_t k = gpu::load(kinds + p);
            if (k == TK_IF || k == TK_WHILE || k == TK_FOR || k == TK_SWITCH || k == TK_DO) {
                ++p;
                if (k != TK_DO && !condition()) return false;
                if (depth + sp == max_depth) return false;
                parents[sp++] = k;
                continue;
            }
            if (k == TK_LBRACE) {
                if (!skip_group()) return false;
            } else {
                for (;;) {
                    if (p >= be) return false;
                    uint8_t tk = gpu::load(kinds + p);
                    if (tk == TK_SEMI) { ++p; break; }
                    if (tk == TK_RBRACE) return false;
                    if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                        if (!skip_group()) return false;
                    } else ++p;
                }
            }
        }

        while (sp) {
            uint8_t k = parents[--sp];
            if (k == TK_IF && p < be && gpu::load(kinds + p) == TK_ELSE) {
                ++p;
                // An else-if chain reuses one level irrespective of its length.
                if (p < be && gpu::load(kinds + p) == TK_IF) {
                    ++p;
                    if (!condition()) return false;
                    parents[sp++] = TK_IF;
                } else {
                    parents[sp++] = TK_ELSE;
                }
                break;
            }
            if (k == TK_DO) {
                if (p >= be || gpu::load(kinds + p) != TK_WHILE) return false;
                ++p;
                if (!condition()) return false;
                if (p < be && gpu::load(kinds + p) == TK_SEMI) ++p;
            }
        }
        if (!sp) return true;
    }
}
