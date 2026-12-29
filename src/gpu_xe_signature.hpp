#pragma once

namespace gpu::d {

struct XeSignature {
    uint32_t name_tok, type_id, end;
};

// Planning a header with N parameters uses N + 2 words starting at its
// first token. Only the header word sets bit 31. The return type and
// each parameter use one byte each for type (or typedef marker),
// pointer depth, name offset and typedef offset. Offsets fit in 7 bits.
constexpr uint32_t signature_span = 128;
constexpr uint32_t max_params = 8, max_stars = 3;
constexpr uint32_t signature_bit = 1u << 31;
// Native D0 sets this bit only on accepted, nonempty signatures. Array
// records never set signature_bit. No other token can have both bits.
constexpr uint32_t parameter_bit = 1u << 30;
constexpr int32_t retry_parameters = -35;
constexpr uint32_t parameter_type_limit = 1u << 30;
static_assert(max_stars <= 3); // Two spare bits hold unmaterialized pointer levels.
constexpr uint32_t variadic_bit = 1u << 12;
// A plain function header and its delimiter occupy at least five tokens.
// Each run of independent headers uses one five-word reservation at the
// same offset in the second plane. The third plane holds per-header ranks.
constexpr uint32_t run_bit = 1u << 29;
constexpr uint32_t committed_bit = 1u << 28;
constexpr uint32_t callback_bit = 1u << 27;
constexpr uint32_t struct_alias = TID_FIRST_CUSTOM + 1;
constexpr uint32_t callback_arg = TID_FIRST_CUSTOM + 2;
// Bits 24..27 on function headers hold one plus the nested arity, or
// zero when there is no callback parameter.
inline uint32_t nested_arity(uint32_t head) { return (head >> 24) & 15; }
enum RunWord { next_decl, type_base, symbol_base, param_base, job_base };

#ifndef GPUCC_XE_NATIVE
// A successful match never crosses a semicolon, a brace or the end of a
// file. Two work-items therefore cannot publish overlapping records.
inline bool plan_signature(const TokenStreamSoA& ts, uint32_t start, uint32_t compile_flags,
                           uint32_t* plans) {
    const bool callback = ts.d_depth[start] == 1 && ts.d_kind[start] == TK_LPAREN;
    if (!callback && start) {
        const auto prev = ts.d_kind[start - 1];
        if (prev != TK_SEMI && prev != TK_RBRACE && prev != TK_EOF) return false;
    }
    if (!callback && ts.d_depth[start]) return false;
    TokCursor cur(&ts, start, start + std::min(signature_span, ts.total_tokens - start));
    struct Part {
        uint8_t base, stars, name, type_pos;
        uint32_t word() const {
            return base | (uint32_t(stars) << 8) | (uint32_t(name) << 16) | (uint32_t(type_pos) << 24);
        }
    };
    auto segment = [](uint64_t h) {
        return h == decl_fnv1a_cstr("__seg_fs") || h == decl_fnv1a_cstr("__seg_gs");
    };
    auto parse_part = [&](Part& part) {
        uint8_t kind = cur.kind();
        switch (kind) {
            case TK_VOID: part.base = TID_VOID; break;
            case TK_BOOL: part.base = TID_BOOL; break;
            case TK_INT_KW: part.base = TID_I32; break;
            case TK_CHAR_KW: part.base = (compile_flags & CF_UNSIGNED_CHAR) ? TID_U8 : TID_I8; break;
            case TK_FLOAT_KW: case TK_FLOAT32: part.base = TID_F32; break;
            case TK_DOUBLE: case TK_FLOAT64: case TK_FLOAT32X: part.base = TID_F64; break;
            case TK_FLOAT64X: part.base = TID_F80; break;
            case TK_SIGNED: case TK_UNSIGNED: case TK_SHORT: case TK_LONG: {
                const bool uns = kind == TK_UNSIGNED;
                const bool sign = uns || kind == TK_SIGNED;
                // Consume only standard sign-first spellings. Other orders
                // leave an extra keyword and fail the enclosing match.
                const uint8_t width = cur.kind(sign);
                if (width == TK_LONG) {
                    cur.pos += sign;
                    if (!sign && cur.kind(1) == TK_DOUBLE) {
                        ++cur.pos;
                        part.base = TID_F80;
                        break;
                    }
                    if (cur.kind(1) == TK_LONG) ++cur.pos;
                    part.base = uns ? TID_U64 : TID_I64;
                } else if (width == TK_SHORT) {
                    cur.pos += sign;
                    part.base = uns ? TID_U16 : TID_I16;
                } else if (width == TK_CHAR_KW) {
                    ++cur.pos;
                    part.base = uns ? TID_U8 : TID_I8;
                    break;
                } else {
                    part.base = uns ? TID_U32 : TID_I32;
                }
                if (cur.kind(1) == TK_INT_KW) ++cur.pos;
                break;
            }
            case TK_IDENT:
                if (segment(cur.tok_val())) return false;
                part.base = TID_FIRST_CUSTOM;
                part.type_pos = uint8_t(cur.pos - start);
                break;
            default: return false;
        }
        ++cur.pos;
        cur.match(TK_CONST);
        part.stars = 0;
        while (cur.match(TK_STAR)) {
            if (++part.stars > max_stars) return false;
            while (cur.match(TK_CONST) || cur.match(TK_RESTRICT) || cur.match(TK_VOLATILE)) {}
        }
        part.name = 0;
        if (cur.kind() == TK_IDENT) {
            if (segment(cur.tok_val())) return false;
            part.name = uint8_t(cur.pos - start);
            ++cur.pos;
        }
        return true;
    };

    uint16_t fl = SF_NONE;
    Part ret{}, params[max_params]{};
    if (callback) {
        if (cur.kind(1) != TK_STAR || cur.kind(2) != TK_IDENT || cur.kind(3) != TK_RPAREN ||
            cur.kind(4) != TK_LPAREN || segment(cur.tok_val(2))) return false;
        cur.pos += 5;
    } else if (cur.match(TK_TYPEDEF)) {
        if (cur.match(TK_STRUCT)) {
            if (cur.kind() != TK_IDENT || cur.kind(1) != TK_IDENT || segment(cur.tok_val(1))) return false;
            ret = {struct_alias, 0, 3, 2};
            cur.pos += 2;
        } else if (!parse_part(ret) || !ret.name) return false;
        if (cur.kind() == TK_SEMI) plans[start] = ret.word();
        return false;
    } else {
        if (cur.match(TK_STATIC)) fl |= SF_STATIC;
        else if (cur.match(TK_EXTERN)) fl |= SF_EXTERN;
        if (cur.match(TK_INLINE)) fl |= SF_INLINE;
        if (cur.match(TK_CONST)) fl |= SF_CONST;
        if (!parse_part(ret) || !ret.name || !cur.match(TK_LPAREN)) return false;
    }
    Part nested[max_params]{};
    uint32_t count = 0, nested_count = 0, nested_result = 0;
    bool variadic = false;
    if (cur.kind() == TK_VOID && cur.kind(1) == TK_RPAREN) {
        ++cur.pos;
    } else if (cur.kind() != TK_RPAREN) {
        do {
            if (count && cur.match(TK_ELLIPSIS)) { variadic = true; break; }
            cur.match(TK_CONST);
            if (count == max_params || !parse_part(params[count])) return false;
            auto& arg = params[count];
            if (cur.match(TK_LBRACK)) {
                // The outermost unsized parameter dimension decays to a pointer.
                if (!cur.match(TK_RBRACK) || ++arg.stars > max_stars) return false;
            } else if (cur.match(TK_LPAREN)) {
                if (callback || nested_count || arg.name || arg.stars ||
                    arg.base >= TID_FIRST_CUSTOM || !cur.match(TK_STAR)) return false;
                nested_result = arg.base;
                arg.base = callback_arg;
                if (cur.kind() == TK_IDENT) {
                    if (segment(cur.tok_val())) return false;
                    arg.name = uint8_t(cur.pos++ - start);
                }
                if (!cur.match(TK_RPAREN) || !cur.match(TK_LPAREN)) return false;
                if (cur.kind() == TK_VOID && cur.kind(1) == TK_RPAREN) ++cur.pos;
                else if (cur.kind() != TK_RPAREN) {
                    do {
                        cur.match(TK_CONST);
                        if (nested_count == max_params || !parse_part(nested[nested_count])) return false;
                        ++nested_count;
                    } while (cur.match(TK_COMMA));
                }
                if (!cur.match(TK_RPAREN)) return false;
                ++nested_count;
            }
            ++count;
        } while (cur.match(TK_COMMA));
    }
    if (!cur.match(TK_RPAREN) || (cur.kind() != TK_SEMI && (callback || cur.kind() != TK_LBRACE))) return false;

    if (nested_count) {
        if (count + 5 + nested_count > cur.pos - start) return false;
        plans[start + count + 4] = nested_result;
        for (uint32_t i = 0; i + 1 < nested_count; ++i) plans[start + count + 6 + i] = nested[i].word();
    }
    plans[start] = (callback ? callback_bit : signature_bit | (nested_count << 24)) |
                   (uint32_t(fl) << 16) | (variadic ? variadic_bit : 0u) |
                   (count << 8) | (cur.pos - start);
    plans[start + 1] = ret.word();
    for (uint32_t i = 0; i < count; ++i) plans[start + 2 + i] = params[i].word();
    return !callback;
}

// Only committed headers own parameter slots. Names must have been
// visible when this particular declaration was parsed.
inline bool fill_parameters(const TokenStreamSoA& ts, uint32_t start, const uint32_t* words,
                            const TuEnv& env, uint32_t first, uint32_t visible, uint32_t nested_id) {
    const uint32_t count = (words[0] >> 8) & 15;
    const auto nested = nested_arity(words[0]);
    if (nested) {
        // Both slots and the private parameter range belong to this
        // header. No other header can name this anonymous function type.
        TypeRec fn{};
        fn.kind = TY_FUNC;
        fn.is_complete = 1;
        fn.size = fn.align = 8;
        fn.base = words[count + 4];
        fn.members_count = nested - 1;
        fn.members_start = fn.members_count ? first + count : 0;
        fn.ptr_tid = nested_id + 1;
        env.types[nested_id] = fn;
        TypeRec ptr{};
        ptr.kind = TY_PTR;
        ptr.is_unsigned = ptr.is_complete = 1;
        ptr.size = ptr.align = 8;
        ptr.base = nested_id;
        ptr.ptr_tid = UINT32_MAX;
        env.types[nested_id + 1] = ptr;
    }
    for (uint32_t i = 0; i < count + (nested ? nested - 1 : 0); ++i) {
        const uint32_t part = words[i + (i < count ? 2 : 6)];
        uint32_t id = part & 255;
        if (id == callback_arg) id = nested_id + 1;
        if (id == TID_FIRST_CUSTOM) {
            const uint32_t p = start + (part >> 24);
            const auto sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, ts.d_val[p],
                                            ts.d_src + ts.d_off[p], ts.d_len[p]);
            if (sid < 0 || uint32_t(sid) >= visible || env.syms[sid].kind != SYM_TYPEDEF)
                return false;
            id = env.syms[sid].type_id;
        }
        if (id >= env.num_types) return false;
        uint32_t stars = (part >> 8) & 255;
        if (!stars) {
            const auto& type = env.types[id];
            if (type.kind == TY_ARRAY) { id = type.base; stars = 1; }
            else if (type.kind == TY_FUNC) stars = 1;
            else if (type.kind == TY_VA_LIST) id = TID_VOIDPTR;
        }
        while (stars && env.types[id].ptr_tid < env.num_types) {
            id = env.types[id].ptr_tid;
            --stars;
        }
        FuncParamRec param{};
        param.type_id = id | (stars << 30);
        const uint32_t name = (part >> 16) & 255;
        if (name) {
            param.name_hash = ts.d_val[start + name];
            param.name_off = ts.d_off[start + name];
            param.name_len = ts.d_len[start + name];
        }
        env.params[first + i] = param;
    }
    return true;
}

// A single subgroup owns the TU. Only the leader interns missing
// pointer types, so repeated returns and parameters share one slot.
template<bool Returns>
inline void resolve_pointers(TuEnv& env, uint32_t count, sycl::sub_group group) {
    const auto lane = group.get_local_linear_id();
    auto field = [&](uint32_t index) -> uint32_t& {
        if constexpr (Returns) return env.types[index].base;
        else return env.params[index].type_id;
    };
    for (uint32_t base = 0; base < count; base += group.get_local_linear_range()) {
        const uint32_t i = base + lane;
        auto mask = gpu::ballot(group, i < count && (!Returns || env.types[i].kind == TY_FUNC) &&
                                      (field(i) >> 30));
        if (!mask) continue;
        gpu::barrier(group); // Finish all reads before lane zero patches the slots.
        if (!lane) {
            while (mask) {
                auto& type = field(base + gpu::first_set(mask) - 1);
                uint32_t stars = type >> 30;
                uint32_t id = type & (parameter_type_limit - 1);
                while (stars--) id = tu_make_ptr(env, id);
                type = id;
                mask &= mask - 1;
            }
        }
    }
}

inline void finish_pointers(TuEnv& env, TuDesc& td, sycl::sub_group group, bool grouped) {
    const auto lane = group.get_local_linear_id();
    if (sycl::group_broadcast(group, !lane ? td.error_code : 0, 0)) return;
    if (!lane) env.single_threaded = 1;
    if (grouped) {
        const auto types = sycl::group_broadcast(group, !lane ? env.num_types : 0u, 0);
        resolve_pointers<true>(env, types, group);
    }
    resolve_pointers<false>(env, env.num_params, group);
    if (!lane) {
        env.single_threaded = 0;
        if (env.num_types > env.max_types) td.error_code = -32;
    }
}
#else
// The planner has proved this is a single typedef ending in a semicolon.
// Resolve the binding here, before subsequent declarations can use it.
inline bool simple_alias(TokCursor& cur, TuEnv& e, uint32_t word, uint32_t& id) {
    if (!word || cur.kind() != TK_TYPEDEF) return false;
    id = word & 255;
    if (id >= TID_FIRST_CUSTOM) {
        const auto p = cur.pos + (word >> 24);
        const auto hash = cur.vals[p];
        const uint32_t off = cur.offs[p], len = cur.lens[p];
        if (id == struct_alias) {
            if (!tu_lookup_tag_tid(e, cur.src, hash, cur.src + off, len, id)) {
                TypeRec tr{};
                tr.kind = TY_STRUCT;
                tr.align = 1;
                id = tu_alloc_type(e, tr);
                SymRec sym{};
                sym.name_hash = hash;
                sym.name_off = off;
                sym.name_len = len;
                sym.type_id = id;
                sym.kind = SYM_TAG;
                tu_add_sym(e, e.tag_hash, sym);
            }
        } else if (!tu_lookup_typedef_tid(e, cur.src, hash, cur.src + off, len, id)) return false;
    }
    for (uint32_t s = (word >> 8) & 255; s; --s) id = tu_make_ptr(e, id);
    cur.pos += (word >> 16) & 255;
    return true;
}

inline bool callback_field(const TokCursor& cur, TuEnv& env, uint32_t ret, uint32_t& pos,
                           uint32_t& type, uint32_t& name) {
    const auto& stack = *cur.ts->parser_stack;
    if (!stack.plans) return false;
    auto* words = stack.plans + pos;
    const auto head = words[0], count = (head >> 8) & 15;
    if (!(head & callback_bit) || pos + (head & 255) >= cur.end ||
        env.num_types > env.max_types || env.max_types - env.num_types < 2 ||
        env.num_params > env.max_params || env.max_params - env.num_params < count) return false;
    TypeRec fn{};
    fn.kind = TY_FUNC;
    fn.is_complete = 1;
    fn.size = fn.align = 8;
    fn.base = ret;
    fn.is_variadic = (head & variadic_bit) != 0;
    fn.members_count = count;
    if (count) {
        fn.members_start = env.num_params;
        words[1] = stack.tu;
        words[count + 2] = env.num_params;
        words[count + 3] = env.num_syms;
        words[0] = signature_bit | parameter_bit | (count << 8);
        env.num_params += count;
    }
    type = tu_make_ptr(env, tu_alloc_type(env, fn));
    name = pos + 2;
    pos += head & 255;
    return true;
}

// The symbol cutoff protects against later insertions, but cannot
// reconstruct the old binding if a typedef was changed in place.
inline bool rebinds_typedef(TuDesc& td, const SymRec& sym, uint32_t type) {
    if (sym.kind != SYM_TYPEDEF || sym.type_id == type) return false;
    td.error_code = retry_parameters;
    return true;
}

inline bool try_xe_signature(TokCursor cur, TuEnv& env, XeSignature& result, uint16_t& flags,
                             uint32_t* plans, uint32_t tu) {
    plans += cur.pos;
    const uint32_t head = *plans;
    if (!(head & signature_bit)) return false;
    const uint32_t count = (head >> 8) & 15;
    const uint32_t end = cur.pos + (head & 255);
    const uint32_t nested = nested_arity(head);
    const uint32_t total = count + (nested ? nested - 1 : 0);
    const uint32_t max_types = max_stars + 1 + (nested ? 2 : 0);
    if (count > max_params || end >= cur.end ||
        env.num_types > env.max_types || env.max_types - env.num_types < max_types ||
        env.num_params > env.max_params || env.max_params - env.num_params < total)
        return false;
    // typeof and sizeof can inspect a function during D0. Publish its
    // result type and arity now, and reserve the exact parameter slice.
    const uint32_t ret = plans[1];
    uint32_t id = ret & 255;
    if (id == TID_FIRST_CUSTOM) {
        const uint32_t p = cur.pos + (ret >> 24);
        if (!tu_lookup_typedef_tid(env, cur.src, cur.vals[p], cur.src + cur.offs[p], cur.lens[p], id))
            return false;
    }
    for (uint32_t i = 0; i < ((ret >> 8) & 255); ++i) id = tu_make_ptr(env, id);
    TypeRec fn{};
    fn.kind = TY_FUNC;
    fn.is_complete = 1;
    fn.size = fn.align = 8;
    fn.base = id;
    fn.is_variadic = (head & variadic_bit) != 0;
    fn.members_start = count ? env.num_params : 0;
    fn.members_count = count;
    if (count) {
        // The shortest nonempty header is T f(T), five tokens. Every
        // additional parameter adds at least two tokens to this span.
        plans[1] = tu;
        plans[count + 2] = env.num_params;
        plans[count + 3] = env.num_syms;
        plans[0] = head | parameter_bit;
        env.num_params += total;
        if (nested) {
            plans[count + 5] = env.num_types;
            env.num_types += 2;
        }
    } else plans[0] = head | committed_bit;
    result = {cur.pos + ((ret >> 16) & 255), tu_alloc_type(env, fn), end};
    flags = (head >> 16) & 255;
    return true;
}

// Keep the serial registration loop independent of the general declarator.
// A successful plan ends at a semicolon or a function body, with no
// attributes, alias, old-style parameters or comma declarators.
inline void register_signatures(TokCursor& cur, TuEnv& env, TuDesc& td, uint32_t* plans,
                                FuncJob* jobs, uint32_t capacity, uint32_t& count) {
    if (!plans) return;
    const uint32_t tu = td.tu_id;
    const auto* match = cur.ts->d_match;
    while (cur.pos < cur.end) {
        const auto header = plans[cur.pos];
        if ((header & (signature_bit | run_bit)) == (signature_bit | run_bit)) {
            auto* run = plans + cur.ts->total_tokens + cur.pos;
            const uint32_t next = run[next_decl], types = run[type_base], syms = run[symbol_base];
            const uint32_t params = run[param_base], defs = run[job_base];
            if (next <= cur.pos || next > cur.end ||
                env.num_types > env.max_types || types > env.max_types - env.num_types ||
                env.num_syms > env.max_syms || syms > env.max_syms - env.num_syms ||
                env.num_params > env.max_params || params > env.max_params - env.num_params ||
                count > capacity || defs > capacity - count) {
                td.error_code = retry_parameters;
                return;
            }
            run[type_base] = env.num_types;
            run[symbol_base] = env.num_syms;
            run[param_base] = env.num_params;
            run[job_base] = count;
            env.num_types += types;
            env.num_syms += syms;
            env.num_params += params;
            count += defs;
            plans[cur.pos] = header | committed_bit;
            cur.pos = next;
            continue;
        }
        XeSignature signature;
        uint16_t flags;
        if (!try_xe_signature(cur, env, signature, flags, plans, tu)) break;
        const uint32_t name = signature.name_tok, end = signature.end;
        const uint64_t hash = cur.vals[name];
        const uint32_t off = cur.offs[name], len = cur.lens[name];
        const bool def = cur.kinds[end] == TK_LBRACE;
        const bool local = (flags & SF_STATIC) || (def && (flags & SF_EXTERN) && (flags & SF_INLINE));
        const uint8_t link = local ? LINK_STATIC : def ? LINK_GLOBAL : LINK_EXTERN;
        int32_t sid = tu_find_sym_ro(env, cur.src, env.sym_hash, hash, cur.src + off, len);
        if (sid < 0) {
            SymRec sym{};
            sym.name_hash = hash;
            sym.name_off = off;
            sym.name_len = len;
            sym.type_id = signature.type_id;
            sym.kind = SYM_FUNC;
            sym.linkage = link;
            sym.section = def ? SEC_TEXT : SEC_UNDEF;
            sym.is_defined = def;
            sid = tu_add_sym(env, env.sym_hash, sym);
            if (sid < 0) { td.error_code = -32; return; }
        } else if (def) {
            auto& sym = env.syms[sid];
            if (sym.kind != SYM_FUNC) { td.error_code = retry_parameters; return; }
            sym.type_id = signature.type_id;
            sym.linkage = link;
            sym.section = SEC_TEXT;
            sym.is_defined = 1;
        }
        if (!def) {
            cur.pos = end + 1;
            continue;
        }
        const uint32_t right = match[end];
        if (right <= end || right >= cur.end) { td.error_code = retry_parameters; return; }
        cur.pos = right + 1;
        const bool inl = local && (flags & SF_INLINE);
        if (count >= (inl && capacity > 4096 ? capacity - 4096 : capacity)) {
            td.error_code = -32;
            return;
        }
        if (right == end + 1 && cur.kinds[right] == TK_RBRACE) env.syms[sid].is_inline_asm = 3;
        auto& job = jobs[count++];
        job = {};
        job.tu_id = tu;
        job.sym_id = sid;
        job.type_id = signature.type_id;
        job.body_start = end;
        job.body_end = right;
        job.tok_len = right - end + 1;
        job.func_flags = (inl ? 1u : 0u) | (local ? 128u : 0u);
    }
}

#endif
} // namespace gpu::d
