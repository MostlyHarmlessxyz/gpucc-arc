#pragma once

namespace gpu::d {

struct XeSignature {
    uint32_t name_tok, type_id, end;
};

// A header with N parameters occupies N + 2 words starting at its
// first token. Only the header word sets bit 31. The return type and
// each parameter use one byte each for type (or typedef marker),
// pointer depth, name offset and typedef offset. Offsets fit in 7 bits.
constexpr uint32_t signature_span = 128;
constexpr uint32_t max_params = 8, max_stars = 3;
constexpr uint32_t signature_bit = 1u << 31;
constexpr uint32_t variadic_bit = 1u << 12;

#ifndef GPUCC_XE_NATIVE
// A successful match never crosses a semicolon, a brace or the end of a
// file. Two work-items therefore cannot publish overlapping records.
inline bool plan_signature(const TokenStreamSoA& ts, uint32_t start, uint32_t compile_flags,
                           uint32_t* plans) {
    if (start) {
        const auto prev = ts.d_kind[start - 1];
        if (prev != TK_SEMI && prev != TK_RBRACE && prev != TK_EOF) return false;
    }
    if (ts.d_depth && ts.d_depth[start]) return false;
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
    if (cur.match(TK_STATIC)) fl |= SF_STATIC;
    else if (cur.match(TK_EXTERN)) fl |= SF_EXTERN;
    if (cur.match(TK_INLINE)) fl |= SF_INLINE;
    if (cur.match(TK_CONST)) fl |= SF_CONST;
    Part ret{}, params[max_params]{};
    if (!parse_part(ret) || !ret.name || !cur.match(TK_LPAREN)) return false;
    uint32_t count = 0;
    bool variadic = false;
    if (cur.kind() == TK_VOID && cur.kind(1) == TK_RPAREN) {
        ++cur.pos;
    } else if (cur.kind() != TK_RPAREN) {
        do {
            if (count && cur.match(TK_ELLIPSIS)) { variadic = true; break; }
            cur.match(TK_CONST);
            if (count == max_params || !parse_part(params[count])) return false;
            ++count;
        } while (cur.match(TK_COMMA));
    }
    if (!cur.match(TK_RPAREN) || (cur.kind() != TK_SEMI && cur.kind() != TK_LBRACE)) return false;

    plans[start] = signature_bit | (uint32_t(fl) << 16) | (variadic ? variadic_bit : 0u) |
                   (count << 8) | (cur.pos - start);
    plans[start + 1] = ret.word();
    for (uint32_t i = 0; i < count; ++i) plans[start + 2 + i] = params[i].word();
    return true;
}
#else
inline bool try_xe_signature(TokCursor cur, TuEnv& env, XeSignature& result, uint16_t& flags,
                             const uint32_t* plans) {
    if (!plans) return false;
    plans += cur.pos;
    const uint32_t head = *plans;
    if (!(head & signature_bit)) return false;
    const uint32_t count = (head >> 8) & 15;
    const uint32_t end = cur.pos + (head & 255);
    const uint32_t max_types = (count + 1) * max_stars + 1;
    if (count > max_params || end >= cur.end || !cur.dscr || !env.serial() || env.decl_cache() ||
        env.num_types > env.max_types || env.max_types - env.num_types < max_types ||
        env.num_params > env.max_params || env.max_params - env.num_params < count)
        return false;
    // Resolve typedefs against the current declaration environment. No
    // shared state is changed until every name has been resolved.
    uint32_t bases[max_params + 1];
    for (uint32_t i = 0; i <= count; ++i) {
        const uint32_t part = plans[i + 1];
        uint32_t id = part & 255;
        if (id == TID_FIRST_CUSTOM) {
            const uint32_t p = cur.pos + (part >> 24);
            if (!tu_lookup_typedef_tid(env, cur.src, cur.vals[p], cur.src + cur.offs[p], cur.lens[p], id))
                return false;
        }
        bases[i] = id;
    }

    // Preserve parse_declarator allocation order, including parameter decay.
    auto materialize = [&](uint32_t i) {
        uint32_t id = bases[i];
        const uint32_t stars = (plans[i + 1] >> 8) & 255;
        for (uint32_t j = 0; j < stars; ++j) id = tu_make_ptr(env, id);
        return id;
    };
    TypeRec fn{};
    fn.kind = TY_FUNC;
    fn.is_complete = 1;
    fn.size = fn.align = 8;
    fn.base = materialize(0);
    fn.is_variadic = (head & variadic_bit) != 0;
    fn.members_start = count ? env.num_params : 0;
    fn.members_count = count;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t name = (plans[i + 2] >> 16) & 255;
        FuncParamRec param{};
        param.type_id = ty_decay(env, materialize(i + 1));
        if (name) {
            param.name_hash = cur.vals[cur.pos + name];
            param.name_off = cur.offs[cur.pos + name];
            param.name_len = cur.lens[cur.pos + name];
        }
        env.params[fn.members_start + i] = param;
    }
    env.num_params += count;
    result = {cur.pos + ((plans[1] >> 16) & 255), tu_alloc_type(env, fn), end};
    flags = (head >> 16) & 255;
    return true;
}

#endif
} // namespace gpu::d
