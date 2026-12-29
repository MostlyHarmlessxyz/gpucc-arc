#pragma once

namespace gpu::d {

struct XeSignature {
    uint32_t name_tok, type_id, end;
};

// Avoid both recursive parser entries for ordinary file-scope functions.
// Keep the cursor and pending types private until the entire header matches.
inline bool try_xe_signature(TokCursor cur, TuEnv& env, XeSignature& result, uint16_t& flags) {
    constexpr uint32_t max_params = 8;
    constexpr uint32_t max_stars = 2;
    constexpr uint32_t max_types = (max_params + 1) * max_stars + 1;
    if (!cur.dscr || !env.single_threaded || env.hot_cache ||
        env.num_types > env.max_types || env.max_types - env.num_types < max_types ||
        env.num_params > env.max_params || env.max_params - env.num_params < max_params)
        return false;

    struct Part {
        uint32_t base, stars, name;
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
            case TK_CHAR_KW: part.base = (env.compile_flags & CF_UNSIGNED_CHAR) ? TID_U8 : TID_I8; break;
            case TK_FLOAT_KW: case TK_FLOAT32: part.base = TID_F32; break;
            case TK_DOUBLE: case TK_FLOAT64: case TK_FLOAT32X: part.base = TID_F64; break;
            case TK_FLOAT64X: part.base = TID_F80; break;
            case TK_LONG:
                part.base = TID_I64;
                if (cur.kind(1) == TK_DOUBLE) { part.base = TID_F80; ++cur.pos; }
                break;
            case TK_IDENT:
                if (segment(cur.tok_val()) ||
                    !tu_lookup_typedef_tid(env, cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len(), part.base))
                    return false;
                break;
            default: return false;
        }
        ++cur.pos;
        part.stars = 0;
        while (cur.match(TK_STAR)) {
            if (++part.stars > max_stars) return false;
            while (cur.match(TK_CONST) || cur.match(TK_RESTRICT) || cur.match(TK_VOLATILE)) {}
        }
        part.name = UINT32_MAX;
        if (cur.kind() == TK_IDENT) {
            if (segment(cur.tok_val())) return false;
            part.name = cur.pos++;
        }
        return true;
    };

    uint16_t fl = SF_NONE;
    if (cur.match(TK_STATIC)) fl |= SF_STATIC;
    else if (cur.match(TK_EXTERN)) fl |= SF_EXTERN;
    if (cur.match(TK_INLINE)) fl |= SF_INLINE;
    if (cur.match(TK_CONST)) fl |= SF_CONST;
    Part ret, params[max_params];
    if (!parse_part(ret) || ret.name == UINT32_MAX || !cur.match(TK_LPAREN)) return false;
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

    // Match parse_declarator's allocation order, including typedef parameter decay.
    auto materialize = [&](const Part& part) {
        uint32_t id = part.base;
        for (uint32_t i = 0; i < part.stars; ++i) id = tu_make_ptr(env, id);
        return id;
    };
    TypeRec fn{};
    fn.kind = TY_FUNC;
    fn.is_complete = 1;
    fn.size = fn.align = 8;
    fn.base = materialize(ret);
    fn.is_variadic = variadic;
    fn.members_start = count ? env.num_params : 0;
    fn.members_count = count;
    for (uint32_t i = 0; i < count; ++i) {
        const Part& part = params[i];
        FuncParamRec param{};
        param.type_id = ty_decay(env, materialize(part));
        if (part.name != UINT32_MAX) {
            param.name_hash = cur.vals[part.name];
            param.name_off = cur.offs[part.name];
            param.name_len = cur.lens[part.name];
        }
        env.params[fn.members_start + i] = param;
    }
    env.num_params += count;
    result = {ret.name, tu_alloc_type(env, fn), cur.pos};
    flags = fl;
    return true;
}

} // namespace gpu::d
