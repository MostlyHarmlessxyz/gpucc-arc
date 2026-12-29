#pragma once

namespace gpu::d {

// A literal stores its distance back to the outer brace and its flat index.
// Before D0 the brace stores the outer count and either a column count,
// zero (flat list), or the marker for a pair of single-member initializers.
constexpr uint32_t min_literal_count = 64, max_literal_count = 4096;
constexpr uint32_t literal_ready = 1u << 30, literal_bool = 1u << 8;
constexpr uint32_t literal_pairs = 1u << 29;
constexpr uint32_t max_literal_span = 7 * max_literal_count;
static_assert(max_literal_span < (1u << 15)); // Leave bit 31 to function signatures.

#ifndef GPUCC_XE_NATIVE
inline void plan_literal_array(const TokenStreamSoA& ts, uint32_t lb, uint32_t* plans) {
    if (lb < 2 || ts.d_kind[lb - 1] != TK_ASSIGN || ts.d_kind[lb - 2] != TK_RBRACK ||
        ts.d_depth[lb] != 0) return;
    const uint32_t rb = ts.d_match[lb];
    if (rb <= lb || rb >= ts.total_tokens || ts.d_kind[rb] != TK_RBRACE) return;
    const uint32_t span = rb - lb;
    if (span < 2 * min_literal_count || span > max_literal_span) return;
    uint32_t p = lb + 1, index = 0;
    auto literal = [&] {
        if (p < rb && (ts.d_kind[p] == TK_MINUS || ts.d_kind[p] == TK_PLUS)) ++p;
        if (p >= rb || index == max_literal_count ||
            (ts.d_kind[p] != TK_INT && ts.d_kind[p] != TK_CHAR)) return false;
        plans[p] = ((p - lb) << 16) | index++;
        ++p;
        return true;
    };
    // Partial prefixes have no header and cannot be published by D0.
    if (ts.d_kind[p] != TK_LBRACE) {
        while (p < rb) {
            if (!literal() || (p < rb && ts.d_kind[p++] != TK_COMMA)) return;
        }
        plans[lb] = index;
        return;
    }
    const bool pairs = ts.d_kind[p + 1] == TK_LBRACE;
    auto take = [&](uint8_t k) {
        if (p >= rb || ts.d_kind[p] != k) return false;
        ++p;
        return true;
    };
    uint32_t rows = 0, columns = 0;
    while (p < rb) {
        if (!take(TK_LBRACE)) return;
        const uint32_t first = index;
        do {
            if (pairs && !take(TK_LBRACE)) return;
            if (!literal()) return;
            if (pairs) {
                take(TK_COMMA);
                if (!take(TK_RBRACE)) return;
            }
        } while (take(TK_COMMA) && p < rb && ts.d_kind[p] != TK_RBRACE);
        if (!take(TK_RBRACE) || (p < rb && !take(TK_COMMA))) return;
        if (!rows) columns = index - first;
        if (index - first != columns || (pairs && columns != 2)) return;
        ++rows;
    }
    plans[lb] = rows | (pairs ? literal_pairs : columns << 16);
}

inline void write_literal(const TokenStreamSoA& ts, uint32_t p, const uint32_t* plans, TuEnv* envs) {
    const auto k = ts.d_kind[p];
    if (k != TK_INT && k != TK_CHAR) return;
    const uint32_t ref = plans[p];
    if (!ref) return;
    const uint32_t lb = p - (ref >> 16), index = ref & 0xffffu;
    const uint32_t layout = plans[lb];
    if (!(layout & literal_ready)) return;
    const auto& env = envs[plans[lb - 1]];
    uint32_t offset = plans[lb - 2], scalar = layout;
    if (layout & literal_pairs) {
        offset += (index / 2) * plans[lb + 1];
        if (index & 1) {
            offset += plans[lb + 2];
            scalar >>= 9;
        }
    } else offset += index * (scalar & 255u);
    uint64_t value = ts.d_val[p];
    if (ts.d_kind[p - 1] == TK_MINUS) {
        const uint16_t flags = ts.d_flags ? ts.d_flags[p] : 0;
        // Negate at the literal's promoted width before widening or narrowing.
        value = gpu::constant::literal_bits(value, false, flags, true, TY_U64, 8);
    }
    if (scalar & literal_bool) value = value != 0;
    store_numeric_bits(env.data, env.data_cap, offset, scalar & 255u, value);
}
#else
inline uint32_t literal_scalar(const TypeRec& t) {
    const auto w = t.size;
    if (!ty_is_int(t) || !t.is_complete || (w != 1 && w != 2 && w != 4 && w != 8)) return 0;
    return w | (t.kind == TY_BOOL ? literal_bool : 0u);
}

inline uint32_t literal_array_count(const TokCursor& cur, const TuEnv& env, uint32_t tid,
                                    uint32_t* plans) {
    if (!plans || cur.kind() != TK_LBRACE) return 0;
    const uint32_t lb = cur.pos, header = plans[lb], count = header & 0xffffu;
    if (!count || count > max_literal_count || cur.ts->d_match[lb] >= cur.end) return 0;
    auto valid_type = [&](uint32_t id) { return id < env.num_types && id < env.max_types; };
    if (!valid_type(tid)) return 0;
    const TypeRec& t = env.types[tid];
    if (t.kind != TY_ARRAY || !valid_type(t.base)) return 0;
    const TypeRec& et = env.types[t.base];
    if (!et.is_complete || !et.size) return 0;
    if (t.is_complete) {
        if (count > t.array_len || t.align != et.align || uint64_t(t.array_len) * et.size != t.size) return 0;
    } else if (env.num_types >= env.max_types || uint64_t(count) * et.size > UINT32_MAX) return 0;
    if (header == count) return literal_scalar(et) ? count : 0;

    // Stage the verified scalar layouts in the first row's opening brace.
    // Only defer_literal_array can publish them, after successful allocation.
    if (header & literal_pairs) {
        if (et.kind != TY_STRUCT || et.members_count != 2 || env.num_fields > env.max_fields ||
            et.members_start > env.num_fields || env.num_fields - et.members_start < 2) return 0;
        uint32_t layout = literal_pairs, next = 0;
        for (uint32_t i = 0; i < 2; ++i) {
            const auto& f = env.fields[et.members_start + i];
            if (f.is_anon || f.bit_width || !f.name_len || !valid_type(f.type_id) ||
                (!i && f.offset) || f.offset < next || f.offset > et.size) return 0;
            const auto& u = env.types[f.type_id];
            if (u.kind != TY_UNION || !u.is_complete || u.size > et.size - f.offset ||
                !u.members_count || u.members_start >= env.num_fields) return 0;
            const auto& member = env.fields[u.members_start];
            if (member.is_anon || member.bit_width || !member.name_len || member.offset ||
                !valid_type(member.type_id)) return 0;
            const uint32_t scalar = literal_scalar(env.types[member.type_id]);
            if (!scalar || (scalar & 255u) > u.size) return 0;
            layout |= scalar << (9 * i);
            next = f.offset + u.size;
        }
        plans[lb + 1] = layout;
        plans[lb + 2] = env.fields[et.members_start + 1].offset;
    } else {
        if (et.kind != TY_ARRAY || et.array_len != (header >> 16) || !valid_type(et.base)) return 0;
        const auto& inner = env.types[et.base];
        const uint32_t scalar = literal_scalar(inner);
        if (!scalar || et.align != inner.align || uint64_t(et.array_len) * inner.size != et.size) return 0;
        plans[lb + 1] = scalar;
    }
    return count;
}

inline void defer_literal_array(TokCursor& cur, uint32_t* plans, uint32_t tu,
                                uint32_t offset, const TypeRec& elem) {
    const uint32_t lb = cur.pos;
    const uint32_t layout = plans[lb] >> 16 ? plans[lb + 1] : literal_scalar(elem);
    // The required "] = {" prefix cannot overlap a signature or another
    // initializer. The two extra words for pairs are the first two braces.
    plans[lb - 2] = offset;
    plans[lb - 1] = tu;
    if (layout & literal_pairs) plans[lb + 1] = elem.size;
    plans[lb] = literal_ready | layout;
    cur.pos = cur.ts->d_match[lb] + 1;
}
#endif

} // namespace gpu::d
