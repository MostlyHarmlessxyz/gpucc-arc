#pragma once

namespace gpu::d {

// The signature prepass never uses a brace or any token inside this
// initializer. Keep the count at '{' and the owner at each literal.
// Bound the work of a single planning lane on large generated tables.
constexpr uint32_t min_literal_count = 64, max_literal_count = 4096;
constexpr uint32_t literal_ready = 1u << 30, literal_bool = 1u << 8;

#ifndef GPUCC_XE_NATIVE
inline void plan_literal_array(const TokenStreamSoA& ts, uint32_t lb, uint32_t* plans) {
    if (lb < 2 || ts.d_kind[lb - 1] != TK_ASSIGN || ts.d_kind[lb - 2] != TK_RBRACK ||
        ts.d_depth[lb] != 0) return;
    const uint32_t rb = ts.d_match[lb];
    if (rb <= lb || rb >= ts.total_tokens || ts.d_kind[rb] != TK_RBRACE) return;
    const uint32_t count = (rb - lb) / 2; // optional comma after the last element
    if (count < min_literal_count || count > max_literal_count) return;
    for (uint32_t p = lb + 1; p < rb; p += 2) {
        const auto k = ts.d_kind[p];
        if ((k != TK_INT && k != TK_CHAR) || (p + 1 < rb && ts.d_kind[p + 1] != TK_COMMA)) return;
        // An unmatched prefix is inert. Only D0 can publish literal_ready.
        plans[p] = lb;
    }
    plans[lb] = count;
}

inline void write_literal(const TokenStreamSoA& ts, uint32_t p, const uint32_t* plans, TuEnv* envs) {
    const auto k = ts.d_kind[p];
    if (k != TK_INT && k != TK_CHAR) return;
    const uint32_t lb = plans[p];
    if (!lb || !(plans[lb] & literal_ready)) return;
    const uint32_t width = plans[lb] & 255u;
    const auto& env = envs[plans[lb + 4]];
    const uint32_t offset = plans[lb + 2] + ((p - lb - 1) / 2) * width;
    uint64_t value = ts.d_val[p];
    if (plans[lb] & literal_bool) value = value != 0;
    store_numeric_bits(env.data, env.data_cap, offset, width, value);
}
#else
inline uint32_t literal_array_count(const TokCursor& cur, const TuEnv& env, uint32_t tid,
                                    const uint32_t* plans) {
    if (!plans || cur.kind() != TK_LBRACE) return 0;
    const uint32_t count = plans[cur.pos];
    if (!count || count > max_literal_count || cur.ts->d_match[cur.pos] >= cur.end) return 0;
    const TypeRec& t = env.types[tid];
    if (t.kind != TY_ARRAY || t.base >= env.max_types) return 0;
    const TypeRec& et = env.types[t.base];
    const auto width = et.size;
    if (!ty_is_int(et) || !et.is_complete || (width != 1 && width != 2 && width != 4 && width != 8))
        return 0;
    if (t.is_complete) {
        if (count > t.array_len || t.align != et.align || uint64_t(t.array_len) * width != t.size) return 0;
    } else if (env.num_types >= env.max_types) return 0;
    return count;
}

inline void defer_literal_array(TokCursor& cur, uint32_t* plans, uint32_t tu,
                                uint32_t offset, const TypeRec& elem) {
    const uint32_t lb = cur.pos;
    // The first two commas are free. D0 has reserved this entire array
    // in the zeroed TU data pool, so omitted trailing elements stay zero.
    plans[lb + 2] = offset;
    plans[lb + 4] = tu;
    plans[lb] = literal_ready | (elem.kind == TY_BOOL ? literal_bool : 0u) | elem.size;
    cur.pos = cur.ts->d_match[lb] + 1;
}
#endif

} // namespace gpu::d
