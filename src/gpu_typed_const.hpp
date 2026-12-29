#pragma once
#include "gpu_softfloat.hpp"

// Included after gpu_types.cuh. ConstEval and the independent array
// initializer evaluator use the same type tags, conversions and operators.
namespace gpu::constant {

// In order of the usual arithmetic conversions after integer promotion.
// The payload for F32 contains the low 32 encoding bits, not a widened F64.
enum Tag : uint8_t { I32, U32, I64, U64, Float32, Float64 };

GPUCC_INLINE bool truth(int64_t v, uint8_t ct) {
    if (ct == Float32) return !softfloat::F32::is_zero(uint32_t(v));
    if (ct == Float64) return !softfloat::F64::is_zero(uint64_t(v));
    return v != 0;
}

GPUCC_INLINE int64_t as_integer(int64_t v, uint8_t ct) {
    if (ct == Float32) return softfloat::F32::to_i64(uint32_t(v));
    if (ct == Float64) return softfloat::F64::to_i64(uint64_t(v));
    return v;
}

GPUCC_INLINE uint32_t as_f32(int64_t v, uint8_t ct) {
    if (ct == Float32) return uint32_t(v);
    if (ct == Float64) return softfloat::narrow(uint64_t(v));
    return (ct == U32 || ct == U64) ? softfloat::F32::from_u64(uint64_t(v))
                                    : softfloat::F32::from_i64(v);
}

GPUCC_INLINE uint64_t as_f64(int64_t v, uint8_t ct) {
    if (ct == Float64) return uint64_t(v);
    if (ct == Float32) return softfloat::widen(uint32_t(v));
    return (ct == U32 || ct == U64) ? softfloat::F64::from_u64(uint64_t(v))
                                    : softfloat::F64::from_i64(v);
}

GPUCC_INLINE int64_t float_token(uint64_t encoded, uint16_t flags, uint8_t& ct) {
    ct = flags & TF_FLOAT32 ? Float32 : Float64;
    return ct == Float32 ? softfloat::narrow(encoded) : int64_t(encoded);
}

// Cast opcodes in ConstEval are 34..44, in TypeKind order from _Bool
// through double. Preserve the existing binary64 arithmetic for long double.
GPUCC_INLINE uint8_t cast_op(uint8_t kind, uint32_t size = 0) {
    if (kind >= TY_BOOL && kind <= TY_F64) return uint8_t(34 + kind - TY_BOOL);
    if (kind == TY_F80) return 44;
    if (kind == TY_PTR) return 42;
    if (kind == TY_ENUM) return size >= 8 ? 41 : 39;
    return 0;
}

// GCC clamps out-of-range floating static initializers to the destination
// limits. Clamp before a narrowing integer conversion could wrap the value.
GPUCC_INLINE int64_t fp_integer(int64_t v, uint8_t ct, uint8_t op) {
    unsigned width = 8u << ((op - 35u) / 2u);
    if (!(op & 1u)) {
        uint64_t x = ct == Float32 ? softfloat::F32::to_u64(uint32_t(v))
                                   : softfloat::F64::to_u64(uint64_t(v));
        uint64_t limit = UINT64_MAX >> (64u - width);
        return int64_t(x > limit ? limit : x);
    }
    int64_t x = as_integer(v, ct);
    int64_t hi = INT64_MAX >> (64u - width);
    return x > hi ? hi : (x < -hi - 1 ? -hi - 1 : x);
}

template <class F>
GPUCC_INLINE int64_t fp_binary(uint8_t op, typename F::Bits a, typename F::Bits b) {
    switch (op) {
        case 2: return F::mul(a, b);
        case 3: return F::div(a, b);
        case 5: return F::add(a, b);
        case 6: return F::sub(a, b);
    }
    int cmp = F::compare(a, b);
    switch (op) {
        case 9:  return cmp == -1;
        case 10: return cmp == -1 || cmp == 0;
        case 11: return cmp == 1;
        case 12: return cmp == 1 || cmp == 0;
        case 13: return cmp == 0;
        case 14: return cmp != 0;
    }
    return 0;
}

static GPUCC_NOINLINE void apply_fp(uint8_t op, int64_t& a, uint8_t& ac, int64_t b, uint8_t bc) {
    uint8_t ct = ac > bc ? ac : bc;
    if (ct == Float32) a = fp_binary<softfloat::F32>(op, as_f32(a, ac), as_f32(b, bc));
    else a = fp_binary<softfloat::F64>(op, as_f64(a, ac), as_f64(b, bc));
    ac = op >= 9 ? uint8_t(I32) : ct;
}

GPUCC_INLINE uint8_t int_lit_ct(uint64_t uv, uint16_t fl) {
    bool is_u = (fl & TF_UNSIGNED) != 0;
    bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
    if (is_l) return is_u || uv > INT64_MAX ? 3 : 2;
    if (is_u) return (uv > 0xFFFFFFFFULL) ? 3 : 1;
    if (uv > 0x7FFFFFFFULL) {
        if (uv > 0xFFFFFFFFULL || !(fl & TF_HEX)) return (uv > 0x7FFFFFFFFFFFFFFFULL) ? 3 : 2;
        return 1;
    }
    return 0;
}

GPUCC_INLINE uint8_t enum_ct(int64_t ev) {
    if (ev >= -2147483648LL && ev <= 2147483647LL) return 0;
    if (ev > 2147483647LL && ev <= 0xFFFFFFFFLL) return 1;
    return 2;
}

GPUCC_INLINE void apply_unary(uint8_t o, int64_t& v, uint8_t& ct) {
    if (o == 43) { v = as_f32(v, ct); ct = Float32; return; }
    if (o == 44) { v = int64_t(as_f64(v, ct)); ct = Float64; return; }
    if (ct >= Float32) {
        if (o == 30) return;
        if (o == 31) {
            v = ct == Float32 ? int64_t(softfloat::F32::neg(uint32_t(v)))
                              : int64_t(softfloat::F64::neg(uint64_t(v)));
            return;
        }
        if (o == 33 || o == 34) { v = truth(v, ct) == (o == 34); ct = I32; return; }
        if (o >= 35 && o <= 42) v = fp_integer(v, ct, o);
    }
    switch (o) {
        case 30: break;
        case 31:
            if (ct == 0) v = (int64_t)(int32_t)(-(uint32_t)v);
            else if (ct == 1) v = (int64_t)(uint32_t)(-(uint32_t)v);
            else v = (int64_t)(-(uint64_t)v);
            break;
        case 32:
            if (ct == 0) v = (int64_t)(int32_t)(~(uint32_t)v);
            else if (ct == 1) v = (int64_t)(uint32_t)(~(uint32_t)v);
            else v = ~v;
            break;
        case 33: v = (v == 0) ? 1 : 0; ct = 0; break;
        case 34: v = (v != 0) ? 1 : 0; ct = 0; break;
        case 35: v = (int8_t)v;  ct = 0; break;
        case 36: v = (uint8_t)v; ct = 0; break;
        case 37: v = (int16_t)v; ct = 0; break;
        case 38: v = (uint16_t)v; ct = 0; break;
        case 39: v = (int32_t)v; ct = 0; break;
        case 40: v = (uint32_t)v; ct = 1; break;
        case 41: ct = 2; break;
        case 42: ct = 3; break;
    }
}

GPUCC_INLINE void apply_binary(uint8_t o, int64_t& lhs, uint8_t& lct, int64_t rhs, uint8_t rct) {
    if (o == 18) { lhs = truth(lhs, lct) && truth(rhs, rct); lct = I32; return; }
    if (o == 19) { lhs = truth(lhs, lct) || truth(rhs, rct); lct = I32; return; }
    if (lct >= Float32 || rct >= Float32) {
        apply_fp(o, lhs, lct, rhs, rct);
        return;
    }
    if (o == 7) { // <<
        if (lct == 0) lhs = (int64_t)(int32_t)((uint32_t)lhs << (rhs & 31));
        else if (lct == 1) lhs = (int64_t)(uint32_t)((uint32_t)lhs << (rhs & 31));
        else lhs = (int64_t)((uint64_t)lhs << (rhs & 63));
        return;
    }
    if (o == 8) { // >>
        if (lct == 0) lhs = (int64_t)((int32_t)lhs >> (rhs & 31));
        else if (lct == 1) lhs = (int64_t)((uint32_t)lhs >> (rhs & 31));
        else if (lct == 2) lhs = lhs >> (rhs & 63);
        else lhs = (int64_t)((uint64_t)lhs >> (rhs & 63));
        return;
    }
    uint8_t ct = (lct > rct) ? lct : rct;
    if (o == 2 || o == 5 || o == 6 || o == 15 || o == 16 || o == 17) {
        uint64_t ul = (uint64_t)lhs, ur = (uint64_t)rhs, r = 0;
        switch (o) {
            case 2:  r = ul * ur; break;
            case 5:  r = ul + ur; break;
            case 6:  r = ul - ur; break;
            case 15: r = ul & ur; break;
            case 16: r = ul ^ ur; break;
            case 17: r = ul | ur; break;
        }
        if (ct == 0) lhs = (int64_t)(int32_t)r;
        else if (ct == 1) lhs = (int64_t)(uint32_t)r;
        else lhs = (int64_t)r;
        lct = ct;
        return;
    }
    if (o == 3 || o == 4) { // / %
        bool is_div = (o == 3);
        if (ct == 0) {
            int32_t l = (int32_t)lhs, r = (int32_t)rhs;
            if (!r) lhs = 0;
            else if (l == (-2147483647 - 1) && r == -1) lhs = is_div ? (-2147483647LL - 1LL) : 0;
            else lhs = is_div ? (int64_t)(l / r) : (int64_t)(l % r);
        } else if (ct == 1) {
            uint32_t l = (uint32_t)lhs, r = (uint32_t)rhs;
            lhs = r ? (int64_t)(is_div ? (l / r) : (l % r)) : 0;
        } else if (ct == 2) {
            int64_t l = lhs, r = rhs;
            if (!r) lhs = 0;
            else if (l == (-9223372036854775807LL - 1LL) && r == -1) lhs = is_div ? (-9223372036854775807LL - 1LL) : 0;
            else lhs = is_div ? (l / r) : (l % r);
        } else {
            uint64_t l = (uint64_t)lhs, r = (uint64_t)rhs;
            lhs = r ? (int64_t)(is_div ? (l / r) : (l % r)) : 0;
        }
        lct = ct;
        return;
    }
    // Comparisons 9..14: < <= > >= == !=
    bool res = false;
    if (ct == 0) {
        int32_t l = (int32_t)lhs, r = (int32_t)rhs;
        switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
    } else if (ct == 1) {
        uint32_t l = (uint32_t)lhs, r = (uint32_t)rhs;
        switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
    } else if (ct == 2) {
        int64_t l = lhs, r = rhs;
        switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
    } else {
        uint64_t l = (uint64_t)lhs, r = (uint64_t)rhs;
        switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
    }
    lhs = res ? 1 : 0;
    lct = 0;
}

GPUCC_INLINE uint64_t bits(int64_t v, uint8_t ct, uint8_t kind, uint32_t width) {
    uint8_t op = cast_op(kind, width);
    if (op) apply_unary(op, v, ct);
    return width < 8 ? (uint64_t(v) & ((uint64_t(1) << (width * 8)) - 1u)) : uint64_t(v);
}

GPUCC_INLINE uint64_t literal_bits(uint64_t raw, bool fp, uint16_t flags, bool neg,
                                  uint8_t kind, uint32_t width) {
    uint8_t ct;
    int64_t v;
    if (fp) v = float_token(raw, flags, ct);
    else { v = int64_t(raw); ct = int_lit_ct(raw, flags); }
    if (neg) apply_unary(31, v, ct);
    return bits(v, ct, kind, width);
}

GPUCC_INLINE uint8_t binary_op(uint8_t token) {
    switch (token) {
        case TK_STAR:    return 2;
        case TK_SLASH:   return 3;
        case TK_PERCENT: return 4;
        case TK_PLUS:    return 5;
        case TK_MINUS:   return 6;
        case TK_SHL:     return 7;
        case TK_SHR:     return 8;
        case TK_LT:      return 9;
        case TK_LE:      return 10;
        case TK_GT:      return 11;
        case TK_GE:      return 12;
        case TK_EQ:      return 13;
        case TK_NE:      return 14;
        case TK_AMP:     return 15;
        case TK_CARET:   return 16;
        case TK_PIPE:    return 17;
        case TK_LAND:    return 18;
        case TK_LOR:     return 19;
        default:         return 0;
    }
}

GPUCC_INLINE int precedence(uint8_t op) {
    if (op >= 30) return 11;
    if (op < 2 || op > 19) return 0;
    if (op <= 4) return 10;
    if (op <= 6) return 9;
    if (op <= 8) return 8;
    if (op <= 12) return 7;
    if (op <= 14) return 6;
    return 20 - op;
}

// Recognize only built-in scalar types here. A typedef or a pointer must
// go through the declaration parser, which has access to the TU's symbols.
GPUCC_INLINE uint8_t builtin_cast(const uint8_t* kinds, uint32_t& pos, uint32_t end, uint32_t flags) {
    uint32_t p = pos + 1;
    bool is_u = false, is_signed = false, is_long = false;
    uint8_t kind = TY_VOID;
    for (; p < end; ++p) {
        uint8_t k = kinds[p];
        if (k == TK_RPAREN) break;
        if (k == TK_UNSIGNED) is_u = true;
        else if (k == TK_SIGNED) is_signed = true;
        else if (k == TK_LONG) is_long = true;
        else if (k == TK_CONST || k == TK_VOLATILE) continue;
        else if (k == TK_BOOL) kind = TY_BOOL;
        else if (k == TK_CHAR_KW) kind = TY_I8;
        else if (k == TK_SHORT) kind = TY_I16;
        else if (k == TK_INT_KW) { if (kind == TY_VOID) kind = TY_I32; }
        else if (k == TK_FLOAT_KW || k == TK_FLOAT32) kind = TY_F32;
        else if (k == TK_DOUBLE || k == TK_FLOAT64 || k == TK_FLOAT32X || k == TK_FLOAT64X) kind = TY_F64;
        else return 0;
    }
    if (p == end) return 0;
    if (kind == TY_VOID) {
        if (!is_u && !is_signed && !is_long) return 0;
        kind = TY_I32;
    }
    if (kind == TY_I32 && is_long) kind = TY_I64;
    if (kind == TY_I8 && !is_signed && (flags & CF_UNSIGNED_CHAR)) is_u = true;
    if (is_u && kind >= TY_I8 && kind <= TY_I64) ++kind;
    pos = p + 1;
    return cast_op(kind);
}

// Bounded fast path for literal expressions. On any unsupported operand or
// stack overflow the cursor is left untouched for the general evaluator.
static GPUCC_NOINLINE bool numeric(const TokenStreamSoA& ts, uint32_t& pos, uint32_t end,
                            uint32_t flags, int64_t& value, uint8_t& ct) {
    constexpr int capacity = 32;
    constexpr uint8_t paren = 1, question = 20, select = 21;
    int64_t vals[capacity];
    uint8_t types[capacity], ops[capacity];
    int nv = 0, no = 0, depth = 0;
    auto reduce = [&]() -> bool {
        uint8_t op = ops[--no];
        if (op == paren || op == question) return false;
        if (op >= 30) {
            if (!nv || (op == 32 && types[nv - 1] >= Float32)) return false;
            apply_unary(op, vals[nv - 1], types[nv - 1]);
        } else if (op == select) {
            if (nv < 3) return false;
            nv -= 2;
            const int chosen = truth(vals[nv - 1], types[nv - 1]) ? nv : nv + 1;
            uint8_t common = types[nv] > types[nv + 1] ? types[nv] : types[nv + 1];
            vals[nv - 1] = vals[chosen];
            types[nv - 1] = types[chosen];
            apply_unary(39 + common, vals[nv - 1], types[nv - 1]);
        } else {
            if (nv < 2) return false;
            --nv;
            if ((types[nv] >= Float32 || types[nv - 1] >= Float32) &&
                (op == 4 || op == 7 || op == 8 || (op >= 15 && op <= 17))) return false;
            apply_binary(op, vals[nv - 1], types[nv - 1], vals[nv], types[nv]);
        }
        return true;
    };
    bool operand = true;
    uint32_t p = pos;
    while (p < end) {
        uint8_t k = ts.d_kind[p];
        if (operand) {
            if (k == TK_BUILTIN_INF || k == TK_BUILTIN_NAN) {
                if (nv == capacity || end - p < 3 || ts.d_kind[p + 1] != TK_LPAREN) return false;
                bool single = ts.d_len && ts.d_len[p] == 14;
                p += 2;
                if (k == TK_BUILTIN_NAN && ts.d_kind[p] == TK_STR) ++p;
                if (p >= end || ts.d_kind[p] != TK_RPAREN) return false;
                uint64_t raw = k == TK_BUILTIN_INF ? softfloat::F64::inf : softfloat::F64::nan;
                vals[nv] = float_token(raw, single ? TF_FLOAT32 : 0, types[nv]);
                ++nv;
                ++p;
                operand = false;
                continue;
            }
            if (k == TK_INT || k == TK_FLOAT || k == TK_CHAR) {
                if (nv == capacity) return false;
                uint16_t fl = ts.d_flags ? ts.d_flags[p] : 0;
                uint64_t raw = ts.d_val[p];
                if (k == TK_FLOAT) vals[nv] = float_token(raw, fl, types[nv]);
                else {
                    vals[nv] = int64_t(raw);
                    types[nv] = k == TK_INT ? int_lit_ct(raw, fl) : uint8_t(I32);
                }
                ++nv;
                ++p;
                operand = false;
                continue;
            }
            if (no == capacity) return false;
            if (k == TK_LPAREN) {
                uint8_t cast = builtin_cast(ts.d_kind, p, end, flags);
                if (cast) { ops[no++] = cast; continue; }
                ops[no++] = paren;
                ++depth;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                ops[no++] = k == TK_PLUS ? 30 : k == TK_MINUS ? 31 : k == TK_TILDE ? 32 : 33;
            } else return false;
        } else if (k == TK_RPAREN && depth) {
            while (no && ops[no - 1] != paren) if (!reduce()) return false;
            if (!no) return false;
            --no;
            --depth;
        } else if (k == TK_COLON) {
            while (no && ops[no - 1] != question) if (!reduce()) return false;
            if (!no) return false;
            ops[no - 1] = select;
            operand = true;
        } else {
            uint8_t op = k == TK_QUEST ? question : binary_op(k);
            if (!op) {
                if (k == TK_COMMA || k == TK_RBRACE || k == TK_RPAREN || k == TK_RBRACK ||
                    k == TK_SEMI || k == TK_EOF) break;
                return false;
            }
            while (no && precedence(ops[no - 1]) >= precedence(op) && precedence(ops[no - 1]))
                if (!reduce()) return false;
            if (no == capacity) return false;
            ops[no++] = op;
            operand = true;
        }
        ++p;
    }
    if (depth || operand) return false;
    while (no) if (!reduce()) return false;
    if (nv != 1) return false;
    pos = p;
    value = vals[0];
    ct = types[0];
    return true;
}

} // namespace gpu::constant

GPUCC_INLINE bool eval_numeric_init_bits(const TokenStreamSoA& ts, uint32_t s, uint32_t e,
                                        const TypeRec& target, uint64_t& out, uint32_t compile_flags = 0) {
    int64_t v;
    uint8_t ct;
    if (!gpu::constant::numeric(ts, s, e, compile_flags, v, ct) || s != e) return false;
    out = gpu::constant::bits(v, ct, target.kind, target.size);
    return true;
}
