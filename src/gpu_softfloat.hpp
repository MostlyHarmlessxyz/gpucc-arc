#pragma once
#include <stdint.h>

// The compiler manipulates target IEEE encodings, including on devices without
// FP64. Arithmetic rounds once, to nearest with ties to even. No host FP mode,
// library conversion routine or compiler-specific 128-bit integer is required.
#ifdef __CUDACC__
#define GPUCC_SF __host__ __device__ inline
#else
#define GPUCC_SF inline
#endif

namespace gpu::softfloat {
namespace detail {

// Magnitude is m * 2^e. When a result has been shortened, bit 0 includes the
// OR of all discarded bits and is strictly below the final rounding bit.
struct Scaled {
    uint64_t m;
    int e;
};

GPUCC_SF int msb(uint64_t x) {
#ifdef __CUDA_ARCH__
    return 63 - __clzll(x);
#else
    return 63 - __builtin_clzll(x);
#endif
}

GPUCC_SF uint64_t shift_jam(uint64_t m, int n) {
    if (n == 0) return m;
    if (n >= 64) return m != 0;
    return (m >> n) | ((m << (64 - n)) != 0);
}

// Multiply and divide take nonzero operands of at most 63 significant bits.
GPUCC_SF Scaled normalize(Scaled a) {
    int shift = 62 - msb(a.m);
    return {a.m << shift, a.e - shift};
}

GPUCC_SF Scaled product(Scaled a, Scaled b) {
    a = normalize(a);
    b = normalize(b);
    uint64_t ah = a.m >> 32, al = uint32_t(a.m);
    uint64_t bh = b.m >> 32, bl = uint32_t(b.m);
    uint64_t lo = al * bl;
    uint64_t x = ah * bl + (lo >> 32);
    uint64_t y = al * bh + uint32_t(x);
    uint64_t hi = ah * bh + (x >> 32) + (y >> 32);
    return {hi | (uint32_t(lo | y) != 0), a.e + b.e + 64};
}

// A normalized ratio lies in (1/2, 2). Keep 55 fractional bits for the
// binary64 significand, guard and sticky bits, including ratios below one.
GPUCC_SF Scaled quotient(Scaled a, Scaled b) {
    a = normalize(a);
    b = normalize(b);
    uint64_t q = 0;
    for (int i = 0; i <= 55; ++i) {
        bool ge = a.m >= b.m;
        q = (q << 1) | ge;
        a.m = (a.m - (ge ? b.m : 0)) << 1;
    }
    return {q | (a.m != 0), a.e - b.e - 55};
}

} // namespace detail

constexpr int unordered = 2;

template<class UInt, int Fraction, int Bias>
struct Binary {
    using Bits = UInt;
    static constexpr UInt hidden = UInt(1) << Fraction;
    static constexpr UInt sign = UInt(1) << (sizeof(UInt) * 8 - 1);
    static constexpr UInt inf = sign - hidden;
    static constexpr UInt quiet = hidden >> 1;
    static constexpr UInt nan = inf | quiet;

    GPUCC_SF static bool is_nan(UInt x) { return (x & ~sign) > inf; }
    GPUCC_SF static bool is_zero(UInt x) { return (x & ~sign) == 0; }
    GPUCC_SF static UInt neg(UInt x) { return x ^ sign; }

    // Returns -1, 0, 1 or unordered. Both zeros compare equal.
    GPUCC_SF static int compare(UInt x, UInt y) {
        if (is_nan(x) || is_nan(y)) return unordered;
        if (x == y || is_zero(x | y)) return 0;
        if ((x ^ y) & sign) return (x & sign) ? -1 : 1;
        return (x < y) != bool(x & sign) ? -1 : 1;
    }

    GPUCC_SF static detail::Scaled unpack(UInt x) {
        int field = int((x & ~sign) >> Fraction);
        uint64_t m = (x & (hidden - 1)) | (field ? hidden : 0);
        return {m, (field ? field : 1) - Bias - Fraction};
    }

    GPUCC_SF static UInt pack(UInt s, detail::Scaled a) {
        if (!a.m) return s;
        int exp = a.e + detail::msb(a.m);
        if (exp > Bias) return s | inf;
        if (exp < 1 - Bias) exp = 1 - Bias;
        int shift = exp - Fraction - a.e;
        if (shift > 64) return s;
        if (shift > 0) {
            uint64_t half = uint64_t(1) << (shift - 1);
            bool up = (a.m & half) && (a.m & ((half - 1) | (half << 1)));
            a.m = (shift == 64 ? 0 : a.m >> shift) + up;
        } else {
            a.m <<= -shift;
        }
        // The hidden bit increments the biased exponent of normal results.
        // A significand carry handles both subnormal and overflow boundaries.
        return s | ((UInt(exp + Bias - 1) << Fraction) + UInt(a.m));
    }

    GPUCC_SF static UInt from_u64(uint64_t x) { return pack(0, {x, 0}); }
    GPUCC_SF static UInt from_i64(int64_t x) {
        return x < 0 ? pack(sign, {0 - uint64_t(x), 0}) : from_u64(uint64_t(x));
    }

    // C casts truncate. Outside the representable range use GCC's static
    // initializer behavior (clamp infinities/overflow and map NaN to zero).
    GPUCC_SF static uint64_t to_u64(UInt x) {
        if ((x & sign) || is_nan(x)) return 0;
        auto a = unpack(x);
        if (a.e >= 64 - Fraction) return UINT64_MAX;
        if (a.e < -Fraction) return 0;
        return a.e < 0 ? a.m >> -a.e : a.m << a.e;
    }

    GPUCC_SF static int64_t to_i64(UInt x) {
        uint64_t m = to_u64(x & ~sign);
        if (m > INT64_MAX) return (x & sign) ? INT64_MIN : INT64_MAX;
        return (x & sign) ? -int64_t(m) : int64_t(m);
    }

    GPUCC_SF static UInt add(UInt x, UInt y) {
        if (is_nan(x)) return x | quiet;
        if (is_nan(y)) return y | quiet;
        if ((x & ~sign) < (y & ~sign)) {
            UInt tmp = x; x = y; y = tmp;
        }
        bool subtract = (x ^ y) & sign;
        if ((x & ~sign) == inf)
            return subtract && (y & ~sign) == inf ? nan : x;
        if (subtract && (x & ~sign) == (y & ~sign)) return 0;
        auto a = unpack(x), b = unpack(y);
        // Cancellation of more than one bit is possible only at exponent
        // distances 0 and 1, where alignment is exact.
        uint64_t l = a.m << 3, r = detail::shift_jam(b.m << 3, a.e - b.e);
        return pack(x & sign, {subtract ? l - r : l + r, a.e - 3});
    }

    GPUCC_SF static UInt sub(UInt x, UInt y) {
        return add(x, is_nan(y) ? y : neg(y));
    }

    GPUCC_SF static UInt mul(UInt x, UInt y) {
        if (is_nan(x)) return x | quiet;
        if (is_nan(y)) return y | quiet;
        UInt s = (x ^ y) & sign;
        if ((x & ~sign) == inf || (y & ~sign) == inf)
            return is_zero(x) || is_zero(y) ? nan : s | inf;
        if (is_zero(x) || is_zero(y)) return s;
        return pack(s, detail::product(unpack(x), unpack(y)));
    }

    GPUCC_SF static UInt div(UInt x, UInt y) {
        if (is_nan(x)) return x | quiet;
        if (is_nan(y)) return y | quiet;
        UInt s = (x ^ y) & sign;
        if ((x & ~sign) == inf) return (y & ~sign) == inf ? nan : s | inf;
        if (is_zero(y)) return is_zero(x) ? nan : s | inf;
        if (is_zero(x) || (y & ~sign) == inf) return s;
        return pack(s, detail::quotient(unpack(x), unpack(y)));
    }
};

using F32 = Binary<uint32_t, 23, 127>;
using F64 = Binary<uint64_t, 52, 1023>;

GPUCC_SF uint64_t widen(uint32_t x) {
    uint64_t s = uint64_t(x & F32::sign) << 32;
    if ((x & ~F32::sign) >= F32::inf)
        return s | F64::inf | (uint64_t(x & (F32::hidden - 1)) << 29)
                 | (F32::is_nan(x) ? F64::quiet : 0);
    return F64::pack(s, F32::unpack(x));
}

GPUCC_SF uint32_t narrow(uint64_t x) {
    uint32_t s = uint32_t(x >> 32) & F32::sign;
    if ((x & ~F64::sign) >= F64::inf)
        return s | F32::inf | uint32_t((x & (F64::hidden - 1)) >> 29)
                 | (F64::is_nan(x) ? F32::quiet : 0);
    return F32::pack(s, F64::unpack(x));
}

namespace detail {

// Every binary64 rounding midpoint has at most 768 significant decimal
// digits. For a negative binary exponent the largest possible coefficient
// is (2^54 - 1) * 5^1075. A longer input can only break a tie at its prefix.
constexpr int decimal_digits = 768;

// After early range checks 10^-324 <= leading decimal place <= 10^308.
// The numerator is < 10^768 (2552 bits), the denominator <= 5^1091
// (2534 bits). Aligning their high bits and doubling a remainder needs at
// most 2553 bits. Only the used limbs are initialized and visited.
struct Big {
    uint32_t limb[80];
    int n;

    GPUCC_SF explicit Big(uint32_t v) : n(1) { limb[0] = v; }
    GPUCC_SF bool zero() const { return n == 1 && limb[0] == 0; }
    GPUCC_SF int top() const { return 32 * (n - 1) + msb(limb[n - 1]); }

    GPUCC_SF void mul_add(uint32_t factor, uint32_t carry) {
        for (int i = 0; i < n; ++i) {
            uint64_t t = uint64_t(limb[i]) * factor + carry;
            limb[i] = uint32_t(t);
            carry = uint32_t(t >> 32);
        }
        if (carry) limb[n++] = carry;
    }

    GPUCC_SF void shift_left(int bits) {
        int words = bits / 32;
        bits %= 32;
        uint32_t carry = bits ? limb[n - 1] >> (32 - bits) : 0;
        for (int i = n - 1; i >= 0; --i) {
            uint32_t low = bits && i ? limb[i - 1] >> (32 - bits) : 0;
            limb[i + words] = (limb[i] << bits) | low;
        }
        for (int i = 0; i < words; ++i) limb[i] = 0;
        n += words;
        if (carry) limb[n++] = carry;
    }

    GPUCC_SF bool subtract_if_ge(const Big& b) {
        if (n < b.n) return false;
        if (n == b.n) {
            int i = n - 1;
            while (i > 0 && limb[i] == b.limb[i]) --i;
            if (limb[i] < b.limb[i]) return false;
        }
        // Propagate the borrow in limb width. Extracting bit 63 of a
        // widened subtraction miscompiles in unoptimized Xe device code.
        uint32_t borrow = 0;
        for (int i = 0; i < n; ++i) {
            uint32_t x = limb[i], y = i < b.n ? b.limb[i] : 0u;
            limb[i] = x - y - borrow;
            borrow = x < y || (x == y && borrow);
        }
        while (n > 1 && !limb[n - 1]) --n;
        return true;
    }
};

GPUCC_SF Scaled decimal_ratio(const char* s, uint32_t end, int exp) {
    Big a(0), b(1);
    for (uint32_t i = 0; i < end; ++i) {
        if (s[i] != '.') a.mul_add(10, s[i] - '0');
    }
    Big& factor = exp < 0 ? b : a;
    int k = exp < 0 ? -exp : exp;
    while (k >= 13) {
        factor.mul_add(1220703125, 0); // 5^13
        k -= 13;
    }
    uint32_t pow5 = 1;
    while (k-- > 0) pow5 *= 5;
    factor.mul_add(pow5, 0);

    int shift = a.top() - b.top();
    if (shift < 0) a.shift_left(-shift);
    if (shift > 0) b.shift_left(shift);
    uint64_t q = 0;
    for (int i = 0; i <= 55; ++i) {
        q = (q << 1) | a.subtract_if_ge(b);
        a.mul_add(2, 0);
    }
    return {q | !a.zero(), exp + shift - 55};
}

} // namespace detail

// Lexer contract: end excludes the f/F or l/L suffix, s includes any 0x
// prefix. d_val always stores binary64, with f/F rounded directly to binary32
// before exact widening. As elsewhere in gpucc, long double uses binary64.
GPUCC_SF uint64_t parse_literal(const char* s, uint32_t end, bool is_hex, bool is_f32) {
    uint64_t sign = 0;
    uint32_t i = 0;
    if (i < end && (s[i] == '-' || s[i] == '+')) {
        if (s[i] == '-') sign = F64::sign;
        ++i;
    }
    if (is_hex) i += 2;
    uint32_t start = i, kept_end = i;
    int64_t exp = 0;
    uint64_t m = 0;
    int digits = 0;
    bool point = false, sticky = false;
    for (; i < end; ++i) {
        char c = s[i];
        if (c == '.') { point = true; continue; }
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (is_hex && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (is_hex && c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else break;
        if (point) exp -= is_hex ? 4 : 1;
        if (!digits && !d) continue;
        if (digits < (is_hex ? 15 : detail::decimal_digits)) {
            if (digits < 18) m = m * (is_hex ? 16 : 10) + d;
            ++digits;
            kept_end = i + 1;
        } else {
            exp += is_hex ? 4 : 1;
            sticky |= d != 0;
        }
    }
    if (!digits) return sign;
    if (i < end && (is_hex ? (s[i] == 'p' || s[i] == 'P') : (s[i] == 'e' || s[i] == 'E'))) {
        ++i;
        bool neg = i < end && s[i] == '-';
        if (i < end && (neg || s[i] == '+')) ++i;
        int64_t e = 0;
        // Larger than any offset a uint32_t-length mantissa can cancel.
        while (i < end && s[i] >= '0' && s[i] <= '9' && e < (int64_t(1) << 35))
            e = e * 10 + (s[i++] - '0');
        exp += neg ? -e : e;
    }

    detail::Scaled a;
    if (is_hex) {
        if (exp > 1023) return sign | F64::inf;
        if (exp < -1134) return sign;
        a = {m, int(exp)};
    } else {
        if (exp + digits - 1 > 308) return sign | F64::inf;
        if (exp + digits - 1 < -324) return sign;
        if (digits <= 18 && exp >= -27 && exp <= 27) {
            // Both operands fit below bit 63, so no multiword division.
            uint64_t pow5 = 1;
            for (int k = int(exp < 0 ? -exp : exp); k > 0; --k) pow5 *= 5;
            a = {m, int(exp)};
            if (exp < 0) a = detail::quotient(a, {pow5, 0});
            if (exp > 0) a = detail::product(a, {pow5, 0});
        } else {
            a = detail::decimal_ratio(s + start, kept_end - start, int(exp));
        }
    }
    a.m |= sticky;
    return sign | (is_f32 ? widen(F32::pack(0, a)) : F64::pack(0, a));
}

} // namespace gpu::softfloat

#undef GPUCC_SF
