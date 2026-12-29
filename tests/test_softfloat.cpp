#include "../src/gpu_softfloat.hpp"
#ifdef GPUCC_SYCL
#include "../src/gpu_runtime.hpp"
#endif
#if defined(__SSE2__) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sf = gpu::softfloat;

template<class To, class From>
static To bits(From x) {
    static_assert(sizeof(To) == sizeof(From));
    To out;
    std::memcpy(&out, &x, sizeof(out));
    return out;
}

struct Pair { uint64_t x, y; };
struct Results { uint64_t v[11]; };

template<class F>
static Results calculate(Pair p) {
    using U = typename F::Bits;
    U x = U(p.x), y = U(p.y);
    uint64_t converted;
    if constexpr (sizeof(U) == 4) converted = sf::widen(x);
    else converted = sf::narrow(x);
    return {{F::add(x, y), F::sub(x, y), F::mul(x, y), F::div(x, y),
             F::neg(x), uint64_t(F::compare(x, y)), converted,
             F::from_i64(int64_t(p.x)), F::from_u64(p.x),
             uint64_t(F::to_i64(x)), F::to_u64(x)}};
}

// Host-only oracle. Build the same test with g++ to exercise GCC's casts,
// arithmetic and literal conversion independently of the SYCL compiler.
template<class T, class U>
static Results reference(Pair p) {
    volatile T x = bits<T>(U(p.x)), y = bits<T>(U(p.y));
    auto encode = [&](T z) -> U {
        // Match GCC static initialization for invalid operations. SSE can
        // instead return a negative NaN, or pick either of two NaN payloads.
        constexpr U quiet = sizeof(T) == 4 ? (1u << 22) : (1ull << 51);
        if (std::isnan(x)) return U(p.x) | quiet;
        if (std::isnan(y)) return U(p.y) | quiet;
        if (std::isnan(z)) return bits<U>(std::numeric_limits<T>::quiet_NaN());
        return bits<U>(z);
    };
    int cmp = x == y ? 0 : x < y ? -1 : x > y ? 1 : 2;
    uint64_t converted;
    if constexpr (sizeof(T) == 4) converted = bits<uint64_t>(double(x));
    else converted = bits<uint32_t>(float(x));
    int64_t i = std::isnan(x) ? 0 : x >= 0x1p63 ? INT64_MAX : x <= -0x1p63 ? INT64_MIN : int64_t(x);
    uint64_t u = std::isnan(x) || x <= 0 ? 0 : x >= 0x1p64 ? UINT64_MAX : uint64_t(x);
    return {{encode(x + y), encode(x - y), encode(x * y), encode(x / y),
             bits<U>(-x), uint64_t(cmp), converted,
             bits<U>(T(int64_t(p.x))), bits<U>(T(p.x)), uint64_t(i), u}};
}

template<class F> class SoftFloatArithmetic;
class SoftFloatLiterals;

template<class F, class T>
static void test_arithmetic() {
    using U = typename F::Bits;
    const U one = bits<U>(T(1)), tiny = F::hidden, inf = F::inf;
    const U edge[] = {0, 1, 2, 3, tiny / 2, tiny - 1, tiny, tiny + 1,
                      bits<U>(std::numeric_limits<T>::epsilon() / 2),
                      one - 1, one, one + 1, one + 2, bits<U>(T(2)), bits<U>(T(3)),
                      inf - 1, inf, inf + 1, F::nan + 17};
    std::vector<Pair> inputs;
    for (U x : edge) for (U y : edge)
        for (U sx : {U(0), F::sign}) for (U sy : {U(0), F::sign})
            inputs.push_back({x | sx, y | sy});
    for (int shift : {24, 53, 63}) {
        uint64_t base = uint64_t(1) << shift;
        for (int d : {-3, -1, 0, 1, 3}) inputs.push_back({base + d, one});
    }
    inputs.push_back({UINT64_MAX, one});
    std::mt19937_64 rng(39201);
    for (int i = 0; i < 65536; ++i) {
        uint64_t x = rng(), y = rng();
        // Bias some pairs towards cancellation, ties and gradual underflow.
        if (i % 8 == 0) y = (x ^ F::sign) + (i % 7) - 3;
        if (i % 8 == 1) x &= tiny * 2 - 1;
        inputs.push_back({x, y});
    }
    std::vector<Results> output(inputs.size());
#ifdef GPUCC_SYCL
    auto& q = gpu::queue();
    gpu::DeviceBuffer<Pair> in;
    gpu::DeviceBuffer<Results> out;
    auto* a = in.ensure(inputs.size());
    auto* b = out.ensure(inputs.size());
    q.copy(inputs.data(), a, inputs.size());
    q.parallel_for<SoftFloatArithmetic<F>>(sycl::range<1>(inputs.size()), [=](sycl::id<1> i) {
        b[i] = calculate<F>(a[i]);
    });
    gpu::wait(q.copy(b, output.data(), output.size()));
#else
    for (size_t i = 0; i < inputs.size(); ++i) output[i] = calculate<F>(inputs[i]);
#endif
    const char* names[] = {"add", "sub", "mul", "div", "neg", "compare", "convert",
                           "from_i64", "from_u64", "to_i64", "to_u64"};
    for (size_t i = 0; i < inputs.size(); ++i) {
        Results expected = reference<T, U>(inputs[i]);
        for (int k = 0; k < 11; ++k) {
            if (output[i].v[k] != expected.v[k]) {
                std::fprintf(stderr, "binary%zu %s(%016lx, %016lx): got %016lx, expected %016lx\n",
                             8 * sizeof(U), names[k], inputs[i].x, inputs[i].y,
                             output[i].v[k], expected.v[k]);
                throw std::runtime_error("arithmetic mismatch");
            }
        }
    }
    std::printf("binary%zu: %zu operand pairs passed\n", 8 * sizeof(U), inputs.size());
}

struct Literal { uint32_t offset, length; bool hex, single; };

// Exact decimal expansion of n * 2^-1075, including the rounding boundary
// between the largest binary64 subnormal and the smallest normal.
static std::string midpoint(uint64_t n) {
    std::string s = std::to_string(n);
    for (int i = 0; i < 1075; ++i) {
        int carry = 0;
        for (int j = int(s.size()) - 1; j >= 0; --j) {
            int v = (s[j] - '0') * 5 + carry;
            s[j] = char('0' + v % 10);
            carry = v / 10;
        }
        if (carry) s.insert(s.begin(), char('0' + carry));
    }
    return "0." + std::string(1075 - s.size(), '0') + s;
}

static void test_literals() {
    std::string text;
    std::vector<Literal> inputs;
    std::vector<uint64_t> expected;
    auto add = [&](const std::string& token, bool single, double value) {
        bool hex = token.find_first_of("xX") != std::string::npos;
        inputs.push_back({uint32_t(text.size()), uint32_t(token.size()), hex, single});
        text += token;
        expected.push_back(bits<uint64_t>(value));
    };
    // Use the compiler's own literal parser. The suffix is removed at the
    // same point as in the lexer. The first two cases detect double rounding.
#define LITERAL(x) add(std::string(#x, sizeof(#x) - 1 - (sizeof(x) == 4)), sizeof(x) == 4, x)
    LITERAL(1.00000005960464477539062500000000000001f);
    LITERAL(0x1.000001000000000001p0F);
    LITERAL(1.000000059604644775390625f);
    LITERAL(0x1.000003p0f);
    LITERAL(0x1.00000000000008p+0);
    LITERAL(0x1.00000000000018p+0);
    LITERAL(0x1.fffffffffffffp1023);
    LITERAL(-0x1p-1074);
    LITERAL(0x1p-149f);
    LITERAL(-0.0);
    LITERAL(1.23456789012345678901234567890123456789);
#undef LITERAL
    auto both = [&](const std::string& s) {
        add(s, true, std::strtof(s.c_str(), nullptr));
        add(s, false, std::strtod(s.c_str(), nullptr));
    };
    for (auto s : {".5", "-.0", "+1.", "3.40282356779733661637539395458142568448e38",
                   "1.7976931348623157e308", "1.7976931348623159e308", "2.2250738585072011e-308",
                   "2.4703282292062327e-324", "2.4703282292062328e-324", "1e-325",
                   "1e9999999999999999", "-1e-999999999999999", "-0x0p999999999999999",
                   "0x1p-1075", "-0x1.0000000000000001p-1075", "0x1.fffffep127",
                   "0X1.FFFFFFP+127", "0x1p-150", "0x1.8p-149", "0x1.fffffffffffff8p1023",
                   "-0x1p-999999999999", "0x1p999999999999"}) both(s);
    for (uint64_t n : {1ull, (1ull << 53) - 1, (1ull << 54) - 1}) {
        std::string tie = midpoint(n);
        both(tie);
        both(tie + std::string(1200, '0') + "1");
        --tie.back();
        both(tie + std::string(1200, '9'));
    }
    both("1" + std::string(1800, '0') + "e-1800");
    both("0." + std::string(1800, '0') + "1e1801");
    both("0x1" + std::string(1800, '0') + "p-7200");
    std::mt19937 rng(781);
    for (int i = 0; i < 4096; ++i) {
        bool hex = i % 3 == 0;
        std::string s = i % 2 ? "-" : "";
        if (hex) s += "0x";
        int digits = 1 + rng() % (i % 11 == 0 ? 1200 : i % 2 ? 18 : 75);
        int point = rng() % (digits + 1);
        for (int j = 0; j < digits; ++j) {
            if (j == point) s += '.';
            s += "0123456789abcdef"[rng() % (hex ? 16 : 10)];
        }
        s += hex ? 'p' : 'e';
        int exp = i % 5 == 0 ? int(rng() % 55) - 27 : int(rng() % 660) - 335;
        s += std::to_string((exp - point) * (hex ? 4 : 1));
        both(s);
    }
    std::vector<uint64_t> output(inputs.size());
#ifdef GPUCC_SYCL
    auto& q = gpu::queue();
    gpu::DeviceBuffer<char> source;
    gpu::DeviceBuffer<Literal> in;
    gpu::DeviceBuffer<uint64_t> out;
    auto* s = source.ensure(text.size());
    auto* a = in.ensure(inputs.size());
    auto* b = out.ensure(inputs.size());
    q.copy(text.data(), s, text.size());
    q.copy(inputs.data(), a, inputs.size());
    q.parallel_for<SoftFloatLiterals>(sycl::range<1>(inputs.size()), [=](sycl::id<1> i) {
        Literal l = a[i];
        b[i] = sf::parse_literal(s + l.offset, l.length, l.hex, l.single);
    });
    gpu::wait(q.copy(b, output.data(), output.size()));
#else
    for (size_t i = 0; i < inputs.size(); ++i) {
        Literal l = inputs[i];
        output[i] = sf::parse_literal(text.data() + l.offset, l.length, l.hex, l.single);
    }
#endif
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (output[i] != expected[i]) {
            Literal l = inputs[i];
            std::fprintf(stderr, "%.*s%s: got %016lx, expected %016lx\n", int(l.length),
                         text.data() + l.offset, l.single ? "f" : "", output[i], expected[i]);
            throw std::runtime_error("literal mismatch");
        }
    }
    std::printf("%zu literal conversions passed\n", inputs.size());
}

int main() try {
#if defined(__SSE2__) && !defined(__SYCL_DEVICE_ONLY__)
    // icpx starts with both modes on and preserves them across fesetenv.
    // The host oracle needs gradual underflow, including for input operands.
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
#endif
    test_arithmetic<sf::F32, float>();
    test_arithmetic<sf::F64, double>();
    test_literals();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Softfloat failure: %s\n", e.what());
    return 1;
}
