#include "../src/gpu_lexer.cuh"
#include <algorithm>
#include <inttypes.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Token {
    TokKind kind;
    uint32_t offset, length, line;
    uint64_t value;
    uint16_t flags;
};

// Build source bytes and expected spans together. Only the lexer sees the
// concatenated input, so no preprocessor can remove comments or alter spacing.
struct Fixture {
    std::string bytes;
    std::vector<TuDesc> tus;
    std::vector<Token> tokens;
    uint32_t start = 0, line = 1;

    void skip(const std::string& s) {
        bytes += s;
        line += std::count(s.begin(), s.end(), '\n');
    }
    void pad_to(size_t offset) {
        if (bytes.size() > offset) throw std::runtime_error("fixture exceeded boundary");
        bytes.resize(offset, ' ');
    }
    void token(TokKind k, const std::string& s, uint64_t value = 0, uint16_t flags = 0) {
        if (k == TK_IDENT) value = fnv1a_hash(s.data(), s.size());
        tokens.push_back({k, uint32_t(bytes.size()), uint32_t(s.size()), line, value, flags});
        skip(s);
    }
    void end_tu() {
        token(TK_EOF, std::string(1, '\0'));
        TuDesc tu{};
        tu.tu_id = tus.size();
        tu.vfs_file_id = 10 + tu.tu_id;
        tu.pp_off = start;
        tu.pp_len = bytes.size() - start;
        tus.push_back(tu);
        start = bytes.size();
        line = 1;
    }
};

Fixture language() {
    Fixture f;
    f.skip("# 45 \"file.c\"\n");
    f.token(TK_HASH, "#");
    f.token(TK_IDENT, "pragma");
    f.skip(" ");
    f.token(TK_IDENT, "pack");
    f.token(TK_LPAREN, "(");
    f.token(TK_INT, "4", 4);
    f.token(TK_RPAREN, ")");
    f.skip("\n");
    f.token(TK_STATIC, "static");
    f.skip("\t");
    f.token(TK_CONST, "__const__");
    f.skip(" ");
    f.token(TK_UNSIGNED, "unsigned");
    f.skip(" /**/ ");
    f.token(TK_LONG, "long");
    f.skip(" ");
    f.token(TK_IDENT, "$number_2");
    f.token(TK_ASSIGN, "=");
    f.token(TK_INT, "0xFEeDUl", 0xfeed, TF_HEX | TF_UNSIGNED | TF_LONG);
    f.token(TK_SEMI, ";");
    f.skip("\n// no newline before the TU separator");
    f.end_tu();
    f.end_tu();
    f.skip(" \t\r\n\v\f");
    f.end_tu();

    f.token(TK_BOOL, "_Bool");
    f.skip(" ");
    f.token(TK_IDENT, "_Boolish");
    f.skip(" ");
    f.token(TK_BUILTIN_POPCOUNTLL, "__builtin_popcountll");
    f.skip(" ");
    f.token(TK_INT, "0777L", 511, TF_LONG);
    f.skip(" ");
    f.token(TK_INT, "0B10101u", 21, TF_UNSIGNED);
    f.skip(" ");
    f.token(TK_INT, "18446744073709551615ULL", UINT64_MAX, TF_UNSIGNED | TF_LLONG);
    f.skip(" ");
    f.token(TK_INT, "0xdeadbeef", 0xdeadbeef, TF_HEX);
    f.token(TK_MINUS, "-");
    f.token(TK_INT, "0");
    f.skip("\n");
    // d_val is always binary64 for floating literals. TF_HEX applies to
    // integer tokens only, and the sign is its own token.
    f.token(TK_FLOAT, ".25f", 0x3fd0000000000000ULL, TF_FLOAT32);
    f.token(TK_PLUS, "+");
    f.token(TK_FLOAT, "0X1.fp+4L", 0x403f000000000000ULL, TF_LDOUBLE);
    f.token(TK_MINUS, "-");
    f.token(TK_FLOAT, "50E-1", 0x4014000000000000ULL);
    f.skip(" ");
    f.token(TK_FLOAT, "0x1p-149F", 0x36a0000000000000ULL, TF_FLOAT32);
    f.skip(" ");
    f.token(TK_FLOAT, "0x1p-1074", 1);
    f.skip("\n");
    f.token(TK_CHAR, R"('\n')", '\n');
    f.token(TK_CHAR, R"('\123')", 0123);
    f.token(TK_CHAR, R"('\x41')", 65);
    f.token(TK_CHAR, R"('\\')", '\\');
    f.token(TK_CHAR, R"('AB')", 0x4142);
    f.token(TK_CHAR, R"(L'A')", 'A', TF_WIDE);
    f.token(TK_STR, R"("/*quoted*/")");
    f.token(TK_STR, R"(L"//wide")", 0, TF_WIDE);
    f.end_tu();

    const struct { TokKind k; const char* text; } ops[] = {
        {TK_LPAREN,"("}, {TK_RPAREN,")"}, {TK_LBRACE,"{"}, {TK_RBRACE,"}"},
        {TK_LBRACK,"["}, {TK_RBRACK,"]"}, {TK_DOT,"."}, {TK_ARROW,"->"},
        {TK_INC,"++"}, {TK_DEC,"--"}, {TK_AMP,"&"}, {TK_STAR,"*"},
        {TK_PLUS,"+"}, {TK_MINUS,"-"}, {TK_TILDE,"~"}, {TK_BANG,"!"},
        {TK_SLASH,"/"}, {TK_PERCENT,"%"}, {TK_SHL,"<<"}, {TK_SHR,">>"},
        {TK_LT,"<"}, {TK_GT,">"}, {TK_LE,"<="}, {TK_GE,">="},
        {TK_EQ,"=="}, {TK_NE,"!="}, {TK_CARET,"^"}, {TK_PIPE,"|"},
        {TK_LAND,"&&"}, {TK_LOR,"||"}, {TK_QUEST,"?"}, {TK_COLON,":"},
        {TK_SEMI,";"}, {TK_ELLIPSIS,"..."}, {TK_ASSIGN,"="}, {TK_MUL_ASSIGN,"*="},
        {TK_DIV_ASSIGN,"/="}, {TK_MOD_ASSIGN,"%="}, {TK_ADD_ASSIGN,"+="},
        {TK_SUB_ASSIGN,"-="}, {TK_SHL_ASSIGN,"<<="}, {TK_SHR_ASSIGN,">>="},
        {TK_AND_ASSIGN,"&="}, {TK_XOR_ASSIGN,"^="}, {TK_OR_ASSIGN,"|="},
        {TK_COMMA,","}, {TK_HASH,"#"}, {TK_HASHHASH,"##"}
    };
    for (auto op : ops) {
        f.token(op.k, op.text);
        f.skip(" ");
    }
    f.token(TK_IDENT, "x");
    f.token(TK_INC, "++");
    f.token(TK_PLUS, "+");
    f.token(TK_IDENT, "y");
    f.end_tu();
    return f;
}

Fixture boundaries() {
    Fixture f;
    // Place a backslash and its escaped quote on opposite sides of a
    // 32-byte chunk. Split both delimiters of a block comment as well.
    f.pad_to(27);
    f.token(TK_STR, R"("abc\" // still quoted")");
    f.pad_to(63);
    f.skip("/* \" ' //\n");
    f.pad_to(127);
    f.skip("*/");
    f.token(TK_IDENT, "after_comment");
    f.pad_to(159);
    f.token(TK_SHL_ASSIGN, "<<=");
    f.pad_to(189);
    f.token(TK_CHAR, R"(L'\'')", '\'', TF_WIDE);
    f.pad_to(220);
    f.token(TK_FLOAT, "1.5e+1", 0x402e000000000000ULL);
    f.pad_to(255);
    f.token(TK_ELLIPSIS, "...");

    // Repeat across the DFA tile and token-emission work-group boundary.
    constexpr uint32_t tile = 4096;
    f.pad_to(tile - 35);
    f.token(TK_STR, "L\"" + std::string(32, 's') + R"(\" /* x */ \\ end")", 0, TF_WIDE);
    f.pad_to(tile * 2 - 1);
    f.skip("/* // skipped \"quotes\"\n");
    f.pad_to(tile * 3 - 1);
    f.skip("*/");
    f.token(TK_INT_KW, "int");
    f.pad_to(tile * 4 - 1);
    f.skip("// */ ignored ' \" \n");
    f.token(TK_RETURN, "return");
    f.pad_to(tile * 5 - 1);
    f.token(TK_IDENT, std::string(137, 'q') + "_tail");
    f.end_tu();

    // Force both direct-output paths: more tokens than the tile buffer can
    // hold, and a single token too long for the packed 16-bit length.
    f.pad_to(tile * 6);
    for (int i = 0; i < 640; ++i) {
        f.token(TK_IDENT, "a");
        f.token(TK_INC, "++");
        f.token(TK_SEMI, ";");
        f.skip("\n");
    }
    f.end_tu();
    f.pad_to(tile * 7);
    f.token(TK_STR, "\"" + std::string(65536, 'x') + "\"");
    f.token(TK_SEMI, ";");
    f.end_tu();
    return f;
}

// The original CUDA lexer deferred f/F rounding to later stages. These
// inputs distinguish direct binary32 rounding from rounding via binary64.
Fixture rounding() {
    Fixture f;
    f.token(TK_FLOAT, "1.00000005960464477539062500000000000001f", 0x3ff0000020000000ULL, TF_FLOAT32);
    f.skip(" ");
    f.token(TK_FLOAT, "0x1.000001000000000001p0F", 0x3ff0000020000000ULL, TF_FLOAT32);
    f.skip(" ");
    f.token(TK_FLOAT, "0x1.000001p0f", 0x3ff0000000000000ULL, TF_FLOAT32);
    f.end_tu();
    return f;
}

template<class T>
T* upload(const T* data, size_t count) {
#ifdef GPUCC_SYCL
    T* dst = gpu::malloc_device<T>(count);
    gpu::memcpy(dst, data, count * sizeof(T));
#else
    T* dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, count * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(dst, data, count * sizeof(T), cudaMemcpyHostToDevice));
#endif
    return dst;
}

template<class T>
std::vector<T> download(const T* src, size_t count) {
    std::vector<T> out(count);
#ifdef GPUCC_SYCL
    gpu::memcpy(out.data(), src, count * sizeof(T));
#else
    CUDA_CHECK(cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
#endif
    return out;
}

void release(void* p) {
    if (!p) return;
#ifdef GPUCC_SYCL
    gpu::free(p);
#else
    CUDA_CHECK(cudaFree(p));
#endif
}

struct DeviceInput {
    TokenStreamSoA ts{};
    TuDesc* tus = nullptr;
    ~DeviceInput() {
        release(tus);
        release(ts.d_src);
        release(ts.d_kind);
        release(ts.d_off);
        release(ts.d_len);
        release(ts.d_flags);
        release(ts.d_val);
        release(ts.d_line);
        release(ts.d_match);
        release(ts.d_depth);
    }
};

void run(const std::string& label, const Fixture& f, bool dump) {
    DeviceInput input;
    auto& ts = input.ts;
    ts.d_src = upload(f.bytes.data(), f.bytes.size());
    ts.src_cap = ts.src_size = f.bytes.size();
    input.tus = upload(f.tus.data(), f.tus.size());
    double dfa_ms = 0, tok_ms = 0;
    run_gpu_data_parallel_lexer(ts, input.tus, f.tus.size(), dfa_ms, tok_ms);
    if (ts.total_tokens != f.tokens.size() || ts.total_tokens > ts.cap_tokens)
        throw std::runtime_error(label + " expected " + std::to_string(f.tokens.size()) +
                                 " tokens, got " + std::to_string(ts.total_tokens));
    auto tus = download(input.tus, f.tus.size());
    auto kinds = download(ts.d_kind, ts.total_tokens);
    auto offsets = download(ts.d_off, ts.total_tokens);
    auto lengths = download(ts.d_len, ts.total_tokens);
    auto flags = download(ts.d_flags, ts.total_tokens);
    auto values = download(ts.d_val, ts.total_tokens);
    std::vector<uint32_t> lines;
    if (ts.d_line) lines = download(ts.d_line, ts.total_tokens);

    // tok_start/tok_count are filled later by the structural indexer.
    uint32_t i = 0;
    for (size_t id = 0; id < tus.size(); ++id) {
        const auto& tu = tus[id];
        const auto& expected = f.tus[id];
        if (tu.tu_id != expected.tu_id || tu.vfs_file_id != expected.vfs_file_id ||
            tu.pp_off != expected.pp_off || tu.pp_len != expected.pp_len || tu.error_code)
            throw std::runtime_error(label + " invalid TU " + std::to_string(expected.tu_id));
        if (dump) printf("%s TU %u %u %u\n", label.c_str(), tu.tu_id, tu.pp_off, tu.pp_len);
        do {
            const auto& t = f.tokens.at(i);
            // The classifier only defines d_val for these four kinds.
            bool valued = t.kind == TK_IDENT || t.kind == TK_INT || t.kind == TK_FLOAT || t.kind == TK_CHAR;
            uint64_t value = valued ? values[i] : 0;
            uint32_t line = ts.d_line ? lines[i] : 0;
            if (kinds[i] != t.kind || offsets[i] != t.offset || lengths[i] != t.length ||
                flags[i] != t.flags || value != t.value || (ts.d_line && line != t.line)) {
                fprintf(stderr, "%s TU %u token %u (kind offset length flags value line)\n"
                        "  expected %u %u %u %u %016" PRIx64 " %u\n"
                        "  actual   %u %u %u %u %016" PRIx64 " %u\n",
                        label.c_str(), tu.tu_id, i, t.kind, t.offset, t.length, t.flags,
                        t.value, ts.d_line ? t.line : 0, kinds[i], offsets[i], lengths[i],
                        flags[i], value, line);
                throw std::runtime_error("token mismatch");
            }
            if (dump) printf("%u %u %u %u %u %016" PRIx64 " %u\n",
                             i, kinds[i], offsets[i], lengths[i], flags[i], value, line);
        } while (kinds[i++] != TK_EOF);
    }
    if (i != ts.total_tokens) throw std::runtime_error(label + " tokens beyond last TU");
}

} // namespace

int main(int argc, char** argv) try {
    bool dump = false, check_rounding = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dump-tokens") dump = true;
        else if (arg == "--check-rounding") check_rounding = true;
        else throw std::runtime_error("unknown option " + arg);
    }
    run("language", language(), dump);
    run("boundaries", boundaries(), dump);
    if (check_rounding) run("rounding", rounding(), dump);
    lex_release_cache();
    if (!dump) puts("lexer tests passed");
    if (fflush(stdout)) throw std::runtime_error("writing lexer output");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_lexer: %s\n", e.what());
    return 1;
}
