#include "sycl_d.hpp"
#include "host_vfs.hpp"
#include <algorithm>
#include <stdexcept>

namespace {

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
std::vector<T> read_device(const T* p, size_t count) {
    std::vector<T> result(count);
    gpu::memcpy(result.data(), p, gpu::checked_bytes<T>(count));
    return result;
}

struct Project {
    std::string root;
    GpuVfs vfs{};
    GpuPchContext pch{};
    TokenStreamSoA ts{};
    gpu::DeviceBuffer<TuDesc> tus;
    gpu::DeviceBuffer<int8_t> ids;
    gpu::d::Batch batch;
    std::vector<char> source, header;
    std::vector<TuEnv> envs;
    std::vector<uint32_t> counts;

    Project() {
        char dir[] = "/tmp/gpucc-decl-XXXXXX";
        check(mkdtemp(dir) != nullptr, "creating test project");
        root = dir;
    }
    ~Project() {
        gpu_frontend_release_cache();
        if (pch.num_pchs) gpu_release_multi_pch(pch);
        gpu_release_stream(ts);
        HostVfsBuilder::free_gpu(vfs);
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::string write(const std::string& name, const std::string& contents) {
        const std::string path = root + "/" + name;
        std::ofstream out(path);
        out << contents;
        out.close();
        check(out.good(), "writing " + name);
        return path;
    }
    void declare(const std::vector<std::string>& paths, bool use_pch = false, uint32_t flags = CF_NONE) {
        HostVfsBuilder builder;
        MultiPchPlan plan;
        auto files = builder.build_and_upload(paths, {}, root, {}, vfs, {}, true, flags,
                                              false, &plan, use_pch ? 2 : 0);
        check(files.size() == paths.size(), "missing VFS input");
        const uint32_t n = files.size();
        std::vector<TuDesc> desc(n);
        for (uint32_t t = 0; t < n; ++t) {
            desc[t].tu_id = t;
            desc[t].vfs_file_id = files[t];
        }
        gpu::memcpy(tus.ensure(n), desc.data(), gpu::checked_bytes<TuDesc>(n));
        if (use_pch) {
            check(plan.synth_fids.size() == 2 && plan.tu_pch_id.size() == n, "expected two PCHs");
            check(plan.tu_pch_id[0] != plan.tu_pch_id[1], "unrelated PCHs were merged");
            for (uint32_t t = 0; t < n; ++t)
                check(plan.tu_pch_id[t] >= 0 && plan.tu_pch_id[t] == plan.tu_pch_id[t % 2],
                      "wrong PCH group for TU " + std::to_string(t));
            double ms = 0;
            gpu_build_multi_pch(vfs, plan.synth_fids, flags, pch, ms);
            check(pch.num_pchs == 2 && pch.pch_ts.total_tokens, "missing PCH declarations");
            gpu::memcpy(ids.ensure(n), plan.tu_pch_id.data(), n);
            header = read_device(pch.pch_ts.d_src, pch.pch_ts.src_size);
        }
        CompileProfile prof{};
        gpu_run_frontend(vfs, tus.data(), n, ts, prof, ids.data());
        batch.declare(ts, tus.data(), n, flags, use_pch ? &pch : nullptr, ids.data());
        source = read_device(ts.d_src, ts.src_size);
        envs = read_device(batch.envs.data(), n);
        counts = read_device(batch.counts.data(), n);
        desc = read_device(tus.data(), n);
        for (uint32_t t = 0; t < n; ++t) {
            check(!desc[t].error_code && desc[t].func_count == counts[t] && counts[t] <= batch.job_cap,
                  "bad declaration count in TU " + std::to_string(t));
        }
    }
    std::string name(uint32_t off, uint32_t len) const {
        const auto& bytes = off & 0x40000000u ? header : source;
        check(!(off & 0x80000000u), "unexpected synthetic name");
        off &= 0x3fffffffu;
        check(size_t(off) + len <= bytes.size(), "name outside source range");
        return std::string(bytes.data() + off, len);
    }
};

struct Symbols {
    const Project& project;
    std::vector<SymRec> symbols;
    std::vector<TypeRec> types;
    std::vector<FieldRec> fields;
    std::vector<uint8_t> data;

    Symbols(const Project& p, uint32_t tu) : project(p) {
        const auto& e = p.envs.at(tu);
        symbols = read_device(e.syms, e.num_syms);
        types = read_device(e.types, e.num_types);
        fields = read_device(e.fields, e.num_fields);
        data = read_device(e.data, e.data_size);
    }
    const SymRec& find(const std::string& name, SymKind kind = SYM_VAR) const {
        for (const auto& sym : symbols)
            if (sym.kind == kind && project.name(sym.name_off, sym.name_len) == name) return sym;
        throw std::runtime_error("missing symbol " + name);
    }
    void bits(const std::string& name, uint32_t offset, uint32_t width, uint64_t expected) const {
        const auto& sym = find(name);
        const auto& type = types.at(sym.type_id);
        check(sym.section == SEC_DATA && sym.is_defined && sym.val >= 0 && type.align &&
              sym.val % type.align == 0 && size_t(sym.val) + type.size <= data.size() &&
              size_t(offset) + width <= type.size && width <= 8, "bad data layout for " + name);
        uint64_t actual = 0;
        std::memcpy(&actual, data.data() + sym.val + offset, width);
        check(actual == expected, name + " at byte " + std::to_string(offset) + " expected " +
              std::to_string(expected) + ", got " + std::to_string(actual));
    }
    void job(const FuncJob& job, uint32_t tu, const std::string& name, bool in_pch = false) const {
        const auto& sym = symbols.at(job.sym_id);
        check(job.tu_id == tu && sym.kind == SYM_FUNC && sym.is_defined && sym.section == SEC_TEXT &&
              project.name(sym.name_off, sym.name_len) == name && job.type_id == sym.type_id &&
              types.at(job.type_id).kind == TY_FUNC && !job.error_code, "bad function job " + name);
        const auto& ts = in_pch ? project.pch.pch_ts : project.ts;
        check(bool(job.func_flags & 256u) == in_pch && job.body_start < job.body_end &&
              job.body_end < ts.total_tokens && job.body_end - job.body_start + 1 == job.tok_len,
              "bad function span " + name);
    }
};

void check_literal_arrays(const Symbols& a, const Symbols& b) {
    auto prefix = [](const Symbols& s, const std::string& name, uint32_t base,
                     uint32_t width, uint32_t count) {
        const auto& type = s.types.at(s.find(name).type_id);
        check(type.kind == TY_ARRAY && type.is_complete && type.base == base &&
              type.array_len == count && type.size == width * count, "array layout for " + name);
        for (uint32_t i = 0; i < 513; ++i) {
            uint32_t value = base == TID_BOOL ? i != 0 : base == TID_U8 ? uint8_t(i) : i;
            s.bits(name, i * width, width, value);
        }
    };
    prefix(a, "bytes", TID_U8, 1, 515);
    a.bits("bytes", 513, 1, '\n');
    a.bits("bytes", 514, 1, 'Z');
    prefix(a, "halves", TID_U16, 2, 521);
    a.bits("halves", 513 * 2, 2, 0xabcd);
    for (uint32_t i = 514; i < 521; ++i) a.bits("halves", i * 2, 2, 0);
    prefix(a, "expr", TID_U32, 4, 515);
    a.bits("expr", 513 * 4, 4, 85);
    a.bits("expr", 514 * 4, 4, 19);

    prefix(b, "truths", TID_BOOL, 1, 516);
    b.bits("truths", 513, 1, 0);
    b.bits("truths", 514, 1, 1);
    b.bits("truths", 515, 1, 1);
    prefix(b, "words", TID_U32, 4, 515);
    b.bits("words", 513 * 4, 4, 0xfedcba98u);
    b.bits("words", 514 * 4, 4, 256);
    prefix(b, "wide", TID_U64, 8, 514);
    b.bits("wide", 513 * 8, 8, 0xfedcba9876543210ULL);
    b.bits("extent", 0, 4, 514 * 8);
    check(b.find("wide").is_referenced, "missing reference to completed array");
    prefix(b, "sparse", TID_U32, 4, 518);
    for (uint32_t i = 513; i < 516; ++i) b.bits("sparse", i * 4, 4, 0);
    b.bits("sparse", 516 * 4, 4, 300);
    b.bits("sparse", 517 * 4, 4, 77);
}

std::string table_initializers() {
    std::string rows, pairs, negatives;
    for (unsigned i = 0; i < 32; ++i) {
        rows += "{" + std::to_string(i) + ",0xff00,'Z',},";
        pairs += "{{" + std::to_string(256 + i) + ",},{" + std::to_string(i % 2 * 256) + "}},";
        negatives += "-1u,-1,";
    }
    // A short row, a union designator or an expression forces late fallback.
    return "typedef struct { union { unsigned short code; unsigned bits; } key;\n"
           "                 union { _Bool set; unsigned long long raw; } value; } Entry;\n"
           "unsigned short matrix[][3] = {" + rows + "};\n"
           "unsigned short ragged[][3] = {" + rows + "{42}};\n"
           "Entry pairs[] = {" + pairs + "};\n"
           "Entry designated[] = {" + pairs + "{{9},{.raw=0x1122334455667788ULL}}};\n"
           "unsigned long long negatives[] = {" + negatives + "};\n"
           "unsigned long long calculated[] = {" + negatives + "-2 + 7};\n";
}

void check_tables(const Symbols& s) {
    auto layout = [&](const std::string& name, uint32_t count, uint32_t stride) {
        const auto& type = s.types.at(s.find(name).type_id);
        check(type.kind == TY_ARRAY && type.is_complete && type.array_len == count &&
              type.size == uint64_t(count) * stride, "table layout for " + name);
    };
    layout("matrix", 32, 6);
    layout("ragged", 33, 6);
    layout("pairs", 32, 16);
    layout("designated", 33, 16);
    layout("negatives", 64, 8);
    layout("calculated", 65, 8);
    for (uint32_t i = 0; i < 32; ++i) {
        for (auto name : {"matrix", "ragged"}) {
            s.bits(name, 6 * i, 2, i);
            s.bits(name, 6 * i + 2, 2, 0xff00);
            s.bits(name, 6 * i + 4, 2, 'Z');
        }
        for (auto name : {"pairs", "designated"}) {
            s.bits(name, 16 * i, 2, 256 + i);
            s.bits(name, 16 * i + 8, 8, i % 2);
        }
        for (auto name : {"negatives", "calculated"}) {
            s.bits(name, 16 * i, 8, UINT32_MAX);
            s.bits(name, 16 * i + 8, 8, UINT64_MAX);
        }
    }
    s.bits("ragged", 32 * 6, 2, 42);
    s.bits("ragged", 32 * 6 + 2, 4, 0);
    s.bits("designated", 32 * 16, 2, 9);
    s.bits("designated", 32 * 16 + 8, 8, 0x1122334455667788ULL);
    s.bits("calculated", 64 * 8, 8, 5);
}

// The same declaration resolves Pair locally in each TU or through a cloned PCH.
constexpr char pair_prototype[] = "static Pair *choose_pair(Pair item, Pair *);\n";

void check_pair_prototype(const Symbols& s, uint32_t tu, uint32_t expected) {
    const auto& env = s.project.envs.at(tu);
    const auto params = read_device(env.params, env.num_params);
    const auto& fn = s.types.at(s.find("choose_pair", SYM_FUNC).type_id);
    const auto& ret = s.types.at(fn.base);
    check(fn.kind == TY_FUNC && fn.members_count == 2 && ret.kind == TY_PTR && ret.base == expected,
          "Pair prototype in TU " + std::to_string(tu));
    const auto& item = params.at(fn.members_start);
    const auto& other = params.at(fn.members_start + 1);
    check(item.type_id == expected && !(item.name_off & 0x40000000u) &&
          s.project.name(item.name_off, item.name_len) == "item" &&
          other.type_id == fn.base && !other.name_len && !other.name_hash && !other.name_off,
          "Pair parameters in TU " + std::to_string(tu));
}

void test_small() {
    Project p;
    // Force late fallback for expressions and designators after the same long literal prefix.
    std::string values;
    for (unsigned i = 0; i < 513; ++i) values += std::to_string(i) + ",";
    const auto source = p.write("main.c", R"(
typedef struct Record { char tag; int code; short delta; } Record;
struct Grid { char marker; Record cells[2][3]; unsigned short end; } grid;
enum { SCALE = (3 << 2) + 5 };
Record record = {7, 0x11223344, -2};
int result = SCALE * 3 - 5 / 2;
unsigned wrapped = (0xffffffffu + 1u) | 0x1234u;
int reserved[4];
float exact = 1.00000005960464477539062500000000000001f;
double mixed = 1 / 2 + 0.25;
_Bool truth = -0.25;
float values[3] = {-0.0f, 0x1p-149f, (16777216.f + 1.f) - 16777216.f};
int inferred[] = { [2] = 30, [0] = 10, [1] = 20, [3] = 40 };
unsigned char letters[] = {'A', '\n', '\x42', '\103', 'Z',};
_Bool flags[] = {'\0', 'x'};
Record chars = {'Q', '\t', 'R'};
int codes[] = {'a', -'B', [3] = 'C' + 2, 'Z'};
static inline int unused(void) { return 13; }
static inline int leaf(int x) { return x + result; }
int entry(int x) { return leaf(x); }
unsigned char bytes[] = {)" + values + "'\\n','Z',};\n"
        "unsigned short halves[521] = {" + values + "0xabcd};\n"
        "unsigned expr[] = {" + values + "SCALE * 5,19};\n"
        "typedef unsigned short Pair;\n" + pair_prototype);
    std::string chain = "static inline int f0(void) { return 5; }\n";
    for (int i = 1; i < 40; ++i)
        chain += "static inline int f" + std::to_string(i) + "(void) { return f" +
                 std::to_string(i - 1) + "(); }\n";
    chain += "int root(void) { return f39(); }\n";
    chain += "_Bool truths[] = {" + values + "'\\0','x',L'\\x100'};\n"
             "unsigned words[] = {" + values + "0xfedcba98u,L'\\x100'};\n"
             "unsigned long long wide[] = {" + values + "0xfedcba9876543210ULL,};\n"
             "unsigned extent = sizeof(wide);\n"
             "unsigned sparse[] = {" + values + "[516]=300,77};\n";
    chain += table_initializers();
    chain += "typedef double Pair;\n";
    chain += pair_prototype;
    p.declare({source, p.write("chain.c", chain)});

    Symbols a(p, 0), b(p, 1);
    check_pair_prototype(a, 0, TID_U16);
    check_pair_prototype(b, 1, TID_F64);
    check_literal_arrays(a, b);
    check_tables(b);
    const auto& grid = a.types.at(a.find("grid").type_id);
    check(grid.kind == TY_STRUCT && grid.size == 80 && grid.align == 4 && grid.members_count == 3,
          "struct containing a multidimensional array");
    const auto& cells = a.fields.at(grid.members_start + 1);
    const auto& matrix = a.types.at(cells.type_id);
    const auto& row = a.types.at(matrix.base);
    check(cells.offset == 4 && matrix.kind == TY_ARRAY && matrix.size == 72 && matrix.array_len == 2 &&
          row.kind == TY_ARRAY && row.size == 36 && row.array_len == 3 &&
          row.base == a.find("record").type_id && a.fields.at(grid.members_start + 2).offset == 76,
          "nested array field stride and following field offset");
    const auto& rec = a.find("record");
    const auto& type = a.types.at(rec.type_id);
    check(type.kind == TY_STRUCT && type.size == 12 && type.align == 4 && type.members_count == 3 &&
          a.find("Record", SYM_TYPEDEF).type_id == rec.type_id, "Record layout");
    const char* names[] = {"tag", "code", "delta"};
    for (uint32_t i = 0; i < 3; ++i) {
        const auto& field = a.fields.at(type.members_start + i);
        check(p.name(field.name_off, field.name_len) == names[i] && field.offset == 4 * i,
              "Record field " + std::string(names[i]));
    }
    a.bits("record", 0, 1, 7);
    a.bits("record", 4, 4, 0x11223344);
    a.bits("record", 8, 2, 0xfffe);
    check(a.find("SCALE", SYM_ENUMVAL).val == 17, "enum constant");
    a.bits("result", 0, 4, 49);
    check(a.types.at(a.find("inferred").type_id).array_len == 4, "inferred array length");
    for (unsigned i = 0; i < 4; ++i) a.bits("inferred", i * 4, 4, (i + 1) * 10);
    const unsigned char letters[] = {'A', '\n', 'B', 'C', 'Z'};
    check(a.types.at(a.find("letters").type_id).array_len == sizeof(letters), "character array length");
    for (unsigned i = 0; i < sizeof(letters); ++i) a.bits("letters", i, 1, letters[i]);
    a.bits("flags", 0, 1, 0);
    a.bits("flags", 1, 1, 1);
    a.bits("chars", 0, 1, 'Q');
    a.bits("chars", 4, 4, '\t');
    a.bits("chars", 8, 2, 'R');
    const int codes[] = {'a', -'B', 0, 'E', 'Z'};
    check(a.types.at(a.find("codes").type_id).array_len == 5, "designated character array length");
    for (unsigned i = 0; i < 5; ++i) a.bits("codes", 4 * i, 4, uint32_t(codes[i]));
    a.bits("wrapped", 0, 4, 0x1234);
    a.bits("exact", 0, 4, 0x3f800001);
    a.bits("mixed", 0, 8, 0x3fd0000000000000ULL);
    a.bits("truth", 0, 1, 1);
    a.bits("values", 0, 4, 0x80000000);
    a.bits("values", 4, 4, 1);
    a.bits("values", 8, 4, 0);
    const auto& bss = a.find("reserved");
    check(bss.section == SEC_BSS && a.types.at(bss.type_id).size == 16 && p.envs[0].bss_size >= 16,
          "uninitialized array layout");

    check(p.counts[0] == 3 && p.counts[1] == 41, "raw function counts");
    auto raw = read_device(p.batch.raw.data(), 3);
    a.job(raw[0], 0, "unused");
    a.job(raw[1], 0, "leaf");
    a.job(raw[2], 0, "entry");
    check(raw[0].func_flags & 1u, "unused function must be a pruning candidate");
    uint32_t count = p.batch.select(p.ts, p.tus.data(), 2);
    check(count == 43, "expected 43 live functions including the end of the chain");
    auto jobs = read_device(p.batch.jobs.data(), count);
    a.job(jobs[0], 0, "leaf");
    a.job(jobs[1], 0, "entry");
    for (int i = 0; i < 40; ++i) b.job(jobs[2 + i], 1, "f" + std::to_string(i));
    b.job(jobs[42], 1, "root");
    const auto desc = read_device(p.tus.data(), 2);
    check(desc[0].func_start == 0 && desc[0].func_count == 2 &&
          desc[1].func_start == 2 && desc[1].func_count == 41, "live function ranges");
}

void test_signatures(uint32_t flags) {
    Project p;
    // Exercise the same literal plan with signed and unsigned plain char.
    std::string chars;
    for (unsigned i = 0; i < 64; ++i) chars += "'\\xff',";
    const auto source = p.write("signatures.c", R"(
typedef char Row[4];
typedef int Handler(char);
extern char *probe(char, Row, Handler);
extern Row *transfer(Row ***dest, Row **, Row ***, Handler cb, Row items, Handler *);
__typeof__(transfer(0, 0, 0, 0, 0, 0)) returned;
extern Row *transfer(Row ***dest, Row **, Row ***, Handler *cb, char *items, Handler *);
extern unsigned long long int ***widths(signed char a, unsigned char b, signed short int c,
                                        unsigned short d, signed e, unsigned int f,
                                        long long int g, unsigned long *const **h);
extern short deeper(signed long count, unsigned ****ptr);
extern long int reordered(short unsigned int n);
static inline char **dispatch(char tag, Row line, Handler handler, long double total,
                              int key, float ratio, _Bool ok, void *ctx, ...) { return 0; }
extern int nine(int a, int b, int c, int d, int e, int f, int g, int h, char last);
extern int grouped(char **p, int (*callback)(char code));
extern char optional(char tag) __attribute__((weak));
long long octets[] = {)" + chars + "};\n");
    p.declare({source}, false, flags);
    Symbols s(p, 0);
    for (unsigned i = 0; i < 64; ++i)
        s.bits("octets", i * 8, 8, flags & CF_UNSIGNED_CHAR ? 255 : UINT64_MAX);
    auto params = read_device(p.envs[0].params, p.envs[0].num_params);
    auto function = [&](const std::string& name, uint32_t count, bool variadic = false) -> const TypeRec& {
        const auto& type = s.types.at(s.find(name, SYM_FUNC).type_id);
        check(type.kind == TY_FUNC && type.members_count == count && type.is_variadic == variadic,
              "function signature " + name);
        return type;
    };
    auto param = [&](const TypeRec& fn, uint32_t i, const std::string& name) {
        const auto& arg = params.at(fn.members_start + i);
        check(i < fn.members_count && p.name(arg.name_off, arg.name_len) == name &&
              (name.empty() ? !arg.name_hash && !arg.name_off :
                              arg.name_hash == fnv1a_hash(name.data(), name.size())),
              "parameter " + std::to_string(i) + " expected '" + name + "'");
        return arg.type_id;
    };
    auto pointee = [&](uint32_t id, unsigned depth = 1) {
        for (unsigned i = 0; i < depth; ++i) {
            const auto& ptr = s.types.at(id);
            check(ptr.kind == TY_PTR, "expected pointer type");
            id = ptr.base;
        }
        return id;
    };

    uint32_t ch = flags & CF_UNSIGNED_CHAR ? TID_U8 : TID_I8;
    const auto& probe = function("probe", 3);
    check(s.find("probe", SYM_FUNC).linkage == LINK_EXTERN && !s.find("probe", SYM_FUNC).is_defined &&
          pointee(probe.base) == ch && param(probe, 0, "") == ch && param(probe, 1, "") == probe.base &&
          pointee(param(probe, 2, "")) == s.find("Handler", SYM_TYPEDEF).type_id, "prototype parameter decay");
    const auto& transfer = function("transfer", 6);
    check(s.find("returned").type_id == transfer.base &&
          pointee(transfer.base) == s.find("Row", SYM_TYPEDEF).type_id, "immediate typeof call result");
    const auto dest = param(transfer, 0, "dest");
    check(dest == param(transfer, 2, "") && pointee(dest) == param(transfer, 1, "") &&
          pointee(dest, 2) == transfer.base, "shared pointer layers for array typedef");
    check(param(transfer, 3, "cb") == param(transfer, 5, "") &&
          param(transfer, 3, "cb") == param(probe, 2, "") &&
          param(transfer, 4, "items") == probe.base, "compatible typedef redeclaration");
    const auto& widths = function("widths", 8);
    check(pointee(widths.base, 3) == TID_U64 && param(widths, 0, "a") == TID_I8 &&
          param(widths, 1, "b") == TID_U8 && param(widths, 2, "c") == TID_I16 &&
          param(widths, 3, "d") == TID_U16 && param(widths, 4, "e") == TID_I32 &&
          param(widths, 5, "f") == TID_U32 && param(widths, 6, "g") == TID_I64 &&
          pointee(param(widths, 7, "h"), 3) == TID_U64, "integer widths and triple pointers");
    const auto& fn = function("dispatch", 8, true);
    check(pointee(fn.base) == probe.base && param(fn, 0, "tag") == ch && param(fn, 1, "line") == probe.base &&
          param(fn, 2, "handler") == param(probe, 2, "") && param(fn, 3, "total") == TID_F80 &&
          param(fn, 4, "key") == TID_I32 && param(fn, 5, "ratio") == TID_F32 &&
          param(fn, 6, "ok") == TID_BOOL && param(fn, 7, "ctx") == TID_VOIDPTR, "variadic signature");
    check(p.counts[0] == 1 && s.find("dispatch", SYM_FUNC).linkage == LINK_STATIC, "static definition");
    const auto job = read_device(p.batch.raw.data(), 1).front();
    s.job(job, 0, "dispatch");
    check(job.func_flags == (1u | 128u), "static inline job flags");

    // Each header only becomes ineligible after a valid prefix. A rejected
    // signature must leave all its parameters for the general parser.
    const auto& deeper = function("deeper", 2);
    check(deeper.base == TID_I16 && param(deeper, 0, "count") == TID_I64 &&
          pointee(param(deeper, 1, "ptr"), 4) == TID_U32, "fourth pointer level");
    const auto& reordered = function("reordered", 1);
    check(reordered.base == TID_I64 && param(reordered, 0, "n") == TID_U16, "reordered specifiers");
    const auto& nine = function("nine", 9);
    check(nine.base == TID_I32 && param(nine, 7, "h") == TID_I32 && param(nine, 8, "last") == ch,
          "ninth parameter");
    const auto& grouped = function("grouped", 2);
    const auto& callback = s.types.at(pointee(param(grouped, 1, "callback")));
    check(param(grouped, 0, "p") == fn.base && callback.kind == TY_FUNC && callback.base == TID_I32 &&
          callback.members_count == 1 && param(callback, 0, "code") == ch, "grouped callback");
    const auto& weak = function("optional", 1);
    check(s.find("optional", SYM_FUNC).is_weak && weak.base == ch && param(weak, 0, "tag") == ch,
          "trailing weak attribute");
    check(params.size() == 48, "unexpected speculative parameter allocations");
}

std::string int_fields(unsigned count) {
    std::string fields;
    for (unsigned i = 0; i < count; ++i) fields += "int value" + std::to_string(i) + ";\n";
    return fields;
}

void expect_decl_error(const std::string& code, const std::string& diagnostic) {
    Project p;
    auto source = p.write("overflow.c", code + "\n");
    try {
        p.declare({source});
    } catch (const std::runtime_error& e) {
        check(std::string(e.what()).find(diagnostic) != std::string::npos,
              "expected " + diagnostic + ", got " + e.what());
        return;
    }
    throw std::runtime_error("missing diagnostic for " + code.substr(0, 64));
}

void test_declaration_limits() {
    const char* overflow = "array length or byte size exceeds 32-bit storage";
    expect_decl_error("unsigned char a[4294967360ULL] = {1};", overflow);
    expect_decl_error("unsigned a[1073741825] = {1, 2, 3};", overflow);
    expect_decl_error("struct Huge {\n" + int_fields(2049) + "} huge;", "struct field scratch exhausted");
}

void check_nested_fields(const Project& p, uint32_t tu) {
    Symbols s(p, tu);
    const auto params = read_device(p.envs[tu].params, p.envs[tu].num_params);
    const auto& outer = s.types.at(s.find("callbacks").type_id);
    check(outer.kind == TY_STRUCT && outer.is_complete && outer.members_count == 271 &&
          outer.align == 8 && outer.size == 2680, "callback table layout");
    for (uint32_t i = 0; i < 270; ++i) {
        const auto& field = s.fields.at(outer.members_start + i);
        const auto name = "fn" + std::to_string(i);
        const auto& ptr = s.types.at(field.type_id);
        check(p.name(field.name_off, field.name_len) == name && field.offset == i * 8 &&
              ptr.kind == TY_PTR && ptr.size == 8, "callback field " + name);
        const auto& fn = s.types.at(ptr.base);
        check(fn.kind == TY_FUNC && fn.base == TID_I32 && !fn.is_variadic && fn.members_count == 1 &&
              params.at(fn.members_start).type_id == TID_I32, "callback signature " + name);
    }
    const auto& tail = s.fields.at(outer.members_start + 270);
    const auto& inner = s.types.at(tail.type_id);
    check(p.name(tail.name_off, tail.name_len) == "tail" && tail.offset == 2160 &&
          inner.kind == TY_STRUCT && inner.is_complete && inner.members_count == 129 &&
          inner.align == 4 && inner.size == 516, "nested payload layout");
    for (uint32_t i = 0; i < 129; ++i) {
        const auto& field = s.fields.at(inner.members_start + i);
        const auto name = "value" + std::to_string(i);
        check(p.name(field.name_off, field.name_len) == name && field.offset == i * 4 &&
              field.type_id == TID_I32, "nested field " + name);
    }
}

void test_signature_spans() {
    // Put the semicolon at relative token 127, then 128. The second
    // prototype must use the ordinary parser without disturbing its neighbor.
    Project p;
    std::string qualifiers;
    for (unsigned i = 0; i < 119; ++i) qualifiers += "const ";
    auto file = p.write("spans.c",
        "extern int edge(int *" + qualifiers + "left);\n"
        "extern int beyond(int *" + qualifiers + "const right);\n"
        "typedef int Result; Result last(Result value) { return value; }\n");
    // Exceed the old 256/128 field slices while the outer fields are still live.
    std::string table = "struct Callbacks {\n";
    for (unsigned i = 0; i < 270; ++i) table += "int (*fn" + std::to_string(i) + ")(int);\n";
    table += "struct Payload {\n" + int_fields(129) + "} tail;\n} callbacks;\n";
    p.declare({file, p.write("callbacks.c", table)});
    check_nested_fields(p, 1);
    Symbols symbols(p, 0);
    auto params = read_device(p.envs[0].params, p.envs[0].num_params);
    check(params.size() == 3 && p.counts[0] == 1, "signature span allocation");
    for (auto name : {"edge", "beyond", "last"}) {
        const auto& fn = symbols.types.at(symbols.find(name, SYM_FUNC).type_id);
        check(fn.kind == TY_FUNC && fn.base == TID_I32 && fn.members_count == 1,
              std::string("signature span type ") + name);
    }
    check(params[0].type_id == params[1].type_id && params[2].type_id == TID_I32 &&
          symbols.types.at(params[0].type_id).kind == TY_PTR &&
          symbols.types.at(params[0].type_id).base == TID_I32 &&
          p.name(params[0].name_off, params[0].name_len) == "left" &&
          p.name(params[1].name_off, params[1].name_len) == "right" &&
          p.name(params[2].name_off, params[2].name_len) == "value", "signature span offsets");
}

void test_parameter_publication() {
    Project p;
    // None of these pointer types exist before the first parameter.
    // Repeat across several subgroups and a partial final subgroup.
    constexpr uint32_t count = 257;
    std::string declarations;
    for (uint32_t i = 0; i < count; ++i)
        declarations += "int f" + std::to_string(i) + "(int ***p, int **, int *);\n";
    p.declare({p.write("pointers.c", declarations)});
    Symbols s(p, 0);
    const auto params = read_device(p.envs[0].params, p.envs[0].num_params);
    check(params.size() == 3 * count && s.types.size() == TID_FIRST_CUSTOM + count + 3,
          "duplicate pointer reservations");
    uint32_t type = TID_I32;
    for (uint32_t level = 1; level <= 3; ++level) {
        const auto next = s.types.at(type).ptr_tid;
        check(s.types.at(next).kind == TY_PTR && s.types.at(next).base == type, "pointer cache");
        for (uint32_t i = 0; i < count; ++i)
            check(params[3 * i + 3 - level].type_id == next, "noncanonical parameter pointer");
        type = next;
    }
}

void test_registration() {
    Project p;
    // Consecutive 16-token signatures cross the 4096-token planning threshold.
    constexpr unsigned count = 257;
    std::string code;
    for (unsigned i = 0; i < count; ++i)
        code += "static Cell *entry" + std::to_string(i) + "(Cell *ptr, unsigned index, int delta);\n";
    code += R"(
static int marker = 7;
static Cell *entry1(Cell *, unsigned, int);
static Cell *entry17(Cell *actual, unsigned n, int v) { return actual; }
static int worker188(void) { return 1; }
static double worker294(void) { return 2; }
static inline int hook(int x) { return x + marker; }
typedef int (*Call)(int);
static Call table[] = {hook};
extern int dispatch(Cell values[], int (*callback)(Cell *item, unsigned n), int mode);
)";
    p.declare({p.write("short.c", "typedef short Cell;\n" + code),
               p.write("double.c", "typedef double Cell;\n" + code)});
    for (uint32_t t = 0; t < 2; ++t) {
        Symbols s(p, t);
        const auto& env = p.envs[t];
        const auto params = read_device(env.params, env.num_params);
        const auto functions = std::count_if(s.symbols.begin(), s.symbols.end(),
                                            [](const SymRec& sym) { return sym.kind == SYM_FUNC; });
        check(functions == count + 4 && p.counts[t] == 4, "duplicate or missing registered function");
        for (unsigned i = 0; i < count; ++i) {
            const auto name = "entry" + std::to_string(i);
            const auto& sym = s.find(name, SYM_FUNC);
            const auto& fn = s.types.at(sym.type_id);
            const auto& ptr = s.types.at(fn.base);
            const auto& arg = params.at(fn.members_start);
            check(sym.linkage == LINK_STATIC && bool(sym.is_defined) == (i == 17) &&
                  fn.kind == TY_FUNC && fn.members_count == 3 && ptr.kind == TY_PTR &&
                  ptr.base == (t ? TID_F64 : TID_I16) && arg.type_id == fn.base &&
                  p.name(arg.name_off, arg.name_len) == (i == 17 ? "actual" : "ptr") &&
                  params.at(fn.members_start + 1).type_id == TID_U32 &&
                  params.at(fn.members_start + 2).type_id == TID_I32, "registered signature " + name);
        }
        const auto& a = s.find("worker188", SYM_FUNC);
        const auto& b = s.find("worker294", SYM_FUNC);
        check(uint16_t(a.name_hash) == uint16_t(b.name_hash) &&
              s.types.at(a.type_id).base == TID_I32 && s.types.at(b.type_id).base == TID_F64,
              "distinct functions in one registration bucket");
        const auto& dispatch = s.types.at(s.find("dispatch", SYM_FUNC).type_id);
        const auto args = dispatch.members_start;
        const auto& cb = s.types.at(params.at(args + 1).type_id);
        const auto& fn = s.types.at(cb.base);
        check(dispatch.members_count == 3 && cb.kind == TY_PTR && fn.kind == TY_FUNC &&
              fn.members_count == 2 && fn.base == TID_I32 &&
              params.at(fn.members_start).type_id == params.at(args).type_id &&
              s.types.at(params.at(args).type_id).base == (t ? TID_F64 : TID_I16) &&
              params.at(fn.members_start + 1).type_id == TID_U32 &&
              params.at(args + 2).type_id == TID_I32, "nested callback and array parameter types");
        const auto jobs = read_device(p.batch.raw.data() + size_t(t) * p.batch.job_cap, 4);
        s.job(jobs[0], t, "entry17");
        s.job(jobs[1], t, "worker188");
        s.job(jobs[2], t, "worker294");
        s.job(jobs[3], t, "hook");
        const auto relocs = read_device(env.data_relocs, env.num_data_relocs);
        check(relocs.size() == 1 && relocs[0].target_kind == REL_SYM &&
              relocs[0].offset == s.find("table").val && relocs[0].target_id == jobs[3].sym_id &&
              s.symbols.at(jobs[3].sym_id).is_referenced, "initializer lost its function reference");
    }
}

void test_full_type_pool() {
    Project p;
    // Leave room for exactly one T* and the three U pointer types.
    // Reserving a T* per parallel return would overflow the type pool.
    std::string code;
    for (unsigned i = 0; i < 339; ++i)
        code += "struct S" + std::to_string(i) + " ***********x" + std::to_string(i) + ";\n";
    code += "int *spare; int p0,p1; typedef struct T T; typedef struct U U;\n"
            "T *f0(); T *f1(); void g0(U ***);\n";
    p.declare({p.write("capacity.c", code)});
    Symbols s(p, 0);
    const auto first = s.types.at(s.find("f0", SYM_FUNC).type_id).base;
    check(s.types.size() == p.envs[0].max_types && s.types.at(first).kind == TY_PTR &&
          s.types.at(s.find("f1", SYM_FUNC).type_id).base == first &&
          s.types.at(first).base == s.find("T", SYM_TYPEDEF).type_id, "shared return pointer capacity");
}

void test_pch() {
    Project p;
    for (int group = 0; group < 2; ++group) {
        const auto id = std::to_string(group);
        p.write("shared" + id + ".h", "#ifndef GROUP_" + id + "\n#define GROUP_" + id +
                "\n/*" + std::string(102400 + group * 1024, 'x') + "*/\n#define BASE " +
                (group ? "53u" : "37u") + "\n#define INDEX(i) ((i) + BASE)\n"
                "typedef struct { unsigned char tag; unsigned index; } Pair;\n"
                "static unsigned seed = BASE * 2u;\n"
                "static inline int adjust(int x) { return x + BASE; }\n#endif\n");
    }
    std::vector<std::string> paths;
    for (uint32_t t = 0; t < 32; ++t) {
        const auto id = std::to_string(t);
        paths.push_back(p.write(id + ".c", "#include \"shared" + std::to_string(t % 2) + ".h\"\n"
                                "Pair local = {" + id + ", INDEX(" + id + ")};\n"
                                "int entry(void) { return adjust(local.index); }\n" + pair_prototype));
    }
    p.declare(paths, true);
    auto count = p.batch.select(p.ts, p.tus.data(), paths.size(), &p.pch);
    check(count == paths.size() * 2, "missing live PCH functions");
    auto jobs = read_device(p.batch.jobs.data(), count);
    for (uint32_t t = 0; t < paths.size(); ++t) {
        Symbols symbols(p, t);
        const uint32_t base = t % 2 ? 53 : 37;
        check(p.counts[t] == 2 && (symbols.find("Pair", SYM_TYPEDEF).name_off & 0x40000000u),
              "missing cloned typedef or job in TU " + std::to_string(t));
        check_pair_prototype(symbols, t, symbols.find("Pair", SYM_TYPEDEF).type_id);
        symbols.bits("seed", 0, 4, base * 2);
        symbols.bits("local", 0, 1, t);
        symbols.bits("local", 4, 4, base + t);
        auto raw = read_device(p.batch.raw.data() + size_t(t) * p.batch.job_cap, 2);
        symbols.job(raw[0], t, "adjust", true);
        symbols.job(raw[1], t, "entry");
        symbols.job(jobs[2 * t], t, "adjust", true);
        symbols.job(jobs[2 * t + 1], t, "entry");
    }
}

void test_packed_buffers() {
    Project p;
    std::string large;
    large.reserve(10000 * 24);
    for (unsigned i = 0; i < 6000; ++i)
        large += "int v" + std::to_string(i) + " = " + std::to_string(i) + ";\n";
    std::vector<std::string> paths;
    paths.push_back(p.write("large.c", large));
    for (unsigned i = 0; i < 7; ++i)
        paths.push_back(p.write("small" + std::to_string(i) + ".c",
                                "int s" + std::to_string(i) + "(void) { return " + std::to_string(i) + "; }\n"));
    p.declare(paths);

    const auto desc = read_device(p.tus.data(), paths.size());
    size_t expected_sum = 0;
    uint32_t max_cap = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        const uint32_t cap = gpu::checked_offset(
            gpu::align_up(std::max<size_t>(256 * 1024, size_t(desc[i].tok_count) * 16), 256), 0x3fffffffu);
        check(p.envs[i].rodata == p.batch.rodata.data() + expected_sum && p.envs[i].rodata_cap == cap,
              "packed rodata slice mismatch for TU " + std::to_string(i));
        check(p.envs[i].data == p.batch.data.data() + expected_sum && p.envs[i].data_cap == cap,
              "packed data slice mismatch for TU " + std::to_string(i));
        expected_sum += cap;
        max_cap = std::max(max_cap, cap);
    }
    check(max_cap > 256 * 1024 && p.envs[1].data_cap == 256 * 1024,
          "mixed-size wave must exercise both above-floor and floor capacities");
    check(expected_sum < paths.size() * size_t(max_cap),
          "packed allocation must be strictly smaller than n * max_cap");
    check(p.batch.rodata.capacity() == expected_sum && p.batch.data.capacity() == expected_sum,
          "Batch::declare must allocate sum(per_tu_bytes) for rodata and data");
}

void test_pch_packed_and_poisoned() {
    Project p;
    p.write("small_hdr.h",
            "#ifndef SMALL_HDR\n#define SMALL_HDR\n"
            "/*" + std::string(102400, 's') + "*/\n"
            "static int small_seed = 11;\n#endif\n");
    std::string big_hdr = "#ifndef BIG_HDR\n#define BIG_HDR\n";
    big_hdr.reserve(5000 * 28 + 128);
    for (unsigned i = 0; i < 4500; ++i)
        big_hdr += "extern int h" + std::to_string(i) + "(void);\n";
    big_hdr += "static int big_seed = 29;\n#endif\n";
    p.write("big_hdr.h", big_hdr);

    std::vector<std::string> paths;
    for (uint32_t t = 0; t < 8; ++t) {
        const std::string hdr = (t % 2) ? "big_hdr.h" : "small_hdr.h";
        const std::string var = (t % 2) ? "big_seed" : "small_seed";
        paths.push_back(p.write("tu" + std::to_string(t) + ".c",
                                "#include \"" + hdr + "\"\n"
                                "int f" + std::to_string(t) + "(void) { return " + var + "; }\n"));
    }
    p.declare(paths, true);
    check(p.pch.pch_tok_counts.size() == 2, "missing per-PCH token counts");
    const auto h_ids = read_device(p.ids.data(), paths.size());
    const auto desc = read_device(p.tus.data(), paths.size());
    size_t expected_sum = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        const int id = h_ids[i];
        check(id == 0 || id == 1, "unexpected PCH id");
        const size_t tu_tokens = size_t(desc[i].tok_count) + p.pch.pch_tok_counts[id];
        const uint32_t cap = gpu::checked_offset(
            gpu::align_up(std::max<size_t>(256 * 1024, tu_tokens * 16), 256), 0x3fffffffu);
        check(p.envs[i].rodata == p.batch.rodata.data() + expected_sum && p.envs[i].rodata_cap == cap,
              "packed PCH rodata slice mismatch for TU " + std::to_string(i));
        check(p.envs[i].data == p.batch.data.data() + expected_sum && p.envs[i].data_cap == cap,
              "packed PCH data slice mismatch for TU " + std::to_string(i));
        expected_sum += cap;
    }
    check(p.envs[0].data_cap != p.envs[1].data_cap,
          "TUs with different PCH sizes should receive different capacities");
    check(p.batch.rodata.capacity() == expected_sum && p.batch.data.capacity() == expected_sum,
          "multi-PCH Batch::declare must allocate sum(per_tu_bytes)");

    // Poison hashes, data, and rodata and re-declare with TU 0 having id = -1
    // to verify clone_pch initializes all TUs (including id < 0) without Batch::declare memsets.
    std::vector<int8_t> mixed_ids = h_ids;
    mixed_ids[0] = -1;
    gpu::memcpy(p.ids.data(), mixed_ids.data(), mixed_ids.size());
    gpu::memset(p.batch.hashes.data(), 0x5a,
                gpu::checked_bytes<int32_t>(p.batch.hashes.capacity()));
    gpu::memset(p.batch.data.data(), 0xa5, p.batch.data.capacity());
    gpu::memset(p.batch.rodata.data(), 0xa5, p.batch.rodata.capacity());
    p.batch.declare(p.ts, p.tus.data(), paths.size(), CF_NONE, &p.pch, p.ids.data());
    p.envs = read_device(p.batch.envs.data(), paths.size());
    const uint32_t no_pch_cap = gpu::checked_offset(
        gpu::align_up(std::max<size_t>(256 * 1024, size_t(desc[0].tok_count) * 16), 256), 0x3fffffffu);
    check(p.envs[0].data_cap == no_pch_cap && p.envs[0].rodata_cap == no_pch_cap,
          "id < 0 TU must not include PCH tokens in capacity");
    const auto zero_data = read_device(p.envs[0].data, p.envs[0].data_cap);
    for (uint8_t byte : zero_data) check(byte == 0, "clone_pch failed to zero data for id < 0 TU");
    Symbols s0(p, 0);
    check(s0.find("f0", SYM_FUNC).is_defined, "missing f0 symbol after id < 0 clone_pch reset");
}

void test_rodata_zero_init() {
    Project p;
    const auto source = p.write("rodata_zero.c", R"(
const char *s1 = "abc";
int g_ro_i __attribute__((section(".rodata")));
const char *s2 = "z";
char g_ro_a __attribute__((section(".rodata"))) __attribute__((aligned(16)));
long long g_ro_q __attribute__((section(".rodata")));
)");
    p.batch.rodata.ensure(256 * 1024);
    gpu::memset(p.batch.rodata.data(), 0xa5, 256 * 1024);
    p.declare({source});

    const auto& env = p.envs[0];
    check(env.rodata_size > 0 && env.rodata_size <= env.rodata_cap, "unexpected rodata size");
    const auto ro = read_device(env.rodata, env.rodata_size);
    Symbols s(p, 0);
    const auto& sym_i = s.find("g_ro_i");
    const auto& sym_a = s.find("g_ro_a");
    const auto& sym_q = s.find("g_ro_q");
    check(sym_i.section == SEC_RODATA && sym_a.section == SEC_RODATA && sym_q.section == SEC_RODATA,
          "expected SEC_RODATA globals");
    check(sym_i.val % 4 == 0 && sym_a.val % 16 == 0 && sym_q.val % 8 == 0,
          "misaligned SEC_RODATA global");

    std::vector<bool> is_string(ro.size(), false);
    auto mark_str = [&](const std::string& lit) {
        for (size_t i = 0; i + lit.size() + 1 <= ro.size(); ++i) {
            if (std::memcmp(ro.data() + i, lit.data(), lit.size() + 1) == 0) {
                for (size_t j = 0; j < lit.size() + 1; ++j) is_string[i + j] = true;
                return true;
            }
        }
        return false;
    };
    check(mark_str("abc") && mark_str("z"), "missing string literals in rodata");
    for (size_t i = 0; i < ro.size(); ++i) {
        if (!is_string[i])
            check(ro[i] == 0, "non-zero padding or uninitialized rodata byte at offset " + std::to_string(i));
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--small"))
        throw std::runtime_error("usage: test_decl [--small]");
    test_small();
    test_signatures(CF_NONE);
    test_signatures(CF_UNSIGNED_CHAR);
    test_signature_spans();
    test_parameter_publication();
    test_registration();
    test_full_type_pool();
    test_declaration_limits();
    test_packed_buffers();
    test_rodata_zero_init();
    if (argc == 1) {
        test_pch();
        test_pch_packed_and_poisoned();
    }
    puts("D0 declaration tests passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_decl: %s\n", e.what());
    return 1;
}
