#include "sycl_d.hpp"
#include "host_vfs.hpp"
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
              offset + width <= type.size && width <= 8, "bad data layout for " + name);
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

void test_small() {
    Project p;
    const auto source = p.write("main.c", R"(
typedef struct Record { char tag; int code; short delta; } Record;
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
)");
    std::string chain = "static inline int f0(void) { return 5; }\n";
    for (int i = 1; i < 40; ++i)
        chain += "static inline int f" + std::to_string(i) + "(void) { return f" +
                 std::to_string(i - 1) + "(); }\n";
    chain += "int root(void) { return f39(); }\n";
    p.declare({source, p.write("chain.c", chain)});

    Symbols a(p, 0), b(p, 1);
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
    const auto source = p.write("signatures.c", R"(
typedef char Row[4];
typedef int Handler(char);
extern char *probe(char, Row, Handler);
static inline char **dispatch(char tag, Row line, Handler handler, long double total,
                              int key, float ratio, _Bool ok, void *ctx, ...) { return 0; }
extern int nine(int a, int b, int c, int d, int e, int f, int g, int h, char last);
extern int grouped(char **p, int (*callback)(char code));
extern char optional(char tag) __attribute__((weak));
)");
    p.declare({source}, false, flags);
    Symbols s(p, 0);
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
    auto pointee = [&](uint32_t id) {
        const auto& ptr = s.types.at(id);
        check(ptr.kind == TY_PTR, "expected pointer type");
        return ptr.base;
    };

    uint32_t ch = flags & CF_UNSIGNED_CHAR ? TID_U8 : TID_I8;
    const auto& probe = function("probe", 3);
    check(s.find("probe", SYM_FUNC).linkage == LINK_EXTERN && !s.find("probe", SYM_FUNC).is_defined &&
          pointee(probe.base) == ch && param(probe, 0, "") == ch && param(probe, 1, "") == probe.base &&
          pointee(param(probe, 2, "")) == s.find("Handler", SYM_TYPEDEF).type_id, "prototype parameter decay");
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
    check(params.size() == 25, "unexpected speculative parameter allocations");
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
    p.declare({file});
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
                                "int entry(void) { return adjust(local.index); }\n"));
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

} // namespace

int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--small"))
        throw std::runtime_error("usage: test_decl [--small]");
    test_small();
    test_signatures(CF_NONE);
    test_signatures(CF_UNSIGNED_CHAR);
    test_signature_spans();
    if (argc == 1) test_pch();
    puts("D0 declaration tests passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_decl: %s\n", e.what());
    return 1;
}
