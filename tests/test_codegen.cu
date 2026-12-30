#include "sycl_program.hpp"
#include "host_vfs.hpp"
#include <sys/mman.h>
#include <stdexcept>

namespace {

int execute(const std::vector<uint8_t>& text, int arg) {
    auto* page = mmap(nullptr, text.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) throw std::runtime_error("allocating test program");
    memcpy(page, text.data(), text.size());
    if (mprotect(page, text.size(), PROT_READ | PROT_EXEC)) throw std::runtime_error("protecting test program");
    int result = reinterpret_cast<int (*)(int)>(page)(arg);
    munmap(page, text.size());
    return result;
}

// Exercise the production tile scans, including a second group of 32
// tiles, a partial tile and branches to the end of a function.
void check_tiles(gpu::d::Batch& batch, gpu::d::Program& program, gpu::d::MachineCode& code,
                 uint32_t symbol) {
    constexpr uint32_t n = 2 * 32 * 32 + 3;
    std::vector<IrOp> ops(n);
    X64IrRec record{ops.data(), 0, n, 0, false, 0};
    const uint32_t targets[] = {0, 31, 32, 33, 1023, 1024, 1025, n};
    for (uint32_t i = 0; i < n; ++i) {
        const auto to = targets[(i / 32) % 8];
        if (i % 32 == 31) record.emit_ir(IR_JCC, CC_E, 0, to);
        else if (i % 32 == 0) record.emit_ir(IR_JMP, 0, 0, to);
        else if (i % 3 == 0) record.call_sym(symbol);
        else if (i % 3 == 1) record.emit_ir(IR_RAW_BYTES, 1, 0, 0x90);
        else record.emit_ir(IR_NOP);
    }
    FuncJob job{};
    job.sym_id = symbol;
    job.func_flags = 32u;
    IrFuncMeta meta{0, n, 0, 0};
    uint32_t order = 0;
    gpu::memcpy(batch.jobs.data(), &job, sizeof(job));
    gpu::memcpy(program.meta.data(), &meta, sizeof(meta));
    gpu::memcpy(program.order.data(), &order, sizeof(order));
    program.capacity = n;
    gpu::memcpy(program.ops.ensure(n), ops.data(), n * sizeof(IrOp));
    CompileProfile profile{};
    code.lower(batch, program, 1, 1, profile);
    gpu::memcpy(&job, batch.jobs.data(), sizeof(job));

    std::vector<uint8_t> expected(8 * n), actual(job.code_len);
    std::vector<RelocRec> reference(n), relocs(job.reloc_count);
    X64Asm serial{expected.data(), 0, 8 * n, reference.data(), 0, n, false};
    std::vector<uint32_t> offsets(n + 1);
    for (uint32_t i = 0; i < n; ++i) {
        offsets[i] = serial.pos;
        emit_one_ir_op(ops[i], meta, serial);
    }
    offsets[n] = serial.pos;
    for (uint32_t i = 0; i < n; ++i)
        if (ops[i].op == IR_JMP || ops[i].op == IR_JCC)
            serial.patch_branch(offsets[i + 1] - 4, offsets.at(ops[i].imm));
    if (serial.overflow || job.code_len != serial.pos || job.reloc_count != serial.num_relocs)
        throw std::runtime_error("tile sizes differ from serial encoding");
    gpu::memcpy(actual.data(), code.text.data() + job.code_off, actual.size());
    gpu::memcpy(relocs.data(), code.relocs.data() + job.reloc_off, relocs.size() * sizeof(RelocRec));
    if (std::memcmp(actual.data(), expected.data(), serial.pos) ||
        std::memcmp(relocs.data(), reference.data(), relocs.size() * sizeof(RelocRec)))
        throw std::runtime_error("tile branches or relocation offsets differ from serial encoding");
}

void check_pch_precomputed_pairs() {
    struct Scope {
        std::string root;
        GpuVfs vfs{};
        GpuPchContext pch{};
        TokenStreamSoA ts{};
        ~Scope() {
            gpu_frontend_release_cache();
            if (pch.num_pchs) gpu_release_multi_pch(pch);
            gpu_release_stream(ts);
            HostVfsBuilder::free_gpu(vfs);
            if (!root.empty()) {
                std::error_code ec;
                fs::remove_all(root, ec);
            }
        }
    } scope;

    char dir[] = "/tmp/gpucc-codegen-pch-XXXXXX";
    if (!mkdtemp(dir)) throw std::runtime_error("creating PCH test directory");
    scope.root = dir;
    auto write = [&](const std::string& name, const std::string& contents) {
        const std::string path = scope.root + "/" + name;
        std::ofstream out(path);
        out << contents;
        out.close();
        if (!out) throw std::runtime_error("writing " + name);
        return path;
    };

    write("common.h",
          "#ifndef COMMON_H\n#define COMMON_H\n/*" + std::string(102400, 'x') + "*/\n"
          "static inline int unused_pch(int x) { int a[2]; a[0] = x; a[1] = 3; return (a[0] + a[1]); }\n"
          "static inline int live_pch(int x) { int a[2]; a[0] = x; a[1] = 7; return (a[0] + a[1]); }\n"
          "#endif\n");
    std::vector<std::string> paths;
    for (uint32_t t = 0; t < 16; ++t) {
        paths.push_back(write("tu" + std::to_string(t) + ".c",
                              "#include \"common.h\"\n"
                              "static inline int unused_tu(int x) { int b[2]; b[0] = x; b[1] = 1; return (b[0]); }\n"
                              "int entry(int x) { return live_pch(x) + " + std::to_string(t) + "; }\n"));
    }

    HostVfsBuilder builder;
    MultiPchPlan plan;
    auto files = builder.build_and_upload(paths, {}, scope.root, {}, scope.vfs, {}, true, CF_NONE,
                                          false, &plan, 1);
    if (files.size() != paths.size() || plan.synth_fids.size() != 1 || plan.tu_pch_id.size() != paths.size())
        throw std::runtime_error("unexpected PCH plan");

    double pch_ms = 0;
    gpu_build_multi_pch(scope.vfs, plan.synth_fids, CF_NONE, scope.pch, pch_ms);
    if (!scope.pch.pairs_matched || !scope.pch.pch_ts.total_tokens)
        throw std::runtime_error("gpu_build_multi_pch did not mark pairs_matched");

    const uint32_t pch_tokens = scope.pch.pch_ts.total_tokens;
    std::vector<uint8_t> pch_kinds(pch_tokens);
    std::vector<uint32_t> pch_match(pch_tokens);
    gpu::memcpy(pch_kinds.data(), scope.pch.pch_ts.d_kind, pch_tokens);
    gpu::memcpy(pch_match.data(), scope.pch.pch_ts.d_match, gpu::checked_bytes<uint32_t>(pch_tokens));
    uint32_t paren_count = 0, brack_count = 0;
    for (uint32_t i = 0; i < pch_tokens; ++i) {
        const uint8_t k = pch_kinds[i];
        if (k != TK_LPAREN && k != TK_RPAREN && k != TK_LBRACK && k != TK_RBRACK) continue;
        const uint32_t partner = pch_match[i];
        const uint8_t expected = k == TK_LPAREN ? TK_RPAREN : k == TK_RPAREN ? TK_LPAREN
                               : k == TK_LBRACK ? TK_RBRACK : TK_LBRACK;
        if (partner >= pch_tokens || pch_match[partner] != i || pch_kinds[partner] != expected)
            throw std::runtime_error("invalid precomputed PCH delimiter pair");
        if (k == TK_LPAREN) ++paren_count;
        if (k == TK_LBRACK) ++brack_count;
    }
    if (!paren_count || !brack_count)
        throw std::runtime_error("missing parens or brackets in PCH stream");

    const uint32_t n = 1;
    TuDesc desc{};
    desc.tu_id = 0;
    desc.vfs_file_id = files[0];
    gpu::DeviceBuffer<TuDesc> tus;
    gpu::memcpy(tus.ensure(n), &desc, sizeof(desc));
    gpu::DeviceBuffer<int8_t> ids;
    gpu::memcpy(ids.ensure(n), plan.tu_pch_id.data(), n);

    CompileProfile prof{};
    gpu_run_frontend(scope.vfs, tus.data(), n, scope.ts, prof, ids.data());
    gpu::d::Batch batch;
    batch.declare(scope.ts, tus.data(), n, CF_NONE, &scope.pch, ids.data());
    const uint32_t count = batch.select(scope.ts, tus.data(), n, &scope.pch);
    if (count != 2) throw std::runtime_error("unexpected PCH+TU job count");

    std::vector<FuncJob> jobs(count);
    gpu::memcpy(jobs.data(), batch.jobs.data(), gpu::checked_bytes<FuncJob>(count));
    const FuncJob* pch_job = nullptr;
    const FuncJob* tu_job = nullptr;
    for (const auto& j : jobs) {
        if (j.func_flags & 256u) pch_job = &j;
        else tu_job = &j;
    }
    if (!pch_job || !tu_job) throw std::runtime_error("expected one PCH job and one TU job");

    uint32_t pch_sentinel_pos = UINT32_MAX;
    for (uint32_t i = 0; i < pch_tokens; ++i) {
        if (pch_kinds[i] == TK_LPAREN && (i < pch_job->body_start || i > pch_job->body_end)) {
            pch_sentinel_pos = i;
            break;
        }
    }
    if (pch_sentinel_pos == UINT32_MAX) throw std::runtime_error("missing unused PCH paren");
    constexpr uint32_t sentinel = 0xdeadbeefu;
    gpu::memcpy(scope.pch.pch_ts.d_match + pch_sentinel_pos, &sentinel, sizeof(sentinel));

    // Wave 1: match_ts=true, match_pch=false (reusing precomputed PCH pairs).
    gpu::d::Program program;
    program.parse(batch, scope.ts, scope.pch.pch_ts, n, count, false, false, true, false);
    uint32_t observed = 0;
    gpu::memcpy(&observed, scope.pch.pch_ts.d_match + pch_sentinel_pos, sizeof(observed));
    if (observed != sentinel)
        throw std::runtime_error("Program::parse wrote to pch_ts.d_match when match_pch=false");

    std::vector<uint8_t> tu_kinds(scope.ts.total_tokens);
    gpu::memcpy(tu_kinds.data(), scope.ts.d_kind, scope.ts.total_tokens);
    uint32_t tu_sentinel_pos = UINT32_MAX;
    for (uint32_t i = 0; i < scope.ts.total_tokens; ++i) {
        if (tu_kinds[i] == TK_LPAREN && (i < tu_job->body_start || i > tu_job->body_end)) {
            tu_sentinel_pos = i;
            break;
        }
    }
    if (tu_sentinel_pos == UINT32_MAX) throw std::runtime_error("missing unused TU paren");
    gpu::memcpy(scope.ts.d_match + tu_sentinel_pos, &sentinel, sizeof(sentinel));

    // Simulated RetryParse replay: match_ts=false, match_pch=false.
    batch.declare(scope.ts, tus.data(), n, CF_NONE, &scope.pch, ids.data());
    const uint32_t replay_count = batch.select(scope.ts, tus.data(), n, &scope.pch);
    if (replay_count != count) throw std::runtime_error("replay job count mismatch");
    program.parse(batch, scope.ts, scope.pch.pch_ts, n, replay_count, false, false, false, false);
    gpu::memcpy(&observed, scope.pch.pch_ts.d_match + pch_sentinel_pos, sizeof(observed));
    if (observed != sentinel)
        throw std::runtime_error("Program::parse replay wrote to pch_ts.d_match");
    gpu::memcpy(&observed, scope.ts.d_match + tu_sentinel_pos, sizeof(observed));
    if (observed != sentinel)
        throw std::runtime_error("Program::parse replay wrote to ts.d_match");

    gpu::d::MachineCode code;
    code.lower(batch, program, n, replay_count, prof);
    gpu::memcpy(jobs.data(), batch.jobs.data(), gpu::checked_bytes<FuncJob>(replay_count));
    const FuncJob* lowered_pch = nullptr;
    for (const auto& j : jobs)
        if (j.func_flags & 256u) lowered_pch = &j;
    if (!lowered_pch || lowered_pch->error_code || !lowered_pch->code_len || lowered_pch->reloc_count)
        throw std::runtime_error("invalid lowered PCH function");
    std::vector<uint8_t> text(lowered_pch->code_len);
    gpu::memcpy(text.data(), code.text.data() + lowered_pch->code_off, lowered_pch->code_len);
    for (int arg : {-5, 0, 35}) {
        if (execute(text, arg) != arg + 7)
            throw std::runtime_error("lowered PCH function returned wrong result");
    }

    // Verify Plan still rejects a corrupted live d_match entry with bad_delimiter.
    uint32_t live_paren = UINT32_MAX;
    for (uint32_t i = pch_job->body_start; i <= pch_job->body_end; ++i) {
        if (pch_kinds[i] == TK_LPAREN) {
            live_paren = i;
            break;
        }
    }
    if (live_paren == UINT32_MAX) throw std::runtime_error("missing live PCH paren");
    const uint32_t corrupt = UINT32_MAX;
    gpu::memcpy(scope.pch.pch_ts.d_match + live_paren, &corrupt, sizeof(corrupt));
    bool rejected = false;
    try {
        program.parse(batch, scope.ts, scope.pch.pch_ts, n, replay_count, false, false, false, false);
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("unmatched delimiter") != std::string::npos;
    }
    if (!rejected)
        throw std::runtime_error("Plan failed to reject corrupt d_match with bad_delimiter");

    gpu_release_multi_pch(scope.pch);
    if (scope.pch.pairs_matched)
        throw std::runtime_error("gpu_release_multi_pch did not reset pairs_matched");
}

void check_match_pairs() {
    using Kinds = std::vector<uint8_t>;

    // Empty stream is a no-op even with null pointers.
    gpu::d::match_pairs(TokenStreamSoA{});

    // Non-empty stream with null pointers must throw invalid_argument.
    for (int mode = 0; mode < 2; ++mode) {
        TokenStreamSoA bad{};
        bad.total_tokens = 1;
        uint8_t dummy_kind = TK_EOF;
        uint32_t dummy_match = UINT32_MAX;
        if (mode == 0) bad.d_match = &dummy_match;
        else bad.d_kind = &dummy_kind;
        bool threw = false;
        try {
            gpu::d::match_pairs(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error("match_pairs accepted null stream pointer");
    }

    auto verify = [](const std::string& label, const Kinds& kinds) {
        const uint32_t n = static_cast<uint32_t>(kinds.size());
        // Pre-populate d_match with brace sentinel values and UINT32_MAX elsewhere
        // to verify brace entries and non-delimiter slots are preserved untouched.
        constexpr uint32_t poison = 0x5a5a5a5au;
        constexpr uint32_t brace_tag = 0x42420000u;
        std::vector<uint32_t> init_match(n + 16, poison);
        for (uint32_t i = 0; i < n; ++i) {
            if (kinds[i] == TK_LBRACE || kinds[i] == TK_RBRACE) init_match[i] = brace_tag | (i & 0xffffu);
            else init_match[i] = UINT32_MAX;
        }

        // CPU per-kind stack reference, reset at every TK_EOF boundary.
        std::vector<uint32_t> expected = init_match;
        std::vector<uint32_t> pstack, bstack;
        for (uint32_t i = 0; i < n; ++i) {
            switch (kinds[i]) {
                case TK_LPAREN: pstack.push_back(i); break;
                case TK_RPAREN:
                    if (!pstack.empty()) {
                        const uint32_t open = pstack.back();
                        pstack.pop_back();
                        expected[open] = i;
                        expected[i] = open;
                    }
                    break;
                case TK_LBRACK: bstack.push_back(i); break;
                case TK_RBRACK:
                    if (!bstack.empty()) {
                        const uint32_t open = bstack.back();
                        bstack.pop_back();
                        expected[open] = i;
                        expected[i] = open;
                    }
                    break;
                case TK_EOF:
                    pstack.clear();
                    bstack.clear();
                    break;
                default: break;
            }
        }

        gpu::DeviceBuffer<uint8_t> d_kind;
        gpu::DeviceBuffer<uint32_t> d_match;
        gpu::memcpy(d_kind.ensure(n), kinds.data(), n);
        gpu::memcpy(d_match.ensure(init_match.size()), init_match.data(),
                    gpu::checked_bytes<uint32_t>(init_match.size()));

        TokenStreamSoA ts{};
        ts.total_tokens = ts.cap_tokens = n;
        ts.d_kind = d_kind.data();
        ts.d_match = d_match.data();
        gpu::d::match_pairs(ts);

        std::vector<uint32_t> actual(init_match.size());
        gpu::memcpy(actual.data(), d_match.data(), gpu::checked_bytes<uint32_t>(actual.size()));
        for (uint32_t i = 0; i < n; ++i) {
            if (actual[i] != expected[i]) {
                fprintf(stderr, "match_pairs(%s) token %u kind %u: expected %u got %u\n",
                        label.c_str(), i, kinds[i], expected[i], actual[i]);
                throw std::runtime_error("match_pairs mismatch in " + label);
            }
        }
        for (size_t i = n; i < actual.size(); ++i) {
            if (actual[i] != poison)
                throw std::runtime_error("match_pairs wrote past logical end in " + label);
        }
    };

    verify("no delimiters", {TK_IDENT, TK_LBRACE, TK_RBRACE, TK_EOF});
    verify("single open paren", {TK_LPAREN, TK_EOF});
    verify("single close brack", {TK_RBRACK, TK_EOF});
    verify("nested parens and brackets",
           {TK_LBRACE, TK_LPAREN, TK_LPAREN, TK_LBRACK, TK_IDENT, TK_RBRACK, TK_RPAREN,
            TK_LBRACK, TK_RBRACK, TK_RPAREN, TK_RBRACE, TK_EOF});
    verify("interleaved parens and brackets",
           {TK_LPAREN, TK_LBRACK, TK_RPAREN, TK_RBRACK,
            TK_LBRACK, TK_LPAREN, TK_LBRACK, TK_LPAREN, TK_RBRACK, TK_RPAREN, TK_RBRACK, TK_RPAREN, TK_EOF});
    verify("unbalanced negative depth",
           {TK_RPAREN, TK_RPAREN, TK_LPAREN, TK_LPAREN, TK_RPAREN, TK_RPAREN, TK_LPAREN,
            TK_RBRACK, TK_RBRACK, TK_RBRACK, TK_LBRACK, TK_LBRACK, TK_RBRACK, TK_LBRACK, TK_EOF});
    verify("multi-TU EOF boundaries",
           {TK_LPAREN, TK_LBRACK, TK_EOF, TK_RPAREN, TK_RBRACK, TK_LPAREN, TK_RPAREN, TK_EOF,
            TK_RPAREN, TK_LPAREN, TK_EOF, TK_RPAREN, TK_LBRACK, TK_RBRACK});

    // Tile and 16-token vector crossings with EOFs at exact edges.
    {
        Kinds k(15, TK_IDENT);
        k.insert(k.end(), {TK_LPAREN, TK_RPAREN});
        k.resize(4095, TK_INT);
        k.insert(k.end(), {TK_LBRACK, TK_RBRACK});
        k.resize(8191, TK_IDENT);
        k.insert(k.end(), {TK_EOF, TK_EOF, TK_LPAREN, TK_EOF, TK_RPAREN, TK_EOF});
        k.push_back(TK_LPAREN);
        for (int i = 0; i < 4097; ++i)
            k.insert(k.end(), {TK_LPAREN, TK_LBRACK, TK_RBRACK, TK_RPAREN});
        k.insert(k.end(), {TK_RPAREN, TK_EOF});
        verify("tile and vector crossings", k);
    }

    // Wide >32-bit key path: >65536 TUs combined with deep nesting (>32768).
    {
        Kinds k{TK_LPAREN, TK_EOF};
        k.insert(k.end(), 32769, TK_LPAREN);
        k.push_back(TK_LBRACE);
        k.push_back(TK_RBRACE);
        k.insert(k.end(), 32769, TK_RPAREN);
        k.push_back(TK_EOF);
        k.insert(k.end(), 65534, TK_EOF);
        k.insert(k.end(), {TK_RBRACK, TK_LBRACK, TK_RBRACK, TK_EOF});
        verify("wide 64-bit keys", k);
    }

    // Reuse cache after wide keys, then release and re-run.
    verify("reuse after wide keys", {TK_LPAREN, TK_LBRACK, TK_RBRACK, TK_RPAREN, TK_EOF});
    gpu::d::release_match_cache();
    verify("recreate after release", {TK_LBRACK, TK_LPAREN, TK_RPAREN, TK_RBRACK, TK_EOF});
    gpu::d::release_match_cache();
}

} // namespace

int main() try {
    char path[] = "/tmp/gpucc-codegen-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) throw std::runtime_error("creating temporary C source");
    close(fd);
    std::ofstream src(path);
    src << "int answer(int x) {return 6*7;}\n"
           "int sum(int n) {int s=0; for(int i=0;i<n;++i) if(i%2) s+=i; return s;}\n"
           "int pick(int n) {switch(n) {\n";
    for (int k = 0; k < 1200; ++k) src << "case " << k << ": return " << (41 + k * 3) << ";\n";
    src << "default: return -7;}}\n"
           "int same_answer(int x) {return 6*7;}\n";
    src.close();
    if (!src) throw std::runtime_error("writing C source");
    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto ids = builder.build_and_upload({path}, {}, "include", {}, vfs, {}, true);
    unlink(path);
    TuDesc desc{};
    desc.vfs_file_id = ids.at(0);
    gpu::DeviceBuffer<TuDesc> storage;
    auto tus = storage.ensure(1);
    gpu::memcpy(tus, &desc, sizeof(desc));
    CompileProfile prof{};
    TokenStreamSoA ts{};
    gpu_run_frontend(vfs, tus, 1, ts, prof);
    gpu::d::Batch batch;
    batch.declare(ts, tus, 1, CF_NONE);
    auto n = batch.select(ts, tus, 1);
    if (n != 4) throw std::runtime_error("unexpected job count");
    gpu::d::Program program;
    program.parse(batch, ts, {}, 1, n);
    gpu::d::MachineCode code;
    code.lower(batch, program, 1, n, prof);
    std::vector<FuncJob> jobs(n);
    gpu::memcpy(jobs.data(), batch.jobs.data(), gpu::checked_bytes<FuncJob>(n));
    if (!(jobs[3].func_flags & 512u) || jobs[0].code_off != jobs[3].code_off)
        throw std::runtime_error("identical functions were encoded twice");
    for (size_t i = 0; i < n; ++i) {
        auto job = jobs[i];
        if (job.error_code || !job.code_len || job.reloc_count ||
            size_t(job.code_off) + job.code_len > code.text.capacity())
            throw std::runtime_error("invalid text span or unexpected relocation in job " + std::to_string(i));
        std::vector<uint8_t> text(job.code_len);
        gpu::memcpy(text.data(), code.text.data() + job.code_off, job.code_len);
        for (int arg : {-2, 0, 1, 20, 121, 689, 1199, 1200}) {
            const int expected = (i == 0 || i == 3) ? 42 : i == 1 ? (arg <= 0 ? 0 : (arg/2)*(arg/2))
                : arg < 0 || arg >= 1200 ? -7 : 41 + arg*3;
            const int result = execute(text, arg);
            if (result != expected)
                throw std::runtime_error("job " + std::to_string(i) + " with argument " + std::to_string(arg) +
                    " returned " + std::to_string(result) + ", expected " + std::to_string(expected));
        }
    }
    check_tiles(batch, program, code, jobs.front().sym_id);
    gpu_release_stream(ts);
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    check_pch_precomputed_pairs();
    check_match_pairs();
    puts("Native A750 IR, branches and switch code generation passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_codegen: %s\n", e.what());
    return 1;
}
