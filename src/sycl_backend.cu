#include "sycl_program.hpp"
#include "sycl_assembly.hpp"
#include "gpu_ir_snapshot.hpp"

namespace gpu::d {

struct Pipeline {
    Batch batch;
    Program program;
    MachineCode code;
    std::unique_ptr<ParsedWave> parsed;
    bool restored = false;
};

static std::unique_ptr<Pipeline> pipeline;

} // namespace gpu::d

void gpu_arch_d_release_pool() {
    gpu::d::pipeline.reset();
    gpu::d::release_match_cache();
}

bool gpu_restore_parsed_wave(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, CompileProfile& prof,
                             uint32_t flags, const GpuPchContext* pch, const int8_t* ids) {
    using namespace gpu::d;
    if (!pipeline || !pipeline->parsed) return false;
    gpu::KernelTimer timer;
    pipeline->restored = pipeline->parsed->restore(pipeline->batch, pipeline->program, ts, tus, n,
                                                    flags, pch, ids, prof);
    prof.gpu_preprocess_ms += timer.finish();
    return pipeline->restored;
}

void gpu_run_backend_arch_d(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n,
                            CompileProfile& prof, CompiledObjResult& out, uint32_t flags,
                            const GpuPchContext* pch, const int8_t* ids, bool retain_ir) {
    using namespace gpu::d;
    if (!pipeline) pipeline = std::make_unique<Pipeline>();
    auto& batch = pipeline->batch;
    auto& program = pipeline->program;
    auto& code = pipeline->code;
    const auto headers = pch ? pch->pch_ts : TokenStreamSoA{};
    uint32_t functions = prof.total_funcs;
    auto parsed = std::move(pipeline->parsed);
    if (!std::exchange(pipeline->restored, false) || !retain_ir) parsed.reset();
    if (retain_ir && std::getenv("GPUCC_TRACE"))
        std::fprintf(stderr, "[TRACE-D] IR %s\n", parsed ? "hit" : "miss");
    auto declare = [&] {
        gpu::KernelTimer timer;
        batch.declare(ts, tus, n, flags, pch, ids);
        functions = batch.select(ts, tus, n, pch);
        return timer.finish();
    };
    if (!parsed) {
        prof.gpu_decl_pass_ms += declare();
        gpu::KernelTimer timer;
        bool native = true, expanded = true;
        bool match_ts = true;
        bool match_pch = pch && !pch->pairs_matched;
        double sort = 0;
        for (;;) {
            try {
                program.parse(batch, ts, headers, n, functions, native, expanded, match_ts, match_pch);
                break;
            } catch (const RetryParse& retry) {
                // Discard all symbols, strings and static data appended
                // during speculation. Each retry disables a failing path.
                if (std::getenv("GPUCC_TRACE"))
                    std::fprintf(stderr, "[TRACE-D1] %s, replaying wave\n",
                                 retry.split ? "switch split failed" : "native stack limit");
                match_ts = false;
                match_pch = false;
                expanded = false;
                if (!retry.split) native = false;
                sort += program.sort_ms;
                prof.gpu_decl_pass_ms += declare();
            }
        }
        if (retain_ir) {
            parsed = std::make_unique<ParsedWave>();
            if (!parsed->capture(batch, program, ts, tus, n, functions, flags, pch, ids))
                parsed.reset();
        }
        prof.gpu_func_sort_ms = sort + program.sort_ms;
        prof.gpu_func_parse_ir_ms = timer.finish();
    }
    prof.total_funcs = functions;
    code.lower(batch, program, n, functions, prof);
    gpu::KernelTimer assembly_timer;
    auto assembly = capture_assembly(batch, program, ts, headers, tus, n);
    const double assembly_ms = assembly_timer.finish();
    emit(batch, ts, headers, tus, n, functions, code.text.data(), code.relocs.data(), out, prof, code.scratch);
    prof.gpu_elf_build_ms += assembly_ms;
    finish_assembly(std::move(assembly), out);
    pipeline->parsed = std::move(parsed);
}
