#include "sycl_program.hpp"
#include "sycl_assembly.hpp"

namespace gpu::d {

struct Pipeline {
    Batch batch;
    Program program;
    MachineCode code;
};

static std::unique_ptr<Pipeline> pipeline;

} // namespace gpu::d

void gpu_arch_d_release_pool() {
    gpu::d::pipeline.reset();
}

void gpu_run_backend_arch_d(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n,
                            CompileProfile& prof, CompiledObjResult& out, uint32_t flags,
                            const GpuPchContext* pch, const int8_t* ids) {
    using namespace gpu::d;
    if (!pipeline) pipeline = std::make_unique<Pipeline>();
    auto& batch = pipeline->batch;
    auto& program = pipeline->program;
    auto& code = pipeline->code;
    const auto headers = pch ? pch->pch_ts : TokenStreamSoA{};
    uint32_t functions = 0;
    auto declare = [&] {
        gpu::KernelTimer timer;
        batch.declare(ts, tus, n, flags, pch, ids);
        functions = batch.select(ts, tus, n, pch);
        prof.total_funcs = functions;
        return timer.finish();
    };
    prof.gpu_decl_pass_ms = declare();
    {
        gpu::KernelTimer timer;
        // One stack miss requires replay of the entire wave. In large
        // waves (including zlib and SQLite) even a few deep functions
        // outweighed the native parser's savings on the other functions.
        constexpr uint32_t speculative_limit = 32;
        const bool speculate = functions <= speculative_limit || std::getenv("GPUCC_XE_PARSER");
        try {
            program.parse(batch, ts, headers, n, functions, speculate);
        } catch (const RetryParse&) {
            // Parsing can append symbols, static data and assembly. Rebuild
            // those tables before replaying the wave with the larger stack.
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-D1] native stack limit, replaying wave\n");
            const double first_sort = program.sort_ms;
            prof.gpu_decl_pass_ms += declare();
            program.parse(batch, ts, headers, n, functions);
            program.sort_ms += first_sort;
        }
        prof.gpu_func_sort_ms = program.sort_ms;
        prof.gpu_func_parse_ir_ms = timer.finish();
    }
    code.lower(batch, program, n, functions, prof);
    gpu::KernelTimer assembly_timer;
    auto assembly = capture_assembly(batch, program, ts, headers, tus, n);
    const double assembly_ms = assembly_timer.finish();
    emit(batch, ts, headers, tus, n, functions, code.text.data(), code.relocs.data(), out, prof);
    prof.gpu_elf_build_ms += assembly_ms;
    finish_assembly(std::move(assembly), out);
}
