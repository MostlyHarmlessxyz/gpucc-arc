#pragma once
#include <gpu_decl_pass.cuh>

namespace gpu::d {

struct alignas(16) DeclWorker {
    unsigned char arena[256 * 1024];
    DeclScratch scratch;
};

struct DeclWork {
    TokenStreamSoA ts;
    TuDesc* tus;
    TuEnv* env;
    FuncJob* list;
    uint32_t* cnt;
    DeclWorker* pool;
    uint32_t n, stride;
    size_t workers;
    uint32_t* plans = nullptr;

    void run(size_t index) const {
        auto& w = pool[index];
        for (size_t t = index; t < n; t += workers) {
            auto stream = ts;
#ifdef GPUCC_XE_NATIVE
            NativeStack stack;
#else
            ParserStack stack(w.arena, sizeof(w.arena));
#endif
            stream.parser_stack = &stack;
            auto& td = tus[t];
            auto& e = env[t];
            w.scratch.init();
            e.single_threaded = 1;
            uint32_t count = cnt[t];
            run_tu_decl_pass_dev(stream, td, e, list + t*stride, stride, count, plans, &w.scratch, count);
#ifdef GPUCC_XE_NATIVE
            if (stack.failed()) {
                td.error_code = -31;
#else
            if (stack.error() != ParserStack::Error::none) {
                td.error_code = -31;
                td.error_line = stack.failed_routine();
#endif
            } else if (w.scratch.array_overflow) {
                td.error_code = -33;
            } else if (w.scratch.field_overflow) {
                td.error_code = -34;
            } else if (e.num_types > e.max_types || e.num_fields > e.max_fields ||
                       e.num_params > e.max_params || e.num_syms > e.max_syms ||
                       e.data_size > e.data_cap || e.rodata_size > e.rodata_cap ||
                       e.num_data_relocs > e.max_data_relocs || e.synth_used > e.synth_cap ||
                       e.asm_text_used > e.asm_text_cap || e.bss_size > INT32_MAX ||
                       e.num_custom_secs > e.max_custom_secs || e.num_cdata_items > e.max_cdata_items ||
                       count > stride) {
                td.error_code = -32;
            }
            td.func_count = cnt[t] = count;
        }
    }
};

} // namespace gpu::d
