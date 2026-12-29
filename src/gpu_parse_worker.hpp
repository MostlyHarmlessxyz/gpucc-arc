#pragma once
#include "gpu_ir.cuh"
#include <gpu_func_codegen.cuh>

namespace gpu::d {

using Compiler = FuncCompilerT<X64IrRec, true, true>;
constexpr uint32_t none = UINT32_MAX;

struct alignas(16) ParseWorker {
    unsigned char frames[256 * 1024];
    FuncScratch scratch;
};

struct Task {
    // In the skeleton phase chunk names the first child. In the next
    // phase it identifies a single ParChunkResult.
    uint32_t job, split, chunk, offset, bound;
};

struct SplitPlan {
    uint32_t left, right, count;
    ParSplitMode mode;
    bool shared_effects;
    uint32_t starts[PAR_MAX_CHUNKS_PER_FUNC];
};

struct Failure {
    int32_t code;
    uint32_t token, routine;
};

enum ParseError : int32_t {
    bad_job = -90, bad_cursor = -91, bad_stack = -92, bad_capacity = -93,
    bad_target = -94, bad_delimiter = -95, bad_ir = -98
};

struct ParseWork {
    TokenStreamSoA ts, pch_ts;
    TuEnv* envs;
    FuncJob* jobs;
    IrOp *ir, *fragments;
    IrFuncMeta* metadata;
    void* pool;
    const Task* tasks;
    const SplitPlan* plan;
    ParFuncDesc* desc;
    ParChunkResult* completed;
    Failure* status;
    size_t count, active;
    bool compile_chunks;

    void run(size_t index) const {
#ifdef GPUCC_XE_NATIVE
        // Native recursion uses the checked Xe stack, so the USM pool
        // needs only the mutable function tables.
        auto& sc = static_cast<FuncScratch*>(pool)[index];
#else
        auto& worker = static_cast<ParseWorker*>(pool)[index];
        auto& sc = worker.scratch;
#endif
        sc.memo_epoch = sc.cache_epoch = 0;
        for (unsigned i = 0; i < 256; ++i) sc.const_memo[i].epoch = 0;
        for (unsigned i = 0; i < 64; ++i) sc.sym_cache[i].epoch = sc.field_cache[i].pad = 0;
        for (size_t i = index; i < count; i += active) {
            const auto t = tasks[i];
            auto* pd = t.split == none ? nullptr : desc + t.split;
            // The second phase can run ordinary functions alongside the
            // chunks. Only split tasks have a descriptor and a part index.
            auto* part = compile_chunks && pd ? completed + t.chunk : nullptr;
            if (part) {
                if (!pd->skel_ok) continue;
                const uint32_t c = t.chunk - pd->chunk_base;
                part->par_fid = t.split;
                part->chunk_idx = c;
                part->tok_start = plan[t.job].starts[c];
                // The connecting 'else' belongs to neither standalone fragment.
                part->tok_end = c + 1 < pd->num_chunks
                    ? plan[t.job].starts[c + 1] - (pd->mode == PAR_IFCHAIN)
                    : pd->seq_end_tok;
                part->ir_off = t.offset;
            } else if (pd) {
                const auto& choice = plan[t.job];
                pd->jid = t.job;
                pd->mode = choice.mode;
                pd->skel_ok = 0;
                pd->split_lbrace = choice.left;
                pd->split_rbrace = choice.right;
                pd->seq_start_tok = choice.starts[0];
                pd->seq_end_tok = choice.right;
                pd->chunk_base = t.chunk;
                pd->num_chunks = choice.count;
                pd->skel_ir_off = t.offset;
            }
            auto& job = jobs[t.job];
#ifdef GPUCC_XE_NATIVE
            NativeStack stack;
#else
            ParserStack stack(worker.frames, sizeof(worker.frames));
#endif
            auto wave = ts;
            auto pch = pch_ts;
            wave.parser_stack = pch.parser_stack = &stack;
            sc.dscr.init();
            sc.if_jmp_sp = 0;
            for (unsigned k = 0; k < 256; ++k) sc.local_hash[k] = -1;
            const uint32_t begin = part ? part->tok_start : job.body_start;
            const uint32_t end = part ? part->tok_end : job.body_end + 1;
            Compiler fc{};
            fc.cur = TokCursor{job.func_flags & 256u ? &pch : &wave, begin, end, &sc.dscr};
            fc.wave_ts = &wave;
            fc.pch_ts = pch.d_src ? &pch : nullptr;
            fc.env = envs + job.tu_id;
            fc.a = {(pd ? fragments : ir) + t.offset, 0, t.bound, 0, false, 0};
            fc.sc = &sc;
            fc.func_sym_id = job.sym_id;
            fc.func_type_id = job.type_id;
            fc.tu_id = job.tu_id;
            if (part) fc.compile_par_chunk(*pd, *part);
            else {
                fc.par_desc = pd;
                fc.compile_function();
            }
            int32_t code = fc.err_code;
            uint32_t routine = 0;
#ifdef GPUCC_XE_NATIVE
            if (stack.failed()) code = bad_stack;
#else
            if (stack.error() != ParserStack::Error::none || stack.used()) {
                code = bad_stack;
                routine = stack.failed_routine();
            }
#endif
            if (!code && sc.dscr.field_overflow) code = FC_ERR_CAPACITY;
            if (!code && (fc.a.overflow || fc.a.pos > t.bound)) code = bad_ir;
            else if (!code && fc.cur.pos != end) code = bad_cursor;
            if (part) {
                if (code) part->abort_flag = 1;
            } else if (pd) {
                if (code) pd->skel_ok = 0;
            } else if (code) {
                job.error_code = code;
                status[t.job] = {code, fc.cur.pos, routine};
            } else {
                metadata[t.job].ir_len = fc.a.pos;
            }
        }
    }
};

} // namespace gpu::d
