#ifndef GPUCC_ARCH_D_ONLY
#define GPUCC_ARCH_D_ONLY
#endif
#include "sycl_d.hpp"
#include <gpu_func_codegen.cuh>
#include "gpu_algorithms.hpp"

namespace gpu::direct {

class Compact;
class Compile;

struct alignas(16) Worker {
    unsigned char frames[256 * 1024];
    FuncScratch scratch;
};

enum Error : int32_t {
    bad_job = -90, incomplete = -91, bad_stack = -92, unsupported_asm = -93,
    bad_delimiter = -95, bad_output = -98
};

// The structural index already matched braces. Direct compilation owns
// disjoint bodies, so it can use the other match entries as a linked stack.
inline int32_t prepare_body(const TokenStreamSoA& ts, const FuncJob& job) {
    const auto* kinds = ts.d_kind;
    auto* match = ts.d_match;
    if (job.body_end >= ts.total_tokens || job.body_start >= job.body_end ||
        kinds[job.body_start] != TK_LBRACE || match[job.body_start] != job.body_end ||
        job.body_end - job.body_start + 1 != job.tok_len) return bad_job;
    uint32_t top = UINT32_MAX;
    for (uint32_t i = job.body_start + 1; i < job.body_end; ++i) {
        const uint8_t k = kinds[i];
        if (k == TK_ASM) return unsupported_asm;
        if (k == TK_LPAREN || k == TK_LBRACK) {
            match[i] = top;
            top = i;
        } else if (k == TK_RPAREN || k == TK_RBRACK) {
            if (top == UINT32_MAX || kinds[top] != (k == TK_RPAREN ? TK_LPAREN : TK_LBRACK))
                return bad_delimiter;
            const uint32_t open = top;
            top = match[open];
            match[open] = i;
            match[i] = open;
        }
    }
    return top == UINT32_MAX ? 0 : bad_delimiter;
}

inline int32_t compile_one(TokenStreamSoA ts, TuEnv& env, FuncJob& job, Worker& worker,
                           uint8_t* code, uint32_t code_cap, RelocRec* relocs, uint32_t reloc_cap) {
    if (job.error_code) return job.error_code;
    if (job.sym_id >= env.max_syms || job.type_id >= env.max_types ||
        env.types[job.type_id].kind != TY_FUNC) return bad_job;
    const int32_t error = prepare_body(ts, job);
    if (error) return error;
    ParserStack stack(worker.frames, sizeof(worker.frames));
    ts.parser_stack = &stack;
    auto& sc = worker.scratch;
    sc.dscr.init();
    sc.if_jmp_sp = 0;
    for (uint32_t i = 0; i < 256; ++i) sc.local_hash[i] = -1;
    FuncCompilerT<X64Asm> fc{};
    fc.cur = TokCursor{&ts, job.body_start, job.body_end + 1, &sc.dscr};
    fc.wave_ts = &ts;
    fc.env = &env;
    fc.sc = &sc;
    fc.tu_id = job.tu_id;
    fc.func_sym_id = job.sym_id;
    fc.func_type_id = job.type_id;
    fc.a = {code + job.code_off, 0, code_cap, relocs + job.reloc_off, 0, reloc_cap, false};
    fc.compile_function();
    if (stack.error() != ParserStack::Error::none || stack.used()) return bad_stack;
    if (fc.err_code) return fc.err_code;
    if (sc.dscr.field_overflow) return FC_ERR_CAPACITY;
    if (fc.cur.pos != job.body_end + 1) return incomplete;
    if (fc.a.overflow || !fc.a.pos || fc.a.pos > code_cap || fc.a.num_relocs > reloc_cap)
        return bad_output;
    job.code_len = fc.a.pos;
    job.reloc_count = fc.a.num_relocs;
    return 0;
}

static std::string stage(GpuArchMode mode) {
    return std::string("Arch ") + char('A' + mode);
}

static void reject(GpuArchMode mode, uint32_t index, const FuncJob& job) {
    const auto where = stage(mode) + " TU " + std::to_string(job.tu_id) + " function " +
                       std::to_string(index) + " (symbol " + std::to_string(job.sym_id) + ") ";
    switch (job.error_code) {
        case bad_stack: throw MemoryError(where + "parser stack exhausted");
        case bad_output: throw MemoryError(where + "machine code or relocation slice exhausted");
        case FC_ERR_CAPACITY: throw MemoryError(where + "function parser table exhausted");
        case FC_ERR_DEPTH: throw MemoryError(where + "parser depth limit exceeded");
        case FC_ERR_JUMP: throw std::runtime_error(where + "unresolved jump target");
        case unsupported_asm: throw std::runtime_error(where + "inline assembly requires --arch=D");
        case bad_delimiter: throw std::runtime_error(where + "unmatched delimiter");
        case incomplete: throw std::runtime_error(where + "incomplete function parse");
        default: throw std::runtime_error(where + "code generation error " + std::to_string(job.error_code));
    }
}

struct Plan {
    DeviceBuffer<uint64_t> spans;
    DeviceBuffer<uint32_t> order;
    DeviceBuffer<uint32_t> status, sorting;
    uint32_t functions = 0;
    size_t code_size = 0, reloc_count = 0;
    bool sorted = false;

    // Keep the ELF jobs in TU/source order. Only C uses a separate
    // length-sorted schedule. Like the CUDA experiments, emit all definitions.
    void build(GpuArchMode mode, d::Batch& batch, TuDesc* tus, uint32_t n, AlgorithmScratch& scratch) {
        functions = 0;
        code_size = 0;
        reloc_count = 0;
        sorted = false;
        auto& q = queue();
        auto* counts = batch.counts.data();
        checked_offset(checked_mul(n, batch.job_cap));
        exclusive_scan(q, scratch, counts, counts, size_t(n) + 1);
        gpu::memcpy(&functions, counts + n, sizeof(functions));
        const uint32_t stride = batch.job_cap;
        const auto* raw = batch.raw.data();
        auto* jobs = batch.jobs.ensure(functions);
        auto* envs = batch.envs.data();
        auto* bad = status.ensure(1);
        q.fill(bad, UINT32_MAX, 1);
        const bool sort = mode == ARCH_C_FUNC_DIRECT && functions;
        auto* keys = sort ? sorting.ensure(checked_mul(functions, 3)) : nullptr;
        const size_t slots = size_t(functions) + 1;
        auto* bytes = spans.ensure(checked_mul(slots, 2));
        auto* reloc = bytes + slots;
        q.fill(bytes + functions, uint64_t(0), 1);
        q.fill(reloc + functions, uint64_t(0), 1);
        KernelTimer::record(q.parallel_for<Compact>(sycl::nd_range<1>(size_t(n) * 64, 64),
                [=](sycl::nd_item<1> it) {
            const uint32_t t = it.get_group_linear_id(), lane = it.get_local_linear_id();
            const uint32_t start = counts[t], count = counts[t + 1] - start;
            if (!lane) {
                tus[t].func_start = start;
                tus[t].func_count = count;
                if (envs[t].num_top_asms) device_atomic(*bad).fetch_min(t);
            }
            for (uint32_t i = lane; i < count; i += 64) {
                const uint32_t j = start + i;
                const auto job = raw[size_t(t) * stride + i];
                jobs[j] = job;
                // Same per-token estimates as CUDA. Scan in 64 bits before
                // narrowing to the 32-bit code and relocation offsets.
                bytes[j] = (uint64_t(job.tok_len) * 28 + 4096 + 15) & ~uint64_t(15);
                reloc[j] = job.tok_len / 2 + 256;
                if (keys) {
                    keys[j] = job.tok_len;
                    keys[slots - 1 + j] = j;
                }
            }
        }));
        uint32_t failed;
        gpu::memcpy(&failed, bad, sizeof(failed));
        if (failed != UINT32_MAX)
            throw std::runtime_error(stage(mode) + " TU " + std::to_string(failed) +
                                     " file-scope assembly requires --arch=D");
        if (!functions) return;
        exclusive_scan(q, scratch, bytes, bytes, slots);
        exclusive_scan(q, scratch, reloc, reloc, slots);
        gpu::memcpy(&code_size, bytes + functions, sizeof(code_size));
        gpu::memcpy(&reloc_count, reloc + functions, sizeof(reloc_count));
        if (code_size > UINT32_MAX || reloc_count > UINT32_MAX)
            throw MemoryError(stage(mode) + " code or relocation offsets exceed 32 bits");
        if (sort) {
            radix_sort_pairs(q, scratch, keys, keys + size_t(functions) * 2, keys + functions,
                             order.ensure(functions), functions, 0, 32, true);
            sorted = true;
        }
    }
};

struct Workspace {
    d::Batch batch;
    d::EmitScratch emit_scratch;
    Plan plan;
    DeviceBuffer<uint8_t> text;
    DeviceBuffer<RelocRec> relocs;
    DeviceBuffer<uint32_t> status;
    DeviceBuffer<Worker> storage;
    AlgorithmScratch scratch;
};

static std::unique_ptr<Workspace> workspace;

static void generate(GpuArchMode mode, const TokenStreamSoA& ts, const TuDesc* tus, uint32_t n,
                     Workspace& ws, uint8_t* code, RelocRec* relocs) {
    auto& batch = ws.batch;
    const auto& plan = ws.plan;
    const uint32_t functions = plan.functions;
    if (!functions) return;
    const auto* bytes = plan.spans.data();
    const auto* positions = bytes + size_t(functions) + 1;
    const auto* order = plan.sorted ? plan.order.data() : nullptr;
    auto* envs = batch.envs.data();
    auto* jobs = batch.jobs.data();
    auto* first = ws.status.ensure(1);
    queue().fill(first, UINT32_MAX, 1);
    // A assigns a whole TU to one item. B assigns it to a full subgroup,
    // and C assigns each item one function from the descending length order.
    constexpr size_t width = 16;
    const size_t lanes = mode == ARCH_B_TU_WARP ? width : 1;
    const size_t tasks = order ? functions : n;
    const size_t groups = worker_count(tasks, lanes, width, 0, sizeof(Worker) * lanes, false,
                                       checked_bytes<Worker>(ws.storage.capacity()));
    auto* pool = ws.storage.ensure(checked_mul(groups, lanes));
    KernelTimer::record(queue().parallel_for<Compile>(sycl::nd_range<1>(groups * lanes, lanes),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto& worker = pool[it.get_global_linear_id()];
        auto& sc = worker.scratch;
        sc.memo_epoch = sc.cache_epoch = 0;
        for (unsigned i = 0; i < 256; ++i) sc.const_memo[i].epoch = 0;
        for (unsigned i = 0; i < 64; ++i) sc.sym_cache[i].epoch = sc.field_cache[i].pad = 0;
        for (size_t task = it.get_group_linear_id(); task < tasks; task += groups) {
            const uint32_t start = order ? order[task] : tus[task].func_start;
            const uint32_t count = order ? 1 : tus[task].func_count;
            for (size_t i = it.get_local_linear_id(); i < count; i += lanes) {
                const uint32_t j = start + i;
                auto& job = jobs[j];
                job.code_off = uint32_t(bytes[j]);
                job.reloc_off = uint32_t(positions[j]);
                job.error_code = compile_one(ts, envs[job.tu_id], job, worker, code,
                        uint32_t(bytes[j + 1] - bytes[j]), relocs, uint32_t(positions[j + 1] - positions[j]));
                if (job.error_code) device_atomic(*first).fetch_min(j);
            }
        }
    }));
    uint32_t failed;
    gpu::memcpy(&failed, first, sizeof(failed));
    if (failed != UINT32_MAX) {
        FuncJob job;
        gpu::memcpy(&job, jobs + failed, sizeof(job));
        reject(mode, failed, job);
    }
    if (std::getenv("GPUCC_TRACE"))
        std::fprintf(stderr, "[TRACE-%c] tus=%u functions=%u groups=%zu items/group=%zu sorted=%u\n",
                     'A' + mode, n, functions, groups, lanes, order ? 1u : 0u);
}

static void run(GpuArchMode mode, const TokenStreamSoA& ts, TuDesc* tus, uint32_t n,
                CompileProfile& prof, CompiledObjResult& out) {
    if (!workspace) workspace = std::make_unique<Workspace>();
    auto& ws = *workspace;
    {
        KernelTimer timer;
        ws.batch.declare(ts, tus, n, CF_NONE);
        prof.gpu_decl_pass_ms = timer.finish();
    }
    {
        KernelTimer timer;
        ws.plan.build(mode, ws.batch, tus, n, ws.scratch);
        prof.total_funcs = ws.plan.functions;
        prof.gpu_func_sort_ms = timer.finish();
    }
    {
        KernelTimer timer;
        generate(mode, ts, tus, n, ws, ws.text.ensure(ws.plan.code_size),
                 ws.relocs.ensure(ws.plan.reloc_count));
        prof.gpu_func_parse_ir_ms = timer.finish();
    }
    d::emit(ws.batch, ts, {}, tus, n, prof.total_funcs, ws.text.data(), ws.relocs.data(),
            out, prof, ws.emit_scratch);
}

} // namespace gpu::direct

void gpu_arch_abc_release_pool() {
    gpu::direct::workspace.reset();
    gpu::d::release_native_decl_args();
}

void gpu_run_backend_arch_a(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n,
                            CompileProfile& prof, CompiledObjResult& out) {
    gpu::direct::run(ARCH_A_TU_THREAD, ts, tus, n, prof, out);
}

void gpu_run_backend_arch_b(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n,
                            CompileProfile& prof, CompiledObjResult& out) {
    gpu::direct::run(ARCH_B_TU_WARP, ts, tus, n, prof, out);
}

void gpu_run_backend_arch_c(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n,
                            CompileProfile& prof, CompiledObjResult& out) {
    gpu::direct::run(ARCH_C_FUNC_DIRECT, ts, tus, n, prof, out);
}
