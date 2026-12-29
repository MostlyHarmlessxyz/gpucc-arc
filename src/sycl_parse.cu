#ifndef GPUCC_ARCH_D_ONLY
#define GPUCC_ARCH_D_ONLY
#endif
#include "sycl_program.hpp"
#include "gpu_parse_worker.hpp"
#include "gpu_xe_dispatch.hpp"
#include "gpu_algorithms.hpp"
#ifdef GPUCC_XE_MODULES
#include "gpu_native_kernel.hpp"
extern "C" const unsigned char _binary_d1_bin_start[], _binary_d1_bin_end[];
#endif

namespace gpu::d {
namespace {
static_assert(sizeof(IrOp) == 16);

class Match;
class Plan;
class Parse;
class Stitch;
class Validate;

#ifdef GPUCC_XE_MODULES
constexpr int32_t retry_local = -101;

// A failed expression-only job has written only private scratch and its IR
// slice. Check this proof on misses, not across every token of every job.
// In particular, block-scope prototypes can publish symbols without an
// explicit extern, and a call can enter a different body via inlining.
inline bool local_retry_safe(const TokenStreamSoA& stream, const FuncJob& job, const TuEnv& env) {
    const auto& fn = env.types[job.type_id];
    if (fn.members_start > env.max_params || fn.members_count > env.max_params - fn.members_start ||
        fn.is_variadic || fn.base >= TID_VOIDPTR) return false;
    for (uint32_t p = job.body_start + 1; p < job.body_end; ++p) {
        const auto kind = stream.d_kind[p];
        if (kind == TK_INT || kind == TK_CHAR || kind == TK_FLOAT ||
            kind == TK_RETURN || kind == TK_IF || kind == TK_ELSE ||
            kind == TK_LPAREN || kind == TK_RPAREN || kind == TK_LBRACE || kind == TK_RBRACE ||
            (kind >= TK_STAR && kind <= TK_SEMI)) continue;
        if (kind != TK_IDENT || stream.d_kind[p + 1] == TK_LPAREN) return false;
        const auto hash = stream.d_val[p];
        if (hash == decl_fnv1a_cstr("__func__") || hash == decl_fnv1a_cstr("__FUNCTION__") ||
            hash == decl_fnv1a_cstr("__PRETTY_FUNCTION__")) return false;
        bool parameter = false;
        for (uint32_t i = 0; i < fn.members_count; ++i) {
            const auto& arg = env.params[fn.members_start + i];
            if (arg.type_id < TID_VOIDPTR && arg.name_hash == hash &&
                arg.name_len == stream.d_len[p] &&
                dev_streq(tu_str_ptr(env, stream.d_src, arg.name_off), arg.name_len,
                          stream.d_src + stream.d_off[p], stream.d_len[p])) {
                parameter = true;
                break;
            }
        }
        if (!parameter) return false;
    }
    return true;
}
#endif

// Match once per source stream, including inline-only helpers. Cloned PCH
// functions must not write the same cells.
void match_pairs(TokenStreamSoA stream) {
    if (!stream.total_tokens) return;
    if (!stream.d_kind || !stream.d_match)
        throw std::invalid_argument("D1 requires a structurally indexed token stream");
    KernelTimer::record(queue().parallel_for<Match>(sycl::range<1>(stream.total_tokens),
            [=](sycl::id<1> id) {
        const uint32_t p = id[0];
        const uint8_t open = stream.d_kind[p];
        if (open != TK_LPAREN && open != TK_LBRACK) return;
        const uint8_t close = open == TK_LPAREN ? TK_RPAREN : TK_RBRACK;
        uint32_t depth = 1;
        for (uint32_t i = p + 1; i < stream.total_tokens; ++i) {
            auto k = stream.d_kind[i];
            if (k == TK_EOF) break;
            if (k == open) ++depth;
            if (k == close && --depth == 0) {
                stream.d_match[p] = i;
                stream.d_match[i] = p;
                return;
            }
        }
    }));
}

// Only speculate when parsing a function cannot allocate static storage,
// emit an assembly block or introduce an implicit function declaration.
// A failed split then has no object-level effects for a retry to undo.
inline void plan_switch(const TokenStreamSoA& tokens, const FuncJob& job, SplitPlan& plan) {
    plan.count = 0;
    const auto* k = tokens.d_kind;
    const auto* match = tokens.d_match;
    const uint32_t end = job.body_end;
    uint32_t lb = 0, rb = 0;
    for (uint32_t i = job.body_start + 1; i < end; ++i) {
        const uint8_t kind = k[i];
        if (kind == TK_ASM || kind == TK_STATIC || kind == TK_STR || kind == TK_GOTO ||
            kind == TK_EXTERN || kind == TK_ATTRIBUTE || kind == TK_TYPEDEF || kind == TK_ELLIPSIS ||
            kind == TK_STRUCT || kind == TK_UNION || kind == TK_ENUM ||
            (kind >= TK_BUILTIN_MEMCPY && kind <= TK_BUILTIN_STRLEN)) return;
        if (kind == TK_IDENT) {
            if (k[i + 1] == TK_LPAREN) return;
            // These predefined identifiers also append to TU rodata.
            uint64_t name = tokens.d_val[i];
            if (name == decl_fnv1a_cstr("__func__") || name == decl_fnv1a_cstr("__FUNCTION__") ||
                name == decl_fnv1a_cstr("__PRETTY_FUNCTION__")) return;
        }
        if (kind == TK_SWITCH) {
            if (lb || k[i + 1] != TK_LPAREN || match[i + 1] >= end - 1) return;
            lb = match[i + 1] + 1;
            if (k[lb] != TK_LBRACE || (rb = match[lb]) >= end || rb <= lb) return;
        }
    }
    if (!lb || rb - lb < PAR_MIN_REGION_TOKS || (rb - lb) * 2u < job.tok_len) return;
    // A split must start at a top-level arm. Bound the number of labels
    // per chunk as well as token length for generated switches of tiny arms.
    const uint32_t target = std::max(PAR_TARGET_CHUNK_TOKS,
        (rb - lb + PAR_MAX_CHUNKS_PER_FUNC - 1) / PAR_MAX_CHUNKS_PER_FUNC);
    constexpr uint32_t max_arms = std::extent_v<decltype(ParChunkResult::ret_patches)>;
    uint32_t count = 0, arms = 0;
    for (uint32_t p = lb + 1; p < rb; ++p) {
        if (k[p] == TK_LBRACE || k[p] == TK_LPAREN || k[p] == TK_LBRACK) {
            if (match[p] <= p || match[p] >= rb) return;
            p = match[p];
        } else if (k[p] == TK_CASE || k[p] == TK_DEFAULT) {
            if (!count || p - plan.starts[count - 1] >= target || arms == max_arms) {
                if (count == PAR_MAX_CHUNKS_PER_FUNC) return;
                plan.starts[count++] = p;
                arms = 0;
            }
            ++arms;
        }
    }
    if (count >= 2) {
        plan.left = lb;
        plan.right = rb;
        plan.count = count;
    }
}

inline bool is_branch(const IrOp& op) { return op.op == IR_JMP || op.op == IR_JCC; }

// The skeleton owns the outer control flow and its stack layout. Branches
// within each fragment are relative to that fragment until this pass.
inline bool stitch(const ParFuncDesc& pd, const ParChunkResult* chunks,
                   const IrOp* fragments, IrOp* dst, IrFuncMeta& result, uint32_t limit) {
    if (!pd.skel_ok || pd.skel_num_gotos || pd.suffix_skel_pos > pd.skel_ir_len ||
        pd.hole_ir_pos + 3 != pd.suffix_skel_pos || pd.sw_j_disp >= pd.hole_ir_pos ||
        pd.frame_imm_at >= pd.hole_ir_pos) return false;
    uint32_t base[PAR_MAX_CHUNKS_PER_FUNC];
    int32_t frame = pd.skel_frame_used;
    uint32_t pos = pd.hole_ir_pos;
    uint32_t def = none;
    for (uint32_t c = 0; c < pd.num_chunks; ++c) {
        const auto& part = chunks[pd.chunk_base + c];
        if (part.abort_flag || part.err_code || part.num_gotos || part.num_exits ||
            (part.num_conts && !pd.has_outer_loop) || pos > limit || part.ir_len > limit - pos)
            return false;
        frame = std::max(frame, part.frame_used);
        base[c] = pos;
        if (part.default_pos >= 0) {
            if (def != none) return false;
            def = pos + uint32_t(part.default_pos);
        }
        for (uint32_t i = 0; i < part.ir_len; ++i) {
            auto op = fragments[part.ir_off + i];
            if (is_branch(op) && op.imm != none) op.imm += base[c];
            dst[pos++] = op;
        }
    }

    X64IrRec out{dst, pos, limit, 0, false, 0};
    const uint32_t after = out.jmp_rel32();
    const uint32_t dispatch = out.pos;
    out.mov_rm64(RAX, RBP, pd.sw_expr_slot);
    for (uint32_t c = 0; c < pd.num_chunks; ++c) {
        const auto& part = chunks[pd.chunk_base + c];
        for (uint32_t i = 0; i < part.num_cases; ++i) {
            const auto& arm = part.cases[i];
            if (arm.val >= INT32_MIN && arm.val <= INT32_MAX) out.cmp_ri64(RAX, int32_t(arm.val));
            else { out.mov_ri64(RCX, uint64_t(arm.val)); out.cmp_rr64(RAX, RCX); }
            out.patch_branch(out.jcc_rel32(CC_E), base[c] + arm.target_pos);
        }
    }
    if (def != none) out.patch_branch(out.jmp_rel32(), def);
    const uint32_t suffix = out.pos;
    const uint32_t tail = pd.skel_ir_len - pd.suffix_skel_pos;
    if (out.overflow || suffix > limit || tail > limit - suffix) return false;
    out.patch_branch(after, suffix);
    auto shift = [&](uint32_t p) {
        return p >= pd.suffix_skel_pos ? suffix + (p - pd.suffix_skel_pos) : p;
    };
    for (uint32_t i = 0; i < pd.skel_ir_len; ++i) {
        if (i >= pd.hole_ir_pos && i < pd.suffix_skel_pos) continue;
        auto op = fragments[pd.skel_ir_off + i];
        if (is_branch(op) && op.imm != none) op.imm = shift(uint32_t(op.imm));
        dst[shift(i)] = op;
    }
    dst[pd.sw_j_disp].imm = dispatch;
    dst[pd.frame_imm_at].imm = (uint32_t(frame) + 15) & ~15u;
    for (uint32_t c = 0; c < pd.num_chunks; ++c) {
        auto& part = chunks[pd.chunk_base + c];
        for (uint32_t i = 0; i < part.num_breaks; ++i)
            dst[base[c] + part.break_patches[i]].imm = suffix;
        for (uint32_t i = 0; i < part.num_rets; ++i)
            dst[base[c] + part.ret_patches[i]].imm = shift(pd.skel_epi_pos);
        for (uint32_t i = 0; i < part.num_conts; ++i)
            dst[base[c] + part.cont_patches[i]].imm = shift(pd.skel_cont_pos);
    }
    result.ir_len = suffix + tail;
    return true;
}

inline uint32_t ir_bound(uint32_t tokens) {
    return checked_offset(align_up(checked_add(checked_mul(tokens, 6), 1536), 16), INT32_MAX);
}

void reject(const FuncJob& job, const Failure& failure) {
    std::string msg = "D1 TU " + std::to_string(job.tu_id) + " function " +
                      std::to_string(job.sym_id) + " at token " + std::to_string(failure.token);
    switch (failure.code) {
        case bad_stack: throw MemoryError(msg + " parser stack failed in routine " + std::to_string(failure.routine));
        case bad_capacity: throw MemoryError(msg + " exhausted translation unit storage");
        case bad_ir: throw MemoryError(msg + " exhausted IR storage");
        case FC_ERR_CAPACITY: throw MemoryError(msg + " exhausted a function parser table");
        case FC_ERR_DEPTH: throw MemoryError(msg + " exceeded the parser depth limit");
        case FC_ERR_JUMP: throw std::runtime_error(msg + " unresolved jump target");
        case bad_cursor: throw std::runtime_error(msg + " incomplete function parse");
        case bad_target: throw std::runtime_error(msg + " unresolved IR branch");
        case bad_delimiter: throw std::runtime_error(msg + " unmatched delimiter");
        default: throw std::runtime_error(msg + " parse error " + std::to_string(failure.code));
    }
}

} // namespace

void Program::parse(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
                    uint32_t n, uint32_t functions, bool allow_native) {
    capacity = 0;
    sort_ms = 0;
    if (!functions) return;
    if (!n || batch.envs.capacity() < n || batch.jobs.capacity() < functions)
        throw std::invalid_argument("D1 missing declaration or job storage");
    auto* jobs = batch.jobs.data();
    auto* envs = batch.envs.data();
    std::vector<FuncJob> host(functions);
    gpu::memcpy(host.data(), jobs, checked_bytes<FuncJob>(functions));
    std::vector<IrFuncMeta> layout(functions);
    size_t total = 0;
    for (uint32_t j = 0; j < functions; ++j) {
        const auto& job = host[j];
        const auto& stream = job.func_flags & 256u ? pch_ts : ts;
        if (job.error_code) reject(job, {job.error_code, job.body_start, 0});
        if (job.tu_id >= n || job.body_end <= job.body_start || job.body_end >= stream.total_tokens ||
            job.tok_len != job.body_end - job.body_start + 1)
            reject(job, {bad_job, job.body_start, 0});
        layout[j].ir_off = checked_offset(total);
        total = checked_add(total, ir_bound(job.tok_len));
    }
    checked_offset(total, INT32_MAX);
    auto* ir = ops.ensure(total);
    auto* metadata = meta.ensure(functions);
    gpu::memcpy(metadata, layout.data(), checked_bytes<IrFuncMeta>(functions));
    auto* sorted = order.ensure(functions);
    match_pairs(ts);
    match_pairs(pch_ts);

    DeviceBuffer<Failure> errors;
    auto* status = errors.ensure(functions);
    DeviceBuffer<SplitPlan> plans;
    auto* plan = plans.ensure(functions);
    DeviceBuffer<uint32_t> sorter;
    auto* lengths = sorter.ensure(checked_mul(functions, 3));
    auto* ordinals = lengths + functions;
    auto* sorted_lengths = ordinals + functions;
    KernelTimer::record(queue().parallel_for<Plan>(sycl::range<1>(functions), [=](sycl::id<1> id) {
        const uint32_t j = id[0];
        const auto& job = jobs[j];
        const auto& stream = job.func_flags & 256u ? pch_ts : ts;
        const auto& env = envs[job.tu_id];
        status[j] = {};
        ordinals[j] = j;
        lengths[j] = job.tok_len;
        plan[j] = {};
        if (job.sym_id >= env.num_syms || job.type_id >= env.num_types ||
            env.types[job.type_id].kind != TY_FUNC ||
            stream.d_kind[job.body_start] != TK_LBRACE || stream.d_kind[job.body_end] != TK_RBRACE) {
            status[j] = {bad_job, job.body_start, 0};
            return;
        }
        for (uint32_t i = job.body_start; i <= job.body_end; ++i) {
            const uint8_t kind = stream.d_kind[i];
            if (kind != TK_LPAREN && kind != TK_LBRACK && kind != TK_RPAREN &&
                kind != TK_RBRACK && kind != TK_LBRACE && kind != TK_RBRACE) continue;
            const uint32_t partner = stream.d_match[i];
            if (partner < job.body_start || partner > job.body_end || stream.d_match[partner] != i) {
                status[j] = {bad_delimiter, i, 0};
                return;
            }
        }
        if (job.tok_len >= PAR_MIN_FUNC_TOKS) plan_switch(stream, job, plan[j]);
    }));
    std::vector<uint32_t> ids(functions);
    {
        AlgorithmScratch scratch;
        KernelTimer sort_timer;
        radix_sort_pairs(queue(), scratch, lengths, sorted_lengths, ordinals, sorted, functions, 0, 32, true);
        gpu::memcpy(ids.data(), sorted, checked_bytes<uint32_t>(functions));
        sort_ms = sort_timer.finish();
    }
    sorter.release();
    std::vector<SplitPlan> choices(functions);
    std::vector<Failure> failed(functions);
    const size_t status_bytes = checked_bytes<Failure>(functions);
    auto check = [&] {
        for (uint32_t j = 0; j < functions; ++j)
            if (failed[j].code) reject(host[j], failed[j]);
    };
    gpu::memcpy(failed.data(), status, status_bytes);
    check();
    gpu::memcpy(choices.data(), plan, checked_bytes<SplitPlan>(functions));
    // Transfer token boundaries, not the large state snapshots and patch
    // tables. Each worker initializes the descriptor it owns on the device.
    std::vector<Task> primary, chunks, retry;
    std::vector<uint32_t> split;
    size_t temporary = 0;
    for (uint32_t j : ids) {
        const auto& job = host[j];
        const auto& choice = choices[j];
        const auto bound = ir_bound(job.tok_len);
        if (!choice.count || split.size() == PAR_MAX_FUNCS) {
            primary.push_back({j, none, none, layout[j].ir_off, bound});
            continue;
        }
        const uint32_t si = checked_offset(split.size());
        split.push_back(j);
        primary.push_back({j, si, checked_offset(chunks.size()), checked_offset(temporary), bound});
        temporary = checked_add(temporary, bound);
        for (uint32_t c = 0; c < choice.count; ++c) {
            const uint32_t end = c + 1 < choice.count ? choice.starts[c + 1] : choice.right;
            uint32_t amount = ir_bound(end - choice.starts[c]);
            chunks.push_back({j, si, checked_offset(chunks.size()), checked_offset(temporary), amount});
            temporary = checked_add(temporary, amount);
        }
    }

    DeviceBuffer<ParFuncDesc> descriptors;
    DeviceBuffer<ParChunkResult> parts;
    DeviceBuffer<IrOp> scratch_ir;
    DeviceBuffer<Task> list;
    DeviceBuffer<uint8_t> needs_retry;
    auto* redo = needs_retry.ensure(split.size());
    auto* desc = descriptors.ensure(split.size());
    auto* completed = parts.ensure(chunks.size());
    auto* fragments = scratch_ir.ensure(checked_offset(temporary, INT32_MAX));
    const size_t max_tasks = std::max(primary.size(), chunks.size());
    auto* tasks = list.ensure(max_tasks);
    const size_t workers = worker_count(max_tasks, 1, 8, 0, sizeof(ParseWorker));
    DeviceBuffer<ParseWorker> storage;
    auto* pool = storage.ensure(workers);

    // Each phase receives only ready tasks. Queue order publishes the
    // skeleton snapshots before the first chunk reads one.
#ifdef GPUCC_XE_MODULES
    const bool native = allow_native && native_parser(true);
#else
    constexpr bool native = false;
#endif
    auto submit = [&](const std::vector<Task>& work, bool compile_chunks, bool use_native) {
        if (work.empty()) return;
        const size_t count = work.size(), active = std::min(count, workers);
        gpu::memcpy(tasks, work.data(), checked_bytes<Task>(count));
        ParseWork batch_work{ts, pch_ts, envs, jobs, ir, fragments, metadata, pool, tasks, plan,
                             desc, completed, status, count, active, compile_chunks};
#ifdef GPUCC_XE_MODULES
        if (use_native) {
            static const NativeKernel kernel(_binary_d1_bin_start, _binary_d1_bin_end - _binary_d1_bin_start,
                                             "gpucc_d1");
            kernel.run(batch_work, scalar_groups(active));
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-D1] native workers=%zu tasks=%zu\n", active, count);
            return;
        }
#endif
        KernelTimer::record(queue().parallel_for<Parse>(sycl::nd_range<1>(scalar_groups(active), 1),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(8)]] {
            run_scalar_group(item.get_group_linear_id(), batch_work);
        }));
    };
    submit(primary, false, native);
    if (!chunks.empty()) {
        submit(chunks, true, native);
        KernelTimer::record(queue().parallel_for<Stitch>(sycl::range<1>(split.size()),
                [=](sycl::id<1> id) {
            const auto& pd = desc[id[0]];
            auto& fm = metadata[pd.jid];
            uint32_t limit = (jobs[pd.jid].tok_len * 6u + 1536u + 15u) & ~15u;
            redo[id[0]] = !stitch(pd, completed, fragments, ir + fm.ir_off, fm, limit);
        }));
        std::vector<uint8_t> redo_host(split.size());
        gpu::memcpy(redo_host.data(), redo, redo_host.size());
        for (size_t i = 0; i < split.size(); ++i) if (redo_host[i]) {
            uint32_t j = split[i];
            retry.push_back({j, none, none, layout[j].ir_off, ir_bound(host[j].tok_len)});
        }
        submit(retry, false, native);
    }
    auto validate = [&](bool speculative) {
        KernelTimer::record(queue().parallel_for<Validate>(sycl::range<1>(functions), [=](sycl::id<1> id) {
            const uint32_t j = id[0];
            auto& job = jobs[j];
            const auto& e = envs[job.tu_id];
#ifdef GPUCC_XE_MODULES
            if (speculative && status[j].code == bad_stack) {
                const auto& stream = job.func_flags & 256u ? pch_ts : ts;
                if (local_retry_safe(stream, job, e)) {
                    job.error_code = 0;
                    status[j].code = retry_local;
                }
            }
#endif
            if (status[j].code) return;
            auto& fm = metadata[j];
            if (e.num_types > e.max_types || e.num_fields > e.max_fields ||
                e.num_params > e.max_params || e.num_syms > e.max_syms ||
                e.rodata_size > e.rodata_cap || e.data_size > e.data_cap || e.bss_size > INT32_MAX ||
                e.num_data_relocs > e.max_data_relocs || e.synth_used > e.synth_cap ||
                e.asm_text_used > e.asm_text_cap || e.num_custom_secs > e.max_custom_secs ||
                e.num_cdata_items > e.max_cdata_items) job.error_code = bad_capacity;
            if (!fm.ir_len) job.error_code = bad_ir;
            for (uint32_t i = 0; i < fm.ir_len && !job.error_code; ++i) {
                auto op = ir[fm.ir_off + i];
                if (is_branch(op) && op.imm >= fm.ir_len) job.error_code = bad_target;
            }
            if (job.error_code) status[j] = {job.error_code, job.body_start, 0};
        }));
        gpu::memcpy(failed.data(), status, status_bytes);
    };
    validate(native);
#ifdef GPUCC_XE_MODULES
    if (native) {
        std::vector<Task> local;
        for (uint32_t j : ids) {
            if (failed[j].code == bad_stack) throw RetryParse{};
            if (failed[j].code != retry_local) continue;
            local.push_back({j, none, none, layout[j].ir_off, ir_bound(host[j].tok_len)});
            failed[j] = {};
        }
        if (!local.empty()) {
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-D1] native stack limit, retrying %zu of %u functions\n",
                             local.size(), functions);
            gpu::memcpy(status, failed.data(), status_bytes);
            submit(local, false, false);
            validate(false);
        }
    }
#endif
    check();
    capacity = uint32_t(total);
    if (std::getenv("GPUCC_TRACE"))
        std::fprintf(stderr, "[TRACE-D1] functions=%u workers=%zu IR capacity=%u switches=%zu chunks=%zu retries=%zu\n",
                     functions, workers, capacity, split.size(), chunks.size(), retry.size());
}

} // namespace gpu::d
