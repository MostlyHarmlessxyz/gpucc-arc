#pragma once
#include "sycl_program.hpp"
#include "gpu_alias.cuh"

namespace gpu::d::post {

class Seed;
class IndexJobs;
class Expand;
class Finalize;

// One word per TU-local symbol. Bits above the three traversal flags hold
// job index + 1, or zero for symbols without a function body. Only Finalize
// writes the final reference flags back to SymRec.
constexpr uint32_t live = 1, referenced = 2, real_asm = 4;
constexpr uint32_t shift = 3, group_size = 128;

struct Progress {
    uint32_t tail, bad_tu, bad_job;
};

inline bool symbol_operand(const IrOp& op) {
    return op.op == IR_CALL_SYM || op.op == IR_MOV_RIP_GOT || op.op == IR_MOV_SYM_32S ||
           (op.op == IR_LEA_RIP_RELOC && op.r2 == REL_SYM);
}

inline uint32_t frontier(const Progress* status) {
    Progress p;
    gpu::memcpy(&p, status, sizeof(p));
    if (p.bad_tu)
        throw std::runtime_error("invalid post-IR symbol table or relocation in TU " +
                                 std::to_string(p.bad_tu - 1));
    if (p.bad_job)
        throw std::runtime_error("invalid post-IR function or symbol operand in job " +
                                 std::to_string(p.bad_job - 1));
    return p.tail;
}

} // namespace gpu::d::post

namespace gpu::d {

// D1b follows symbolic edges left in the emitted IR after inlining. Keep
// job indices and TU ranges stable for register allocation and ELF layout.
inline void post_ir(Batch& batch, Program& prog, uint32_t tus, uint32_t jobs, EmitScratch& scratch) {
    if (batch.envs.capacity() < tus || batch.jobs.capacity() < jobs ||
        prog.meta.capacity() < jobs || prog.ops.capacity() < prog.capacity || (!tus && jobs))
        throw std::invalid_argument("missing post-IR storage");
    if (!tus) return;
    checked_offset(jobs, UINT32_MAX >> post::shift);
    const uint32_t stride = batch.sym_cap;
    const size_t cells = checked_mul(tus, stride);
    auto* envs = batch.envs.data();
    auto* functions = batch.jobs.data();
    auto* meta = prog.meta.data();
    const auto* ops = prog.ops.data();
    const uint32_t limit = prog.capacity;
    auto* map = scratch.symbol_map.ensure(cells);
    auto* frontier = scratch.frontier.ensure(jobs);
    auto* status = scratch.progress.ensure(1);
    auto& q = queue();
    q.memset(status, 0, sizeof(*status));
    if (cells) q.fill(map, 0u, cells);
    const sycl::nd_range<1> groups(size_t(tus) * post::group_size, post::group_size);

    KernelTimer::record(q.parallel_for<post::Seed>(groups, [=](sycl::nd_item<1> it) {
        const uint32_t tu = it.get_group_linear_id(), lane = it.get_local_linear_id();
        const auto& env = envs[tu];
        if (env.num_syms > stride || env.num_syms > env.max_syms || (env.num_syms && !env.syms) ||
            env.num_data_relocs > env.max_data_relocs || (env.num_data_relocs && !env.data_relocs)) {
            if (!lane) device_atomic(status->bad_tu).fetch_max(tu + 1);
            return;
        }
        const size_t row = size_t(tu) * stride;
        for (size_t i = lane; i < env.num_data_relocs; i += post::group_size) {
            const auto& reloc = env.data_relocs[i];
            if (reloc.target_kind != REL_SYM) continue;
            if (reloc.target_id >= env.num_syms) device_atomic(status->bad_tu).fetch_max(tu + 1);
            else device_atomic(map[row + reloc.target_id]).fetch_or(post::referenced);
        }
        for (size_t i = lane; i < env.num_syms; i += post::group_size) {
            const auto& sym = env.syms[i];
            if (!sym.is_alias || !sym.alias_len) continue;
            const char* base = (sym.alias_off & 0x80000000u) ? env.synth_names :
                               (sym.alias_off & 0x40000000u) ? env.pch_src : env.wave_src;
            if (!base || !env.sym_hash) {
                device_atomic(status->bad_tu).fetch_max(tu + 1);
                continue;
            }
            int32_t target = tu_alias_target(env, env.wave_src, sym);
            if (target >= 0 && uint32_t(target) < env.num_syms)
                device_atomic(map[row + target]).fetch_or(post::referenced);
        }
    }));
    if (jobs) {
        KernelTimer::record(q.parallel_for<post::IndexJobs>(sycl::range<1>(jobs), [=](sycl::id<1> id) {
            const uint32_t j = id[0];
            const auto& f = functions[j];
            const auto& fm = meta[j];
            if (f.tu_id >= tus || fm.ir_off > limit || fm.ir_len > limit - fm.ir_off) {
                device_atomic(status->bad_job).fetch_max(j + 1);
                return;
            }
            const auto& env = envs[f.tu_id];
            if (f.sym_id >= env.num_syms || f.sym_id >= stride || f.sym_id >= env.max_syms || !env.syms) {
                device_atomic(status->bad_job).fetch_max(j + 1);
                return;
            }
            const auto& sym = env.syms[f.sym_id];
            auto cell = device_atomic(map[size_t(f.tu_id) * stride + f.sym_id]);
            const bool root = (f.func_flags & 32u) || (env.num_top_asms && !(f.func_flags & 1u)) ||
                              sym.linkage != LINK_STATIC || (sym.is_referenced & 6u) ||
                              (cell.load() & post::referenced);
            uint32_t old = cell.fetch_or(((j + 1u) << post::shift) | (root ? post::live : 0u));
            if (old >> post::shift) device_atomic(status->bad_job).fetch_max(j + 1);
            else if (root) frontier[device_atomic(status->tail).fetch_add(1u)] = j;
        }));
    }

    // Each job enters the frontier at most once. The in-order queue publishes
    // all entries before the next expansion, even with a single resident group.
    uint32_t head = 0, end = post::frontier(status);
    while (head < end) {
        const sycl::nd_range<1> active(size_t(end - head) * post::group_size, post::group_size);
        KernelTimer::record(q.parallel_for<post::Expand>(active, [=](sycl::nd_item<1> it) {
            const uint32_t j = frontier[head + it.get_group_linear_id()];
            const auto& f = functions[j];
            const auto& fm = meta[j];
            const uint32_t count = envs[f.tu_id].num_syms;
            auto* entries = map + size_t(f.tu_id) * stride;
            bool assembly = false;
            for (size_t i = it.get_local_linear_id(); i < fm.ir_len; i += post::group_size) {
                const IrOp& op = ops[fm.ir_off + i];
                if (op.op == IR_INLINE_ASM) assembly = true;
                if (!post::symbol_operand(op)) continue;
                if (op.imm >= count) {
                    device_atomic(status->bad_job).fetch_max(j + 1);
                    continue;
                }
                uint32_t old = device_atomic(entries[op.imm]).fetch_or(post::live | post::referenced);
                if (!(old & post::live) && (old >> post::shift)) {
                    uint32_t pos = device_atomic(status->tail).fetch_add(1u);
                    frontier[pos] = (old >> post::shift) - 1;
                }
            }
            const bool any_asm = sycl::any_of_group(it.get_group(), assembly);
            if (any_asm && !it.get_local_linear_id())
                device_atomic(entries[f.sym_id]).fetch_or(post::real_asm);
        }));
        head = end;
        end = post::frontier(status);
    }

    gpu::wait(KernelTimer::record(q.parallel_for<post::Finalize>(groups, [=](sycl::nd_item<1> it) {
        const uint32_t tu = it.get_group_linear_id(), lane = it.get_local_linear_id();
        auto& env = envs[tu];
        bool assembly = false;
        for (size_t s = lane; s < env.num_syms; s += post::group_size) {
            const uint32_t entry = map[size_t(tu) * stride + s];
            auto& sym = env.syms[s];
            sym.is_referenced &= ~8u;
            if (entry & post::referenced) sym.is_referenced |= 4u;
            if (!(entry >> post::shift)) continue;
            const uint32_t j = (entry >> post::shift) - 1;
            auto& flags = functions[j].func_flags;
            flags &= ~(4u | 8u | 16u | 64u);
            if (entry & post::live) {
                flags |= 4u | 8u;
                if (entry & post::real_asm) {
                    flags |= 64u;
                    sym.is_referenced |= 8u;
                    assembly = true;
                }
            } else {
                flags |= 16u;
                if (!(flags & 1024u)) meta[j].ir_len = 0;
                sym.linkage = LINK_LOCAL;
                sym.is_defined = 0;
            }
        }
        const bool any_asm = sycl::any_of_group(it.get_group(), assembly);
        // Mode 2 explicitly routes the entire TU to the host assembler.
        if (!lane && env.has_real_asm != 2u) env.has_real_asm = env.num_top_asms || any_asm;
    })));
}

inline void post_ir(Batch& batch, Program& prog, uint32_t tus, uint32_t jobs) {
    EmitScratch scratch;
    post_ir(batch, prog, tus, jobs, scratch);
}

} // namespace gpu::d
