#include "sycl_program.hpp"
#include "gpu_post_ir_sycl.hpp"

namespace gpu::d {

class SizeCode;
class CompareCode;
class CheckJobs;

struct Sizes {
    uint64_t code, relocs;
    uint32_t failed;
};

static void check_job(const FuncJob* jobs, uint32_t failed, const char* stage) {
    if (failed == UINT32_MAX) return;
    FuncJob job;
    gpu::memcpy(&job, jobs + failed, sizeof(job));
    const std::string error = std::string(stage) + " TU " + std::to_string(job.tu_id) +
        " function " + std::to_string(failed) + " (symbol " + std::to_string(job.sym_id) +
        ") failed with error " + std::to_string(job.error_code);
    if (job.error_code == -99) throw MemoryError(error);
    throw std::runtime_error(error);
}

void MachineCode::lower(Batch& batch, Program& program, uint32_t n, uint32_t functions, CompileProfile& prof) {
    {
        KernelTimer prune;
        post_ir(batch, program, n, functions);
        prof.gpu_ir_opt_regalloc_ms = prune.finish();
    }
    if (!functions) return;
    DeviceBuffer<uint32_t> positions, bumps;
    DeviceBuffer<uint32_t> candidates, canonical;
    DeviceBuffer<Sizes> counters;
    auto stats = counters.ensure(1);
    auto counts = bumps.ensure(2);
    constexpr uint32_t lengths = 4096;
    auto first = candidates.ensure(lengths);
    auto source = canonical.ensure(functions);
    auto jobs = batch.jobs.data();
    const auto limit = program.capacity;
    IrBatch ir{jobs, program.order.data(), functions, batch.envs.data(), n, program.ops.data(),
               program.meta.data(), limit, positions.ensure(limit), limit};
    auto& q = queue();
    q.fill(counts, 0u, 2);
    q.fill(first, UINT32_MAX, lengths);
    q.fill(source, UINT32_MAX, functions);
    Sizes sizes{0, 0, UINT32_MAX};
    gpu::memcpy(stats, &sizes, sizeof(sizes));
    prof.gpu_ir_opt_regalloc_ms += elapsed_ms(launch_ir_opt(ir));

    // Count with the same encoder used for emission. This extra pass bounds
    // the two output allocations even when the IR contains long asm sequences.
    KernelTimer timer;
    KernelTimer::record(q.parallel_for<SizeCode>(sycl::nd_range<1>(size_t(functions)*32, 32),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const uint32_t id = item.get_group_linear_id();
        const uint32_t lane = item.get_local_linear_id();
        auto job = jobs[id];
        if (job.error_code) {
            if (!lane) device_atomic(stats->failed).fetch_min(id);
            return;
        }
        if ((job.func_flags & 64u) || ((job.func_flags & 16u) && !(job.func_flags & 1024u))) return;
        const auto fm = ir.meta[id];
        X64Asm sizer{};
        for (uint32_t i = lane; i < fm.ir_len; i += 32)
            emit_one_ir_op(ir.ops[fm.ir_off + i], fm, sizer);
        const auto plus = sycl::plus<uint64_t>{};
        const auto bytes = sycl::reduce_over_group(item.get_sub_group(), uint64_t(sizer.pos), plus);
        const auto rel = sycl::reduce_over_group(item.get_sub_group(), uint64_t(sizer.num_relocs), plus);
        if (!lane) {
            if (!rel && fm.ir_len < lengths) {
                device_atomic(first[fm.ir_len]).fetch_min(id);
                source[id] = id;
            }
            device_atomic(stats->code).fetch_add((bytes + 15) & ~uint64_t(15));
            device_atomic(stats->relocs).fetch_add(rel);
        }
    }));
    gpu::memcpy(&sizes, stats, sizeof(sizes));
    check_job(jobs, sizes.failed, "D2");
    // Only share encoding work for identical optimized IR without relocations.
    // Each symbol still gets its own ELF range and distinct function address.
    if (functions > 1) {
        KernelTimer::record(q.parallel_for<CompareCode>(sycl::nd_range<1>(size_t(functions)*32, 32),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const uint32_t id = item.get_group_linear_id(), lane = item.get_local_linear_id();
            const uint32_t eligible = sycl::group_broadcast(item.get_sub_group(),
                                                            lane == 0 ? source[id] : UINT32_MAX);
            if (eligible == UINT32_MAX) return;
            const auto fm = ir.meta[id];
            const uint32_t other = first[fm.ir_len];
            if (other == id) return;
            const auto ref = ir.meta[other];
            bool same = ref.used_callee_mask == fm.used_callee_mask &&
                        ref.callee_save_base == fm.callee_save_base;
            for (uint32_t i = lane; same && i < fm.ir_len; i += 32) {
                const auto a = ir.ops[fm.ir_off + i], b = ir.ops[ref.ir_off + i];
                same = a.op == b.op && a.r1 == b.r1 && a.r2 == b.r2 && a.flags == b.flags &&
                       a.aux == b.aux && a.imm == b.imm;
            }
            if (sycl::all_of_group(item.get_sub_group(), same) && !lane) {
                source[id] = other;
                jobs[id].func_flags |= 512u;
            }
        }));
    }
    auto bytes = checked_offset(sizes.code, INT32_MAX);
    auto relocations = checked_offset(sizes.relocs);
    IrOutput output{text.ensure(std::max(1u, bytes)), counts, bytes,
                    relocs.ensure(std::max(1u, relocations)), counts + 1, relocations};
    KernelTimer::record(launch_ir_lower(ir, output));
    KernelTimer::record(q.parallel_for<CheckJobs>(sycl::range<1>(functions), [=](sycl::id<1> i) {
        uint32_t ref = source[i];
        if (ref != UINT32_MAX && ref != i[0]) {
            jobs[i].code_off = jobs[ref].code_off;
            jobs[i].code_len = jobs[ref].code_len;
            jobs[i].reloc_off = jobs[i].reloc_count = 0;
        }
        if (jobs[i].error_code) device_atomic(stats->failed).fetch_min(uint32_t(i[0]));
    }));
    prof.gpu_x86_lower_ms = timer.finish();
    gpu::memcpy(&sizes, stats, sizeof(sizes));
    check_job(jobs, sizes.failed, "D3");
    prof.total_code_bytes = bytes;
}

} // namespace gpu::d
