#include "sycl_program.hpp"
#include "gpu_post_ir_sycl.hpp"

namespace gpu::d {

class IndexCode;
class SizeCode;
class LayoutCode;
class EmitCode;
class CompareCode;
class CheckJobs;

struct CodeSizes {
    uint64_t code, relocs, tiles;
    uint32_t failed;
};

// Each subgroup sizes or emits 32 consecutive operations. Keep the
// function's first tile for random access to forward and backward targets.
struct CodeTile {
    uint32_t job, first;
    uint32_t code, relocs;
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
        post_ir(batch, program, n, functions, scratch);
        prof.gpu_ir_opt_regalloc_ms = prune.finish();
    }
    if (!functions) return;
    auto stats = counters.ensure(1);
    auto origin = starts.ensure(functions);
    constexpr uint32_t lengths = 4096;
    auto first = candidates.ensure(lengths);
    auto source = canonical.ensure(functions);
    auto jobs = batch.jobs.data();
    const auto limit = program.capacity;
    IrBatch ir{jobs, program.order.data(), functions, batch.envs.data(), n, program.ops.data(),
               program.meta.data(), limit, positions.ensure(limit), limit};
    auto& q = queue();
    q.fill(origin, UINT32_MAX, functions);
    q.fill(first, UINT32_MAX, lengths);
    q.fill(source, UINT32_MAX, functions);
    CodeSizes sizes{0, 0, 0, UINT32_MAX};
    gpu::upload_async(stats, &sizes, sizeof(sizes));
    auto opt_event = launch_ir_opt(ir);
    if (gpu::profiling_enabled()) prof.gpu_ir_opt_regalloc_ms += elapsed_ms(opt_event);

    // D1 assigned disjoint slices. A function contributes at most one
    // partial tile in addition to its full tiles. Launch only live tiles,
    // not the much larger conservative IR arena.
    KernelTimer timer;
    constexpr uint32_t width = 32;
    const auto tile_cap = checked_offset(checked_add(limit / width, functions));
    auto tile = tiles.ensure(tile_cap);
    const sycl::nd_range<1> by_function(size_t(functions) * width, width);
    KernelTimer::record(q.parallel_for<IndexCode>(by_function,
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const uint32_t id = item.get_group_linear_id();
        const IrWarp32 warp{item.get_sub_group()};
        auto& job = jobs[id];
        if (!ir_ready(warp, ir, id)) {
            if (!warp.lane() && job.error_code) device_atomic(stats->failed).fetch_min(id);
            return;
        }
        if (job.func_flags & 64u) {
            if (!warp.lane()) job.code_len = job.reloc_count = 0;
            return;
        }
        const uint32_t count = (ir.meta[id].ir_len + width - 1) / width;
        uint64_t base = 0;
        if (!warp.lane()) base = device_atomic(stats->tiles).fetch_add(count);
        base = warp.read(base, 0);
        if (base + count > tile_cap) {
            ir_fail(warp, job, -99);
            if (!warp.lane()) device_atomic(stats->failed).fetch_min(id);
            return;
        }
        if (!warp.lane()) origin[id] = uint32_t(base);
        for (uint32_t t = warp.lane(); t < count; t += width)
            tile[base + t] = {id, uint32_t(base), 0, 0};
    }));
    gpu::memcpy(&sizes, stats, sizeof(sizes));
    check_job(jobs, sizes.failed, "D2");

    const auto count = checked_offset(sizes.tiles, tile_cap);
    const sycl::nd_range<1> by_tile(align_up(count, 4) * width, 4 * width);
    if (count) KernelTimer::record(q.parallel_for<SizeCode>(by_tile,
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const auto sg = item.get_sub_group();
        const uint32_t t = item.get_group_linear_id() * 4 + sg.get_group_linear_id();
        if (t >= count) return;
        const uint32_t id = tile[t].job, lane = sg.get_local_linear_id();
        const auto fm = ir.meta[id];
        const uint32_t i = (t - tile[t].first) * width + lane;
        X64Asm sizer{};
        bool invalid = false;
        if (i < fm.ir_len) {
            const auto o = ir.ops[fm.ir_off + i];
            invalid = o.op > IR_RAW_BYTES || (o.op == IR_RAW_BYTES && (!o.r1 || o.r1 > 8)) ||
                      (o.op == IR_PROLOGUE_SUB_RSP && o.imm > INT32_MAX) ||
                      ((o.op == IR_JMP || o.op == IR_JCC) && o.imm > fm.ir_len);
            if (!invalid) emit_one_ir_op(o, fm, sizer);
        }
        if (sycl::any_of_group(sg, invalid || sizer.pos > UINT16_MAX / width ||
                              sizer.num_relocs > UINT16_MAX / width)) {
            if (!lane) device_atomic(jobs[id].error_code).store(-98);
            return;
        }
        // The largest operation is a frame adjustment and five spills.
        // One 16-bit field per count easily covers all 32 lanes. Reuse
        // D2's branch marks for the inclusive ends within this tile.
        const uint32_t size = (sizer.num_relocs << 16) | sizer.pos;
        const uint32_t end = sycl::inclusive_scan_over_group(sg, size, sycl::plus<uint32_t>());
        if (i < fm.ir_len) ir.positions[fm.ir_off + i] = end;
        if (lane == width - 1) {
            tile[t].code = end & 0xffffu;
            tile[t].relocs = end >> 16;
        }
    }));

    // Only the scan of tile totals is per-function. Allocate the ranges
    // here, before emission, with the same 64-bit counters used to bound
    // the output buffers. Host capacity checks precede any output writes.
    KernelTimer::record(q.parallel_for<LayoutCode>(by_function,
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const uint32_t id = item.get_group_linear_id(), base = origin[id];
        if (base == UINT32_MAX) return;
        const IrWarp32 warp{item.get_sub_group()};
        const uint32_t lane = warp.lane();
        auto& job = jobs[id];
        if (warp.read(lane ? 0 : job.error_code, 0)) {
            if (!lane) {
                job.code_len = job.reloc_count = 0;
                device_atomic(stats->failed).fetch_min(id);
            }
            return;
        }
        const auto fm = ir.meta[id];
        const uint32_t end = base + (fm.ir_len + width - 1) / width;
        uint64_t bytes = 0;
        uint32_t rel = 0;
        for (uint32_t b = base; b < end; b += width) {
            const uint32_t t = b + lane;
            const uint32_t cb = t < end ? tile[t].code : 0;
            const uint32_t rc = t < end ? tile[t].relocs : 0;
            const auto plus = sycl::plus<uint32_t>();
            const uint32_t c = sycl::inclusive_scan_over_group(warp.sg, cb, plus);
            const uint32_t r = sycl::inclusive_scan_over_group(warp.sg, rc, plus);
            if (t < end) {
                tile[t].code = uint32_t(bytes + c - cb);
                tile[t].relocs = rel + r - rc;
            }
            bytes += warp.read(c, width - 1);
            rel += warp.read(r, width - 1);
        }
        if (!lane) {
            const uint64_t code_off = device_atomic(stats->code).fetch_add((bytes + 15) & ~uint64_t(15));
            const uint64_t rel_off = device_atomic(stats->relocs).fetch_add(rel);
            if (code_off + bytes > INT32_MAX || rel_off + rel > UINT32_MAX) {
                job.error_code = -99;
                job.code_len = job.reloc_count = 0;
                device_atomic(stats->failed).fetch_min(id);
                return;
            }
            job.code_off = bytes ? uint32_t(code_off) : 0;
            job.code_len = uint32_t(bytes);
            job.reloc_off = rel ? uint32_t(rel_off) : 0;
            job.reloc_count = rel;
            if (!rel && fm.ir_len < lengths) {
                device_atomic(first[fm.ir_len]).fetch_min(id);
                source[id] = id;
            }
        }
    }));
    gpu::memcpy(&sizes, stats, sizeof(sizes));
    check_job(jobs, sizes.failed, "D3");
    const auto bytes = checked_offset(sizes.code, INT32_MAX);
    const auto relocations = checked_offset(sizes.relocs);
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
    auto code = text.ensure(std::max(1u, bytes));
    auto reloc = relocs.ensure(std::max(1u, relocations));
    if (count) KernelTimer::record(q.parallel_for<EmitCode>(by_tile,
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const auto sg = item.get_sub_group();
        const uint32_t t = item.get_group_linear_id() * 4 + sg.get_group_linear_id();
        if (t >= count) return;
        const auto part = tile[t];
        const auto& job = jobs[part.job];
        if (job.func_flags & 512u) return;
        const auto fm = ir.meta[part.job];
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t i = (t - part.first) * width + lane;
        const auto* ends = ir.positions + fm.ir_off;
        const uint32_t end = i < fm.ir_len ? ends[i] : 0u;
        const uint32_t prior = gpu::shuffle_up(sg, end, 1);
        const uint32_t start = lane ? prior : 0u;
        if (i >= fm.ir_len) return;
        const uint32_t cb = part.code + (end & 0xffffu);
        const uint32_t rc = part.relocs + (end >> 16);
        if (cb > job.code_len || rc > job.reloc_count ||
            job.code_off > bytes || cb > bytes - job.code_off ||
            job.reloc_off > relocations || rc > relocations - job.reloc_off) {
            device_atomic(jobs[part.job].error_code).store(-99);
            return;
        }
        X64Asm a{code + job.code_off, part.code + (start & 0xffffu), cb,
                 reloc + job.reloc_off, part.relocs + (start >> 16), rc, false};
        const auto o = ir.ops[fm.ir_off + i];
        if (o.op == IR_JMP || o.op == IR_JCC) {
            // Target k starts where op k-1 ends, including k == ir_len.
            // All tile origins and end positions are now immutable.
            uint32_t target = 0;
            if (o.imm) {
                const uint32_t prev = uint32_t(o.imm) - 1;
                target = tile[part.first + prev / width].code + (ends[prev] & 0xffffu);
            }
            const int32_t disp = int32_t(target) - int32_t(cb);
            if (o.op == IR_JMP) a.jmp_rel32(disp);
            else a.jcc_rel32(o.r1, disp);
        } else {
            emit_one_ir_op(o, fm, a);
        }
        if (a.overflow || a.pos != cb || a.num_relocs != rc)
            device_atomic(jobs[part.job].error_code).store(-99);
    }));
    KernelTimer::record(q.parallel_for<CheckJobs>(sycl::range<1>(functions), [=](sycl::id<1> i) {
        if (jobs[i].error_code) {
            jobs[i].code_len = jobs[i].reloc_count = 0;
            device_atomic(stats->failed).fetch_min(uint32_t(i[0]));
            return;
        }
        uint32_t ref = source[i];
        if (ref != UINT32_MAX && ref != i[0] && !jobs[ref].error_code) {
            jobs[i].code_off = jobs[ref].code_off;
            jobs[i].code_len = jobs[ref].code_len;
            jobs[i].reloc_off = jobs[i].reloc_count = 0;
        }
    }));
    prof.gpu_x86_lower_ms = timer.finish();
    gpu::memcpy(&sizes, stats, sizeof(sizes));
    check_job(jobs, sizes.failed, "D3");
    prof.total_code_bytes = bytes;
}

} // namespace gpu::d
