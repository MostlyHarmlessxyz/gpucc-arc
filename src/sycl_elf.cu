#include "sycl_d.hpp"
#include "gpu_algorithms.hpp"
#include "gpu_elf.cuh"

namespace gpu::d {

class CheckElfInputs;

// Layout reuses error_code for the relocation index. Reject a failed wave
// before any TU's jobs, symbols or custom data offsets have been modified.
static void check_inputs(const TuDesc* tus, uint32_t n, const TuEnv* envs, uint32_t sym_cap,
                         const FuncJob* jobs, uint32_t functions, const uint8_t* code,
                         const RelocRec* relocs, const char* src, const char* pch_src,
                         DeviceBuffer<uint32_t>& errors) {
    auto* bad = errors.ensure(3);
    queue().fill(bad, UINT32_MAX, 3);
    KernelTimer::record(queue().parallel_for<CheckElfInputs>(sycl::range<1>(size_t(n) + functions),
            [=](sycl::id<1> id) {
        if (id[0] < n) {
            uint32_t t = id[0];
            const auto& td = tus[t];
            const auto& e = envs[t];
            uint32_t next = t + 1 < n ? tus[t + 1].func_start : functions;
            if (td.error_code || (!t && td.func_start) || size_t(td.func_start) + td.func_count != next ||
                next > functions || e.has_real_asm > 2u || (e.wave_src && e.wave_src != src) ||
                (e.pch_src && e.pch_src != pch_src))
                device_atomic(bad[0]).fetch_min(t);
            if (e.num_syms > sym_cap || e.num_syms > e.max_syms ||
                e.num_types > e.max_types || e.num_data_relocs > e.max_data_relocs ||
                e.rodata_size > e.rodata_cap || e.data_size > e.data_cap ||
                e.synth_used > e.synth_cap || e.asm_text_used > e.asm_text_cap ||
                e.num_custom_secs > e.max_custom_secs || e.num_custom_secs > MAX_CUSTOM_SECS_TU ||
                e.num_cdata_items > e.max_cdata_items)
                device_atomic(bad[1]).fetch_min(t);
            return;
        }
        uint32_t i = id[0] - n;
        const auto& j = jobs[i];
        uint32_t t = j.tu_id;
        if (j.error_code || t >= n || i < tus[t].func_start ||
            i - tus[t].func_start >= tus[t].func_count || j.sym_id >= envs[t].num_syms ||
            (!(j.func_flags & (16u | 64u)) && envs[t].has_real_asm != 2u &&
             (!code || !j.code_len || (j.reloc_count && !relocs))))
            device_atomic(bad[2]).fetch_min(i);
    }));
    uint32_t status[3];
    gpu::memcpy(status, bad, sizeof(status));
    if (status[0] != UINT32_MAX) {
        TuDesc td;
        gpu::memcpy(&td, tus + status[0], sizeof(td));
        throw std::runtime_error("D4 TU " + std::to_string(status[0]) + " invalid ELF inputs (error " +
                                 std::to_string(td.error_code) + ")");
    }
    if (status[1] != UINT32_MAX)
        throw MemoryError("D4 TU " + std::to_string(status[1]) + " ELF table capacity exhausted");
    if (status[2] != UINT32_MAX) {
        FuncJob job;
        gpu::memcpy(&job, jobs + status[2], sizeof(job));
        std::string message = "D4 TU " + std::to_string(job.tu_id) + " function " +
            std::to_string(status[2]) + " invalid machine code (error " +
            std::to_string(job.error_code) + ")";
        if (job.error_code == -99) throw MemoryError(message);
        throw std::runtime_error(message);
    }
}

void emit(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
          TuDesc* tus, uint32_t n, uint32_t functions, const uint8_t* code,
          const RelocRec* relocs, CompiledObjResult& out, CompileProfile& prof) {
    EmitScratch scratch;
    emit(batch, ts, pch_ts, tus, n, functions, code, relocs, out, prof, scratch);
}

void emit(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
          TuDesc* tus, uint32_t n, uint32_t functions, const uint8_t* code,
          const RelocRec* relocs, CompiledObjResult& out, CompileProfile& prof, EmitScratch& scratch) {
    if (!n || !tus || !ts.d_src || !batch.sym_cap || batch.envs.capacity() < n ||
        batch.jobs.capacity() < functions)
        throw std::invalid_argument("invalid ELF batch");

    auto* envs = batch.envs.data();
    auto* jobs = batch.jobs.data();
    KernelTimer timer;
    check_inputs(tus, n, envs, batch.sym_cap, jobs, functions, code, relocs, ts.d_src, pch_ts.d_src,
                 scratch.elf_errors);
    auto* desc = scratch.elf_layout.ensure(n);
    auto* offsets = scratch.elf_offsets.ensure(n);
    k_elf_layout_tus(tus, n, envs, jobs, functions, ts.d_src, desc, offsets);

    // Read the layout once. Check the sum in 64 bits before scanning into
    // 32-bit device offsets or allowing an emitter to write any bytes.
    std::vector<ElfOutputDesc> layout(n);
    auto layout_event = queue().memcpy(layout.data(), desc, checked_bytes<ElfOutputDesc>(n));
    double d2h = 0.0;
    if (gpu::profiling_enabled()) d2h = elapsed_ms(layout_event);
    else gpu::wait(layout_event);
    std::vector<uint32_t> starts(n), sizes(n), text(n);
    size_t total = 0, code_bytes = 0;
    for (uint32_t t = 0; t < n; ++t) {
        const auto& e = layout[t];
        if (e.out_size == UINT32_MAX)
            throw MemoryError("D4 TU " + std::to_string(t) + " ELF exceeds 32-bit object size");
        starts[t] = checked_offset(total);
        sizes[t] = e.out_size;
        text[t] = e.text_size;
        total = checked_add(total, e.out_size);
        code_bytes = checked_add(code_bytes, e.text_size);
        if (total > UINT32_MAX || total > caps().max_alloc_bytes)
            throw MemoryError("D4 ELF batch exceeds device allocation or 32-bit offset limit");
    }

    if (total) {
        auto* bytes = scratch.elf_output.ensure(total);
        auto* map = scratch.symbol_map.ensure(checked_mul(n, batch.sym_cap));
        exclusive_scan(queue(), scratch.elf_scan, offsets, offsets, n);
        if (out.start_bg_pin) out.start_bg_pin();
        KernelTimer::record(queue().memset(bytes, 0, total));
        k_elf_emit_tus(tus, n, envs, jobs, code, relocs, ts.d_src, desc, offsets,
                       bytes, map, batch.sym_cap, 0u);
        if (functions)
            k_elf_emit_funcs(envs, jobs, functions, code, relocs, desc, bytes, map, batch.sym_cap);
    }
    double device_ms = timer.finish();

    // The caller owns pinned storage. Keep previous result metadata intact
    // until both the GPU work and the copy have successfully completed.
    std::vector<uint8_t> owned;
    uint8_t* pinned = out.pinned_buf;
    size_t capacity = out.pinned_cap;
    if (total) {
        if (out.ensure_pinned_ready) out.ensure_pinned_ready(pinned, capacity);
        if (!pinned || capacity < total) owned.resize(total);
        auto out_event = queue().memcpy(owned.empty() ? pinned : owned.data(), scratch.elf_output.data(), total);
        if (gpu::profiling_enabled()) d2h += elapsed_ms(out_event);
        else gpu::wait(out_event);
    }
    out.tu_off = std::move(starts);
    out.tu_size = std::move(sizes);
    out.tu_text_size = std::move(text);
    out.elf_buf = std::move(owned);
    out.pinned_buf = pinned;
    out.pinned_cap = capacity;
    out.total_bytes = checked_offset(total);
    out.async_finalize_and_write = {};
    prof.total_code_bytes = code_bytes;
    prof.gpu_elf_build_ms = device_ms;
    prof.d2h_ms = d2h;
}

} // namespace gpu::d
