#include "sycl_d.hpp"
#include <gpu_decl_pass.cuh>
#include "gpu_pch_sycl.hpp"

namespace gpu::d {

class Declarations;
struct alignas(16) DeclWorker {
    unsigned char arena[256 * 1024];
    DeclScratch scratch;
};

void Batch::declare(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, uint32_t flags,
                    const GpuPchContext* pch, const int8_t* ids) {
    if (!n || !tus || !ts.d_src || !ts.total_tokens)
        throw std::invalid_argument("empty declaration batch");
    std::vector<TuDesc> desc(n);
    gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
    size_t tokens = 0;
    for (const auto& td : desc) {
        if (!td.tok_count || size_t(td.tok_start) + td.tok_count > ts.total_tokens)
            throw std::runtime_error("invalid TU token range");
        tokens = std::max(tokens, size_t(td.tok_count));
    }
    if (pch) tokens = checked_add(tokens, pch->pch_ts.total_tokens);
    // Keep small requests cheap. Large declaration environments and data
    // pools are bounded separately by the tagged source and symbol offsets.
    uint32_t capacity = checked_offset(align_up(std::max<size_t>(4096, tokens / 3), 256), INT32_MAX);
    sym_cap = std::max(capacity, pch ? pch->max_pch_syms : 0u);
    job_cap = std::max(4096u, capacity / 4);
    if (pch) job_cap = std::max(job_cap, pch->pch_max_jobs);
    const uint32_t bytes = checked_offset(align_up(std::max<size_t>(256 * 1024, tokens * 16), 256),
                                          0x3fffffffu);
    const uint32_t name_bytes = std::max(65536u, bytes / 4);
    const uint32_t field_cap = checked_offset(size_t(capacity)*2);
    const size_t total = checked_mul(n, capacity);
    auto env = envs.ensure(n);
    auto table = hashes.ensure(checked_mul(n, TU_SYM_HASH_CAP * 2));
    types.ensure(total);
    fields.ensure(total * 2);
    params.ensure(total * 2);
    symbols.ensure(checked_mul(n, sym_cap));
    rodata.ensure(checked_mul(n, bytes));
    data.ensure(checked_mul(n, bytes));
    data_relocs.ensure(total);
    names.ensure(checked_mul(n, name_bytes));
    assembly.ensure(checked_mul(n, name_bytes));
    sections.ensure(checked_mul(n, MAX_CUSTOM_SECS_TU));
    items.ensure(checked_mul(n, MAX_CDATA_ITEMS_TU));
    auto list = raw.ensure(checked_mul(n, job_cap));
    auto cnt = counts.ensure(size_t(n) + 1);
    queue().fill(cnt, 0u, size_t(n) + 1);
    queue().fill(table, -1, size_t(n) * TU_SYM_HASH_CAP * 2);
    queue().memset(data.data(), 0, size_t(n) * bytes);
    queue().memset(rodata.data(), 0, size_t(n) * bytes);

    std::vector<TuEnv> host(n);
    for (size_t i = 0; i < n; ++i) {
        TuEnv& e = host[i];
        e.wave_src = ts.d_src;
        e.pch_src = pch ? pch->pch_ts.d_src : nullptr;
        e.compile_flags = flags;
        e.single_threaded = 1;
        e.types = types.data() + i * capacity; e.max_types = capacity;
        e.fields = fields.data() + i * field_cap; e.max_fields = field_cap;
        e.params = params.data() + i * field_cap; e.max_params = field_cap;
        e.syms = symbols.data() + i * sym_cap; e.max_syms = sym_cap;
        e.sym_hash = table + i * TU_SYM_HASH_CAP * 2;
        e.tag_hash = e.sym_hash + TU_SYM_HASH_CAP;
        e.rodata = rodata.data() + i * bytes; e.rodata_cap = bytes;
        e.data = data.data() + i * bytes; e.data_cap = bytes;
        e.data_relocs = data_relocs.data() + i * capacity; e.max_data_relocs = capacity;
        e.synth_names = names.data() + i * name_bytes; e.synth_cap = name_bytes;
        e.asm_text = assembly.data() + i * name_bytes; e.asm_text_cap = name_bytes;
        e.custom_secs = sections.data() + i * MAX_CUSTOM_SECS_TU;
        e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items = items.data() + i * MAX_CDATA_ITEMS_TU;
        e.max_cdata_items = MAX_CDATA_ITEMS_TU;
    }
    gpu::memcpy(env, host.data(), checked_bytes<TuEnv>(n));
    const uint32_t stride = job_cap;
    if (pch) clone_pch(*pch, ids, env, list, cnt, n, stride);

    const size_t workers = worker_count(n, 1, 16, 0, sizeof(DeclWorker));
    DeviceBuffer<DeclWorker> storage;
    auto pool = storage.ensure(workers);
    KernelTimer::record(queue().parallel_for<Declarations>(sycl::nd_range<1>(workers, 1),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto& w = pool[item.get_global_linear_id()];
        for (size_t t = item.get_global_linear_id(); t < n; t += workers) {
            auto stream = ts;
            ParserStack stack(w.arena, sizeof(w.arena));
            stream.parser_stack = &stack;
            auto& td = tus[t];
            auto& e = env[t];
            w.scratch.init();
            e.single_threaded = 1;
            uint32_t count = cnt[t];
            run_tu_decl_pass_dev(stream, td, e, list + t*stride, stride, count, &w.scratch, count);
            if (stack.error() != ParserStack::Error::none) {
                td.error_code = -31;
                td.error_line = stack.failed_routine();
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
    }));
    gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
    for (const auto& td : desc) {
        if (td.error_code == -31)
            throw MemoryError("D0 TU " + std::to_string(td.tu_id) +
                              " parser stack exhausted in routine " + std::to_string(td.error_line));
        if (td.error_code)
            throw MemoryError("D0 TU " + std::to_string(td.tu_id) + " declaration capacity exhausted");
    }
}
} // namespace gpu::d

#include "gpu_reach_sycl.hpp"

uint32_t gpu::d::Batch::select(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, const GpuPchContext* pch) {
    return gpu::compact_live(ts, pch ? pch->pch_ts : TokenStreamSoA{}, tus, envs.data(), n, sym_cap,
                             raw.data(), counts.data(), job_cap, jobs);
}

void gpu_build_multi_pch(const GpuVfs& vfs, const std::vector<int32_t>& fids, uint32_t flags,
                         GpuPchContext& pch, double& ms) {
    ms = 0;
    gpu_release_multi_pch(pch);
    if (fids.empty()) return;
    const uint32_t n = gpu::checked_offset(fids.size(), INT8_MAX + 1u);
    gpu::DeviceBuffer<TuDesc> buffer;
    auto tus = buffer.ensure(n);
    std::vector<TuDesc> desc(n);
    for (uint32_t i = 0; i < n; ++i) {
        desc[i].tu_id = i;
        desc[i].vfs_file_id = fids[i];
    }
    gpu::memcpy(tus, desc.data(), gpu::checked_bytes<TuDesc>(n));
    try {
        gpu_run_frontend_pchs(vfs, tus, n, pch.pch_ts, ms);
        gpu::checked_offset(pch.pch_ts.src_size, 0x40000000u);
        auto tables = std::make_shared<gpu::d::Batch>();
        gpu::KernelTimer timer;
        tables->declare(pch.pch_ts, tus, n, flags);
        gpu::tag_pch(tables->envs.data(), tables->raw.data(), tables->counts.data(), n, tables->job_cap);
        ms += timer.finish();
        pch.pch_max_jobs = tables->job_cap;
        pch.max_pch_syms = tables->sym_cap;
        pch.d_pch_envs = tables->envs.data();
        pch.d_pch_raw_jobs = tables->raw.data();
        pch.d_pch_fcnt = tables->counts.data();
        pch.tables = tables;
        pch.num_pchs = n;
    } catch (...) {
        gpu_release_multi_pch(pch);
        gpu_frontend_invalidate_pp_cache();
        throw;
    }
}

void gpu_release_multi_pch(GpuPchContext& pch) {
    gpu_release_stream(pch.pch_ts);
    pch = {};
}
