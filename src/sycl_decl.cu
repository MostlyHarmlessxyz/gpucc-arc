#include "sycl_d.hpp"
#include "gpu_decl_worker.hpp"
#include "gpu_xe_dispatch.hpp"
#include "gpu_pch_sycl.hpp"
#ifdef GPUCC_XE_MODULES
#include "gpu_native_kernel.hpp"
#include "gpu_xe_registration.hpp"
#include "gpu_xe_init.hpp"
extern "C" const unsigned char _binary_d0_bin_start[], _binary_d0_bin_end[];
#endif

namespace gpu::d {

class Declarations;
class PlanDeclarations;
class FinishDeclarations;
class FinishPointers;
class CharacterValues;

// Plain char signedness is a translation-unit option. Resolve it once on
// the token stream used by both parsers, including the explicit fallback.
// The lexer packs narrow character bytes, so recover wide escapes from
// the spelling before an initializer can truncate them to its target type.
static void character_values(const TokenStreamSoA& ts, uint32_t flags) {
    KernelTimer::record(queue().parallel_for<CharacterValues>(sycl::range<1>(ts.total_tokens),
            [=](sycl::id<1> id) {
        const uint32_t p = id[0];
        if (ts.d_kind[p] != TK_CHAR) return;
        const bool wide = ts.d_flags && (ts.d_flags[p] & TF_WIDE);
        const char* s = ts.d_src + ts.d_off[p];
        uint32_t i = wide ? 2 : 1;
        const uint32_t n = ts.d_len[p];
        if (n <= i + 1) return;
        const int value = s[i] == '\\' ? (++i, decode_escape_char(s, i, n - 1)) : uint8_t(s[i++]);
        if (i != n - 1) return; // Preserve the lexer encoding for multi-character constants.
        if (wide) ts.d_val[p] = uint64_t(int64_t(value));
        else if (flags & CF_UNSIGNED_CHAR) ts.d_val[p] = uint8_t(value);
        else ts.d_val[p] = uint64_t(int64_t(int8_t(value)));
    }));
}

void Batch::declare(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, uint32_t flags,
                    const GpuPchContext* pch, const int8_t* ids) {
    if (!n || !tus || !ts.d_src || !ts.total_tokens)
        throw std::invalid_argument("empty declaration batch");
    std::vector<TuDesc> desc(n);
    gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
    std::vector<int8_t> pch_ids;
    if (pch && ids) {
        pch_ids.resize(n);
        gpu::memcpy(pch_ids.data(), ids, n);
    }
    auto pch_tokens_for = [&](size_t i) -> size_t {
        if (!pch || pch_ids.empty()) return 0;
        const int id = pch_ids[i];
        if (id < 0) return 0;
        if (uint32_t(id) < pch->pch_tok_counts.size()) return pch->pch_tok_counts[id];
        if (uint32_t(id) < pch->num_pchs) return pch->pch_ts.total_tokens;
        return 0;
    };
    std::vector<uint32_t> tu_data_cap(n);
    std::vector<size_t> tu_data_off(n);
    size_t total_data_bytes = 0;
    size_t tokens = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& td = desc[i];
        if (!td.tok_count || size_t(td.tok_start) + td.tok_count > ts.total_tokens)
            throw std::runtime_error("invalid TU token range");
        tokens = std::max(tokens, size_t(td.tok_count));
        const size_t tu_tokens = checked_add(size_t(td.tok_count), pch_tokens_for(i));
        const uint32_t cap = checked_offset(
            align_up(std::max<size_t>(256 * 1024, checked_mul(tu_tokens, 16)), 256), 0x3fffffffu);
        tu_data_cap[i] = cap;
        tu_data_off[i] = total_data_bytes;
        total_data_bytes = checked_add(total_data_bytes, cap);
    }
    if (pch) tokens = checked_add(tokens, pch->pch_ts.total_tokens);
    // Keep small requests cheap. Large declaration environments and data
    // pools are bounded separately by the tagged source and symbol offsets.
    uint32_t capacity = checked_offset(align_up(std::max<size_t>(4096, tokens / 3), 256), INT32_MAX);
    sym_cap = std::max(capacity, pch ? pch->max_pch_syms : 0u);
    job_cap = std::max(4096u, capacity / 4);
    if (pch) job_cap = std::max(job_cap, pch->pch_max_jobs);
    const uint32_t max_bytes = checked_offset(align_up(std::max<size_t>(256 * 1024, tokens * 16), 256),
                                              0x3fffffffu);
    const uint32_t name_bytes = std::max(65536u, max_bytes / 4);
    const uint32_t field_cap = checked_offset(size_t(capacity)*2);
    const size_t total = checked_mul(n, capacity);
    auto env = envs.ensure(n);
    auto table = hashes.ensure(checked_mul(n, TU_SYM_HASH_CAP * 2));
    types.ensure(total);
    fields.ensure(total * 2);
    params.ensure(total * 2);
    symbols.ensure(checked_mul(n, sym_cap));
    rodata.ensure(total_data_bytes);
    data.ensure(total_data_bytes);
    data_relocs.ensure(total);
    names.ensure(checked_mul(n, name_bytes));
    assembly.ensure(checked_mul(n, name_bytes));
    sections.ensure(checked_mul(n, MAX_CUSTOM_SECS_TU));
    items.ensure(checked_mul(n, MAX_CDATA_ITEMS_TU));
    auto list = raw.ensure(checked_mul(n, job_cap));
    auto cnt = counts.ensure(size_t(n) + 1);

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
        e.rodata = rodata.data() + tu_data_off[i]; e.rodata_cap = tu_data_cap[i];
        e.data = data.data() + tu_data_off[i]; e.data_cap = tu_data_cap[i];
        e.data_relocs = data_relocs.data() + i * capacity; e.max_data_relocs = capacity;
        e.synth_names = names.data() + i * name_bytes; e.synth_cap = name_bytes;
        e.asm_text = assembly.data() + i * name_bytes; e.asm_text_cap = name_bytes;
        e.custom_secs = sections.data() + i * MAX_CUSTOM_SECS_TU;
        e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items = items.data() + i * MAX_CDATA_ITEMS_TU;
        e.max_cdata_items = MAX_CDATA_ITEMS_TU;
    }
    const uint32_t stride = job_cap;
    auto initialize = [&] {
        if (std::getenv("GPUCC_TRACE"))
            std::fprintf(stderr, "[TRACE-D0] init tus=%u pch=%d data_bytes=%zu zero_tables=%d\n",
                         n, pch != nullptr, total_data_bytes, !pch);
        queue().fill(cnt, 0u, size_t(n) + 1);
        if (!pch) {
            queue().fill(table, -1, size_t(n) * TU_SYM_HASH_CAP * 2);
            queue().memset(data.data(), 0, total_data_bytes);
        }
        gpu::memcpy(env, host.data(), checked_bytes<TuEnv>(n));
        if (pch) clone_pch(*pch, ids, env, list, cnt, n, stride);
    };
    initialize();
    character_values(ts, flags);

    const size_t workers = worker_count(n, 1, 8, 0, sizeof(DeclWorker));
    DeviceBuffer<DeclWorker> storage;
    auto pool = storage.ensure(workers);
    DeclWork batch_work{ts, tus, env, list, cnt, pool, n, stride, workers};
    bool run_stack = true;
#ifdef GPUCC_XE_MODULES
    if (native_parser(false)) {
        static const NativeKernel kernel(_binary_d0_bin_start, _binary_d0_bin_end - _binary_d0_bin_start,
                                         "gpucc_d0");
        // Only publish parameter slices and array destinations when
        // each token has a single TU owner and a dense TU ID.
        bool exclusive = ts.d_depth && ts.d_match;
        for (uint32_t i = 0; exclusive && i < n; ++i)
            exclusive = desc[i].tu_id == i &&
                        (!i || desc[i - 1].tok_start + desc[i - 1].tok_count <= desc[i].tok_start);
        // The full parser remains available without the extra word per token.
        DeviceBuffer<uint32_t> indices;
        DeviceBuffer<registration::Name> names;
        registration::Runs runs{};
        const auto plan_bytes = checked_bytes<uint32_t>(ts.total_tokens);
        if (exclusive && capacity <= parameter_type_limit && plan_bytes <= caps().max_alloc_bytes &&
            checked_add(plan_bytes, sizeof(DeclWork)) <= memory_budget().available_bytes) {
            const uint32_t buckets = tokens < 65536 ? 8192 : 65536;
            const auto slots = size_t(n) * (buckets + 1);
            const auto table_bytes = checked_bytes<registration::Name>(slots);
            const bool grouped = !pch && tokens >= 4096 && !desc.front().tok_start &&
                desc.back().tok_start + desc.back().tok_count == ts.total_tokens &&
                table_bytes <= caps().max_alloc_bytes && plan_bytes * 3 <= caps().max_alloc_bytes &&
                table_bytes + plan_bytes * 3 + sizeof(DeclWork) <= memory_budget().available_bytes;
            const size_t count = size_t(ts.total_tokens) * (grouped ? 3 : 1);
            auto* words = indices.ensure(count);
            KernelTimer::record(queue().fill(words, 0u, count));
            const auto range = sycl::range<1>(ts.total_tokens);
            if (grouped) {
                runs = {ts, tus, n, buckets, words, words + ts.total_tokens, words + 2 * size_t(ts.total_tokens),
                        names.ensure(slots)};
                KernelTimer::record(queue().memset(runs.names, 0, table_bytes));
            }
            KernelTimer::record(queue().parallel_for<PlanDeclarations>(sycl::range<1>(ts.total_tokens),
                    [=](sycl::id<1> id) {
                if (ts.d_kind[id[0]] == TK_LBRACE)
                    plan_literal_array(ts, id[0], words);
                else if (plan_signature(ts, id[0], flags, words) && grouped)
                    runs.mark(id[0]);
            }));
            if (grouped) {
                KernelTimer::record(queue().parallel_for(range, [=](sycl::id<1> i) { runs.dependencies(i[0]); }));
                KernelTimer::record(queue().fill(runs.spans, 0u, ts.total_tokens));
                KernelTimer::record(queue().parallel_for(range, [=](sycl::id<1> i) { runs.link(i[0]); }));
                KernelTimer::record(queue().parallel_for(range, [=](sycl::id<1> i) { runs.prefix(i[0]); }));
            }
            batch_work.plans = words;
        }
        kernel.run(batch_work, scalar_groups(workers));
        batch_work.plans = nullptr;
        auto original = desc;
        gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
        if (indices.data() &&
            std::none_of(desc.begin(), desc.end(), [](const auto& td) { return td.error_code; })) {
            const auto* words = indices.data();
            if (runs.names) {
                const auto range = sycl::range<1>(ts.total_tokens);
                KernelTimer::record(queue().parallel_for(range, [=](sycl::id<1> i) { runs.validate(i[0]); }));
                KernelTimer::record(queue().parallel_for(range, [=](sycl::id<1> i) {
                    const uint32_t p = i[0], mask = signature_bit | run_bit;
                    if ((words[p] & mask) != mask) return;
                    const auto t = runs.owner(p);
                    auto error = device_atomic(tus[t].error_code);
                    if (!error.load() && !runs.publish(t, p, env[t], list + size_t(t)*stride, stride))
                        error.store(retry_parameters);
                }));
            }
            KernelTimer::record(queue().parallel_for<FinishDeclarations>(
                    sycl::range<1>(ts.total_tokens), [=](sycl::id<1> id) {
                const uint32_t p = id[0];
                constexpr uint32_t ready = signature_bit | parameter_bit;
                if ((words[p] & (signature_bit | run_bit)) == (signature_bit | run_bit)) {
                    const auto t = runs.owner(p);
                    auto error = device_atomic(tus[t].error_code);
                    if (!error.load() && (env[t].num_types > env[t].max_types ||
                        !fill_parameters(ts, p, words + p, env[t], runs.index(p, param_base),
                                         runs.index(p, symbol_base), runs.index(p, type_base) + 1)))
                        error.store(retry_parameters);
                } else if ((words[p] & ready) == ready) {
                    const auto t = words[p + 1];
                    const auto a = p + ((words[p] >> 8) & 15) + 2;
                    if (env[t].num_types > env[t].max_types ||
                        !fill_parameters(ts, p, words + p, env[t], words[a], words[a + 1],
                                         nested_arity(words[p]) ? words[a + 3] : 0))
                        gpu::device_atomic(tus[t].error_code).store(retry_parameters);
                } else write_literal(ts, p, words, env);
            }));
            KernelTimer::record(queue().parallel_for<FinishPointers>(
                    sycl::nd_range<1>(size_t(n) * 32, 32),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const auto t = it.get_group_linear_id();
                finish_pointers(env[t], tus[t], it.get_sub_group(), runs.names != nullptr);
            }));
            gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
        }
        // Rebuild from the original PCH and empty tables, with plans disabled.
        // A speculative K&R identifier may not have denoted a typedef.
        if (std::any_of(desc.begin(), desc.end(), [](const auto& td) {
                return td.error_code == retry_parameters;
            })) {
            if (std::getenv("GPUCC_TRACE")) std::fprintf(stderr, "[TRACE-D0] retrying parameters\n");
            gpu::memcpy(tus, original.data(), checked_bytes<TuDesc>(n));
            initialize();
            kernel.run(batch_work, scalar_groups(workers));
            gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
        }
        run_stack = std::any_of(desc.begin(), desc.end(), [](auto& td) { return td.error_code == -31; });
        if (run_stack) {
            gpu::memcpy(tus, original.data(), checked_bytes<TuDesc>(n));
            initialize();
        }
        if (std::getenv("GPUCC_TRACE"))
            std::fprintf(stderr, "[TRACE-D0] native workers=%zu retry=%d\n", workers, run_stack);
    }
#endif
    if (run_stack) {
        KernelTimer::record(queue().parallel_for<Declarations>(sycl::nd_range<1>(scalar_groups(workers), 1),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(8)]] {
            run_scalar_group(item.get_group_linear_id(), batch_work);
        }));
        gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
    }
    for (const auto& td : desc) {
        if (td.error_code == -34)
            throw std::runtime_error("D0 TU " + std::to_string(td.tu_id) + " struct field scratch exhausted");
        if (td.error_code == -33)
            throw std::runtime_error("D0 TU " + std::to_string(td.tu_id) +
                                     " array length or byte size exceeds 32-bit storage");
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
        gpu::memcpy(desc.data(), tus, gpu::checked_bytes<TuDesc>(n));
        pch.pch_tok_counts.resize(n);
        for (uint32_t i = 0; i < n; ++i) pch.pch_tok_counts[i] = desc[i].tok_count;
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
