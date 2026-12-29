#pragma once

#ifdef GPUCC_SYCL
#include "compiler_api.hpp"
#include "gpu_types.cuh"
#include "gpu_x86_enc.cuh"

namespace gpu::pch {

class Validate;
class Tag;
class Clone;
constexpr size_t group_size = 256;

enum class Error : uint8_t {
    ok, id, hashes, types, fields, params, syms, rodata, data, relocs, synth,
    sections, items, text, top_asms, pack, jobs, bss
};

inline Error check(const TuEnv& src, const TuEnv& dst, uint32_t jobs, uint32_t capacity) {
    auto fits = [](const void* ptr, uint32_t n, uint32_t cap) {
        return !n || (ptr && n <= cap);
    };
    if (!fits(dst.types, src.num_types, dst.max_types)) return Error::types;
    if (!fits(dst.fields, src.num_fields, dst.max_fields)) return Error::fields;
    if (!fits(dst.params, src.num_params, dst.max_params)) return Error::params;
    if (!fits(dst.syms, src.num_syms, dst.max_syms)) return Error::syms;
    if (!fits(dst.rodata, src.rodata_size, dst.rodata_cap)) return Error::rodata;
    if (!fits(dst.data, src.data_size, dst.data_cap)) return Error::data;
    if (!fits(dst.data_relocs, src.num_data_relocs, dst.max_data_relocs)) return Error::relocs;
    if (!fits(dst.synth_names, src.synth_used, dst.synth_cap) || src.synth_used > 0x40000000u)
        return Error::synth;
    if (src.bss_size > INT32_MAX) return Error::bss;
    if (!fits(dst.custom_secs, src.num_custom_secs, dst.max_custom_secs)) return Error::sections;
    if (!fits(dst.cdata_items, src.num_cdata_items, dst.max_cdata_items)) return Error::items;
    if (!fits(dst.asm_text, src.asm_text_used, dst.asm_text_cap)) return Error::text;
    if (src.num_top_asms > std::size(dst.top_asm_offs)) return Error::top_asms;
    if (src.pack_sp > std::size(dst.pack_stk)) return Error::pack;
    if (jobs > capacity) return Error::jobs;
    return Error::ok;
}

// Check the entire batch before mutating any TU. A failed wave can be retried
// with larger pools without consuming a partially cloned declaration state.
inline void validate(const TuEnv* src, const uint32_t* counts, uint32_t saved, uint32_t stride,
                     const int8_t* ids, const TuEnv* dst, uint32_t n, uint32_t job_cap) {
    HostBuffer<Error> status;
    auto* errors = status.ensure(n);
    gpu::wait(KernelTimer::record(queue().parallel_for<Validate>(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const size_t t = idx[0];
        size_t k = t;
        Error error = Error::ok;
        if (dst) {
            const int id = ids ? ids[t] : -1;
            if (id < -1 || (id >= 0 && uint32_t(id) >= saved)) {
                errors[t] = Error::id;
                return;
            }
            // Even TUs without a PCH clear these two arrays and both hash tables.
            if (!dst[t].sym_hash || !dst[t].tag_hash ||
                (id >= 0 && (!src[id].sym_hash || !src[id].tag_hash))) error = Error::hashes;
            else if (dst[t].max_syms && !dst[t].syms) error = Error::syms;
            else if (dst[t].data_cap && !dst[t].data) error = Error::data;
            if (id < 0 || error != Error::ok) {
                errors[t] = error;
                return;
            }
            k = id;
        }
        error = check(src[k], src[k], counts[k], stride);
        if (dst && error == Error::ok) error = check(src[k], dst[t], counts[k], job_cap);
        errors[t] = error;
    })));
    constexpr const char* names[] = {
        "", "invalid id", "missing hash table", "types", "fields", "parameters", "symbols",
        "rodata", "data", "data relocations", "synthetic names", "custom sections",
        "custom data items", "assembly text", "top-level assembly", "pragma pack stack", "function jobs", "BSS"
    };
    for (size_t t = 0; t < n; ++t) {
        if (errors[t] == Error::ok) continue;
        std::string message = (dst ? "PCH clone TU " : "PCH tag ") + std::to_string(t) +
                              ": " + names[size_t(errors[t])];
        if (errors[t] == Error::id || errors[t] == Error::hashes) throw std::invalid_argument(message);
        throw MemoryError(message + " capacity exceeded");
    }
}

// Fixed-size stores allow unaligned beginnings and leave the final partial
// vector to individual lanes. Symbols may include padding bytes.
inline void zero_tail(void* base, size_t begin, size_t end, size_t lane) {
    auto* bytes = static_cast<uint8_t*>(base);
    const size_t tail = begin + (end - begin) / 16 * 16;
    for (size_t i = begin + 16 * lane; i < tail; i += 16 * group_size)
        std::memset(bytes + i, 0, 16);
    if (tail + lane < end) bytes[tail + lane] = 0;
}

} // namespace gpu::pch

namespace gpu {

inline void tag_pch(TuEnv* envs, FuncJob* jobs, const uint32_t* counts, uint32_t n, uint32_t job_cap) {
    if (!n) return;
    if (!envs || !counts || (job_cap && !jobs)) throw std::invalid_argument("missing PCH tag storage");
    checked_bytes<FuncJob>(checked_mul(n, job_cap));
    pch::validate(envs, counts, n, job_cap, nullptr, nullptr, n, job_cap);
    const sycl::nd_range<1> groups(size_t(n) * pch::group_size, pch::group_size);
    KernelTimer::record(queue().parallel_for<pch::Tag>(groups, [=](sycl::nd_item<1> it) {
        const size_t k = it.get_group_linear_id(), lane = it.get_local_linear_id();
        auto& env = envs[k];
        auto tag = [](uint32_t& off, uint32_t len) {
            if (len && !(off & 0x80000000u)) off |= 0x40000000u;
        };
        for (size_t i = lane; i < env.num_syms; i += pch::group_size) {
            auto& sym = env.syms[i];
            tag(sym.name_off, sym.name_len);
            tag(sym.asm_name_off, sym.asm_name_len);
            tag(sym.alias_off, sym.alias_len);
        }
        for (size_t i = lane; i < env.num_fields; i += pch::group_size)
            tag(env.fields[i].name_off, env.fields[i].name_len);
        for (size_t i = lane; i < env.num_params; i += pch::group_size)
            tag(env.params[i].name_off, env.params[i].name_len);
        for (size_t i = lane; i < env.num_custom_secs; i += pch::group_size)
            tag(env.custom_secs[i].name_off, env.custom_secs[i].name_len);
        for (size_t i = lane; i < counts[k]; i += pch::group_size)
            jobs[k * job_cap + i].func_flags |= 256u; // FJ_IN_PCH_TS
    }));
}

// The caller binds the wave and PCH source pointers, compile flags and private
// pools in fresh TU descriptors. Only declaration state is inherited.
inline void clone_pch(const GpuPchContext& context, const int8_t* ids, TuEnv* envs, FuncJob* jobs,
                      uint32_t* counts, uint32_t n, uint32_t job_cap) {
    if (!n) return;
    const auto* saved = static_cast<const TuEnv*>(context.d_pch_envs);
    const auto* raw = static_cast<const FuncJob*>(context.d_pch_raw_jobs);
    const auto* sizes = context.d_pch_fcnt;
    const uint32_t stride = context.pch_max_jobs;
    if (!envs || !counts || (job_cap && !jobs) ||
        (ids && context.num_pchs && (!saved || !sizes || (stride && !raw))))
        throw std::invalid_argument("missing PCH clone storage");
    checked_bytes<FuncJob>(checked_mul(n, job_cap));
    checked_bytes<FuncJob>(checked_mul(context.num_pchs, stride));
    if (ids && context.num_pchs) checked_offset(context.pch_ts.src_size, 0x40000000u);
    pch::validate(saved, sizes, context.num_pchs, stride, ids, envs, n, job_cap);
    const sycl::nd_range<1> groups(size_t(n) * pch::group_size, pch::group_size);
    KernelTimer::record(queue().parallel_for<pch::Clone>(groups, [=](sycl::nd_item<1> it) {
        const size_t t = it.get_group_linear_id(), lane = it.get_local_linear_id();
        const int id = ids ? ids[t] : -1;
        auto& dst = envs[t];
        const TuEnv* src = id < 0 ? nullptr : saved + id;
        for (size_t i = lane; i < TU_SYM_HASH_CAP; i += pch::group_size) {
            dst.sym_hash[i] = src ? src->sym_hash[i] : -1;
            dst.tag_hash[i] = src ? src->tag_hash[i] : -1;
        }
        pch::zero_tail(dst.syms, src ? size_t(src->num_syms) * sizeof(SymRec) : 0,
                       size_t(dst.max_syms) * sizeof(SymRec), lane);
        pch::zero_tail(dst.data, src ? src->data_size : 0, dst.data_cap, lane);
        if (!src) {
            if (!lane) counts[t] = 0;
            return;
        }
        auto copy = [=](auto* out, const auto* in, uint32_t count) {
            for (size_t i = lane; i < count; i += pch::group_size) out[i] = in[i];
        };
        copy(dst.types, src->types, src->num_types);
        copy(dst.fields, src->fields, src->num_fields);
        copy(dst.params, src->params, src->num_params);
        copy(dst.syms, src->syms, src->num_syms);
        copy(dst.rodata, src->rodata, src->rodata_size);
        copy(dst.data, src->data, src->data_size);
        copy(dst.data_relocs, src->data_relocs, src->num_data_relocs);
        copy(dst.synth_names, src->synth_names, src->synth_used);
        copy(dst.custom_secs, src->custom_secs, src->num_custom_secs);
        copy(dst.cdata_items, src->cdata_items, src->num_cdata_items);
        copy(dst.asm_text, src->asm_text, src->asm_text_used);
        copy(dst.top_asm_offs, src->top_asm_offs, src->num_top_asms);
        copy(dst.top_asm_lens, src->top_asm_lens, src->num_top_asms);
        copy(dst.pack_stk, src->pack_stk, std::size(dst.pack_stk));
        for (size_t i = lane; i < sizes[id]; i += pch::group_size) {
            FuncJob job = raw[size_t(id) * stride + i];
            job.tu_id = t;
            jobs[t * job_cap + i] = job;
        }
        if (!lane) {
            dst.num_types = src->num_types;
            dst.num_fields = src->num_fields;
            dst.num_params = src->num_params;
            dst.num_syms = src->num_syms;
            dst.rodata_size = src->rodata_size;
            dst.data_size = src->data_size;
            dst.bss_size = src->bss_size;
            dst.num_data_relocs = src->num_data_relocs;
            dst.synth_used = src->synth_used;
            dst.num_custom_secs = src->num_custom_secs;
            dst.num_cdata_items = src->num_cdata_items;
            dst.asm_text_used = src->asm_text_used;
            dst.num_top_asms = src->num_top_asms;
            dst.has_real_asm = src->has_real_asm;
            dst.pack_align = src->pack_align;
            dst.pack_sp = src->pack_sp;
            counts[t] = sizes[id];
        }
    }));
}

} // namespace gpu
#endif
