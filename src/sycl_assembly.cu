#include "sycl_assembly.hpp"
#include "asm_capture_batch.hpp"
#include "gpu_alias.cuh"
#include "host_asm_emit.hpp"

namespace gpu::d {

struct Assembly {
    host_asm::MiniGasWavePack mini;
    std::vector<host_asm::TuAsmInput> full;
    std::shared_ptr<std::vector<char>> pch;
};

namespace {
constexpr uint32_t width = 128;
class CountAssembly;
class PackAssembly;

struct Size {
    size_t funcs, aliases, ops, names, text;

    void append(const Size& other) {
        funcs = checked_offset(checked_add(funcs, other.funcs));
        aliases = checked_offset(checked_add(aliases, other.aliases));
        ops = checked_offset(checked_add(ops, other.ops));
        names = checked_offset(checked_add(names, other.names));
        text = checked_offset(checked_add(text, other.text));
    }
};

struct Plan {
    Size count;
    uint32_t mode, flags, top;
    bool invalid;
};

struct Packed {
    host_asm::MiniFuncDesc* funcs;
    host_asm::MiniAliasDesc* aliases;
    IrOp* ops;
    char* names;
    char* text;
};

struct Input {
    const TuEnv* envs;
    const TuDesc* tus;
    const FuncJob* jobs;
    const IrFuncMeta* meta;
    const IrOp* ops;
    size_t job_count, op_count;
    const char* src;
    size_t wave_size, pch_size;
};

inline bool assembly_job(const FuncJob& job) {
    return (job.func_flags & (16u | 64u)) == 64u;
}

// Use the same walker to measure and copy each record. All offsets are
// checked before the host allocates buffers and submits the second pass.
template <bool Copy>
struct Writer {
    const Input& in;
    const TuEnv& env;
    Packed out;
    Size pos;
    bool invalid = false;

    const char* source(uint32_t off, uint32_t len) {
        const size_t size = off & 0x80000000u ? env.synth_used :
                            off & 0x40000000u ? in.pch_size : in.wave_size;
        if (size_t(off & 0x3fffffffu) + len > size ||
            ((off & 0x80000000u) && !env.synth_names) ||
            ((off & 0x40000000u) && !env.pch_src)) {
            invalid = true;
            return nullptr;
        }
        return tu_str_ptr(env, in.src, off);
    }

    uint64_t name(uint32_t off, uint32_t len) {
        const char* src = source(off, len);
        if (!src) return 0;
        size_t start = pos.names;
        if constexpr (Copy)
            for (size_t j = 0; j < len; ++j) out.names[start + j] = src[j];
        pos.names += len;
        return (uint64_t(len) << 32) | start;
    }

    uint64_t symbol(uint32_t sid) {
        if (sid >= env.num_syms) { invalid = true; return 0; }
        const auto& s = env.syms[sid];
        return s.asm_name_len ? name(s.asm_name_off, s.asm_name_len) : name(s.name_off, s.name_len);
    }

    uint64_t assembly(uint32_t off, uint32_t len) {
        if (size_t(off) + len > env.asm_text_used) { invalid = true; return 0; }
        size_t start = pos.text;
        if constexpr (Copy)
            for (size_t j = 0; j < len; ++j) out.text[start + j] = env.asm_text[off + j];
        pos.text += len;
        return (uint64_t(len) << 32) | start;
    }

    void function(size_t index) {
        const auto& job = in.jobs[index];
        const auto& m = in.meta[index];
        if (job.sym_id >= env.num_syms || !m.ir_len || size_t(m.ir_off) + m.ir_len > in.op_count) {
            invalid = true;
            return;
        }
        const auto& sym = env.syms[job.sym_id];
        const auto nm = symbol(job.sym_id);
        uint64_t section = 0;
        if (sym.section >= SEC_FIRST_CUSTOM) {
            size_t k = sym.section - SEC_FIRST_CUSTOM;
            if (k >= env.num_custom_secs) { invalid = true; return; }
            const auto& sec = env.custom_secs[k];
            section = name(sec.name_off, sec.name_len);
        }
        if constexpr (Copy) {
            out.funcs[pos.funcs] = {job.sym_id, uint32_t(nm), uint32_t(nm >> 32), uint32_t(section),
                uint32_t(section >> 32), uint32_t(pos.ops), m.ir_len, sym.linkage, sym.is_weak,
                m.used_callee_mask, 0, m.callee_save_base};
        }
        ++pos.funcs;
        for (size_t i = 0; i < m.ir_len; ++i) {
            IrOp op = in.ops[m.ir_off + i];
            if (op.op == IR_CALL_SYM || op.op == IR_MOV_RIP_GOT || op.op == IR_MOV_SYM_32S ||
                (op.op == IR_LEA_RIP_RELOC && op.r2 == REL_SYM)) op.imm = symbol(uint32_t(op.imm));
            else if (op.op == IR_CLABEL) op.imm = name(uint32_t(op.imm), uint32_t(op.imm >> 32));
            else if (op.op == IR_INLINE_ASM) op.imm = assembly(uint32_t(op.imm), uint32_t(op.imm >> 32));
            if constexpr (Copy) out.ops[pos.ops] = op;
            ++pos.ops;
        }
    }

    // Aliases targeting a GPU definition are already in its ELF. Only
    // send aliases of host-assembled functions to the matching assembler.
    void alias(const TuDesc& td, uint32_t sid) {
        const auto& sym = env.syms[sid];
        uint32_t target = sid;
        for (size_t step = 0; step < env.num_syms && env.syms[target].is_alias; ++step) {
            const auto& alias = env.syms[target];
            const auto* text = source(alias.alias_off, alias.alias_len);
            if (!text || !alias.alias_len) return;
            if (!env.sym_hash) { invalid = true; return; }
            int32_t id = tu_alias_target(env, in.src, alias);
            if (id < 0 || uint32_t(id) >= env.num_syms) return;
            target = id;
        }
        for (size_t j = 0; j < td.func_count; ++j) {
            const auto& job = in.jobs[td.func_start + j];
            if (job.sym_id != target || !assembly_job(job)) continue;
            uint64_t nm = symbol(sid), to = symbol(target);
            if constexpr (Copy) out.aliases[pos.aliases] = {uint32_t(nm), uint32_t(nm >> 32),
                uint32_t(to), uint32_t(to >> 32), sym.linkage, sym.is_weak, 0};
            ++pos.aliases;
            break;
        }
    }
};

inline size_t prefix(sycl::group<1> group, size_t& cursor, size_t count) {
    size_t rank = sycl::exclusive_scan_over_group(group, count, sycl::plus<size_t>());
    size_t start = cursor + rank;
    cursor += sycl::group_broadcast(group, rank + count, width - 1);
    return start;
}

template <bool Copy>
inline void gather(sycl::nd_item<1> it, const Input& in, Plan* plans, Packed out) {
    const size_t t = it.get_group_linear_id(), tid = it.get_local_linear_id();
    const auto& env = in.envs[t];
    const auto& td = in.tus[t];
    const auto group = it.get_group();
    const bool invalid = env.num_syms > env.max_syms || (env.num_syms && !env.syms) ||
        env.num_custom_secs > env.max_custom_secs || (env.num_custom_secs && !env.custom_secs) ||
        env.asm_text_used > env.asm_text_cap || (env.asm_text_used && !env.asm_text) ||
        env.synth_used > env.synth_cap || (env.synth_used && !env.synth_names) ||
        env.num_top_asms > std::size(env.top_asm_offs) ||
        size_t(td.func_start) + td.func_count > in.job_count;
    if (env.has_real_asm != 1 || invalid) {
        if constexpr (!Copy)
            if (!tid) plans[t] = {{}, env.has_real_asm, env.compile_flags, 0, invalid || env.has_real_asm > 2};
        return;
    }
    Size base{};
    if constexpr (Copy) base = plans[t].count;
    Writer<Copy> top{in, env, out, base};
    if (!tid)
        for (uint32_t i = 0; i < env.num_top_asms; ++i)
            top.assembly(env.top_asm_offs[i], env.top_asm_lens[i]);
    size_t top_len = sycl::group_broadcast(group, top.pos.text - base.text, 0);
    base.text += top_len;
    Writer<false> total{in, env, {}, {}};
    for (size_t block = 0; block < td.func_count; block += width) {
        size_t j = block + tid, index = td.func_start + j;
        bool use = j < td.func_count && assembly_job(in.jobs[index]);
        if constexpr (Copy) {
            if (!sycl::any_of_group(group, use)) continue;
            Writer<false> count{in, env, {}, {}};
            if (use) count.function(index);
            Size start{prefix(group, base.funcs, count.pos.funcs), 0, prefix(group, base.ops, count.pos.ops),
                       prefix(group, base.names, count.pos.names), prefix(group, base.text, count.pos.text)};
            if (use) Writer<true>{in, env, out, start}.function(index);
        } else if (use) total.function(index);
    }
    for (size_t block = 0; block < env.num_syms; block += width) {
        size_t sid = block + tid;
        bool use = sid < env.num_syms && env.syms[sid].is_alias;
        if constexpr (Copy) {
            if (!sycl::any_of_group(group, use)) continue;
            Writer<false> count{in, env, {}, {}};
            if (use) count.alias(td, sid);
            Size start{0, prefix(group, base.aliases, count.pos.aliases), 0,
                       prefix(group, base.names, count.pos.names), 0};
            if (use) Writer<true>{in, env, out, start}.alias(td, sid);
        } else if (use) total.alias(td, sid);
    }
    if constexpr (!Copy) {
        auto sum = [&](size_t x) { return sycl::reduce_over_group(group, x, sycl::plus<size_t>()); };
        const auto& c = total.pos;
        Size sizes{sum(c.funcs), sum(c.aliases), sum(c.ops), sum(c.names), sum(c.text) + top_len};
        bool failed = sycl::any_of_group(group, total.invalid || top.invalid || top_len > UINT32_MAX);
        if (!tid) plans[t] = {sizes, 1, env.compile_flags, uint32_t(top_len), failed};
    }
}

template <class T>
void download(std::vector<T>& dst, const T* src, size_t n) {
    dst.resize(n);
    gpu::memcpy(dst.data(), src, checked_bytes<T>(n));
}

template <class T>
void download_async(std::vector<T>& dst, const T* src, size_t n) {
    dst.resize(n);
    gpu::memcpy_async(dst.data(), src, checked_bytes<T>(n));
}

void capture_full_wave(Assembly& all, const std::vector<uint32_t>& full_tus,
                       const Input& in, const TokenStreamSoA& pch) {
    const size_t count = full_tus.size();
    if (!count) return;

    // Phase 1: Download TuEnv, TuDesc, and optional PCH source for all Mode 2 TUs.
    std::vector<TuEnv> envs(count);
    std::vector<TuDesc> tds(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t t = full_tus[i];
        gpu::memcpy_async(&envs[i], in.envs + t, sizeof(TuEnv));
        gpu::memcpy_async(&tds[i], in.tus + t, sizeof(TuDesc));
    }
    if (!all.pch && pch.src_size) {
        all.pch = std::make_shared<std::vector<char>>();
        download_async(*all.pch, pch.d_src, pch.src_size);
    }
    gpu::synchronize();

    // Phase 2: Validate TuEnv/TuDesc bounds before queuing any per-TU copies, then
    // pre-size all per-TU buffers and queue async D2H copies across the wave.
    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        if (size_t(td.pp_off) + td.pp_len > in.wave_size || e.data_size > e.data_cap ||
            e.rodata_size > e.rodata_cap || e.num_data_relocs > e.max_data_relocs ||
            e.num_cdata_items > e.max_cdata_items)
            throw std::runtime_error("invalid full-assembly TU storage");
        for (uint32_t k = 0; k < e.num_top_asms; ++k) {
            if (size_t(e.top_asm_offs[k]) + e.top_asm_lens[k] > e.asm_text_used)
                throw std::runtime_error("invalid top-level assembly slice");
        }
    }

    const size_t base_full = all.full.size();
    all.full.resize(base_full + count);
    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        auto& fi = all.full[base_full + i];
        fi.tu_id = full_tus[i];
        fi.compile_flags = e.compile_flags;
        fi.pch_src = all.pch.get();
        fi.bss_size = e.bss_size;
        fi.pp_off = td.pp_off;
        download_async(fi.src_slice, in.src + td.pp_off, td.pp_len);
        download_async(fi.syms, e.syms, e.num_syms);
        download_async(fi.rodata, e.rodata, e.rodata_size);
        download_async(fi.data, e.data, e.data_size);
        download_async(fi.data_relocs, e.data_relocs, e.num_data_relocs);
        download_async(fi.synth_names, e.synth_names, e.synth_used);
        download_async(fi.custom_secs, e.custom_secs, e.num_custom_secs);
        download_async(fi.cdata_items, e.cdata_items, e.num_cdata_items);
        download_async(fi.asm_text, e.asm_text, e.asm_text_used);
        fi.top_asms.reserve(e.num_top_asms);
        for (uint32_t k = 0; k < e.num_top_asms; ++k)
            fi.top_asms.emplace_back(e.top_asm_offs[k], e.top_asm_lens[k]);
        if (td.func_count) {
            download_async(fi.jobs, in.jobs + td.func_start, td.func_count);
            download_async(fi.metas, in.meta + td.func_start, td.func_count);
        }
    }
    gpu::synchronize();

    auto check_name = [&](const TuEnv& e, const TuDesc& td, uint32_t off, uint32_t len) {
        if (!len) return;
        size_t limit = off & 0x80000000u ? e.synth_used :
                       off & 0x40000000u ? pch.src_size : td.pp_len;
        if (!(off & 0xc0000000u)) {
            if (off < td.pp_off) throw std::runtime_error("invalid full-assembly source offset");
            off -= td.pp_off;
        }
        if (size_t(off & 0x3fffffffu) + len > limit)
            throw std::runtime_error("invalid full-assembly source length");
    };

    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        const auto& fi = all.full[base_full + i];
        for (const auto& sym : fi.syms) {
            check_name(e, td, sym.name_off, sym.name_len);
            check_name(e, td, sym.asm_name_off, sym.asm_name_len);
            check_name(e, td, sym.alias_off, sym.alias_len);
        }
        for (const auto& sec : fi.custom_secs) check_name(e, td, sec.name_off, sec.name_len);
    }

    // Phase 3: Compute func_op_offs, validate functions, pre-size all_ops once per TU,
    // coalesce contiguous IR spans across each TU, and wait once for all IR copies.
    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        auto& fi = all.full[base_full + i];
        if (!td.func_count) continue;
        fi.func_op_offs.reserve(td.func_count);
        size_t total_ops = 0;
        for (size_t f = 0; f < td.func_count; ++f) {
            const auto& m = fi.metas[f];
            const auto& job = fi.jobs[f];
            fi.func_op_offs.push_back(checked_offset(total_ops));
            if (job.func_flags & 16u) continue;
            if (size_t(m.ir_off) + m.ir_len > in.op_count || !m.ir_len || job.sym_id >= e.num_syms)
                throw std::runtime_error("invalid full-assembly function");
            total_ops = checked_offset(checked_add(total_ops, m.ir_len));
        }
        fi.all_ops.resize(total_ops);
    }

    bool any_ops = false;
    for (size_t i = 0; i < count; ++i) {
        const auto& td = tds[i];
        auto& fi = all.full[base_full + i];
        if (!td.func_count) continue;
        any_ops |= gpu::coalesce_ir_copy_spans(
            td.func_count, fi.metas, fi.func_op_offs,
            [&](size_t f) { return (fi.jobs[f].func_flags & 16u) != 0; },
            [&](size_t dst, size_t src, size_t len) {
                gpu::memcpy_async(fi.all_ops.data() + dst, in.ops + src, checked_bytes<IrOp>(len));
            });
    }
    if (any_ops) gpu::synchronize();

    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        const auto& fi = all.full[base_full + i];
        for (size_t f = 0; f < td.func_count; ++f) {
            if (fi.jobs[f].func_flags & 16u) continue;
            const auto& m = fi.metas[f];
            const auto* ops = fi.all_ops.data() + fi.func_op_offs[f];
            for (size_t j = 0; j < m.ir_len; ++j) {
                if (ops[j].op == IR_CLABEL) check_name(e, td, uint32_t(ops[j].imm), ops[j].imm >> 32);
                if (ops[j].op == IR_INLINE_ASM &&
                    size_t(uint32_t(ops[j].imm)) + (ops[j].imm >> 32) > e.asm_text_used)
                    throw std::runtime_error("invalid full-assembly IR slice");
            }
        }
    }
}

} // namespace

std::shared_ptr<Assembly> capture_assembly(const Batch& batch, const Program& program,
        const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, const TuDesc* tus, uint32_t n) {
    if (!n) return {};
    if (!tus || batch.envs.capacity() < n || !ts.d_src)
        throw std::invalid_argument("invalid assembly batch");
    Input in{batch.envs.data(), tus, batch.jobs.data(), program.meta.data(), program.ops.data(),
             std::min(batch.jobs.capacity(), program.meta.capacity()), program.ops.capacity(),
             ts.d_src, ts.src_size, pch_ts.src_size};
    DeviceBuffer<Plan> storage;
    auto* plan = storage.ensure(n);
    const sycl::nd_range<1> groups(size_t(n) * width, width);
    KernelTimer::record(queue().parallel_for<CountAssembly>(groups,
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { gather<false>(it, in, plan, {}); }));
    std::vector<Plan> host;
    download(host, plan, n);
    auto result = std::make_shared<Assembly>();
    auto& mini = result->mini;
    Size size{};
    std::vector<uint32_t> full_tus;
    for (uint32_t t = 0; t < n; ++t) {
        auto& p = host[t];
        if (p.invalid) throw std::runtime_error("invalid assembly input in TU " + std::to_string(t));
        if (p.mode == 2) full_tus.push_back(t);
        if (p.mode != 1 || (!p.count.funcs && !p.top)) continue;
        Size base = size;
        size.append(p.count);
        mini.tus.push_back({t, p.flags, uint32_t(base.funcs), uint32_t(p.count.funcs),
            uint32_t(base.aliases), uint32_t(p.count.aliases), uint32_t(base.text), p.top});
        p.count = base;
    }
    if (!full_tus.empty()) capture_full_wave(*result, full_tus, in, pch_ts);
    if (mini.tus.empty()) return result->full.empty() ? nullptr : result;
    gpu::memcpy(plan, host.data(), checked_bytes<Plan>(n));
    DeviceBuffer<host_asm::MiniFuncDesc> funcs;
    DeviceBuffer<host_asm::MiniAliasDesc> aliases;
    DeviceBuffer<IrOp> ops;
    DeviceBuffer<char> names, text;
    Packed out{funcs.ensure(size.funcs), aliases.ensure(size.aliases), ops.ensure(size.ops),
               names.ensure(size.names), text.ensure(size.text)};
    KernelTimer::record(queue().parallel_for<PackAssembly>(groups,
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { gather<true>(it, in, plan, out); }));
    download_async(mini.funcs, out.funcs, size.funcs);
    download_async(mini.aliases, out.aliases, size.aliases);
    download_async(mini.ops, out.ops, size.ops);
    download_async(mini.strs, out.names, size.names);
    download_async(mini.asms, out.text, size.text);
    gpu::synchronize();
    return result;
}

void finish_assembly(std::shared_ptr<Assembly> inputs, CompiledObjResult& out) {
    if (!inputs) return;
    const bool pinned = out.elf_buf.empty() && out.pinned_buf && out.total_bytes <= out.pinned_cap;
    host_asm::attach_finalizer(out, checked_offset(out.tu_size.size()), pinned,
        std::move(inputs->mini), std::move(inputs->full), std::move(inputs->pch));
}

} // namespace gpu::d
