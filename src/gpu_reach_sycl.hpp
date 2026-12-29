#pragma once

#include "common.cuh"
#include "sycl_d.hpp"
#include "gpu_types.cuh"
#include "gpu_alias.cuh"
#include "gpu_algorithms.hpp"

namespace gpu::reach {

class Seed;
class Expand;
class Prune;
class Compact;

// Keep the one-based TU-local job slot and traversal state together. This
// avoids a flat copy of the raw jobs and concurrent writes to byte-sized
// SymRec fields. Only the pruning pass writes back references.
constexpr uint32_t live = 1u, taken = 2u, aliased = 4u;
constexpr uint32_t slot_shift = 3;
constexpr uint32_t group_size = 256;

inline const char* builtin_name(uint8_t kind) {
    switch (kind) {
        case TK_BUILTIN_MEMCPY:  return "memcpy";
        case TK_BUILTIN_MEMSET:  return "memset";
        case TK_BUILTIN_MEMMOVE: return "memmove";
        case TK_BUILTIN_MEMCMP:  return "memcmp";
        case TK_BUILTIN_STRLEN:  return "strlen";
        default: return nullptr;
    }
}

inline void expand(const TokenStreamSoA& tokens, const char* wave_src, const FuncJob& job,
                   const TuEnv& env, uint32_t* map, uint32_t row, uint32_t* work,
                   uint32_t* tail, sycl::nd_item<1> it) {
    for (size_t p = job.body_start + it.get_local_linear_id(); p <= job.body_end;
         p += it.get_local_range(0)) {
        const uint8_t kind = tokens.d_kind[p];
        const char* name;
        uint32_t len;
        uint64_t hash;
        bool direct;
        if (kind == TK_IDENT) {
            if (p > job.body_start &&
                (tokens.d_kind[p - 1] == TK_DOT || tokens.d_kind[p - 1] == TK_ARROW)) continue;
            name = tokens.d_src + tokens.d_off[p];
            len = tokens.d_len[p];
            hash = tokens.d_val[p];
            direct = p < job.body_end && tokens.d_kind[p + 1] == TK_LPAREN;
        } else {
            name = builtin_name(kind);
            if (!name) continue;
            len = kind == TK_BUILTIN_MEMMOVE ? 7u : 6u;
            hash = fnv1a_hash(name, len);
            direct = true;
        }
        int32_t sid = env.sym_hash[hash & (TU_SYM_HASH_CAP - 1)];
        for (uint32_t step = 0; sid >= 0 && uint32_t(sid) < env.num_syms && step < env.num_syms;
             ++step, sid = env.syms[sid].next_hash) {
            const auto& sym = env.syms[sid];
            if (sym.name_hash != hash || sym.name_len != len) continue;
            auto entry = device_atomic(map[sid]);
            uint32_t old = entry.load();
            if (!old || !dev_streq(tu_str_ptr(env, wave_src, sym.name_off), len, name, len)) continue;
            uint32_t bits = direct ? live : (live | taken);
            if ((old & bits) != bits && !(entry.fetch_or(bits) & live)) {
                uint32_t pos = device_atomic(*tail).fetch_add(1u);
                work[pos] = row + (old >> slot_shift) - 1;
            }
            break;
        }
    }
}

} // namespace gpu::reach

namespace gpu {

inline uint32_t compact_live(const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, TuDesc* tus,
                             TuEnv* envs, uint32_t n, uint32_t max_syms, const FuncJob* raw,
                             const uint32_t* counts, uint32_t job_cap, DeviceBuffer<FuncJob>& jobs,
                             ReachScratch& scratch) {
    if (!n) return 0;
    if (!tus || !envs || !counts || (job_cap && !raw))
        throw std::invalid_argument("missing reachability storage");
    checked_offset(job_cap, UINT32_MAX >> reach::slot_shift);
    const uint32_t slots = checked_offset(checked_mul(n, job_cap));
    const sycl::nd_range<1> groups(size_t(n) * reach::group_size, reach::group_size);
    auto* map = scratch.symbols.ensure(checked_mul(n, max_syms));
    auto* work = scratch.frontier.ensure(slots);
    auto* tail = scratch.status.ensure(2);
    auto& q = queue();
    q.fill(tail, 0u, 2);
    KernelTimer::record(q.parallel_for<reach::Seed>(groups,
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t tu = it.get_group_linear_id(), tid = it.get_local_linear_id();
        const uint32_t count = counts[tu];
        if (!count) return;
        const auto& env = envs[tu];
        if (count > job_cap || !env.num_syms || env.num_syms > max_syms || env.num_syms > env.max_syms ||
            !env.syms || !env.sym_hash) {
            if (!tid) device_atomic(tail[1]).fetch_max(uint32_t(tu + 1));
            return;
        }
        auto* entries = map + tu * max_syms;
        const uint32_t row = tu * job_cap;
        for (size_t i = tid; i < env.num_syms; i += reach::group_size)
            device_atomic(entries[i]).store(0u);
        gpu::barrier(it);

        // A GNU extern inline body can precede its out-of-line definition.
        // Match declaration order and let just the final job own that symbol.
        for (size_t i = tid; i < count; i += reach::group_size) {
            const auto& job = raw[row + i];
            const auto& stream = job.func_flags & 256u ? pch_ts : ts;
            if (job.sym_id >= env.num_syms || job.tu_id != tu || !stream.d_src ||
                !stream.d_kind || !stream.d_off || !stream.d_len || !stream.d_val ||
                job.body_start > job.body_end || job.body_end >= stream.total_tokens) {
                device_atomic(tail[1]).fetch_max(uint32_t(tu + 1));
                continue;
            }
            bool root = !(job.func_flags & 1u) || env.syms[job.sym_id].is_referenced;
            uint32_t value = (uint32_t(i + 1) << reach::slot_shift) | (root ? reach::live : 0u);
            device_atomic(entries[job.sym_id]).fetch_max(value);
        }
        gpu::barrier(it);
        // An alias attribute names its target in a string. No identifier
        // token in any body is required to keep the actual definition.
        for (size_t i = tid; i < env.num_syms; i += reach::group_size) {
            const auto& sym = env.syms[i];
            if (!sym.is_alias || !sym.alias_len) continue;
            int32_t target = tu_alias_target(env, ts.d_src, sym);
            if (target >= 0 && uint32_t(target) < env.num_syms)
                device_atomic(entries[target]).fetch_or(reach::live | reach::aliased);
        }
        gpu::barrier(it);
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        for (size_t base = 0; base < count; base += reach::group_size) {
            size_t i = base + tid;
            bool root = false;
            if (i < count) {
                uint32_t sid = raw[row + i].sym_id;
                if (sid < env.num_syms) {
                    uint32_t entry = device_atomic(entries[sid]).load();
                    root = (entry >> reach::slot_shift) == i + 1 && (entry & reach::live);
                }
            }
            uint32_t mask = gpu::ballot(sg, root);
            uint32_t pos = 0;
            if (!lane && mask) pos = device_atomic(*tail).fetch_add(uint32_t(gpu::popcount(mask)));
            pos = gpu::shuffle(sg, pos, 0);
            if (root) work[pos + gpu::popcount(mask & ((1u << lane) - 1u))] = row + i;
        }
    }));
    uint32_t info[2];
    gpu::memcpy(info, tail, sizeof(info));
    if (info[1]) throw std::runtime_error("invalid reachability input in TU " + std::to_string(info[1] - 1));

    // Each live bit changes from zero to one at most once. The next kernel
    // sees the complete preceding frontier through the in-order queue.
    uint32_t head = 0, end = info[0];
    while (head < end) {
        const sycl::nd_range<1> range(size_t(end - head) * 128, 128);
        KernelTimer::record(q.parallel_for<reach::Expand>(range,
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto& job = raw[work[head + it.get_group_linear_id()]];
            const uint32_t tu = job.tu_id;
            reach::expand(job.func_flags & 256u ? pch_ts : ts, ts.d_src, job, envs[tu],
                          map + size_t(tu) * max_syms, tu * job_cap, work, tail, it);
        }));
        head = end;
        gpu::memcpy(&end, tail, sizeof(end));
    }

    auto* starts = scratch.offsets.ensure(size_t(n) + 1);
    q.fill(starts + n, 0u, 1);
    KernelTimer::record(q.parallel_for<reach::Prune>(groups,
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t tu = it.get_group_linear_id(), tid = it.get_local_linear_id();
        uint32_t local = 0;
        for (size_t i = tid; i < counts[tu]; i += reach::group_size) {
            const auto& job = raw[tu * job_cap + i];
            auto cell = device_atomic(map[tu * max_syms + job.sym_id]);
            const uint32_t entry = cell.load();
            if ((entry >> reach::slot_shift) != i + 1) continue;
            auto& sym = envs[tu].syms[job.sym_id];
            if (entry & reach::aliased) sym.is_referenced |= 4u;
            if ((entry & reach::taken) && !sym.is_referenced) sym.is_referenced = 1;
            if ((entry & reach::live) && (!(job.func_flags & 2u) || sym.is_referenced)) ++local;
            else {
                sym.linkage = LINK_LOCAL;
                sym.is_defined = 0;
                cell.store(0u);
            }
        }
        uint32_t count = sycl::reduce_over_group(it.get_group(), local, sycl::plus<uint32_t>());
        if (!tid) starts[tu] = count;
    }));
    exclusive_scan(q, scratch.scan, starts, starts, size_t(n) + 1);
    uint32_t total;
    gpu::memcpy(&total, starts + n, sizeof(total));
    auto* out = jobs.ensure(total);
    gpu::wait(KernelTimer::record(q.parallel_for<reach::Compact>(groups,
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t tu = it.get_group_linear_id(), tid = it.get_local_linear_id();
        uint32_t dst = starts[tu];
        if (!tid) {
            tus[tu].func_start = dst;
            tus[tu].func_count = starts[tu + 1] - dst;
        }
        if (dst == starts[tu + 1]) return;
        for (size_t base = 0; base < counts[tu]; base += reach::group_size) {
            size_t i = base + tid;
            uint32_t keep = 0;
            if (i < counts[tu]) {
                uint32_t sid = raw[tu * job_cap + i].sym_id;
                uint32_t entry = device_atomic(map[tu * max_syms + sid]).load();
                keep = (entry >> reach::slot_shift) == i + 1;
            }
            auto group = it.get_group();
            uint32_t rank = sycl::exclusive_scan_over_group(group, keep, sycl::plus<uint32_t>());
            if (keep) {
                FuncJob job = raw[tu * job_cap + i];
                if (!job.type_id) {
                    uint32_t type = envs[tu].syms[job.sym_id].type_id;
                    if (type != UINT32_MAX) job.type_id = type;
                }
                out[dst + rank] = job;
            }
            dst += sycl::group_broadcast(group, rank + keep, reach::group_size - 1);
        }
    })));
    return total;
}

inline uint32_t compact_live(const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, TuDesc* tus,
                             TuEnv* envs, uint32_t n, uint32_t max_syms, const FuncJob* raw,
                             const uint32_t* counts, uint32_t job_cap, DeviceBuffer<FuncJob>& jobs) {
    ReachScratch scratch;
    return compact_live(ts, pch_ts, tus, envs, n, max_syms, raw, counts, job_cap, jobs, scratch);
}

} // namespace gpu
