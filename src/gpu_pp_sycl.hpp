#pragma once
#include "gpu_pp_index.hpp"
#include "gpu_pp_skeleton.cuh"
#include "gpu_xe_dispatch.hpp"
#include <memory>

namespace gpu::pp {

template <class T>
T read(const T* ptr) {
    T value;
    gpu::memcpy(&value, ptr, sizeof(T));
    return value;
}

// An extra zero entry gives the total at offsets[n].
inline uint32_t scan_counts(AlgorithmScratch& scratch, uint32_t* counts, uint32_t* offsets, size_t n) {
    queue().fill(counts + n, 0u, 1);
    exclusive_scan(queue(), scratch, counts, offsets, n + 1);
    return read(offsets + n);
}

struct StatePool {
    DeviceBuffer<PpTuState> states;
    DeviceBuffer<uint16_t> hashes;
    DeviceBuffer<PpMacroVer> macros;
    DeviceBuffer<uint32_t> blooms, once;
    uint32_t count = 0;

    PpTuState* prepare(const GpuVfs& vfs, uint32_t n) {
        const uint32_t h = vfs.num_force_inc ? 8192 : 4096;
        const uint32_t m = vfs.num_force_inc ? 49152 : 16384;
        const size_t words = (size_t(vfs.num_files) + 31) / 32 + 1;
        auto heads = hashes.ensure(checked_mul(n, h));
        auto versions = macros.ensure(checked_mul(n, m));
        auto filters = blooms.ensure(checked_mul(n, PP_BLOOM_WORDS));
        auto flags = once.ensure(checked_mul(n, words));
        auto dst = states.ensure(n);
        std::vector<PpTuState> host(n);
        for (size_t t = 0; t < n; ++t)
            host[t] = {heads + t*h, h, versions + t*m, 0, m, filters + t*PP_BLOOM_WORDS,
                       flags + t*words, 0, 0};
        gpu::memcpy(dst, host.data(), checked_bytes<PpTuState>(n));
        count = n;
        return dst;
    }
};

class Clone;
class Skeleton;
class Compact;
class Expand;
class Gather;
class Ranges;

struct Cache {
    Index index;
    StatePool initial, pchs, wave;
    DeviceBuffer<char> forced_text, scratch, stage;
    DeviceBuffer<PpChunk> raw, compact, split;
    DeviceBuffer<uint32_t> counts, offsets, partitions, starts, tu_first, tu_count;
    DeviceBuffer<uint64_t> lengths, positions;
    DeviceBuffer<int32_t> errors;
    AlgorithmScratch scan;
    const char* data = nullptr;
    uint32_t forced_size = 0;
    static constexpr uint32_t kMinOutputBytes = 16 * 1024;
    static constexpr uint32_t kMaxOutputBytes = 384 * 1024;
    uint32_t output_bytes = kMinOutputBytes;

    // The VFS cache owns exactly one wave's macro epochs and split list.
    // Root order and PCH slots are the only per-wave inputs to the interpreter.
    std::vector<int32_t> planned_files;
    std::vector<int8_t> planned_pchs;
    uint32_t planned_chunks = 0;

    PpVfsShared shared() const {
        return {index.defs.data(), index.params.data(), index.text.data(), forced_text.data(), forced_size,
                index.conditions.data(), index.segments.data()};
    }

    void clone(PpTuState* dst, const int8_t* ids, uint32_t n, uint32_t words) {
        auto base = initial.states.data();
        auto snapshots = pchs.states.data();
        uint32_t saved = pchs.count;
        gpu::KernelTimer::record(queue().parallel_for<Clone>(sycl::nd_range<1>(size_t(n)*128, 128), [=](sycl::nd_item<1> item) {
            const size_t t = item.get_group_linear_id();
            const uint32_t lane = item.get_local_linear_id();
            const int id = ids ? ids[t] : -1;
            if (id < -1 || (id >= 0 && uint32_t(id) >= saved)) {
                if (!lane) dst[t].err_code = PP_ERR_PCH_ID;
                return;
            }
            auto& src = id >= 0 ? snapshots[id] : base[0];
            auto& out = dst[t];
            for (uint32_t i = lane; i < src.hash_cap; i += 128) out.hash_head[i] = src.hash_head[i];
            for (uint32_t i = lane; i < src.num_macros; i += 128) out.macros[i] = src.macros[i];
            for (uint32_t i = lane; i < PP_BLOOM_WORDS; i += 128) out.bloom[i] = src.bloom[i];
            for (uint32_t i = lane; i < words; i += 128) out.pragma_once[i] = src.pragma_once[i];
            if (!lane) {
                out.num_macros = src.num_macros;
                out.epoch = src.epoch;
            }
        }));
    }

    // One ready TU per work-item. Both forced headers and PCH snapshots run
    // the same directive interpreter, with private stacks in USM.
    uint32_t skeleton(const GpuVfs& vfs, TuDesc* tus, uint32_t n, const int8_t* ids, StatePool& pool) {
        auto states = pool.prepare(vfs, n);
        const bool tmpl = tus == nullptr;
        const uint32_t words = (vfs.num_files + 31) / 32 + 1;
        const auto sh = shared();
        const auto dirs = index.dirs.data();
        const auto begin = index.first.data(), end = index.last.data(), lines = index.base_line.data();
        const auto guards = index.pure_guard.data();
        const auto defs = index.predefs.data();
        const uint32_t nd = index.n_dirs, np = index.n_predefs;
        auto sizes = counts.ensure(size_t(n) + 1);
        auto status = errors.ensure(n);

        struct alignas(16) Stack {
            PpIncFrame files[PP_MAX_INC_DEPTH];
            uint32_t branches[PP_MAX_IF_DEPTH];
            char bytes[256 * 1024];
        };
        const size_t workers = worker_count(n, 1, 8, 0, sizeof(Stack));
        auto stacks = reinterpret_cast<Stack*>(scratch.ensure(checked_mul(workers, sizeof(Stack))));
        uint32_t limit = std::min(65536u, std::max(256u, nd + 32));
        for (;;) {
            auto chunks = raw.ensure(checked_mul(n, limit));
            if (tmpl) {
                queue().memset(pool.hashes.data(), 0xff, pool.hashes.capacity() * sizeof(uint16_t));
                queue().fill(pool.blooms.data(), 0u, PP_BLOOM_WORDS);
                queue().fill(pool.once.data(), 0u, words);
            } else {
                clone(states, ids, n, words);
            }
            auto event = KernelTimer::record(queue().parallel_for<Skeleton>(sycl::nd_range<1>(scalar_groups(workers), 1),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(8)]] {
                const auto index = scalar_worker(item.get_group_linear_id());
                if (index >= workers) return;
                auto& stack = stacks[index];
                for (size_t t = index; t < n; t += workers) {
                    PpScratch tmp{stack.bytes, 0, sizeof(stack.bytes)};
                    auto state = states[t];
                    if (tmpl) state.num_macros = state.epoch = state.err_code = 0;
                    uint32_t count = 0;
                    if (!state.err_code)
                        run_pp_skeleton_one(t, tmpl ? -1 : tus[t].vfs_file_id, tmpl, vfs, sh, state, tmp,
                                            dirs, nd, begin, end, lines, guards, defs, np,
                                            chunks + t*limit, limit, count, stack.files, stack.branches,
                                            ids && ids[t] >= 0);
                    states[t] = state;
                    sizes[t] = count;
                    status[t] = state.err_code ? state.err_code : tmp.err_code;
                }
            }));
            std::vector<int32_t> result(n);
            gpu::memcpy(result.data(), status, n * sizeof(int32_t));
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-PP] directives template=%d tus=%u time=%.3fms\n",
                             tmpl, n, elapsed_ms(event));
            bool retry = false;
            for (uint32_t t = 0; t < n; ++t) {
                if (result[t] == PP_ERR_CHUNKS && limit < 65536) retry = true;
                else if (result[t])
                    throw std::runtime_error("preprocessor skeleton TU " + std::to_string(t) +
                                             ": " + pp_error_message(result[t]));
            }
            if (!retry) return limit;
            limit = std::min(limit * 2, 65536u);
            pool.prepare(vfs, n);
        }
    }

    uint32_t partition(uint32_t n, uint32_t limit) {
        auto in = raw.data();
        auto sizes = counts.data();
        auto off = offsets.ensure(size_t(n) + 1);
        uint32_t total = scan_counts(scan, sizes, off, n);
        if (!total) throw std::runtime_error("preprocessor omitted TU terminator");
        auto flat = compact.ensure(total);
        gpu::KernelTimer::record(queue().parallel_for<Compact>(sycl::nd_range<1>(size_t(n) * 128, 128),
                [=](sycl::nd_item<1> item) {
            size_t t = item.get_group_linear_id();
            for (uint32_t i = item.get_local_linear_id(); i < sizes[t]; i += 128)
                flat[off[t] + i] = in[t*limit + i];
        }));
        auto cnt = partitions.ensure(size_t(total) + 1);
        auto start = starts.ensure(size_t(total) + 1);
        k_pp_presplit_count(flat, total, index.gap_count.data(), index.n_gaps, cnt);
        const uint32_t expanded = scan_counts(scan, cnt, start, total);
        k_pp_presplit_emit(flat, total, index.gap_offset.data(), index.gap_count.data(),
                           index.subchunks.data(), index.n_gaps, start, split.ensure(expanded));
        k_pp_remap_tu_chunks(off, start, n, tu_first.ensure(size_t(n) + 1), tu_count.ensure(size_t(n) + 1));
        return expanded;
    }

    // Publish lengths only after all reservations and workers succeed.
    uint32_t expand(const GpuVfs& vfs, const PpChunk* chunks, uint32_t n, const PpTuState* states) {
        if (!n) return 0;
        const auto sh = shared();
        const auto bloom = index.global_bloom.data();
        auto len = lengths.ensure(size_t(n) + 1);
        auto pos = positions.ensure(size_t(n) + 1);
        auto where = starts.ensure(n);
        struct Progress {
            uint64_t used;
            uint32_t needed, next;
            int32_t error;
            uint32_t tu;
        };
        DeviceBuffer<Progress> progress;
        auto result = progress.ensure(1);
        // Most inputs are short split pieces. Keep a bounded high-water mark
        // across waves and retry single-chunk overflows inline into stage.
        size_t stage_bytes = std::clamp<size_t>(size_t(n) * 4096, 1 << 16, 8 << 20);
        constexpr uint32_t scratch_bytes = 256 * 1024;
        const size_t scratch_off = align_up(sizeof(PpIterFrame) * PP_ITER_MAX_STK, 16);
        const size_t ccache_off = align_up(scratch_off + scratch_bytes,
                                           std::max<size_t>(16, alignof(PpCallCache)));
        const size_t cc_text_off = align_up(ccache_off + sizeof(PpCallCache), 16);
        const size_t out_off = align_up(cc_text_off + PP_CCACHE_TEXT_CAP, 16);
        for (;;) {
            auto buf = stage.ensure(stage_bytes);
            size_t cap = stage.capacity();
            size_t wanted = worker_count(n, 1, 8, 0, 0);
            const size_t room = std::min(caps().max_alloc_bytes,
                                         checked_add(memory_budget().available_bytes / 2, scratch.capacity()));
            size_t stride = align_up(out_off + size_t(output_bytes), 16);
            if (room < stride && output_bytes > kMinOutputBytes) {
                if (room > out_off) {
                    const size_t fit = (room - out_off) & ~size_t(63);
                    output_bytes = uint32_t(std::clamp<size_t>(fit, kMinOutputBytes, output_bytes));
                } else {
                    output_bytes = kMinOutputBytes;
                }
                stride = align_up(out_off + size_t(output_bytes), 16);
            }
            size_t workers = std::min(wanted, room / stride);
            if (!workers) throw MemoryError("preprocessor expansion cannot fit one worker");
            auto work = scratch.ensure(checked_mul(workers, stride));
            const uint32_t out_cap = output_bytes;
            queue().memset(result, 0, sizeof(Progress));
            auto event = KernelTimer::record(queue().parallel_for<Expand>(sycl::nd_range<1>(workers, 1),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(8)]] {
                auto base = work + item.get_global_linear_id() * stride;
                auto stack = reinterpret_cast<PpIterFrame*>(base);
                auto cc = reinterpret_cast<PpCallCache*>(base + ccache_off);
                auto cc_text = base + cc_text_off;
                auto tmp = base + out_off;
                cc->seq = 0;
                cc->text_pos = 0;
                for (uint32_t j = 0; j < PP_CCACHE_SIZE; ++j) cc->entries[j].tag = 0;
                // Claim later chunks as workers finish. Indexed lengths and
                // positions keep output in source order, including continuations.
                for (size_t i = item.get_global_linear_id(); i < n;
                     i = workers < n ? workers + atomic_add(&result->next, 1u) : n) {
                    const auto c = chunks[i];
                    if (c.flags & CHK_CONT_PREV) { len[i] = 0; continue; }
                    if (c.flags & CHK_TU_END) { len[i] = 1; continue; }
                    if (c.flags & CHK_TMPL_BLOB) { len[i] = c.src_len; continue; }
                    if (c.flags & CHK_RAW_COPY_SAFE) { len[i] = uint64_t(c.src_len) + 1; continue; }

                    PpScratch scr{base + scratch_off, 0, scratch_bytes};
                    const auto& state = states[c.tu_id];
                    const char* input = vfs.d_data + c.src_off;
                    uint32_t bytes = c.src_len;
                    if (c.flags & CHK_HAS_CONT) {
                        // A directive interrupted a macro argument list. Reassemble
                        // only the selected branches, with a newline per fragment.
                        uint32_t avail = 0;
                        char* joined = scr.alloc_up_to(scratch_bytes, avail);
                        uint32_t used = 0;
                        for (size_t j = i; j < n && chunks[j].tu_id == c.tu_id; ++j) {
                            const auto part = chunks[j];
                            if (j > i && !(part.flags & CHK_CONT_PREV)) break;
                            if (part.src_len >= avail - used) {
                                scr.fail(PP_ERR_SCRATCH);
                                break;
                            }
                            for (uint32_t k = 0; k < part.src_len; ++k)
                                joined[used++] = vfs.d_data[part.src_off + k];
                            joined[used++] = '\n';
                        }
                        scr.restore((used + 7u) & ~7u);
                        input = joined;
                        bytes = used;
                    }
                    const uint32_t exp_mark = scr.mark();
                    cc->seq++;
                    cc->text_pos = 0;
                    PpOutBuf out{tmp, out_cap, 0, false};
                    PpExpCtx ctx{&state, &sh, &vfs, state.bloom, &scr, nullptr, bloom, nullptr, nullptr,
                                 c.file_id, c.epoch, false, false, cc, cc_text, tmp, 9999, {}};
                    uint64_t off = 0;
                    for (int attempt = 0; attempt < 2; ++attempt) {
                        if (!scr.err_code) pp_expand_iter(ctx, c.line_start, input, bytes, out, stack);
                        out.putc('\n');
                        if (scr.err_code) {
                            if (atomic_cas(&result->error, 0, scr.err_code) == 0) result->tu = c.tu_id;
                            return;
                        }
                        if (out.len > uint32_t(INT32_MAX) - 16u ||
                            (out.overflow && (attempt || out.len <= out.cap))) {
                            if (atomic_cas(&result->error, int32_t(0), int32_t(PP_ERR_STAGE)) == 0) result->tu = c.tu_id;
                            return;
                        }
                        if (attempt == 0) {
                            if (!out.overflow) {
                                off = atomic_add(&result->used, uint64_t(out.len));
                                if (off + out.len <= cap) {
                                    for (uint32_t k = 0; k < out.len; ++k) buf[off + k] = tmp[k];
                                    where[i] = uint32_t(off);
                                    len[i] = out.len;
                                }
                                break;
                            }
                            atomic_max(&result->needed, out.len);
                            off = atomic_add(&result->used, uint64_t(out.len));
                            if (off + out.len <= cap) {
                                scr.restore(exp_mark);
                                ctx.ccache = nullptr;
                                ctx.cc_text = nullptr;
                                ctx.root_out_buf = nullptr;
                                ctx.used_dynamic_builtin = false;
                                ctx.min_hs_hit = 9999;
                                out = PpOutBuf{buf + off, out.len, 0, false};
                            } else {
                                break;
                            }
                        } else {
                            where[i] = uint32_t(off);
                            len[i] = out.len;
                        }
                    }
                }
            }));
            auto done = read(result);
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-PP] expansion chunks=%u workers=%zu output=%u time=%.3fms\n",
                             n, workers, out_cap, elapsed_ms(event));
            if (done.error)
                throw std::runtime_error("preprocessor expansion TU " + std::to_string(done.tu) +
                                         ": " + pp_error_message(done.error));
            if (done.needed > output_bytes && output_bytes < kMaxOutputBytes) {
                uint32_t hint = checked_offset(align_up(std::min<uint32_t>(done.needed, kMaxOutputBytes), 64),
                                               kMaxOutputBytes);
                if (hint > output_bytes) output_bytes = hint;
            }
            if (done.used <= cap) break;
            stage_bytes = checked_offset(done.used, INT32_MAX);
        }
        queue().fill(len + n, uint64_t(0), 1);
        exclusive_scan(queue(), scan, len, pos, size_t(n) + 1);
        return checked_offset(read(pos + n), INT32_MAX - 64);
    }

    void gather(const GpuVfs& vfs, const PpChunk* chunks, uint32_t n, char* dst) {
        auto text = forced_text.data();
        auto buf = stage.data();
        auto where = starts.data();
        auto pos = positions.data();
        gpu::KernelTimer::record(queue().parallel_for<Gather>(sycl::nd_range<1>(size_t(n) * 32, 32),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            size_t i = item.get_group_linear_id();
            auto lane = item.get_local_linear_id();
            auto c = chunks[i];
            if (c.flags & CHK_CONT_PREV) return;
            char* out = dst + pos[i];
            if (c.flags & CHK_TU_END) {
                if (!lane) *out = 0;
                return;
            }
            const bool raw_copy = c.flags & CHK_RAW_COPY_SAFE;
            const char* src = (c.flags & CHK_TMPL_BLOB) ? text :
                              raw_copy ? vfs.d_data + c.src_off : buf + where[i];
            uint32_t len = uint32_t(pos[i + 1] - pos[i]) - raw_copy;
            for (uint32_t k = lane; k < len; k += 32) out[k] = src[k];
            if (raw_copy && !lane) out[len] = '\n';
        }));
    }

    void build(const GpuVfs& vfs) {
        index.build(vfs, scan);
        skeleton(vfs, nullptr, 1, nullptr, initial);
        uint32_t n = read(counts.data());
        if (n) {
            forced_size = expand(vfs, raw.data(), n, initial.states.data());
            gather(vfs, raw.data(), n, forced_text.ensure(size_t(forced_size) + 16));
        }
        data = vfs.d_data;
    }

    void run(const GpuVfs& vfs, TuDesc* tus, uint32_t n, TokenStreamSoA* tokens,
             bool save_pchs, const int8_t* ids) {
        auto& pool = save_pchs ? pchs : wave;
        uint32_t total;
        if (save_pchs) {
            // Refresh and save both change the state behind a PCH slot.
            planned_chunks = 0;
            const auto limit = skeleton(vfs, tus, n, ids, pool);
            if (!tokens) return;
            total = partition(n, limit);
        } else {
            std::vector<TuDesc> desc(n);
            gpu::memcpy(desc.data(), tus, checked_bytes<TuDesc>(n));
            std::vector<int32_t> files(n);
            for (uint32_t i = 0; i < n; ++i) files[i] = desc[i].vfs_file_id;
            std::vector<int8_t> mapping(ids ? n : 0);
            if (ids) gpu::memcpy(mapping.data(), ids, n);
            const bool hit = planned_chunks && files == planned_files && mapping == planned_pchs;
            if (!hit) {
                const auto limit = skeleton(vfs, tus, n, ids, pool);
                planned_chunks = partition(n, limit);
                planned_files = std::move(files);
                planned_pchs = std::move(mapping);
            }
            total = planned_chunks;
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-PP] plan %s tus=%u chunks=%u\n", hit ? "hit" : "miss", n, total);
        }
        const uint32_t bytes = expand(vfs, split.data(), total, pool.states.data());
        if (bytes + 64 > tokens->src_cap) {
            tokens->src_cap = tokens->src_size = 0;
            gpu::free(std::exchange(tokens->d_src, nullptr));
            tokens->d_src = gpu::malloc_device<char>(bytes + 64);
            tokens->src_cap = bytes + 64;
        }
        gather(vfs, split.data(), total, tokens->d_src);
        auto first = tu_first.data();
        auto pos = positions.data();
        gpu::KernelTimer::record(queue().parallel_for<Ranges>(sycl::range<1>(n), [=](sycl::id<1> id) {
            const auto t = id[0];
            tus[t].pp_off = uint32_t(pos[first[t]]);
            tus[t].pp_len = uint32_t(pos[first[t + 1]] - pos[first[t]]);
        }));
        queue().memset(tokens->d_src + bytes, 0, 64);
        tokens->src_size = bytes;
    }
};

inline std::unique_ptr<Cache> cache;

inline void preprocess(const GpuVfs& vfs, TuDesc* tus, uint32_t n, TokenStreamSoA* tokens,
                       double& ms, bool save_pchs, const int8_t* ids) {
    if (!n || !tus || (save_pchs && ids)) throw std::invalid_argument("invalid preprocessor batch");
    KernelTimer timer;
    try {
        if (!cache || cache->data != vfs.d_data) {
            cache = std::make_unique<Cache>();
            cache->build(vfs);
        }
        cache->run(vfs, tus, n, tokens, save_pchs, ids);
        ms = timer.finish();
    } catch (...) {
        cache.reset();
        if (tokens) tokens->src_size = 0;
        throw;
    }
}

} // namespace gpu::pp

inline void pp_invalidate_cache() { gpu::pp::cache.reset(); }
inline void pp_release_cache() { gpu::pp::cache.reset(); }

inline void run_gpu_preprocessor(const GpuVfs& vfs, TuDesc* tus, uint32_t n,
                                 TokenStreamSoA& tokens, double& ms,
                                 bool save_pchs = false, const int8_t* ids = nullptr) {
    gpu::pp::preprocess(vfs, tus, n, &tokens, ms, save_pchs, ids);
}

inline void run_gpu_pp_refresh_pch_states(const GpuVfs& vfs, TuDesc* tus, uint32_t n, double& ms) {
    gpu::pp::preprocess(vfs, tus, n, nullptr, ms, true, nullptr);
}
