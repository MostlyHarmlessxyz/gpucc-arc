#pragma once
#include "gpu_algorithms.hpp"

namespace gpu::lexer {

class Reduce;
class Starts;
class Count;
class Emit;
class Classify;

// The caller owns the source and each token column. A failed growth must
// leave a stream that can be discarded or retried with a smaller batch.
inline void release_tokens(TokenStreamSoA& ts) {
    ts.cap_tokens = ts.total_tokens = 0;
    gpu::free(std::exchange(ts.d_kind, nullptr));
    gpu::free(std::exchange(ts.d_off, nullptr));
    gpu::free(std::exchange(ts.d_len, nullptr));
    gpu::free(std::exchange(ts.d_flags, nullptr));
    gpu::free(std::exchange(ts.d_val, nullptr));
    gpu::free(std::exchange(ts.d_match, nullptr));
    gpu::free(std::exchange(ts.d_depth, nullptr));
    gpu::free(std::exchange(ts.d_line, nullptr));
}

inline void reserve_tokens(TokenStreamSoA& ts, uint32_t count) {
    if (count <= ts.cap_tokens) return;
    release_tokens(ts);
    try {
        ts.d_kind = malloc_device<uint8_t>(count);
        ts.d_off = malloc_device<uint32_t>(count);
        ts.d_len = malloc_device<uint32_t>(count);
        ts.d_flags = malloc_device<uint16_t>(count);
        ts.d_val = malloc_device<uint64_t>(count);
        ts.d_match = malloc_device<uint32_t>(count);
        ts.d_depth = malloc_device<int32_t>(count);
        ts.cap_tokens = count;
    } catch (...) {
        release_tokens(ts);
        throw;
    }
}

struct Cache {
    AlgorithmScratch scratch;
    DeviceBuffer<uint64_t> transitions;
    DeviceBuffer<uint32_t> reversed_starts;

    void run(TokenStreamSoA& ts, double& dfa_ms, double& tok_ms) {
        auto& q = queue();
        const char* src = ts.d_src;
        const uint32_t n = ts.src_size;
        const uint32_t chunks = (n - 1) / LEX_CHUNK + 1;
        const sycl::nd_range<1> tiles(align_up(chunks, LEX_BLOCK), LEX_BLOCK);
        auto* prefix = transitions.ensure(chunks + 1);
        auto* reverse = reversed_starts.ensure(chunks);
        {
            KernelTimer timer;
            SlmLayout layout(caps().local_mem_bytes);
            auto words = layout.add<uint32_t>(LEX_BLOCK * LEX_PAD_W);
            KernelTimer::record(q.submit([&](sycl::handler& h) {
                auto storage = layout.allocate(h);
                h.parallel_for<Reduce>(tiles, [=](sycl::nd_item<1> it) {
                    lex_reduce_chunk(src, n, prefix, chunks, it.get_group_linear_id(),
                                     it.get_local_linear_id(), words.get(storage),
                                     [&] { gpu::barrier(it); });
                });
            }));
            exclusive_scan(q, scratch, prefix, prefix, chunks, DfaComposeOp{}, DFA_IDENTITY);
            // An item looks only inside its own chunk. A reverse minimum
            // supplies the next safe boundary when none was found, avoiding
            // quadratic rescans of long strings, comments and identifiers.
            KernelTimer::record(q.parallel_for<Starts>(sycl::range<1>(chunks), [=](sycl::id<1> id) {
                const uint32_t i = id[0];
                const uint32_t limit = i + 1 < chunks ? (i + 1) * LEX_CHUNK : n;
                reverse[chunks - 1 - i] = find_chunk_safe_start(
                    src, n, i * LEX_CHUNK, limit, dfa_apply(prefix[i], S_CODE));
            }));
            inclusive_scan(q, scratch, reverse, reverse, chunks, sycl::minimum<uint32_t>{}, n);
            dfa_ms = timer.finish();
        }

        // Reuse the DFA storage for forward source boundaries and token
        // offsets, including the extra element for the exclusive-scan total.
        auto* begin = reinterpret_cast<uint32_t*>(prefix);
        auto* offsets = begin + chunks;
        KernelTimer timer;
        auto count_event = KernelTimer::record(q.parallel_for<Count>(sycl::range<1>(chunks + 1),
                [=](sycl::id<1> id) {
            const uint32_t i = id[0];
            if (i == chunks) { offsets[chunks] = 0; return; }
            const uint32_t r = chunks - 1 - i;
            begin[i] = reverse[r];
            offsets[i] = lex_count_chunk(src, n, reverse[r], r ? reverse[r - 1] : n);
        }));
        exclusive_scan(q, scratch, offsets, offsets, chunks + 1);
        uint32_t count;
        gpu::memcpy(&count, offsets + chunks, sizeof(count));
        // The top bit of token indices marks references to PCH bodies.
        checked_offset(count, 0x7fffffffu);
        reserve_tokens(ts, count);
        if (!count) {
            tok_ms = timer.finish();
            return;
        }
        SlmLayout layout(caps().local_mem_bytes);
        auto spans = layout.add<uint32_t>(LEX_SMEM_TOKS);
        auto tags = layout.add<uint16_t>(LEX_SMEM_TOKS);
        auto* kinds = ts.d_kind;
        auto* off = ts.d_off;
        auto* len = ts.d_len;
        auto* flags = ts.d_flags;
        auto* values = ts.d_val;
        auto emit_event = KernelTimer::record(q.submit([&](sycl::handler& h) {
            auto storage = layout.allocate(h);
            h.parallel_for<Emit>(tiles, [=](sycl::nd_item<1> it) {
                lex_emit_chunks(src, n, begin, offsets, chunks, kinds, off, len, flags,
                                it.get_group_linear_id(), it.get_local_linear_id(),
                                spans.get(storage), tags.get(storage), [&] { gpu::barrier(it); });
            });
        }));
        auto classify_event = KernelTimer::record(q.parallel_for<Classify>(sycl::range<1>(count),
                [=](sycl::id<1> id) {
            lex_classify_token(src, kinds, off, len, values, flags, id[0]);
        }));
        tok_ms = timer.finish();
        if (std::getenv("GPUCC_TRACE")) {
            const double mc = elapsed_ms(count_event), me = elapsed_ms(emit_event);
            const double mcl = elapsed_ms(classify_event);
            std::fprintf(stderr, "[TRACE-LEX] dfa=%.2fms | cnt=%.2fms | scan=%.2fms | "
                         "emit=%.2fms | cls=%.2fms (chunks=%u toks=%u)\n",
                         dfa_ms, mc, tok_ms - mc - me - mcl, me, mcl, chunks, count);
        }
        ts.total_tokens = count;
    }
};

inline std::unique_ptr<Cache> cache;

} // namespace gpu::lexer

inline void lex_release_cache() { gpu::lexer::cache.reset(); }

// TU boundaries are represented by TK_EOF. The structural indexer turns
// those tokens into the per-TU token ranges.
inline void run_gpu_data_parallel_lexer(TokenStreamSoA& ts, TuDesc*, uint32_t,
                                        double& out_dfa_ms, double& out_tok_ms) {
    ts.total_tokens = 0;
    out_dfa_ms = out_tok_ms = 0;
    if (!ts.src_size) return;
    if (!ts.d_src || ts.src_size > ts.src_cap)
        throw std::invalid_argument("invalid lexer source buffer");
    auto& cache = gpu::lexer::cache;
    try {
        if (!cache) cache = std::make_unique<gpu::lexer::Cache>();
        cache->run(ts, out_dfa_ms, out_tok_ms);
    } catch (...) {
        lex_release_cache();
        throw;
    }
}
