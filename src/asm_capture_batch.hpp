#pragma once

#include "gpu_sizes.hpp"
#include <cstddef>

namespace gpu {

// Coalesce contiguous (dst_off, src_off) function IR slices into a single
// copy span per contiguous run. Returns true if at least one span was emitted.
template <typename MetaRange, typename OffsetRange, typename SkipFn, typename EmitFn>
inline bool coalesce_ir_copy_spans(size_t func_count,
                                   const MetaRange& metas,
                                   const OffsetRange& func_op_offs,
                                   SkipFn&& should_skip,
                                   EmitFn&& emit_span) {
    bool any = false;
    bool has_run = false;
    size_t run_dst = 0, run_src = 0, run_len = 0;
    for (size_t i = 0; i < func_count; ++i) {
        if (should_skip(i)) continue;
        const size_t len = metas[i].ir_len;
        if (!len) continue;
        const size_t dst = func_op_offs[i];
        const size_t src = metas[i].ir_off;
        if (has_run && dst == run_dst + run_len && src == run_src + run_len) {
            run_len += len;
        } else {
            if (has_run) {
                emit_span(run_dst, run_src, run_len);
                any = true;
            }
            has_run = true;
            run_dst = dst;
            run_src = src;
            run_len = len;
        }
    }
    if (has_run) {
        emit_span(run_dst, run_src, run_len);
        any = true;
    }
    return any;
}

} // namespace gpu
