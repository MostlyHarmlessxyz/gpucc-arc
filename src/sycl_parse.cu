#ifndef GPUCC_ARCH_D_ONLY
#define GPUCC_ARCH_D_ONLY
#endif
#include "sycl_program.hpp"
#include "gpu_parse_worker.hpp"
#include "gpu_xe_dispatch.hpp"
#include "gpu_algorithms.hpp"
#ifdef GPUCC_XE_MODULES
#include "gpu_native_kernel.hpp"
extern "C" const unsigned char _binary_d1_bin_start[], _binary_d1_bin_end[];
#endif

namespace gpu::d {
namespace {
static_assert(sizeof(IrOp) == 16);

class MatchReduce;
template <class Key> class MatchEmit;
template <class Key> class MatchLink;
class Plan;
class Stitch;
class Validate;

#ifdef GPUCC_XE_MODULES
constexpr int32_t retry_local = -101;

// A failed expression-only job has written only private scratch and its IR
// slice. Check this proof on misses, not across every token of every job.
// In particular, block-scope prototypes can publish symbols without an
// explicit extern, and a call can enter a different body via inlining.
inline bool local_retry_safe(const TokenStreamSoA& stream, const FuncJob& job, const TuEnv& env) {
    const auto& fn = env.types[job.type_id];
    if (fn.members_start > env.max_params || fn.members_count > env.max_params - fn.members_start ||
        fn.is_variadic || fn.base >= TID_VOIDPTR) return false;
    for (uint32_t p = job.body_start + 1; p < job.body_end; ++p) {
        const auto kind = stream.d_kind[p];
        if (kind == TK_INT || kind == TK_CHAR || kind == TK_FLOAT ||
            kind == TK_RETURN || kind == TK_IF || kind == TK_ELSE ||
            kind == TK_LPAREN || kind == TK_RPAREN || kind == TK_LBRACE || kind == TK_RBRACE ||
            (kind >= TK_STAR && kind <= TK_SEMI)) continue;
        if (kind != TK_IDENT || stream.d_kind[p + 1] == TK_LPAREN) return false;
        const auto hash = stream.d_val[p];
        if (hash == decl_fnv1a_cstr("__func__") || hash == decl_fnv1a_cstr("__FUNCTION__") ||
            hash == decl_fnv1a_cstr("__PRETTY_FUNCTION__")) return false;
        bool parameter = false;
        for (uint32_t i = 0; i < fn.members_count; ++i) {
            const auto& arg = env.params[fn.members_start + i];
            if (arg.type_id < TID_VOIDPTR && arg.name_hash == hash &&
                arg.name_len == stream.d_len[p] &&
                dev_streq(tu_str_ptr(env, stream.d_src, arg.name_off), arg.name_len,
                          stream.d_src + stream.d_off[p], stream.d_len[p])) {
                parameter = true;
                break;
            }
        }
        if (!parameter) return false;
    }
    return true;
}
#endif

// Find a complete chain at function scope or directly inside a braced for.
// A non-final chunk ends just before the 'else' connecting it to the next.
inline void plan_chain(const TokenStreamSoA& ts, const FuncJob& job, SplitPlan& plan,
                       bool scan_here, bool scan_loops) {
    const auto* k = ts.d_kind;
    const auto* match = ts.d_match;
    uint32_t end = job.body_end;
    const uint32_t target = std::max(PAR_TARGET_CHUNK_TOKS,
        (job.tok_len + PAR_MAX_CHUNKS_PER_FUNC - 1) / PAR_MAX_CHUNKS_PER_FUNC);
    for (uint32_t i = job.body_start + 1; i < end; ++i) {
        // A chain must cover half the function, so a loop this large is
        // the only possible enclosing statement. Keep the loop's header,
        // increment, prefix and suffix in the skeleton.
        if (scan_loops && k[i] == TK_FOR &&
            (k[i - 1] == TK_SEMI || k[i - 1] == TK_LBRACE || k[i - 1] == TK_RBRACE) &&
            k[i + 1] == TK_LPAREN && match[i + 1] > i + 1 && match[i + 1] < end - 1) {
            const uint32_t body = match[i + 1] + 1;
            if (k[body] == TK_LBRACE && match[body] < end && match[body] > body &&
                match[body] - body > job.tok_len / 2) {
                i = body;
                end = match[body];
                scan_here = true;
                scan_loops = false;
                continue;
            }
        }
        if (k[i] == TK_LBRACE || k[i] == TK_LPAREN || k[i] == TK_LBRACK) {
            if (match[i] <= i || match[i] >= end) return;
            i = match[i];
            continue;
        }
        if (!scan_here || k[i] != TK_IF || (k[i - 1] != TK_SEMI && k[i - 1] != TK_LBRACE &&
                                            k[i - 1] != TK_RBRACE)) continue;
        uint32_t count = 0, p = i;
        for (;;) {
            if (k[p + 1] != TK_LPAREN || match[p + 1] <= p + 1 || match[p + 1] >= end - 1) return;
            const uint32_t body = match[p + 1] + 1;
            if (k[body] != TK_LBRACE || match[body] <= body || match[body] >= end) break;
            if (!count || p - plan.starts[count - 1] >= target) {
                if (count == PAR_MAX_CHUNKS_PER_FUNC) return;
                plan.starts[count++] = p;
            }
            p = match[body] + 1;
            if (k[p] == TK_ELSE && k[p + 1] == TK_IF) { ++p; continue; }
            if (k[p] == TK_ELSE) {
                if (k[p + 1] != TK_LBRACE || match[p + 1] <= p + 1 || match[p + 1] >= end) break;
                p = match[p + 1] + 1;
            }
            if (count >= 2 && p - i >= job.tok_len / 2) {
                plan.left = i;
                plan.right = p;
                plan.mode = PAR_IFCHAIN;
                plan.shared_effects = true;
                plan.count = count;
                return;
            }
            i = p - 1;
            break;
        }
    }
}

// A complete braced if/else can precede the assignment suffix as one
// independent task. Keep both arms and their condition together.
inline uint32_t preceding_branch(const TokenStreamSoA& ts, uint32_t lb, uint32_t end) {
    const auto* k = ts.d_kind;
    const auto* match = ts.d_match;
    if (k[end - 1] != TK_RBRACE) return end;
    const uint32_t second = match[end - 1];
    if (second <= lb + 2 || second >= end || k[second - 1] != TK_ELSE ||
        k[second - 2] != TK_RBRACE) return end;
    const uint32_t first = match[second - 2];
    if (first <= lb + 1 || first >= second || k[first - 1] != TK_RPAREN) return end;
    const uint32_t cond = match[first - 1];
    if (cond <= lb + 1 || cond >= first || k[cond - 1] != TK_IF) return end;
    const auto before = k[cond - 2];
    return before == TK_LBRACE || before == TK_SEMI || before == TK_RBRACE ? cond - 1 : end;
}

// A long suffix of simple assignments needs no control-flow dispatch.
// Compile the expressions in parallel and concatenate their IR in source
// order. The generated program still observes every data dependency.
inline void plan_assignments(const TokenStreamSoA& ts, const FuncJob& job, SplitPlan& plan) {
    const auto* k = ts.d_kind;
    const auto* match = ts.d_match;
    uint32_t lb = job.body_start, rb = job.body_end;
    for (uint32_t i = lb + 1; i < rb; ++i) {
        if (k[i] == TK_FOR && k[i + 1] == TK_LPAREN && match[i + 1] < rb - 1) {
            const uint32_t body = match[i + 1] + 1;
            if (k[body] == TK_LBRACE && match[body] < rb && match[body] > body + job.tok_len / 2) {
                lb = body;
                rb = match[body];
                break;
            }
        }
        if (k[i] == TK_LBRACE || k[i] == TK_LPAREN || k[i] == TK_LBRACK) i = match[i];
    }
    const uint32_t target = std::max(PAR_TARGET_CHUNK_TOKS,
        (rb - lb + PAR_MAX_CHUNKS_PER_FUNC - 1) / PAR_MAX_CHUNKS_PER_FUNC);
    uint32_t count = 0, first = lb + 1;
    for (uint32_t i = first; i < rb; ++i) {
        if (k[i] == TK_LBRACE) {
            i = match[i];
            first = i + 1;
            count = 0;
        } else if (k[i] == TK_LPAREN || k[i] == TK_LBRACK) {
            i = match[i];
        } else if (k[i] == TK_SEMI) {
            // Accept x, x[index] or a parenthesized lvalue on the left.
            uint32_t op = first;
            if (k[first] == TK_IDENT) {
                ++op;
                if (k[op] == TK_LBRACK) op = match[op] + 1;
            } else if (k[first] == TK_LPAREN) op = match[first] + 1;
            if (op >= i || k[op] < TK_ASSIGN || k[op] > TK_OR_ASSIGN) {
                if (first != i) count = 0;
            } else if (!count || first - plan.starts[count - 1] >= target) {
                if (count == PAR_MAX_CHUNKS_PER_FUNC) return;
                plan.starts[count++] = first;
            }
            first = i + 1;
        }
    }
    if (first != rb || count < 2 || rb - plan.starts[0] < job.tok_len / 2) return;
    if (count < PAR_MAX_CHUNKS_PER_FUNC && plan.starts[0] - lb > target) {
        const uint32_t branch = preceding_branch(ts, lb, plan.starts[0]);
        if (plan.starts[0] - branch >= target) {
            for (uint32_t c = count; c; --c) plan.starts[c] = plan.starts[c - 1];
            plan.starts[0] = branch;
            ++count;
        }
    }
    plan.left = lb;
    plan.right = rb;
    plan.mode = PAR_SEQ;
    plan.shared_effects = true;
    plan.count = count;
}

// Cut a suffix at complete outer statements. Leave all leading
// declarations in the skeleton. The parser also rejects a declaration at
// fragment scope, where its binding would be invisible in later fragments.
inline void plan_statements(const TokenStreamSoA& ts, const FuncJob& job, SplitPlan& plan) {
    const auto* k = ts.d_kind;
    const auto* match = ts.d_match;
    const uint32_t rb = job.body_end;
    const uint32_t target = std::max(PAR_TARGET_CHUNK_TOKS,
        (job.tok_len + PAR_MAX_CHUNKS_PER_FUNC - 1) / PAR_MAX_CHUNKS_PER_FUNC);
    uint32_t count = 0;
    bool boundary = true;
    for (uint32_t i = job.body_start + 1; i < rb; ++i) {
        const uint8_t kind = k[i];
        if (kind == TK_DO) return;
        if (boundary && kind != TK_ELSE) {
            if (kind == TK_IF || kind == TK_FOR || kind == TK_WHILE ||
                (kind == TK_IDENT && k[i + 1] == TK_ASSIGN)) {
                if (!count || i - plan.starts[count - 1] >= target) {
                    if (count == PAR_MAX_CHUNKS_PER_FUNC) return;
                    plan.starts[count++] = i;
                }
            } else if (kind == TK_IDENT && k[i + 1] == TK_IDENT) {
                count = 0;
            } else if (kind != TK_IDENT && kind != TK_LPAREN && kind != TK_LBRACE &&
                       kind != TK_RETURN && kind != TK_GOTO && kind != TK_SEMI &&
                       kind != TK_STAR && kind != TK_INC && kind != TK_DEC) {
                count = 0;
            }
        }
        if (kind == TK_LPAREN || kind == TK_LBRACK || kind == TK_LBRACE) {
            if (match[i] <= i || match[i] >= rb) return;
            i = match[i];
        }
        boundary = kind == TK_SEMI || kind == TK_LBRACE;
    }
    if (!boundary || count < 2 || rb - plan.starts[0] < job.tok_len / 2) return;
    plan.left = job.body_start;
    plan.right = rb;
    plan.mode = PAR_SEQ;
    plan.shared_effects = true;
    plan.count = count;
}

// A split that might publish static storage, strings or symbols needs a
// clean declaration environment on failure. Reserve this path for long
// bodies. Ordinary switches retain inexpensive local retry.
inline void plan_region(const TokenStreamSoA& tokens, const FuncJob& job, const TuEnv& env,
                        bool expanded, SplitPlan& plan, sycl::nd_item<1> it) {
    const auto* k = tokens.d_kind;
    const auto* match = tokens.d_match;
    const uint32_t end = job.body_end;
    // Kernel-mode constant tracking only scans a bounded lookahead.
    const bool allow_splits = expanded && !(env.compile_flags & CF_KERNEL_MODEL);
    const bool large = allow_splits && job.tok_len >= 4 * PAR_TARGET_CHUNK_TOKS;
    // Scan adjacent tokens together. Only the final selection of boundaries
    // and the order-sensitive checks for named local tags need a serial walk.
    constexpr uint32_t reject = 1, effects = 2, statics = 4, has_for = 8;
    const auto group = it.get_group();
    uint32_t flags = 0, names = 0, switches = 0, first_tag = none, last_tag = 0;
    uint32_t span = 0, leftmost = none;
    for (size_t i = size_t(job.body_start) + 1 + it.get_local_linear_id();
         i < end; i += it.get_local_range(0)) {
        const uint8_t kind = k[i];
        // A fragment cannot see a constant established in a previous one.
        if (kind == TK_BUILTIN_CONSTANT_P || kind == TK_HASH || kind == TK_ASM ||
            kind == TK_EXTERN || kind == TK_ATTRIBUTE ||
            kind == TK_TYPEDEF || kind == TK_ELLIPSIS || kind == TK_ENUM) flags |= reject;
        if (kind == TK_GOTO && (k[i + 1] != TK_IDENT || i + 2 >= end || k[i + 2] != TK_SEMI))
            flags |= reject;
        if (kind == TK_STATIC) flags |= statics | effects;
        if (kind == TK_FOR) flags |= has_for;
        if ((kind == TK_RPAREN && k[i + 1] == TK_LPAREN) || kind == TK_STR || kind == TK_GOTO ||
            (kind >= TK_BUILTIN_MEMCPY && kind <= TK_BUILTIN_STRLEN)) flags |= effects;
        if (kind == TK_IDENT) {
            ++names;
            const uint64_t name = tokens.d_val[i];
            if (k[i + 1] == TK_LPAREN || name == decl_fnv1a_cstr("__func__") ||
                name == decl_fnv1a_cstr("__FUNCTION__") || name == decl_fnv1a_cstr("__PRETTY_FUNCTION__"))
                flags |= effects;
        }
        // Statement expressions can rewind the skeleton IR. A compound
        // literal may outlive a fragment that shares its frame slots.
        if (kind == TK_LBRACE) {
            if (k[i - 1] == TK_LPAREN) flags |= reject;
            if (k[i - 1] == TK_RPAREN) {
                const uint32_t open = match[i - 1];
                if (open <= job.body_start || open >= i - 1) flags |= reject;
                else {
                    const auto before = k[open - 1];
                    if (before != TK_IF && before != TK_WHILE && before != TK_FOR && before != TK_SWITCH)
                        flags |= reject;
                }
            }
        }
        if (kind == TK_STRUCT || kind == TK_UNION) {
            flags |= effects;
            if (k[i + 1] != TK_LBRACE) {
                first_tag = std::min(first_tag, uint32_t(i));
                last_tag = uint32_t(i);
            }
        }
        if (kind == TK_SWITCH) {
            ++switches;
            if (k[i + 1] != TK_LPAREN || match[i + 1] <= i + 1 || match[i + 1] >= end - 1) {
                flags |= reject;
                continue;
            }
            const uint32_t left = match[i + 1] + 1, right = match[left];
            if (k[left] != TK_LBRACE || right >= end || right <= left) flags |= reject;
            else if (right - left > span) { span = right - left; leftmost = left; }
        }
    }
    flags = sycl::reduce_over_group(group, flags, sycl::bit_or<uint32_t>());
    if (flags & reject) return;
    switches = sycl::reduce_over_group(group, switches, sycl::plus<uint32_t>());
    const bool loop_chain = allow_splits && (flags & has_for) && !switches &&
                            job.tok_len >= 2 * PAR_TARGET_CHUNK_TOKS;
    const bool shared = (flags & effects) || switches > 1;
    if (!large && !loop_chain && (shared || !switches)) return;
    // compile_par_chunk reserves 10,000 local static names per fragment.
    if ((flags & statics) && sycl::reduce_over_group(group, names, sycl::plus<uint32_t>()) >= 10000)
        return;
    first_tag = sycl::reduce_over_group(group, first_tag, sycl::minimum<uint32_t>());
    last_tag = sycl::reduce_over_group(group, last_tag, sycl::maximum<uint32_t>());
    const uint32_t longest = sycl::reduce_over_group(group, span, sycl::maximum<uint32_t>());
    const uint32_t lb = sycl::reduce_over_group(group, span == longest ? leftmost : none,
                                                sycl::minimum<uint32_t>());
    if (it.get_local_linear_id()) return;
    const uint32_t rb = lb == none ? 0 : lb + longest;
    uint32_t new_tag = none, last_use = none;
    for (uint32_t i = first_tag; i <= last_tag; ++i) {
        const uint8_t kind = k[i];
        if (kind == TK_STRUCT || kind == TK_UNION) {
            if (k[i + 1] == TK_IDENT && i + 2 < end) {
                const uint32_t p = i + 1;
                uint32_t id;
                const bool found = tu_lookup_tag_tid(env, tokens.d_src, tokens.d_val[p],
                    tokens.d_src + tokens.d_off[p], tokens.d_len[p], id);
                if (k[i + 2] == TK_LBRACE) {
                    // Keep a local tag definition and its uses in one part.
                    if (found || new_tag != none) return;
                    new_tag = last_use = p;
                } else if (!found) {
                    if (new_tag == none || k[new_tag - 1] != kind ||
                        tokens.d_val[new_tag] != tokens.d_val[p] ||
                        !dev_streq(tokens.d_src + tokens.d_off[new_tag], tokens.d_len[new_tag],
                                   tokens.d_src + tokens.d_off[p], tokens.d_len[p])) return;
                    last_use = p;
                } else if (id >= env.num_types || !env.types[id].is_complete) return;
            } else if (k[i + 1] != TK_LBRACE) return;
        }
    }
    auto check_tag = [&] {
        if (new_tag == last_use || !plan.count) return;
        for (uint32_t c = 0; c < plan.count; ++c)
            if (new_tag < plan.starts[c] && plan.starts[c] <= last_use) plan.count = 0;
        if (new_tag < plan.right && plan.right <= last_use) plan.count = 0;
    };
    if (longest < PAR_MIN_REGION_TOKS || longest < job.tok_len / 2) {
        if (large || loop_chain) {
            plan_chain(tokens, job, plan, large, loop_chain);
            if (large && !plan.count && !switches) plan_assignments(tokens, job, plan);
            if (large && !plan.count && !switches) plan_statements(tokens, job, plan);
            check_tag();
        }
        return;
    }
    // A split must start at a top-level arm. Bound the number of labels
    // per chunk as well as token length for generated switches of tiny arms.
    const uint32_t target = std::max(PAR_TARGET_CHUNK_TOKS,
        (rb - lb + PAR_MAX_CHUNKS_PER_FUNC - 1) / PAR_MAX_CHUNKS_PER_FUNC);
    constexpr uint32_t max_arms = std::extent_v<decltype(ParChunkResult::ret_patches)>;
    uint32_t count = 0, arms = 0;
    bool previous_boundary = false;
    for (uint32_t p = lb + 1; p < rb; ++p) {
        if (k[p] == TK_LBRACE || k[p] == TK_LPAREN || k[p] == TK_LBRACK) {
            if (match[p] <= p || match[p] >= rb) return;
            p = match[p];
        } else if (k[p] == TK_CASE || k[p] == TK_DEFAULT) {
            if (!count && p != lb + 1) {
                // A declaration before the first case is part of the
                // snapshot. Do not let the skeleton swallow a nested label.
                if (p != lb + 4 || k[lb + 1] != TK_IDENT || k[lb + 2] != TK_IDENT ||
                    k[lb + 3] != TK_SEMI) return;
                uint32_t id;
                if (!tu_lookup_typedef_tid(env, tokens.d_src, tokens.d_val[lb + 1],
                        tokens.d_src + tokens.d_off[lb + 1], tokens.d_len[lb + 1], id) ||
                    id >= env.num_types || env.types[id].kind == TY_FUNC) return;
            }
            // In "if (x) case 1: case 2: stmt" both labels are part of
            // the controlled statement. Keep the entire run in one part.
            const bool boundary = !count || k[p - 1] == TK_SEMI || k[p - 1] == TK_RBRACE ||
                (previous_boundary && p >= lb + 4 && k[p - 3] == TK_CASE &&
                 k[p - 2] == TK_INT && k[p - 1] == TK_COLON);
            previous_boundary = boundary;
            if (!count || (boundary && (p - plan.starts[count - 1] >= target || arms == max_arms))) {
                if (count == PAR_MAX_CHUNKS_PER_FUNC) return;
                plan.starts[count++] = p;
                arms = 0;
            }
            if (++arms > max_arms) return;
        }
    }
    if (count >= 2) {
        plan.left = lb;
        plan.right = rb;
        plan.mode = PAR_SWITCH;
        plan.shared_effects = shared;
        plan.count = count;
        check_tag();
    }
}

inline bool is_branch(const IrOp& op) { return op.op == IR_JMP || op.op == IR_JCC; }

// The skeleton owns the outer control flow and its stack layout. Branches
// within each fragment are relative to that fragment until this pass.
inline bool stitch(const ParFuncDesc& pd, const ParChunkResult* chunks,
                   const IrOp* fragments, IrOp* dst, IrFuncMeta& result, uint32_t limit,
                   const TuEnv& env, const char* src, sycl::nd_item<1> it) {
    const uint32_t lane = it.get_local_linear_id();
    const bool is_switch = pd.mode == PAR_SWITCH;
    const auto* skeleton = fragments + pd.skel_ir_off;
    if (!pd.skel_ok || pd.suffix_skel_pos > pd.skel_ir_len ||
        pd.hole_ir_pos + 3 != pd.suffix_skel_pos || (is_switch && (pd.sw_j_disp >= pd.hole_ir_pos ||
        skeleton[pd.sw_j_disp].op != IR_JMP)) ||
        pd.frame_imm_at >= pd.hole_ir_pos) return false;
    for (uint32_t i = pd.hole_ir_pos; i < pd.suffix_skel_pos; ++i)
        if (skeleton[i].op != IR_JMP) return false;
    uint32_t base[PAR_MAX_CHUNKS_PER_FUNC];
    int32_t frame = pd.skel_frame_used;
    uint32_t pos = pd.hole_ir_pos;
    uint32_t def = none;
    for (uint32_t c = 0; c < pd.num_chunks; ++c) {
        const auto& part = chunks[pd.chunk_base + c];
        // A following sequence fragment starts with live control flow.
        // Reparse if it should instead skip dead code up to a label.
        if (part.abort_flag || part.err_code || (is_switch && part.num_exits) ||
            (pd.mode == PAR_SEQ && c + 1 < pd.num_chunks && part.ended_dead) ||
            (!is_switch && part.num_breaks && !pd.has_outer_loop) ||
            (part.num_conts && !pd.has_outer_loop) || pos > limit || part.ir_len > limit - pos)
            return false;
        frame = std::max(frame, part.frame_used);
        base[c] = pos;
        if (part.default_pos >= 0) {
            if (def != none) return false;
            def = pos + uint32_t(part.default_pos);
        }
        for (uint32_t i = lane; i < part.ir_len; i += it.get_local_range(0)) {
            auto op = fragments[part.ir_off + i];
            if (is_branch(op) && op.imm != none) op.imm += base[c];
            dst[pos + i] = op;
        }
        pos += part.ir_len;
    }
    // All early exits above depend only on shared, immutable descriptors.
    // The leader can now patch branches in the copied fragments.
    gpu::barrier(it);
    if (lane) return true;

    X64IrRec out{dst, pos, limit, 0, false, 0};
    uint32_t dispatch = none;
    if (is_switch) {
        const uint32_t after = out.jmp_rel32();
        dispatch = out.pos;
        out.mov_rm64(RAX, RBP, pd.sw_expr_slot);
        for (uint32_t c = 0; c < pd.num_chunks; ++c) {
            const auto& part = chunks[pd.chunk_base + c];
            for (uint32_t i = 0; i < part.num_cases; ++i) {
                const auto& arm = part.cases[i];
                if (arm.val >= INT32_MIN && arm.val <= INT32_MAX) out.cmp_ri64(RAX, int32_t(arm.val));
                else { out.mov_ri64(RCX, uint64_t(arm.val)); out.cmp_rr64(RAX, RCX); }
                out.patch_branch(out.jcc_rel32(CC_E), base[c] + arm.target_pos);
            }
        }
        if (def != none) out.patch_branch(out.jmp_rel32(), def);
        if (!out.overflow) out.patch_branch(after, out.pos);
    }
    const uint32_t suffix = out.pos;
    const uint32_t tail = pd.skel_ir_len - pd.suffix_skel_pos;
    if (out.overflow || suffix > limit || tail > limit - suffix) return false;
    auto shift = [&](uint32_t p) {
        return p >= pd.suffix_skel_pos ? suffix + (p - pd.suffix_skel_pos) : p;
    };
    for (uint32_t i = 0; i < pd.skel_ir_len; ++i) {
        if (i >= pd.hole_ir_pos && i < pd.suffix_skel_pos) continue;
        auto op = fragments[pd.skel_ir_off + i];
        if (is_branch(op) && op.imm != none) op.imm = shift(uint32_t(op.imm));
        dst[shift(i)] = op;
    }
    if (is_switch) dst[pd.sw_j_disp].imm = dispatch;
    // Intra-fragment jumps were already resolved by the parser. Remaining
    // jumps can target a label in the skeleton or any other fragment.
    auto resolve = [&](const GotoPatch& jump) {
        auto matches = [&](const LabelRec& label) {
            return jump.inline_id == label.inline_id && jump.hash == label.hash &&
                   jump.len == label.len && dev_streq(tu_str_ptr(env, src, jump.off), jump.len,
                                                     tu_str_ptr(env, src, label.off), label.len);
        };
        for (uint32_t i = 0; i < pd.skel_num_labels; ++i)
            if (matches(pd.skel_labels[i])) return shift(pd.skel_labels[i].code_pos);
        for (uint32_t c = 0; c < pd.num_chunks; ++c) {
            const auto& part = chunks[pd.chunk_base + c];
            for (uint32_t i = 0; i < part.num_labels; ++i)
                if (matches(part.labels[i])) return base[c] + part.labels[i].code_pos;
        }
        return none;
    };
    for (uint32_t i = 0; i < pd.skel_num_gotos; ++i) {
        const auto& jump = pd.skel_gotos[i];
        const auto target = resolve(jump);
        if (target == none) return false;
        dst[shift(jump.jmp_disp_at)].imm = target;
    }
    dst[pd.frame_imm_at].imm = (uint32_t(frame) + 15) & ~15u;
    for (uint32_t c = 0; c < pd.num_chunks; ++c) {
        auto& part = chunks[pd.chunk_base + c];
        for (uint32_t i = 0; i < part.num_gotos; ++i) {
            const auto& jump = part.gotos[i];
            const auto target = resolve(jump);
            if (target == none) return false;
            dst[base[c] + jump.jmp_disp_at].imm = target;
        }
        for (uint32_t i = 0; i < part.num_exits; ++i)
            dst[base[c] + part.exit_patches[i]].imm = suffix;
        for (uint32_t i = 0; i < part.num_breaks; ++i)
            dst[base[c] + part.break_patches[i]].imm = is_switch ? suffix : shift(pd.skel_brk_pos);
        for (uint32_t i = 0; i < part.num_rets; ++i)
            dst[base[c] + part.ret_patches[i]].imm = shift(pd.skel_epi_pos);
        for (uint32_t i = 0; i < part.num_conts; ++i)
            dst[base[c] + part.cont_patches[i]].imm = shift(pd.skel_cont_pos);
    }
    result.ir_len = suffix + tail;
    return true;
}

inline uint32_t ir_bound(uint32_t tokens) {
    return checked_offset(align_up(checked_add(checked_mul(tokens, 6), 1536), 16), INT32_MAX);
}

void reject(const FuncJob& job, const Failure& failure) {
    std::string msg = "D1 TU " + std::to_string(job.tu_id) + " function " +
                      std::to_string(job.sym_id) + " at token " + std::to_string(failure.token);
    switch (failure.code) {
        case bad_stack: throw MemoryError(msg + " parser stack failed in routine " + std::to_string(failure.routine));
        case bad_capacity: throw MemoryError(msg + " exhausted translation unit storage");
        case bad_ir: throw MemoryError(msg + " exhausted IR storage");
        case FC_ERR_CAPACITY: throw MemoryError(msg + " exhausted a function parser table");
        case FC_ERR_DEPTH: throw MemoryError(msg + " exceeded the parser depth limit");
        case FC_ERR_JUMP: throw std::runtime_error(msg + " unresolved jump target");
        case bad_cursor: throw std::runtime_error(msg + " incomplete function parse");
        case bad_target: throw std::runtime_error(msg + " unresolved IR branch");
        case bad_delimiter: throw std::runtime_error(msg + " unmatched delimiter");
        default: throw std::runtime_error(msg + " parse error " + std::to_string(failure.code));
    }
}

constexpr uint32_t MATCH_THREADS = 256;
constexpr uint32_t MATCH_EPT = 16;
constexpr uint32_t MATCH_TILE = MATCH_THREADS * MATCH_EPT;

inline unsigned match_bits(uint64_t count) {
    unsigned bits = 0;
    for (uint64_t v = count ? count - 1 : 0; v; v >>= 1) ++bits;
    return bits;
}

struct MatchCache {
    AlgorithmScratch scratch;
    DeviceBuffer<int32_t> pdeltas, bdeltas;
    DeviceBuffer<uint32_t> counts, eofs;
    DeviceBuffer<uint8_t> keys, sorted_keys;
    DeviceBuffer<uint32_t> values, sorted_values;

    void run(const TokenStreamSoA& stream) {
        auto& q = queue();
        const uint32_t n = stream.total_tokens;
        const uint32_t blocks = n / MATCH_TILE + (n % MATCH_TILE != 0);
        const sycl::nd_range<1> range(size_t(blocks) * MATCH_THREADS, MATCH_THREADS);
        auto* pdelta = pdeltas.ensure(blocks);
        auto* bdelta = bdeltas.ensure(blocks);
        auto* count = counts.ensure(blocks + 1);
        auto* eof = eofs.ensure(blocks + 1);
        const uint8_t* d_kind = stream.d_kind;
        uint32_t* d_match = stream.d_match;

        q.fill(count + blocks, 0u, 1);
        q.fill(eof + blocks, 0u, 1);

        KernelTimer::record(q.parallel_for<MatchReduce>(range, [=](sycl::nd_item<1> item) {
            const uint32_t bid = item.get_group_linear_id();
            const uint32_t lane = item.get_local_linear_id();
            const uint32_t base = bid * MATCH_TILE + lane * MATCH_EPT;
            int32_t my_pdelta = 0;
            int32_t my_bdelta = 0;
            uint32_t my_cnt = 0;
            uint32_t my_eof = 0;

            if (base + MATCH_EPT <= n) {
                const gpu::Uint4 v = *reinterpret_cast<const gpu::Uint4*>(d_kind + base);
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t word = w[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t k = static_cast<uint8_t>(word >> (b * 8));
                        if (k == TK_LPAREN) { ++my_pdelta; ++my_cnt; }
                        else if (k == TK_RPAREN) { --my_pdelta; ++my_cnt; }
                        else if (k == TK_LBRACK) { ++my_bdelta; ++my_cnt; }
                        else if (k == TK_RBRACK) { --my_bdelta; ++my_cnt; }
                        else if (k == TK_EOF) { ++my_eof; }
                    }
                }
            } else if (base < n) {
                const uint32_t lim = n - base;
                for (uint32_t b = 0; b < lim; ++b) {
                    const uint8_t k = d_kind[base + b];
                    if (k == TK_LPAREN) { ++my_pdelta; ++my_cnt; }
                    else if (k == TK_RPAREN) { --my_pdelta; ++my_cnt; }
                    else if (k == TK_LBRACK) { ++my_bdelta; ++my_cnt; }
                    else if (k == TK_RBRACK) { --my_bdelta; ++my_cnt; }
                    else if (k == TK_EOF) { ++my_eof; }
                }
            }

            const auto grp = item.get_group();
            const int32_t blk_pd = sycl::reduce_over_group(grp, my_pdelta, sycl::plus<int32_t>());
            const int32_t blk_bd = sycl::reduce_over_group(grp, my_bdelta, sycl::plus<int32_t>());
            const uint32_t blk_cnt = sycl::reduce_over_group(grp, my_cnt, sycl::plus<uint32_t>());
            const uint32_t blk_eof = sycl::reduce_over_group(grp, my_eof, sycl::plus<uint32_t>());
            if (lane == 0) {
                pdelta[bid] = blk_pd;
                bdelta[bid] = blk_bd;
                count[bid] = blk_cnt;
                eof[bid] = blk_eof;
            }
        }));

        exclusive_scan(q, scratch, pdelta, pdelta, blocks);
        exclusive_scan(q, scratch, bdelta, bdelta, blocks);
        exclusive_scan(q, scratch, count, count, blocks + 1);
        exclusive_scan(q, scratch, eof, eof, blocks + 1);

        uint32_t delims = 0, num_eofs = 0;
        gpu::memcpy(&delims, count + blocks, sizeof(delims));
        if (delims < 2) return;
        gpu::memcpy(&num_eofs, eof + blocks, sizeof(num_eofs));

        const unsigned depth_bits = match_bits(uint64_t(delims) * 2ull);
        const unsigned tu_bits = match_bits(uint64_t(num_eofs) + 1ull);
        const unsigned key_bits = depth_bits + 1u + tu_bits;

        auto emit_and_link = [&](auto key_tag) {
            using Key = decltype(key_tag);
            auto* input = reinterpret_cast<Key*>(keys.ensure(checked_bytes<Key>(delims)));
            auto* positions = values.ensure(delims);
            auto* output = reinterpret_cast<Key*>(sorted_keys.ensure(checked_bytes<Key>(delims)));
            auto* sorted = sorted_values.ensure(delims);
            const int64_t bias = static_cast<int64_t>(delims);

            KernelTimer::record(q.parallel_for<MatchEmit<Key>>(range, [=](sycl::nd_item<1> item) {
                const uint32_t bid = item.get_group_linear_id();
                const uint32_t lane = item.get_local_linear_id();
                const uint32_t block_base = bid * MATCH_TILE;
                const uint32_t tbase = block_base + lane * MATCH_EPT;
                const bool has_eof = eof[bid + 1] != eof[bid];

                uint8_t ks[MATCH_EPT];
                uint32_t tcnt = 0;
                int32_t my_pdelta = 0;
                int32_t my_bdelta = 0;
                uint32_t my_cnt = 0;
                uint32_t my_eof = 0;

                if (tbase + MATCH_EPT <= n) {
                    tcnt = MATCH_EPT;
                    const gpu::Uint4 v = *reinterpret_cast<const gpu::Uint4*>(d_kind + tbase);
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t word = w[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint8_t k = static_cast<uint8_t>(word >> (b * 8));
                            ks[wi * 4 + b] = k;
                            if (k == TK_LPAREN) { ++my_pdelta; ++my_cnt; }
                            else if (k == TK_RPAREN) { --my_pdelta; ++my_cnt; }
                            else if (k == TK_LBRACK) { ++my_bdelta; ++my_cnt; }
                            else if (k == TK_RBRACK) { --my_bdelta; ++my_cnt; }
                            else if (k == TK_EOF) { ++my_eof; }
                        }
                    }
                } else if (tbase < n) {
                    tcnt = n - tbase;
                    for (uint32_t b = 0; b < tcnt; ++b) {
                        const uint8_t k = d_kind[tbase + b];
                        ks[b] = k;
                        if (k == TK_LPAREN) { ++my_pdelta; ++my_cnt; }
                        else if (k == TK_RPAREN) { --my_pdelta; ++my_cnt; }
                        else if (k == TK_LBRACK) { ++my_bdelta; ++my_cnt; }
                        else if (k == TK_RBRACK) { --my_bdelta; ++my_cnt; }
                        else if (k == TK_EOF) { ++my_eof; }
                    }
                }

                const auto grp = item.get_group();
                const int32_t t_pd_off = sycl::exclusive_scan_over_group(grp, my_pdelta, sycl::plus<int32_t>());
                const int32_t t_bd_off = sycl::exclusive_scan_over_group(grp, my_bdelta, sycl::plus<int32_t>());
                const uint32_t t_cnt_off = sycl::exclusive_scan_over_group(grp, my_cnt, sycl::plus<uint32_t>());
                const uint32_t t_eof_off = has_eof
                    ? sycl::exclusive_scan_over_group(grp, my_eof, sycl::plus<uint32_t>())
                    : 0u;

                int32_t p_raw = pdelta[bid] + t_pd_off;
                int32_t b_raw = bdelta[bid] + t_bd_off;
                uint32_t out_pos = count[bid] + t_cnt_off;
                uint32_t cur_tu = eof[bid] + t_eof_off;

                for (uint32_t b = 0; b < tcnt; ++b) {
                    const uint8_t k = ks[b];
                    if (k == TK_LPAREN || k == TK_RPAREN || k == TK_LBRACK || k == TK_RBRACK) {
                        int32_t kd;
                        Key kind_bit;
                        if (k == TK_LPAREN) {
                            kd = p_raw++;
                            kind_bit = 0;
                        } else if (k == TK_RPAREN) {
                            kd = --p_raw;
                            kind_bit = 0;
                        } else if (k == TK_LBRACK) {
                            kd = b_raw++;
                            kind_bit = 1;
                        } else {
                            kd = --b_raw;
                            kind_bit = 1;
                        }
                        const Key biased = static_cast<Key>(static_cast<int64_t>(kd) + bias);
                        Key key = (kind_bit << depth_bits) | biased;
                        if (tu_bits) key |= static_cast<Key>(cur_tu) << (depth_bits + 1u);
                        input[out_pos] = key;
                        positions[out_pos] = tbase + b;
                        ++out_pos;
                    } else if (k == TK_EOF && has_eof) {
                        ++cur_tu;
                    }
                }
            }));

            radix_sort_pairs(q, scratch, input, output, positions, sorted, delims, 0, key_bits);

            KernelTimer::record(q.parallel_for<MatchLink<Key>>(sycl::range<1>(delims - 1u),
                    [=](sycl::id<1> id) {
                const uint32_t i = id[0];
                if (output[i] != output[i + 1u]) return;
                const uint32_t a = sorted[i];
                const uint32_t b = sorted[i + 1u];
                const uint8_t ka = d_kind[a];
                const uint8_t kb = d_kind[b];
                if ((ka == TK_LPAREN && kb == TK_RPAREN) || (ka == TK_LBRACK && kb == TK_RBRACK)) {
                    d_match[a] = b;
                    d_match[b] = a;
                }
            }));
        };

        if (key_bits <= 32u) emit_and_link(uint32_t{});
        else emit_and_link(uint64_t{});
    }
};

std::unique_ptr<MatchCache> match_cache;

} // namespace

void release_match_cache() {
    match_cache.reset();
}

// Match once per source stream, including inline-only helpers. Cloned PCH
// functions must not write the same cells.
void match_pairs(TokenStreamSoA stream) {
    if (!stream.total_tokens) return;
    if (!stream.d_kind || !stream.d_match)
        throw std::invalid_argument("D1 requires a structurally indexed token stream");
    try {
        if (!match_cache) match_cache = std::make_unique<MatchCache>();
        match_cache->run(stream);
    } catch (...) {
        release_match_cache();
        throw;
    }
}

void Program::parse(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
                    uint32_t n, uint32_t functions, bool allow_native, bool expand_splits,
                    bool match_ts, bool match_pch) {
    capacity = 0;
    sort_ms = 0;
    if (!functions) return;
    if (!n || batch.envs.capacity() < n || batch.jobs.capacity() < functions)
        throw std::invalid_argument("D1 missing declaration or job storage");
    auto* jobs = batch.jobs.data();
    auto* envs = batch.envs.data();
    std::vector<FuncJob> host(functions);
    gpu::memcpy(host.data(), jobs, checked_bytes<FuncJob>(functions));
    std::vector<IrFuncMeta> layout(functions);
    size_t total = 0;
    uint32_t max_length = 0;
    for (uint32_t j = 0; j < functions; ++j) {
        const auto& job = host[j];
        const auto& stream = job.func_flags & 256u ? pch_ts : ts;
        if (job.error_code) reject(job, {job.error_code, job.body_start, 0});
        if (job.tu_id >= n || job.body_end <= job.body_start || job.body_end >= stream.total_tokens ||
            job.tok_len != job.body_end - job.body_start + 1)
            reject(job, {bad_job, job.body_start, 0});
        layout[j].ir_off = checked_offset(total);
        total = checked_add(total, ir_bound(job.tok_len));
        max_length = std::max(max_length, job.tok_len);
    }
    checked_offset(total, INT32_MAX);
    auto* ir = ops.ensure(total);
    auto* metadata = meta.ensure(functions);
    gpu::memcpy(metadata, layout.data(), checked_bytes<IrFuncMeta>(functions));
    auto* sorted = order.ensure(functions);
    auto require_indexed = [](const TokenStreamSoA& stream) {
        if (stream.total_tokens && (!stream.d_kind || !stream.d_match))
            throw std::invalid_argument("D1 requires a structurally indexed token stream");
    };
    if (match_ts) match_pairs(ts);
    else require_indexed(ts);
    if (match_pch) match_pairs(pch_ts);
    else require_indexed(pch_ts);

    DeviceBuffer<Failure> errors;
    auto* status = errors.ensure(functions);
    DeviceBuffer<SplitPlan> plans;
    auto* plan = plans.ensure(functions);
    constexpr size_t width = 128;
    const bool small = functions <= width;
    DeviceBuffer<uint32_t> sorter;
    auto* lengths = small ? nullptr : sorter.ensure(checked_mul(functions, 3));
    auto* ordinals = small ? nullptr : lengths + functions;
    const sycl::nd_range<1> by_function(size_t(functions) * width, width);
    KernelTimer::record(queue().parallel_for<Plan>(by_function, [=](sycl::nd_item<1> it) {
        const uint32_t j = it.get_group_linear_id();
        const auto lane = it.get_local_linear_id();
        const auto& job = jobs[j];
        const auto& stream = job.func_flags & 256u ? pch_ts : ts;
        const auto& env = envs[job.tu_id];
        if (!lane) {
            status[j] = {};
            if (!small) {
                ordinals[j] = j;
                lengths[j] = job.tok_len;
            }
            plan[j] = {};
        }
        if (job.sym_id >= env.num_syms || job.type_id >= env.num_types ||
            env.types[job.type_id].kind != TY_FUNC ||
            stream.d_kind[job.body_start] != TK_LBRACE || stream.d_kind[job.body_end] != TK_RBRACE) {
            if (!lane) status[j] = {bad_job, job.body_start, 0};
            return;
        }
        uint32_t bad = none;
        for (size_t i = size_t(job.body_start) + lane; i <= job.body_end; i += width) {
            const uint8_t kind = stream.d_kind[i];
            if (kind != TK_LPAREN && kind != TK_LBRACK && kind != TK_RPAREN &&
                kind != TK_RBRACK && kind != TK_LBRACE && kind != TK_RBRACE) continue;
            const uint32_t partner = stream.d_match[i];
            if (partner < job.body_start || partner > job.body_end || stream.d_match[partner] != i) {
                bad = uint32_t(i);
                break;
            }
        }
        bad = sycl::reduce_over_group(it.get_group(), bad, sycl::minimum<uint32_t>());
        if (bad != none) {
            if (!lane) status[j] = {bad_delimiter, bad, 0};
            return;
        }
        if (job.tok_len >= PAR_MIN_FUNC_TOKS)
            plan_region(stream, job, env, expand_splits, plan[j], it);
    }));
    std::vector<uint32_t> ids(functions);
    std::vector<SplitPlan> choices(functions);
    std::vector<Failure> failed(functions);
    const size_t status_bytes = checked_bytes<Failure>(functions);
    {
        AlgorithmScratch scratch;
        KernelTimer sort_timer;
        auto& q = queue();
        if (small) {
            // One lane per possible predecessor. Original index breaks
            // length ties exactly as in the stable descending radix sort.
            KernelTimer::record(q.parallel_for(by_function, [=](sycl::nd_item<1> it) {
                const uint32_t j = it.get_group_linear_id(), k = it.get_local_linear_id();
                const auto length = jobs[j].tok_len;
                const auto other = k < functions ? jobs[k].tok_len : 0u;
                const uint32_t before = other > length || (other == length && k < j);
                const auto rank = sycl::reduce_over_group(it.get_group(), before, sycl::plus<uint32_t>());
                if (!k) sorted[rank] = j;
            }));
        } else {
            const unsigned bits = 32u - gpu::leading_zeros(max_length);
            radix_sort_pairs(q, scratch, lengths, ordinals + functions, ordinals, sorted,
                             functions, 0, bits, true);
        }
        // finish drains this in-order queue but times only the sort kernels.
        // Drain earlier copies even if a later submission throws.
        try {
            q.memcpy(ids.data(), sorted, checked_bytes<uint32_t>(functions));
            q.memcpy(failed.data(), status, status_bytes);
            q.memcpy(choices.data(), plan, checked_bytes<SplitPlan>(functions));
            sort_ms = sort_timer.finish();
        } catch (...) {
            q.wait();
            throw;
        }
    }
    sorter.release();
    auto check = [&] {
        for (uint32_t j = 0; j < functions; ++j)
            if (failed[j].code) reject(host[j], failed[j]);
    };
    check();
    // Transfer token boundaries, not the large state snapshots and patch
    // tables. Each worker initializes the descriptor it owns on the device.
    std::vector<Task> primary, chunks, retry;
    std::vector<uint32_t> split;
    size_t chains = 0, sequences = 0;
    bool mixed = false;
    size_t temporary = 0;
    for (uint32_t j : ids) {
        const auto& job = host[j];
        const auto& choice = choices[j];
        const auto bound = ir_bound(job.tok_len);
        if (!choice.count || split.size() == PAR_MAX_FUNCS) {
            primary.push_back({j, none, none, layout[j].ir_off, bound});
            continue;
        }
        const uint32_t si = checked_offset(split.size());
        split.push_back(j);
        mixed |= choice.shared_effects;
        chains += choice.mode == PAR_IFCHAIN;
        sequences += choice.mode == PAR_SEQ;
        if (std::getenv("GPUCC_TRACE"))
            std::fprintf(stderr, "[TRACE-D1] split job=%u tokens=%u mode=%u chunks=%u\n",
                         j, job.tok_len, unsigned(choice.mode), choice.count);
        primary.push_back({j, si, checked_offset(chunks.size()), checked_offset(temporary), bound});
        temporary = checked_add(temporary, bound);
        for (uint32_t c = 0; c < choice.count; ++c) {
            const uint32_t end = c + 1 < choice.count ? choice.starts[c + 1] : choice.right;
            uint32_t amount = ir_bound(end - choice.starts[c]);
            chunks.push_back({j, si, checked_offset(chunks.size()), checked_offset(temporary), amount});
            temporary = checked_add(temporary, amount);
        }
    }

    DeviceBuffer<ParFuncDesc> descriptors;
    DeviceBuffer<ParChunkResult> parts;
    DeviceBuffer<IrOp> scratch_ir;
    DeviceBuffer<Task> list;
    DeviceBuffer<uint8_t> needs_retry;
    const size_t num_parts = chunks.size();
    // Long ordinary functions must not delay the launch of a large
    // switch's children. Publish just the skeletons, then run both sorts
    // of work together. Keep declaration order and IR slots unchanged.
    if (mixed) {
        std::vector<Task> skeletons;
        for (const Task& t : primary) {
            if (t.split == none) chunks.push_back(t);
            else skeletons.push_back(t);
        }
        primary.swap(skeletons);
        std::stable_sort(chunks.begin(), chunks.end(),
                         [](const Task& a, const Task& b) { return a.bound > b.bound; });
    }
    const size_t max_tasks = std::max({primary.size(), chunks.size(), size_t(functions)});
#ifdef GPUCC_XE_MODULES
    const bool native = allow_native && native_parser(true);
#else
    constexpr bool native = false;
#endif
    DeviceBuffer<ParseWorker> storage;
    const auto requested = std::max(size_t(functions), num_parts);
    const auto target = worker_count(requested, 1, 8, 0, 0);
    if (!native || native_scratch.capacity() != target) native_scratch.release();
    size_t workers;
    try {
        needs_retry.ensure(split.size());
        descriptors.ensure(split.size());
        parts.ensure(num_parts);
        scratch_ir.ensure(checked_offset(temporary, INT32_MAX));
        list.ensure(max_tasks);
        // A retry can replace this pool with explicit frames. Size the
        // worker count for that larger stride even in the native path.
        workers = native_scratch.capacity();
        if (!workers) workers = worker_count(requested, 1, 8, 0, sizeof(ParseWorker));
        if (native) native_scratch.ensure(workers);
        else storage.ensure(workers);
    } catch (const MemoryError&) {
        if (!mixed) throw;
        throw RetryParse{true};
    }
    auto* redo = needs_retry.data();
    auto* desc = descriptors.data();
    auto* completed = parts.data();
    auto* fragments = scratch_ir.data();
    auto* tasks = list.data();

    // Each phase receives only ready tasks. Queue order publishes the
    // skeleton snapshots before the first chunk reads one.
    auto submit = [&](const std::vector<Task>& work, bool compile_chunks, bool use_native) {
        if (work.empty()) return;
        const size_t count = work.size(), active = std::min(count, workers);
        gpu::memcpy(tasks, work.data(), checked_bytes<Task>(count));
        void* pool = use_native ? static_cast<void*>(native_scratch.data()) : storage.data();
        ParseWork batch_work{ts, pch_ts, envs, jobs, ir, fragments, metadata, pool, tasks, plan,
                             desc, completed, status, count, active, compile_chunks};
#ifdef GPUCC_XE_MODULES
        if (use_native) {
            static const NativeKernel kernel(_binary_d1_bin_start, _binary_d1_bin_end - _binary_d1_bin_start,
                                             "gpucc_d1");
            kernel.run(batch_work, scalar_groups(active));
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-D1] native workers=%zu tasks=%zu\n", active, count);
            return;
        }
#endif
        submit_stack(batch_work);
    };
    submit(primary, false, native);
    if (!chunks.empty()) {
        submit(chunks, true, native);
        KernelTimer::record(queue().parallel_for<Stitch>(sycl::nd_range<1>(split.size() * width, width),
                [=](sycl::nd_item<1> it) {
            const auto si = it.get_group_linear_id();
            const auto& pd = desc[si];
            auto& fm = metadata[pd.jid];
            uint32_t limit = (jobs[pd.jid].tok_len * 6u + 1536u + 15u) & ~15u;
            const bool ok = stitch(pd, completed, fragments, ir + fm.ir_off, fm, limit,
                                   envs[jobs[pd.jid].tu_id], ts.d_src, it);
            if (!it.get_local_linear_id()) redo[si] = !ok;
        }));
        std::vector<uint8_t> redo_host(split.size());
        gpu::memcpy(redo_host.data(), redo, redo_host.size());
        for (size_t i = 0; i < split.size(); ++i) if (redo_host[i]) {
            uint32_t j = split[i];
            if (choices[j].shared_effects) {
                if (std::getenv("GPUCC_TRACE"))
                    std::fprintf(stderr, "[TRACE-D1] split rejected job=%u tokens=%u chunks=%u\n",
                                 j, host[j].tok_len, choices[j].count);
                throw RetryParse{true};
            }
            retry.push_back({j, none, none, layout[j].ir_off, ir_bound(host[j].tok_len)});
        }
        submit(retry, false, native);
    }
    auto validate = [&](bool speculative) {
        KernelTimer::record(queue().parallel_for<Validate>(by_function, [=](sycl::nd_item<1> it) {
            const uint32_t j = it.get_group_linear_id();
            const auto lane = it.get_local_linear_id();
            auto& job = jobs[j];
            const auto& e = envs[job.tu_id];
            const auto code = sycl::group_broadcast(it.get_group(), lane ? 0 : status[j].code);
            if (code) {
#ifdef GPUCC_XE_MODULES
                if (!lane && speculative && code == bad_stack) {
                    const auto& stream = job.func_flags & 256u ? pch_ts : ts;
                    if (local_retry_safe(stream, job, e)) {
                        job.error_code = 0;
                        status[j].code = retry_local;
                    }
                }
#endif
                return;
            }
            const auto& fm = metadata[j];
            bool invalid = false;
            for (size_t i = lane; i < fm.ir_len; i += width) {
                const auto& op = ir[fm.ir_off + i];
                if (is_branch(op) && op.imm >= fm.ir_len) { invalid = true; break; }
            }
            const bool bad = sycl::any_of_group(it.get_group(), invalid);
            if (lane) return;
            if (e.num_types > e.max_types || e.num_fields > e.max_fields ||
                e.num_params > e.max_params || e.num_syms > e.max_syms ||
                e.rodata_size > e.rodata_cap || e.data_size > e.data_cap || e.bss_size > INT32_MAX ||
                e.num_data_relocs > e.max_data_relocs || e.synth_used > e.synth_cap ||
                e.asm_text_used > e.asm_text_cap || e.num_custom_secs > e.max_custom_secs ||
                e.num_cdata_items > e.max_cdata_items) job.error_code = bad_capacity;
            if (!fm.ir_len) job.error_code = bad_ir;
            if (bad && !job.error_code) job.error_code = bad_target;
            if (job.error_code) status[j] = {job.error_code, job.body_start, 0};
        }));
        gpu::memcpy(failed.data(), status, status_bytes);
    };
    validate(native);
#ifdef GPUCC_XE_MODULES
    if (native) {
        std::vector<Task> local;
        for (uint32_t j : ids) {
            if (failed[j].code == bad_stack) throw RetryParse{};
            if (failed[j].code != retry_local) continue;
            local.push_back({j, none, none, layout[j].ir_off, ir_bound(host[j].tok_len)});
            failed[j] = {};
        }
        if (!local.empty()) {
            if (std::getenv("GPUCC_TRACE"))
                std::fprintf(stderr, "[TRACE-D1] native stack limit, retrying %zu of %u functions\n",
                             local.size(), functions);
            gpu::memcpy(status, failed.data(), status_bytes);
            native_scratch.release();
            storage.ensure(std::min(workers, local.size()));
            submit(local, false, false);
            validate(false);
        }
    }
#endif
    check();
    // Retain no worker data under memory pressure. Each future dispatch
    // resets its tables and starts from the new input and empty IR.
    if (native_scratch.capacity() && (workers != target ||
        memory_budget().available_bytes < checked_bytes<FuncScratch>(workers)))
        native_scratch.release();
    capacity = uint32_t(total);
    if (std::getenv("GPUCC_TRACE"))
        std::fprintf(stderr, "[TRACE-D1] functions=%u workers=%zu IR capacity=%u switches=%zu chunks=%zu retries=%zu chains=%zu sequences=%zu\n",
                     functions, workers, capacity, split.size() - chains - sequences, num_parts, retry.size(),
                     chains, sequences);
}

} // namespace gpu::d
