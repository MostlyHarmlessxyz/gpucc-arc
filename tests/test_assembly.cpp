#include "../src/gpu_post_ir_sycl.hpp"
#include "../src/sycl_assembly.hpp"
#include "../src/host_asm_emit.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using gpu::d::Batch;
using gpu::d::Program;
using gpu::d::assembly_mini;
using gpu::d::capture_assembly;
using gpu::d::post_ir;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template <class T>
T* upload(gpu::DeviceBuffer<T>& storage, const std::vector<T>& data) {
    auto* dst = storage.ensure(data.size());
    if (!data.empty()) gpu::memcpy(dst, data.data(), gpu::checked_bytes<T>(data.size()));
    return dst;
}

IrOp make_op(uint8_t code, uint64_t imm = 0) {
    return {code, 0, 0, 0, 0, imm};
}

struct TuBuilder {
    std::string src;
    std::string asm_text;
    std::vector<SymRec> syms;
    std::vector<int32_t> hashes = std::vector<int32_t>(TU_SYM_HASH_CAP, -1);
    std::vector<FuncJob> jobs;
    std::vector<IrFuncMeta> meta;
    std::vector<IrOp> ops;

    std::pair<uint32_t, uint32_t> add_str(const std::string& s) {
        uint32_t off = uint32_t(src.size());
        src.append(s);
        return {off, uint32_t(s.size())};
    }

    uint64_t add_asm(const std::string& text) {
        uint32_t off = uint32_t(asm_text.size());
        asm_text.append(text);
        return (uint64_t(text.size()) << 32) | off;
    }

    uint32_t add_sym(const std::string& name, uint8_t kind, uint8_t linkage, uint8_t is_weak = 0,
                     uint32_t is_referenced = 0, const std::string& asm_name = {}) {
        uint32_t sid = uint32_t(syms.size());
        SymRec s{};
        auto [off, len] = add_str(name);
        s.name_off = off;
        s.name_len = len;
        s.name_hash = fnv1a_hash(name.data(), name.size());
        s.kind = kind;
        s.linkage = linkage;
        s.is_weak = is_weak;
        s.is_defined = 1;
        s.is_referenced = is_referenced;
        s.section = SEC_TEXT;
        if (!asm_name.empty()) {
            auto [aoff, alen] = add_str(asm_name);
            s.asm_name_off = aoff;
            s.asm_name_len = alen;
        }
        uint32_t bucket = s.name_hash & (TU_SYM_HASH_CAP - 1);
        s.next_hash = hashes[bucket];
        hashes[bucket] = int32_t(sid);
        syms.push_back(s);
        return sid;
    }

    uint32_t add_alias(const std::string& name, const std::string& target, uint8_t linkage,
                       uint8_t is_weak = 0) {
        uint32_t sid = add_sym(name, SYM_FUNC, linkage, is_weak);
        auto [toff, tlen] = add_str(target);
        syms[sid].is_alias = 1;
        syms[sid].alias_off = toff;
        syms[sid].alias_len = tlen;
        return sid;
    }

    uint32_t add_func(uint32_t sid, uint32_t flags, const std::vector<IrOp>& body) {
        FuncJob j{};
        j.tu_id = 0;
        j.sym_id = sid;
        j.func_flags = flags;
        uint32_t idx = uint32_t(jobs.size());
        jobs.push_back(j);
        meta.push_back({uint32_t(ops.size()), uint32_t(body.size()), 0, 0});
        ops.insert(ops.end(), body.begin(), body.end());
        return idx;
    }
};

struct AliasRecord {
    std::string name;
    std::string target;
    uint8_t linkage;
    uint8_t is_weak;

    bool operator==(const AliasRecord& o) const {
        return std::tie(name, target, linkage, is_weak) ==
               std::tie(o.name, o.target, o.linkage, o.is_weak);
    }
    bool operator<(const AliasRecord& o) const {
        return std::tie(name, target, linkage, is_weak) <
               std::tie(o.name, o.target, o.linkage, o.is_weak);
    }
};

std::vector<AliasRecord> extract_aliases(const host_asm::MiniGasWavePack& mini) {
    std::vector<AliasRecord> out;
    out.reserve(mini.aliases.size());
    for (const auto& a : mini.aliases) {
        check(size_t(a.name_off) + a.name_len <= mini.strs.size(), "alias name out of bounds");
        check(size_t(a.tgt_off) + a.tgt_len <= mini.strs.size(), "alias target out of bounds");
        out.push_back({
            std::string(mini.strs.data() + a.name_off, a.name_len),
            std::string(mini.strs.data() + a.tgt_off, a.tgt_len),
            a.linkage,
            a.is_weak,
        });
    }
    std::sort(out.begin(), out.end());
    return out;
}

void alias_cases() {
    TuBuilder b;
    const uint64_t nop_asm = b.add_asm("nop\n");

    const uint32_t live_asm = b.add_sym("live_asm", SYM_FUNC, LINK_GLOBAL);
    const uint32_t live_asm_custom = b.add_sym("live_asm_custom", SYM_FUNC, LINK_GLOBAL, 0, 0, "custom_asm_lbl");
    const uint32_t live_gpu = b.add_sym("live_gpu", SYM_FUNC, LINK_GLOBAL, 0, 8u);
    const uint32_t dead_asm = b.add_sym("dead_asm", SYM_FUNC, LINK_STATIC, 0, 8u);
    const uint32_t var_sym = b.add_sym("var_sym", SYM_VAR, LINK_GLOBAL, 0, 8u);
    (void)var_sym;

    b.add_func(live_asm, 0, {make_op(IR_INLINE_ASM, nop_asm), make_op(IR_RET)});
    b.add_func(live_asm_custom, 0, {make_op(IR_INLINE_ASM, nop_asm), make_op(IR_RET)});
    b.add_func(live_gpu, 0, {make_op(IR_RET)});
    b.add_func(dead_asm, 1, {make_op(IR_INLINE_ASM, nop_asm), make_op(IR_RET)});

    // Direct, multi-hop, and asm-label aliases to live inline-assembly functions.
    b.add_alias("direct_alias", "live_asm", LINK_GLOBAL, 0);
    b.add_alias("hop1_alias", "live_asm", LINK_STATIC, 1);
    b.add_alias("hop2_alias", "hop1_alias", LINK_GLOBAL, 1);
    b.add_alias("custom_alias", "custom_asm_lbl", LINK_GLOBAL, 0);

    // Cyclic aliases (2-cycle and self-cycle).
    b.add_alias("cyc_a", "cyc_b", LINK_GLOBAL, 0);
    b.add_alias("cyc_b", "cyc_a", LINK_GLOBAL, 0);
    b.add_alias("self_cyc", "self_cyc", LINK_GLOBAL, 0);

    // Aliases to non-assembly GPU function, variable, and missing symbol.
    b.add_alias("gpu_alias", "live_gpu", LINK_GLOBAL, 0);
    b.add_alias("var_alias", "var_sym", LINK_GLOBAL, 0);
    b.add_alias("missing_alias", "does_not_exist", LINK_GLOBAL, 0);

    Batch batch;
    Program prog;
    batch.sym_cap = uint32_t(b.syms.size());

    gpu::DeviceBuffer<char> src_buf;
    std::vector<char> src_vec(b.src.begin(), b.src.end());
    std::vector<char> asm_vec(b.asm_text.begin(), b.asm_text.end());

    TokenStreamSoA ts{};
    ts.d_src = upload(src_buf, src_vec);
    ts.src_size = uint32_t(src_vec.size());

    TuEnv env{};
    env.wave_src = ts.d_src;
    env.syms = upload(batch.symbols, b.syms);
    env.num_syms = env.max_syms = uint32_t(b.syms.size());
    env.sym_hash = upload(batch.hashes, b.hashes);
    env.asm_text = upload(batch.assembly, asm_vec);
    env.asm_text_used = env.asm_text_cap = uint32_t(asm_vec.size());
    upload(batch.envs, std::vector<TuEnv>{env});
    upload(batch.jobs, b.jobs);
    upload(prog.meta, b.meta);
    upload(prog.ops, b.ops);
    prog.capacity = uint32_t(b.ops.size());

    TuDesc td{};
    td.tu_id = 0;
    td.func_start = 0;
    td.func_count = uint32_t(b.jobs.size());
    gpu::DeviceBuffer<TuDesc> tus;
    upload(tus, std::vector<TuDesc>{td});

    post_ir(batch, prog, 1, uint32_t(b.jobs.size()));
    auto result = capture_assembly(batch, prog, ts, {}, tus.data(), 1);
    check(result != nullptr, "expected non-null assembly capture");

    const auto& mini = assembly_mini(*result);
    check(mini.tus.size() == 1, "expected 1 Mode 1 TU slice");
    check(mini.funcs.size() == 2, "expected 2 live inline-asm functions");
    check(mini.aliases.size() == 4, "expected 4 packed aliases, got " + std::to_string(mini.aliases.size()));

    std::vector<AliasRecord> expected{
        {"custom_alias", "custom_asm_lbl", LINK_GLOBAL, 0},
        {"direct_alias", "live_asm", LINK_GLOBAL, 0},
        {"hop1_alias", "live_asm", LINK_STATIC, 1},
        {"hop2_alias", "live_asm", LINK_GLOBAL, 1},
    };
    std::sort(expected.begin(), expected.end());
    auto actual = extract_aliases(mini);
    check(actual == expected, "packed alias records did not match expected set");
}

void dead_asm_alias_skipped() {
    TuBuilder b;
    const uint64_t nop_asm = b.add_asm("nop\n");

    // Live inline-asm target has bit 8u set; dead inline-asm target has flags 16u and no bit 8u.
    const uint32_t live_asm = b.add_sym("live_asm", SYM_FUNC, LINK_GLOBAL, 0, 8u);
    const uint32_t dead_asm = b.add_sym("dead_asm", SYM_FUNC, LINK_LOCAL, 0, 0u);
    b.syms[dead_asm].is_defined = 0;

    b.add_func(live_asm, 4u | 8u | 64u, {make_op(IR_INLINE_ASM, nop_asm), make_op(IR_RET)});
    b.add_func(dead_asm, 16u, {make_op(IR_INLINE_ASM, nop_asm), make_op(IR_RET)});

    b.add_alias("alias_live", "live_asm", LINK_GLOBAL, 0);
    b.add_alias("alias_dead", "dead_asm", LINK_GLOBAL, 0);
    b.add_alias("alias_dead_chain", "alias_dead", LINK_GLOBAL, 0);

    Batch batch;
    Program prog;
    batch.sym_cap = uint32_t(b.syms.size());

    gpu::DeviceBuffer<char> src_buf;
    std::vector<char> src_vec(b.src.begin(), b.src.end());
    std::vector<char> asm_vec(b.asm_text.begin(), b.asm_text.end());

    TokenStreamSoA ts{};
    ts.d_src = upload(src_buf, src_vec);
    ts.src_size = uint32_t(src_vec.size());

    TuEnv env{};
    env.wave_src = ts.d_src;
    env.syms = upload(batch.symbols, b.syms);
    env.num_syms = env.max_syms = uint32_t(b.syms.size());
    env.sym_hash = upload(batch.hashes, b.hashes);
    env.asm_text = upload(batch.assembly, asm_vec);
    env.asm_text_used = env.asm_text_cap = uint32_t(asm_vec.size());
    env.has_real_asm = 1;
    upload(batch.envs, std::vector<TuEnv>{env});
    upload(batch.jobs, b.jobs);
    upload(prog.meta, b.meta);
    upload(prog.ops, b.ops);
    prog.capacity = uint32_t(b.ops.size());

    TuDesc td{};
    td.tu_id = 0;
    td.func_start = 0;
    td.func_count = uint32_t(b.jobs.size());
    gpu::DeviceBuffer<TuDesc> tus;
    upload(tus, std::vector<TuDesc>{td});

    auto result = capture_assembly(batch, prog, ts, {}, tus.data(), 1);
    check(result != nullptr, "expected non-null assembly capture for dead_asm test");

    const auto& mini = assembly_mini(*result);
    check(mini.funcs.size() == 1, "expected only live_asm function");
    std::vector<AliasRecord> expected{{"alias_live", "live_asm", LINK_GLOBAL, 0}};
    auto actual = extract_aliases(mini);
    check(actual == expected, "dead inline-asm alias must not be emitted");
}

void many_functions_and_aliases() {
    constexpr uint32_t kFuncs = 512;
    constexpr uint32_t kAliases = 256;
    TuBuilder b;
    const uint64_t nop_asm = b.add_asm("nop\n");

    std::vector<std::string> asm_names;
    std::vector<std::string> gpu_names;
    for (uint32_t i = 0; i < kFuncs; ++i) {
        bool is_asm = (i % 4 == 0);
        std::string name = (is_asm ? "asm_fn_" : "gpu_fn_") + std::to_string(i);
        uint32_t sid = b.add_sym(name, SYM_FUNC, LINK_GLOBAL);
        if (is_asm) {
            b.add_func(sid, 0, {make_op(IR_INLINE_ASM, nop_asm), make_op(IR_RET)});
            asm_names.push_back(name);
        } else {
            b.add_func(sid, 0, {make_op(IR_RET)});
            gpu_names.push_back(name);
        }
    }

    std::vector<AliasRecord> expected;
    for (uint32_t i = 0; i < kAliases; ++i) {
        std::string aname = "alias_" + std::to_string(i);
        if (i % 2 == 0) {
            const std::string& tgt = asm_names[(i / 2) % asm_names.size()];
            b.add_alias(aname, tgt, LINK_GLOBAL, uint8_t(i & 1));
            expected.push_back({aname, tgt, LINK_GLOBAL, uint8_t(i & 1)});
        } else {
            const std::string& tgt = gpu_names[(i / 2) % gpu_names.size()];
            b.add_alias(aname, tgt, LINK_GLOBAL, 0);
        }
    }
    std::sort(expected.begin(), expected.end());

    Batch batch;
    Program prog;
    batch.sym_cap = uint32_t(b.syms.size());

    gpu::DeviceBuffer<char> src_buf;
    std::vector<char> src_vec(b.src.begin(), b.src.end());
    std::vector<char> asm_vec(b.asm_text.begin(), b.asm_text.end());

    TokenStreamSoA ts{};
    ts.d_src = upload(src_buf, src_vec);
    ts.src_size = uint32_t(src_vec.size());

    TuEnv env{};
    env.wave_src = ts.d_src;
    env.syms = upload(batch.symbols, b.syms);
    env.num_syms = env.max_syms = uint32_t(b.syms.size());
    env.sym_hash = upload(batch.hashes, b.hashes);
    env.asm_text = upload(batch.assembly, asm_vec);
    env.asm_text_used = env.asm_text_cap = uint32_t(asm_vec.size());
    upload(batch.envs, std::vector<TuEnv>{env});
    upload(batch.jobs, b.jobs);
    upload(prog.meta, b.meta);
    upload(prog.ops, b.ops);
    prog.capacity = uint32_t(b.ops.size());

    TuDesc td{};
    td.tu_id = 0;
    td.func_start = 0;
    td.func_count = uint32_t(b.jobs.size());
    gpu::DeviceBuffer<TuDesc> tus;
    upload(tus, std::vector<TuDesc>{td});

    post_ir(batch, prog, 1, uint32_t(b.jobs.size()));
    gpu::set_profiling(true);
    std::shared_ptr<gpu::d::Assembly> result;
    double ms = 0.0;
    try {
        gpu::KernelTimer timer;
        result = capture_assembly(batch, prog, ts, {}, tus.data(), 1);
        ms = timer.finish();
    } catch (...) {
        gpu::set_profiling(false);
        throw;
    }
    gpu::set_profiling(false);
    check(ms > 0.0, "expected positive KernelTimer duration for CountAssembly+PackAssembly");
    check(result != nullptr, "expected non-null assembly capture for stress TU");

    const auto& mini = assembly_mini(*result);
    check(mini.funcs.size() == asm_names.size(), "stress TU function count mismatch");
    auto actual = extract_aliases(mini);
    check(actual == expected, "stress TU alias list mismatch");
}

} // namespace

int main() try {
    alias_cases();
    dead_asm_alias_skipped();
    many_functions_and_aliases();
    puts("SYCL assembly alias packing tests passed");
    return 0;
} catch (const std::exception& ex) {
    fprintf(stderr, "SYCL assembly test failure: %s\n", ex.what());
    return 1;
}
