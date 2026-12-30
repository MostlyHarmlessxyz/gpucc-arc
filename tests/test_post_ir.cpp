#include "../src/gpu_post_ir_sycl.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using gpu::d::Batch;
using gpu::d::Program;
using gpu::d::post_ir;

template <class T>
T* upload(gpu::DeviceBuffer<T>& storage, const std::vector<T>& data) {
    auto* dst = storage.ensure(data.size());
    gpu::memcpy(dst, data.data(), gpu::checked_bytes<T>(data.size()));
    return dst;
}

template <class T>
void compare(const char* label, const gpu::DeviceBuffer<T>& storage, const std::vector<T>& expected) {
    std::vector<T> actual(expected.size());
    gpu::memcpy(actual.data(), storage.data(), gpu::checked_bytes<T>(actual.size()));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&expected[i], &actual[i], sizeof(T)))
            throw std::runtime_error(std::string("post-IR ") + label + " mismatch at " + std::to_string(i));
    }
}

IrOp op(uint8_t code, uint32_t sym = 0, uint8_t target = REL_SYM) {
    return {code, 0, target, 0, 0, sym};
}

void graph() {
    constexpr uint32_t n = 6, cap = 177, chain = 145;
    Batch batch;
    Program program;
    batch.sym_cap = cap;
    std::vector<TuEnv> envs(n);
    std::vector<SymRec> syms(n * cap);
    std::vector<FuncJob> jobs;
    std::vector<IrOp> ops;
    std::vector<IrFuncMeta> meta;
    std::vector<uint32_t> expected_flags;
    auto* symbols = batch.symbols.ensure(syms.size());
    for (uint32_t t = 0; t < n; ++t) {
        envs[t].syms = symbols + t * cap;
        envs[t].max_syms = cap;
        envs[t].has_real_asm = 1;
    }
    auto add = [&](uint32_t tu, uint32_t sid, uint32_t flags, uint8_t linkage, uint8_t ref,
                   uint32_t expected, const std::vector<IrOp>& body) {
        auto& sym = syms[tu * cap + sid];
        envs[tu].num_syms = std::max(envs[tu].num_syms, sid + 1);
        sym.kind = SYM_FUNC;
        sym.linkage = linkage;
        sym.is_defined = 1;
        sym.is_referenced = ref;
        sym.is_weak = 1;
        sym.is_inline_asm = 3;
        FuncJob f{};
        f.tu_id = tu;
        f.sym_id = sid;
        f.func_flags = flags;
        jobs.push_back(f);
        expected_flags.push_back(expected);
        meta.push_back({uint32_t(ops.size()), uint32_t(body.size()), 3, -32});
        ops.insert(ops.end(), body.begin(), body.end());
    };

    // Deeper than both previous iteration limits. Mix every symbolic opcode,
    // duplicate edges and a back edge to a node already in the queue.
    const uint8_t edges[] = {IR_CALL_SYM, IR_MOV_RIP_GOT, IR_MOV_SYM_32S, IR_LEA_RIP_RELOC};
    for (uint32_t i = 0; i < chain; ++i) {
        std::vector<IrOp> body(i ? 1 : 257, op(edges[i % 4], i + 1));
        add(0, i, i ? 129 : 0, i ? LINK_STATIC : LINK_GLOBAL, 0, (i ? 129u : 0u) | 12u, body);
    }
    std::vector<IrOp> tail(259, op(IR_NOP));
    tail[111] = op(IR_CALL_SYM, 1);
    tail[157] = op(IR_MOV_RIP_GOT, 154);
    tail[258] = op(IR_INLINE_ASM);
    add(0, chain, 257, LINK_STATIC, 1, 257 | 12 | 64, tail);
    add(0, 146, 1, LINK_STATIC, 0, 1 | 16, {op(IR_CALL_SYM, 147), op(IR_INLINE_ASM)});
    add(0, 147, 1025, LINK_STATIC, 0, 1025 | 16, {op(IR_CALL_SYM, 146)});
    add(0, 148, 1, LINK_STATIC, 1, 1 | 16, {op(IR_RET)});
    add(0, 149, 1, LINK_STATIC, 2, 1 | 12, {op(IR_RET)});
    add(0, 150, 32, LINK_STATIC, 0, 32 | 12, {op(IR_RET)});
    add(0, 151, 1, LINK_STATIC, 4, 1 | 12, {op(IR_RET)});
    syms[154].kind = SYM_VAR;
    envs[0].num_syms = 155;

    // A non-symbol relocation has an arbitrary byte offset. Raw bytes,
    // barriers and C labels do not request host assembly.
    add(1, 0, 0, LINK_GLOBAL, 0, 12, {{IR_RAW_BYTES, 1, 0, 0, 0, 0x90}, op(IR_ASM_BARRIER),
                                     op(IR_CLABEL), op(IR_LEA_RIP_RELOC, UINT32_MAX, REL_DATA)});
    add(1, 1, 1, LINK_STATIC, 0, 1 | 16, {op(IR_INLINE_ASM)});
    envs[2].num_top_asms = 1; // No function jobs in this TU.
    envs[3].num_top_asms = 2;
    add(3, 0, 128, LINK_STATIC, 0, 128 | 12, {op(IR_RET)});
    add(3, 1, 129, LINK_STATIC, 0, 129 | 16, {op(IR_RET)});

    // A PCH alias targets a wave symbol. A data relocation roots another
    // function, and both functions reach the same third symbol.
    add(4, 2, 1, LINK_STATIC, 0, 1 | 12, {op(IR_CALL_SYM, 6)});
    add(4, 3, 1, LINK_STATIC, 0, 1 | 12, {op(IR_CALL_SYM, 6)});
    add(4, 5, 1, LINK_STATIC, 0, 1 | 12, {op(IR_RET)});
    add(4, 6, 1, LINK_STATIC, 0, 1 | 12, {op(IR_RET)});
    std::vector<int32_t> hashes(TU_SYM_HASH_CAP, -1);
    const std::vector<char> name{'t','a','r','g','e','t'};
    gpu::DeviceBuffer<char> names, pch;
    auto& alias = syms[4 * cap + 1];
    alias.is_alias = 1;
    alias.alias_off = 0x40000000u;
    alias.alias_len = name.size();
    auto& target = syms[4 * cap + 2];
    target.name_hash = fnv1a_hash(name.data(), name.size());
    target.name_len = name.size();
    target.name_off = 6;
    target.next_hash = -1;
    hashes[target.name_hash & (TU_SYM_HASH_CAP - 1)] = 2;
    auto& label_alias = syms[4 * cap + 4];
    label_alias.is_alias = 1;
    label_alias.alias_len = 6;
    syms[4 * cap + 5].asm_name_len = 6;
    envs[4].wave_src = upload(names, std::vector<char>{'a','s','m','s','y','m','t','a','r','g','e','t'});
    envs[4].pch_src = upload(pch, name);
    envs[4].sym_hash = upload(batch.hashes, hashes);
    envs[4].data_relocs = upload(batch.data_relocs, std::vector<RelocRec>{
        {0, 3, 0, R_X86_64_64, REL_SYM, SEC_DATA, 0},
        {8, UINT32_MAX, 0, R_X86_64_64, REL_RODATA, SEC_DATA, 0}
    });
    envs[4].num_data_relocs = envs[4].max_data_relocs = 2;
    upload(batch.symbols, syms);
    upload(batch.envs, envs);
    upload(batch.jobs, jobs);
    upload(program.meta, meta);
    upload(program.ops, ops);
    program.capacity = ops.size();
    gpu::set_profiling(true);
    double ms = 0.0;
    try {
        gpu::KernelTimer timer;
        post_ir(batch, program, n, jobs.size());
        ms = timer.finish();
    } catch (...) {
        gpu::set_profiling(false);
        throw;
    }
    gpu::set_profiling(false);
    if (ms <= 0) throw std::runtime_error("post-IR events missing");

    for (uint32_t i = 0; i < n; ++i) envs[i].has_real_asm = i == 0 || i == 2 || i == 3;
    for (uint32_t i = 1; i <= chain; ++i) syms[i].is_referenced |= 4;
    syms[chain].is_referenced |= 8;
    syms[154].is_referenced = 4;
    for (unsigned s : {2, 3, 5, 6}) syms[4 * cap + s].is_referenced = 4;
    for (size_t i = 0; i < jobs.size(); ++i) {
        jobs[i].func_flags = expected_flags[i];
        if (expected_flags[i] & 16) {
            auto& sym = syms[jobs[i].tu_id * cap + jobs[i].sym_id];
            sym.linkage = LINK_LOCAL;
            sym.is_defined = 0;
            if (!(expected_flags[i] & 1024)) meta[i].ir_len = 0;
        }
    }
    compare("TU", batch.envs, envs);
    compare("symbol", batch.symbols, syms);
    compare("job", batch.jobs, jobs);
    compare("IR metadata", program.meta, meta);
    compare("instructions", program.ops, ops);
}

void no_functions() {
    Batch batch;
    Program prog;
    post_ir(batch, prog, 0, 0);
    std::vector<TuEnv> envs(3);
    envs[0].num_top_asms = 1;
    envs[1].has_real_asm = 1;
    envs[2].has_real_asm = 2;
    upload(batch.envs, envs);
    post_ir(batch, prog, 3, 0);
    envs[0].has_real_asm = 1;
    envs[1].has_real_asm = 0;
    compare("functionless TU", batch.envs, envs);
}

void invalid_inputs() {
    Batch batch;
    Program prog;
    batch.sym_cap = 2;
    std::vector<SymRec> syms(2);
    syms[0].linkage = LINK_GLOBAL;
    syms[1].linkage = LINK_STATIC;
    std::vector<TuEnv> envs(1);
    envs[0].syms = upload(batch.symbols, syms);
    envs[0].num_syms = envs[0].max_syms = 2;
    upload(batch.envs, envs);
    std::vector<FuncJob> jobs(2);
    jobs[1].sym_id = 1;
    std::vector<IrFuncMeta> meta{{0, 1, 0, 0}, {1, 1, 0, 0}};
    prog.capacity = 2;
    auto bad = [&](const std::vector<IrOp>& ops) {
        upload(batch.jobs, jobs);
        upload(prog.meta, meta);
        upload(prog.ops, ops);
        try {
            post_ir(batch, prog, 1, 2);
            throw std::logic_error("accepted malformed post-IR graph");
        } catch (const std::runtime_error& e) {
            if (!std::strstr(e.what(), "post-IR")) throw;
        }
        // A failed traversal must not partially publish symbol or job state.
        compare("failed pass jobs", batch.jobs, jobs);
        compare("failed pass symbols", batch.symbols, syms);
        compare("failed pass metadata", prog.meta, meta);
    };
    bad({op(IR_CALL_SYM, 1), op(IR_MOV_RIP_GOT, 2)});
    meta[1].ir_off = UINT32_MAX;
    bad({op(IR_RET), op(IR_RET)});
    meta[1].ir_off = 1;
    jobs[1].sym_id = 0;
    bad({op(IR_RET), op(IR_RET)});
}

void clears_stale_asm_flag() {
    Batch batch;
    Program prog;
    batch.sym_cap = 4;
    std::vector<SymRec> syms(4);
    syms[0].kind = SYM_FUNC; syms[0].linkage = LINK_GLOBAL; syms[0].is_defined = 1; syms[0].is_referenced = 8u | 2u;
    syms[1].kind = SYM_FUNC; syms[1].linkage = LINK_STATIC; syms[1].is_defined = 1; syms[1].is_referenced = 8u;
    syms[2].kind = SYM_FUNC; syms[2].linkage = LINK_GLOBAL; syms[2].is_defined = 1; syms[2].is_referenced = 0u;
    syms[3].kind = SYM_VAR;  syms[3].linkage = LINK_GLOBAL; syms[3].is_defined = 1; syms[3].is_referenced = 8u | 1u;
    std::vector<TuEnv> envs(1);
    envs[0].syms = upload(batch.symbols, syms);
    envs[0].num_syms = envs[0].max_syms = 4;
    envs[0].has_real_asm = 1;
    upload(batch.envs, envs);

    std::vector<FuncJob> jobs(3);
    for (uint32_t i = 0; i < 3; ++i) jobs[i].sym_id = i;
    std::vector<IrFuncMeta> meta{{0, 1, 0, 0}, {1, 1, 0, 0}, {2, 1, 0, 0}};
    std::vector<IrOp> ops{op(IR_RET), op(IR_INLINE_ASM), op(IR_INLINE_ASM)};
    upload(batch.jobs, jobs);
    upload(prog.meta, meta);
    upload(prog.ops, ops);
    prog.capacity = ops.size();

    post_ir(batch, prog, 1, 3);
    syms[0].is_referenced = 2u;
    syms[1].is_referenced = 0u;
    syms[1].linkage = LINK_LOCAL;
    syms[1].is_defined = 0;
    syms[2].is_referenced = 8u;
    syms[3].is_referenced = 1u;
    compare("cleared stale asm flags", batch.symbols, syms);

    // Re-run post_ir on the reused TuEnv after removing inline asm from sym 2.
    ops[2] = op(IR_RET);
    upload(prog.ops, ops);
    post_ir(batch, prog, 1, 3);
    syms[2].is_referenced = 0u;
    envs[0].has_real_asm = 0;
    compare("reused TuEnv symbols", batch.symbols, syms);
    compare("reused TuEnv flags", batch.envs, envs);
}

} // namespace

int main() try {
    graph();
    no_functions();
    invalid_inputs();
    clears_stale_asm_flag();
    puts("Post-IR reachability and assembly classification passed");
    return 0;
} catch (const std::exception& ex) {
    fprintf(stderr, "Post-IR failure: %s\n", ex.what());
    return 1;
}
