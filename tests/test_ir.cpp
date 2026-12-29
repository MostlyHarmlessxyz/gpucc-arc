#include "../src/gpu_ir.cuh"
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

static void check(bool condition, const std::string& msg) {
    if (!condition) throw std::runtime_error(msg);
}

template <class T> void upload(gpu::DeviceBuffer<T>& b, const std::vector<T>& data) {
    gpu::memcpy(b.ensure(data.size()), data.data(), data.size() * sizeof(T));
}

template <class T> std::vector<T> download(const gpu::DeviceBuffer<T>& b) {
    std::vector<T> host(b.capacity());
    gpu::memcpy(host.data(), b.data(), host.size() * sizeof(T));
    return host;
}

static int execute_x86(const uint8_t* p, uint32_t n, int arg) {
    void* page = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(page != MAP_FAILED, "mmap failed");
    memcpy(page, p, n);
    if (::mprotect(page, n, PROT_READ | PROT_EXEC) != 0) {
        ::munmap(page, n);
        throw std::runtime_error("mprotect failed");
    }
    int result = reinterpret_cast<int (*)(int)>(page)(arg);
    ::munmap(page, n);
    return result;
}

static void check_function(const IrOp* ops, const IrFuncMeta& m, const FuncJob& j, const uint8_t* code,
                           const RelocRec* relocs, const uint32_t* offsets) {
    std::vector<uint8_t> serial(m.ir_len * 64);
    std::vector<RelocRec> reloc(m.ir_len);
    X64Asm a{serial.data(), 0, (uint32_t)serial.size(), reloc.data(), 0, (uint32_t)reloc.size(), false};
    std::vector<uint32_t> positions(m.ir_len + 1);
    for (uint32_t i = 0; i < m.ir_len; ++i) {
        positions[i] = a.pos;
        check(offsets[i] == a.pos, "position mismatch at index " + std::to_string(i));
        emit_one_ir_op(ops[i], m, a);
    }
    positions.back() = a.pos;
    for (uint32_t i = 0; i < m.ir_len; ++i) {
        auto& o = ops[i];
        if (o.op == IR_JMP || o.op == IR_JCC) {
            uint32_t where = positions[i] + (o.op == IR_JMP ? 1 : 2);
            int32_t disp = (int32_t)positions.at(o.imm) - (int32_t)(where + 4);
            memcpy(serial.data() + where, &disp, 4);
        }
    }
    check(!a.overflow && a.pos == j.code_len && a.num_relocs == j.reloc_count, "serial size mismatch");
    check(!memcmp(serial.data(), code, j.code_len), "serial machine code differs");
    check(!memcmp(reloc.data(), relocs, j.reloc_count * sizeof(RelocRec)), "relocation mismatch");
}

static void test() {
    IrOp sentinel{};
    X64IrRec full{&sentinel, UINT32_MAX, 1, 0, false, 0};
    full.ret();
    full.ret();
    check(full.overflow && full.pos == UINT32_MAX && sentinel.op == IR_NOP, "recorder cursor wrapped");
    std::vector<IrOp> ops;
    std::vector<FuncJob> jobs;
    std::vector<IrFuncMeta> meta;
    std::vector<int> errors;
    auto add = [&](auto record, int expected = 0) {
        auto off = (uint32_t)ops.size();
        ops.resize(off + 16384);
        X64IrRec a{ops.data() + off, 0, 16384, 0, false, 0};
        record(a);
        check(!a.overflow, "test overflow");
        ops.resize(off + a.pos);
        FuncJob j{};
        j.code_len = 42;
        j.reloc_count = 18;
        jobs.push_back(j);
        meta.push_back({off, a.pos, 0, 0});
        errors.push_back(expected);
    };
    add([](auto& a) {
        a.mov_ri32(RAX, 42);
        a.ret();
    });
    add([](auto& a) {
        a.cmp_ri32(RDI, 0);
        a.setcc(CC_E, RAX);
        a.test_rr64(RAX, RAX);
        auto yes = a.jcc_rel32(CC_NE);
        a.mov_ri32(RAX, 7);
        auto end = a.jmp_rel32();
        for (int k = 0; k < 517; ++k)
            a.mov_ri32(RAX, 1234);
        a.patch_branch(yes, a.pos);
        a.mov_ri32(RAX, 42);
        a.patch_branch(end, a.pos);
        a.ret();
    });
    add([](auto& a) {
        a.mov_ri32(RAX, 0);
        auto loop = a.pos;
        a.add_ri32(RAX, 1);
        a.cmp_ri32(RAX, 4);
        a.patch_branch(a.jcc_rel32(CC_L), loop);
        a.ret();
    });
    add([](auto& a) {
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.emit32(16);
        a.mov_mr64(RBP, -8, RDI);
        a.mov_rm64(RAX, RBP, -8);
        a.add_ri64(RAX, 2);
        a.leave();
        a.ret();
    });
    add([](auto& a) {
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.emit32(2048);
        a.mov_mr64(RBP, -8, RDI);
        a.mov_rm64(RAX, RBP, -8);
        for (int i = 0; i < 129; i++)
            a.lea(RCX, RBP, -8 * (i + 1), 8);
        a.leave();
        a.ret();
    });
    add([](auto& a) {
        for (int i = 0; i < 129; ++i) {
            a.call_sym(i);
            a.lea_rip_reloc(RDI, i, -11, REL_RODATA);
        }
        a.ret();
    });
    add([](auto& a) {
        for (int i = 0; i < 257; ++i)
            a.patch_branch(a.jmp_rel32(), 257);
        a.mov_ri32(RAX, 9);
        a.ret();
    });
    add([](auto& a) {
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.emit32(16);
        a.mov_mr64(RBP, -8, RDI);
        a.mov_rm64(RAX, RBP, -8);
        a.lea(RCX, RBP, -16, 16);
        a.leave();
        a.ret();
    });
    for (int order : {0, 1}) {
        add([=](auto& a) {
            a.push(RBP);
            a.mov_rr64(RBP, RSP);
            a.emit32(2048);
            for (int i = 0; i < 2; ++i)
                a.mov_mr64(RBP, -8 - 1024 * (i ^ order), RDI);
            a.mov_rm64(RAX, RBP, -8);
            a.mov_rm64(RDX, RBP, -1032);
            a.add_rr64(RAX, RDX);
            a.leave();
            a.ret();
        });
    }
    add([](auto& a) {
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.emit32(20480);
        for (int i = 0; i < 17; ++i)
            a.mov_mr64(RBP, -8 - 1024 * i, RDI);
        a.mov_rm64(RAX, RBP, -8);
        a.leave();
        a.ret();
    });
    // A branch enters the middle of CMP/SETCC/TEST/JCC. The comparison
    // before the jump supplies the condition flags.
    add([](auto& a) {
        a.mov_ri32(RAX, 17);
        a.cmp_ri32(RDI, 0);
        auto skip = a.jmp_rel32();
        a.cmp_ri32(RDI, 99);
        a.patch_branch(skip, a.pos);
        a.setcc(CC_E, RAX);
        a.test_rr64(RAX, RAX);
        auto yes = a.jcc_rel32(CC_NE);
        a.mov_ri32(RAX, 9);
        a.patch_branch(yes, a.pos);
        a.ret();
    });
    add([](auto& a) {
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.emit32(16);
        a.mov_mr64(RBP, -8, RDI);
        a.call_sym(0); // setjmp may restore a previous register state
        a.mov_rm64(RAX, RBP, -8);
        a.leave();
        a.ret();
    });
    add([](auto& a) { a.emit32(UINT32_MAX); }, -98);
    for (uint32_t n :
         {1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 8191, 8192, 8193}) {
        add([n](auto& a) {
            for (uint32_t i = 1; i < n; ++i)
                a.mov_ri32(RAX, i);
            a.ret();
        });
    }
    add(
        [](auto& a) {
            a.mov_ri32(RAX, 3);
            a.ret();
        },
        -73);
    jobs.back().error_code = -73;
    add([](auto& a) { a.ret(); }, -99);
    meta.back().ir_off = UINT32_MAX;
    add(
        [](auto& a) {
            a.jmp_rel32();
            a.ret();
        },
        -98);
    add(
        [](auto& a) {
            a.emit_ir(IR_RAW_BYTES, 9);
            a.ret();
        },
        -98);
    add([](auto& a) {
        a.mov_ri32(RAX, 42);
        a.ret();
    });
    jobs.back().func_flags = 16u;
    add([](auto& a) {
        a.patch_branch(a.jmp_rel32(), 2);
        a.inline_asm(0, 1);
        a.ret();
    });
    jobs.back().func_flags = 64u;
    add([](auto& a) {
        a.mov_ri32(RAX, 42);
        a.ret();
    });
    jobs.back().func_flags = 512u;
    const uint32_t n = jobs.size(), op_count = ops.size();
    constexpr uint32_t code_cap = 1u << 20, rel_cap = 2048;
    gpu::DeviceBuffer<IrOp> d_ops;
    gpu::DeviceBuffer<FuncJob> d_jobs;
    gpu::DeviceBuffer<IrFuncMeta> d_meta;
    gpu::DeviceBuffer<TuEnv> d_envs;
    gpu::DeviceBuffer<SymRec> d_syms;
    gpu::DeviceBuffer<uint32_t> d_order, d_positions, d_bumps;
    gpu::DeviceBuffer<uint8_t> d_code;
    gpu::DeviceBuffer<RelocRec> d_relocs;
    std::vector<uint32_t> order(n);
    std::iota(order.rbegin(), order.rend(), 0u);
    upload(d_order, order);
    SymRec symbol{};
    symbol.name_hash = fnv1a_hash("setjmp", 6);
    TuEnv env{};
    env.syms = d_syms.ensure(1);
    env.num_syms = env.max_syms = 1;
    gpu::memcpy(env.syms, &symbol, sizeof(symbol));
    gpu::memcpy(d_envs.ensure(1), &env, sizeof(env));
    upload(d_ops, ops);
    upload(d_jobs, jobs);
    upload(d_meta, meta);
    gpu::memset(d_bumps.ensure(2), 0, 8);
    IrBatch b{d_jobs.data(), d_order.data(), n, d_envs.data(), 1, d_ops.data(),
              d_meta.data(), op_count, d_positions.ensure(op_count), op_count};
    IrOutput out{d_code.ensure(code_cap),  d_bumps.data(),     code_cap,
                 d_relocs.ensure(rel_cap), d_bumps.data() + 1, rel_cap};
    auto e0 = launch_ir_opt(b);
    auto e1 = launch_ir_lower(b, out);
    gpu::wait(e1);
    auto results = download(d_jobs);
    auto m = download(d_meta);
    auto ir = download(d_ops);
    auto code = download(d_code);
    auto relocs = download(d_relocs);
    auto pos = download(d_positions);
    for (uint32_t i = 0; i < n; ++i) {
        auto& job = results[i];
        check(job.error_code == errors[i],
              "error code changed at " + std::to_string(i) + " to " + std::to_string(job.error_code));
        if (job.func_flags & 512u) {
            check(job.code_len == 42, "ICF duplicate unexpectedly emitted");
            continue;
        }
        if (job.func_flags & 64u)
            check(ir[m[i].ir_off + 2].flags & 1, "host assembly branch target lost its label");
        if (job.func_flags || errors[i]) {
            check(job.code_len == 0 && job.reloc_count == 0, "stale output");
            continue;
        }
        check((job.code_off & 15u) == 0 && job.code_off + job.code_len <= code_cap &&
                  job.reloc_off + job.reloc_count <= rel_cap,
              "arena overflow");
        check_function(ir.data() + m[i].ir_off, m[i], job, code.data() + job.code_off,
                       relocs.data() + job.reloc_off, pos.data() + m[i].ir_off);
    }
    check(m[3].used_callee_mask == 1 && m[4].used_callee_mask == 0 && m[7].used_callee_mask == 0,
          "register allocation or alias protection");
    auto execute = [&](uint32_t i, int arg) {
        return execute_x86(code.data() + results[i].code_off, results[i].code_len, arg);
    };
    check(execute(0, 0) == 42, "return 42");
    check(execute(1, 0) == 42 && execute(1, 30) == 7, "forward branch");
    check(execute(2, 0) == 4, "backward branch");
    check(execute(3, 17) == 19, "callee-saved register");
    check(execute(4, 19) == 19, "LEA capacity");
    check(execute(6, 3) == 9, "repeated branch targets");
    check(execute(7, 21) == 21, "overlapping local");
    for (int i = 8; i <= 9; ++i) {
        auto pc = m[i].ir_off;
        check(m[i].used_callee_mask == 3 && ir[pc + 5].r2 == RBX && ir[pc + 6].r2 == R12,
              "hash tie was nondeterministic");
        check(execute(i, 21) == 42, "aliased slot promotion");
    }
    check(m[10].used_callee_mask == 0 && execute(10, 8) == 8, "bounded probe overflow");
    check(ir[m[11].ir_off + 4].op == IR_SETCC && execute(11, 0) == 1 && execute(11, 99) == 9,
          "branch target was fused away");
    check(m[12].used_callee_mask == 0, "local promoted across setjmp");
    printf("%u functions, %u IR ops, %zu B SLM/group, opt %.3f ms, lower %.3f ms\n", n, op_count,
           4 * sizeof(OptWarpSmem), gpu::elapsed_ms(e0), gpu::elapsed_ms(e1));
    b.count = 1;
    b.order = nullptr;
    auto overflow = [&](uint32_t bytes, uint32_t cursor, int32_t expected) {
        upload(d_jobs, jobs);
        gpu::memset(out.code, 0xcd, 32);
        gpu::memcpy(out.code_bump, &cursor, sizeof(cursor));
        out.code_cap = bytes;
        gpu::wait(launch_ir_lower(b, out));
        auto j = download(d_jobs)[0];
        auto bumps = download(d_bumps);
        check(j.error_code == expected, "unexpected capacity result");
        if (expected) {
            check(!j.code_len && !j.reloc_count && bumps[0] == cursor, "overflow changed extent");
            auto sentinel = download(d_code);
            for (int i = 0; i < 32; ++i)
                check(sentinel[i] == 0xcd, "out of range emission");
        }
    };
    overflow(results[0].code_len - 1, 0, -99);
    overflow(UINT32_MAX, UINT32_MAX - 1, -99);
    overflow(results[0].code_len, 0, 0);
    b.position_cap = 1;
    upload(d_jobs, jobs);
    gpu::wait(launch_ir_opt(b));
    check(download(d_jobs)[0].error_code == -99, "position capacity ignored");
    b.position_cap = op_count;
    b.jobs = d_jobs.data() + 5;
    b.meta = d_meta.data() + 5;
    out.code_cap = code_cap;
    out.reloc_cap = results[5].reloc_count - 1;
    gpu::memset(out.code_bump, 0, 8);
    gpu::memset(out.relocs, 0xab, sizeof(RelocRec) * results[5].reloc_count);
    gpu::wait(launch_ir_lower(b, out));
    check(download(d_jobs)[5].error_code == -99 && download(d_bumps)[1] == 0, "relocation overflow ignored");
    check(download(d_relocs)[0].offset == 0xababababu, "failed relocation wrote data");
    upload(d_jobs, jobs);
    out.reloc_cap = results[5].reloc_count;
    gpu::wait(launch_ir_lower(b, out));
    check(download(d_jobs)[5].error_code == 0 && download(d_bumps)[1] == out.reloc_cap,
          "exact relocation capacity rejected");
    gpu::wait(launch_ir_opt({}));
    gpu::wait(launch_ir_lower({}, {}));
    puts("IR lowering checks passed");
}

int main() {
    try {
        test();
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
