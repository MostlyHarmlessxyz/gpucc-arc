#pragma once
#include "compiler_api.hpp"
#include "vfs_thread_pool.hpp"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_ir.cuh"
#include "host_mini_x86_asm.hpp"
#include <string>
#include <vector>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <atomic>
#include <chrono>
#include <unordered_set>

extern char** environ;

// ============================================================
// Hybrid Host GAS `.s` Serializer + Fast posix_spawn `/usr/bin/as` Driver
// Supports TWO modes:
//   1. Mini-GAS (`serialize_mini_tu_to_gas`): emits ONLY the ~8% FJ_HAS_ASM
//      functions (+ aliases to them) from GPU-compacted buffers, then merges
//      in-memory with the GPU-compiled ELF64 `.o` via `host_elf::merge_elf64_objs`!
//   2. Full-TU GAS (`serialize_tu_to_gas`): fallback ONLY for the <1% TUs with
//      arbitrary non-EXPORT_SYMBOL file-scope `asm(...)` directives!
// ============================================================

namespace host_asm {

static inline const char* reg64(uint8_t r) {
    static const char* T[16] = {"%rax","%rcx","%rdx","%rbx","%rsp","%rbp","%rsi","%rdi","%r8","%r9","%r10","%r11","%r12","%r13","%r14","%r15"};
    return T[r & 15];
}
static inline const char* reg32(uint8_t r) {
    static const char* T[16] = {"%eax","%ecx","%edx","%ebx","%esp","%ebp","%esi","%edi","%r8d","%r9d","%r10d","%r11d","%r12d","%r13d","%r14d","%r15d"};
    return T[r & 15];
}
static inline const char* reg16(uint8_t r) {
    static const char* T[16] = {"%ax","%cx","%dx","%bx","%sp","%bp","%si","%di","%r8w","%r9w","%r10w","%r11w","%r12w","%r13w","%r14w","%r15w"};
    return T[r & 15];
}
static inline const char* reg8(uint8_t r) {
    static const char* T[16] = {"%al","%cl","%dl","%bl","%spl","%bpl","%sil","%dil","%r8b","%r9b","%r10b","%r11b","%r12b","%r13b","%r14b","%r15b"};
    return T[r & 15];
}
static inline const char* cc_name(uint8_t cc) {
    static const char* T[16] = {"o","no","b","ae","e","ne","be","a","s","ns","p","np","l","ge","le","g"};
    return T[cc & 15];
}

// Fast integer-to-ASCII appenders (10x faster than snprintf!)
static inline void app_u64(std::string& out, uint64_t v) {
    char tmp[24];
    int p = 24;
    do { tmp[--p] = (char)('0' + (v % 10)); v /= 10; } while (v);
    out.append(tmp + p, 24 - p);
}
static inline void app_i64(std::string& out, int64_t v) {
    if (v < 0) {
        out.push_back('-');
        app_u64(out, (uint64_t)(-(v + 1)) + 1ULL);
    } else {
        app_u64(out, (uint64_t)v);
    }
}
static inline void app_hex2(std::string& out, uint8_t b) {
    static const char H[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
    out.append("0x", 2);
    out.push_back(H[b >> 4]);
    out.push_back(H[b & 15]);
}

// ============================================================
// Compact GPU-Packed Mini-GAS Descriptors (ZERO h_src_wave / syms D2H!)
// ============================================================
struct MiniFuncDesc {
    uint32_t sym_id;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t sec_off;          // 0 if standard .text
    uint32_t sec_len;          // 0 if standard .text
    uint32_t op_off;           // index into packed mini_ops
    uint32_t op_len;
    uint8_t  linkage;
    uint8_t  is_weak;
    uint8_t  used_callee_mask;
    uint8_t  pad;
    int32_t  callee_save_base;
};

struct MiniAliasDesc {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t tgt_off;
    uint32_t tgt_len;
    uint8_t  linkage;
    uint8_t  is_weak;
    uint16_t pad;
};

struct MiniTuSlice {
    uint32_t tu_id;
    uint32_t compile_flags;
    uint32_t func_off, func_cnt;
    uint32_t alias_off, alias_cnt;
    uint32_t top_asm_off, top_asm_len;
};

struct MiniGasWavePack {
    std::vector<MiniTuSlice>   tus;
    std::vector<MiniFuncDesc>  funcs;
    std::vector<MiniAliasDesc> aliases;
    std::vector<IrOp>          ops;
    std::vector<char>          strs;
    std::vector<char>          asms;
};

// Shared fast IR-op-to-GAS emitter used by both Mini-GAS and Full-TU GAS!
template <typename SymResolverFn, typename RelocExprFn, typename ClabelFn, typename AsmTextFn>
static inline void emit_ir_func_body(
    std::string& out,
    uint32_t sym_id,
    uint32_t compile_flags,
    uint8_t used_callee_mask,
    int32_t callee_save_base,
    const IrOp* ops,
    uint32_t n,
    SymResolverFn&& append_sym,
    RelocExprFn&& append_reloc_expr,
    ClabelFn&& append_clabel,
    AsmTextFn&& append_asm_text)
{
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    auto app_rr = [&](const char* op, const char* s, const char* d) {
        out.push_back('\t'); out.append(op); out.push_back(' '); out.append(s); out.append(", ", 2); out.append(d); out.push_back('\n');
    };
    auto app_ri = [&](const char* op, int32_t imm, const char* d) {
        out.push_back('\t'); out.append(op); out.append(" $", 2); app_i64(out, imm); out.append(", ", 2); out.append(d); out.push_back('\n');
    };
    auto app_rm = [&](const char* op, int32_t disp, const char* base, const char* d, uint8_t seg = 0) {
        out.push_back('\t'); out.append(op); out.push_back(' ');
        if (seg == 1) out.append("%gs:", 4);
        else if (seg == 2) out.append("%fs:", 4);
        if (disp != 0) app_i64(out, disp);
        out.push_back('('); out.append(base); out.append("), ", 3); out.append(d); out.push_back('\n');
    };
    auto app_mr = [&](const char* op, const char* s, int32_t disp, const char* base, uint8_t seg = 0) {
        out.push_back('\t'); out.append(op); out.push_back(' '); out.append(s); out.append(", ", 2);
        if (seg == 1) out.append("%gs:", 4);
        else if (seg == 2) out.append("%fs:", 4);
        if (disp != 0) app_i64(out, disp);
        out.push_back('('); out.append(base); out.append(")\n", 2);
    };
    auto app_u1 = [&](const char* op, const char* r) {
        out.push_back('\t'); out.append(op); out.push_back(' '); out.append(r); out.push_back('\n');
    };
    auto app_xmm = [&](uint8_t r) { out.append("%xmm", 4); app_u64(out, r); };

    for (uint32_t i = 0; i < n; i++) {
        const IrOp& o = ops[i];
        if (o.flags & 1) {
            out.append(".Lir_", 5); app_u64(out, sym_id); out.push_back('_'); app_u64(out, i); out.append(":\n", 2);
        }
        int32_t d32 = (int32_t)(int64_t)o.imm;
        switch (o.op) {
            case IR_NOP: case IR_ASM_BARRIER: break;
            case IR_UD2: out.append("\tud2\n", 5); break;
            case IR_RET: out.append("\tret\n", 5); break;
            case IR_RAW_BYTES:
                if (o.r1 > 0) {
                    out.append("\t.byte ", 7);
                    for (uint8_t k = 0; k < o.r1; k++) {
                        if (k > 0) out.push_back(',');
                        app_hex2(out, (uint8_t)(o.imm >> (k * 8)));
                    }
                    out.push_back('\n');
                }
                break;
            case IR_LEAVE:
                if (used_callee_mask) {
                    int sl = 0;
                    for (int r = 0; r < 5; r++) {
                        if (used_callee_mask & (1u << r)) {
                            app_rm("movq", callee_save_base - sl * 8, "%rbp", reg64(CALLEE_REGS[r]));
                            sl++;
                        }
                    }
                }
                out.append("\tleave\n", 7);
                break;
            case IR_PROLOGUE_SUB_RSP:
                if (o.imm != 0) {
                    out.append("\tsubq $", 7); app_u64(out, (uint32_t)o.imm); out.append(", %rsp\n", 7);
                }
                if (used_callee_mask) {
                    int sl = 0;
                    for (int r = 0; r < 5; r++) {
                        if (used_callee_mask & (1u << r)) {
                            app_mr("movq", reg64(CALLEE_REGS[r]), callee_save_base - sl * 8, "%rbp");
                            sl++;
                        }
                    }
                }
                break;
            case IR_PUSH: app_u1("pushq", reg64(o.r1)); break;
            case IR_POP:  app_u1("popq",  reg64(o.r1)); break;
            case IR_MOV_RR64: app_rr("movq", reg64(o.r2), reg64(o.r1)); break;
            case IR_MOV_RR32: app_rr("movl", reg32(o.r2), reg32(o.r1)); break;
            case IR_MOV_RI64:
                if (o.imm == 0) app_rr("xorl", reg32(o.r1), reg32(o.r1));
                else if ((int64_t)o.imm >= -2147483648LL && (int64_t)o.imm <= 2147483647LL) {
                    out.append("\tmovq $", 7); app_i64(out, (int64_t)o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                } else {
                    out.append("\tmovabsq $", 10); app_u64(out, o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                }
                break;
            case IR_MOV_RI32:
                if ((uint32_t)o.imm == 0) app_rr("xorl", reg32(o.r1), reg32(o.r1));
                else { out.append("\tmovl $", 7); app_u64(out, (uint32_t)o.imm); out.append(", ", 2); out.append(reg32(o.r1)); out.push_back('\n'); }
                break;
            case IR_MOV_RM64:   app_rm("movq",   d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_RM32:   app_rm("movl",   d32, reg64(o.r2), reg32(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSXD_RM:  app_rm("movslq", d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSX_RM8:  app_rm("movsbq", d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVZX_RM8:  app_rm("movzbl", d32, reg64(o.r2), reg32(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSX_RM16: app_rm("movswq", d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVZX_RM16: app_rm("movzwl", d32, reg64(o.r2), reg32(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR64:   app_mr("movq", reg64(o.r2), d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR32:   app_mr("movl", reg32(o.r2), d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR16:   app_mr("movw", reg16(o.r2), d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR8:    app_mr("movb", reg8(o.r2),  d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSX_RR8:  app_rr("movsbq", reg8(o.r2),  reg64(o.r1)); break;
            case IR_MOVZX_RR8:  app_rr("movzbl", reg8(o.r2),  reg32(o.r1)); break;
            case IR_MOVSX_RR16: app_rr("movswq", reg16(o.r2), reg64(o.r1)); break;
            case IR_MOVZX_RR16: app_rr("movzwl", reg16(o.r2), reg32(o.r1)); break;
            case IR_MOVSXD_RR:  app_rr("movslq", reg32(o.r2), reg64(o.r1)); break;
            case IR_LEA:        app_rm("leaq",   d32, reg64(o.r2), reg64(o.r1)); break;
            case IR_LEA_RIP_RELOC:
                out.append("\tleaq ", 6);
                append_reloc_expr(out, o);
                out.append("(%rip), ", 8); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_MOV_RIP_GOT:
                if (compile_flags & CF_KERNEL_MODEL) {
                    out.append("\tmovq $", 7); append_sym(out, o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                } else {
                    out.append("\tmovq ", 6); append_sym(out, o.imm); out.append("@GOTPCREL(%rip), ", 17); out.append(reg64(o.r1)); out.push_back('\n');
                }
                break;
            case IR_MOV_SYM_32S:
                out.append("\tmovq $", 7); append_sym(out, o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_ADD_RR64:  app_rr("addq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_SUB_RR64:  app_rr("subq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_AND_RR64:  app_rr("andq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_OR_RR64:   app_rr("orq",   reg64(o.r2), reg64(o.r1)); break;
            case IR_XOR_RR64:  app_rr("xorq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_CMP_RR64:  app_rr("cmpq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_TEST_RR64: app_rr("testq", reg64(o.r2), reg64(o.r1)); break;
            case IR_ADD_RR32:  app_rr("addl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_SUB_RR32:  app_rr("subl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_AND_RR32:  app_rr("andl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_OR_RR32:   app_rr("orl",   reg32(o.r2), reg32(o.r1)); break;
            case IR_XOR_RR32:  app_rr("xorl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_CMP_RR32:  app_rr("cmpl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_TEST_RR32: app_rr("testl", reg32(o.r2), reg32(o.r1)); break;
            case IR_ADD_RI64:  app_ri("addq",  d32, reg64(o.r1)); break;
            case IR_OR_RI64:   app_ri("orq",   d32, reg64(o.r1)); break;
            case IR_AND_RI64:  app_ri("andq",  d32, reg64(o.r1)); break;
            case IR_SUB_RI64:  app_ri("subq",  d32, reg64(o.r1)); break;
            case IR_XOR_RI64:  app_ri("xorq",  d32, reg64(o.r1)); break;
            case IR_CMP_RI64:  app_ri("cmpq",  d32, reg64(o.r1)); break;
            case IR_ADD_RI32:  app_ri("addl",  d32, reg32(o.r1)); break;
            case IR_OR_RI32:   app_ri("orl",   d32, reg32(o.r1)); break;
            case IR_AND_RI32:  app_ri("andl",  d32, reg32(o.r1)); break;
            case IR_SUB_RI32:  app_ri("subl",  d32, reg32(o.r1)); break;
            case IR_XOR_RI32:  app_ri("xorl",  d32, reg32(o.r1)); break;
            case IR_CMP_RI32:  app_ri("cmpl",  d32, reg32(o.r1)); break;
            case IR_IMUL_RR64: app_rr("imulq", reg64(o.r2), reg64(o.r1)); break;
            case IR_IMUL_RR32: app_rr("imull", reg32(o.r2), reg32(o.r1)); break;
            case IR_IMUL_RRI64:
                out.append("\timulq $", 8); app_i64(out, d32); out.append(", ", 2); out.append(reg64(o.r2));
                out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_CQO: out.append("\tcqto\n", 6); break;
            case IR_CDQ: out.append("\tcltd\n", 6); break;
            case IR_IDIV64: app_u1("idivq", reg64(o.r1)); break;
            case IR_DIV64:  app_u1("divq",  reg64(o.r1)); break;
            case IR_MUL64:  app_u1("mulq",  reg64(o.r1)); break;
            case IR_IDIV32: app_u1("idivl", reg32(o.r1)); break;
            case IR_DIV32:  app_u1("divl",  reg32(o.r1)); break;
            case IR_NEG64:  app_u1("negq",  reg64(o.r1)); break;
            case IR_NOT64:  app_u1("notq",  reg64(o.r1)); break;
            case IR_NEG32:  app_u1("negl",  reg32(o.r1)); break;
            case IR_NOT32:  app_u1("notl",  reg32(o.r1)); break;
            case IR_SHL_CL64: app_rr("shlq", "%cl", reg64(o.r1)); break;
            case IR_SHR_CL64: app_rr("shrq", "%cl", reg64(o.r1)); break;
            case IR_SAR_CL64: app_rr("sarq", "%cl", reg64(o.r1)); break;
            case IR_SHL_CL32: app_rr("shll", "%cl", reg32(o.r1)); break;
            case IR_SHR_CL32: app_rr("shrl", "%cl", reg32(o.r1)); break;
            case IR_SAR_CL32: app_rr("sarl", "%cl", reg32(o.r1)); break;
            case IR_SHL_I64:  app_ri("shlq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_SHR_I64:  app_ri("shrq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_SAR_I64:  app_ri("sarq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_SETCC:
                out.append("\tset", 4); out.append(cc_name(o.r1)); out.push_back(' '); out.append(reg8(o.r2));
                out.append("\n\tmovzbl ", 9); out.append(reg8(o.r2)); out.append(", ", 2); out.append(reg32(o.r2)); out.push_back('\n');
                break;
            case IR_JMP: {
                uint32_t tgt = (uint32_t)o.imm;
                out.append("\tjmp .Lir_", 10); app_u64(out, sym_id); out.push_back('_');
                if (tgt < n) app_u64(out, tgt); else out.append("end", 3);
                out.push_back('\n');
                break;
            }
            case IR_JCC: {
                uint32_t tgt = (uint32_t)o.imm;
                out.append("\tj", 2); out.append(cc_name(o.r1)); out.append(" .Lir_", 6); app_u64(out, sym_id); out.push_back('_');
                if (tgt < n) app_u64(out, tgt); else out.append("end", 3);
                out.push_back('\n');
                break;
            }
            case IR_CALL_SYM: out.append("\tcall ", 6); append_sym(out, o.imm); out.push_back('\n'); break;
            case IR_CALL_R64: out.append("\tcall *", 7); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_REP_MOVSB: out.append("\trep movsb\n", 11); break;
            case IR_REP_STOSB: out.append("\trep stosb\n", 11); break;
            case IR_BSWAP32: app_u1("bswapl", reg32(o.r1)); break;
            case IR_BSWAP64: app_u1("bswapq", reg64(o.r1)); break;
            case IR_BSR32:   app_rr("bsrl", reg32(o.r2), reg32(o.r1)); break;
            case IR_BSR64:   app_rr("bsrq", reg64(o.r2), reg64(o.r1)); break;
            case IR_BSF32:   app_rr("bsfl", reg32(o.r2), reg32(o.r1)); break;
            case IR_BSF64:   app_rr("bsfq", reg64(o.r2), reg64(o.r1)); break;
            case IR_POPCNT32:app_rr("popcntl", reg32(o.r2), reg32(o.r1)); break;
            case IR_POPCNT64:app_rr("popcntq", reg64(o.r2), reg64(o.r1)); break;
            case IR_MOVSD_RR: out.append("\tmovsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSS_RR: out.append("\tmovss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSD_XM: out.append("\tmovsd ", 7); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r2)); out.append("), ", 3); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSD_MX: out.append("\tmovsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r1)); out.append(")\n", 2); break;
            case IR_MOVSS_XM: out.append("\tmovss ", 7); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r2)); out.append("), ", 3); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSS_MX: out.append("\tmovss ", 7); app_xmm(o.r2); out.append(", ", 2); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r1)); out.append(")\n", 2); break;
            case IR_MOVQ_XR:  out.append("\tmovq ", 6); out.append(reg64(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVQ_RX:  out.append("\tmovq ", 6); app_xmm(o.r2); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_MOVD_XR:  out.append("\tmovd ", 6); out.append(reg32(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVD_RX:  out.append("\tmovd ", 6); app_xmm(o.r2); out.append(", ", 2); out.append(reg32(o.r1)); out.push_back('\n'); break;
            case IR_ADDSD:    out.append("\taddsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_SUBSD:    out.append("\tsubsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MULSD:    out.append("\tmulsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_DIVSD:    out.append("\tdivsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_ADDSS:    out.append("\taddss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_SUBSS:    out.append("\tsubss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MULSS:    out.append("\tmulss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_DIVSS:    out.append("\tdivss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_UCOMISD:  out.append("\tucomisd ", 9); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_UCOMISS:  out.append("\tucomiss ", 9); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_PXOR_XX:  out.append("\tpxor ", 6); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSS2SD: out.append("\tcvtss2sd ", 10); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSD2SS: out.append("\tcvtsd2ss ", 10); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSI2SD64: out.append("\tcvtsi2sdq ", 11); out.append(reg64(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSI2SS64: out.append("\tcvtsi2ssq ", 11); out.append(reg64(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTTSD2SI64:out.append("\tcvttsd2siq ", 12); app_xmm(o.r2); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_CVTTSS2SI64:out.append("\tcvttss2siq ", 12); app_xmm(o.r2); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_CLABEL:
                out.append(".Lclbl_", 7); app_u64(out, sym_id);
                if (o.aux > 0) { out.append("_i", 2); app_u64(out, o.aux); }
                out.push_back('_');
                append_clabel(out, o.imm);
                out.append(":\n", 2);
                break;
            case IR_INLINE_ASM:
                out.append("#APP\n", 5);
                append_asm_text(out, o.imm);
                out.append("#NO_APP\n", 8);
                break;
            default: break;
        }
    }
}

// ============================================================
// Mode 1: Fast Mini-GAS Serializer (ONLY FJ_HAS_ASM funcs + aliases!)
// ============================================================
static inline std::string serialize_mini_tu_to_gas(const MiniGasWavePack& pack, const MiniTuSlice& sl) {
    std::string out;
    out.reserve(8192);
    const char* sp = pack.strs.data();
    const size_t ssz = pack.strs.size();
    const char* ap = pack.asms.data();
    const size_t asz = pack.asms.size();

    auto app_packed_str = [&](std::string& dst, uint64_t packed) {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= ssz) dst.append(sp + off, len);
        else dst.append("__gpucc_unk");
    };
    auto app_mini_reloc = [&](std::string& dst, const IrOp& o) {
        int64_t add = (int32_t)o.aux;
        if (o.r2 == REL_SYM) {
            app_packed_str(dst, o.imm);
        } else if (o.r2 == REL_RODATA) {
            dst.append("__gpucc_rodata"); add += (int64_t)(uint32_t)o.imm;
        } else if (o.r2 == REL_DATA) {
            dst.append("__gpucc_data"); add += (int64_t)(uint32_t)o.imm;
        } else if (o.r2 == REL_BSS) {
            dst.append("__gpucc_bss"); add += (int64_t)(uint32_t)o.imm;
        } else {
            dst.push_back('0');
        }
        if (add > 0) { dst.push_back('+'); app_i64(dst, add); }
        else if (add < 0) { app_i64(dst, add); }
    };
    auto app_packed_asm = [&](std::string& dst, uint64_t packed) {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= asz) dst.append(ap + off, len);
    };

    if (sl.top_asm_len > 0 && (size_t)sl.top_asm_off + sl.top_asm_len <= asz) {
        out.append(ap + sl.top_asm_off, sl.top_asm_len);
        out.push_back('\n');
    }

    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) {
        const MiniFuncDesc& fd = pack.funcs[sl.func_off + fi];
        if (fd.sec_len > 0 && (size_t)fd.sec_off + fd.sec_len <= ssz) {
            out.append("\t.section ", 10);
            out.append(sp + fd.sec_off, fd.sec_len);
            out.append(",\"ax\",@progbits\n", 16);
        } else {
            out.append("\t.section .text,\"ax\",@progbits\n", 31);
        }
        out.append("\t.p2align 4\n", 12);
        const char* fnm = ((size_t)fd.name_off + fd.name_len <= ssz) ? (sp + fd.name_off) : "__gpucc_fn";
        uint32_t flen = ((size_t)fd.name_off + fd.name_len <= ssz) ? fd.name_len : 10;
        if (fd.linkage == LINK_GLOBAL) {
            out.append(fd.is_weak ? "\t.weak " : "\t.globl ");
            out.append(fnm, flen); out.push_back('\n');
        }
        out.append("\t.type ", 7); out.append(fnm, flen); out.append(", @function\n", 12);
        out.append(fnm, flen); out.append(":\n", 2);

        emit_ir_func_body(
            out, fd.sym_id, sl.compile_flags, fd.used_callee_mask, fd.callee_save_base,
            pack.ops.data() + fd.op_off, fd.op_len,
            app_packed_str, app_mini_reloc, app_packed_str, app_packed_asm);

        out.append(".Lir_", 5); app_u64(out, fd.sym_id); out.append("_end:\n\t.size ", 13);
        out.append(fnm, flen); out.append(", .-", 4); out.append(fnm, flen); out.push_back('\n');
    }

    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) {
        const MiniAliasDesc& ad = pack.aliases[sl.alias_off + ai];
        if ((size_t)ad.name_off + ad.name_len > ssz || (size_t)ad.tgt_off + ad.tgt_len > ssz) continue;
        if (ad.linkage == LINK_GLOBAL) {
            out.append(ad.is_weak ? "\t.weak " : "\t.globl ");
            out.append(sp + ad.name_off, ad.name_len); out.push_back('\n');
        }
        out.append("\t.set ", 6); out.append(sp + ad.name_off, ad.name_len);
        out.append(", ", 2); out.append(sp + ad.tgt_off, ad.tgt_len); out.push_back('\n');
    }
    out.append("\t.section .note.GNU-stack,\"\",@progbits\n");
    return out;
}

// ============================================================
// Mode 2: Full-TU GAS Fallback (ONLY for the <1% TUs with arbitrary file-scope asm)
// ============================================================
struct TuAsmInput {
    uint32_t tu_id;
    uint32_t compile_flags;
    uint32_t pp_off;
    std::vector<char>           src_slice;
    const std::vector<char>*    pch_src = nullptr;
    std::vector<SymRec>         syms;
    std::vector<uint8_t>        rodata;
    std::vector<uint8_t>        data;
    uint32_t                    bss_size;
    std::vector<RelocRec>       data_relocs;
    std::vector<char>           synth_names;
    std::vector<CustomSecRec>   custom_secs;
    std::vector<CustomDataItem> cdata_items;
    std::vector<char>           asm_text;
    std::vector<std::pair<uint32_t, uint32_t>> top_asms;
    std::vector<FuncJob>        jobs;
    std::vector<IrFuncMeta>     metas;
    std::vector<IrOp>           all_ops;
    std::vector<uint32_t>       func_op_offs;
};

static inline void append_sym_name_of(std::string& dst, const TuAsmInput& ti, const char* h_src, uint32_t sid) {
    if (sid >= ti.syms.size()) { dst.append("__gpucc_unk"); return; }
    const SymRec& s = ti.syms[sid];
    auto app_off = [&](uint32_t off, uint32_t len) {
        if (off & 0x80000000u) {
            uint32_t o = off & 0x3FFFFFFFu;
            if (o + len <= ti.synth_names.size()) { dst.append(ti.synth_names.data() + o, len); return; }
        }
        if (off & 0x40000000u) {
            uint32_t o = off & 0x3FFFFFFFu;
            if (ti.pch_src && o + len <= ti.pch_src->size()) { dst.append(ti.pch_src->data() + o, len); return; }
        }
        dst.append(h_src + (off - ti.pp_off), len);
    };
    if (s.asm_name_len > 0) { app_off(s.asm_name_off, s.asm_name_len); return; }
    app_off(s.name_off, s.name_len);
}

static inline std::string sym_name_of(const TuAsmInput& ti, const char* h_src, uint32_t sid) {
    std::string r;
    append_sym_name_of(r, ti, h_src, sid);
    return r;
}

static inline void append_reloc_target_expr(std::string& dst, const TuAsmInput& ti, const char* h_src, const RelocRec& rr) {
    int64_t add = rr.addend;
    if (rr.target_kind == REL_SYM) {
        append_sym_name_of(dst, ti, h_src, rr.target_id);
    } else if (rr.target_kind == REL_RODATA) {
        dst.append(".Lrodata_base"); add += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_DATA) {
        dst.append(".Ldata_base"); add += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_BSS) {
        dst.append(".Lbss_base"); add += (int64_t)rr.target_id;
    } else {
        dst.push_back('0');
    }
    if (add > 0) { dst.push_back('+'); app_i64(dst, add); }
    else if (add < 0) { app_i64(dst, add); }
}

static inline void emit_bytes_gas(std::string& out, const uint8_t* ptr, uint32_t len) {
    uint32_t i = 0;
    while (i < len) {
        uint32_t z = i;
        while (z < len && ptr[z] == 0) z++;
        if (z - i >= 8) {
            out.append("\t.zero ", 7); app_u64(out, z - i); out.push_back('\n');
            i = z; continue;
        }
        uint32_t chunk = (len - i < 16) ? (len - i) : 16;
        out.append("\t.byte ", 7);
        for (uint32_t k = 0; k < chunk; k++) {
            if (k > 0) out.push_back(',');
            app_u64(out, ptr[i + k]);
        }
        out.push_back('\n');
        i += chunk;
    }
}

static inline void emit_data_section_body(
    std::string& out, const TuAsmInput& ti, const char* h_src,
    const uint8_t* buf, uint32_t buf_len,
    std::vector<std::pair<uint32_t, uint32_t>>& labels,
    std::vector<RelocRec>& rels)
{
    std::sort(labels.begin(), labels.end());
    std::sort(rels.begin(), rels.end(), [](const RelocRec& a, const RelocRec& b) { return a.offset < b.offset; });
    size_t li = 0, ri = 0;
    uint32_t cur = 0;
    auto flush_labels_at = [&](uint32_t off) {
        while (li < labels.size() && labels[li].first <= off) {
            uint32_t sid = labels[li++].second;
            const SymRec& s = ti.syms[sid];
            std::string nm = sym_name_of(ti, h_src, sid);
            if (s.linkage == LINK_GLOBAL) {
                out.append(s.is_weak ? "\t.weak " : "\t.globl ");
                out.append(nm); out.push_back('\n');
            }
            out.append("\t.type ", 7); out.append(nm); out.append(", @object\n", 10);
            out.append(nm); out.append(":\n", 2);
        }
    };
    while (cur < buf_len || li < labels.size() || ri < rels.size()) {
        uint32_t next_l = (li < labels.size()) ? labels[li].first : UINT32_MAX;
        uint32_t next_r = (ri < rels.size()) ? rels[ri].offset : UINT32_MAX;
        uint32_t stop = buf_len;
        if (next_l < stop) stop = next_l;
        if (next_r < stop) stop = next_r;
        if (stop > cur && buf) { emit_bytes_gas(out, buf + cur, stop - cur); cur = stop; }
        else if (stop > cur && !buf) { out.append("\t.zero ", 7); app_u64(out, stop - cur); out.push_back('\n'); cur = stop; }
        if (next_l <= cur && li < labels.size()) { flush_labels_at(cur); continue; }
        if (next_r <= cur && ri < rels.size()) {
            const RelocRec& rr = rels[ri++];
            if (rr.offset < cur) continue;
            uint32_t rsz = (rr.type == R_X86_64_64) ? 8u : 4u;
            out.append((rsz == 8) ? "\t.quad " : "\t.long ", 7);
            append_reloc_target_expr(out, ti, h_src, rr);
            out.push_back('\n');
            cur += rsz; continue;
        }
        if (cur >= buf_len) { flush_labels_at(UINT32_MAX); break; }
    }
}

static inline std::string serialize_tu_to_gas(const TuAsmInput& ti, const char* h_src) {
    std::string out;
    out.reserve(65536);

    for (auto& ta : ti.top_asms) {
        if (ta.first + ta.second <= ti.asm_text.size()) {
            out.append(ti.asm_text.data() + ta.first, ta.second);
            out.push_back('\n');
        }
    }
    if (!ti.rodata.empty()) {
        out.append("\t.section .rodata,\"a\",@progbits\n\t.p2align 4\n.Lrodata_base:\n");
        emit_bytes_gas(out, ti.rodata.data(), (uint32_t)ti.rodata.size());
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> dlabels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const SymRec& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_DATA)
                dlabels.push_back({(uint32_t)s.val, i});
        }
        std::vector<RelocRec> drels;
        for (const auto& rr : ti.data_relocs) if (rr.src_sec < SEC_FIRST_CUSTOM) drels.push_back(rr);
        if (!ti.data.empty() || !dlabels.empty()) {
            out.append("\t.section .data,\"aw\",@progbits\n\t.p2align 4\n.Ldata_base:\n");
            emit_data_section_body(out, ti, h_src, ti.data.data(), (uint32_t)ti.data.size(), dlabels, drels);
        }
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> blabels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const SymRec& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_BSS)
                blabels.push_back({(uint32_t)s.val, i});
        }
        if (ti.bss_size > 0 || !blabels.empty()) {
            out.append("\t.section .bss,\"aw\",@nobits\n\t.p2align 4\n.Lbss_base:\n");
            std::vector<RelocRec> empty_r;
            emit_data_section_body(out, ti, h_src, nullptr, ti.bss_size, blabels, empty_r);
        }
    }
    auto str_from_off = [&](uint32_t off, uint32_t len) -> std::string {
        if (off & 0x80000000u) {
            uint32_t so = off & 0x3FFFFFFFu;
            if (so + len <= ti.synth_names.size()) return std::string(ti.synth_names.data() + so, len);
            return "";
        }
        if (off & 0x40000000u) {
            uint32_t so = off & 0x3FFFFFFFu;
            if (ti.pch_src && so + len <= ti.pch_src->size()) return std::string(ti.pch_src->data() + so, len);
            return "";
        }
        return std::string(h_src + (off - ti.pp_off), len);
    };
    for (uint32_t c = 0; c < ti.custom_secs.size(); c++) {
        const CustomSecRec& cs = ti.custom_secs[c];
        if (cs.is_exec) continue;
        std::string sname = str_from_off(cs.name_off, cs.name_len);
        out.append("\t.section "); out.append(sname); out.append(",\"");
        out.append(cs.is_write ? "aw" : "a"); out.append("\",");
        out.append(cs.is_nobits ? "@nobits\n" : "@progbits\n");
        out.append("\t.balign "); app_u64(out, cs.align ? cs.align : 1u); out.push_back('\n');

        std::vector<uint8_t> sec_buf;
        std::vector<std::pair<uint32_t, uint32_t>> clabels;
        std::vector<RelocRec> crels;
        std::vector<CustomDataItem> my_items;
        uint32_t off = 0;
        for (auto it : ti.cdata_items) {
            if (it.sec_idx != c) continue;
            uint32_t ial = it.align ? it.align : 1u;
            off = (off + ial - 1u) & ~(ial - 1u);
            it.sec_off = off;
            my_items.push_back(it);
            clabels.push_back({off, it.sym_id});
            off += it.size;
        }
        if (!cs.is_nobits) {
            sec_buf.assign(off, 0);
            for (const auto& it : my_items) {
                if (it.data_off != UINT32_MAX && it.data_off + it.size <= ti.data.size())
                    memcpy(sec_buf.data() + it.sec_off, ti.data.data() + it.data_off, it.size);
            }
            for (auto rr : ti.data_relocs) {
                if (rr.src_sec == SEC_FIRST_CUSTOM + c) {
                    for (const auto& it : my_items) {
                        if (it.data_off != UINT32_MAX && rr.offset >= it.data_off && rr.offset < it.data_off + it.size) {
                            rr.offset = it.sec_off + (rr.offset - it.data_off); break;
                        }
                    }
                    crels.push_back(rr);
                }
            }
        }
        emit_data_section_body(out, ti, h_src, cs.is_nobits ? nullptr : sec_buf.data(), off, clabels, crels);
    }

    auto app_full_sym = [&](std::string& dst, uint64_t sid) { append_sym_name_of(dst, ti, h_src, (uint32_t)sid); };
    auto app_full_rel = [&](std::string& dst, const IrOp& o) {
        RelocRec rr{0, (uint32_t)o.imm, (int32_t)o.aux, R_X86_64_PC32, o.r2, 0, 0};
        append_reloc_target_expr(dst, ti, h_src, rr);
    };
    auto app_full_clbl = [&](std::string& dst, uint64_t imm) {
        dst.append(str_from_off((uint32_t)(imm & 0xFFFFFFFFULL), (uint32_t)(imm >> 32)));
    };
    auto app_full_asm = [&](std::string& dst, uint64_t imm) {
        uint32_t aoff = (uint32_t)(imm & 0xFFFFFFFFULL), alen = (uint32_t)(imm >> 32);
        if (aoff + alen <= ti.asm_text.size()) dst.append(ti.asm_text.data() + aoff, alen);
    };

    for (size_t j = 0; j < ti.jobs.size(); j++) {
        const FuncJob& fj = ti.jobs[j];
        if (fj.func_flags & 16u) continue;
        const SymRec& fs = ti.syms[fj.sym_id];
        const IrFuncMeta& fm = ti.metas[j];
        if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ti.custom_secs.size()) {
            const CustomSecRec& cs = ti.custom_secs[fs.section - SEC_FIRST_CUSTOM];
            out.append("\t.section "); out.append(str_from_off(cs.name_off, cs.name_len)); out.append(",\"ax\",@progbits\n");
        } else {
            out.append("\t.section .text,\"ax\",@progbits\n");
        }
        out.append("\t.p2align 4\n");
        std::string fnm = sym_name_of(ti, h_src, fj.sym_id);
        if (fs.linkage == LINK_GLOBAL) {
            out.append(fs.is_weak ? "\t.weak " : "\t.globl ");
            out.append(fnm); out.push_back('\n');
        }
        out.append("\t.type "); out.append(fnm); out.append(", @function\n");
        out.append(fnm); out.append(":\n");
        emit_ir_func_body(
            out, fj.sym_id, ti.compile_flags, fm.used_callee_mask, fm.callee_save_base,
            ti.all_ops.data() + ti.func_op_offs[j], fm.ir_len,
            app_full_sym, app_full_rel, app_full_clbl, app_full_asm);
        out.append(".Lir_"); app_u64(out, fj.sym_id); out.append("_end:\n\t.size ");
        out.append(fnm); out.append(", .-"); out.append(fnm); out.push_back('\n');
    }

    for (uint32_t i = 0; i < ti.syms.size(); i++) {
        const SymRec& s = ti.syms[i];
        if (!s.is_alias || s.alias_len == 0) continue;
        std::string nm = sym_name_of(ti, h_src, i);
        std::string tgt = str_from_off(s.alias_off, s.alias_len);
        if (s.linkage == LINK_GLOBAL) {
            out.append(s.is_weak ? "\t.weak " : "\t.globl ");
            out.append(nm); out.push_back('\n');
        }
        out.append("\t.set "); out.append(nm); out.append(", "); out.append(tgt); out.push_back('\n');
    }
    out.append("\t.section .note.GNU-stack,\"\",@progbits\n");
    return out;
}

namespace detail {

static inline bool make_private_temp_dir(
    const char* primary_base, const char* fallback_base, std::string& out_dir)
{
    auto try_base = [&](const char* base) -> bool {
        if (!base || !base[0]) return false;
        std::string tmpl(base);
        if (tmpl.back() != '/') tmpl.push_back('/');
        tmpl.append("gpucc_as_XXXXXX");
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!mkdtemp(buf.data())) return false;
        out_dir.assign(buf.data());
        return true;
    };
    return try_base(primary_base) || try_base(fallback_base);
}

struct TempObjDirGuard {
    std::string dir;
    std::string obj_path;

    ~TempObjDirGuard() {
        if (!obj_path.empty()) unlink(obj_path.c_str());
        if (!dir.empty()) rmdir(dir.c_str());
    }
};

static inline bool assemble_gas_to_obj_in_dir(
    const std::string& asm_src,
    uint32_t uid,
    std::vector<uint8_t>& out_obj,
    const char* primary_tmp_dir,
    const char* fallback_tmp_dir)
{
    bool keep_s = (getenv("GPUCC_KEEP_ASM") != nullptr);

    if (keep_s) {
        char spath[128];
        snprintf(spath, sizeof(spath), "/tmp/gpucc_as_%u_XXXXXX.s", uid);
        int sfd = mkstemps(spath, 2);
        if (sfd >= 0) {
            const char* sptr = asm_src.data();
            size_t srem = asm_src.size();
            while (srem > 0) {
                ssize_t nw = write(sfd, sptr, srem);
                if (nw < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (nw == 0) break;
                sptr += nw;
                srem -= (size_t)nw;
            }
            int close_rc = close(sfd);
            if (srem == 0 && close_rc == 0) {
                fprintf(stderr, "gpucc: kept assembly for uid=%u at %s\n", uid, spath);
            } else {
                unlink(spath);
                fprintf(stderr, "gpucc: warning: failed to save assembly for uid=%u at %s\n", uid, spath);
            }
        } else {
            fprintf(stderr, "gpucc: warning: failed to create kept assembly file for uid=%u\n", uid);
        }
    }

    TempObjDirGuard tmp;
    if (!make_private_temp_dir(primary_tmp_dir, fallback_tmp_dir, tmp.dir)) {
        return false;
    }
    tmp.obj_path = tmp.dir + "/out.o";

    int pfd[2];
    if (pipe2(pfd, O_CLOEXEC) != 0) return false;

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, pfd[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&fa, pfd[0]);
    posix_spawn_file_actions_addclose(&fa, pfd[1]);

    char* argv[] = {
        const_cast<char*>("as"),
        const_cast<char*>("--64"),
        const_cast<char*>("-o"),
        const_cast<char*>(tmp.obj_path.c_str()),
        const_cast<char*>("--"),
        nullptr
    };
    pid_t cpid = -1;
    int rc = posix_spawn(&cpid, "/usr/bin/as", &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(pfd[0]);

    if (rc != 0) {
        close(pfd[1]);
        return false;
    }

    // Stream `.s` directly to `as` stdin (avoids deadlock for any size!)
    const char* ptr = asm_src.data();
    size_t rem = asm_src.size();
    while (rem > 0) {
        ssize_t nw = write(pfd[1], ptr, rem);
        if (nw < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (nw == 0) break;
        ptr += nw; rem -= (size_t)nw;
    }
    close(pfd[1]);

    int status = 0;
    while (waitpid(cpid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "gpucc: /usr/bin/as failed (status=%d) on uid=%u (set GPUCC_KEEP_ASM=1 to inspect)\n",
                WEXITSTATUS(status), uid);
        return false;
    }

    int fd = open(tmp.obj_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return false;
    }
    out_obj.resize((size_t)(st.st_size > 0 ? st.st_size : 0));
    size_t got = 0;
    while (st.st_size > 0 && got < (size_t)st.st_size) {
        ssize_t nr = read(fd, out_obj.data() + got, (size_t)st.st_size - got);
        if (nr < 0) {
            if (errno == EINTR) continue;
            close(fd);
            out_obj.clear();
            return false;
        }
        if (nr == 0) break;
        got += (size_t)nr;
    }
    out_obj.resize(got);
    close(fd);
    return true;
}

} // namespace detail

// Fast posix_spawn + pipe stdin + private /dev/shm tmpfs driver (eliminates CUDA UVA fork() & predictable temp paths)
static inline bool assemble_gas_to_obj(const std::string& asm_src, uint32_t uid, std::vector<uint8_t>& out_obj) {
    return detail::assemble_gas_to_obj_in_dir(asm_src, uid, out_obj, "/dev/shm", "/tmp");
}

// ============================================================
// Mode 1B: Ultra-Fast In-Process x86-64 Mini-GAS Assembler + Per-Function Hybrid Split!
// Eliminates ~62-75% of /usr/bin/as spawns & ~86% of GAS text bytes on Linux 695!
// ============================================================
static inline bool can_assemble_mini_func_inproc(const MiniGasWavePack& pack, const MiniFuncDesc& fd) {
    const char* ap = pack.asms.data();
    const size_t asz = pack.asms.size();
    const IrOp* ops = pack.ops.data() + fd.op_off;
    for (uint32_t i = 0; i < fd.op_len; i++) {
        if (ops[i].op == IR_INLINE_ASM) {
            uint32_t aoff = (uint32_t)(ops[i].imm & 0xFFFFFFFFULL);
            uint32_t alen = (uint32_t)(ops[i].imm >> 32);
            if ((size_t)aoff + alen > asz) return false;
            if (!host_mini_asm::match_or_emit_inline_asm(
                    std::string_view(ap + aoff, alen), false, 0, nullptr, nullptr)) {
                return false;
            }
        }
    }
    return true;
}

static inline bool assemble_mini_funcs_inproc(
    const MiniGasWavePack& pack,
    const MiniTuSlice& sl,
    const std::vector<uint32_t>& func_idxs,
    const std::vector<uint32_t>& alias_idxs,
    std::vector<uint8_t>& out_obj)
{
    using namespace host_mini_asm;
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    const char* sp = pack.strs.data();
    const size_t ssz = pack.strs.size();
    const char* ap = pack.asms.data();
    const size_t asz = pack.asms.size();

    MiniElfBuilder elf;
    auto sv_from_packed = [&](uint64_t packed) -> std::string_view {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= ssz) return std::string_view(sp + off, len);
        return "__gpucc_unk";
    };

    std::vector<uint32_t> ir_pos;
    for (uint32_t fi : func_idxs) {
        const MiniFuncDesc& fd = pack.funcs[sl.func_off + fi];
        std::string_view sec_nm = (fd.sec_len > 0 && (size_t)fd.sec_off + fd.sec_len <= ssz)
                                      ? std::string_view(sp + fd.sec_off, fd.sec_len)
                                      : std::string_view(".text");
        uint32_t sec_idx = elf.get_or_add_sec(
            sec_nm, host_elf::M_SHF_ALLOC | host_elf::M_SHF_EXECINSTR, 16);
        MiniElfSec& sec = elf.secs[sec_idx];
        MiniElfBuilder::pad_vec(sec.data, 16, 0x90);
        uint32_t fn_start = (uint32_t)sec.data.size();

        HostX64Enc enc{sec.data, sec.relocs};
        const IrOp* ops = pack.ops.data() + fd.op_off;
        uint32_t n = fd.op_len;
        ir_pos.resize(n);
        MiniFuncAsmCtx fctx;

        for (uint32_t i = 0; i < n; i++) {
            ir_pos[i] = enc.pos();
            const IrOp& o = ops[i];
            int32_t d32 = (int32_t)(int64_t)o.imm;
            switch (o.op) {
                case IR_NOP: case IR_ASM_BARRIER: break;
                case IR_CLABEL: {
                    std::string lbl;
                    lbl.reserve(40);
                    lbl.append(".Lclbl_", 7);
                    app_u64(lbl, fd.sym_id);
                    if (o.aux > 0) { lbl.append("_i", 2); app_u64(lbl, o.aux); }
                    lbl.push_back('_');
                    std::string_view cname = sv_from_packed(o.imm);
                    lbl.append(cname.data(), cname.size());
                    fctx.define_clabel(lbl, sec_idx, enc.pos());
                    break;
                }
                case IR_RAW_BYTES:
                    for (uint8_t k = 0; k < o.r1; k++) enc.emit8((uint8_t)(o.imm >> (k * 8)));
                    break;
                case IR_UD2: enc.ud2(); break;
                case IR_RET: enc.ret(); break;
                case IR_LEAVE:
                    if (fd.used_callee_mask) {
                        int slot = 0;
                        for (int r = 0; r < 5; r++) {
                            if (fd.used_callee_mask & (1u << r)) {
                                enc.mov_rm64(CALLEE_REGS[r], RBP, fd.callee_save_base - slot * 8);
                                slot++;
                            }
                        }
                    }
                    enc.leave();
                    break;
                case IR_PROLOGUE_SUB_RSP:
                    if (o.imm != 0) {
                        enc.rex(true, 0, 0, RSP); enc.emit8(0x81); enc.modrm(3, 5, RSP); enc.emit32((uint32_t)o.imm);
                    }
                    if (fd.used_callee_mask) {
                        int slot = 0;
                        for (int r = 0; r < 5; r++) {
                            if (fd.used_callee_mask & (1u << r)) {
                                enc.mov_mr64(RBP, fd.callee_save_base - slot * 8, CALLEE_REGS[r]);
                                slot++;
                            }
                        }
                    }
                    break;
                case IR_PUSH: enc.push(o.r1); break;
                case IR_POP:  enc.pop(o.r1); break;
                case IR_MOV_RR64: enc.mov_rr64(o.r1, o.r2); break;
                case IR_MOV_RR32: enc.mov_rr32(o.r1, o.r2); break;
                case IR_MOV_RI64: enc.mov_ri64(o.r1, o.imm); break;
                case IR_MOV_RI32: enc.mov_ri32(o.r1, (uint32_t)o.imm); break;
                case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_rm64(o.r1, o.r2, d32); break; }
                case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_rm32(o.r1, o.r2, d32); break; }
                case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsxd_rm(o.r1, o.r2, d32); break; }
                case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsx_rm8(o.r1, o.r2, d32); break; }
                case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movzx_rm8(o.r1, o.r2, d32); break; }
                case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsx_rm16(o.r1, o.r2, d32); break; }
                case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movzx_rm16(o.r1, o.r2, d32); break; }
                case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr64(o.r1, d32, o.r2); break; }
                case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr32(o.r1, d32, o.r2); break; }
                case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr16(o.r1, d32, o.r2); break; }
                case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr8(o.r1, d32, o.r2); break; }
                case IR_MOVSX_RR8:  enc.movsx_rr8(o.r1, o.r2); break;
                case IR_MOVZX_RR8:  enc.movzx_rr8(o.r1, o.r2); break;
                case IR_MOVSX_RR16: enc.movsx_rr16(o.r1, o.r2); break;
                case IR_MOVZX_RR16: enc.movzx_rr16(o.r1, o.r2); break;
                case IR_MOVSXD_RR:  enc.movsxd_rr(o.r1, o.r2); break;
                case IR_LEA:        enc.lea(o.r1, o.r2, d32); break;
                case IR_LEA_RIP_RELOC: {
                    int64_t add = (int32_t)o.aux;
                    int32_t sid = -1;
                    if (o.r2 == REL_SYM) {
                        sid = elf.intern_sym(sv_from_packed(o.imm));
                    } else if (o.r2 == REL_RODATA) {
                        sid = elf.intern_sym("__gpucc_rodata"); add += (int64_t)(uint32_t)o.imm;
                    } else if (o.r2 == REL_DATA) {
                        sid = elf.intern_sym("__gpucc_data"); add += (int64_t)(uint32_t)o.imm;
                    } else if (o.r2 == REL_BSS) {
                        sid = elf.intern_sym("__gpucc_bss"); add += (int64_t)(uint32_t)o.imm;
                    }
                    if (sid >= 0) enc.lea_rip_reloc(o.r1, sid, add);
                    else { enc.rex(true, o.r1, 0, 0); enc.emit8(0x8D); enc.modrm(0, o.r1, 5); enc.emit32(0); }
                    break;
                }
                case IR_MOV_RIP_GOT: {
                    int32_t sid = elf.intern_sym(sv_from_packed(o.imm));
                    if (sl.compile_flags & CF_KERNEL_MODEL) enc.mov_sym_32s(o.r1, sid);
                    else enc.mov_rip_got(o.r1, sid);
                    break;
                }
                case IR_MOV_SYM_32S: {
                    int32_t sid = elf.intern_sym(sv_from_packed(o.imm));
                    enc.mov_sym_32s(o.r1, sid);
                    break;
                }
                case IR_ADD_RR64:  enc.alu_rr64(0x01, o.r1, o.r2); break;
                case IR_SUB_RR64:  enc.alu_rr64(0x29, o.r1, o.r2); break;
                case IR_AND_RR64:  enc.alu_rr64(0x21, o.r1, o.r2); break;
                case IR_OR_RR64:   enc.alu_rr64(0x09, o.r1, o.r2); break;
                case IR_XOR_RR64:  enc.alu_rr64(0x31, o.r1, o.r2); break;
                case IR_CMP_RR64:  enc.alu_rr64(0x39, o.r1, o.r2); break;
                case IR_TEST_RR64: enc.alu_rr64(0x85, o.r1, o.r2); break;
                case IR_ADD_RR32:  enc.alu_rr32(0x01, o.r1, o.r2); break;
                case IR_SUB_RR32:  enc.alu_rr32(0x29, o.r1, o.r2); break;
                case IR_AND_RR32:  enc.alu_rr32(0x21, o.r1, o.r2); break;
                case IR_OR_RR32:   enc.alu_rr32(0x09, o.r1, o.r2); break;
                case IR_XOR_RR32:  enc.alu_rr32(0x31, o.r1, o.r2); break;
                case IR_CMP_RR32:  enc.alu_rr32(0x39, o.r1, o.r2); break;
                case IR_TEST_RR32: enc.alu_rr32(0x85, o.r1, o.r2); break;
                case IR_ADD_RI64:  enc.alu_ri64(0, o.r1, d32); break;
                case IR_OR_RI64:   enc.alu_ri64(1, o.r1, d32); break;
                case IR_AND_RI64:  enc.alu_ri64(4, o.r1, d32); break;
                case IR_SUB_RI64:  enc.alu_ri64(5, o.r1, d32); break;
                case IR_XOR_RI64:  enc.alu_ri64(6, o.r1, d32); break;
                case IR_CMP_RI64:  enc.alu_ri64(7, o.r1, d32); break;
                case IR_ADD_RI32:  enc.alu_ri32(0, o.r1, d32); break;
                case IR_OR_RI32:   enc.alu_ri32(1, o.r1, d32); break;
                case IR_AND_RI32:  enc.alu_ri32(4, o.r1, d32); break;
                case IR_SUB_RI32:  enc.alu_ri32(5, o.r1, d32); break;
                case IR_XOR_RI32:  enc.alu_ri32(6, o.r1, d32); break;
                case IR_CMP_RI32:  enc.alu_ri32(7, o.r1, d32); break;
                case IR_IMUL_RR64: enc.imul_rr64(o.r1, o.r2); break;
                case IR_IMUL_RR32: enc.imul_rr32(o.r1, o.r2); break;
                case IR_IMUL_RRI64:enc.imul_rri64(o.r1, o.r2, d32); break;
                case IR_CQO: enc.cqo(); break;
                case IR_CDQ: enc.cdq(); break;
                case IR_IDIV64: enc.u1_64(7, o.r1); break;
                case IR_DIV64:  enc.u1_64(6, o.r1); break;
                case IR_MUL64:  enc.u1_64(4, o.r1); break;
                case IR_IDIV32: enc.u1_32(7, o.r1); break;
                case IR_DIV32:  enc.u1_32(6, o.r1); break;
                case IR_NEG64:  enc.u1_64(3, o.r1); break;
                case IR_NOT64:  enc.u1_64(2, o.r1); break;
                case IR_NEG32:  enc.u1_32(3, o.r1); break;
                case IR_NOT32:  enc.u1_32(2, o.r1); break;
                case IR_SHL_CL64: enc.shift_cl64(4, o.r1); break;
                case IR_SHR_CL64: enc.shift_cl64(5, o.r1); break;
                case IR_SAR_CL64: enc.shift_cl64(7, o.r1); break;
                case IR_SHL_CL32: enc.shift_cl32(4, o.r1); break;
                case IR_SHR_CL32: enc.shift_cl32(5, o.r1); break;
                case IR_SAR_CL32: enc.shift_cl32(7, o.r1); break;
                case IR_SHL_I64:  enc.shift_i64(4, o.r1, o.r2); break;
                case IR_SHR_I64:  enc.shift_i64(5, o.r1, o.r2); break;
                case IR_SAR_I64:  enc.shift_i64(7, o.r1, o.r2); break;
                case IR_SETCC:    enc.setcc(o.r1, o.r2); break;
                case IR_JMP:      enc.jmp_rel32(); break;
                case IR_JCC:      enc.jcc_rel32(o.r1); break;
                case IR_CALL_SYM: enc.call_sym(elf.intern_sym(sv_from_packed(o.imm))); break;
                case IR_CALL_R64: enc.call_r64(o.r1); break;
                case IR_REP_MOVSB: enc.rep_movsb(); break;
                case IR_REP_STOSB: enc.rep_stosb(); break;
                case IR_BSWAP32:  enc.bswap32(o.r1); break;
                case IR_BSWAP64:  enc.bswap64(o.r1); break;
                case IR_BSR32:    enc.bsr32(o.r1, o.r2); break;
                case IR_BSR64:    enc.bsr64(o.r1, o.r2); break;
                case IR_BSF32:    enc.bsf32(o.r1, o.r2); break;
                case IR_BSF64:    enc.bsf64(o.r1, o.r2); break;
                case IR_POPCNT32: enc.popcnt32(o.r1, o.r2); break;
                case IR_POPCNT64: enc.popcnt64(o.r1, o.r2); break;
                case IR_MOVSD_RR: enc.sse_rr(0xF2, 0x10, o.r1, o.r2); break;
                case IR_MOVSS_RR: enc.sse_rr(0xF3, 0x10, o.r1, o.r2); break;
                case IR_MOVSD_XM: enc.sse_xm(0xF2, o.r1, o.r2, d32); break;
                case IR_MOVSD_MX: enc.sse_mx(0xF2, o.r1, d32, o.r2); break;
                case IR_MOVSS_XM: enc.sse_xm(0xF3, o.r1, o.r2, d32); break;
                case IR_MOVSS_MX: enc.sse_mx(0xF3, o.r1, d32, o.r2); break;
                case IR_MOVQ_XR:  enc.movq_xr(o.r1, o.r2); break;
                case IR_MOVQ_RX:  enc.movq_rx(o.r1, o.r2); break;
                case IR_MOVD_XR:  enc.movd_xr(o.r1, o.r2); break;
                case IR_MOVD_RX:  enc.movd_rx(o.r1, o.r2); break;
                case IR_ADDSD:    enc.sse_rr(0xF2, 0x58, o.r1, o.r2); break;
                case IR_SUBSD:    enc.sse_rr(0xF2, 0x5C, o.r1, o.r2); break;
                case IR_MULSD:    enc.sse_rr(0xF2, 0x59, o.r1, o.r2); break;
                case IR_DIVSD:    enc.sse_rr(0xF2, 0x5E, o.r1, o.r2); break;
                case IR_ADDSS:    enc.sse_rr(0xF3, 0x58, o.r1, o.r2); break;
                case IR_SUBSS:    enc.sse_rr(0xF3, 0x5C, o.r1, o.r2); break;
                case IR_MULSS:    enc.sse_rr(0xF3, 0x59, o.r1, o.r2); break;
                case IR_DIVSS:    enc.sse_rr(0xF3, 0x5E, o.r1, o.r2); break;
                case IR_UCOMISD:  enc.sse_rr(0x66, 0x2E, o.r1, o.r2); break;
                case IR_UCOMISS:  enc.sse_rr(0x00, 0x2E, o.r1, o.r2); break;
                case IR_PXOR_XX:  enc.sse_rr(0x66, 0xEF, o.r1, o.r2); break;
                case IR_CVTSS2SD: enc.sse_rr(0xF3, 0x5A, o.r1, o.r2); break;
                case IR_CVTSD2SS: enc.sse_rr(0xF2, 0x5A, o.r1, o.r2); break;
                case IR_CVTSI2SD64:  enc.cvtsi2sd64(o.r1, o.r2); break;
                case IR_CVTSI2SS64:  enc.cvtsi2ss64(o.r1, o.r2); break;
                case IR_CVTTSD2SI64: enc.cvttsd2si64(o.r1, o.r2); break;
                case IR_CVTTSS2SI64: enc.cvttss2si64(o.r1, o.r2); break;
                case IR_INLINE_ASM: {
                    uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                    uint32_t alen = (uint32_t)(o.imm >> 32);
                    if ((size_t)aoff + alen > asz) return false;
                    if (!match_or_emit_inline_asm(std::string_view(ap + aoff, alen), true, sec_idx, &enc, &elf, &fctx)) {
                        return false;
                    }
                    break;
                }
                default: break;
            }
        }
        uint32_t fn_end = enc.pos();
        // Pass 2: Patch all JMP / JCC displacements & inline-asm C-label fixups
        for (uint32_t i = 0; i < n; i++) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t tgt_ir = (uint32_t)ops[i].imm;
                uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : fn_end;
                uint32_t disp_at = ir_pos[i] + ((op == IR_JMP) ? 1u : 2u);
                enc.patch_branch(disp_at, tgt_byte);
            }
        }
        if (!fctx.resolve_all(elf)) return false;
        std::string_view fnm = ((size_t)fd.name_off + fd.name_len <= ssz)
                                   ? std::string_view(sp + fd.name_off, fd.name_len)
                                   : std::string_view("__gpucc_fn");
        elf.define_func_sym(fnm, fd.linkage, fd.is_weak, sec_idx, fn_start, fn_end - fn_start);
    }

    for (uint32_t ai : alias_idxs) {
        const MiniAliasDesc& ad = pack.aliases[sl.alias_off + ai];
        if ((size_t)ad.name_off + ad.name_len > ssz || (size_t)ad.tgt_off + ad.tgt_len > ssz) continue;
        elf.define_alias(std::string_view(sp + ad.name_off, ad.name_len),
                         std::string_view(sp + ad.tgt_off, ad.tgt_len),
                         ad.linkage, ad.is_weak);
    }

    elf.emit_elf(out_obj);
    return true;
}

static inline std::string serialize_mini_subset_to_gas(
    const MiniGasWavePack& pack,
    const MiniTuSlice& sl,
    const std::vector<uint32_t>& func_idxs,
    const std::vector<uint32_t>& alias_idxs,
    bool include_top_asm)
{
    std::string out;
    out.reserve(func_idxs.size() * 1024 + 512);
    const char* sp = pack.strs.data();
    const size_t ssz = pack.strs.size();
    const char* ap = pack.asms.data();
    const size_t asz = pack.asms.size();

    auto app_packed_str = [&](std::string& dst, uint64_t packed) {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= ssz) dst.append(sp + off, len);
        else dst.append("__gpucc_unk");
    };
    auto app_mini_reloc = [&](std::string& dst, const IrOp& o) {
        int64_t add = (int32_t)o.aux;
        if (o.r2 == REL_SYM) {
            app_packed_str(dst, o.imm);
        } else if (o.r2 == REL_RODATA) {
            dst.append("__gpucc_rodata"); add += (int64_t)(uint32_t)o.imm;
        } else if (o.r2 == REL_DATA) {
            dst.append("__gpucc_data"); add += (int64_t)(uint32_t)o.imm;
        } else if (o.r2 == REL_BSS) {
            dst.append("__gpucc_bss"); add += (int64_t)(uint32_t)o.imm;
        } else {
            dst.push_back('0');
        }
        if (add > 0) { dst.push_back('+'); app_i64(dst, add); }
        else if (add < 0) { app_i64(dst, add); }
    };
    auto app_packed_asm = [&](std::string& dst, uint64_t packed) {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= asz) dst.append(ap + off, len);
    };

    if (include_top_asm && sl.top_asm_len > 0 && (size_t)sl.top_asm_off + sl.top_asm_len <= asz) {
        out.append(ap + sl.top_asm_off, sl.top_asm_len);
        out.push_back('\n');
    }

    for (uint32_t fi : func_idxs) {
        const MiniFuncDesc& fd = pack.funcs[sl.func_off + fi];
        if (fd.sec_len > 0 && (size_t)fd.sec_off + fd.sec_len <= ssz) {
            out.append("\t.section ", 10);
            out.append(sp + fd.sec_off, fd.sec_len);
            out.append(",\"ax\",@progbits\n", 16);
        } else {
            out.append("\t.section .text,\"ax\",@progbits\n", 31);
        }
        out.append("\t.p2align 4\n", 12);
        const char* fnm = ((size_t)fd.name_off + fd.name_len <= ssz) ? (sp + fd.name_off) : "__gpucc_fn";
        uint32_t flen = ((size_t)fd.name_off + fd.name_len <= ssz) ? fd.name_len : 10;
        if (fd.linkage == LINK_GLOBAL) {
            out.append(fd.is_weak ? "\t.weak " : "\t.globl ");
            out.append(fnm, flen); out.push_back('\n');
        }
        out.append("\t.type ", 7); out.append(fnm, flen); out.append(", @function\n", 12);
        out.append(fnm, flen); out.append(":\n", 2);

        emit_ir_func_body(
            out, fd.sym_id, sl.compile_flags, fd.used_callee_mask, fd.callee_save_base,
            pack.ops.data() + fd.op_off, fd.op_len,
            app_packed_str, app_mini_reloc, app_packed_str, app_packed_asm);

        out.append(".Lir_", 5); app_u64(out, fd.sym_id); out.append("_end:\n\t.size ", 13);
        out.append(fnm, flen); out.append(", .-", 4); out.append(fnm, flen); out.push_back('\n');
    }

    for (uint32_t ai : alias_idxs) {
        const MiniAliasDesc& ad = pack.aliases[sl.alias_off + ai];
        if ((size_t)ad.name_off + ad.name_len > ssz || (size_t)ad.tgt_off + ad.tgt_len > ssz) continue;
        if (ad.linkage == LINK_GLOBAL) {
            out.append(ad.is_weak ? "\t.weak " : "\t.globl ");
            out.append(sp + ad.name_off, ad.name_len); out.push_back('\n');
        }
        out.append("\t.set ", 6); out.append(sp + ad.name_off, ad.name_len);
        out.append(", ", 2); out.append(sp + ad.tgt_off, ad.tgt_len); out.push_back('\n');
    }
    out.append("\t.section .note.GNU-stack,\"\",@progbits\n");
    return out;
}

inline void attach_finalizer(CompiledObjResult& out, uint32_t num_tus, bool used_pinned,
                             MiniGasWavePack&& mini_pack, std::vector<TuAsmInput>&& full_asm_inputs,
                             std::shared_ptr<std::vector<char>>&& lazy_pch_src) {
    if (!mini_pack.tus.empty() || !full_asm_inputs.empty()) {
        struct WaveFinalizeState {
            uint32_t num_tus;
            const uint8_t* pinned_ptr = nullptr;
            std::vector<uint8_t> owned_elf_buf;
            std::vector<uint32_t> tu_off;
            std::vector<uint32_t> tu_size;
            std::vector<uint8_t> tu_mode; // 0=pure GPU, 1=mini-GAS+merge, 2=full GAS
            host_asm::MiniGasWavePack mini_pack;
            std::vector<host_asm::TuAsmInput> full_inputs;
            std::shared_ptr<std::vector<char>> lazy_pch_src;
        };
        auto st = std::make_shared<WaveFinalizeState>();
        st->num_tus = num_tus;
        if (used_pinned) st->pinned_ptr = out.pinned_buf;
        else st->owned_elf_buf = std::move(out.elf_buf);
        st->tu_off  = out.tu_off;
        st->tu_size = out.tu_size;
        st->tu_mode.assign(num_tus, 0);
        for (const auto& sl : mini_pack.tus) st->tu_mode[sl.tu_id] = 1;
        for (const auto& fi : full_asm_inputs) st->tu_mode[fi.tu_id] = 2;
        st->mini_pack    = std::move(mini_pack);
        st->full_inputs  = std::move(full_asm_inputs);
        st->lazy_pch_src = std::move(lazy_pch_src);

        out.async_finalize_and_write = [st](const OutputSink& sink, bool append_archive) -> bool {
            const uint8_t* base_elf = st->pinned_ptr ? st->pinned_ptr : st->owned_elf_buf.data();
            const bool to_archive = !sink.archive_path.empty();
            const bool allow_inproc = (getenv("GPUCC_NO_INPROC_ASM") == nullptr);

            std::vector<std::vector<uint8_t>> arch_owned;
            std::vector<const uint8_t*> arch_ptrs;
            std::vector<size_t> arch_sizes;
            if (to_archive) {
                arch_owned.resize(st->num_tus);
                arch_ptrs.resize(st->num_tus, nullptr);
                arch_sizes.resize(st->num_tus, 0);
            }

            const bool fast_notrunc = (sink.precreated && sink.dir_fd >= 0);
            auto emit_tu_bytes = [&](uint32_t t, const uint8_t* data, size_t sz, std::vector<uint8_t>* owned_move = nullptr) -> bool {
                if (to_archive) {
                    if (owned_move) {
                        arch_owned[t] = std::move(*owned_move);
                        arch_ptrs[t] = arch_owned[t].data();
                        arch_sizes[t] = arch_owned[t].size();
                    } else {
                        arch_ptrs[t] = data;
                        arch_sizes[t] = sz;
                    }
                    return true;
                }
                int fd = -1;
                if (fast_notrunc && t < sink.rel_names.size()) {
                    fd = ::openat(sink.dir_fd, sink.rel_names[t].c_str(), O_WRONLY, 0644);
                }
                if (fd < 0) {
                    fd = (sink.dir_fd >= 0 && t < sink.rel_names.size())
                             ? ::openat(sink.dir_fd, sink.rel_names[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                             : ::open(sink.paths[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                }
                if (fd < 0) return false;
                size_t done = 0;
                while (done < sz) {
                    ssize_t w = ::write(fd, data + done, sz - done);
                    if (w < 0 && errno == EINTR) continue;
                    if (w <= 0) { ::close(fd); return false; }
                    done += (size_t)w;
                }
                return ::close(fd) == 0;
            };

            // Fast LPT sort of Mini-GAS TUs (top_asm TUs FIRST, then heaviest func_cnt FIRST — ZERO pre-pass double-parsing!)
            const bool do_trace = (getenv("GPUCC_TRACE") != nullptr);
            auto tg_t0 = std::chrono::high_resolution_clock::now();
            size_t n_mini = st->mini_pack.tus.size();
            size_t n_full = st->full_inputs.size();
            std::vector<size_t> mini_order(n_mini);
            for (size_t i = 0; i < n_mini; i++) mini_order[i] = i;
            std::sort(mini_order.begin(), mini_order.end(), [&](size_t a, size_t b) {
                const auto& sa = st->mini_pack.tus[a];
                const auto& sb = st->mini_pack.tus[b];
                uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
                uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
                return wa > wb;
            });

            std::vector<uint32_t> pure_tus;
            pure_tus.reserve(st->num_tus);
            for (uint32_t t = 0; t < st->num_tus; t++) {
                if (st->tu_mode[t] == 0) pure_tus.push_back(t);
            }
            size_t n_pure = pure_tus.size();
            size_t total_jobs = n_full + n_mini + n_pure;
            auto tg_t1 = std::chrono::high_resolution_clock::now();

            std::atomic<bool> ok{true};
            std::atomic<size_t> stat_zero_as{0}, stat_hybrid{0}, stat_tot_fns{0}, stat_as_fns{0};
            std::atomic<uint64_t> max_as_us{0}, max_inp_us{0};
            if (total_jobs > 0) {
                std::atomic<size_t> next_idx{0};
                auto& pool = global_vfs_pool();
                size_t max_thr = pool.num_workers();
                if (!to_archive && !fast_notrunc && total_jobs >= 64) {
                    size_t cap = std::thread::hardware_concurrency();
                    if (cap > 6) cap = 6;
                    if (cap < 2) cap = 2;
                    if (max_thr > cap) max_thr = cap;
                }
                size_t nthr = total_jobs < max_thr ? total_jobs : max_thr;
                if (nthr < 1) nthr = 1;
                const char* sp = st->mini_pack.strs.data();
                const size_t ssz = st->mini_pack.strs.size();
                pool.run_workers(nthr, [&](size_t) {
                        std::vector<uint8_t> inproc_obj, gas_obj, tmp_obj, merged_obj;
                        std::vector<uint32_t> all_fns, inproc_fns, gas_fns, inproc_aliases, gas_aliases;
                        while (true) {
                            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= total_jobs) break;
                            if (idx < n_full) {
                                const auto& fi = st->full_inputs[idx];
                                std::string gas = host_asm::serialize_tu_to_gas(fi, fi.src_slice.data());
                                gas_obj.clear();
                                if (!host_asm::assemble_gas_to_obj(gas, fi.tu_id, gas_obj)) { ok = false; continue; }
                                if (!emit_tu_bytes(fi.tu_id, gas_obj.data(), gas_obj.size(), &gas_obj)) ok = false;
                            } else if (idx < n_full + n_mini) {
                                auto tj0 = do_trace ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
                                const auto& sl = st->mini_pack.tus[mini_order[idx - n_full]];
                                if (do_trace) stat_tot_fns.fetch_add(sl.func_cnt, std::memory_order_relaxed);

                                bool need_inproc = false;
                                bool need_gas = (sl.top_asm_len > 0);
                                inproc_fns.clear();
                                gas_fns.clear();
                                inproc_aliases.clear();
                                gas_aliases.clear();

                                // Fast 1-pass optimistic in-process assembly (succeeds on 99.1% of TUs with ZERO double-parsing!)
                                if (allow_inproc && sl.func_cnt > 0) {
                                    all_fns.resize(sl.func_cnt);
                                    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) all_fns[fi] = fi;
                                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) inproc_aliases.push_back(ai);
                                    inproc_obj.clear();
                                    if (host_asm::assemble_mini_funcs_inproc(
                                            st->mini_pack, sl, all_fns, inproc_aliases, inproc_obj)) {
                                        need_inproc = true;
                                        if (do_trace) {
                                            if (!need_gas) stat_zero_as.fetch_add(1, std::memory_order_relaxed);
                                            else stat_hybrid.fetch_add(1, std::memory_order_relaxed);
                                        }
                                    } else {
                                        // Rare fallback (<1% of TUs): split into inproc_fns vs gas_fns!
                                        inproc_aliases.clear();
                                        for (uint32_t fi = 0; fi < sl.func_cnt; fi++) {
                                            const auto& fd = st->mini_pack.funcs[sl.func_off + fi];
                                            if (host_asm::can_assemble_mini_func_inproc(st->mini_pack, fd))
                                                inproc_fns.push_back(fi);
                                            else
                                                gas_fns.push_back(fi);
                                        }
                                        need_inproc = !inproc_fns.empty();
                                        need_gas = (!gas_fns.empty() || sl.top_asm_len > 0);
                                        if (do_trace) {
                                            stat_as_fns.fetch_add(gas_fns.size(), std::memory_order_relaxed);
                                            if (need_inproc && need_gas) stat_hybrid.fetch_add(1, std::memory_order_relaxed);
                                        }
                                        if (sl.alias_cnt > 0) {
                                            if (!need_inproc) {
                                                for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                            } else {
                                                std::unordered_set<std::string_view> inp_names;
                                                for (uint32_t fi : inproc_fns) {
                                                    const auto& fd = st->mini_pack.funcs[sl.func_off + fi];
                                                    if ((size_t)fd.name_off + fd.name_len <= ssz)
                                                        inp_names.emplace(sp + fd.name_off, fd.name_len);
                                                }
                                                for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) {
                                                    const auto& ad = st->mini_pack.aliases[sl.alias_off + ai];
                                                    std::string_view tgt = ((size_t)ad.tgt_off + ad.tgt_len <= ssz)
                                                                               ? std::string_view(sp + ad.tgt_off, ad.tgt_len)
                                                                               : std::string_view();
                                                    if (inp_names.count(tgt)) inproc_aliases.push_back(ai);
                                                    else gas_aliases.push_back(ai);
                                                }
                                            }
                                        }
                                        if (need_inproc) {
                                            inproc_obj.clear();
                                            if (!host_asm::assemble_mini_funcs_inproc(
                                                    st->mini_pack, sl, inproc_fns, inproc_aliases, inproc_obj)) {
                                                need_inproc = false;
                                                need_gas = true;
                                                gas_fns.clear();
                                                for (uint32_t fi = 0; fi < sl.func_cnt; fi++) gas_fns.push_back(fi);
                                                gas_aliases.clear();
                                                for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                            }
                                        }
                                    }
                                } else {
                                    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) gas_fns.push_back(fi);
                                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                    need_gas = (!gas_fns.empty() || sl.top_asm_len > 0);
                                    if (do_trace) stat_as_fns.fetch_add(gas_fns.size(), std::memory_order_relaxed);
                                }

                                if (need_gas) {
                                    std::string gas = host_asm::serialize_mini_subset_to_gas(
                                        st->mini_pack, sl, gas_fns, gas_aliases, sl.top_asm_len > 0);
                                    gas_obj.clear();
                                    if (!host_asm::assemble_gas_to_obj(gas, sl.tu_id, gas_obj)) { ok = false; continue; }
                                }

                                merged_obj.clear();
                                const uint8_t* cur_a = base_elf + st->tu_off[sl.tu_id];
                                size_t cur_a_sz = st->tu_size[sl.tu_id];
                                if (need_inproc && need_gas) {
                                    tmp_obj.clear();
                                    if (!host_elf::merge_elf64_objs(cur_a, cur_a_sz, inproc_obj.data(), inproc_obj.size(), tmp_obj) ||
                                        !host_elf::merge_elf64_objs(tmp_obj.data(), tmp_obj.size(), gas_obj.data(), gas_obj.size(), merged_obj)) {
                                        fprintf(stderr, "gpucc: ELF64 hybrid merge failed on tu=%u\n", sl.tu_id);
                                        ok = false; continue;
                                    }
                                } else if (need_inproc) {
                                    if (!host_elf::merge_elf64_objs(cur_a, cur_a_sz, inproc_obj.data(), inproc_obj.size(), merged_obj)) {
                                        fprintf(stderr, "gpucc: ELF64 inproc merge failed on tu=%u\n", sl.tu_id);
                                        ok = false; continue;
                                    }
                                } else {
                                    if (!host_elf::merge_elf64_objs(cur_a, cur_a_sz, gas_obj.data(), gas_obj.size(), merged_obj)) {
                                        fprintf(stderr, "gpucc: ELF64 gas merge failed on tu=%u\n", sl.tu_id);
                                        ok = false; continue;
                                    }
                                }
                                gas_obj.clear();
                                if (!emit_tu_bytes(sl.tu_id, merged_obj.data(), merged_obj.size(), &merged_obj)) ok = false;
                                if (do_trace) {
                                    uint64_t us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                                                      std::chrono::high_resolution_clock::now() - tj0).count();
                                    auto& tgt = need_gas ? max_as_us : max_inp_us;
                                    uint64_t prev = tgt.load(std::memory_order_relaxed);
                                    while (us > prev && !tgt.compare_exchange_weak(prev, us, std::memory_order_relaxed)) {}
                                }
                            } else {
                                uint32_t t = pure_tus[idx - n_full - n_mini];
                                if (!emit_tu_bytes(t, base_elf + st->tu_off[t], st->tu_size[t])) ok = false;
                            }
                        }
                });
            }
            if (!ok.load()) return false;
            auto tg_t2 = std::chrono::high_resolution_clock::now();
            bool ret = true;
            if (to_archive) {
                ret = write_gnu_ar_archive(sink.archive_path, sink.rel_names, arch_ptrs, arch_sizes, append_archive);
            }
            if (do_trace) {
                auto tg_t3 = std::chrono::high_resolution_clock::now();
                double cls_ms = std::chrono::duration<double, std::milli>(tg_t1 - tg_t0).count();
                double wrk_ms = std::chrono::duration<double, std::milli>(tg_t2 - tg_t1).count();
                double ar_ms  = std::chrono::duration<double, std::milli>(tg_t3 - tg_t2).count();
                fprintf(stderr, "[TRACE-GAS] wave tus=%u pure=%zu mini=%zu(zero_as=%zu, hybrid=%zu, as_funcs=%zu/%zu) full=%zu\n",
                        st->num_tus, n_pure, n_mini, stat_zero_as.load(), stat_hybrid.load(),
                        stat_as_fns.load(), stat_tot_fns.load(), n_full);
                fprintf(stderr, "[TRACE-GAS-TIME] cls=%.2fms workers=%.2fms(max_as=%.2fms, max_inp=%.2fms) ar=%.2fms\n",
                        cls_ms, wrk_ms, max_as_us.load() / 1000.0, max_inp_us.load() / 1000.0, ar_ms);
                fflush(stderr);
            }
            return ret;
        };
    }
}

} // namespace host_asm
