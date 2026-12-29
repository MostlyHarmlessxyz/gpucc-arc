#pragma once
#include "common.cuh"
#include "gpu_types.cuh"
#include "gpu_x86_enc.cuh"

// ============================================================
// Architecture D: Compact Typed Micro-Op IR (16 bytes/op)
// + GPU Peephole Optimizer, Compare-Branch Fusion, & Callee-Saved RegAlloc
// + Parallel x86-64 Lowering Kernel
// ============================================================

enum IrOpcode : uint8_t {
    IR_NOP = 0,
    IR_UD2,
    IR_RET,
    IR_LEAVE,
    IR_PUSH,
    IR_POP,
    IR_MOV_RR64,
    IR_MOV_RR32,
    IR_MOV_RI64,
    IR_MOV_RI32,
    IR_MOV_RM64,
    IR_MOV_RM32,
    IR_MOVSXD_RM,
    IR_MOVSX_RM8,
    IR_MOVZX_RM8,
    IR_MOVSX_RM16,
    IR_MOVZX_RM16,
    IR_MOV_MR64,
    IR_MOV_MR32,
    IR_MOV_MR16,
    IR_MOV_MR8,
    IR_MOVSX_RR8,
    IR_MOVZX_RR8,
    IR_MOVSX_RR16,
    IR_MOVZX_RR16,
    IR_MOVSXD_RR,
    IR_LEA,
    IR_LEA_RIP_RELOC,
    IR_MOV_RIP_GOT,
    IR_MOV_SYM_32S,
    IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_XOR_RR64, IR_CMP_RR64, IR_TEST_RR64,
    IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_XOR_RR32, IR_CMP_RR32, IR_TEST_RR32,
    IR_ADD_RI64, IR_OR_RI64,  IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64, IR_CMP_RI64,
    IR_ADD_RI32, IR_OR_RI32,  IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32, IR_CMP_RI32,
    IR_IMUL_RR64, IR_IMUL_RR32, IR_IMUL_RRI64,
    IR_CQO, IR_CDQ, IR_IDIV64, IR_DIV64, IR_MUL64, IR_IDIV32, IR_DIV32,
    IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32,
    IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64,
    IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
    IR_SHL_I64,  IR_SHR_I64,  IR_SAR_I64,
    IR_SETCC,
    IR_JMP,          // target_ir_idx in imm
    IR_JCC,          // r1 = cc, target_ir_idx in imm
    IR_CALL_SYM,     // imm = sym_id
    IR_CALL_R64,     // r1 = reg
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    // SSE2 scalar FP
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    // Frame placeholder (patched with aligned frame size!)
    IR_PROLOGUE_SUB_RSP,
    // Inline assembly & symbolic C labels for asm goto
    IR_ASM_BARRIER,
    IR_INLINE_ASM,   // imm = ((uint64_t)len << 32) | off in env.asm_text
    IR_CLABEL,       // imm = ((uint64_t)len << 32) | off in ts.d_src
    IR_RAW_BYTES     // r1 = len (1..8), imm = packed LE machine bytes (Tier-1 GPU inline asm!)
};

struct alignas(16) IrOp {
    uint8_t  op;
    uint8_t  r1;      // dst / base / cc / tkind
    uint8_t  r2;      // src / aux
    uint8_t  flags;   // bit 0 = branch target, bit 2 = fused compare, bits 4..5 = segment prefix
    uint32_t aux;     // addend or secondary field
    uint64_t imm;     // imm64, disp32, target IR idx, or sym_id
};

static_assert(sizeof(IrOp) == 16 && alignof(IrOp) == 16);

// X64IrRec records the X64Asm operations emitted by D1.
struct X64IrRec {
    IrOp*    ops;
    uint32_t pos;        // current IR instruction count
    uint32_t cap;
    uint32_t num_relocs; // unused in IR stage (relocs emitted in Kernel D3!)
    bool     overflow;
    uint8_t  next_seg;   // 0=none, 1=%gs:, 2=%fs: (applied to next emitted IrOp!)

    GPUCC_INLINE void set_next_seg(uint8_t seg) { next_seg = seg; }

    GPUCC_INLINE uint32_t emit_ir(uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0, uint64_t imm = 0, uint32_t aux = 0) {
        uint32_t idx = pos;
        uint8_t fl = (uint8_t)((next_seg & 3u) << 4);
        next_seg = 0;
        if (pos < cap) {
            ops[pos] = {op, r1, r2, fl, aux, imm};
        } else {
            overflow = true;
        }
        if (pos < UINT32_MAX) ++pos;
        return idx;
    }

    // Special raw-byte hooks used only by prologue `sub rsp, imm32` in compile_function():
    GPUCC_INLINE void emit8(uint8_t) {}
    GPUCC_INLINE void rex(bool, uint8_t, uint8_t, uint8_t) {}
    GPUCC_INLINE void modrm(uint8_t, uint8_t, uint8_t) {}
    GPUCC_INLINE void emit32(uint32_t imm) { emit_ir(IR_PROLOGUE_SUB_RSP, RSP, 0, imm); }
    GPUCC_INLINE void patch32(uint32_t at, uint32_t v) {
        if (at < cap) ops[at].imm = v;
    }
    GPUCC_INLINE bool try_get_single_imm(uint32_t start_pos, int64_t& out_val) const {
        if (!overflow && pos == start_pos + 1u && start_pos < cap) {
            const IrOp& o = ops[start_pos];
            if ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.r1 == RAX) {
                out_val = (int64_t)o.imm;
                return true;
            }
        }
        return false;
    }
    GPUCC_INLINE bool try_pop_rax_load(uint32_t start_pos) {
        if (!overflow && pos > start_pos && pos <= cap) {
            const IrOp& o = ops[pos - 1u];
            if (((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) &&
                 o.r1 == RAX && o.r2 == RAX && o.imm == 0) ||
                ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) &&
                 o.r1 == XMM0 && o.r2 == RAX && o.imm == 0)) {
                pos--;
                return true;
            }
        }
        return false;
    }

    GPUCC_INLINE void nop()   { emit_ir(IR_NOP); }
    GPUCC_INLINE void ud2()   { emit_ir(IR_UD2); }
    GPUCC_INLINE void asm_barrier() { emit_ir(IR_ASM_BARRIER); }
    GPUCC_INLINE void inline_asm(uint32_t off, uint32_t len) {
        emit_ir(IR_INLINE_ASM, 0, 0, ((uint64_t)len << 32) | (uint64_t)off);
    }
    GPUCC_INLINE void clabel(uint32_t off, uint32_t len, uint32_t inline_id = 0) {
        emit_ir(IR_CLABEL, 0, 0, ((uint64_t)len << 32) | (uint64_t)off, inline_id);
    }
    GPUCC_INLINE void ret()   { emit_ir(IR_RET); }
    GPUCC_INLINE void leave() { emit_ir(IR_LEAVE); }
    GPUCC_INLINE void push(uint8_t r) { emit_ir(IR_PUSH, r); }
    GPUCC_INLINE void pop(uint8_t r)  { emit_ir(IR_POP, r); }

    GPUCC_INLINE void mov_rr64(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR64, d, s); }
    GPUCC_INLINE void mov_rr32(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR32, d, s); }
    GPUCC_INLINE void mov_ri64(uint8_t d, uint64_t imm) { emit_ir(IR_MOV_RI64, d, 0, imm); }
    GPUCC_INLINE void mov_ri32(uint8_t d, uint32_t imm) { emit_ir(IR_MOV_RI32, d, 0, imm); }

    GPUCC_INLINE void mov_rm64(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM64, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void mov_rm32(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM32, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movsxd_rm(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSXD_RM, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movsx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSX_RM8, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movzx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVZX_RM8, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movsx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSX_RM16, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movzx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVZX_RM16, d, b, (uint64_t)(int64_t)disp); }

    GPUCC_INLINE void mov_mr64(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR64, b, s, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void mov_mr32(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR32, b, s, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void mov_mr16(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR16, b, s, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void mov_mr8(uint8_t b, int32_t disp, uint8_t s)  { emit_ir(IR_MOV_MR8,  b, s, (uint64_t)(int64_t)disp); }

    GPUCC_INLINE void movsx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSX_RR8, d, s); }
    GPUCC_INLINE void movzx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVZX_RR8, d, s); }
    GPUCC_INLINE void movsx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVSX_RR16, d, s); }
    GPUCC_INLINE void movzx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVZX_RR16, d, s); }
    GPUCC_INLINE void movsxd_rr(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSXD_RR, d, s); }

    GPUCC_INLINE void lea(uint8_t d, uint8_t b, int32_t disp, uint32_t obj_sz = 0) { emit_ir(IR_LEA, d, b, (uint64_t)(int64_t)disp, obj_sz); }
    GPUCC_INLINE void lea_rip_reloc(uint8_t d, uint32_t tid, int32_t addend, uint8_t tkind) {
        emit_ir(IR_LEA_RIP_RELOC, d, tkind, tid, (uint32_t)addend);
    }
    GPUCC_INLINE void mov_rip_got(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_RIP_GOT, d, 0, sym_id); }
    GPUCC_INLINE void mov_sym_32s(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_SYM_32S, d, 0, sym_id); }

    GPUCC_INLINE void add_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR64, d, s); }
    GPUCC_INLINE void sub_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR64, d, s); }
    GPUCC_INLINE void and_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR64, d, s); }
    GPUCC_INLINE void or_rr64(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR64, d, s); }
    GPUCC_INLINE void xor_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR64, d, s); }
    GPUCC_INLINE void cmp_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR64, d, s); }
    GPUCC_INLINE void test_rr64(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR64, d, s); }

    GPUCC_INLINE void add_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR32, d, s); }
    GPUCC_INLINE void sub_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR32, d, s); }
    GPUCC_INLINE void and_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR32, d, s); }
    GPUCC_INLINE void or_rr32(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR32, d, s); }
    GPUCC_INLINE void xor_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR32, d, s); }
    GPUCC_INLINE void cmp_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR32, d, s); }
    GPUCC_INLINE void test_rr32(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR32, d, s); }

    GPUCC_INLINE void add_ri64(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI64, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void or_ri64(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI64,  d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void and_ri64(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI64, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void sub_ri64(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI64, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void xor_ri64(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI64, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void cmp_ri64(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI64, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void add_ri32(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI32, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void or_ri32(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI32,  d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void and_ri32(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI32, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void sub_ri32(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI32, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void xor_ri32(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI32, d, 0, (uint64_t)(int64_t)imm); }
    GPUCC_INLINE void cmp_ri32(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI32, d, 0, (uint64_t)(int64_t)imm); }

    GPUCC_INLINE void imul_rr64(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR64, d, s); }
    GPUCC_INLINE void imul_rr32(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR32, d, s); }
    GPUCC_INLINE void imul_rri64(uint8_t d, uint8_t s, int32_t imm) { emit_ir(IR_IMUL_RRI64, d, s, (uint64_t)(int64_t)imm); }

    GPUCC_INLINE void cqo() { emit_ir(IR_CQO); }
    GPUCC_INLINE void cdq() { emit_ir(IR_CDQ); }
    GPUCC_INLINE void idiv64(uint8_t r) { emit_ir(IR_IDIV64, r); }
    GPUCC_INLINE void div64(uint8_t r)  { emit_ir(IR_DIV64, r); }
    GPUCC_INLINE void mul64(uint8_t r)  { emit_ir(IR_MUL64, r); }
    GPUCC_INLINE void idiv32(uint8_t r) { emit_ir(IR_IDIV32, r); }
    GPUCC_INLINE void div32(uint8_t r)  { emit_ir(IR_DIV32, r); }
    GPUCC_INLINE void neg64(uint8_t r)  { emit_ir(IR_NEG64, r); }
    GPUCC_INLINE void not64(uint8_t r)  { emit_ir(IR_NOT64, r); }
    GPUCC_INLINE void neg32(uint8_t r)  { emit_ir(IR_NEG32, r); }
    GPUCC_INLINE void not32(uint8_t r)  { emit_ir(IR_NOT32, r); }

    GPUCC_INLINE void shl_cl64(uint8_t d) { emit_ir(IR_SHL_CL64, d); }
    GPUCC_INLINE void shr_cl64(uint8_t d) { emit_ir(IR_SHR_CL64, d); }
    GPUCC_INLINE void sar_cl64(uint8_t d) { emit_ir(IR_SAR_CL64, d); }
    GPUCC_INLINE void shl_cl32(uint8_t d) { emit_ir(IR_SHL_CL32, d); }
    GPUCC_INLINE void shr_cl32(uint8_t d) { emit_ir(IR_SHR_CL32, d); }
    GPUCC_INLINE void sar_cl32(uint8_t d) { emit_ir(IR_SAR_CL32, d); }
    GPUCC_INLINE void shl_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHL_I64, d, i); }
    GPUCC_INLINE void shr_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHR_I64, d, i); }
    GPUCC_INLINE void sar_i64(uint8_t d, uint8_t i) { emit_ir(IR_SAR_I64, d, i); }

    GPUCC_INLINE void setcc(uint8_t cc, uint8_t d) { emit_ir(IR_SETCC, cc, d); }
    GPUCC_INLINE uint32_t jmp_rel32(int32_t = 0) { return emit_ir(IR_JMP, 0, 0, UINT32_MAX); }
    GPUCC_INLINE uint32_t jcc_rel32(uint8_t cc, int32_t = 0) { return emit_ir(IR_JCC, cc, 0, UINT32_MAX); }
    GPUCC_INLINE void patch_branch(uint32_t br_idx, uint32_t target_ir_idx) {
        if (br_idx < cap) ops[br_idx].imm = target_ir_idx;
    }
    GPUCC_INLINE void call_sym(uint32_t sym_id) { emit_ir(IR_CALL_SYM, 0, 0, sym_id); }
    GPUCC_INLINE void call_r64(uint8_t r) { emit_ir(IR_CALL_R64, r); }
    GPUCC_INLINE void rep_movsb() { emit_ir(IR_REP_MOVSB); }
    GPUCC_INLINE void rep_stosb() { emit_ir(IR_REP_STOSB); }

    GPUCC_INLINE void bswap32(uint8_t r) { emit_ir(IR_BSWAP32, r); }
    GPUCC_INLINE void bswap64(uint8_t r) { emit_ir(IR_BSWAP64, r); }
    GPUCC_INLINE void bsr32(uint8_t d, uint8_t s) { emit_ir(IR_BSR32, d, s); }
    GPUCC_INLINE void bsr64(uint8_t d, uint8_t s) { emit_ir(IR_BSR64, d, s); }
    GPUCC_INLINE void bsf32(uint8_t d, uint8_t s) { emit_ir(IR_BSF32, d, s); }
    GPUCC_INLINE void bsf64(uint8_t d, uint8_t s) { emit_ir(IR_BSF64, d, s); }
    GPUCC_INLINE void popcnt32(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT32, d, s); }
    GPUCC_INLINE void popcnt64(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT64, d, s); }

    GPUCC_INLINE void movsd_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSD_RR, d, s); }
    GPUCC_INLINE void movss_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSS_RR, d, s); }
    GPUCC_INLINE void movsd_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSD_XM, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movsd_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSD_MX, b, s, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movss_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSS_XM, d, b, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movss_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSS_MX, b, s, (uint64_t)(int64_t)disp); }
    GPUCC_INLINE void movq_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_XR, d, s); }
    GPUCC_INLINE void movq_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_RX, d, s); }
    GPUCC_INLINE void movd_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_XR, d, s); }
    GPUCC_INLINE void movd_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_RX, d, s); }
    GPUCC_INLINE void addsd(uint8_t d, uint8_t s) { emit_ir(IR_ADDSD, d, s); }
    GPUCC_INLINE void subsd(uint8_t d, uint8_t s) { emit_ir(IR_SUBSD, d, s); }
    GPUCC_INLINE void mulsd(uint8_t d, uint8_t s) { emit_ir(IR_MULSD, d, s); }
    GPUCC_INLINE void divsd(uint8_t d, uint8_t s) { emit_ir(IR_DIVSD, d, s); }
    GPUCC_INLINE void addss(uint8_t d, uint8_t s) { emit_ir(IR_ADDSS, d, s); }
    GPUCC_INLINE void subss(uint8_t d, uint8_t s) { emit_ir(IR_SUBSS, d, s); }
    GPUCC_INLINE void mulss(uint8_t d, uint8_t s) { emit_ir(IR_MULSS, d, s); }
    GPUCC_INLINE void divss(uint8_t d, uint8_t s) { emit_ir(IR_DIVSS, d, s); }
    GPUCC_INLINE void ucomisd(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISD, d, s); }
    GPUCC_INLINE void ucomiss(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISS, d, s); }
    GPUCC_INLINE void pxor_xx(uint8_t d, uint8_t s) { emit_ir(IR_PXOR_XX, d, s); }
    GPUCC_INLINE void cvtss2sd(uint8_t d, uint8_t s) { emit_ir(IR_CVTSS2SD, d, s); }
    GPUCC_INLINE void cvtsd2ss(uint8_t d, uint8_t s) { emit_ir(IR_CVTSD2SS, d, s); }
    GPUCC_INLINE void cvtsi2sd64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SD64, d, s); }
    GPUCC_INLINE void cvtsi2ss64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SS64, d, s); }
    GPUCC_INLINE void cvttsd2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSD2SI64, d, s); }
    GPUCC_INLINE void cvttss2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSS2SI64, d, s); }
    GPUCC_INLINE void raw_bytes(const uint8_t* b, uint8_t n) {
        uint8_t p = 0;
        while (p < n) {
            uint8_t chunk = (n - p > 8) ? 8 : (n - p);
            uint64_t v = 0;
            for (uint8_t k = 0; k < chunk; k++) v |= ((uint64_t)b[p + k]) << (k * 8);
            emit_ir(IR_RAW_BYTES, chunk, 0, v);
            p += chunk;
        }
    }
};

// ============================================================
// Kernel D2: GPU Peephole Optimizer + Compare-Branch Fusion + Hot-Local Register Allocation!
// ============================================================
struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint8_t  used_callee_mask; // bit 0=RBX, 1=R12, 2=R13, 3=R14, 4=R15
    int32_t  callee_save_base; // negative rbp offset where callee-saved regs are stored
};

GPUCC_INLINE bool ir_is_load_local(uint8_t op) {
    return op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM;
}
GPUCC_INLINE bool ir_is_store_local(uint8_t op) {
    return op == IR_MOV_MR64 || op == IR_MOV_MR32;
}

struct OptTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t ir_len;
    uint32_t s0_kclk;
    uint32_t s1_kclk;
    uint32_t s2_setjmp_kclk;
    uint32_t s2_cand_kclk;
    uint32_t s2_lea_kclk;
    uint32_t s2_rew_kclk;
    uint32_t s3_kclk;
    uint32_t nc;
};

struct OptWarpSmem {
    int32_t  ht_disp[256];     // 0 = empty, <0 = negative rbp disp
    uint32_t ht_state[256];    // top 8 bits = kind (0/1/2/3/4/255), low 24 bits = uses
    int32_t  ht_lea_span[256]; // >0 = max LEA span seen at this disp (deduplicates 1,000+ identical LEAs!)
    uint32_t loop_bits[64];    // 1 bit per 64 IR ops (covers up to 131,072 ops!)
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
};

struct IrBatch {
    FuncJob* jobs;
    const uint32_t* order; // optional permutation of [0, count)
    uint32_t count;
    const TuEnv* envs;
    uint32_t num_tus;
    IrOp* ops;
    IrFuncMeta* meta;
    uint32_t op_cap;
    uint32_t* positions; // per-op branch marks in D2, byte offsets in D3
    uint32_t position_cap;
};

struct IrOutput {
    uint8_t* code;
    uint32_t* code_bump;
    uint32_t code_cap;
    RelocRec* relocs;
    uint32_t* reloc_bump;
    uint32_t reloc_cap;
};

#ifndef GPUCC_XE_NATIVE
struct IrWarp32 {
#ifdef GPUCC_SYCL
    sycl::sub_group sg;
    GPUCC_INLINE uint32_t lane() const { return sg.get_local_linear_id(); }
    GPUCC_INLINE void sync() const { gpu::barrier(sg); }
    GPUCC_INLINE bool any(bool v) const { return sycl::any_of_group(sg, v); }
    template <typename T> GPUCC_INLINE T read(T value, uint32_t src) const { return gpu::shuffle(sg, value, src); }
    template <typename T> GPUCC_INLINE T up(T value, uint32_t delta) const { return gpu::shuffle_up(sg, value, delta); }
    template <typename T> GPUCC_INLINE T shuffle_xor(T v, uint32_t mask) const { return gpu::shuffle_xor(sg, v, mask); }
#else
    GPUCC_INLINE uint32_t lane() const { return threadIdx.x & 31u; }
    GPUCC_INLINE void sync() const { __syncwarp(); }
    GPUCC_INLINE bool any(bool v) const { return __any_sync(0xffffffffu, v); }
    template <typename T> GPUCC_INLINE T read(T value, uint32_t src) const { return __shfl_sync(0xffffffffu, value, src); }
    template <typename T> GPUCC_INLINE T up(T value, uint32_t delta) const { return __shfl_up_sync(0xffffffffu, value, delta); }
    template <typename T> GPUCC_INLINE T shuffle_xor(T v, uint32_t mask) const { return __shfl_xor_sync(0xffffffffu, v, mask); }
#endif
};

template <typename T>
GPUCC_INLINE T ir_local_cas(T& word, T expected, T desired) {
#ifdef GPUCC_SYCL
    gpu::local_atomic(word).compare_exchange_strong(expected, desired);
    return expected;
#else
    return atomicCAS(&word, expected, desired);
#endif
}

GPUCC_INLINE void ir_local_or(uint32_t& word, uint32_t bits) {
#ifdef GPUCC_SYCL
    gpu::local_atomic(word).fetch_or(bits);
#else
    atomicOr(&word, bits);
#endif
}

GPUCC_INLINE void ir_local_max(int32_t& word, int32_t value) {
#ifdef GPUCC_SYCL
    gpu::local_atomic(word).fetch_max(value);
#else
    atomicMax(&word, value);
#endif
}

GPUCC_INLINE uint32_t ir_local_next(uint32_t& word) {
#ifdef GPUCC_SYCL
    return gpu::local_atomic(word).fetch_add(1);
#else
    return atomicAdd(&word, 1u);
#endif
}

GPUCC_INLINE void ir_fail(IrWarp32 warp, FuncJob& job, int error) {
    if (warp.lane() == 0) {
        if (!job.error_code) job.error_code = error;
        job.code_len = job.reloc_count = 0;
    }
}

GPUCC_INLINE bool ir_ready(IrWarp32 warp, const IrBatch& b, uint32_t jid) {
    FuncJob& job = b.jobs[jid];
    if (job.func_flags & 512u) return false;
    int error = warp.read(warp.lane() ? 0 : job.error_code, 0);
    if (error || ((job.func_flags & 16u) && !(job.func_flags & 1024u))) {
        ir_fail(warp, job, error);
        return false;
    }
    auto& fm = b.meta[jid];
    if (job.tu_id >= b.num_tus || fm.ir_off > b.op_cap || fm.ir_len > b.op_cap - fm.ir_off ||
        fm.ir_off > b.position_cap || fm.ir_len > b.position_cap - fm.ir_off ||
        fm.ir_len > UINT32_MAX / sizeof(IrOp)) {
        ir_fail(warp, job, -99);
        return false;
    }
    if (!fm.ir_len) {
        ir_fail(warp, job, -98);
        return false;
    }
    return true;
}

// An arena failure invalidates this wave. Never wrap a cursor into an earlier function.
GPUCC_INLINE uint32_t ir_reserve(uint32_t* cursor, uint32_t bytes, uint32_t limit, uint32_t alignment) {
    if (!bytes) return 0;
    uint32_t old = gpu::atomic_add(cursor, 0u);
    for (;;) {
        if (old > limit || bytes > limit - old) return UINT32_MAX;
        uint64_t end = (uint64_t(old) + bytes + alignment - 1u) & ~(uint64_t(alignment) - 1);
        uint32_t next = end > limit ? limit : (uint32_t)end;
        uint32_t actual = gpu::atomic_cas(cursor, old, next);
        if (actual == old) return old;
        old = actual;
    }
}

GPUCC_INLINE void opt_regalloc_warp(IrWarp32 warp, uint32_t jid, OptWarpSmem& ws,
                                      IrBatch batch, OptTraceRec* d_opt_tr = nullptr) {
    if (!ir_ready(warp, batch, jid)) return;
    const uint32_t lane = warp.lane();
    FuncJob* d_jobs = batch.jobs;
    auto d_envs = batch.envs;
    auto d_meta = batch.meta;
    auto d_ir_arena = batch.ops;
    uint32_t* targets = batch.positions + d_meta[jid].ir_off;
#ifndef GPUCC_SYCL
    uint64_t t_all = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif
    IrFuncMeta& fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    IrOp* ops = d_ir_arena + fm.ir_off;

#ifndef GPUCC_SYCL
    uint64_t t_s0 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif
    // Clear SMEM tables cooperatively (4 stores/lane for ht, 2 stores/lane for loop_bits)
    ws.loop_bits[lane]      = 0u;
    ws.loop_bits[lane + 32] = 0u;
    for (uint32_t s = lane; s < 256u; s += 32u) {
        ws.ht_disp[s]     = 0;
        ws.ht_state[s]    = 0u;
        ws.ht_lea_span[s] = 0;
    }
    if (!lane) ws.n_leas = 0;

    // Clear branch marks and detect inline assembly and setjmp.
    const TuEnv& env = d_envs[d_jobs[jid].tu_id];
    auto cexpr_fnv = [](const char* s) constexpr -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (const char* p = s; *p; p++) { h ^= (uint8_t)(*p); h *= 1099511628211ULL; }
        return h;
    };
    const uint64_t H_SETJMP    = cexpr_fnv("setjmp");
    const uint64_t H__SETJMP   = cexpr_fnv("_setjmp");
    const uint64_t H_SIGSETJMP = cexpr_fnv("__sigsetjmp");
    uint32_t my_asm = 0u, my_sj = 0u;
    uint32_t nsyms = env.num_syms < env.max_syms ? env.num_syms : env.max_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        targets[i] = 0;
        if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) my_asm = 1u;
        else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)ops[i].imm;
            if (sid < nsyms) {
                uint64_t nh = env.syms[sid].name_hash;
                if (nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP) my_sj = 1u;
            }
        }
    }
    bool has_asm    = warp.any(my_asm != 0);
    bool has_setjmp = warp.any(my_sj != 0);
    warp.sync();

    // Multiple branches can share a target. Use a separate 32-bit word for
    // each mark so the opcode and segment prefix remain independently readable.
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) gpu::atomic_or(targets + tgt, 1u);
            if (!has_asm && !has_setjmp && tgt < i && i - tgt <= 2048u) {
                uint32_t b0 = tgt >> 6;
                uint32_t b1 = i >> 6;
                if (b1 >= 2048u) b1 = 2047u;
                for (uint32_t b = b0; b <= b1; b++) {
                    ir_local_or(ws.loop_bits[b >> 5], 1u << (b & 31u));
                }
            }
        }
    }
    warp.sync();
    // The host assembler also consumes these flags for .Lir_* labels. Copy
    // them back with one writer per instruction, even for short asm functions.
    for (uint32_t i = lane; i < n; i += 32u)
        ops[i].flags = (uint8_t)((ops[i].flags & 0x30u) | targets[i]);
    warp.sync();
    if (has_asm || (d_jobs[jid].func_flags & 64u) || n < 4) return;

    // Partition [0, n) into L1-friendly tiled chunks (256 ops/lane per tile = 128 KB/tile!) for Step 1 & Step 3
    auto is_tgt_c = [&](uint32_t idx) -> bool { return (ops[idx].flags & 1u) != 0; };
#ifndef GPUCC_SYCL
    uint64_t t_s1 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif

    // Step 1 (32-lane L1-tiled chunk-parallel): Peephole Push/Pop & Assignment Fusion + Compare-Branch Fusion!
    uint32_t tile_stride = (n < 256u) ? n : (32u * 256u);
    uint32_t lane_chunk  = (n < 256u) ? n : 256u;
    for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            // Fast 1-byte pre-filter: skip 85% of ops that cannot start 1A/1B/1C/1D!
            if (op != IR_PUSH && op != IR_LEA && op != IR_ADD_RI64 && op != IR_SUB_RI64 && op != IR_MOV_RR64 &&
                op != IR_CMP_RR64 && op != IR_CMP_RR32 && op != IR_CMP_RI64 && op != IR_CMP_RI32) continue;

            // 1A: Eliminate `ADD_RI64 r, 0` / `SUB_RI64 r, 0` / `MOV_RR r, r`
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && ops[i].imm == 0) {
                ops[i].op = IR_NOP; continue;
            }
            if (op == IR_MOV_RR64 && ops[i].r1 == ops[i].r2) {
                ops[i].op = IR_NOP; continue;
            }

            // 1B: Direct Local Assignment Fusion!
            if (op == IR_LEA && ops[i].r1 == RAX && ops[i].r2 == RBP && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_PUSH && ops[i+1].r1 == RAX &&
                ops[i+3].op == IR_POP  && ops[i+3].r1 == RCX &&
                (ops[i+4].op == IR_MOV_MR64 || ops[i+4].op == IR_MOV_MR32 || ops[i+4].op == IR_MOV_MR16 || ops[i+4].op == IR_MOV_MR8) &&
                (ops[i+4].flags & 0x30u) == 0 &&
                ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && ops[i+4].imm == 0)
            {
                uint8_t mid = ops[i+2].op;
                bool safe_mid = (mid == IR_MOV_RI64 || mid == IR_MOV_RI32 || mid == IR_MOV_RM64 ||
                                 mid == IR_MOV_RM32 || mid == IR_MOVSXD_RM || mid == IR_MOVZX_RM8 ||
                                 mid == IR_MOVSX_RM8 || mid == IR_MOVZX_RM16 || mid == IR_MOVSX_RM16 ||
                                 mid == IR_LEA || mid == IR_LEA_RIP_RELOC || mid == IR_MOV_RIP_GOT || mid == IR_MOV_SYM_32S);
                if (safe_mid && ops[i+2].r1 == RAX) {
                    uint64_t disp = ops[i].imm;
                    ops[i].op = IR_NOP;
                    ops[i+1].op = IR_NOP;
                    ops[i+3].op = IR_NOP;
                    ops[i+4].r1 = RBP;
                    ops[i+4].imm = disp;
                    continue;
                }
            }

            // 1C: Binary Push/Pop Elimination + Immediate-RHS ALU Fusion!
            if (op == IR_PUSH && ops[i].r1 == RAX && i + 3 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+2].op == IR_POP && ops[i+2].r1 == RCX)
            {
                uint8_t m = ops[i+1].op;
                bool simple_load = (m == IR_MOV_RI64 || m == IR_MOV_RI32 ||
                                    ((m == IR_MOV_RM64 || m == IR_MOV_RM32 || m == IR_MOVSXD_RM ||
                                      m == IR_MOVSX_RM8 || m == IR_MOVZX_RM8 || m == IR_MOVSX_RM16 || m == IR_MOVZX_RM16) &&
                                     ops[i+1].r2 == RBP && (ops[i+1].flags & 0x30u) == 0));
                uint8_t alu = ops[i+3].op;
                if (simple_load && ops[i+1].r1 == RAX) {
                    uint8_t fl3 = ops[i+3].flags;
                    ops[i] = {IR_MOV_RR64, RCX, RAX, ops[i].flags, 0, 0};
                    ops[i+2].op = IR_NOP;
                    if ((m == IR_MOV_RI64 || m == IR_MOV_RI32) &&
                        (int64_t)ops[i+1].imm >= -2147483648LL && (int64_t)ops[i+1].imm <= 2147483647LL) {
                        uint64_t imm = ops[i+1].imm;
                        if (alu == IR_CMP_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_CMP_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_IMUL_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_IMUL_RRI64, RAX, RAX, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR64 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR32 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI32, RAX, 0, fl3, 0, imm};
                        } else if (imm < 64 && alu == IR_MOV_RR64 && ops[i+3].r1 == RDX && ops[i+3].r2 == RAX &&
                                   i + 6 < c_e && !is_tgt_c(i+4) && !is_tgt_c(i+5) && !is_tgt_c(i+6) &&
                                   ops[i+4].op == IR_MOV_RR64 && ops[i+4].r1 == RAX && ops[i+4].r2 == RCX &&
                                   ops[i+5].op == IR_MOV_RR64 && ops[i+5].r1 == RCX && ops[i+5].r2 == RDX &&
                                   (ops[i+6].op == IR_SHL_CL64 || ops[i+6].op == IR_SHR_CL64 || ops[i+6].op == IR_SAR_CL64) &&
                                   ops[i+6].r1 == RAX) {
                            uint8_t sh_op = (ops[i+6].op == IR_SHL_CL64) ? IR_SHL_I64 :
                                            (ops[i+6].op == IR_SHR_CL64) ? IR_SHR_I64 : IR_SAR_I64;
                            uint8_t fl6 = ops[i+6].flags;
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3].op = IR_NOP; ops[i+4].op = IR_NOP; ops[i+5].op = IR_NOP;
                            ops[i+6] = {sh_op, RAX, (uint8_t)imm, fl6, 0, 0};
                        }
                    }
                    continue;
                }
            }

            // 1D: Compare + SetCC + Test + JCC Branch Fusion (4 ops -> 2 ops!)
            if ((op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) &&
                i + 3 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+1].op == IR_SETCC && ops[i+1].r2 == RAX &&
                ops[i+2].op == IR_TEST_RR64 && ops[i+2].r1 == RAX && ops[i+2].r2 == RAX &&
                ops[i+3].op == IR_JCC && (ops[i+3].r1 == CC_E || ops[i+3].r1 == CC_NE))
            {
                uint8_t cc = ops[i+1].r1;
                if (ops[i+3].r1 == CC_E) cc ^= 1;
                ops[i].flags |= 4u;
                ops[i+1].op = IR_NOP;
                ops[i+2].op = IR_NOP;
                ops[i+3].r1 = cc;
                continue;
            }
        }
    }
    warp.sync();
    if (has_setjmp) return;

#ifndef GPUCC_SYCL
    uint64_t t_s2cand = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif

    // Step 2A (32-lane coalesced + O(1) bounded-probe SMEM hash table): Collect candidates & stack LEAs!
    // CAS owns both lookup and insertion. No ordinary reads race with updates.
    auto ht_find_or_add = [&](int32_t d) -> int {
        uint32_t h = (((0u - (uint32_t)d) >> 2) * 2654435761u) & 255u;
        for (uint32_t step = 0; step < 16u; ++step) {
            uint32_t p = (h + step) & 255u;
            int32_t key = ir_local_cas(ws.ht_disp[p], 0, d);
            if (!key || key == d) return (int)p;
        }
        return -1;
    };
    bool fallback = false;
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP || (o.flags & 0x30u) != 0) continue;
        int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0) continue;
        uint8_t req_k = 0;
        int32_t lea_sp = 0;
        if (op == IR_LEA && o.r2 == RBP) {
            req_k = 255;
            if (o.aux > INT32_MAX) { fallback = true; continue; }
            lea_sp = o.aux ? (int32_t)o.aux : 1024;
        } else if (op == IR_MOV_RM64 && o.r2 == RBP) req_k = 1;
        else if (op == IR_MOV_MR64 && o.r1 == RBP) req_k = 1;
        else if (op == IR_MOVSXD_RM && o.r2 == RBP) req_k = 2;
        else if (op == IR_MOV_RM32 && o.r2 == RBP) req_k = 3;
        else if (op == IR_MOV_MR32 && o.r1 == RBP) req_k = 4;
        else if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ||
                  op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) req_k = 255;
        else if ((op == IR_MOV_MR8 || op == IR_MOV_MR16 || op == IR_MOVSD_MX || op == IR_MOVSS_MX) &&
                 o.r1 == RBP) req_k = 255;
        else continue;

        int slot = ht_find_or_add(d);
        if (slot < 0) { fallback = true; continue; }
        if (lea_sp > 0) {
            ir_local_max(ws.ht_lea_span[slot], lea_sp);
            ir_local_or(ws.ht_state[slot], 255u << 24);
            continue;
        }
        uint32_t b = i >> 6;
        uint32_t w = (b < 2048u && (ws.loop_bits[b >> 5] & (1u << (b & 31u)))) ? 8u : 1u;
        uint32_t old = ir_local_cas(ws.ht_state[slot], 0u, 0u);
        while (true) {
            uint8_t cur_k = (uint8_t)(old >> 24);
            uint32_t cur_u = old & 0x00FFFFFFu;
            uint8_t new_k = cur_k;
            if (cur_k == 255u || req_k == 255u) new_k = 255u;
            else if (cur_k == 0u) new_k = req_k;
            else if (cur_k == 4u && (req_k == 2u || req_k == 3u)) new_k = req_k;
            else if (req_k == 4u && (cur_k == 2u || cur_k == 3u)) new_k = cur_k;
            else if (cur_k != req_k) new_k = 255u;
            uint32_t new_u = (new_k == 255u) ? 0u : ((cur_u + w > 65000u) ? 65000u : (cur_u + w));
            uint32_t nv = ((uint32_t)new_k << 24) | new_u;
            if (nv == old) break;
            uint32_t prev = ir_local_cas(ws.ht_state[slot], old, nv);
            if (prev == old) break;
            old = prev;
        }
    }
    warp.sync();

#ifndef GPUCC_SYCL
    uint64_t t_s2lea = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif
    // A missing entry might alias a candidate. Keep the original stack
    // accesses on table overflow, never promote a partially observed slot.
    if (warp.any(fallback)) return;
    for (uint32_t s = lane; s < 256; s += 32) {
        int32_t span = ws.ht_lea_span[s];
        if (span > 0) {
            uint32_t index = ir_local_next(ws.n_leas);
            if (index < 128u) {
                ws.lea_disp[index] = ws.ht_disp[s];
                ws.lea_span[index] = span;
            }
        }
    }
    warp.sync();
    const uint32_t nleas = ws.n_leas;
    if (nleas > 128u) return;
    for (uint32_t s = lane; s < 256; s += 32) {
        int32_t cd = ws.ht_disp[s];
        if (cd < 0 && (ws.ht_state[s] >> 24) != 255u) {
            for (uint32_t l = 0; l < nleas; ++l) {
                if (cd < ws.lea_disp[l] + ws.lea_span[l] && cd + 8 > ws.lea_disp[l]) {
                    ws.ht_state[s] = 255u << 24;
                    break;
                }
            }
        }
    }
    warp.sync();

#ifndef GPUCC_SYCL
    uint64_t t_s2rew = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif
    // Step 2C (32-lane warp reduction): Pick top 5 hottest eligible locals -> RBX, R12, R13, R14, R15!
    constexpr uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    int32_t prom_disp[5];
    uint8_t prom_kind[5];
    int nprom = 0;

    for (int r = 0; r < 5; r++) {
        uint64_t best_key = 0;
        int32_t  best_s = -1;
        for (uint32_t s = lane; s < 256u; s += 32u) {
            if (ws.ht_disp[s] < 0) {
                uint32_t st = ws.ht_state[s];
                uint8_t k = (uint8_t)(st >> 24);
                uint32_t u = st & 0x00FFFFFFu;
                uint64_t key = ((uint64_t)u << 32) | (uint32_t)ws.ht_disp[s];
                if (k >= 1u && k <= 3u && u >= 2u && key > best_key) {
                    best_key = key;
                    best_s = (int32_t)s;
                }
            }
        }
        // Break score ties by frame offset, independent of concurrent hash insertion order.
        for (int off = 16; off > 0; off >>= 1) {
            uint64_t other = warp.shuffle_xor(best_key, off);
            int32_t  os = warp.shuffle_xor(best_s, off);
            if (other > best_key) {
                best_key = other;
                best_s = os;
            }
        }
        if (best_s < 0) break;
        prom_disp[nprom] = ws.ht_disp[best_s];
        prom_kind[nprom] = (uint8_t)(ws.ht_state[best_s] >> 24);
        warp.sync();
        if (lane == 0) ws.ht_state[best_s] = (254u << 24);
        warp.sync();
        nprom++;
    }

    if (nprom == 0) {
#ifndef GPUCC_SYCL
        if (d_opt_tr && lane == 0) {
            uint64_t t_end = clock64();
            uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
            if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
                d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
                d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
                d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
                d_opt_tr->s2_setjmp_kclk = 0u;
                d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
                d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
                d_opt_tr->s2_rew_kclk = 0u; d_opt_tr->s3_kclk = 0u; d_opt_tr->nc = ws.n_leas;
            }
        }
#endif
        return;
    }

    uint32_t used_mask = 0u;
    if (lane == 0) {
        for (uint32_t i = 0; i < 8u && i < n; i++) {
            if (ops[i].op == IR_PROLOGUE_SUB_RSP) {
                uint32_t orig_frame = (uint32_t)ops[i].imm;
                uint32_t save_bytes = ((uint32_t)nprom * 8u + 15u) & ~15u;
                if (ops[i].imm > INT32_MAX - save_bytes) break;
                ops[i].imm = orig_frame + save_bytes;
                fm.callee_save_base = -(int32_t)(orig_frame + 8);
                used_mask = (1u << nprom) - 1u;
                fm.used_callee_mask = (uint8_t)used_mask;
                break;
            }
        }
    }
    used_mask = warp.read(used_mask, 0);
    if (used_mask == 0u) return;
    warp.sync();

    // Step 2D (32-lane coalesced): Rewrite promoted local accesses using prom_disp[0..4] in REGISTERS!
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if ((o.flags & 0x30u) != 0) continue;
        if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r2 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = CALLEE_REGS[r];
                    if (op == IR_MOV_RM64) ops[i] = {IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                    else if (op == IR_MOVSXD_RM) ops[i] = {IR_MOVSXD_RR, o.r1, preg, o.flags, 0, 0};
                    else ops[i] = {IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                    break;
                }
            }
        } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r1 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = CALLEE_REGS[r];
                    if (op == IR_MOV_MR64) ops[i] = {IR_MOV_RR64, preg, o.r2, o.flags, 0, 0};
                    else if (prom_kind[r] == 2) ops[i] = {IR_MOVSXD_RR, preg, o.r2, o.flags, 0, 0};
                    else ops[i] = {IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                    break;
                }
            }
        }
    }
    warp.sync();

#ifndef GPUCC_SYCL
    uint64_t t_s3 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
#endif
    // Step 3 (32-lane L1-tiled chunk-parallel): Post-RegAlloc Peephole Pass!
    auto is_prom_reg = [](uint8_t r) -> bool {
        return r == RBX || r == R12 || r == R13 || r == R14 || r == R15;
    };
    auto is_load_from_prom = [&](const IrOp& o) -> bool {
        return (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
               o.r1 == RAX && is_prom_reg(o.r2);
    };
    for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            if (op != IR_MOV_RR64 && op != IR_MOV_RR32 && op != IR_MOVSXD_RR) continue;

            // 3A: Store-reload / copy-back elimination
            if (i + 1 < c_e && !is_tgt_c(i+1) &&
                ((op == IR_MOV_RR64 && ops[i+1].op == IR_MOV_RR64) ||
                 (op == IR_MOV_RR32 && ops[i+1].op == IR_MOV_RR32)) &&
                ops[i].r1 == ops[i+1].r2 && ops[i].r2 == ops[i+1].r1) {
                ops[i+1].op = IR_NOP;
                continue;
            }

            // 3B: `MOV RAX, p; CMP_RI64/32 RAX, imm` (flags&4) -> `CMP_RI p, imm`
            if (is_load_from_prom(ops[i]) && i + 1 < c_e && !is_tgt_c(i+1) &&
                (ops[i+1].op == IR_CMP_RI64 || ops[i+1].op == IR_CMP_RI32) &&
                ops[i+1].r1 == RAX && (ops[i+1].flags & 4u)) {
                uint8_t p = ops[i].r2;
                ops[i].op = IR_NOP;
                ops[i+1].r1 = p;
                continue;
            }

            // 3C/3D: Promoted-register binary compare/ALU fusion
            if (is_load_from_prom(ops[i]) && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_MOV_RR64 && ops[i+1].r1 == RCX && ops[i+1].r2 == RAX &&
                is_load_from_prom(ops[i+2]) && ops[i+3].op == IR_NOP) {
                uint8_t p1 = ops[i].r2;
                uint8_t p2 = ops[i+2].r2;
                uint8_t op4 = ops[i+4].op;
                if ((op4 == IR_CMP_RR64 || op4 == IR_CMP_RR32) &&
                    ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && (ops[i+4].flags & 4u)) {
                    ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP;
                    ops[i+4].r1 = p1; ops[i+4].r2 = p2;
                    continue;
                }
                if ((op4 == IR_ADD_RR64 || op4 == IR_ADD_RR32 || op4 == IR_AND_RR64 || op4 == IR_AND_RR32 ||
                     op4 == IR_OR_RR64  || op4 == IR_OR_RR32  || op4 == IR_XOR_RR64 || op4 == IR_XOR_RR32 ||
                     op4 == IR_IMUL_RR64 || op4 == IR_IMUL_RR32) &&
                    ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                    ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                    ops[i+4].r2 = p1;
                    continue;
                }
                if (i + 5 < c_e && !is_tgt_c(i+5) &&
                    ((op4 == IR_SUB_RR64 && ops[i+5].op == IR_MOV_RR64) ||
                     (op4 == IR_SUB_RR32 && ops[i+5].op == IR_MOV_RR32)) &&
                    ops[i+4].r1 == RCX && ops[i+4].r2 == RAX &&
                    ops[i+5].r1 == RAX && ops[i+5].r2 == RCX) {
                    ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP; ops[i+5].op = IR_NOP;
                    ops[i+4].r1 = RAX; ops[i+4].r2 = p2;
                    continue;
                }
            }

            // 3E: Direct in-place promoted-register update
            if (op == IR_MOV_RR64 && ops[i].r1 == RAX && is_prom_reg(ops[i].r2) &&
                i + 2 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) &&
                (ops[i+1].op == IR_ADD_RI64 || ops[i+1].op == IR_SUB_RI64) && ops[i+1].r1 == RAX &&
                ops[i+2].op == IR_MOV_RR64 && ops[i+2].r1 == ops[i].r2 && ops[i+2].r2 == RAX) {
                uint8_t p = ops[i].r2;
                uint8_t aop = ops[i+1].op;
                uint64_t imm = ops[i+1].imm;
                ops[i]   = {aop, p, 0, ops[i].flags, 0, imm};
                ops[i+1] = {IR_MOV_RR64, RAX, p, 0, 0, 0};
                ops[i+2].op = IR_NOP;
                continue;
            }
        }
    }
    warp.sync();
#ifndef GPUCC_SYCL
    if (d_opt_tr && lane == 0) {
        uint64_t t_end = clock64();
        uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
        if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
            d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
            d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
            d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
            d_opt_tr->s2_setjmp_kclk = 0u;
            d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
            d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
            d_opt_tr->s2_rew_kclk = (uint32_t)((t_s3 - t_s2rew) >> 10);
            d_opt_tr->s3_kclk = (uint32_t)((t_end - t_s3) >> 10);
            d_opt_tr->nc = ws.n_leas;
        }
    }
#endif
}

// ============================================================
// Kernel D3: 32-Lane Warp-Cooperative x86-64 Machine Code Lowering!
// ============================================================
GPUCC_INLINE void emit_one_ir_op(const IrOp& o, const IrFuncMeta& fm, X64Asm& a) {
    constexpr uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    switch (o.op) {
            case IR_NOP:
            case IR_ASM_BARRIER:
            case IR_INLINE_ASM:
            case IR_CLABEL: break;
            case IR_RAW_BYTES:
                for (uint8_t k = 0; k < o.r1; k++) a.emit8((uint8_t)(o.imm >> (k * 8)));
                break;
            case IR_UD2: a.ud2(); break;
            case IR_RET: a.ret(); break;
            case IR_LEAVE:
                // Restore callee-saved registers before `leave; ret`!
                if (fm.used_callee_mask) {
                    int slot = 0;
                    for (int r = 0; r < 5; r++) {
                        if (fm.used_callee_mask & (1u << r)) {
                            a.mov_rm64(CALLEE_REGS[r], RBP, fm.callee_save_base - slot * 8);
                            slot++;
                        }
                    }
                }
                a.leave();
                break;
            case IR_PROLOGUE_SUB_RSP:
                if (o.imm != 0) {
                    a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); a.emit32((uint32_t)o.imm);
                }
                // Save callee-saved registers right after allocating stack frame!
                if (fm.used_callee_mask) {
                    int slot = 0;
                    for (int r = 0; r < 5; r++) {
                        if (fm.used_callee_mask & (1u << r)) {
                            a.mov_mr64(RBP, fm.callee_save_base - slot * 8, CALLEE_REGS[r]);
                            slot++;
                        }
                    }
                }
                break;
            case IR_PUSH: a.push(o.r1); break;
            case IR_POP:  a.pop(o.r1); break;
            case IR_MOV_RR64: a.mov_rr64(o.r1, o.r2); break;
            case IR_MOV_RR32: a.mov_rr32(o.r1, o.r2); break;
            case IR_MOV_RI64: a.mov_ri64(o.r1, o.imm); break;
            case IR_MOV_RI32: a.mov_ri32(o.r1, (uint32_t)o.imm); break;
            case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm32(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsxd_rm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr64(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr32(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr16(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr8(o.r1,  (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOVSX_RR8:  a.movsx_rr8(o.r1, o.r2); break;
            case IR_MOVZX_RR8:  a.movzx_rr8(o.r1, o.r2); break;
            case IR_MOVSX_RR16: a.movsx_rr16(o.r1, o.r2); break;
            case IR_MOVZX_RR16: a.movzx_rr16(o.r1, o.r2); break;
            case IR_MOVSXD_RR:  a.movsxd_rr(o.r1, o.r2); break;
            case IR_LEA:        a.lea(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_LEA_RIP_RELOC: a.lea_rip_reloc(o.r1, (uint32_t)o.imm, (int32_t)o.aux, o.r2); break;
            case IR_MOV_RIP_GOT:   a.mov_rip_got(o.r1, (uint32_t)o.imm); break;
            case IR_MOV_SYM_32S:   a.mov_sym_32s(o.r1, (uint32_t)o.imm); break;
            case IR_ADD_RR64: a.add_rr64(o.r1, o.r2); break;
            case IR_SUB_RR64: a.sub_rr64(o.r1, o.r2); break;
            case IR_AND_RR64: a.and_rr64(o.r1, o.r2); break;
            case IR_OR_RR64:  a.or_rr64(o.r1, o.r2); break;
            case IR_XOR_RR64: a.xor_rr64(o.r1, o.r2); break;
            case IR_CMP_RR64: a.cmp_rr64(o.r1, o.r2); break;
            case IR_TEST_RR64: a.test_rr64(o.r1, o.r2); break;
            case IR_ADD_RR32: a.add_rr32(o.r1, o.r2); break;
            case IR_SUB_RR32: a.sub_rr32(o.r1, o.r2); break;
            case IR_AND_RR32: a.and_rr32(o.r1, o.r2); break;
            case IR_OR_RR32:  a.or_rr32(o.r1, o.r2); break;
            case IR_XOR_RR32: a.xor_rr32(o.r1, o.r2); break;
            case IR_CMP_RR32: a.cmp_rr32(o.r1, o.r2); break;
            case IR_TEST_RR32: a.test_rr32(o.r1, o.r2); break;
            case IR_ADD_RI64: a.add_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_OR_RI64:  a.or_ri64(o.r1,  (int32_t)(int64_t)o.imm); break;
            case IR_AND_RI64: a.and_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_SUB_RI64: a.sub_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_XOR_RI64: a.xor_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_CMP_RI64: a.cmp_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_ADD_RI32: a.add_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_OR_RI32:  a.or_ri32(o.r1,  (int32_t)(int64_t)o.imm); break;
            case IR_AND_RI32: a.and_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_SUB_RI32: a.sub_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_XOR_RI32: a.xor_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_CMP_RI32: a.cmp_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_IMUL_RR64: a.imul_rr64(o.r1, o.r2); break;
            case IR_IMUL_RR32: a.imul_rr32(o.r1, o.r2); break;
            case IR_IMUL_RRI64: a.imul_rri64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_CQO: a.cqo(); break;
            case IR_CDQ: a.cdq(); break;
            case IR_IDIV64: a.idiv64(o.r1); break;
            case IR_DIV64:  a.div64(o.r1); break;
            case IR_MUL64:  a.mul64(o.r1); break;
            case IR_IDIV32: a.idiv32(o.r1); break;
            case IR_DIV32:  a.div32(o.r1); break;
            case IR_NEG64:  a.neg64(o.r1); break;
            case IR_NOT64:  a.not64(o.r1); break;
            case IR_NEG32:  a.neg32(o.r1); break;
            case IR_NOT32:  a.not32(o.r1); break;
            case IR_SHL_CL64: a.shl_cl64(o.r1); break;
            case IR_SHR_CL64: a.shr_cl64(o.r1); break;
            case IR_SAR_CL64: a.sar_cl64(o.r1); break;
            case IR_SHL_CL32: a.shl_cl32(o.r1); break;
            case IR_SHR_CL32: a.shr_cl32(o.r1); break;
            case IR_SAR_CL32: a.sar_cl32(o.r1); break;
            case IR_SHL_I64:  a.shl_i64(o.r1, o.r2); break;
            case IR_SHR_I64:  a.shr_i64(o.r1, o.r2); break;
            case IR_SAR_I64:  a.sar_i64(o.r1, o.r2); break;
            case IR_SETCC:    a.setcc(o.r1, o.r2); break;
            case IR_JMP:      a.jmp_rel32(0); break;
            case IR_JCC:      a.jcc_rel32(o.r1, 0); break;
            case IR_CALL_SYM: a.call_sym((uint32_t)o.imm); break;
            case IR_CALL_R64: a.call_r64(o.r1); break;
            case IR_REP_MOVSB: a.rep_movsb(); break;
            case IR_REP_STOSB: a.rep_stosb(); break;
            case IR_BSWAP32:  a.bswap32(o.r1); break;
            case IR_BSWAP64:  a.bswap64(o.r1); break;
            case IR_BSR32:    a.bsr32(o.r1, o.r2); break;
            case IR_BSR64:    a.bsr64(o.r1, o.r2); break;
            case IR_BSF32:    a.bsf32(o.r1, o.r2); break;
            case IR_BSF64:    a.bsf64(o.r1, o.r2); break;
            case IR_POPCNT32: a.popcnt32(o.r1, o.r2); break;
            case IR_POPCNT64: a.popcnt64(o.r1, o.r2); break;
            case IR_MOVSD_RR: a.movsd_rr(o.r1, o.r2); break;
            case IR_MOVSS_RR: a.movss_rr(o.r1, o.r2); break;
            case IR_MOVSD_XM: a.movsd_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVSD_MX: a.movsd_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
            case IR_MOVSS_XM: a.movss_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVSS_MX: a.movss_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
            case IR_MOVQ_XR:  a.movq_xr(o.r1, o.r2); break;
            case IR_MOVQ_RX:  a.movq_rx(o.r1, o.r2); break;
            case IR_MOVD_XR:  a.movd_xr(o.r1, o.r2); break;
            case IR_MOVD_RX:  a.movd_rx(o.r1, o.r2); break;
            case IR_ADDSD:    a.addsd(o.r1, o.r2); break;
            case IR_SUBSD:    a.subsd(o.r1, o.r2); break;
            case IR_MULSD:    a.mulsd(o.r1, o.r2); break;
            case IR_DIVSD:    a.divsd(o.r1, o.r2); break;
            case IR_ADDSS:    a.addss(o.r1, o.r2); break;
            case IR_SUBSS:    a.subss(o.r1, o.r2); break;
            case IR_MULSS:    a.mulss(o.r1, o.r2); break;
            case IR_DIVSS:    a.divss(o.r1, o.r2); break;
            case IR_UCOMISD:  a.ucomisd(o.r1, o.r2); break;
            case IR_UCOMISS:  a.ucomiss(o.r1, o.r2); break;
            case IR_PXOR_XX:  a.pxor_xx(o.r1, o.r2); break;
            case IR_CVTSS2SD: a.cvtss2sd(o.r1, o.r2); break;
            case IR_CVTSD2SS: a.cvtsd2ss(o.r1, o.r2); break;
            case IR_CVTSI2SD64: a.cvtsi2sd64(o.r1, o.r2); break;
            case IR_CVTSI2SS64: a.cvtsi2ss64(o.r1, o.r2); break;
            case IR_CVTTSD2SI64: a.cvttsd2si64(o.r1, o.r2); break;
            case IR_CVTTSS2SI64: a.cvttss2si64(o.r1, o.r2); break;
    }
}

GPUCC_INLINE void lower_x86_warp(IrWarp32 warp, uint32_t jid, IrBatch b, IrOutput output) {
    if (!ir_ready(warp, b, jid)) return;
    const uint32_t lane = warp.lane();
    FuncJob& fj = b.jobs[jid];
    if (fj.func_flags & 64u) {
        if (!lane) fj.code_len = fj.reloc_count = 0;
        return;
    }
    const IrFuncMeta fm = b.meta[jid];
    const uint32_t n = fm.ir_len;
    const IrOp* ops = b.ops + fm.ir_off;
    uint32_t* ir_pos = b.positions + fm.ir_off;

    // Every lane participates, including those with no ops in their slice.
    uint32_t chunk = (n + 31u) / 32u;
    uint32_t begin = lane * chunk;
    uint32_t end = begin + chunk < n ? begin + chunk : n;
    X64Asm sizer{nullptr, 0, 0, nullptr, 0, 0, false};
    bool invalid = false;
    for (uint32_t i = begin; i < end; ++i) {
        auto& o = ops[i];
        if (o.op > IR_RAW_BYTES || (o.op == IR_RAW_BYTES && (o.r1 == 0 || o.r1 > 8)) ||
            (o.op == IR_PROLOGUE_SUB_RSP && o.imm > INT32_MAX) ||
            ((o.op == IR_JMP || o.op == IR_JCC) && o.imm > n)) {
            invalid = true;
            continue;
        }
        emit_one_ir_op(o, fm, sizer);
    }
    if (warp.any(invalid)) {
        ir_fail(warp, fj, -98);
        return;
    }
    uint64_t inc_cb = sizer.pos;
    uint32_t inc_rc = sizer.num_relocs;
    for (uint32_t off = 1; off < 32; off <<= 1) {
        uint64_t cb = warp.up(inc_cb, off);
        uint32_t rc = warp.up(inc_rc, off);
        if (lane >= off) { inc_cb += cb; inc_rc += rc; }
    }
    uint64_t code_bytes = warp.read(inc_cb, 31);
    uint32_t total_rel = warp.read(inc_rc, 31);
    if (code_bytes > INT32_MAX || code_bytes > output.code_cap || total_rel > output.reloc_cap) {
        ir_fail(warp, fj, -99);
        return;
    }
    uint32_t total_code = (uint32_t)code_bytes;
    uint32_t code_off = 0, rel_off = 0;
    if (!lane) {
        code_off = ir_reserve(output.code_bump, total_code, output.code_cap, 16u);
        if (code_off != UINT32_MAX)
            rel_off = ir_reserve(output.reloc_bump, total_rel, output.reloc_cap, 1u);
    }
    code_off = warp.read(code_off, 0);
    rel_off = warp.read(rel_off, 0);
    if (code_off == UINT32_MAX || rel_off == UINT32_MAX) {
        ir_fail(warp, fj, -99);
        return;
    }

    uint8_t* code = output.code ? output.code + code_off : nullptr;
    RelocRec* relocs = output.relocs ? output.relocs + rel_off : nullptr;
    X64Asm a{code, (uint32_t)inc_cb - sizer.pos, (uint32_t)inc_cb,
             relocs, inc_rc - sizer.num_relocs, inc_rc, false};
    for (uint32_t i = begin; i < end; ++i) {
        ir_pos[i] = a.pos;
        emit_one_ir_op(ops[i], fm, a);
    }
    if (warp.any(a.overflow || a.pos != inc_cb || a.num_relocs != inc_rc)) {
        ir_fail(warp, fj, -99);
        return;
    }
    warp.sync();
    X64Asm patch{code, total_code, total_code, nullptr, 0, 0, false};
    for (uint32_t i = lane; i < n; i += 32u) {
        const auto& op = ops[i];
        if (op.op == IR_JMP || op.op == IR_JCC) {
            uint32_t target = op.imm < n ? ir_pos[op.imm] : total_code;
            uint32_t displacement = ir_pos[i] + (op.op == IR_JMP ? 1u : 2u);
            patch.patch_branch(displacement, target);
        }
    }
    warp.sync();
    if (!lane) {
        fj.code_off = code_off;
        fj.code_len = total_code;
        fj.reloc_off = rel_off;
        fj.reloc_count = total_rel;
    }
}

#ifdef GPUCC_SYCL
class IrOptimizer;
class IrLowering;
inline sycl::event launch_ir_opt(IrBatch batch) {
    if (!batch.count) return gpu::mark();
    constexpr size_t subgroups = 4;
    if (subgroups * sizeof(OptWarpSmem) > gpu::caps().local_mem_bytes)
        throw std::invalid_argument("IR optimizer exceeds SLM limit");
    size_t global = gpu::align_up(batch.count, subgroups) * 32;
    return gpu::queue().submit([&](sycl::handler& h) {
        sycl::local_accessor<OptWarpSmem, 1> scratch(subgroups, h);
        h.parallel_for<IrOptimizer>(sycl::nd_range<1>(global, subgroups * 32),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = item.get_sub_group();
                uint32_t local = sg.get_group_linear_id();
                uint32_t slot = item.get_group_linear_id() * subgroups + local;
                if (slot >= batch.count) return;
                uint32_t jid = batch.order ? batch.order[slot] : slot;
                opt_regalloc_warp(IrWarp32{sg}, jid, scratch[local], batch);
            });
    });
}

inline sycl::event launch_ir_lower(IrBatch batch, IrOutput output) {
    if (!batch.count) return gpu::mark();
    constexpr size_t subgroups = 4;
    size_t global = gpu::align_up(batch.count, subgroups) * 32;
    return gpu::queue().parallel_for<IrLowering>(sycl::nd_range<1>(global, subgroups * 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            uint32_t slot = item.get_group_linear_id() * subgroups + sg.get_group_linear_id();
            if (slot >= batch.count) return;
            uint32_t jid = batch.order ? batch.order[slot] : slot;
            lower_x86_warp(IrWarp32{sg}, jid, batch, output);
        });
}
#else
__global__ void k_arch_d_opt_regalloc(IrBatch b, uint32_t* next, OptTraceRec* trace = nullptr) {
    __shared__ OptWarpSmem warps[4];
    IrWarp32 warp;
    for (;;) {
        uint32_t slot = warp.read(!warp.lane() ? atomicAdd(next, 1u) : 0u, 0u);
        if (slot >= b.count) break;
        opt_regalloc_warp(warp, b.order ? b.order[slot] : slot, warps[threadIdx.x >> 5], b, trace);
        warp.sync();
    }
}
__global__ void k_arch_d_lower_x86(IrBatch b, IrOutput out, uint32_t* next) {
    IrWarp32 warp;
    for (;;) {
        uint32_t slot = warp.read(!warp.lane() ? atomicAdd(next, 1u) : 0u, 0u);
        if (slot >= b.count) break;
        lower_x86_warp(warp, b.order ? b.order[slot] : slot, b, out);
    }
}

__global__ void k_arch_d_ir_errors(const FuncJob* jobs, uint32_t count, uint32_t* first) {
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid < count && jobs[jid].error_code && !(jobs[jid].func_flags & 16u))
        atomicMax(first, count - jid); // zero means no error, largest value gives smallest job ID
}
#endif
#endif // GPUCC_XE_NATIVE
