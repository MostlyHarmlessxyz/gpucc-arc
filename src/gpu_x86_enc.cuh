#pragma once
#include "common.cuh"

// ============================================================
// GPU x86-64 + SSE2 Machine Code Encoder (SysV AMD64 ABI)
// ============================================================
// Clean, exact, PIE-compatible x86-64 instruction encoder running on the device.

enum X64Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum X64Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15
};

// x86-64 condition codes (for jcc / setcc)
enum X64CC : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1,
    CC_B  = 0x2, CC_AE = 0x3, // unsigned <, >=
    CC_E  = 0x4, CC_NE = 0x5, // ==, !=
    CC_BE = 0x6, CC_A  = 0x7, // unsigned <=, >
    CC_S  = 0x8, CC_NS = 0x9,
    CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD, // signed <, >=
    CC_LE = 0xE, CC_G  = 0xF  // signed <=, >
};

// ELF64 x86-64 relocation types
enum ElfRelocType : uint8_t {
    R_X86_64_NONE      = 0,
    R_X86_64_64        = 1,
    R_X86_64_PC32      = 2,
    R_X86_64_PLT32     = 4,
    R_X86_64_GOTPCREL  = 9,
    R_X86_64_32        = 10,
    R_X86_64_32S       = 11,
    R_X86_64_REX_GOTPCRELX = 42
};

// Target kind for relocation (symbol vs rodata/data/bss section offset)
enum RelocTargetKind : uint8_t {
    REL_SYM    = 0, // sym_id is TU symbol index
    REL_RODATA = 1, // sym_id is byte offset inside TU's .rodata
    REL_DATA   = 2, // sym_id is byte offset inside TU's .data
    REL_BSS    = 3  // sym_id is byte offset inside TU's .bss
};

struct RelocRec {
    uint32_t offset;      // byte offset within function code (or .data / custom section)
    uint32_t target_id;   // sym_id or section offset
    int32_t  addend;
    uint8_t  type;        // ElfRelocType
    uint8_t  target_kind; // RelocTargetKind
    uint8_t  src_sec;     // 0/.data=default, >=5 = custom section index (section - 5)
    uint8_t  pad;
};

struct X64Asm {
    uint8_t*  buf;
    uint32_t  pos;
    uint32_t  cap;
    RelocRec* relocs;
    uint32_t  num_relocs;
    uint32_t  max_relocs;
    bool      overflow;

    GPUCC_INLINE void emit8(uint8_t b) {
        if (pos < cap) buf[pos] = b;
        else overflow = true;
        pos++;
    }
    GPUCC_INLINE void set_next_seg(uint8_t seg) {
        if (seg == 1) emit8(0x65);
        else if (seg == 2) emit8(0x64);
    }
    GPUCC_INLINE void emit16(uint16_t v) {
        emit8((uint8_t)(v & 0xFF));
        emit8((uint8_t)((v >> 8) & 0xFF));
    }
    GPUCC_INLINE void emit32(uint32_t v) {
        emit8((uint8_t)(v & 0xFF));
        emit8((uint8_t)((v >> 8) & 0xFF));
        emit8((uint8_t)((v >> 16) & 0xFF));
        emit8((uint8_t)((v >> 24) & 0xFF));
    }
    GPUCC_INLINE void emit64(uint64_t v) {
        emit32((uint32_t)(v & 0xFFFFFFFFULL));
        emit32((uint32_t)(v >> 32));
    }
    GPUCC_INLINE void patch32(uint32_t at, uint32_t v) {
        if (at + 4 <= cap) {
            buf[at]     = (uint8_t)(v & 0xFF);
            buf[at + 1] = (uint8_t)((v >> 8) & 0xFF);
            buf[at + 2] = (uint8_t)((v >> 16) & 0xFF);
            buf[at + 3] = (uint8_t)((v >> 24) & 0xFF);
        }
    }
    GPUCC_INLINE bool try_get_single_imm(uint32_t, int64_t&) const { return false; }
    GPUCC_INLINE bool try_pop_rax_load(uint32_t) { return false; }
    GPUCC_INLINE void add_reloc(uint32_t off, uint32_t target_id, int32_t addend, uint8_t type, uint8_t tkind) {
        if (num_relocs < max_relocs) {
            relocs[num_relocs] = {off, target_id, addend, type, tkind};
        } else {
            overflow = true;
        }
        num_relocs++;
    }

    GPUCC_INLINE void rex(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if (v != 0x40) emit8(v);
    }
    GPUCC_INLINE void rex_force(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        emit8(v);
    }
    GPUCC_INLINE void modrm(uint8_t mod, uint8_t reg, uint8_t rm) {
        emit8((uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
    }
    GPUCC_INLINE void sib(uint8_t scale, uint8_t idx, uint8_t base) {
        emit8((uint8_t)((scale << 6) | ((idx & 7) << 3) | (base & 7)));
    }

    // Emit ModR/M (+ SIB if RSP/R12) + disp for [base + disp]
    GPUCC_INLINE void emit_mem_disp(uint8_t reg_field, uint8_t base, int32_t disp) {
        uint8_t b3 = base & 7;
        if (disp == 0 && b3 != 5) { // RBP/R13 require disp8=0
            modrm(0, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
        } else if (disp >= -128 && disp <= 127) {
            modrm(1, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit8((uint8_t)(int8_t)disp);
        } else {
            modrm(2, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit32((uint32_t)disp);
        }
    }

    // ---- Basic control / stack ----
    GPUCC_INLINE void nop() { emit8(0x90); }
    GPUCC_INLINE void ud2() { emit8(0x0F); emit8(0x0B); }
    GPUCC_INLINE void asm_barrier() {}
    GPUCC_INLINE void inline_asm(uint32_t, uint32_t) {}
    GPUCC_INLINE void clabel(uint32_t, uint32_t, uint32_t = 0) {}
    GPUCC_INLINE void ret() { emit8(0xC3); }
    GPUCC_INLINE void leave() { emit8(0xC9); }
    GPUCC_INLINE void push(uint8_t r) { if (r >= 8) emit8(0x41); emit8(0x50 + (r & 7)); }
    GPUCC_INLINE void pop(uint8_t r)  { if (r >= 8) emit8(0x41); emit8(0x58 + (r & 7)); }

    // ---- Data movement ----
    GPUCC_INLINE void mov_rr64(uint8_t dst, uint8_t src) {
        rex(true, src, 0, dst); emit8(0x89); modrm(3, src, dst);
    }
    GPUCC_INLINE void mov_rr32(uint8_t dst, uint8_t src) {
        rex(false, src, 0, dst); emit8(0x89); modrm(3, src, dst);
    }
    GPUCC_INLINE void mov_ri64(uint8_t dst, uint64_t imm) {
        if (imm == 0) {
            // xor r32, r32 (zero-extends to 64-bit!)
            rex(false, dst, 0, dst); emit8(0x31); modrm(3, dst, dst);
        } else if (imm <= 0x7FFFFFFFULL) {
            // mov r32, imm32 (zero-extends!)
            rex(false, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit32((uint32_t)imm);
        } else if ((int64_t)imm >= -2147483648LL && (int64_t)imm <= 2147483647LL) {
            // mov r/m64, sign-ext imm32
            rex(true, 0, 0, dst); emit8(0xC7); modrm(3, 0, dst); emit32((uint32_t)(int32_t)imm);
        } else {
            rex(true, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit64(imm);
        }
    }
    GPUCC_INLINE void mov_ri32(uint8_t dst, uint32_t imm) {
        if (imm == 0) { rex(false, dst, 0, dst); emit8(0x31); modrm(3, dst, dst); }
        else { rex(false, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit32(imm); }
    }

    // Loads from [base + disp]
    GPUCC_INLINE void mov_rm64(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x8B); emit_mem_disp(dst, base, disp);
    }
    GPUCC_INLINE void mov_rm32(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x8B); emit_mem_disp(dst, base, disp);
    }
    GPUCC_INLINE void movsxd_rm(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x63); emit_mem_disp(dst, base, disp);
    }
    GPUCC_INLINE void movsx_rm8(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x0F); emit8(0xBE); emit_mem_disp(dst, base, disp);
    }
    GPUCC_INLINE void movzx_rm8(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x0F); emit8(0xB6); emit_mem_disp(dst, base, disp);
    }
    GPUCC_INLINE void movsx_rm16(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x0F); emit8(0xBF); emit_mem_disp(dst, base, disp);
    }
    GPUCC_INLINE void movzx_rm16(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x0F); emit8(0xB7); emit_mem_disp(dst, base, disp);
    }

    // Stores to [base + disp]
    GPUCC_INLINE void mov_mr64(uint8_t base, int32_t disp, uint8_t src) {
        rex(true, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    GPUCC_INLINE void mov_mr32(uint8_t base, int32_t disp, uint8_t src) {
        rex(false, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    GPUCC_INLINE void mov_mr16(uint8_t base, int32_t disp, uint8_t src) {
        emit8(0x66); rex(false, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    GPUCC_INLINE void mov_mr8(uint8_t base, int32_t disp, uint8_t src) {
        if (src >= 4 || base >= 8) rex_force(false, src, 0, base);
        emit8(0x88); emit_mem_disp(src, base, disp);
    }

    // Register sign/zero extensions
    GPUCC_INLINE void movsx_rr8(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xBE); modrm(3, dst, src);
    }
    GPUCC_INLINE void movzx_rr8(uint8_t dst, uint8_t src) {
        if (src >= 4 || dst >= 8) rex_force(false, dst, 0, src);
        emit8(0x0F); emit8(0xB6); modrm(3, dst, src);
    }
    GPUCC_INLINE void movsx_rr16(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xBF); modrm(3, dst, src);
    }
    GPUCC_INLINE void movzx_rr16(uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src); emit8(0x0F); emit8(0xB7); modrm(3, dst, src);
    }
    GPUCC_INLINE void movsxd_rr(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x63); modrm(3, dst, src);
    }

    // LEA
    GPUCC_INLINE void lea(uint8_t dst, uint8_t base, int32_t disp, uint32_t = 0) {
        rex(true, dst, 0, base); emit8(0x8D); emit_mem_disp(dst, base, disp);
    }
    // RIP-relative LEA (for local symbols / .rodata / .data / .bss)
    GPUCC_INLINE void lea_rip_reloc(uint8_t dst, uint32_t target_id, int32_t addend, uint8_t tkind) {
        rex(true, dst, 0, 0); emit8(0x8D); modrm(0, dst, 5);
        add_reloc(pos, target_id, addend - 4, R_X86_64_PC32, tkind);
        emit32(0);
    }
    // RIP-relative GOT load (PIE-safe address of external symbol!)
    GPUCC_INLINE void mov_rip_got(uint8_t dst, uint32_t sym_id) {
        rex(true, dst, 0, 0); emit8(0x8B); modrm(0, dst, 5);
        add_reloc(pos, sym_id, -4, R_X86_64_GOTPCREL, REL_SYM);
        emit32(0);
    }
    // -mcmodel=kernel absolute sign-extended 32-bit symbol address: `movq $sym, %dst` (R_X86_64_32S)
    GPUCC_INLINE void mov_sym_32s(uint8_t dst, uint32_t sym_id) {
        rex(true, 0, 0, dst); emit8(0xC7); modrm(3, 0, dst);
        add_reloc(pos, sym_id, 0, R_X86_64_32S, REL_SYM);
        emit32(0);
    }

    // ---- Integer ALU (64-bit & 32-bit) ----
    GPUCC_INLINE void alu_rr64(uint8_t op, uint8_t dst, uint8_t src) {
        rex(true, src, 0, dst); emit8(op); modrm(3, src, dst);
    }
    GPUCC_INLINE void alu_rr32(uint8_t op, uint8_t dst, uint8_t src) {
        rex(false, src, 0, dst); emit8(op); modrm(3, src, dst);
    }
    GPUCC_INLINE void alu_ri64(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }
    GPUCC_INLINE void alu_ri32(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(false, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }

    GPUCC_INLINE void add_rr64(uint8_t d, uint8_t s) { alu_rr64(0x01, d, s); }
    GPUCC_INLINE void sub_rr64(uint8_t d, uint8_t s) { alu_rr64(0x29, d, s); }
    GPUCC_INLINE void and_rr64(uint8_t d, uint8_t s) { alu_rr64(0x21, d, s); }
    GPUCC_INLINE void or_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x09, d, s); }
    GPUCC_INLINE void xor_rr64(uint8_t d, uint8_t s) { alu_rr64(0x31, d, s); }
    GPUCC_INLINE void cmp_rr64(uint8_t d, uint8_t s) { alu_rr64(0x39, d, s); }
    GPUCC_INLINE void test_rr64(uint8_t d, uint8_t s){ alu_rr64(0x85, d, s); }

    GPUCC_INLINE void add_rr32(uint8_t d, uint8_t s) { alu_rr32(0x01, d, s); }
    GPUCC_INLINE void sub_rr32(uint8_t d, uint8_t s) { alu_rr32(0x29, d, s); }
    GPUCC_INLINE void and_rr32(uint8_t d, uint8_t s) { alu_rr32(0x21, d, s); }
    GPUCC_INLINE void or_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x09, d, s); }
    GPUCC_INLINE void xor_rr32(uint8_t d, uint8_t s) { alu_rr32(0x31, d, s); }
    GPUCC_INLINE void cmp_rr32(uint8_t d, uint8_t s) { alu_rr32(0x39, d, s); }
    GPUCC_INLINE void test_rr32(uint8_t d, uint8_t s){ alu_rr32(0x85, d, s); }

    GPUCC_INLINE void add_ri64(uint8_t d, int32_t imm) { alu_ri64(0, d, imm); }
    GPUCC_INLINE void or_ri64(uint8_t d, int32_t imm)  { alu_ri64(1, d, imm); }
    GPUCC_INLINE void and_ri64(uint8_t d, int32_t imm) { alu_ri64(4, d, imm); }
    GPUCC_INLINE void sub_ri64(uint8_t d, int32_t imm) { alu_ri64(5, d, imm); }
    GPUCC_INLINE void xor_ri64(uint8_t d, int32_t imm) { alu_ri64(6, d, imm); }
    GPUCC_INLINE void cmp_ri64(uint8_t d, int32_t imm) { alu_ri64(7, d, imm); }
    GPUCC_INLINE void add_ri32(uint8_t d, int32_t imm) { alu_ri32(0, d, imm); }
    GPUCC_INLINE void or_ri32(uint8_t d, int32_t imm)  { alu_ri32(1, d, imm); }
    GPUCC_INLINE void and_ri32(uint8_t d, int32_t imm) { alu_ri32(4, d, imm); }
    GPUCC_INLINE void sub_ri32(uint8_t d, int32_t imm) { alu_ri32(5, d, imm); }
    GPUCC_INLINE void xor_ri32(uint8_t d, int32_t imm) { alu_ri32(6, d, imm); }
    GPUCC_INLINE void cmp_ri32(uint8_t d, int32_t imm) { alu_ri32(7, d, imm); }

    GPUCC_INLINE void imul_rr64(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xAF); modrm(3, dst, src);
    }
    GPUCC_INLINE void imul_rr32(uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src); emit8(0x0F); emit8(0xAF); modrm(3, dst, src);
    }
    GPUCC_INLINE void imul_rri64(uint8_t dst, uint8_t src, int32_t imm) {
        rex(true, dst, 0, src);
        if (imm >= -128 && imm <= 127) { emit8(0x6B); modrm(3, dst, src); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x69); modrm(3, dst, src); emit32((uint32_t)imm); }
    }

    GPUCC_INLINE void cqo() { emit8(0x48); emit8(0x99); }
    GPUCC_INLINE void cdq() { emit8(0x99); }
    GPUCC_INLINE void idiv64(uint8_t r) { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 7, r); }
    GPUCC_INLINE void div64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 6, r); }
    GPUCC_INLINE void mul64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 4, r); }
    GPUCC_INLINE void idiv32(uint8_t r) { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 7, r); }
    GPUCC_INLINE void div32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 6, r); }
    GPUCC_INLINE void neg64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 3, r); }
    GPUCC_INLINE void not64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 2, r); }
    GPUCC_INLINE void neg32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 3, r); }
    GPUCC_INLINE void not32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 2, r); }

    // Shifts by CL or imm8
    GPUCC_INLINE void shift_cl64(uint8_t ext, uint8_t d) { rex(true, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    GPUCC_INLINE void shift_cl32(uint8_t ext, uint8_t d) { rex(false, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    GPUCC_INLINE void shift_i64(uint8_t ext, uint8_t d, uint8_t imm) { rex(true, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    GPUCC_INLINE void shift_i32(uint8_t ext, uint8_t d, uint8_t imm) { rex(false, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    GPUCC_INLINE void shl_cl64(uint8_t d) { shift_cl64(4, d); }
    GPUCC_INLINE void shr_cl64(uint8_t d) { shift_cl64(5, d); }
    GPUCC_INLINE void sar_cl64(uint8_t d) { shift_cl64(7, d); }
    GPUCC_INLINE void shl_cl32(uint8_t d) { shift_cl32(4, d); }
    GPUCC_INLINE void shr_cl32(uint8_t d) { shift_cl32(5, d); }
    GPUCC_INLINE void sar_cl32(uint8_t d) { shift_cl32(7, d); }
    GPUCC_INLINE void shl_i64(uint8_t d, uint8_t i) { shift_i64(4, d, i); }
    GPUCC_INLINE void shr_i64(uint8_t d, uint8_t i) { shift_i64(5, d, i); }
    GPUCC_INLINE void sar_i64(uint8_t d, uint8_t i) { shift_i64(7, d, i); }

    // SetCC + zero extend to RAX/dst
    GPUCC_INLINE void setcc(uint8_t cc, uint8_t dst) {
        if (dst >= 4) rex_force(false, 0, 0, dst);
        emit8(0x0F); emit8(0x90 + cc); modrm(3, 0, dst);
        movzx_rr8(dst, dst);
    }

    // ---- Branches & Calls ----
    // Returns patch offset of the 32-bit displacement
    GPUCC_INLINE uint32_t jmp_rel32(int32_t disp = 0) {
        emit8(0xE9); uint32_t at = pos; emit32((uint32_t)disp); return at;
    }
    GPUCC_INLINE uint32_t jcc_rel32(uint8_t cc, int32_t disp = 0) {
        emit8(0x0F); emit8(0x80 + cc); uint32_t at = pos; emit32((uint32_t)disp); return at;
    }
    GPUCC_INLINE void patch_branch(uint32_t disp_at, uint32_t target_pos) {
        int32_t rel = (int32_t)target_pos - (int32_t)(disp_at + 4);
        patch32(disp_at, (uint32_t)rel);
    }
    GPUCC_INLINE void call_sym(uint32_t sym_id) {
        emit8(0xE8);
        add_reloc(pos, sym_id, -4, R_X86_64_PLT32, REL_SYM);
        emit32(0);
    }
    GPUCC_INLINE void call_r64(uint8_t r) {
        rex(false, 0, 0, r); emit8(0xFF); modrm(3, 2, r);
    }

    // Block memory copy / fill (uses RDI, RSI, RCX)
    GPUCC_INLINE void rep_movsb() { emit8(0xF3); emit8(0xA4); }
    GPUCC_INLINE void rep_stosb() { emit8(0xF3); emit8(0xAA); }

    // Bit builtins
    GPUCC_INLINE void bswap32(uint8_t r) { rex(false, 0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    GPUCC_INLINE void bswap64(uint8_t r) { rex(true,  0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    GPUCC_INLINE void bsr32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    GPUCC_INLINE void bsr64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    GPUCC_INLINE void bsf32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    GPUCC_INLINE void bsf64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    GPUCC_INLINE void popcnt32(uint8_t d, uint8_t s) { emit8(0xF3); rex(false, d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }
    GPUCC_INLINE void popcnt64(uint8_t d, uint8_t s) { emit8(0xF3); rex(true,  d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }

    // ---- SSE2 Scalar Floating Point (float = 0xF3, double = 0xF2) ----
    GPUCC_INLINE void sse_rr(uint8_t pfx, uint8_t op, uint8_t dst, uint8_t src) {
        if (pfx) emit8(pfx);
        rex(false, dst, 0, src); emit8(0x0F); emit8(op); modrm(3, dst, src);
    }
    GPUCC_INLINE void movsd_rr(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x10, d, s); }
    GPUCC_INLINE void movss_rr(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x10, d, s); }
    GPUCC_INLINE void movsd_xm(uint8_t d, uint8_t base, int32_t disp) {
        emit8(0xF2); rex(false, d, 0, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp);
    }
    GPUCC_INLINE void movsd_mx(uint8_t base, int32_t disp, uint8_t s) {
        emit8(0xF2); rex(false, s, 0, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp);
    }
    GPUCC_INLINE void movss_xm(uint8_t d, uint8_t base, int32_t disp) {
        emit8(0xF3); rex(false, d, 0, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp);
    }
    GPUCC_INLINE void movss_mx(uint8_t base, int32_t disp, uint8_t s) {
        emit8(0xF3); rex(false, s, 0, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp);
    }
    GPUCC_INLINE void movq_xr(uint8_t xd, uint8_t rs) {
        emit8(0x66); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs);
    }
    GPUCC_INLINE void movq_rx(uint8_t rd, uint8_t xs) {
        emit8(0x66); rex(true, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd);
    }
    GPUCC_INLINE void movd_xr(uint8_t xd, uint8_t rs) {
        emit8(0x66); rex(false, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs);
    }
    GPUCC_INLINE void movd_rx(uint8_t rd, uint8_t xs) {
        emit8(0x66); rex(false, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd);
    }
    GPUCC_INLINE void addsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x58, d, s); }
    GPUCC_INLINE void subsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5C, d, s); }
    GPUCC_INLINE void mulsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x59, d, s); }
    GPUCC_INLINE void divsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5E, d, s); }
    GPUCC_INLINE void addss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x58, d, s); }
    GPUCC_INLINE void subss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5C, d, s); }
    GPUCC_INLINE void mulss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x59, d, s); }
    GPUCC_INLINE void divss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5E, d, s); }
    GPUCC_INLINE void ucomisd(uint8_t d, uint8_t s) { sse_rr(0x66, 0x2E, d, s); }
    GPUCC_INLINE void ucomiss(uint8_t d, uint8_t s) { sse_rr(0x00, 0x2E, d, s); }
    GPUCC_INLINE void pxor_xx(uint8_t d, uint8_t s) { sse_rr(0x66, 0xEF, d, s); }
    GPUCC_INLINE void cvtss2sd(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5A, d, s); }
    GPUCC_INLINE void cvtsd2ss(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5A, d, s); }
    GPUCC_INLINE void cvtsi2sd64(uint8_t xd, uint8_t rs) {
        emit8(0xF2); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs);
    }
    GPUCC_INLINE void cvtsi2ss64(uint8_t xd, uint8_t rs) {
        emit8(0xF3); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs);
    }
    GPUCC_INLINE void cvttsd2si64(uint8_t rd, uint8_t xs) {
        emit8(0xF2); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs);
    }
    GPUCC_INLINE void cvttss2si64(uint8_t rd, uint8_t xs) {
        emit8(0xF3); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs);
    }
    GPUCC_INLINE void raw_bytes(const uint8_t* b, uint8_t n) {
        for (uint8_t i = 0; i < n; i++) emit8(b[i]);
    }
};
