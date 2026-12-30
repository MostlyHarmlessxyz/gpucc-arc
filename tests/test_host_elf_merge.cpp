#include "host_elf_merge.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace host_elf;

static void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// Build a minimal valid ELF64 relocatable object (.o) with:
//   0: SHT_NULL
//   1: .text (PROGBITS, 16 bytes)
//   2: .symtab (SYMTAB, link=3)
//   3: .strtab (STRTAB)
//   4: .shstrtab (STRTAB)
//   5: .bss (NOBITS, nobits_size bytes, optional if include_bss)
//   6: .rela.text (RELA, info=1, link=2, optional if include_rela)
struct MinimalElf {
    std::vector<uint8_t> buf;
    uint64_t shoff = 0;
    uint64_t symtab_off = 0;
    uint64_t strtab_off = 0;
    uint64_t shstrtab_off = 0;
    uint16_t nsh = 0;
};

static MinimalElf make_valid_elf(
    const char* def_sym_name,
    const char* undef_sym_name = nullptr,
    bool include_bss = false,
    bool include_rela = false,
    uint16_t extra_reserved_shndx = 0)
{
    MinimalElf m;
    auto& b = m.buf;
    b.resize(sizeof(Elf64_Ehdr), 0);

    auto append = [&](const void* p, size_t n) -> uint64_t {
        uint64_t off = b.size();
        b.resize(off + n);
        if (n) memcpy(b.data() + off, p, n);
        return off;
    };

    // 1. .text
    uint8_t text_bytes[16] = {
        0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90
    };
    uint64_t text_off = append(text_bytes, sizeof(text_bytes));

    // Build .strtab
    std::string strtab;
    strtab.push_back('\0');
    auto add_str = [&](const char* s) -> uint32_t {
        uint32_t off = (uint32_t)strtab.size();
        strtab.append(s);
        strtab.push_back('\0');
        return off;
    };

    std::vector<Elf64_Sym> syms;
    syms.push_back(Elf64_Sym{}); // STN_UNDEF

    // Defined global symbol in .text
    Elf64_Sym def_s{};
    def_s.st_name = add_str(def_sym_name);
    def_s.st_info = (uint8_t)((M_STB_GLOBAL << 4) | 2); // STT_FUNC
    def_s.st_shndx = 1; // .text
    def_s.st_value = 0;
    def_s.st_size = 6;
    syms.push_back(def_s);

    // Optional undefined symbol
    uint32_t undef_sym_idx = 0;
    if (undef_sym_name) {
        Elf64_Sym us{};
        us.st_name = add_str(undef_sym_name);
        us.st_info = (uint8_t)((M_STB_GLOBAL << 4) | 0);
        us.st_shndx = M_SHN_UNDEF;
        undef_sym_idx = (uint32_t)syms.size();
        syms.push_back(us);
    }

    // Optional reserved-shndx symbol (e.g. SHN_ABS = 0xfff1, SHN_COMMON = 0xfff2)
    if (extra_reserved_shndx) {
        Elf64_Sym rs{};
        rs.st_name = add_str("reserved_sym");
        rs.st_info = (uint8_t)((M_STB_GLOBAL << 4) | 1);
        rs.st_shndx = extra_reserved_shndx;
        rs.st_value = 0x1234;
        rs.st_size = 8;
        syms.push_back(rs);
    }

    m.symtab_off = append(syms.data(), syms.size() * sizeof(Elf64_Sym));
    m.strtab_off = append(strtab.data(), strtab.size());

    // Build .shstrtab
    std::string shstrtab;
    shstrtab.push_back('\0');
    auto add_shstr = [&](const char* s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(s);
        shstrtab.push_back('\0');
        return off;
    };
    uint32_t nm_text = add_shstr(".text");
    uint32_t nm_symtab = add_shstr(".symtab");
    uint32_t nm_strtab = add_shstr(".strtab");
    uint32_t nm_shstrtab = add_shstr(".shstrtab");
    uint32_t nm_bss = include_bss ? add_shstr(".bss") : 0;
    uint32_t nm_rela = include_rela ? add_shstr(".rela.text") : 0;

    m.shstrtab_off = append(shstrtab.data(), shstrtab.size());

    uint64_t rela_off = 0;
    Elf64_Rela rela{};
    if (include_rela) {
        rela.r_offset = 1;
        rela.r_info = ((uint64_t)(undef_sym_idx ? undef_sym_idx : 1u) << 32) | 2u;
        rela.r_addend = -4;
        rela_off = append(&rela, sizeof(rela));
    }

    std::vector<Elf64_Shdr> shdrs;
    shdrs.push_back(Elf64_Shdr{}); // 0: SHT_NULL

    Elf64_Shdr s_text{};
    s_text.sh_name = nm_text;
    s_text.sh_type = M_SHT_PROGBITS;
    s_text.sh_flags = M_SHF_ALLOC | M_SHF_EXECINSTR;
    s_text.sh_offset = text_off;
    s_text.sh_size = sizeof(text_bytes);
    s_text.sh_addralign = 16;
    shdrs.push_back(s_text); // 1

    Elf64_Shdr s_symtab{};
    s_symtab.sh_name = nm_symtab;
    s_symtab.sh_type = M_SHT_SYMTAB;
    s_symtab.sh_offset = m.symtab_off;
    s_symtab.sh_size = syms.size() * sizeof(Elf64_Sym);
    s_symtab.sh_link = 3;
    s_symtab.sh_info = 1;
    s_symtab.sh_addralign = 8;
    s_symtab.sh_entsize = sizeof(Elf64_Sym);
    shdrs.push_back(s_symtab); // 2

    Elf64_Shdr s_strtab{};
    s_strtab.sh_name = nm_strtab;
    s_strtab.sh_type = M_SHT_STRTAB;
    s_strtab.sh_offset = m.strtab_off;
    s_strtab.sh_size = strtab.size();
    s_strtab.sh_addralign = 1;
    shdrs.push_back(s_strtab); // 3

    Elf64_Shdr s_shstrtab{};
    s_shstrtab.sh_name = nm_shstrtab;
    s_shstrtab.sh_type = M_SHT_STRTAB;
    s_shstrtab.sh_offset = m.shstrtab_off;
    s_shstrtab.sh_size = shstrtab.size();
    s_shstrtab.sh_addralign = 1;
    shdrs.push_back(s_shstrtab); // 4

    if (include_bss) {
        Elf64_Shdr s_bss{};
        s_bss.sh_name = nm_bss;
        s_bss.sh_type = M_SHT_NOBITS;
        s_bss.sh_flags = M_SHF_ALLOC | M_SHF_WRITE;
        s_bss.sh_offset = b.size(); // valid NOBITS: size > remaining file bytes
        s_bss.sh_size = 65536;
        s_bss.sh_addralign = 16;
        shdrs.push_back(s_bss);
    }

    if (include_rela) {
        Elf64_Shdr s_rela{};
        s_rela.sh_name = nm_rela;
        s_rela.sh_type = M_SHT_RELA;
        s_rela.sh_flags = M_SHF_INFO_LINK;
        s_rela.sh_offset = rela_off;
        s_rela.sh_size = sizeof(Elf64_Rela);
        s_rela.sh_link = 2;
        s_rela.sh_info = 1;
        s_rela.sh_addralign = 8;
        s_rela.sh_entsize = sizeof(Elf64_Rela);
        shdrs.push_back(s_rela);
    }

    m.nsh = (uint16_t)shdrs.size();
    m.shoff = append(shdrs.data(), shdrs.size() * sizeof(Elf64_Shdr));

    Elf64_Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2; eh.e_ident[5] = 1; eh.e_ident[6] = 1;
    eh.e_type = 1;
    eh.e_machine = 62;
    eh.e_version = 1;
    eh.e_shoff = m.shoff;
    eh.e_ehsize = sizeof(Elf64_Ehdr);
    eh.e_shentsize = sizeof(Elf64_Shdr);
    eh.e_shnum = m.nsh;
    eh.e_shstrndx = 4;
    memcpy(b.data(), &eh, sizeof(eh));
    return m;
}

static Elf64_Ehdr* ehdr_of(std::vector<uint8_t>& buf) {
    return reinterpret_cast<Elf64_Ehdr*>(buf.data());
}

static Elf64_Shdr* shdrs_of(std::vector<uint8_t>& buf, uint64_t shoff) {
    return reinterpret_cast<Elf64_Shdr*>(buf.data() + shoff);
}

int main() {
    auto valid_a = make_valid_elf("func_a", "func_b", /*include_bss=*/true, /*include_rela=*/true, /*extra_reserved_shndx=*/0xfff1);
    auto valid_b = make_valid_elf("func_b", nullptr, /*include_bss=*/true, /*include_rela=*/false, /*extra_reserved_shndx=*/0xfff2);

    // 0. Baseline valid merge (including NOBITS .bss with sh_size > file size, relas, and reserved shndx)
    {
        std::vector<uint8_t> out;
        check(merge_elf64_objs(valid_a.buf.data(), valid_a.buf.size(),
                               valid_b.buf.data(), valid_b.buf.size(), out),
              "valid merge should succeed");
        ParsedElf merged;
        check(merged.parse(out.data(), out.size()), "merged output should parse cleanly");
        bool saw_abs = false, saw_common = false, saw_bss = false;
        for (uint32_t i = 1; i < merged.nsh; i++) {
            if (strcmp(merged.sec_name(i), ".bss") == 0 && merged.sh[i].sh_type == M_SHT_NOBITS) {
                saw_bss = (merged.sh[i].sh_size == 131072);
            }
        }
        for (uint32_t i = 1; i < merged.nsyms; i++) {
            if (merged.syms[i].st_shndx == 0xfff1) saw_abs = true;
            if (merged.syms[i].st_shndx == 0xfff2) saw_common = true;
        }
        check(saw_bss, "merged .bss NOBITS size should be preserved");
        check(saw_abs, "SHN_ABS symbol should be preserved");
        check(saw_common, "SHN_COMMON symbol should be preserved");
    }

    // 1. Out-of-bounds section offset/size
    {
        auto bad = make_valid_elf("func_a");
        auto* sh = shdrs_of(bad.buf, bad.shoff);
        sh[1].sh_offset = 0x10000;
        sh[1].sh_size = 64;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bad.buf.data(), bad.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "out-of-bounds section offset/size must fail");
    }

    // 1b. Integer overflow in sh_offset + sh_size
    {
        auto bad = make_valid_elf("func_a");
        auto* sh = shdrs_of(bad.buf, bad.shoff);
        sh[1].sh_offset = UINT64_MAX - 8;
        sh[1].sh_size = 16;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bad.buf.data(), bad.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "overflowing sh_offset + sh_size must fail");
    }

    // 2. Integer overflow in e_shoff + e_shnum * sizeof(Elf64_Shdr)
    {
        auto bad = make_valid_elf("func_a");
        auto* eh = ehdr_of(bad.buf);
        eh->e_shnum = 2;
        eh->e_shstrndx = 1;
        eh->e_shoff = UINT64_MAX - sizeof(Elf64_Shdr) + 1;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bad.buf.data(), bad.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "integer overflow in e_shoff must fail");
    }

    // 2b. Invalid e_shentsize and e_shnum == 0
    {
        auto bad = make_valid_elf("func_a");
        ehdr_of(bad.buf)->e_shentsize = 0;
        ParsedElf p;
        check(!p.parse(bad.buf.data(), bad.buf.size()), "e_shentsize == 0 must fail");

        auto bad2 = make_valid_elf("func_a");
        ehdr_of(bad2.buf)->e_shentsize = sizeof(Elf64_Shdr) - 1;
        check(!p.parse(bad2.buf.data(), bad2.buf.size()), "mismatched e_shentsize must fail");

        auto bad3 = make_valid_elf("func_a");
        ehdr_of(bad3.buf)->e_shnum = 0;
        check(!p.parse(bad3.buf.data(), bad3.buf.size()), "e_shnum == 0 must fail");
    }

    // 3a. Out-of-bounds symbol st_shndx (< M_SHN_LORESERVE) in A
    {
        auto bad = make_valid_elf("func_a");
        auto* syms = reinterpret_cast<Elf64_Sym*>(bad.buf.data() + bad.symtab_off);
        syms[1].st_shndx = 0x1000;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bad.buf.data(), bad.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "out-of-bounds st_shndx in A must fail");
    }

    // 3b. Out-of-bounds symbol st_shndx (< M_SHN_LORESERVE) in B upgraded from A SHN_UNDEF (L409)
    {
        auto bad_b = make_valid_elf("func_b");
        auto* syms = reinterpret_cast<Elf64_Sym*>(bad_b.buf.data() + bad_b.symtab_off);
        syms[1].st_shndx = 0x1000;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(valid_a.buf.data(), valid_a.buf.size(),
                                bad_b.buf.data(), bad_b.buf.size(), out),
              "out-of-bounds st_shndx in B (via A UNDEF upgrade) must fail");
    }

    // 3c. Out-of-bounds symbol st_shndx (< M_SHN_LORESERVE) in B only (L475)
    {
        auto a_only = make_valid_elf("func_a");
        auto bad_b = make_valid_elf("only_in_b");
        auto* syms = reinterpret_cast<Elf64_Sym*>(bad_b.buf.data() + bad_b.symtab_off);
        syms[1].st_shndx = 0x1000;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(a_only.buf.data(), a_only.buf.size(),
                                bad_b.buf.data(), bad_b.buf.size(), out),
              "out-of-bounds st_shndx in B only must fail");
    }

    // 4. Unterminated .strtab at end of buffer
    {
        auto bad = make_valid_elf("func_a");
        uint64_t new_off = bad.buf.size();
        bad.buf.push_back('A');
        bad.buf.push_back('B');
        bad.buf.push_back('C');
        bad.buf.push_back('D');
        auto* sh = shdrs_of(bad.buf, bad.shoff);
        sh[3].sh_offset = new_off;
        sh[3].sh_size = 4;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bad.buf.data(), bad.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "unterminated .strtab must fail");
    }

    // 4b. Unterminated .shstrtab at end of buffer
    {
        auto bad = make_valid_elf("func_a");
        uint64_t new_off = bad.buf.size();
        bad.buf.push_back('.');
        bad.buf.push_back('t');
        bad.buf.push_back('x');
        bad.buf.push_back('t');
        auto* sh = shdrs_of(bad.buf, bad.shoff);
        sh[4].sh_offset = new_off;
        sh[4].sh_size = 4;
        ParsedElf p;
        check(!p.parse(bad.buf.data(), bad.buf.size()), "unterminated .shstrtab must fail");
    }

    // 4c. Empty or NOBITS .shstrtab / .strtab
    {
        ParsedElf p;
        auto bad1 = make_valid_elf("func_a");
        shdrs_of(bad1.buf, bad1.shoff)[4].sh_size = 0;
        check(!p.parse(bad1.buf.data(), bad1.buf.size()), "empty .shstrtab must fail");

        auto bad2 = make_valid_elf("func_a");
        shdrs_of(bad2.buf, bad2.shoff)[4].sh_type = M_SHT_NOBITS;
        check(!p.parse(bad2.buf.data(), bad2.buf.size()), "NOBITS .shstrtab must fail");

        auto bad3 = make_valid_elf("func_a");
        shdrs_of(bad3.buf, bad3.shoff)[3].sh_size = 0;
        check(!p.parse(bad3.buf.data(), bad3.buf.size()), "empty .strtab must fail");

        auto bad4 = make_valid_elf("func_a");
        shdrs_of(bad4.buf, bad4.shoff)[3].sh_type = M_SHT_NOBITS;
        check(!p.parse(bad4.buf.data(), bad4.buf.size()), "NOBITS .strtab must fail");
    }

    // 5. Out-of-bounds .rela.text section
    {
        auto bad = make_valid_elf("func_a", "func_b", false, true);
        auto* sh = shdrs_of(bad.buf, bad.shoff);
        sh[5].sh_offset = bad.buf.size() - 4;
        sh[5].sh_size = sizeof(Elf64_Rela);
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bad.buf.data(), bad.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "out-of-bounds .rela.text must fail");
    }

    // 6. Null / truncated buffers
    {
        ParsedElf p;
        check(!p.parse(nullptr, 0), "null buffer len 0 must fail");
        check(!p.parse(nullptr, 1024), "null buffer nonzero len must fail");
        uint8_t tiny[8] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
        check(!p.parse(tiny, sizeof(tiny)), "truncated header must fail");
    }

    // 7. checked_align_up64 unit tests
    {
        uint64_t res = 0;
        check(checked_align_up64(13, 0, res) && res == 13, "al=0 should preserve value");
        check(checked_align_up64(13, 1, res) && res == 13, "al=1 should preserve value");
        check(checked_align_up64(13, 16, res) && res == 16, "al=16 should round up");
        check(checked_align_up64(16, 16, res) && res == 16, "aligned value should remain unchanged");
        check(checked_align_up64(UINT64_MAX - 15, 16, res) && res == UINT64_MAX - 15,
              "max aligned uint64_t value should succeed");
        check(!checked_align_up64(UINT64_MAX - 14, 16, res),
              "alignment overflow past UINT64_MAX must fail");
        check(!checked_align_up64(16, 3, res), "non-power-of-two al=3 must fail");
        check(!checked_align_up64(16, UINT64_MAX, res), "non-power-of-two al=UINT64_MAX must fail");
    }

    // 8. Huge power-of-two sh_addralign must fail safely without std::bad_alloc
    {
        auto bad_b = make_valid_elf("func_b");
        shdrs_of(bad_b.buf, bad_b.shoff)[1].sh_addralign = 1ULL << 40;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(valid_a.buf.data(), valid_a.buf.size(),
                                bad_b.buf.data(), bad_b.buf.size(), out),
              "huge power-of-two sh_addralign (1<<40) in B must fail");

        auto bad_cap = make_valid_elf("func_b");
        shdrs_of(bad_cap.buf, bad_cap.shoff)[1].sh_addralign = MAX_SH_ADDRALIGN << 1;
        check(!merge_elf64_objs(valid_a.buf.data(), valid_a.buf.size(),
                                bad_cap.buf.data(), bad_cap.buf.size(), out),
              "sh_addralign above MAX_SH_ADDRALIGN must fail");

        auto bad_a = make_valid_elf("func_a");
        shdrs_of(bad_a.buf, bad_a.shoff)[1].sh_addralign = 1ULL << 40;
        check(!merge_elf64_objs(bad_a.buf.data(), bad_a.buf.size(),
                                valid_b.buf.data(), valid_b.buf.size(), out),
              "huge power-of-two sh_addralign in A must fail");
    }

    // 9. Non-power-of-two sh_addralign (3, 6, UINT64_MAX) must fail without truncating section A
    {
        const uint64_t bad_aligns[] = {3ULL, 6ULL, UINT64_MAX};
        for (uint64_t al : bad_aligns) {
            auto bad_b = make_valid_elf("func_b");
            shdrs_of(bad_b.buf, bad_b.shoff)[1].sh_addralign = al;
            std::vector<uint8_t> out;
            check(!merge_elf64_objs(valid_a.buf.data(), valid_a.buf.size(),
                                    bad_b.buf.data(), bad_b.buf.size(), out),
                  "non-power-of-two sh_addralign in B must fail");
        }
    }

    // 10. SHT_NOBITS (.bss) alignment and size addition overflow must fail
    {
        // 10a. Alignment overflow in checked_align_up64(ms.nobits_size, bal)
        auto bss_a = make_valid_elf("func_a", nullptr, /*include_bss=*/true);
        auto bss_b = make_valid_elf("func_b", nullptr, /*include_bss=*/true);
        shdrs_of(bss_a.buf, bss_a.shoff)[5].sh_size = UINT64_MAX - 8;
        shdrs_of(bss_b.buf, bss_b.shoff)[5].sh_addralign = 16;
        shdrs_of(bss_b.buf, bss_b.shoff)[5].sh_size = 16;
        std::vector<uint8_t> out;
        check(!merge_elf64_objs(bss_a.buf.data(), bss_a.buf.size(),
                                bss_b.buf.data(), bss_b.buf.size(), out),
              "SHT_NOBITS alignment overflow must fail");

        // 10b. Addition overflow in off + B.sh[i].sh_size
        shdrs_of(bss_a.buf, bss_a.shoff)[5].sh_size = UINT64_MAX - 15; // already 16-byte aligned
        shdrs_of(bss_b.buf, bss_b.shoff)[5].sh_size = 32;
        check(!merge_elf64_objs(bss_a.buf.data(), bss_a.buf.size(),
                                bss_b.buf.data(), bss_b.buf.size(), out),
              "SHT_NOBITS size addition overflow must fail");

        // 10c. Huge sh_addralign on SHT_NOBITS
        auto bss_b_huge = make_valid_elf("func_b", nullptr, /*include_bss=*/true);
        shdrs_of(bss_b_huge.buf, bss_b_huge.shoff)[5].sh_addralign = 1ULL << 40;
        check(!merge_elf64_objs(valid_a.buf.data(), valid_a.buf.size(),
                                bss_b_huge.buf.data(), bss_b_huge.buf.size(), out),
              "SHT_NOBITS huge sh_addralign must fail");
    }

    // 11. Valid standard alignments (0, 1, 16, 64, 4096, MAX_SH_ADDRALIGN) must merge cleanly
    {
        const uint64_t valid_aligns[] = {0ULL, 1ULL, 16ULL, 64ULL, 4096ULL, MAX_SH_ADDRALIGN};
        for (uint64_t al : valid_aligns) {
            auto obj_a = make_valid_elf("func_a");
            auto obj_b = make_valid_elf("func_b");
            shdrs_of(obj_a.buf, obj_a.shoff)[1].sh_addralign = (al == 0 ? 0 : 16);
            shdrs_of(obj_b.buf, obj_b.shoff)[1].sh_addralign = al;
            std::vector<uint8_t> out;
            check(merge_elf64_objs(obj_a.buf.data(), obj_a.buf.size(),
                                   obj_b.buf.data(), obj_b.buf.size(), out),
                  "valid sh_addralign merge should succeed");
            ParsedElf merged;
            check(merged.parse(out.data(), out.size()), "merged valid alignment output should parse cleanly");
            // .text has SHF_EXECINSTR so effective bal is max(al, 16); A's .text is 16 bytes
            uint64_t eff_al = (al < 16) ? 16 : al;
            uint64_t expected_b_off = eff_al; // align_up(16, eff_al) == eff_al for eff_al >= 16
            uint64_t expected_text_sz = expected_b_off + 16;
            bool saw_text = false, saw_func_b = false;
            for (uint32_t i = 1; i < merged.nsh; i++) {
                if (strcmp(merged.sec_name(i), ".text") == 0) {
                    saw_text = (merged.sh[i].sh_size == expected_text_sz &&
                                merged.sh[i].sh_addralign == eff_al);
                }
            }
            for (uint32_t i = 1; i < merged.nsyms; i++) {
                if (strcmp(merged.sym_name(i), "func_b") == 0) {
                    saw_func_b = (merged.syms[i].st_value == expected_b_off);
                }
            }
            check(saw_text, "merged .text size and sh_addralign should match expected alignment");
            check(saw_func_b, "merged func_b st_value should match aligned offset");
        }
    }

    printf("ALL host_elf_merge tests passed!\n");
    return 0;
}
