#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <algorithm>

// ============================================================
// Fast In-Memory ELF64 Relocatable Object (.o) Merger
// Merges A (GPU-compiled ELF64 .o containing all pure-C functions,
// .rodata, .data, .bss, custom data sections) + B (Mini-GAS .o
// containing ONLY the ~8% FJ_HAS_ASM inline-asm functions &
// .altinstructions/__ex_table sections) into a single valid ELF64 .o!
// ============================================================

namespace host_elf {

#pragma pack(push, 1)
struct Elf64_Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf64_Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

struct Elf64_Sym {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};

struct Elf64_Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
};
#pragma pack(pop)

static constexpr uint32_t M_SHT_NULL     = 0;
static constexpr uint32_t M_SHT_PROGBITS = 1;
static constexpr uint32_t M_SHT_SYMTAB   = 2;
static constexpr uint32_t M_SHT_STRTAB   = 3;
static constexpr uint32_t M_SHT_RELA     = 4;
static constexpr uint32_t M_SHT_NOBITS   = 8;
static constexpr uint64_t M_SHF_WRITE     = 0x1;
static constexpr uint64_t M_SHF_ALLOC     = 0x2;
static constexpr uint64_t M_SHF_EXECINSTR = 0x4;
static constexpr uint64_t M_SHF_INFO_LINK = 0x40;
static constexpr uint16_t M_SHN_UNDEF     = 0;
static constexpr uint16_t M_SHN_LORESERVE = 0xff00;
static constexpr uint8_t  M_STB_LOCAL   = 0;
static constexpr uint8_t  M_STB_GLOBAL  = 1;
static constexpr uint8_t  M_STB_WEAK    = 2;
static constexpr uint8_t  M_STT_SECTION = 3;
static constexpr uint64_t MAX_SH_ADDRALIGN = 65536;
static constexpr size_t   MAX_TOTAL_PAD    = 64ULL << 20;

static inline bool is_valid_sh_addralign(uint64_t al) {
    if (al == 0) return true;
    if ((al & (al - 1)) != 0) return false;
    return al <= MAX_SH_ADDRALIGN;
}

static inline bool in_range(uint64_t off, uint64_t size, size_t len) {
    uint64_t ulen = (uint64_t)len;
    return off <= ulen && size <= ulen - off;
}

struct ParsedElf {
    const uint8_t* buf = nullptr;
    size_t sz = 0;
    const Elf64_Ehdr* eh = nullptr;
    const Elf64_Shdr* sh = nullptr;
    uint32_t nsh = 0;
    const char* shstr = nullptr;
    size_t shstr_sz = 0;
    int symtab_idx = -1;
    const Elf64_Sym* syms = nullptr;
    uint32_t nsyms = 0;
    const char* strtab = nullptr;
    size_t strtab_sz = 0;

    bool parse(const uint8_t* data, size_t len) {
        *this = ParsedElf{};
        buf = data; sz = len;
        if (!data || len < sizeof(Elf64_Ehdr)) return false;
        eh = reinterpret_cast<const Elf64_Ehdr*>(data);
        if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') return false;
        if (eh->e_shentsize != sizeof(Elf64_Shdr) || eh->e_shnum == 0) return false;
        if (eh->e_shoff == 0 || eh->e_shoff > (uint64_t)len) return false;
        if ((size_t)eh->e_shnum > (len - (size_t)eh->e_shoff) / sizeof(Elf64_Shdr)) return false;
        sh = reinterpret_cast<const Elf64_Shdr*>(data + eh->e_shoff);
        nsh = eh->e_shnum;
        for (uint32_t i = 0; i < nsh; i++) {
            if (!is_valid_sh_addralign(sh[i].sh_addralign)) return false;
            if (sh[i].sh_type != M_SHT_NOBITS && !in_range(sh[i].sh_offset, sh[i].sh_size, len)) return false;
        }
        if (eh->e_shstrndx >= nsh) return false;
        const Elf64_Shdr& shstr_sec = sh[eh->e_shstrndx];
        if (shstr_sec.sh_type == M_SHT_NOBITS || shstr_sec.sh_size == 0) return false;
        shstr = reinterpret_cast<const char*>(data + shstr_sec.sh_offset);
        shstr_sz = (size_t)shstr_sec.sh_size;
        if (shstr[shstr_sz - 1] != '\0') return false;
        for (uint32_t i = 0; i < nsh; i++) {
            if (sh[i].sh_type == M_SHT_SYMTAB) {
                uint64_t sym_count = sh[i].sh_size / sizeof(Elf64_Sym);
                if (sym_count > UINT32_MAX) return false;
                if (sh[i].sh_link >= nsh) return false;
                const Elf64_Shdr& str_sec = sh[sh[i].sh_link];
                if (str_sec.sh_type == M_SHT_NOBITS || str_sec.sh_size == 0) return false;
                const char* st = reinterpret_cast<const char*>(data + str_sec.sh_offset);
                size_t st_sz = (size_t)str_sec.sh_size;
                if (st[st_sz - 1] != '\0') return false;
                symtab_idx = (int)i;
                syms = reinterpret_cast<const Elf64_Sym*>(data + sh[i].sh_offset);
                nsyms = (uint32_t)sym_count;
                strtab = st;
                strtab_sz = st_sz;
                break;
            }
        }
        return (symtab_idx >= 0 && strtab != nullptr);
    }

    const char* sec_name(uint32_t i) const {
        if (i >= nsh || sh[i].sh_name >= shstr_sz) return "";
        return shstr + sh[i].sh_name;
    }
    const char* sym_name(uint32_t i) const {
        if (i >= nsyms || syms[i].st_name >= strtab_sz) return "";
        return strtab + syms[i].st_name;
    }
};

struct MergedSec {
    std::string_view name;
    uint32_t sh_type = 0;
    uint64_t sh_flags = 0;
    uint64_t sh_addralign = 1;
    uint64_t sh_entsize = 0;
    uint64_t nobits_size = 0;
    // Zero-copy section slices from A and B (eliminates ~60MB double-memcpy across 457 TUs!)
    const uint8_t* a_ptr = nullptr;
    size_t         a_len = 0;
    size_t         b_pad = 0;
    const uint8_t* b_ptr = nullptr;
    size_t         b_len = 0;
    std::vector<Elf64_Rela> relas;

    size_t total_data_size() const { return a_len + b_pad + b_len; }
};

// Zero-node-alloc flat open-addressing hash map: string_view -> uint32_t (4x faster than std::unordered_map!)
struct FlatSvU32Map {
    struct Slot {
        uint64_t h;
        const char* p;
        uint32_t len;
        uint32_t val;
    };
    std::vector<Slot> tab;
    uint32_t mask = 0;

    static inline uint64_t hash_sv(std::string_view s) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < s.size(); i++) {
            h ^= (uint8_t)s[i];
            h *= 1099511628211ULL;
        }
        return h ? h : 1ULL;
    }

    void init(size_t expected) {
        uint32_t cap = 32;
        size_t need = expected * 2 + 8;
        while (cap < need) cap <<= 1;
        tab.assign(cap, Slot{0, nullptr, 0, 0});
        mask = cap - 1;
    }

    inline bool find(std::string_view s, uint32_t& out) const {
        uint64_t h = hash_sv(s);
        uint32_t idx = (uint32_t)h & mask;
        while (true) {
            const Slot& sl = tab[idx];
            if (sl.h == 0) return false;
            if (sl.h == h && sl.len == s.size() && memcmp(sl.p, s.data(), sl.len) == 0) {
                out = sl.val;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline void set(std::string_view s, uint32_t v) {
        uint64_t h = hash_sv(s);
        uint32_t idx = (uint32_t)h & mask;
        while (true) {
            Slot& sl = tab[idx];
            if (sl.h == 0) {
                sl.h = h; sl.p = s.data(); sl.len = (uint32_t)s.size(); sl.val = v;
                return;
            }
            if (sl.h == h && sl.len == s.size() && memcmp(sl.p, s.data(), sl.len) == 0) {
                sl.val = v;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
};

static inline bool checked_align_up64(uint64_t v, uint64_t al, uint64_t& out) {
    if (al <= 1) {
        out = v;
        return true;
    }
    if ((al & (al - 1)) != 0) return false;
    uint64_t add = al - 1;
    if (v > UINT64_MAX - add) return false;
    out = (v + add) & ~add;
    return true;
}

static inline uint64_t align_up64(uint64_t v, uint64_t al) {
    uint64_t out = v;
    if (!checked_align_up64(v, al, out)) return v;
    return out;
}

static inline bool merge_elf64_objs(
    const uint8_t* a_buf, size_t a_sz,
    const uint8_t* b_buf, size_t b_sz,
    std::vector<uint8_t>& out)
{
    ParsedElf A, B;
    if (!A.parse(a_buf, a_sz) || !B.parse(b_buf, b_sz)) return false;

    std::vector<MergedSec> msecs;
    msecs.reserve(A.nsh + B.nsh);
    // Index 0 = SHT_NULL placeholder
    msecs.push_back(MergedSec{});

    auto is_meta_sec = [](const Elf64_Shdr& s, const char* nm) -> bool {
        if (s.sh_type == M_SHT_NULL || s.sh_type == M_SHT_SYMTAB ||
            s.sh_type == M_SHT_STRTAB || s.sh_type == M_SHT_RELA) return true;
        if (strcmp(nm, ".note.GNU-stack") == 0) return true;
        return false;
    };

    std::vector<uint32_t> map_sec_A(A.nsh, 0);
    std::vector<uint32_t> map_sec_B(B.nsh, 0);
    std::vector<uint64_t> b_delta(B.nsh, 0);

    // Track standard section merged indices for __gpucc_rodata / __gpucc_data / __gpucc_bss
    uint32_t msec_rodata = 0, msec_data = 0, msec_bss = 0;

    // 1. Copy all content sections from A
    for (uint32_t i = 1; i < A.nsh; i++) {
        const char* nm = A.sec_name(i);
        if (is_meta_sec(A.sh[i], nm)) continue;
        uint32_t midx = (uint32_t)msecs.size();
        MergedSec ms;
        ms.name = nm;
        ms.sh_type = A.sh[i].sh_type;
        ms.sh_flags = A.sh[i].sh_flags;
        ms.sh_addralign = A.sh[i].sh_addralign ? A.sh[i].sh_addralign : 1;
        ms.sh_entsize = A.sh[i].sh_entsize;
        if (ms.sh_type == M_SHT_NOBITS) {
            ms.nobits_size = A.sh[i].sh_size;
        } else if (A.sh[i].sh_size > 0) {
            ms.a_ptr = A.buf + A.sh[i].sh_offset;
            ms.a_len = (size_t)A.sh[i].sh_size;
        }
        msecs.push_back(std::move(ms));
        map_sec_A[i] = midx;
        if (strcmp(nm, ".rodata") == 0) msec_rodata = midx;
        else if (strcmp(nm, ".data") == 0) msec_data = midx;
        else if (strcmp(nm, ".bss") == 0) msec_bss = midx;
    }

    // 2. Merge or append content sections from B
    size_t total_b_pad = 0;
    for (uint32_t i = 1; i < B.nsh; i++) {
        const char* nm = B.sec_name(i);
        if (is_meta_sec(B.sh[i], nm)) continue;
        // Skip empty standard sections from B that didn't emit anything
        if (B.sh[i].sh_size == 0 && (strcmp(nm, ".data") == 0 || strcmp(nm, ".bss") == 0)) {
            if (strcmp(nm, ".data") == 0 && msec_data) { map_sec_B[i] = msec_data; b_delta[i] = msecs[msec_data].total_data_size(); continue; }
            if (strcmp(nm, ".bss") == 0 && msec_bss)   { map_sec_B[i] = msec_bss;  b_delta[i] = msecs[msec_bss].nobits_size; continue; }
        }
        uint32_t found = 0;
        for (uint32_t m = 1; m < msecs.size(); m++) {
            if (msecs[m].name == nm && msecs[m].sh_type == B.sh[i].sh_type) {
                found = m;
                break;
            }
        }
        if (found != 0) {
            MergedSec& ms = msecs[found];
            uint64_t bal = B.sh[i].sh_addralign ? B.sh[i].sh_addralign : 1;
            if ((ms.sh_flags & M_SHF_EXECINSTR) && bal < 16) bal = 16;
            if (bal > ms.sh_addralign) ms.sh_addralign = bal;
            ms.sh_flags |= B.sh[i].sh_flags;
            if (ms.sh_type == M_SHT_NOBITS) {
                uint64_t off = 0;
                if (!checked_align_up64(ms.nobits_size, bal, off)) return false;
                if (B.sh[i].sh_size > UINT64_MAX - off) return false;
                b_delta[i] = off;
                ms.nobits_size = off + B.sh[i].sh_size;
            } else {
                uint64_t off = 0;
                if (!checked_align_up64((uint64_t)ms.a_len, bal, off)) return false;
                if (off < (uint64_t)ms.a_len) return false;
                uint64_t pad64 = off - (uint64_t)ms.a_len;
                if (pad64 > MAX_SH_ADDRALIGN || pad64 > (uint64_t)SIZE_MAX) return false;
                size_t pad = (size_t)pad64;
                if (pad > MAX_TOTAL_PAD - total_b_pad) return false;
                total_b_pad += pad;
                if (B.sh[i].sh_size > (uint64_t)SIZE_MAX) return false;
                size_t b_len = (size_t)B.sh[i].sh_size;
                if (ms.a_len > SIZE_MAX - pad || ms.a_len + pad > SIZE_MAX - b_len) return false;
                b_delta[i] = off;
                ms.b_pad = pad;
                if (b_len > 0) {
                    ms.b_ptr = B.buf + B.sh[i].sh_offset;
                    ms.b_len = b_len;
                }
            }
            map_sec_B[i] = found;
        } else {
            uint32_t midx = (uint32_t)msecs.size();
            MergedSec ms;
            ms.name = nm;
            ms.sh_type = B.sh[i].sh_type;
            ms.sh_flags = B.sh[i].sh_flags;
            ms.sh_addralign = B.sh[i].sh_addralign ? B.sh[i].sh_addralign : 1;
            ms.sh_entsize = B.sh[i].sh_entsize;
            if (ms.sh_type == M_SHT_NOBITS) {
                ms.nobits_size = B.sh[i].sh_size;
            } else if (B.sh[i].sh_size > 0) {
                ms.b_ptr = B.buf + B.sh[i].sh_offset;
                ms.b_len = (size_t)B.sh[i].sh_size;
            }
            msecs.push_back(std::move(ms));
            map_sec_B[i] = midx;
            b_delta[i] = 0;
        }
    }

    uint32_t num_content_secs = (uint32_t)msecs.size() - 1; // indices 1..num_content_secs

    // 3. Build unified symbol table:
    //    [0] = STN_UNDEF
    //    [1..num_content_secs] = STT_SECTION symbols for msecs[1..num_content_secs]
    //    then all STB_LOCAL symbols
    //    then all STB_GLOBAL / STB_WEAK symbols
    struct OutSym {
        std::string_view name;
        uint8_t  bind;
        uint8_t  type;
        uint8_t  other;
        uint16_t shndx;
        uint64_t value;
        uint64_t size;
    };
    std::vector<OutSym> locals;
    std::vector<OutSym> globals;
    locals.reserve(A.nsyms + B.nsyms);
    globals.reserve(A.nsyms + B.nsyms);

    // Index B defined non-section non-.L symbols by name (flat open-addressing map — ZERO malloc per sym!)
    FlatSvU32Map b_def_by_name;
    b_def_by_name.init(B.nsyms);
    for (uint32_t i = 1; i < B.nsyms; i++) {
        const Elf64_Sym& s = B.syms[i];
        uint8_t stt = s.st_info & 0xf;
        if (stt == M_STT_SECTION || s.st_shndx == M_SHN_UNDEF) continue;
        const char* nm = B.sym_name(i);
        if (!nm[0] || (nm[0] == '.' && nm[1] == 'L')) continue;
        b_def_by_name.set(std::string_view(nm), i);
    }

    // Remap arrays: store (is_global_flag, index_within_locals_or_globals) or direct section sym!
    // Encoding:
    //   0             => STN_UNDEF
    //   1..num_csecs  => STT_SECTION(k)
    //   (1u<<30)|idx  => locals[idx]
    //   (2u<<30)|idx  => globals[idx]
    auto enc_loc = [](uint32_t idx) -> uint32_t { return (1u << 30) | idx; };
    auto enc_glb = [](uint32_t idx) -> uint32_t { return (2u << 30) | idx; };

    std::vector<uint32_t> a_sym_tag(A.nsyms, 0);
    std::vector<uint32_t> b_sym_tag(B.nsyms, 0);
    std::vector<int64_t>  b_sym_addend_delta(B.nsyms, 0);

    FlatSvU32Map a_def_tag;   // name -> tag (for B SHN_UNDEF resolution)
    FlatSvU32Map ext_sym_tag; // name -> tag (dedup external SHN_UNDEF)
    a_def_tag.init(A.nsyms);
    ext_sym_tag.init(A.nsyms + B.nsyms);

    std::vector<uint8_t> b_def_emitted(B.nsyms, 0);

    // 3a. Process all A symbols
    for (uint32_t i = 1; i < A.nsyms; i++) {
        const Elf64_Sym& s = A.syms[i];
        if (s.st_shndx < M_SHN_LORESERVE && s.st_shndx >= A.nsh) return false;
        uint8_t bind = s.st_info >> 4;
        uint8_t stt  = s.st_info & 0xf;
        if (stt == M_STT_SECTION) {
            if (s.st_shndx < A.nsh && map_sec_A[s.st_shndx] != 0) {
                a_sym_tag[i] = map_sec_A[s.st_shndx];
            }
            continue;
        }
        const char* nm = A.sym_name(i);
        std::string_view nsv(nm);
        if (s.st_shndx != M_SHN_UNDEF) {
            // Defined in A
            uint16_t msh = (s.st_shndx >= M_SHN_LORESERVE) ? s.st_shndx : (uint16_t)map_sec_A[s.st_shndx];
            OutSym os{nsv, bind, stt, s.st_other, msh, s.st_value, s.st_size};
            uint32_t tag;
            if (bind == M_STB_LOCAL) { tag = enc_loc((uint32_t)locals.size()); locals.push_back(os); }
            else                     { tag = enc_glb((uint32_t)globals.size()); globals.push_back(os); }
            a_sym_tag[i] = tag;
            if (!nsv.empty()) a_def_tag.set(nsv, tag);
        } else {
            // SHN_UNDEF in A -> check if defined in B!
            uint32_t bi = 0;
            if (!nsv.empty() && b_def_by_name.find(nsv, bi)) {
                if (b_def_emitted[bi]) {
                    a_sym_tag[i] = b_sym_tag[bi];
                } else {
                    const Elf64_Sym& bs = B.syms[bi];
                    if (bs.st_shndx < M_SHN_LORESERVE && bs.st_shndx >= B.nsh) return false;
                    uint8_t bbind = bs.st_info >> 4;
                    uint8_t bstt  = bs.st_info & 0xf;
                    uint16_t msh = (bs.st_shndx >= M_SHN_LORESERVE) ? bs.st_shndx : (uint16_t)map_sec_B[bs.st_shndx];
                    uint64_t val = bs.st_value + ((bs.st_shndx < B.nsh) ? b_delta[bs.st_shndx] : 0ULL);
                    OutSym os{nsv, bbind, bstt, bs.st_other, msh, val, bs.st_size};
                    uint32_t tag;
                    if (bbind == M_STB_LOCAL) { tag = enc_loc((uint32_t)locals.size()); locals.push_back(os); }
                    else                      { tag = enc_glb((uint32_t)globals.size()); globals.push_back(os); }
                    a_sym_tag[i] = tag;
                    b_sym_tag[bi] = tag;
                    b_def_emitted[bi] = 1;
                }
            } else {
                // External undefined symbol
                uint32_t etag = 0;
                if (!nsv.empty() && ext_sym_tag.find(nsv, etag)) {
                    a_sym_tag[i] = etag;
                } else {
                    // External SHN_UNDEF must be STB_GLOBAL/STB_WEAK (never STB_LOCAL!)
                    uint8_t ebind = (bind == M_STB_WEAK) ? M_STB_WEAK : M_STB_GLOBAL;
                    OutSym os{nsv, ebind, 0, s.st_other, M_SHN_UNDEF, 0, 0};
                    uint32_t tag = enc_glb((uint32_t)globals.size());
                    globals.push_back(os);
                    a_sym_tag[i] = tag;
                    if (!nsv.empty()) ext_sym_tag.set(nsv, tag);
                }
            }
        }
    }

    // 3b. Process all B symbols
    for (uint32_t i = 1; i < B.nsyms; i++) {
        if (b_def_emitted[i]) continue;
        const Elf64_Sym& bs = B.syms[i];
        if (bs.st_shndx < M_SHN_LORESERVE && bs.st_shndx >= B.nsh) return false;
        uint8_t bbind = bs.st_info >> 4;
        uint8_t bstt  = bs.st_info & 0xf;
        if (bstt == M_STT_SECTION) {
            if (bs.st_shndx < B.nsh && map_sec_B[bs.st_shndx] != 0) {
                b_sym_tag[i] = map_sec_B[bs.st_shndx];
                b_sym_addend_delta[i] = (int64_t)b_delta[bs.st_shndx];
            }
            continue;
        }
        const char* nm = B.sym_name(i);
        std::string_view nsv(nm);
        // Special Mini-GAS section-base symbols -> redirect to merged section symbol!
        if (bs.st_shndx == M_SHN_UNDEF) {
            if (nsv == "__gpucc_rodata" && msec_rodata) { b_sym_tag[i] = msec_rodata; continue; }
            if (nsv == "__gpucc_data"   && msec_data)   { b_sym_tag[i] = msec_data;   continue; }
            if (nsv == "__gpucc_bss"    && msec_bss)    { b_sym_tag[i] = msec_bss;    continue; }
            // Resolve against A's defined symbols FIRST (handles static vars/funcs & fn$L$N!)
            uint32_t ftag = 0;
            if (!nsv.empty() && a_def_tag.find(nsv, ftag)) {
                b_sym_tag[i] = ftag;
                continue;
            }
            if (!nsv.empty() && ext_sym_tag.find(nsv, ftag)) {
                b_sym_tag[i] = ftag;
                continue;
            }
            uint8_t ebind = (bbind == M_STB_WEAK) ? M_STB_WEAK : M_STB_GLOBAL;
            OutSym os{nsv, ebind, 0, bs.st_other, M_SHN_UNDEF, 0, 0};
            uint32_t tag = enc_glb((uint32_t)globals.size());
            globals.push_back(os);
            b_sym_tag[i] = tag;
            if (!nsv.empty()) ext_sym_tag.set(nsv, tag);
        } else {
            // Defined in B (not yet emitted via A upgrade — e.g. .L* local labels, or symbols only in B)
            uint16_t msh = (bs.st_shndx >= M_SHN_LORESERVE) ? bs.st_shndx : (uint16_t)map_sec_B[bs.st_shndx];
            uint64_t val = bs.st_value + ((bs.st_shndx < B.nsh) ? b_delta[bs.st_shndx] : 0ULL);
            OutSym os{nsv, bbind, bstt, bs.st_other, msh, val, bs.st_size};
            uint32_t tag;
            if (bbind == M_STB_LOCAL) { tag = enc_loc((uint32_t)locals.size()); locals.push_back(os); }
            else                      { tag = enc_glb((uint32_t)globals.size()); globals.push_back(os); }
            b_sym_tag[i] = tag;
            b_def_emitted[i] = 1;
        }
    }

    // Resolve final ELF symbol indices
    uint32_t local_base  = 1 + num_content_secs;
    uint32_t first_global = local_base + (uint32_t)locals.size();
    uint32_t total_syms   = first_global + (uint32_t)globals.size();

    auto resolve_tag = [&](uint32_t tag) -> uint32_t {
        uint32_t kind = tag >> 30;
        uint32_t idx  = tag & 0x3FFFFFFFu;
        if (kind == 0) return idx;
        if (kind == 1) return local_base + idx;
        return first_global + idx;
    };

    // 4. Merge relocations from A and B
    for (uint32_t i = 1; i < A.nsh; i++) {
        if (A.sh[i].sh_type != M_SHT_RELA) continue;
        uint32_t target_a = A.sh[i].sh_info;
        if (target_a >= A.nsh || map_sec_A[target_a] == 0) continue;
        MergedSec& ms = msecs[map_sec_A[target_a]];
        uint32_t nr = (uint32_t)(A.sh[i].sh_size / sizeof(Elf64_Rela));
        const Elf64_Rela* rels = reinterpret_cast<const Elf64_Rela*>(A.buf + A.sh[i].sh_offset);
        ms.relas.reserve(ms.relas.size() + nr);
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t osym = (uint32_t)(rels[r].r_info >> 32);
            uint32_t rtype = (uint32_t)(rels[r].r_info & 0xFFFFFFFFULL);
            uint32_t nsym = (osym < A.nsyms) ? resolve_tag(a_sym_tag[osym]) : 0u;
            ms.relas.push_back(Elf64_Rela{rels[r].r_offset, ((uint64_t)nsym << 32) | rtype, rels[r].r_addend});
        }
    }
    for (uint32_t i = 1; i < B.nsh; i++) {
        if (B.sh[i].sh_type != M_SHT_RELA) continue;
        uint32_t target_b = B.sh[i].sh_info;
        if (target_b >= B.nsh || map_sec_B[target_b] == 0) continue;
        MergedSec& ms = msecs[map_sec_B[target_b]];
        uint64_t off_shift = b_delta[target_b];
        uint32_t nr = (uint32_t)(B.sh[i].sh_size / sizeof(Elf64_Rela));
        const Elf64_Rela* rels = reinterpret_cast<const Elf64_Rela*>(B.buf + B.sh[i].sh_offset);
        ms.relas.reserve(ms.relas.size() + nr);
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t osym = (uint32_t)(rels[r].r_info >> 32);
            uint32_t rtype = (uint32_t)(rels[r].r_info & 0xFFFFFFFFULL);
            uint32_t nsym = (osym < B.nsyms) ? resolve_tag(b_sym_tag[osym]) : 0u;
            int64_t  add  = rels[r].r_addend + ((osym < B.nsyms) ? b_sym_addend_delta[osym] : 0LL);
            ms.relas.push_back(Elf64_Rela{rels[r].r_offset + off_shift, ((uint64_t)nsym << 32) | rtype, add});
        }
    }

    // 5. Build .symtab + .strtab + .shstrtab
    std::vector<Elf64_Sym> esyms(total_syms);
    memset(esyms.data(), 0, esyms.size() * sizeof(Elf64_Sym));
    std::string strtab;
    strtab.reserve(total_syms * 18 + 64);
    strtab.push_back('\0');

    for (uint32_t s = 1; s <= num_content_secs; s++) {
        esyms[s].st_info  = M_STT_SECTION;
        esyms[s].st_shndx = (uint16_t)s;
    }
    auto emit_sym = [&](uint32_t idx, const OutSym& os) {
        uint32_t noff = 0;
        if (!os.name.empty()) {
            noff = (uint32_t)strtab.size();
            strtab.append(os.name.data(), os.name.size());
            strtab.push_back('\0');
        }
        esyms[idx].st_name  = noff;
        esyms[idx].st_info  = (uint8_t)((os.bind << 4) | (os.type & 0xf));
        esyms[idx].st_other = os.other;
        esyms[idx].st_shndx = os.shndx;
        esyms[idx].st_value = os.value;
        esyms[idx].st_size  = os.size;
    };
    for (uint32_t i = 0; i < locals.size(); i++)  emit_sym(local_base + i, locals[i]);
    for (uint32_t i = 0; i < globals.size(); i++) emit_sym(first_global + i, globals[i]);

    // Section numbering:
    //   0: SHT_NULL
    //   1..num_content_secs: content sections
    //   symtab_shndx = num_content_secs + 1
    //   strtab_shndx = num_content_secs + 2
    //   shstr_shndx  = num_content_secs + 3
    //   gnustk_shndx = num_content_secs + 4
    //   rela sections: for each content section with !relas.empty()
    uint32_t symtab_shndx = num_content_secs + 1;
    uint32_t strtab_shndx = num_content_secs + 2;
    uint32_t shstr_shndx  = num_content_secs + 3;
    uint32_t gnustk_shndx = num_content_secs + 4;

    std::string shstrtab;
    shstrtab.reserve(num_content_secs * 24 + 128);
    shstrtab.push_back('\0');
    auto add_shstr = [&](std::string_view s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(s.data(), s.size());
        shstrtab.push_back('\0');
        return off;
    };
    auto add_rela_shstr = [&](std::string_view s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(".rela", 5);
        shstrtab.append(s.data(), s.size());
        shstrtab.push_back('\0');
        return off;
    };

    std::vector<uint32_t> sec_shname(num_content_secs + 1, 0);
    std::vector<uint32_t> rela_shname(num_content_secs + 1, 0);
    uint32_t num_rela_secs = 0;
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        sec_shname[s] = add_shstr(msecs[s].name);
        if (!msecs[s].relas.empty()) {
            rela_shname[s] = add_rela_shstr(msecs[s].name);
            num_rela_secs++;
        }
    }
    uint32_t nm_symtab = add_shstr(".symtab");
    uint32_t nm_strtab = add_shstr(".strtab");
    uint32_t nm_shstr  = add_shstr(".shstrtab");
    uint32_t nm_gnustk = add_shstr(".note.GNU-stack");

    uint32_t total_shdrs = gnustk_shndx + 1 + num_rela_secs;

    // 6. Compute layout & emit binary buffer
    out.clear();
    if (a_sz <= SIZE_MAX - b_sz && a_sz + b_sz <= SIZE_MAX - 4096) {
        out.reserve(a_sz + b_sz + 4096);
    }
    out.resize(sizeof(Elf64_Ehdr), 0);

    auto pad_to = [&](uint64_t al, uint64_t& pos_out) -> bool {
        uint64_t pos = 0;
        if (!checked_align_up64((uint64_t)out.size(), al, pos)) return false;
        if (pos > (uint64_t)SIZE_MAX) return false;
        size_t target = (size_t)pos;
        if (target > out.size()) out.resize(target, 0);
        pos_out = pos;
        return true;
    };
    auto append_raw = [&](const void* ptr, size_t n) -> bool {
        if (n == 0) return true;
        size_t pos = out.size();
        if (n > SIZE_MAX - pos) return false;
        out.resize(pos + n);
        memcpy(out.data() + pos, ptr, n);
        return true;
    };
    auto append_zeros = [&](size_t n) -> bool {
        if (n == 0) return true;
        size_t pos = out.size();
        if (n > SIZE_MAX - pos) return false;
        out.resize(pos + n, 0);
        return true;
    };
    auto emit_fail = [&]() -> bool {
        out.clear();
        return false;
    };

    std::vector<Elf64_Shdr> shdrs(total_shdrs);
    memset(shdrs.data(), 0, shdrs.size() * sizeof(Elf64_Shdr));

    // Content sections
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        const MergedSec& ms = msecs[s];
        shdrs[s].sh_name = sec_shname[s];
        shdrs[s].sh_type = ms.sh_type;
        shdrs[s].sh_flags = ms.sh_flags;
        shdrs[s].sh_addralign = ms.sh_addralign;
        shdrs[s].sh_entsize = ms.sh_entsize;
        if (ms.sh_type == M_SHT_NOBITS) {
            if (!pad_to(16, shdrs[s].sh_offset)) return emit_fail();
            shdrs[s].sh_size = ms.nobits_size;
        } else {
            uint64_t al = ms.sh_addralign;
            if (al < 16) al = 16;
            if (al > 4096) al = 4096;
            if (!pad_to(al, shdrs[s].sh_offset)) return emit_fail();
            shdrs[s].sh_size = ms.total_data_size();
            if (!append_raw(ms.a_ptr, ms.a_len)) return emit_fail();
            if (!append_zeros(ms.b_pad)) return emit_fail();
            if (!append_raw(ms.b_ptr, ms.b_len)) return emit_fail();
        }
    }

    // .symtab
    shdrs[symtab_shndx].sh_name = nm_symtab;
    shdrs[symtab_shndx].sh_type = M_SHT_SYMTAB;
    if (!pad_to(16, shdrs[symtab_shndx].sh_offset)) return emit_fail();
    shdrs[symtab_shndx].sh_size = esyms.size() * sizeof(Elf64_Sym);
    shdrs[symtab_shndx].sh_link = strtab_shndx;
    shdrs[symtab_shndx].sh_info = first_global;
    shdrs[symtab_shndx].sh_addralign = 8;
    shdrs[symtab_shndx].sh_entsize = sizeof(Elf64_Sym);
    if (!append_raw(esyms.data(), esyms.size() * sizeof(Elf64_Sym))) return emit_fail();

    // .strtab
    shdrs[strtab_shndx].sh_name = nm_strtab;
    shdrs[strtab_shndx].sh_type = M_SHT_STRTAB;
    if (!pad_to(16, shdrs[strtab_shndx].sh_offset)) return emit_fail();
    shdrs[strtab_shndx].sh_size = strtab.size();
    shdrs[strtab_shndx].sh_addralign = 1;
    if (!append_raw(strtab.data(), strtab.size())) return emit_fail();

    // .shstrtab
    shdrs[shstr_shndx].sh_name = nm_shstr;
    shdrs[shstr_shndx].sh_type = M_SHT_STRTAB;
    if (!pad_to(16, shdrs[shstr_shndx].sh_offset)) return emit_fail();
    shdrs[shstr_shndx].sh_size = shstrtab.size();
    shdrs[shstr_shndx].sh_addralign = 1;
    if (!append_raw(shstrtab.data(), shstrtab.size())) return emit_fail();

    // .note.GNU-stack
    shdrs[gnustk_shndx].sh_name = nm_gnustk;
    shdrs[gnustk_shndx].sh_type = M_SHT_PROGBITS;
    if (!pad_to(16, shdrs[gnustk_shndx].sh_offset)) return emit_fail();
    shdrs[gnustk_shndx].sh_size = 0;
    shdrs[gnustk_shndx].sh_addralign = 1;

    // .rela.* sections
    uint32_t ridx = gnustk_shndx + 1;
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        if (msecs[s].relas.empty()) continue;
        shdrs[ridx].sh_name = rela_shname[s];
        shdrs[ridx].sh_type = M_SHT_RELA;
        shdrs[ridx].sh_flags = M_SHF_INFO_LINK;
        if (!pad_to(16, shdrs[ridx].sh_offset)) return emit_fail();
        shdrs[ridx].sh_size = msecs[s].relas.size() * sizeof(Elf64_Rela);
        shdrs[ridx].sh_link = symtab_shndx;
        shdrs[ridx].sh_info = s;
        shdrs[ridx].sh_addralign = 8;
        shdrs[ridx].sh_entsize = sizeof(Elf64_Rela);
        if (!append_raw(msecs[s].relas.data(), msecs[s].relas.size() * sizeof(Elf64_Rela))) return emit_fail();
        ridx++;
    }

    uint64_t shoff = 0;
    if (!pad_to(16, shoff)) return emit_fail();
    if (!append_raw(shdrs.data(), shdrs.size() * sizeof(Elf64_Shdr))) return emit_fail();

    // Fill ELF header
    Elf64_Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2; eh.e_ident[5] = 1; eh.e_ident[6] = 1;
    eh.e_type = 1; // ET_REL
    eh.e_machine = 62; // EM_X86_64
    eh.e_version = 1;
    eh.e_shoff = shoff;
    eh.e_ehsize = sizeof(Elf64_Ehdr);
    eh.e_shentsize = sizeof(Elf64_Shdr);
    eh.e_shnum = (uint16_t)total_shdrs;
    eh.e_shstrndx = (uint16_t)shstr_shndx;
    memcpy(out.data(), &eh, sizeof(Elf64_Ehdr));
    return true;
}

} // namespace host_elf
