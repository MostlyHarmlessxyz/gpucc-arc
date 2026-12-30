#include "sycl_d.hpp"
#include "gpu_algorithms.hpp"
#include "gpu_elf.cuh"
#include <fstream>

class EncodeMain;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Cross the device scan tile boundary. Exercise pure, full-assembly and
// hybrid TUs in the same wave, including TUs with no function jobs.
static constexpr uint32_t n = 259;
struct Fixture {
    gpu::d::Batch batch;
    gpu::DeviceBuffer<TuDesc> tus;
    gpu::DeviceBuffer<uint8_t> code;
    gpu::DeviceBuffer<char> src;
    TokenStreamSoA ts{};
    std::vector<TuDesc> desc;
    std::vector<TuEnv> env;
    CompileProfile prof{};
    CompiledObjResult out;

    Fixture() : desc(n), env(n) {
        auto symbols = batch.symbols.ensure(3);
        batch.sym_cap = 2;
        tus.ensure(n);
        batch.envs.ensure(n);
        auto jobs = batch.jobs.ensure(3);
        auto bytes = code.ensure(32);
        ts.d_src = src.ensure(11);
        ts.src_size = 10;
        gpu::memcpy(ts.d_src, "mainfooadd", 11);
        for (uint32_t t = 0; t < n; ++t) {
            desc[t].tu_id = t;
            desc[t].func_start = t ? 1 : 0;
            env[t].wave_src = ts.d_src;
        }
        desc.front().func_count = 1;
        desc.back().func_count = 2;
        env.front().syms = symbols;
        env.front().num_syms = env.front().max_syms = 1;
        env[1].has_real_asm = 2;
        env.back().has_real_asm = 1;
        env.back().syms = symbols + 1;
        env.back().num_syms = env.back().max_syms = 2;
        gpu::queue().single_task<EncodeMain>([=] {
            for (uint32_t i = 0; i < 3; ++i) {
                auto& f = jobs[i];
                auto& s = symbols[i];
                f = {};
                f.tu_id = i ? n - 1 : 0;
                f.sym_id = i ? i - 1 : 0;
                s = {};
                s.kind = SYM_FUNC;
                s.linkage = LINK_GLOBAL;
                s.name_len = i ? 3 : 4;
                s.name_off = i ? 4 + (i - 1) * 3 : 0;
                s.section = SEC_TEXT;
                s.is_defined = 1;
                if (i == 1) {
                    f.func_flags = 64;
                    continue;
                }
                f.code_off = i ? 16 : 0;
                X64Asm a{bytes + f.code_off, 0, 16, nullptr, 0, 0, false};
                a.mov_ri32(RAX, 42);
                a.ret();
                f.code_len = a.pos;
            }
        });
    }

    void run(uint32_t count = n, uint32_t functions = 3) {
        gpu::memcpy(tus.data(), desc.data(), gpu::checked_bytes<TuDesc>(count));
        gpu::memcpy(batch.envs.data(), env.data(), gpu::checked_bytes<TuEnv>(count));
        gpu::d::emit(batch, ts, {}, tus.data(), count, functions, functions ? code.data() : nullptr, nullptr,
                     out, prof);
    }
};

static void test_batch(const char* path) {
    Fixture f;
    const size_t initial = gpu::memory_budget().allocated_bytes;
    gpu::set_profiling(true);
    try {
        f.run();
    } catch (...) {
        gpu::set_profiling(false);
        throw;
    }
    gpu::set_profiling(false);
    auto& o = f.out;
    check(o.elf_buf.size() == o.total_bytes && o.tu_size.size() == n, "vector result");
    check(o.tu_size[0] == 1040 && !o.tu_size[1] && o.tu_size.back(), "object sizes");
    check(o.tu_text_size[0] == 6 && !o.tu_text_size[1] && o.tu_text_size.back() == 6, "text sizes");
    check(f.prof.gpu_elf_build_ms > 0 && f.prof.d2h_ms >= 0 && f.prof.total_code_bytes == 12,
          "profile totals");
    for (size_t i = 1; i < n; ++i) check(o.tu_off[i] == o.tu_off[i - 1] + o.tu_size[i - 1], "offsets");
    check(o.tu_off.back() + o.tu_size.back() == o.total_bytes, "total size");
    SymRec assembly;
    gpu::memcpy(&assembly, f.batch.symbols.data() + 1, sizeof(assembly));
    check(!assembly.is_defined && assembly.section == SEC_UNDEF, "hybrid symbol");
    const auto expected = o.elf_buf;
    check(gpu::memory_budget().allocated_bytes == initial, "device buffers leaked");
    const auto* eh = reinterpret_cast<const Elf64_Ehdr_Dev*>(expected.data());
    check(eh->e_type == 1 && eh->e_machine == 62 && eh->e_shnum == 11 && eh->e_shoff == 336,
          "invalid ELF64 object header");
    const auto* sh = reinterpret_cast<const Elf64_Shdr_Dev*>(expected.data() + eh->e_shoff);
    constexpr uint8_t return_42[] = {0xb8, 42, 0, 0, 0, 0xc3};
    check(sh[1].sh_offset == 64 && sh[1].sh_size == sizeof(return_42) &&
              !std::memcmp(expected.data() + sh[1].sh_offset, return_42, sizeof(return_42)),
          "main code");
    if (path) {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(expected.data()), o.tu_size.front());
        file.close();
        check(file.good(), "write failed");
    }

    gpu::HostBuffer<uint8_t> cache;
    auto host = cache.ensure(expected.size() + 1);
    host[expected.size()] = 0xa5;
    size_t ready = expected.size() - 1;
    unsigned scheduled = 0, joined = 0;
    o.start_bg_pin = [&] { ++scheduled; };
    o.ensure_pinned_ready = [&](uint8_t*& dst, size_t& cap) {
        check(scheduled == joined + 1, "pin callback order");
        ++joined;
        cap = ready;
        dst = host;
    };
    f.run();
    check(o.elf_buf == expected && joined == 1, "small pinned buffer fallback");
    ready = expected.size();
    f.run();
    check(o.elf_buf.empty() && o.pinned_buf == host && joined == 2, "pinned result");
    check(!std::memcmp(expected.data(), host, expected.size()) && host[expected.size()] == 0xa5,
          "pinned copy or guard differs");

    o.start_bg_pin = [] { throw std::runtime_error("emission should not start"); };
    auto expect_failure = [&](const char* needle, bool capacity_error) {
        std::string error;
        bool retry = false;
        try {
            f.run();
        } catch (const gpu::MemoryError& e) {
            retry = true;
            error = e.what();
        } catch (const std::exception& e) {
            error = e.what();
        }
        check(error.find(needle) != std::string::npos, "missing diagnostic");
        check(retry == capacity_error, "wrong batch retry decision");
        check(o.total_bytes == expected.size() && o.tu_off.size() == n && o.elf_buf.empty() &&
                  !std::memcmp(expected.data(), host, expected.size()),
              "failed wave published");
        check(gpu::memory_budget().allocated_bytes == initial, "failed wave leaked");
    };
    FuncJob job;
    gpu::memcpy(&job, f.batch.jobs.data(), sizeof(job));
    for (int32_t error : {-73, -99}) {
        job.error_code = error;
        gpu::memcpy(f.batch.jobs.data(), &job, sizeof(job));
        expect_failure(error == -73 ? "error -73" : "error -99", error == -99);
        gpu::memcpy(&job, f.batch.jobs.data(), sizeof(job));
        check(job.error_code == error, "ELF layout replaced the error");
    }
    job.error_code = 0;
    gpu::memcpy(f.batch.jobs.data(), &job, sizeof(job));
    f.desc[2].error_code = -31;
    expect_failure("error -31", false);
    f.desc[2].error_code = 0;
    f.env[2].num_syms = 1;
    expect_failure("ELF table capacity exhausted", true);
    f.env[2].num_syms = 0;

    // Layout reads the lengths only. Oversized batches must fail before
    // publishing a result or launching any section copies.
    auto& e = f.env[0];
    e.data_size = e.data_cap = 0xf0000000u;
    e.rodata_size = e.rodata_cap = 0x10000000u;
    expect_failure("32-bit object size", true);
    e.data_size = e.data_cap = 0x80000000u;
    e.rodata_size = e.rodata_cap = 0;
    f.env[2].data_size = f.env[2].data_cap = 0x80000000u;
    expect_failure("32-bit offset limit", true);
    f.env[2].data_size = f.env[2].data_cap = 0;
    e.data_size = e.data_cap = 0;
    o.start_bg_pin = {};
    o.ensure_pinned_ready = {};
    o.pinned_cap = 0;
    f.desc[0].func_count = 0;
    e.num_syms = 0;
    f.run(1, 0);
    check(o.total_bytes > 0 && o.tu_off.size() == 1 && !o.tu_text_size[0] &&
              o.elf_buf.size() == o.total_bytes,
          "data-only TU");
    e.has_real_asm = 2;
    f.run(1, 0);
    check(!o.total_bytes && o.tu_size.size() == 1 && !o.tu_size[0] && o.elf_buf.empty() &&
              !f.prof.total_code_bytes,
          "full assembler batch");
}

// Three function and symbol tiles, including unaligned code sources,
// split .text/.mytext relocations, interleaved data sections and a weak
// alias whose definition is seven links away.
class EncodeFunctions;
constexpr uint32_t functions = 515, symbols = functions + 7, stride = 1029;
constexpr uint32_t d_relocs = 301, half = 150;
constexpr uint32_t standard = 513, num_tus = 3;

struct DeviceData {
    TuDesc tu[num_tus];
    TuEnv env[num_tus];
    SymRec sym[symbols];
    int32_t hash[TU_SYM_HASH_CAP];
    CustomSecRec sec[2];
    CustomDataItem item;
    RelocRec dr[d_relocs];
    unsigned char data[8 * d_relocs];
    unsigned char rodata[6013];
    char src[16000];
    FuncJob jobs[functions];
    unsigned char code[stride * functions];
    RelocRec relocs[functions];
    ElfOutputDesc out[num_tus];
    uint32_t sizes[num_tus + 1], offs[num_tus + 1], map[num_tus * symbols];
};

static void test_sections() {
    gpu::DeviceBuffer<DeviceData> data;
    auto d = data.ensure(1);
    DeviceData h{};
    std::fill_n(h.hash, TU_SYM_HASH_CAP, -1);
    auto& e = h.env[2];
    h.env[1].has_real_asm = 2;
    h.tu[2].func_count = functions;
    h.tu[2].tu_id = 2;
    e.syms = d->sym;
    e.num_syms = e.max_syms = symbols;
    e.sym_hash = d->hash;
    e.custom_secs = d->sec;
    e.num_custom_secs = e.max_custom_secs = 2;
    e.cdata_items = &d->item;
    e.num_cdata_items = e.max_cdata_items = 1;
    e.data = d->data;
    e.data_size = sizeof(h.data);
    e.rodata = d->rodata;
    e.rodata_size = sizeof(h.rodata);
    e.data_relocs = d->dr;
    e.num_data_relocs = e.max_data_relocs = d_relocs;
    for (uint32_t i = 0; i < sizeof(h.rodata); ++i) h.rodata[i] = i % 193;
    uint32_t cursor = 0;
    for (uint32_t i = 0; i < symbols; ++i) {
        auto& s = h.sym[i];
        s.name_off = cursor;
        s.name_len = std::sprintf(h.src + cursor, "f%03u", i);
        s.name_hash = fnv1a_hash(h.src + cursor, s.name_len);
        s.kind = SYM_FUNC;
        s.linkage = (i < functions && (i & 1)) ? LINK_STATIC : LINK_GLOBAL;
        s.section = i >= standard && i < functions ? SEC_FIRST_CUSTOM : SEC_TEXT;
        auto& slot = h.hash[s.name_hash & (TU_SYM_HASH_CAP - 1u)];
        s.next_hash = slot;
        slot = i;
        cursor += s.name_len + 1;
    }
    for (uint32_t i = functions; i < symbols; ++i) {
        auto& s = h.sym[i];
        s.is_alias = 1;
        s.is_weak = i == functions;
        auto& target = h.sym[i + 1 == symbols ? 100 : i + 1];
        s.alias_off = target.name_off;
        s.alias_len = target.name_len;
    }
    h.sec[0].name_off = cursor;
    h.sec[0].name_len = std::sprintf(h.src + cursor, ".mytext");
    h.sec[0].is_exec = 1;
    h.sec[0].align = 64;
    cursor += h.sec[0].name_len + 1;
    h.sec[1].name_off = cursor;
    h.sec[1].name_len = std::sprintf(h.src + cursor, ".mydata");
    h.sec[1].is_write = 1;
    h.sec[1].align = 32;
    h.item.sym_id = UINT32_MAX;
    h.item.sec_idx = 1;
    h.item.data_off = half * 8;
    h.item.size = (d_relocs - half) * 8;
    h.item.align = 32;
    for (uint32_t i = 0; i < d_relocs; ++i) {
        auto& rr = h.dr[i];
        rr.offset = (i % 2 == 0 ? half + i / 2 : i / 2) * 8;
        rr.target_id = i;
        rr.target_kind = REL_SYM;
        rr.type = R_X86_64_64;
        rr.src_sec = i % 2 == 0 ? SEC_FIRST_CUSTOM + 1 : SEC_DATA;
    }
    gpu::memcpy(d, &h, sizeof(h));
    gpu::queue().parallel_for<EncodeFunctions>(sycl::range<1>(functions), [=](sycl::id<1> id) {
        uint32_t j = id[0];
        auto& job = d->jobs[j];
        job.tu_id = 2;
        job.sym_id = j;
        job.code_off = j * stride;
        job.reloc_off = j;
        X64Asm a{d->code + j * stride, 0, stride, d->relocs + j, 0, 1, false};
        if (j % 7 == 0 || j == 513) {
            a.add_reloc(a.jmp_rel32(), 100, -4, R_X86_64_PLT32, REL_SYM);
        } else {
            a.mov_ri32(RAX, j == 100 ? 42 : j);
            a.ret();
        }
        for (uint32_t i = 0; i < (j % 29 == 0 ? 1003u : j % 37); ++i) a.emit8(0x90);
        job.code_len = a.pos;
        job.reloc_count = a.num_relocs;
    });
    gpu::k_elf_layout_tus(d->tu, num_tus, d->env, d->jobs, functions, d->src, d->out, d->sizes);
    gpu::AlgorithmScratch scratch;
    gpu::exclusive_scan(gpu::queue(), scratch, d->sizes, d->offs, num_tus + 1);
    uint32_t length;
    gpu::memcpy(&length, d->offs + num_tus, sizeof(length));
    check(length > 40000 && length < 400000, "unexpected object length");
    gpu::DeviceBuffer<uint8_t> obj;
    auto buf = obj.ensure(length + 256);
    auto emit = [&](uint32_t inl) {
        gpu::memset(buf, 0, length);
        gpu::memset(buf + length, 0xfa, 256);
        gpu::k_elf_emit_tus(d->tu, num_tus, d->env, d->jobs, d->code, d->relocs, d->src, d->out, d->offs, buf,
                            d->map, symbols, inl);
        if (!inl)
            gpu::k_elf_emit_funcs(d->env, d->jobs, functions, d->code, d->relocs, d->out, buf, d->map,
                                  symbols);
        std::vector<uint8_t> bytes(length + 256);
        gpu::memcpy(bytes.data(), buf, bytes.size());
        check(std::all_of(bytes.begin() + length, bytes.end(), [](uint8_t b) { return b == 0xfa; }),
              "output overrun");
        return bytes;
    };
    auto bytes = emit(0);
    check(bytes == emit(1), "inline and split emission differed");
    gpu::memcpy(&h, d, sizeof(h));
    auto& out = h.out[2];
    check(h.out[0].out_size > 0 && h.out[1].out_size == 0 && out.out_off == h.out[0].out_size &&
              out.out_size + out.out_off == length,
          "wrong multi-TU offsets");
    check(out.has_cust_exec == 1 && out.data_reloc_count == half && h.sec[1].reloc_cnt == d_relocs - half &&
              h.sec[0].reloc_cnt == 1 && out.sym_total_cnt == 7 + symbols &&
              out.sym_local_cnt == 7 + functions / 2,
          "wrong symbol or relocation count");
    uint32_t loc = 7, glb = out.sym_local_cnt, off = 0, coff = 0, rcnt = 0;
    auto elf = bytes.data() + out.out_off;
    auto eh = reinterpret_cast<Elf64_Ehdr_Dev*>(elf);
    check(eh->e_shnum == 15 && eh->e_shoff + 15 * sizeof(Elf64_Shdr_Dev) == out.out_size, "section headers");
    auto sh = reinterpret_cast<Elf64_Shdr_Dev*>(elf + eh->e_shoff);
    for (uint32_t i = 0; i < eh->e_shnum; ++i)
        check(sh[i].sh_offset <= out.out_size && sh[i].sh_size <= out.out_size - sh[i].sh_offset,
              "section outside object");
    auto syms = reinterpret_cast<Elf64_Sym_Dev*>(elf + sh[7].sh_offset);
    check(sh[5].sh_addralign == 64 && sh[6].sh_addralign == 32, "wrong section layout");
    check(std::memcmp(elf + sh[2].sh_offset, h.rodata, sizeof(h.rodata)) == 0, "rodata mismatch");
    for (uint32_t j = 0; j < symbols; ++j) {
        auto idx = h.map[2 * symbols + j];
        check(idx == (h.sym[j].linkage == LINK_STATIC ? loc++ : glb++), "wrong symbol map");
        auto& s = syms[idx];
        auto nm = reinterpret_cast<const char*>(elf + sh[8].sh_offset + s.st_name);
        check(!std::strcmp(nm, h.src + h.sym[j].name_off), "bad symbol name");
        if (j >= functions) {
            check(s.st_value == uint64_t(h.sym[100].val) && s.st_shndx == 1 &&
                      s.st_info == (j == functions ? 0x22 : 0x12),
                  "chained alias resolution");
            continue;
        }
        auto& job = h.jobs[j];
        uint32_t& pos = j < standard ? off : coff;
        uint32_t mask = j < standard ? 15 : 63;
        pos = (pos + mask) & ~mask;
        check(job.text_sec_off == pos && s.st_value == pos && s.st_shndx == (j < standard ? 1 : 5),
              "wrong code placement");
        check(!std::memcmp(elf + sh[s.st_shndx].sh_offset + pos, h.code + job.code_off, job.code_len),
              "wrong code bytes");
        if (job.reloc_count) {
            auto rdst = reinterpret_cast<Elf64_Rela_Dev*>(elf + sh[j < standard ? 9 : 13].sh_offset);
            auto& rel = rdst[j < standard ? rcnt++ : 0];
            check(rel.r_offset == pos + 1 && rel.r_addend == -4 &&
                      (rel.r_info >> 32) == h.map[2 * symbols + 100] &&
                      uint32_t(rel.r_info) == R_X86_64_PLT32,
                  "bad code relocation");
        }
        pos += job.code_len;
    }
    check(rcnt == out.text_reloc_count && off == out.text_size && coff == h.sec[0].size,
          "wrong final section lengths");
    for (uint32_t i = 0; i < d_relocs; ++i) {
        auto rdst = reinterpret_cast<Elf64_Rela_Dev*>(elf + sh[i % 2 == 0 ? 14 : 10].sh_offset);
        auto& rel = rdst[i / 2];
        check(rel.r_offset == i / 2 * 8 && rel.r_addend == 0 &&
                  (rel.r_info >> 32) == h.map[2 * symbols + i] && uint32_t(rel.r_info) == R_X86_64_64,
              "bad data relocation");
    }
}

struct IndexedLayoutData {
    static constexpr uint32_t kNumFuncs = 64;
    static constexpr uint32_t kNumAsmAliases = 64;
    static constexpr uint32_t kNumChained = 8;
    // Functions + undefined duplicate asm decls + direct asm aliases + chained aliases + 1 unresolved alias
    static constexpr uint32_t kNumSyms = kNumFuncs * 2 + kNumAsmAliases + kNumChained + 1;
    static constexpr uint32_t kNumCdata = 256;
    static constexpr uint32_t kNumExtraCdata = 8; // zero-sized + nobits
    static constexpr uint32_t kTotalCdata = kNumCdata + kNumExtraCdata;
    static constexpr uint32_t kNumRelocs = kNumCdata;
    static constexpr uint32_t kCodeStride = 16;

    TuDesc tu;
    TuEnv env;
    SymRec sym[kNumSyms];
    int32_t sym_hash[TU_SYM_HASH_CAP];
    int32_t tag_hash[TU_SYM_HASH_CAP];
    CustomSecRec sec[3];
    CustomDataItem items[kTotalCdata];
    RelocRec dr[kNumRelocs];
    unsigned char data[kNumCdata * 16];
    char src[32768];
    FuncJob jobs[kNumFuncs];
    unsigned char code[kNumFuncs * kCodeStride];
    ElfOutputDesc out;
    uint32_t sizes[2], offs[2], map[kNumSyms];
};

class EncodeIndexedFuncs;

static void test_asm_probe_order() {
    // A declaration and an alias can share an asm label. Simulate the
    // declaration winning the atomic insert despite appearing second.
    constexpr char label[] = "renamed";
    constexpr uint32_t len = sizeof(label) - 1;
    const auto hash = fnv1a_hash(label, len);
    SymRec syms[2]{};
    syms[0].is_alias = 1;
    syms[0].asm_name_len = syms[1].asm_name_len = len;
    std::vector<int32_t> slots(TU_SYM_HASH_CAP, -1);
    slots[hash & (TU_SYM_HASH_CAP - 1)] = 1;
    slots[(hash + 1) & (TU_SYM_HASH_CAP - 1)] = 0;
    TuEnv env{};
    env.syms = syms;
    env.tag_hash = slots.data();
    check(elf_find_asm_linear(env, label, 2, label, len) == 0 &&
          elf_find_asm_hash(env, label, hash, label, len) == 0,
          "asm alias selection must not depend on insertion order");
}

static void test_indexed_layout() {
    auto run_case = [](bool use_tag_hash) {
        using D = IndexedLayoutData;
        gpu::DeviceBuffer<D> dev;
        auto d = dev.ensure(1);
        D h{};
        std::fill_n(h.sym_hash, TU_SYM_HASH_CAP, -1);
        std::fill_n(h.tag_hash, TU_SYM_HASH_CAP, 0x55555555);

        h.tu.tu_id = 0;
        h.tu.func_start = 0;
        h.tu.func_count = D::kNumFuncs;

        auto& e = h.env;
        e.syms = d->sym;
        e.num_syms = e.max_syms = D::kNumSyms;
        e.sym_hash = d->sym_hash;
        e.tag_hash = use_tag_hash ? d->tag_hash : nullptr;
        e.custom_secs = d->sec;
        e.num_custom_secs = e.max_custom_secs = 3;
        e.cdata_items = d->items;
        e.num_cdata_items = e.max_cdata_items = D::kTotalCdata;
        e.data = d->data;
        e.data_size = sizeof(h.data);
        e.data_relocs = d->dr;
        e.num_data_relocs = e.max_data_relocs = D::kNumRelocs;
        e.wave_src = d->src;

        uint32_t cursor = 0;
        auto add_str = [&](const char* s, uint32_t& off, uint32_t& len) {
            off = cursor;
            len = uint32_t(std::strlen(s));
            std::memcpy(h.src + cursor, s, len + 1);
            cursor += len + 1;
        };
        auto insert_sym_hash = [&](uint32_t idx) {
            auto& s = h.sym[idx];
            s.name_hash = fnv1a_hash(h.src + s.name_off, s.name_len);
            auto& slot = h.sym_hash[s.name_hash & (TU_SYM_HASH_CAP - 1u)];
            s.next_hash = slot;
            slot = int32_t(idx);
        };

        // Undefined declarations with duplicate asm_name placed BEFORE the real definitions
        // to verify defined-symbol preference in both hash and linear fallback paths.
        const uint32_t def_base = D::kNumFuncs;
        char buf[64];
        for (uint32_t i = 0; i < D::kNumFuncs; ++i) {
            auto& s = h.sym[i];
            std::snprintf(buf, sizeof(buf), "decl_u%03u", i);
            add_str(buf, s.name_off, s.name_len);
            std::snprintf(buf, sizeof(buf), "asm_fn_%03u", i);
            add_str(buf, s.asm_name_off, s.asm_name_len);
            s.kind = SYM_FUNC;
            s.linkage = LINK_EXTERN;
            s.section = SEC_UNDEF;
            s.is_defined = 0;
            insert_sym_hash(i);
        }
        // Defined functions with __asm__("asm_fn_XXX")
        for (uint32_t i = 0; i < D::kNumFuncs; ++i) {
            auto& s = h.sym[def_base + i];
            std::snprintf(buf, sizeof(buf), "impl_f%03u", i);
            add_str(buf, s.name_off, s.name_len);
            s.asm_name_off = h.sym[i].asm_name_off;
            s.asm_name_len = h.sym[i].asm_name_len;
            s.kind = SYM_FUNC;
            s.linkage = LINK_GLOBAL;
            s.section = SEC_TEXT;
            s.is_defined = 1;
            insert_sym_hash(def_base + i);
        }
        // Direct aliases referencing asm_name targets (misses env.sym_hash)
        const uint32_t alias_base = D::kNumFuncs * 2;
        for (uint32_t i = 0; i < D::kNumAsmAliases; ++i) {
            auto& s = h.sym[alias_base + i];
            std::snprintf(buf, sizeof(buf), "al_asm_%03u", i);
            add_str(buf, s.name_off, s.name_len);
            s.kind = SYM_FUNC;
            s.linkage = LINK_GLOBAL;
            s.is_alias = 1;
            s.alias_off = h.sym[def_base + i].asm_name_off;
            s.alias_len = h.sym[def_base + i].asm_name_len;
            insert_sym_hash(alias_base + i);
        }
        // Chained aliases: chain[0] -> al_asm_000 -> asm_fn_000, chain[k] -> chain[k-1]
        const uint32_t chain_base = alias_base + D::kNumAsmAliases;
        for (uint32_t i = 0; i < D::kNumChained; ++i) {
            auto& s = h.sym[chain_base + i];
            std::snprintf(buf, sizeof(buf), "al_ch_%02u", i);
            add_str(buf, s.name_off, s.name_len);
            s.kind = SYM_FUNC;
            s.linkage = LINK_GLOBAL;
            s.is_alias = 1;
            const auto& tgt = h.sym[i == 0 ? alias_base : (chain_base + i - 1)];
            s.alias_off = tgt.name_off;
            s.alias_len = tgt.name_len;
            insert_sym_hash(chain_base + i);
        }
        // Unresolved alias
        {
            auto& s = h.sym[chain_base + D::kNumChained];
            add_str("al_missing", s.name_off, s.name_len);
            add_str("nonexistent_asm_sym", s.alias_off, s.alias_len);
            s.kind = SYM_FUNC;
            s.linkage = LINK_GLOBAL;
            s.is_alias = 1;
            insert_sym_hash(chain_base + D::kNumChained);
        }

        // Custom sections: .cdata0, .cdata1, .cbss
        add_str(".cdata0", h.sec[0].name_off, h.sec[0].name_len);
        h.sec[0].is_write = 1; h.sec[0].align = 8;
        add_str(".cdata1", h.sec[1].name_off, h.sec[1].name_len);
        h.sec[1].is_write = 1; h.sec[1].align = 16;
        add_str(".cbss", h.sec[2].name_off, h.sec[2].name_len);
        h.sec[2].is_write = 1; h.sec[2].is_nobits = 1; h.sec[2].align = 8;

        // 256 out-of-order data-backed items (reversed data_off order) + zero-sized and nobits items
        for (uint32_t i = 0; i < D::kNumCdata; ++i) {
            uint32_t rev = D::kNumCdata - 1u - i;
            auto& it = h.items[i];
            it.sym_id = UINT32_MAX;
            it.data_off = rev * 16u;
            it.size = 16u;
            it.align = (i & 1u) ? 16u : 8u;
            it.sec_idx = uint8_t(i & 1u);
        }
        for (uint32_t i = 0; i < D::kNumExtraCdata; ++i) {
            auto& it = h.items[D::kNumCdata + i];
            it.sym_id = UINT32_MAX;
            it.data_off = (i & 1u) ? UINT32_MAX : (i * 16u);
            it.size = (i & 1u) ? 8u : 0u;
            it.align = 8u;
            it.sec_idx = (i & 1u) ? 2u : 0u;
        }
        for (uint32_t i = 0; i < D::kNumRelocs; ++i) {
            uint32_t rev = D::kNumCdata - 1u - i;
            auto& rr = h.dr[i];
            rr.offset = rev * 16u + 8u; // interior offset inside item i
            rr.target_id = def_base + (i % D::kNumFuncs);
            rr.target_kind = REL_SYM;
            rr.type = R_X86_64_64;
            rr.src_sec = uint8_t(SEC_FIRST_CUSTOM + (i & 1u));
        }

        gpu::memcpy(d, &h, sizeof(h));
        gpu::queue().parallel_for<EncodeIndexedFuncs>(sycl::range<1>(D::kNumFuncs), [=](sycl::id<1> id) {
            uint32_t j = id[0];
            auto& job = d->jobs[j];
            job.tu_id = 0;
            job.sym_id = def_base + j;
            job.code_off = j * D::kCodeStride;
            X64Asm a{d->code + job.code_off, 0, D::kCodeStride, nullptr, 0, 0, false};
            a.mov_ri32(RAX, int32_t(j + 1));
            a.ret();
            job.code_len = a.pos;
        });

        gpu::k_elf_layout_tus(&d->tu, 1, &d->env, d->jobs, D::kNumFuncs, d->src, &d->out, d->sizes);
        gpu::AlgorithmScratch scratch;
        gpu::exclusive_scan(gpu::queue(), scratch, d->sizes, d->offs, 2);
        uint32_t length = 0;
        gpu::memcpy(&length, d->offs + 1, sizeof(length));
        check(length > 0, "indexed layout length");

        gpu::DeviceBuffer<uint8_t> obj;
        auto elf_buf = obj.ensure(length);
        gpu::memset(elf_buf, 0, length);
        gpu::k_elf_emit_tus(&d->tu, 1, &d->env, d->jobs, d->code, nullptr, d->src, &d->out, d->offs,
                            elf_buf, d->map, D::kNumSyms, 1u);

        std::vector<uint8_t> bytes(length);
        gpu::memcpy(bytes.data(), elf_buf, length);
        gpu::memcpy(&h, d, sizeof(h));

        // Verify all 64 direct asm aliases and 8 chained aliases resolved to defined targets
        for (uint32_t i = 0; i < D::kNumAsmAliases; ++i) {
            const auto& al = h.sym[alias_base + i];
            const auto& fn = h.sym[def_base + i];
            check(al.is_defined == 1 && al.section == SEC_TEXT && al.val == fn.val,
                  "asm_name alias resolution");
        }
        for (uint32_t i = 0; i < D::kNumChained; ++i) {
            const auto& al = h.sym[chain_base + i];
            check(al.is_defined == 1 && al.section == SEC_TEXT && al.val == h.sym[def_base].val,
                  "chained asm_name alias resolution");
        }
        check(h.sym[chain_base + D::kNumChained].is_defined == 0 &&
              h.sym[chain_base + D::kNumChained].section == SEC_UNDEF,
              "unresolved alias must stay undefined");

        // Verify every custom-section data relocation was remapped to item.sec_off + 8
        for (uint32_t i = 0; i < D::kNumRelocs; ++i) {
            check(h.dr[i].offset == h.items[i].sec_off + 8u, "custom data reloc remapping");
        }
        return bytes;
    };

    auto with_hash = run_case(true);
    auto without_hash = run_case(false);
    check(with_hash == without_hash, "tag_hash and linear fallback ELF output differed");
}

int main(int argc, char** argv) {
    if (argc > 2) throw std::invalid_argument("usage: test_elf [output.o]");
    const size_t before = gpu::memory_budget().allocated_bytes;
    test_batch(argc == 2 ? argv[1] : nullptr);
    test_sections();
    test_asm_probe_order();
    test_indexed_layout();
    check(gpu::memory_budget().allocated_bytes == before, "ELF fixtures leaked device storage");
    std::printf("%s, ELF layout, sections and emission passed\n", gpu::caps().name.c_str());
}
