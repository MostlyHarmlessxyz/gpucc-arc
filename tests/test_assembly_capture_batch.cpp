#include "asm_capture_batch.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <typename Error, typename Fn>
void expect_error(Fn&& fn, const char* substr) {
    try {
        fn();
    } catch (const Error& e) {
        if (std::strstr(e.what(), substr)) return;
        std::fprintf(stderr, "FAIL: unexpected error '%s', expected '%s'\n", e.what(), substr);
        std::exit(1);
    }
    std::fprintf(stderr, "FAIL: expected error containing '%s' was not thrown\n", substr);
    std::exit(1);
}

// Minimal mirrors of the compiler POD structs used by Mode 1 / Mode 2 capture
// so this regression suite runs on any host without GPU headers.
constexpr uint32_t kIrNop = 0;
constexpr uint32_t kIrClabel = 1;
constexpr uint32_t kIrInlineAsm = 2;

struct MockIrOp {
    uint32_t op = 0;
    uint32_t r1 = 0;
    uint32_t r2 = 0;
    uint64_t imm = 0;
    bool operator==(const MockIrOp& o) const {
        return op == o.op && r1 == o.r1 && r2 == o.r2 && imm == o.imm;
    }
};

struct MockSymRec {
    uint32_t name_off = 0, name_len = 0;
    uint32_t asm_name_off = 0, asm_name_len = 0;
    uint32_t alias_off = 0, alias_len = 0;
    bool operator==(const MockSymRec& o) const {
        return name_off == o.name_off && name_len == o.name_len &&
               asm_name_off == o.asm_name_off && asm_name_len == o.asm_name_len &&
               alias_off == o.alias_off && alias_len == o.alias_len;
    }
};

struct MockRelocRec {
    uint32_t off = 0, sym = 0;
    bool operator==(const MockRelocRec& o) const { return off == o.off && sym == o.sym; }
};

struct MockCustomSecRec {
    uint32_t name_off = 0, name_len = 0;
    bool operator==(const MockCustomSecRec& o) const {
        return name_off == o.name_off && name_len == o.name_len;
    }
};

struct MockCustomDataItem {
    uint32_t sec = 0, off = 0, len = 0;
    bool operator==(const MockCustomDataItem& o) const {
        return sec == o.sec && off == o.off && len == o.len;
    }
};

struct MockFuncJob {
    uint32_t sym_id = 0;
    uint32_t func_flags = 0;
    bool operator==(const MockFuncJob& o) const {
        return sym_id == o.sym_id && func_flags == o.func_flags;
    }
};

struct MockIrFuncMeta {
    uint32_t ir_off = 0;
    uint32_t ir_len = 0;
    bool operator==(const MockIrFuncMeta& o) const {
        return ir_off == o.ir_off && ir_len == o.ir_len;
    }
};

struct MockTuDesc {
    uint32_t pp_off = 0, pp_len = 0;
    uint32_t func_start = 0, func_count = 0;
};

struct MockTuEnv {
    uint32_t compile_flags = 0;
    uint32_t bss_size = 0;
    const MockSymRec* syms = nullptr;
    uint32_t num_syms = 0, max_syms = 0;
    const uint8_t* rodata = nullptr;
    uint32_t rodata_size = 0, rodata_cap = 0;
    const uint8_t* data = nullptr;
    uint32_t data_size = 0, data_cap = 0;
    const MockRelocRec* data_relocs = nullptr;
    uint32_t num_data_relocs = 0, max_data_relocs = 0;
    const char* synth_names = nullptr;
    uint32_t synth_used = 0, synth_cap = 0;
    const MockCustomSecRec* custom_secs = nullptr;
    uint32_t num_custom_secs = 0, max_custom_secs = 0;
    const MockCustomDataItem* cdata_items = nullptr;
    uint32_t num_cdata_items = 0, max_cdata_items = 0;
    const char* asm_text = nullptr;
    uint32_t asm_text_used = 0, asm_text_cap = 0;
    uint32_t num_top_asms = 0;
    uint32_t top_asm_offs[64]{};
    uint32_t top_asm_lens[64]{};
};

struct MockTuAsmInput {
    uint32_t tu_id = 0;
    uint32_t compile_flags = 0;
    uint32_t pp_off = 0;
    std::vector<char> src_slice;
    const std::vector<char>* pch_src = nullptr;
    std::vector<MockSymRec> syms;
    std::vector<uint8_t> rodata;
    std::vector<uint8_t> data;
    uint32_t bss_size = 0;
    std::vector<MockRelocRec> data_relocs;
    std::vector<char> synth_names;
    std::vector<MockCustomSecRec> custom_secs;
    std::vector<MockCustomDataItem> cdata_items;
    std::vector<char> asm_text;
    std::vector<std::pair<uint32_t, uint32_t>> top_asms;
    std::vector<MockFuncJob> jobs;
    std::vector<MockIrFuncMeta> metas;
    std::vector<MockIrOp> all_ops;
    std::vector<uint32_t> func_op_offs;

    bool operator==(const MockTuAsmInput& o) const {
        bool pch_eq = (pch_src == nullptr && o.pch_src == nullptr) ||
                      (pch_src != nullptr && o.pch_src != nullptr && *pch_src == *o.pch_src);
        return tu_id == o.tu_id && compile_flags == o.compile_flags && pp_off == o.pp_off &&
               src_slice == o.src_slice && pch_eq && syms == o.syms && rodata == o.rodata &&
               data == o.data && bss_size == o.bss_size && data_relocs == o.data_relocs &&
               synth_names == o.synth_names && custom_secs == o.custom_secs &&
               cdata_items == o.cdata_items && asm_text == o.asm_text && top_asms == o.top_asms &&
               jobs == o.jobs && metas == o.metas && all_ops == o.all_ops &&
               func_op_offs == o.func_op_offs;
    }
};

struct MockMiniWavePack {
    std::vector<uint64_t> funcs;
    std::vector<uint64_t> aliases;
    std::vector<MockIrOp> ops;
    std::vector<char> strs;
    std::vector<char> asms;
    bool operator==(const MockMiniWavePack& o) const {
        return funcs == o.funcs && aliases == o.aliases && ops == o.ops &&
               strs == o.strs && asms == o.asms;
    }
};

// Strict deferred-copy mock in-order GPU queue:
// - memcpy_async() records a pending transfer without mutating dst until synchronize().
// - memcpy() records a pending transfer and immediately calls synchronize().
// This detects any code that reads dst before sync or leaves dangling copies on throw.
struct MockAsyncQueue {
    struct PendingCopy {
        void* dst;
        const void* src;
        size_t bytes;
    };
    std::vector<PendingCopy> pending;
    size_t async_copies = 0;
    size_t sync_barriers = 0;
    size_t simulated_sync_us = 0;

    void memcpy_async(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
        if (!dst || !src) throw std::invalid_argument("null pointer in GPU copy");
        pending.push_back({dst, src, bytes});
        ++async_copies;
    }

    void synchronize() {
        if (simulated_sync_us > 0) {
            auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(simulated_sync_us);
            while (std::chrono::steady_clock::now() < end) {}
        }
        for (const auto& c : pending) {
            std::memcpy(c.dst, c.src, c.bytes);
        }
        pending.clear();
        ++sync_barriers;
    }

    void memcpy_sync(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
        memcpy_async(dst, src, bytes);
        synchronize();
    }

    template <class T>
    void download_sync(std::vector<T>& dst, const T* src, size_t n) {
        dst.resize(n);
        memcpy_sync(dst.data(), src, gpu::checked_bytes<T>(n));
    }

    template <class T>
    void download_async(std::vector<T>& dst, const T* src, size_t n) {
        dst.resize(n);
        memcpy_async(dst.data(), src, gpu::checked_bytes<T>(n));
    }
};

struct MockDeviceWave {
    std::vector<char> wave_src;
    std::vector<char> pch_src;
    std::vector<MockTuEnv> envs;
    std::vector<MockTuDesc> tus;
    std::vector<MockFuncJob> jobs;
    std::vector<MockIrFuncMeta> metas;
    std::vector<MockIrOp> ops;

    // Backing storage for per-TU device pointers
    std::vector<std::vector<MockSymRec>> tu_syms;
    std::vector<std::vector<uint8_t>> tu_rodata;
    std::vector<std::vector<uint8_t>> tu_data;
    std::vector<std::vector<MockRelocRec>> tu_relocs;
    std::vector<std::vector<char>> tu_synth;
    std::vector<std::vector<MockCustomSecRec>> tu_csecs;
    std::vector<std::vector<MockCustomDataItem>> tu_cdata;
    std::vector<std::vector<char>> tu_asm;
};

MockDeviceWave build_test_wave(uint32_t num_tus, uint32_t funcs_per_tu, bool add_irregular_patterns) {
    MockDeviceWave w;
    w.pch_src.assign({'p', 'c', 'h', '_', 's', 'y', 'm', '0', '1', '2', '3', '4'});
    w.tu_syms.resize(num_tus);
    w.tu_rodata.resize(num_tus);
    w.tu_data.resize(num_tus);
    w.tu_relocs.resize(num_tus);
    w.tu_synth.resize(num_tus);
    w.tu_csecs.resize(num_tus);
    w.tu_cdata.resize(num_tus);
    w.tu_asm.resize(num_tus);
    w.envs.resize(num_tus);
    w.tus.resize(num_tus);

    for (uint32_t t = 0; t < num_tus; ++t) {
        const uint32_t pp_off = static_cast<uint32_t>(w.wave_src.size());
        std::string src = "tu_" + std::to_string(t) + "_sym_main_label_sec";
        w.wave_src.insert(w.wave_src.end(), src.begin(), src.end());
        const uint32_t pp_len = static_cast<uint32_t>(src.size());

        w.tu_synth[t].assign({'s', 'y', 'n', 't', 'h', '_', char('0' + (t % 10))});
        w.tu_asm[t].assign({'.', 'a', 's', 'm', '_', 'b', 'l', 'o', 'c', 'k', '_', char('0' + (t % 10))});
        w.tu_rodata[t] = {uint8_t(t + 1), uint8_t(t + 2), uint8_t(t + 3)};
        w.tu_data[t] = {uint8_t(t + 10), uint8_t(t + 20)};
        w.tu_relocs[t] = {{0u, 0u}};
        w.tu_csecs[t] = {{pp_off, 4u}};
        w.tu_cdata[t] = {{0u, 0u, 2u}};
        w.tu_syms[t] = {
            {pp_off, 4u, 0x80000000u | 0u, 5u, 0x40000000u | 0u, 4u},
            {pp_off + 2u, 3u, 0u, 0u, 0u, 0u},
        };

        auto& e = w.envs[t];
        e.compile_flags = 0x10u + t;
        e.bss_size = 64u * (t + 1);
        e.syms = w.tu_syms[t].data();
        e.num_syms = e.max_syms = static_cast<uint32_t>(w.tu_syms[t].size());
        e.rodata = w.tu_rodata[t].data();
        e.rodata_size = e.rodata_cap = static_cast<uint32_t>(w.tu_rodata[t].size());
        e.data = w.tu_data[t].data();
        e.data_size = e.data_cap = static_cast<uint32_t>(w.tu_data[t].size());
        e.data_relocs = w.tu_relocs[t].data();
        e.num_data_relocs = e.max_data_relocs = static_cast<uint32_t>(w.tu_relocs[t].size());
        e.synth_names = w.tu_synth[t].data();
        e.synth_used = e.synth_cap = static_cast<uint32_t>(w.tu_synth[t].size());
        e.custom_secs = w.tu_csecs[t].data();
        e.num_custom_secs = e.max_custom_secs = static_cast<uint32_t>(w.tu_csecs[t].size());
        e.cdata_items = w.tu_cdata[t].data();
        e.num_cdata_items = e.max_cdata_items = static_cast<uint32_t>(w.tu_cdata[t].size());
        e.asm_text = w.tu_asm[t].data();
        e.asm_text_used = e.asm_text_cap = static_cast<uint32_t>(w.tu_asm[t].size());
        e.num_top_asms = 1;
        e.top_asm_offs[0] = 0;
        e.top_asm_lens[0] = 5;

        uint32_t fstart = static_cast<uint32_t>(w.jobs.size());
        uint32_t fcnt = (add_irregular_patterns && t == 0) ? 0u : funcs_per_tu;
        w.tus[t] = {pp_off, pp_len, fstart, fcnt};

        for (uint32_t f = 0; f < fcnt; ++f) {
            bool skipped = add_irregular_patterns && (t == 1) && (f == 2);
            w.jobs.push_back({f % e.num_syms, skipped ? 16u : 0u});
            if (skipped) {
                w.metas.push_back({0u, 0u});
                continue;
            }
            // Insert an arena gap for TU 2 at function 3 to exercise non-contiguous splits.
            if (add_irregular_patterns && t == 2 && f == 3) {
                w.ops.push_back({kIrNop, 99u, 99u, 0xdeadbeefULL});
            }
            uint32_t ir_off = static_cast<uint32_t>(w.ops.size());
            uint32_t ir_len = 4u + (f % 3u);
            for (uint32_t k = 0; k < ir_len; ++k) {
                if (k == 1) {
                    uint64_t imm = (uint64_t(4u) << 32) | uint64_t(pp_off + 1u);
                    w.ops.push_back({kIrClabel, t, f, imm});
                } else if (k == 2) {
                    uint64_t imm = (uint64_t(4u) << 32) | uint64_t(2u);
                    w.ops.push_back({kIrInlineAsm, t, f, imm});
                } else {
                    w.ops.push_back({kIrNop, t, f, (uint64_t(f) << 16) | k});
                }
            }
            w.metas.push_back({ir_off, ir_len});
        }
        // Swap two function metas in TU 3 to test out-of-order ir_off.
        if (add_irregular_patterns && t == 3 && fcnt >= 4) {
            std::swap(w.metas[fstart + 1], w.metas[fstart + 3]);
        }
    }
    return w;
}

// Reference serial SYCL Mode 2 capture (original capture_full behavior).
std::vector<MockTuAsmInput> run_serial_sycl_mode2(
    MockAsyncQueue& q, const MockDeviceWave& w, const std::vector<uint32_t>& full_tus,
    std::shared_ptr<std::vector<char>>& pch_out) {
    std::vector<MockTuAsmInput> out;
    for (uint32_t t : full_tus) {
        MockTuEnv e{};
        MockTuDesc td{};
        q.memcpy_sync(&e, w.envs.data() + t, sizeof(e));
        q.memcpy_sync(&td, w.tus.data() + t, sizeof(td));
        if (size_t(td.pp_off) + td.pp_len > w.wave_src.size() || e.data_size > e.data_cap ||
            e.rodata_size > e.rodata_cap || e.num_data_relocs > e.max_data_relocs ||
            e.num_cdata_items > e.max_cdata_items)
            throw std::runtime_error("invalid full-assembly TU storage");
        if (!pch_out && !w.pch_src.empty()) {
            pch_out = std::make_shared<std::vector<char>>();
            q.download_sync(*pch_out, w.pch_src.data(), w.pch_src.size());
        }
        auto& fi = out.emplace_back();
        fi.tu_id = t;
        fi.compile_flags = e.compile_flags;
        fi.pch_src = pch_out.get();
        fi.bss_size = e.bss_size;
        q.download_sync(fi.src_slice, w.wave_src.data() + td.pp_off, td.pp_len);
        q.download_sync(fi.syms, e.syms, e.num_syms);
        q.download_sync(fi.rodata, e.rodata, e.rodata_size);
        q.download_sync(fi.data, e.data, e.data_size);
        q.download_sync(fi.data_relocs, e.data_relocs, e.num_data_relocs);
        q.download_sync(fi.synth_names, e.synth_names, e.synth_used);
        q.download_sync(fi.custom_secs, e.custom_secs, e.num_custom_secs);
        q.download_sync(fi.cdata_items, e.cdata_items, e.num_cdata_items);
        q.download_sync(fi.asm_text, e.asm_text, e.asm_text_used);
        for (uint32_t i = 0; i < e.num_top_asms; ++i) {
            if (size_t(e.top_asm_offs[i]) + e.top_asm_lens[i] > e.asm_text_used)
                throw std::runtime_error("invalid top-level assembly slice");
            fi.top_asms.emplace_back(e.top_asm_offs[i], e.top_asm_lens[i]);
        }
        fi.pp_off = td.pp_off;
        auto check_name = [&](uint32_t off, uint32_t len) {
            if (!len) return;
            size_t limit = off & 0x80000000u ? e.synth_used :
                           off & 0x40000000u ? w.pch_src.size() : td.pp_len;
            if (!(off & 0xc0000000u)) {
                if (off < td.pp_off) throw std::runtime_error("invalid full-assembly source offset");
                off -= td.pp_off;
            }
            if (size_t(off & 0x3fffffffu) + len > limit)
                throw std::runtime_error("invalid full-assembly source length");
        };
        for (const auto& sym : fi.syms) {
            check_name(sym.name_off, sym.name_len);
            check_name(sym.asm_name_off, sym.asm_name_len);
            check_name(sym.alias_off, sym.alias_len);
        }
        for (const auto& sec : fi.custom_secs) check_name(sec.name_off, sec.name_len);
        if (!td.func_count) continue;
        q.download_sync(fi.jobs, w.jobs.data() + td.func_start, td.func_count);
        q.download_sync(fi.metas, w.metas.data() + td.func_start, td.func_count);
        for (size_t i = 0; i < td.func_count; ++i) {
            const auto& m = fi.metas[i];
            const auto& job = fi.jobs[i];
            fi.func_op_offs.push_back(gpu::checked_offset(fi.all_ops.size()));
            if (job.func_flags & 16u) continue;
            if (size_t(m.ir_off) + m.ir_len > w.ops.size() || !m.ir_len || job.sym_id >= e.num_syms)
                throw std::runtime_error("invalid full-assembly function");
            fi.all_ops.resize(gpu::checked_offset(gpu::checked_add(fi.all_ops.size(), m.ir_len)));
            auto* ops = fi.all_ops.data() + fi.func_op_offs.back();
            q.memcpy_sync(ops, w.ops.data() + m.ir_off, gpu::checked_bytes<MockIrOp>(m.ir_len));
            for (size_t j = 0; j < m.ir_len; ++j) {
                if (ops[j].op == kIrClabel) check_name(uint32_t(ops[j].imm), ops[j].imm >> 32);
                if (ops[j].op == kIrInlineAsm &&
                    size_t(uint32_t(ops[j].imm)) + (ops[j].imm >> 32) > e.asm_text_used)
                    throw std::runtime_error("invalid full-assembly IR slice");
            }
        }
    }
    return out;
}

// Batched 3-phase SYCL Mode 2 capture (mirrors src/sycl_assembly.cu capture_full_wave).
std::vector<MockTuAsmInput> run_batched_sycl_mode2(
    MockAsyncQueue& q, const MockDeviceWave& w, const std::vector<uint32_t>& full_tus,
    std::shared_ptr<std::vector<char>>& pch_out, size_t* ir_copy_count = nullptr) {
    std::vector<MockTuAsmInput> out;
    const size_t count = full_tus.size();
    if (!count) return out;

    // Phase 1
    std::vector<MockTuEnv> envs(count);
    std::vector<MockTuDesc> tds(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t t = full_tus[i];
        q.memcpy_async(&envs[i], w.envs.data() + t, sizeof(MockTuEnv));
        q.memcpy_async(&tds[i], w.tus.data() + t, sizeof(MockTuDesc));
    }
    if (!pch_out && !w.pch_src.empty()) {
        pch_out = std::make_shared<std::vector<char>>();
        q.download_async(*pch_out, w.pch_src.data(), w.pch_src.size());
    }
    q.synchronize();

    // Phase 2 validation before queuing copies
    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        if (size_t(td.pp_off) + td.pp_len > w.wave_src.size() || e.data_size > e.data_cap ||
            e.rodata_size > e.rodata_cap || e.num_data_relocs > e.max_data_relocs ||
            e.num_cdata_items > e.max_cdata_items)
            throw std::runtime_error("invalid full-assembly TU storage");
        for (uint32_t k = 0; k < e.num_top_asms; ++k) {
            if (size_t(e.top_asm_offs[k]) + e.top_asm_lens[k] > e.asm_text_used)
                throw std::runtime_error("invalid top-level assembly slice");
        }
    }

    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        auto& fi = out[i];
        fi.tu_id = full_tus[i];
        fi.compile_flags = e.compile_flags;
        fi.pch_src = pch_out.get();
        fi.bss_size = e.bss_size;
        fi.pp_off = td.pp_off;
        q.download_async(fi.src_slice, w.wave_src.data() + td.pp_off, td.pp_len);
        q.download_async(fi.syms, e.syms, e.num_syms);
        q.download_async(fi.rodata, e.rodata, e.rodata_size);
        q.download_async(fi.data, e.data, e.data_size);
        q.download_async(fi.data_relocs, e.data_relocs, e.num_data_relocs);
        q.download_async(fi.synth_names, e.synth_names, e.synth_used);
        q.download_async(fi.custom_secs, e.custom_secs, e.num_custom_secs);
        q.download_async(fi.cdata_items, e.cdata_items, e.num_cdata_items);
        q.download_async(fi.asm_text, e.asm_text, e.asm_text_used);
        fi.top_asms.reserve(e.num_top_asms);
        for (uint32_t k = 0; k < e.num_top_asms; ++k)
            fi.top_asms.emplace_back(e.top_asm_offs[k], e.top_asm_lens[k]);
        if (td.func_count) {
            q.download_async(fi.jobs, w.jobs.data() + td.func_start, td.func_count);
            q.download_async(fi.metas, w.metas.data() + td.func_start, td.func_count);
        }
    }
    q.synchronize();

    auto check_name = [&](const MockTuEnv& e, const MockTuDesc& td, uint32_t off, uint32_t len) {
        if (!len) return;
        size_t limit = off & 0x80000000u ? e.synth_used :
                       off & 0x40000000u ? w.pch_src.size() : td.pp_len;
        if (!(off & 0xc0000000u)) {
            if (off < td.pp_off) throw std::runtime_error("invalid full-assembly source offset");
            off -= td.pp_off;
        }
        if (size_t(off & 0x3fffffffu) + len > limit)
            throw std::runtime_error("invalid full-assembly source length");
    };

    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        const auto& fi = out[i];
        for (const auto& sym : fi.syms) {
            check_name(e, td, sym.name_off, sym.name_len);
            check_name(e, td, sym.asm_name_off, sym.asm_name_len);
            check_name(e, td, sym.alias_off, sym.alias_len);
        }
        for (const auto& sec : fi.custom_secs) check_name(e, td, sec.name_off, sec.name_len);
    }

    // Phase 3
    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        auto& fi = out[i];
        if (!td.func_count) continue;
        fi.func_op_offs.reserve(td.func_count);
        size_t total_ops = 0;
        for (size_t f = 0; f < td.func_count; ++f) {
            const auto& m = fi.metas[f];
            const auto& job = fi.jobs[f];
            fi.func_op_offs.push_back(gpu::checked_offset(total_ops));
            if (job.func_flags & 16u) continue;
            if (size_t(m.ir_off) + m.ir_len > w.ops.size() || !m.ir_len || job.sym_id >= e.num_syms)
                throw std::runtime_error("invalid full-assembly function");
            total_ops = gpu::checked_offset(gpu::checked_add(total_ops, m.ir_len));
        }
        fi.all_ops.resize(total_ops);
    }

    bool any_ops = false;
    for (size_t i = 0; i < count; ++i) {
        const auto& td = tds[i];
        auto& fi = out[i];
        if (!td.func_count) continue;
        any_ops |= gpu::coalesce_ir_copy_spans(
            td.func_count, fi.metas, fi.func_op_offs,
            [&](size_t f) { return (fi.jobs[f].func_flags & 16u) != 0; },
            [&](size_t dst, size_t src, size_t len) {
                if (ir_copy_count) ++(*ir_copy_count);
                q.memcpy_async(fi.all_ops.data() + dst, w.ops.data() + src,
                               gpu::checked_bytes<MockIrOp>(len));
            });
    }
    if (any_ops) q.synchronize();

    for (size_t i = 0; i < count; ++i) {
        const auto& e = envs[i];
        const auto& td = tds[i];
        const auto& fi = out[i];
        for (size_t f = 0; f < td.func_count; ++f) {
            if (fi.jobs[f].func_flags & 16u) continue;
            const auto& m = fi.metas[f];
            const auto* ops = fi.all_ops.data() + fi.func_op_offs[f];
            for (size_t j = 0; j < m.ir_len; ++j) {
                if (ops[j].op == kIrClabel) check_name(e, td, uint32_t(ops[j].imm), ops[j].imm >> 32);
                if (ops[j].op == kIrInlineAsm &&
                    size_t(uint32_t(ops[j].imm)) + (ops[j].imm >> 32) > e.asm_text_used)
                    throw std::runtime_error("invalid full-assembly IR slice");
            }
        }
    }
    return out;
}

void test_coalesce_ir_copy_spans() {
    struct Span { size_t dst, src, len; };
    auto run = [](const std::vector<MockIrFuncMeta>& metas,
                  const std::vector<uint32_t>& offs,
                  const std::vector<bool>& skip) {
        std::vector<Span> spans;
        bool any = gpu::coalesce_ir_copy_spans(
            metas.size(), metas, offs,
            [&](size_t i) { return skip[i]; },
            [&](size_t d, size_t s, size_t l) { spans.push_back({d, s, l}); });
        check(any == !spans.empty(), "coalesce return value matches non-empty spans");
        return spans;
    };

    // Empty
    check(run({}, {}, {}).empty(), "empty spans");

    // All skipped or zero-len
    check(run({{0, 5}, {5, 0}}, {0, 0}, {true, false}).empty(), "all skipped/empty spans");

    // Single span
    {
        auto s = run({{100, 12}}, {0}, {false});
        check(s.size() == 1 && s[0].dst == 0 && s[0].src == 100 && s[0].len == 12, "single span");
    }

    // Contiguous run with skipped function in the middle
    {
        auto s = run({{10, 5}, {999, 7}, {15, 8}, {23, 4}},
                     {0, 5, 5, 13},
                     {false, true, false, false});
        check(s.size() == 1 && s[0].dst == 0 && s[0].src == 10 && s[0].len == 17,
              "contiguous spans merge across skipped function");
    }

    // Gap + out-of-order + second contiguous run
    {
        auto s = run({{10, 5}, {15, 5}, {30, 4}, {0, 3}, {3, 6}},
                     {0, 5, 10, 14, 17},
                     {false, false, false, false, false});
        check(s.size() == 3, "expected 3 coalesced spans");
        check(s[0].dst == 0 && s[0].src == 10 && s[0].len == 10, "span 0");
        check(s[1].dst == 10 && s[1].src == 30 && s[1].len == 4, "span 1");
        check(s[2].dst == 14 && s[2].src == 0 && s[2].len == 9, "span 2");
    }
}

void test_mode1_mini_gas_batch() {
    MockMiniWavePack dev;
    dev.funcs = {11, 22, 33, 44};
    dev.aliases = {101, 202};
    dev.ops = {{kIrNop, 1, 2, 3}, {kIrInlineAsm, 4, 5, 6}};
    dev.strs = {'f', 'o', 'o', 'b', 'a', 'r'};
    dev.asms = {'n', 'o', 'p', '\n'};

    MockAsyncQueue q_serial, q_batch;
    MockMiniWavePack out_serial, out_batch;

    q_serial.download_sync(out_serial.funcs, dev.funcs.data(), dev.funcs.size());
    q_serial.download_sync(out_serial.aliases, dev.aliases.data(), dev.aliases.size());
    q_serial.download_sync(out_serial.ops, dev.ops.data(), dev.ops.size());
    q_serial.download_sync(out_serial.strs, dev.strs.data(), dev.strs.size());
    q_serial.download_sync(out_serial.asms, dev.asms.data(), dev.asms.size());

    q_batch.download_async(out_batch.funcs, dev.funcs.data(), dev.funcs.size());
    q_batch.download_async(out_batch.aliases, dev.aliases.data(), dev.aliases.size());
    q_batch.download_async(out_batch.ops, dev.ops.data(), dev.ops.size());
    q_batch.download_async(out_batch.strs, dev.strs.data(), dev.strs.size());
    q_batch.download_async(out_batch.asms, dev.asms.data(), dev.asms.size());
    q_batch.synchronize();

    check(q_serial.sync_barriers == 5, "serial Mode 1 executes 5 barriers");
    check(q_batch.sync_barriers == 1, "batched Mode 1 executes 1 barrier");
    check(q_batch.async_copies == 5, "batched Mode 1 queues 5 async copies");
    check(out_serial == out_batch, "batched Mode 1 output matches serial byte-for-byte");
}

void test_mode2_equivalence_and_sync_bounds() {
    auto wave = build_test_wave(6, 6, true);
    std::vector<uint32_t> full_tus = {0, 1, 2, 3, 4, 5};

    MockAsyncQueue q_serial, q_batch;
    std::shared_ptr<std::vector<char>> pch_serial, pch_batch;
    size_t ir_copies = 0;

    auto serial_res = run_serial_sycl_mode2(q_serial, wave, full_tus, pch_serial);
    auto batch_res = run_batched_sycl_mode2(q_batch, wave, full_tus, pch_batch, &ir_copies);

    check(serial_res == batch_res, "batched Mode 2 TuAsmInput matches serial byte-for-byte");
    check(q_batch.sync_barriers == 3, "batched Mode 2 executes exactly 3 sync barriers");
    check(q_serial.sync_barriers > 90, "serial Mode 2 executes linear sync barriers");
    // TU 0: 0 funcs; TU 1: 5 live (1 span); TU 2: 6 live w/ 1 gap (2 spans);
    // TU 3: 6 live w/ swap (5 spans); TU 4: 6 live (1 span); TU 5: 6 live (1 span) => 10 spans vs 29 live funcs
    check(ir_copies == 10, "contiguous IR spans coalesced across all Mode 2 TUs");

    // Wave with 0 functions across all Mode 2 TUs should execute only 2 sync barriers.
    auto empty_fn_wave = build_test_wave(3, 0, false);
    MockAsyncQueue q_two;
    std::shared_ptr<std::vector<char>> pch_two;
    run_batched_sycl_mode2(q_two, empty_fn_wave, {0, 1, 2}, pch_two);
    check(q_two.sync_barriers == 2, "Mode 2 wave with 0 functions skips Phase 3 barrier");
}

void test_bounds_checks_and_exception_safety() {
    auto run_bad = [](auto mutate, const char* expected_msg) {
        auto wave = build_test_wave(2, 3, false);
        mutate(wave);
        MockAsyncQueue q;
        std::shared_ptr<std::vector<char>> pch;
        expect_error<std::runtime_error>(
            [&] { run_batched_sycl_mode2(q, wave, {0, 1}, pch); }, expected_msg);
        check(q.pending.empty(), "no dangling in-flight async copies after exception");
    };

    run_bad([](MockDeviceWave& w) { w.envs[1].data_size = w.envs[1].data_cap + 1; },
            "invalid full-assembly TU storage");
    run_bad([](MockDeviceWave& w) { w.envs[1].top_asm_lens[0] = w.envs[1].asm_text_used + 1; },
            "invalid top-level assembly slice");
    run_bad([](MockDeviceWave& w) { w.tu_syms[1][0].name_off = 0; },
            "invalid full-assembly source offset");
    run_bad([](MockDeviceWave& w) { w.tu_syms[1][0].name_len = 999; },
            "invalid full-assembly source length");
    run_bad([](MockDeviceWave& w) { w.metas[4].ir_len = 0; },
            "invalid full-assembly function");
    run_bad([](MockDeviceWave& w) { w.metas[4].ir_off = static_cast<uint32_t>(w.ops.size()); },
            "invalid full-assembly function");
    run_bad([](MockDeviceWave& w) { w.jobs[4].sym_id = 999; },
            "invalid full-assembly function");
    run_bad([](MockDeviceWave& w) {
        for (auto& op : w.ops) {
            if (op.op == kIrClabel) {
                op.imm = (uint64_t(999u) << 32) | uint64_t(w.tus[0].pp_off);
                break;
            }
        }
    }, "invalid full-assembly source length");
    run_bad([](MockDeviceWave& w) {
        for (auto& op : w.ops) {
            if (op.op == kIrInlineAsm) {
                op.imm = (uint64_t(999u) << 32) | 0u;
                break;
            }
        }
    }, "invalid full-assembly IR slice");
}

void benchmark_mode2_wave() {
    constexpr uint32_t kNumTus = 8;
    constexpr uint32_t kFuncsPerTu = 32;
    auto wave = build_test_wave(kNumTus, kFuncsPerTu, false);
    std::vector<uint32_t> full_tus;
    for (uint32_t t = 0; t < kNumTus; ++t) full_tus.push_back(t);

    MockAsyncQueue q_serial, q_batch;
    q_serial.simulated_sync_us = 20;
    q_batch.simulated_sync_us = 20;

    std::shared_ptr<std::vector<char>> pch_serial, pch_batch;
    size_t ir_copies = 0;

    auto t0 = std::chrono::steady_clock::now();
    auto r_serial = run_serial_sycl_mode2(q_serial, wave, full_tus, pch_serial);
    auto t1 = std::chrono::steady_clock::now();
    auto r_batch = run_batched_sycl_mode2(q_batch, wave, full_tus, pch_batch, &ir_copies);
    auto t2 = std::chrono::steady_clock::now();

    double serial_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double batch_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    check(r_serial == r_batch, "benchmark wave outputs match byte-for-byte");
    check(q_batch.sync_barriers == 3, "benchmark batched sync barriers == 3");
    check(ir_copies == kNumTus, "benchmark coalesced 256 function IR copies to 8");
    check(batch_ms < serial_ms * 0.25, "batched capture latency significantly lower than serial");

    std::printf("Mode 2 wave benchmark (%u TUs x %u funcs = %u funcs):\n"
                "  Before (serial):  sync_barriers=%zu, ir_copies=%u, latency=%.2f ms\n"
                "  After  (batched): sync_barriers=%zu, ir_copies=%zu, latency=%.2f ms (%.1fx faster)\n",
                kNumTus, kFuncsPerTu, kNumTus * kFuncsPerTu,
                q_serial.sync_barriers, kNumTus * kFuncsPerTu, serial_ms,
                q_batch.sync_barriers, ir_copies, batch_ms, serial_ms / batch_ms);
}

} // namespace

int main() {
    test_coalesce_ir_copy_spans();
    test_mode1_mini_gas_batch();
    test_mode2_equivalence_and_sync_bounds();
    test_bounds_checks_and_exception_safety();
    benchmark_mode2_wave();
    std::puts("ALL assembly capture batch tests passed!");
    return 0;
}
