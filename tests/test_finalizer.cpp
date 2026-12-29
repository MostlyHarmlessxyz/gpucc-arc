#include "host_asm_emit.hpp"
#include "vfs_thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static size_t count_process_threads() {
    size_t count = 0;
    DIR* d = ::opendir("/proc/self/task");
    if (!d) return 0;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] != '.') count++;
    }
    ::closedir(d);
    return count;
}

static std::vector<uint8_t> read_file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    check(bool(in), "failed to open output file for reading");
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

struct TempDir {
    fs::path dir;
    TempDir() {
        char tmpl[] = "/tmp/gpucc-finalizer-XXXXXX";
        check(::mkdtemp(tmpl) != nullptr, "mkdtemp failed");
        dir = tmpl;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// 1. Verify VfsThreadPool caller mutex, exception propagation, and run_workers cap.
static void test_vfs_thread_pool() {
    VfsThreadPool pool(8);
    check(pool.num_workers() == 8, "pool worker count mismatch");

    // Concurrent callers hammering parallel_for simultaneously must not corrupt pool state.
    constexpr int kCallers = 6;
    constexpr int kRounds = 40;
    std::atomic<bool> failed{false};
    std::vector<std::thread> callers;
    for (int c = 0; c < kCallers; c++) {
        callers.emplace_back([&, c]() {
            for (int r = 0; r < kRounds; r++) {
                constexpr size_t kItems = 64;
                std::vector<int> out(kItems, 0);
                int tag = c * 1000 + r + 1;
                pool.parallel_for(kItems, [&](size_t i) {
                    out[i] = tag + (int)i;
                }, 2);
                for (size_t i = 0; i < kItems; i++) {
                    if (out[i] != tag + (int)i) failed.store(true);
                }
            }
        });
    }
    for (auto& t : callers) t.join();
    check(!failed.load(), "concurrent parallel_for callers corrupted results");

    // Verify exception propagation and pool usability afterwards.
    bool caught = false;
    try {
        pool.parallel_for(32, [](size_t i) {
            if (i == 7) throw std::runtime_error("boom");
        }, 2);
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "boom");
    }
    check(caught, "exception was not propagated from parallel_for");

    std::atomic<size_t> post_sum{0};
    pool.parallel_for(32, [&](size_t i) { post_sum.fetch_add(i + 1); }, 2);
    check(post_sum.load() == 32 * 33 / 2, "pool unusable after exception");

    // Verify run_workers caps concurrency to requested worker count.
    std::atomic<size_t> active{0}, peak{0}, ran{0};
    pool.run_workers(3, [&](size_t) {
        size_t cur = active.fetch_add(1) + 1;
        size_t prev = peak.load();
        while (cur > prev && !peak.compare_exchange_weak(prev, cur)) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        ran.fetch_add(1);
        active.fetch_sub(1);
    });
    check(ran.load() == 3, "run_workers did not execute exact worker count");
    check(peak.load() <= 3, "run_workers exceeded concurrency cap");
}

// Build a synthetic wave with pure-GPU TUs, Mini-GAS TUs, and a Full-GAS TU.
static void build_synthetic_wave(uint32_t num_tus,
                                 CompiledObjResult& out,
                                 host_asm::MiniGasWavePack& mini_pack,
                                 std::vector<host_asm::TuAsmInput>& full_inputs) {
    // Assemble a real minimal ELF64 object for base TUs.
    std::vector<uint8_t> base_obj;
    check(host_asm::assemble_gas_to_obj(
              ".text\n.globl base_fn\nbase_fn:\n\tmovl $7, %eax\n\tret\n",
              0, base_obj),
          "failed to assemble synthetic base ELF64 object");
    check(base_obj.size() >= 64 && std::memcmp(base_obj.data(), "\x7f""ELF", 4) == 0,
          "base object is not valid ELF64");

    out = CompiledObjResult{};
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.assign(num_tus, 0);
    out.elf_buf.reserve(base_obj.size() * num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        out.tu_off[t] = (uint32_t)out.elf_buf.size();
        out.tu_size[t] = (uint32_t)base_obj.size();
        out.elf_buf.insert(out.elf_buf.end(), base_obj.begin(), base_obj.end());
    }
    out.total_bytes = out.elf_buf.size();

    mini_pack = host_asm::MiniGasWavePack{};
    full_inputs.clear();

    // Add Mini-GAS TUs (every 8th TU starting at 1) with an in-process inline-asm function.
    const char* asm_str = "nop";
    mini_pack.asms.assign(asm_str, asm_str + 3);
    for (uint32_t t = 1; t < num_tus; t += 8) {
        std::string fname = "mini_asm_" + std::to_string(t);
        uint32_t name_off = (uint32_t)mini_pack.strs.size();
        mini_pack.strs.insert(mini_pack.strs.end(), fname.begin(), fname.end());

        uint32_t op_off = (uint32_t)mini_pack.ops.size();
        IrOp ia{};
        ia.op = IR_INLINE_ASM;
        ia.imm = (3ULL << 32) | 0ULL;
        mini_pack.ops.push_back(ia);

        IrOp ret{};
        ret.op = IR_RET;
        mini_pack.ops.push_back(ret);

        host_asm::MiniFuncDesc fd{};
        fd.sym_id = 1;
        fd.name_off = name_off;
        fd.name_len = (uint32_t)fname.size();
        fd.op_off = op_off;
        fd.op_len = 2;
        fd.linkage = LINK_GLOBAL;

        host_asm::MiniTuSlice sl{};
        sl.tu_id = t;
        sl.func_off = (uint32_t)mini_pack.funcs.size();
        sl.func_cnt = 1;
        mini_pack.funcs.push_back(fd);
        mini_pack.tus.push_back(sl);
    }

    // Add one Full-GAS TU at index 0.
    {
        host_asm::TuAsmInput fi{};
        fi.tu_id = 0;
        const std::string top = ".text\n.globl full_asm_0\nfull_asm_0:\n\txorl %eax, %eax\n\tret\n";
        fi.asm_text.assign(top.begin(), top.end());
        fi.top_asms.push_back({0u, (uint32_t)top.size()});
        full_inputs.push_back(std::move(fi));
    }
}

// 2. Verify precreated O_WRONLY reuse (no O_TRUNC), fallback on missing file,
//    pooled execution (zero new threads spawned), un-precreated >= 64 files,
//    single-file -o, and multi-wave --emit-archive.
static void test_finalizer_paths() {
    // Pre-warm global_vfs_pool() just like DaemonState::init_once().
    global_vfs_pool().parallel_for(global_vfs_pool().num_workers(), [](size_t) {}, 1);
    const size_t baseline_threads = count_process_threads();

    constexpr uint32_t kWaveTus = 72;
    CompiledObjResult out_ref;
    host_asm::MiniGasWavePack mini_ref;
    std::vector<host_asm::TuAsmInput> full_ref;
    build_synthetic_wave(kWaveTus, out_ref, mini_ref, full_ref);
    host_asm::attach_finalizer(out_ref, kWaveTus, false, std::move(mini_ref), std::move(full_ref), nullptr);
    check(bool(out_ref.async_finalize_and_write), "attach_finalizer did not attach callback");

    // 2a. Un-precreated directory output (>= 64 files, exercises bounded worker cap).
    TempDir unpre_dir;
    OutputSink unpre_sink;
    unpre_sink.dir_fd = ::open(unpre_dir.dir.c_str(), O_RDONLY | O_DIRECTORY);
    check(unpre_sink.dir_fd >= 0, "failed to open unpre_dir");
    unpre_sink.precreated = false;
    for (uint32_t t = 0; t < kWaveTus; t++) {
        std::string rel = "tu_" + std::to_string(t) + ".o";
        unpre_sink.rel_names.push_back(rel);
        unpre_sink.paths.push_back((unpre_dir.dir / rel).string());
    }
    check(out_ref.async_finalize_and_write(unpre_sink, false), "un-precreated wave finalize failed");
    ::close(unpre_sink.dir_fd);

    std::vector<std::vector<uint8_t>> expected_objs(kWaveTus);
    for (uint32_t t = 0; t < kWaveTus; t++) {
        expected_objs[t] = read_file_bytes(unpre_sink.paths[t]);
        check(expected_objs[t].size() >= 64 &&
                  std::memcmp(expected_objs[t].data(), "\x7f""ELF", 4) == 0,
              "un-precreated output is not valid ELF64");
    }

    // 2b. Precreated directory output (O_WRONLY without O_TRUNC) + missing-file fallback.
    TempDir pre_dir;
    OutputSink pre_sink;
    pre_sink.dir_fd = ::open(pre_dir.dir.c_str(), O_RDONLY | O_DIRECTORY);
    check(pre_sink.dir_fd >= 0, "failed to open pre_dir");
    pre_sink.precreated = true;
    for (uint32_t t = 0; t < kWaveTus; t++) {
        std::string rel = "tu_" + std::to_string(t) + ".o";
        pre_sink.rel_names.push_back(rel);
        pre_sink.paths.push_back((pre_dir.dir / rel).string());
        if (t == kWaveTus - 1) {
            // Deliberately skip precreating the last file to verify fallback to O_CREAT|O_TRUNC.
            continue;
        }
        int fd = ::openat(pre_sink.dir_fd, rel.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        check(fd >= 0, "failed to precreate file");
        if (t == 2) {
            // Sentinel test: pre-fill larger than expected_objs[2] to prove O_WRONLY
            // does NOT pass O_TRUNC (trailing sentinel bytes survive!).
            std::vector<uint8_t> sentinel(expected_objs[2].size() + 32, 0xA5);
            check(::write(fd, sentinel.data(), sentinel.size()) == (ssize_t)sentinel.size(),
                  "failed to write sentinel");
        }
        ::close(fd);
    }

    // Verify no new threads are created during precreated inline-asm wave finalization.
    std::atomic<bool> monitor_stop{false};
    std::atomic<size_t> max_threads{baseline_threads};
    std::thread monitor([&]() {
        while (!monitor_stop.load(std::memory_order_relaxed)) {
            size_t cur = count_process_threads();
            size_t prev = max_threads.load(std::memory_order_relaxed);
            while (cur > prev && !max_threads.compare_exchange_weak(prev, cur)) {}
        }
    });
    const size_t expected_max_threads = baseline_threads + 1; // +1 for monitor itself

    check(out_ref.async_finalize_and_write(pre_sink, false), "precreated wave finalize failed");
    monitor_stop.store(true, std::memory_order_relaxed);
    monitor.join();
    ::close(pre_sink.dir_fd);

    if (baseline_threads > 0) {
        check(max_threads.load() <= expected_max_threads,
              "async_finalize_and_write spawned unexpected worker threads instead of using global_vfs_pool");
    }

    for (uint32_t t = 0; t < kWaveTus; t++) {
        auto actual = read_file_bytes(pre_sink.paths[t]);
        if (t == 2) {
            // Must NOT have been truncated (O_WRONLY without O_TRUNC):
            check(actual.size() == expected_objs[2].size() + 32,
                  "precreated file was truncated (O_TRUNC was used instead of O_WRONLY)");
            check(std::memcmp(actual.data(), expected_objs[2].data(), expected_objs[2].size()) == 0,
                  "precreated sentinel prefix bytes mismatch");
            for (size_t k = expected_objs[2].size(); k < actual.size(); k++) {
                check(actual[k] == 0xA5, "precreated sentinel tail corrupted");
            }
        } else {
            check(actual == expected_objs[t], "precreated object bytes differ from reference");
        }
    }

    // 2c. Single-file -o output (dir_fd = -1, precreated = false).
    TempDir single_dir;
    CompiledObjResult out_single;
    host_asm::MiniGasWavePack mini_single;
    std::vector<host_asm::TuAsmInput> full_single;
    build_synthetic_wave(1, out_single, mini_single, full_single);
    host_asm::attach_finalizer(out_single, 1, false, std::move(mini_single), std::move(full_single), nullptr);
    OutputSink single_sink;
    single_sink.dir_fd = -1;
    single_sink.precreated = false;
    single_sink.paths.push_back((single_dir.dir / "single.o").string());
    single_sink.rel_names.push_back("single.o");
    check(out_single.async_finalize_and_write(single_sink, false), "single-file finalize failed");
    auto single_bytes = read_file_bytes(single_sink.paths[0]);
    check(single_bytes == expected_objs[0], "single-file object bytes differ from reference");

    // 2d. Multi-wave --emit-archive output (append = false then append = true).
    TempDir ar_dir;
    OutputSink ar_sink;
    ar_sink.archive_path = (ar_dir.dir / "libtest.a").string();
    ar_sink.dir_fd = -1;
    ar_sink.precreated = false;
    for (uint32_t t = 0; t < kWaveTus; t++) {
        std::string rel = "tu_" + std::to_string(t) + ".o";
        ar_sink.rel_names.push_back(rel);
        ar_sink.paths.push_back((ar_dir.dir / rel).string());
    }
    check(out_ref.async_finalize_and_write(ar_sink, false), "archive wave 0 finalize failed");
    check(out_ref.async_finalize_and_write(ar_sink, true), "archive wave 1 append finalize failed");

    // Compare against directly calling write_gnu_ar_archive with expected_objs twice.
    std::string ref_ar_path = (ar_dir.dir / "libref.a").string();
    std::vector<const uint8_t*> ptrs(kWaveTus);
    std::vector<size_t> sizes(kWaveTus);
    for (uint32_t t = 0; t < kWaveTus; t++) {
        ptrs[t] = expected_objs[t].data();
        sizes[t] = expected_objs[t].size();
    }
    check(write_gnu_ar_archive(ref_ar_path, ar_sink.rel_names, ptrs, sizes, false), "ref ar wave 0 failed");
    check(write_gnu_ar_archive(ref_ar_path, ar_sink.rel_names, ptrs, sizes, true), "ref ar wave 1 failed");

    auto actual_ar = read_file_bytes(ar_sink.archive_path);
    auto ref_ar = read_file_bytes(ref_ar_path);
    check(actual_ar == ref_ar, "emitted GNU ar archive bytes differ from reference");
}

int main() {
    test_vfs_thread_pool();
    test_finalizer_paths();
    std::puts("test_finalizer: PASS");
    return 0;
}
