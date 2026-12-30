#include "../src/host_vfs.hpp"
#include <cstdio>
#include <stdexcept>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Project {
    fs::path dir;
    std::vector<std::string> inputs, includes;
    std::string builtin;

    void write(const std::string& name, const std::string& contents) {
        std::ofstream out(dir / name);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << contents;
        out.close();
    }
    Project() {
        char tmp[] = "/tmp/gpucc-vfs-XXXXXX";
        check(mkdtemp(tmp), "mkdtemp failed");
        dir = tmp;
        fs::create_directories(dir / "inc/sub");
        fs::create_directory(dir / "builtin");
        includes.push_back((dir / "inc").string());
        builtin = (dir / "builtin").string();
        write("builtin/forced.h", "#define FROM_FORCED 7\n");
        write("inc/sub/common.h", "#define COMMON 32\r\n");
        for (std::string tag : {"A", "B"}) {
            auto name = tag + ".h";
            write("inc/" + name, "#ifndef HEADER_" + tag + "\n#define HEADER_" + tag +
                  "\n#include \"sub/common.h\"\n/*" + std::string(96 * 1024, 'x') + "*/\n#endif\n");
            for (int t = 0; t < 16; ++t) {
                auto file = tag + std::to_string(t) + ".c";
                write(file, "#include <" + name + ">\nint unit_" + tag + std::to_string(t) +
                            " = COMMON + FROM_FORCED + CLI;\n");
                inputs.push_back((dir / file).string());
            }
        }
    }
    ~Project() {
        std::error_code error;
        fs::remove_all(dir, error);
    }
};

class CheckVfs;

static void check_upload(const HostVfsBuilder& b, GpuVfs vfs) {
    check(vfs.d_data && vfs.d_paths == vfs.d_keys && vfs.hash_cap == b.built_hash_cap, "VFS roots");
    check(vfs.num_files == b.files.size() && vfs.num_inc_dirs == 2 && vfs.num_force_inc == 1,
          "VFS counts");
    check(std::string(b.paths_buf.data() + b.files.at(vfs.force_inc_fids[0]).path_off).find("forced.h")
          != std::string::npos, "forced header");
    check(b.predefs.find("#define CLI 3\n") != std::string::npos, "CLI definition");
    for (const void* region : std::initializer_list<const void*>{
             vfs.d_data, vfs.d_paths, vfs.d_files, vfs.d_hash, vfs.d_inc_off, vfs.d_inc_len, vfs.d_predefs}) {
        auto address = reinterpret_cast<uintptr_t>(region);
        auto base = reinterpret_cast<uintptr_t>(vfs.d_data);
        check(address % 64 == 0 && address >= base && address - base < b.upload_total_bytes,
              "VFS region outside aligned slab");
    }
    std::vector<char> actual(b.upload_total_bytes);
    gpu::memcpy(actual.data(), vfs.d_data, actual.size());
    check(!std::memcmp(actual.data(), b.upload_ptr, actual.size()), "upload differs from packed host image");
    gpu::DeviceBuffer<int> result;
    auto* ok = result.ensure(vfs.num_files);
    gpu::queue().parallel_for<CheckVfs>(sycl::range<1>(vfs.num_files), [=](sycl::id<1> index) {
        auto file = vfs.d_files[index];
        uint32_t slot = file.path_hash & (vfs.hash_cap - 1);
        for (uint32_t i = 0; i < vfs.hash_cap && vfs.d_hash[slot].file_id != (int32_t)index[0]; ++i)
            slot = (slot + 1) & (vfs.hash_cap - 1);
        auto entry = vfs.d_hash[slot];
        ok[index] = entry.file_id == (int32_t)index[0] && entry.key_off == file.path_off &&
                    entry.key_len == file.path_len && entry.key_hash == file.path_hash &&
                    fnv1a_hash(vfs.d_keys + entry.key_off, entry.key_len) == file.path_hash &&
                    vfs.d_paths[file.path_off + file.path_len] == 0 &&
                    vfs.d_data[file.data_off + file.data_len - 1] == '\n' &&
                    vfs.d_data[file.data_off + file.data_len] == 0 &&
                    vfs.d_paths[vfs.d_inc_off[1] + vfs.d_inc_len[1]] == 0 &&
                    vfs.d_predefs[vfs.predefs_len] == 0;
    });
    std::vector<int> checks(vfs.num_files);
    gpu::memcpy(checks.data(), ok, checks.size() * sizeof(int));
    for (int value : checks) check(value == 1, "VFS metadata lookup on device");
}

static void test_cache(Project& p) {
    DaemonVfsCache cache;
    PersistentVfsSlab slab;
    HostVfsBuilder b;
    DaemonVfsSnapshot snapshot;
    MultiPchPlan plan;
    auto rebuild = [&] {
        auto ids = b.build_host(p.inputs, p.includes, p.builtin, {"CLI=3"}, {"forced.h"},
                                true, 0, false, &plan, 2, &cache);
        check(ids.size() == 32 && plan.synth_fids.size() == 2, "two independent PCH groups");
        check(plan.tu_pch_id[0] >= 0 && plan.tu_pch_id[16] >= 0 &&
              plan.tu_pch_id[0] != plan.tu_pch_id[16], "shared PCH group IDs");
        for (int i = 0; i < 32; ++i)
            check(plan.tu_pch_id[i] == plan.tu_pch_id[i < 16 ? 0 : 16], "wrong TU group");
        check(sycl::get_pointer_type(b.upload_ptr, gpu::queue().get_context()) == sycl::usm::alloc::host,
              "daemon host staging memory");
        check(b.collect_tracking_and_pch_sig("test", plan, snapshot.tracked_files, snapshot.tracked_dirs,
                                            snapshot.pch_sig_lo, snapshot.pch_sig_hi), "tracking metadata");
        b.upload_to_gpu(snapshot.cached_vfs, &slab);
        snapshot.valid = true;
        check(snapshot.validate_disk_unchanged(), "unchanged snapshot invalidated");
        check_upload(b, snapshot.cached_vfs);
    };
    rebuild();
    auto ptr = b.upload_ptr;
    auto base = slab.d_base;
    auto sig = std::make_pair(snapshot.pch_sig_lo, snapshot.pch_sig_hi);
    auto common = (p.dir / "inc/sub/common.h").string();
    check(!std::strchr(b.upload_ptr + b.files.at(b.path_to_id.at(common)).data_off, '\r'), "CR normalization");
    p.write("inc/sub/common.h", "#define COMMON 12345\n");
    check(!snapshot.validate_disk_unchanged(), "header change missed");
    snapshot.invalidate();
    rebuild();
    check(sig != std::make_pair(snapshot.pch_sig_lo, snapshot.pch_sig_hi), "PCH signature unchanged");
    check(base == slab.d_base && ptr == b.upload_ptr, "daemon staging or device allocation was discarded");
    check(!std::strcmp(b.upload_ptr + b.files.at(b.path_to_id.at(common)).data_off, "#define COMMON 12345\n\n"),
          "stale header bytes after VFS rebuild");
    snapshot.invalidate();
    slab.release();
    check(!slab.d_base && !slab.cap, "slab release");
}

static void test_limits(Project& p) {
    PersistentVfsSlab slab;
    constexpr size_t budget = 1u << 20;
    auto* exact = slab.ensure(budget);
    check(exact == slab.d_base && slab.cap == budget,
          "growth padding prevented an exact-fit allocation");
    try {
        slab.ensure(budget + 1);
        throw std::runtime_error("oversized device slab was accepted");
    } catch (const gpu::MemoryError&) {}
    check(!slab.d_base && !slab.cap && gpu::memory_budget().available_bytes == budget,
          "stale slab after allocation failure");
    check(slab.ensure(64) != nullptr, "slab did not recover after allocation failure");
    slab.release();

    HostVfsBuilder b;
    try {
        b.build_host(p.inputs, p.includes, p.builtin, {}, std::vector<std::string>(9, "forced.h"), true);
        throw std::runtime_error("forced include list silently truncated");
    } catch (const std::invalid_argument&) {}
    b.cur_data_off = INT32_MAX - 2;
    try {
        b.add_virtual_file("too-big.c", "x");
        throw std::runtime_error("accepted virtual source offset with bit 31 set");
    } catch (const std::overflow_error&) {}
    fs::resize_file(p.inputs[2], INT32_MAX);
    try {
        b.build_host(p.inputs, p.includes, p.builtin, {}, {}, true);
        throw std::runtime_error("accepted oversized input");
    } catch (const std::overflow_error&) {}
    p.write("A2.c", "int recovered;\n");
    auto ids = b.build_host(p.inputs, p.includes, p.builtin, {}, {}, true);
    check(ids.size() == p.inputs.size(), "thread pool failed to recover after read error");

    GpuVfs failed{};
    gpu::queue().submit([](sycl::handler& h) {
        h.host_task([] { throw std::runtime_error("VFS asynchronous error"); });
    });
    try {
        b.upload_to_gpu(failed);
        throw std::runtime_error("upload did not propagate asynchronous failure");
    } catch (const std::runtime_error& e) {
        check(std::strstr(e.what(), "VFS asynchronous error"), "unexpected upload error");
    }
    check(!failed.d_data && gpu::memory_budget().allocated_bytes == 0, "failed upload leaked memory");
}

static uint64_t reference_tail_weight(const char* ptr, size_t len) {
    uint64_t w = (uint64_t)len;
    if (ptr && len > 0) {
        auto has = [&](const char* needle, size_t nlen) -> bool {
            return ::memmem(ptr, len, needle, nlen) != nullptr;
        };
        if (has("STATIC_CALL", 11) || has("PCI_FIXUP", 9) || has("console_initcall", 16) ||
            has("SYSCALL_DEFINE", 14) || has("asm(\"", 5) || has("asm (\"", 6) ||
            has("__asm__(\"", 9) || has("__asm__ (\"", 10) || has("__asm(\"", 7)) {
            w += 100000000ULL;
        } else if (has("asm", 3) || has("BUG", 3) || has("WARN", 4) ||
                   has("static_branch", 13) || has("static_key", 10) || has("cpu_has", 7) ||
                   has("ALTERNATIVE", 11) || has("set_bit", 7) || has("clear_bit", 9) ||
                   has("change_bit", 10) || has("test_and_", 9) || has("cmpxchg", 7) ||
                   has("xchg", 4) || has("atomic_", 7) || has("spin_", 5) ||
                   has("local_irq", 9) || has("get_user", 8) || has("put_user", 8) ||
                   has("copy_from_user", 14) || has("copy_to_user", 12) ||
                   has("per_cpu", 7) || has("this_cpu", 8) ||
                   has("rdmsr", 5) || has("wrmsr", 5) || has("cpuid", 5) || has("rdtsc", 5) ||
                   has("barrier(", 8) || has("smp_mb", 6) || has("inb(", 4) || has("outb(", 5) ||
                   has("inw(", 4) || has("outw(", 5) || has("inl(", 4) || has("outl(", 5)) {
            w += 10000000ULL;
        }
    }
    return w;
}

static void test_tail_weights() {
    static const char* kTier1[] = {
        "STATIC_CALL", "PCI_FIXUP", "console_initcall", "SYSCALL_DEFINE",
        "asm(\"", "asm (\"", "__asm__(\"", "__asm__ (\"", "__asm(\""
    };
    static const char* kTier2[] = {
        "asm", "BUG", "WARN", "static_branch", "static_key", "cpu_has",
        "ALTERNATIVE", "set_bit", "clear_bit", "change_bit", "test_and_",
        "cmpxchg", "xchg", "atomic_", "spin_", "local_irq", "get_user",
        "put_user", "copy_from_user", "copy_to_user", "per_cpu", "this_cpu",
        "rdmsr", "wrmsr", "cpuid", "rdtsc", "barrier(", "smp_mb",
        "inb(", "outb(", "inw(", "outw(", "inl(", "outl("
    };

    HostVfsBuilder b;
    std::vector<int32_t> fids;
    std::vector<uint64_t> expected;

    auto add_case = [&](std::string content, bool use_virt_only = false) {
        HostVfsBuilder::FilePayload pl;
        pl.len = content.size();
        if (use_virt_only) {
            pl.virt_bytes = std::move(content);
            pl.ptr = nullptr;
        } else {
            if (!content.empty()) {
                pl.owned_bytes.alloc_uninit(content.size());
                memcpy(pl.owned_bytes.data(), content.data(), content.size());
            }
            pl.ptr = pl.owned_bytes.data();
        }
        int32_t fid = (int32_t)b.payloads.size();
        b.payloads.push_back(std::move(pl));
        const auto& stored = b.payloads.back();
        const char* p = stored.ptr ? stored.ptr : stored.virt_bytes.data();
        fids.push_back(fid);
        expected.push_back(reference_tail_weight(p, stored.len));
    };

    // All 9 Tier-1 patterns: exact buffer, start of buffer, end of buffer, truncated near-match at end.
    for (const char* pat : kTier1) {
        std::string s(pat);
        add_case(s);
        add_case(s + " int x = 1;\n");
        add_case(std::string("int x = 1;\n") + s);
        add_case(std::string("int x = 1;\n") + s.substr(0, s.size() - 1));
    }

    // All 34 Tier-2 patterns: exact buffer, start of buffer, end of buffer, truncated near-match at end.
    for (const char* pat : kTier2) {
        std::string s(pat);
        add_case(s);
        add_case(s + " int y = 2;\n");
        add_case(std::string("int y = 2;\n") + s);
        add_case(std::string("int y = 2;\n") + s.substr(0, s.size() - 1));
    }

    // Pure-C files and false-positive 2-byte prefixes (as, co, in, ou, st, cp, rd, __).
    add_case("int add(int a, int b) { return a + b; }\n");
    add_case("static const int count = 42; int index = 0; int out = count + index;\n");
    add_case("void __foo(void) { int rdx = 0; int cpy = 1; }\n");

    // Overlapping prefixes and Tier-2-before-Tier-1 / Tier-1-before-Tier-2 ordering.
    add_case("asm volatile (\"nop\"); /* later */ asm(\"ret\");");
    add_case("asm(\"ret\"); /* later */ asm volatile (\"nop\");");
    add_case("copy_from_user(a, b, n); console_initcall(fn);");
    add_case("console_initcall(fn); copy_from_user(a, b, n);");
    add_case("copy_to_user(a, b, n); copy_from_user(a, b, n);");
    add_case("BUG(); WARN(); __asm__ (\"nop\");");
    add_case("__asm(\"nop\");");
    add_case("inb(0x80); inw(0x80); inl(0x80); outb(0, 0x80); outw(0, 0x80); outl(0, 0x80);");

    // Short buffers (len < 3) and exact 3-byte buffers.
    add_case("");
    add_case("a");
    add_case("as");
    add_case("BU");
    add_case("abc");

    // Embedded NUL byte before pattern and virt_bytes fallback (ptr == nullptr).
    add_case(std::string("int a;\0STATIC_CALL", 18));
    add_case(std::string("int a;\0cpuid", 12), /*use_virt_only=*/true);

    // Invalid fid entries (negative and out-of-range) must yield 0.
    fids.push_back(-1);
    expected.push_back(0);
    fids.push_back((int32_t)b.payloads.size());
    expected.push_back(0);
    fids.push_back(999999);
    expected.push_back(0);

    // Exercise parallel_for (>= 32 items) and verify exact equivalence with the 43-pass memmem oracle.
    std::vector<uint64_t> actual;
    b.compute_tu_tail_weights(fids, actual);
    check(actual.size() == expected.size(), "tail weight output size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) {
        check(actual[i] == expected[i], "tail weight mismatch vs 43-pass memmem oracle");
    }

    // Also exercise serial path (< 32 items).
    std::vector<int32_t> small_fids(fids.begin(), fids.begin() + 10);
    std::vector<uint64_t> small_actual;
    b.compute_tu_tail_weights(small_fids, small_actual);
    check(small_actual.size() == small_fids.size(), "small tail weight output size mismatch");
    for (size_t i = 0; i < small_actual.size(); ++i) {
        check(small_actual[i] == expected[i], "small tail weight mismatch vs 43-pass memmem oracle");
    }
}

int main() {
    try {
        test_tail_weights();
        check(setenv("GPUCC_VRAM_BUDGET_MB", "1", 1) == 0, "cannot set test budget");
        Project p;
        HostVfsBuilder b;
        GpuVfs vfs{};
        auto ids = b.build_and_upload(p.inputs, p.includes, p.builtin, {"CLI=3"}, vfs, {"forced.h"}, true);
        check(ids.size() == 32 && gpu::memory_budget().allocated_bytes == b.upload_total_bytes,
              "single VFS allocation");
        check_upload(b, vfs);
        HostVfsBuilder::free_gpu(vfs);
        check(!vfs.d_data && gpu::memory_budget().allocated_bytes == 0, "standalone VFS release");
        test_cache(p);
        test_limits(p);
        check(gpu::memory_budget().allocated_bytes == 0, "leaked VFS allocation");
        puts("VFS upload, cache and multi-PCH planning tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "VFS test failed: %s\n", e.what());
        return 1;
    }
}
