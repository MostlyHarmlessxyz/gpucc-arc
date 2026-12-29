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

int main() {
    try {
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
