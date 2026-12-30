#include "pending_outputs.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("CHECK FAILED: " + msg);
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* prefix) {
        std::string tmpl = std::string("/tmp/") + prefix + "-XXXXXX";
        if (!::mkdtemp(tmpl.data())) {
            throw std::runtime_error("mkdtemp failed: " + std::string(std::strerror(errno)));
        }
        path = tmpl;
    }
    ~TempDir() {
        std::error_code ec;
        // Restore write permissions on any read-only subdirs before removal
        for (auto it = fs::recursive_directory_iterator(path, ec);
             !ec && it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_directory(ec)) {
                ::chmod(it->path().c_str(), 0755);
            }
        }
        ::chmod(path.c_str(), 0755);
        fs::remove_all(path, ec);
    }
};

static void write_file(const fs::path& p, const std::string& content) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!content.empty()) ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.close();
    check(static_cast<bool>(ofs), "failed to write " + p.string());
}

static std::string read_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    check(static_cast<bool>(ifs), "failed to read " + p.string());
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

static void assert_no_staging_or_backup_leftovers(const fs::path& dir) {
    for (const auto& entry : fs::directory_iterator(dir)) {
        std::string name = entry.path().filename().string();
        check(name.rfind(".gpucc-", 0) != 0,
              "stale staging directory left behind: " + entry.path().string());
        check(name.size() < 4 || name.substr(name.size() - 4) != ".old",
              "stale .old backup left behind: " + entry.path().string());
    }
}

struct ThreadTrackerHook {
    mutable std::mutex mtx;
    mutable std::set<std::thread::id> p1_threads;
    mutable std::set<std::thread::id> p2_threads;
    mutable std::set<std::thread::id> p3_threads;

    void on_phase1_worker() const {
        std::lock_guard<std::mutex> lk(mtx);
        p1_threads.insert(std::this_thread::get_id());
    }
    void on_phase2_worker() const {
        std::lock_guard<std::mutex> lk(mtx);
        p2_threads.insert(std::this_thread::get_id());
    }
    void on_phase3_worker() const {
        std::lock_guard<std::mutex> lk(mtx);
        p3_threads.insert(std::this_thread::get_id());
    }
    int before_rename(size_t) const noexcept { return 0; }
};

struct FailRenameHook {
    size_t fail_idx;
    int err_code;
    mutable std::atomic<size_t> succeeded_before_fail{0};

    int before_rename(size_t idx) const noexcept {
        if (idx == fail_idx) {
            // Wait briefly if needed so some other workers can publish first,
            // ensuring rollback exercises BOTH published and unpublished indices.
            for (int spin = 0; spin < 200 && succeeded_before_fail.load(std::memory_order_relaxed) == 0; ++spin) {
                std::this_thread::yield();
            }
            return err_code;
        }
        succeeded_before_fail.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    void on_phase1_worker() const noexcept {}
    void on_phase2_worker() const noexcept {}
    void on_phase3_worker() const noexcept {}
};

// 1. Clean build: small (< 16, single-threaded fast path) and large (>= 16, parallel path)
static void test_clean_small_and_large() {
    TempDir tmp("gpucc-pending-clean");

    // Small batch (8 files) -> single-threaded fast path
    {
        fs::path out = tmp.path / "small";
        fs::create_directories(out);
        PendingOutputs pending;
        for (size_t i = 0; i < 8; ++i) {
            std::string path = (out / ("obj_" + std::to_string(i) + ".o")).string();
            std::string rel;
            pending.stage(path, &rel);
            check(rel.rfind(".gpucc-", 0) == 0, "unexpected relative staged path: " + rel);
            write_file(path, "small-payload-" + std::to_string(i));
        }
        ThreadTrackerHook hook;
        pending.publish_with_hook(false, hook);
        check(pending.last_publish_workers() == 1, "expected single-threaded fast path for < 16 files");
        check(hook.p1_threads.size() == 1 && hook.p2_threads.size() == 1,
              "expected 1 thread on small batch");
        check(hook.p3_threads.empty(), "expected Phase 3 skipped on clean build");
        assert_no_staging_or_backup_leftovers(out);
        for (size_t i = 0; i < 8; ++i) {
            check(read_file(out / ("obj_" + std::to_string(i) + ".o")) == "small-payload-" + std::to_string(i),
                  "content mismatch on small clean build");
        }
    }

    // Large batch (128 files) -> parallel path
    {
        fs::path out = tmp.path / "large";
        fs::create_directories(out);
        PendingOutputs pending;
        for (size_t i = 0; i < 128; ++i) {
            std::string path = (out / ("unit_" + std::to_string(i) + ".o")).string();
            pending.stage(path);
            write_file(path, "large-payload-" + std::to_string(i));
        }
        ThreadTrackerHook hook;
        pending.publish_with_hook(false, hook);
        check(pending.last_publish_workers() >= 2,
              "regression: PendingOutputs::publish reverted to single-threaded on large batch");
        check(hook.p1_threads.size() >= 2,
              "regression: Phase 1 did not execute on multiple worker threads");
        check(hook.p2_threads.size() >= 2,
              "regression: Phase 2 did not execute on multiple worker threads");
        check(hook.p3_threads.empty(), "expected Phase 3 skipped on clean build");
        assert_no_staging_or_backup_leftovers(out);
        for (size_t i = 0; i < 128; ++i) {
            check(read_file(out / ("unit_" + std::to_string(i) + ".o")) == "large-payload-" + std::to_string(i),
                  "content mismatch on large clean build");
        }
    }
}

// 2. Rebuild over existing regular files (verifies Phase 1 backups, Phase 2 rename, Phase 3 parallel unlink)
static void test_rebuild_regular_files() {
    TempDir tmp("gpucc-pending-rebuild");
    fs::path out = tmp.path / "objs";
    fs::create_directories(out);

    const size_t n = 96;
    for (size_t i = 0; i < n; ++i) {
        write_file(out / ("f_" + std::to_string(i) + ".o"), "old-v1-" + std::to_string(i));
    }

    PendingOutputs pending;
    for (size_t i = 0; i < n; ++i) {
        std::string path = (out / ("f_" + std::to_string(i) + ".o")).string();
        pending.stage(path);
        write_file(path, "new-v2-" + std::to_string(i));
    }
    ThreadTrackerHook hook;
    pending.publish_with_hook(false, hook);
    check(pending.last_publish_workers() >= 2, "expected parallel rebuild publish");
    check(hook.p1_threads.size() >= 2, "expected parallel Phase 1 on rebuild");
    check(hook.p2_threads.size() >= 2, "expected parallel Phase 2 on rebuild");
    check(hook.p3_threads.size() >= 2, "expected parallel Phase 3 backup unlink on rebuild");
    assert_no_staging_or_backup_leftovers(out);

    for (size_t i = 0; i < n; ++i) {
        check(read_file(out / ("f_" + std::to_string(i) + ".o")) == "new-v2-" + std::to_string(i),
              "rebuild content mismatch at index " + std::to_string(i));
    }
}

// 3. Rebuild over symlinks (valid symlink, dangling symlink, symlink to directory)
static void test_rebuild_over_symlinks() {
    TempDir tmp("gpucc-pending-symlink");
    fs::path out = tmp.path / "objs";
    fs::path targets = tmp.path / "targets";
    fs::create_directories(out);
    fs::create_directories(targets);
    fs::create_directories(targets / "subdir");
    write_file(targets / "secret.txt", "DO_NOT_MODIFY");

    // Mix of regular symlinks, dangling symlinks, symlink to dir, and regular files (>= 16 for parallel path)
    const size_t n = 32;
    for (size_t i = 0; i < n; ++i) {
        fs::path dest = out / ("s_" + std::to_string(i) + ".o");
        if (i % 4 == 0) {
            fs::create_symlink(targets / "secret.txt", dest);
        } else if (i % 4 == 1) {
            fs::create_symlink(targets / "does_not_exist.o", dest);
        } else if (i % 4 == 2) {
            fs::create_symlink(targets / "subdir", dest);
        } else {
            write_file(dest, "regular-old-" + std::to_string(i));
        }
    }

    PendingOutputs pending;
    for (size_t i = 0; i < n; ++i) {
        std::string path = (out / ("s_" + std::to_string(i) + ".o")).string();
        pending.stage(path);
        write_file(path, "fresh-obj-" + std::to_string(i));
    }
    pending.publish();
    assert_no_staging_or_backup_leftovers(out);

    // Symlink target must be completely untouched!
    check(read_file(targets / "secret.txt") == "DO_NOT_MODIFY",
          "symlink target was modified during publish!");
    check(fs::is_directory(targets / "subdir"), "symlinked directory was disturbed");

    for (size_t i = 0; i < n; ++i) {
        fs::path dest = out / ("s_" + std::to_string(i) + ".o");
        struct stat st{};
        check(::lstat(dest.c_str(), &st) == 0 && S_ISREG(st.st_mode),
              "expected symlink to be replaced by regular file at " + dest.string());
        check(read_file(dest) == "fresh-obj-" + std::to_string(i),
              "unexpected content after symlink replacement");
    }
}

// 4. Reject invalid destinations (directory, trailing-slash directory, FIFO, empty/missing staged file)
static void test_reject_invalid_destinations() {
    TempDir tmp("gpucc-pending-invalid");

    // 4a. Directory destination in a parallel batch: must fail in Phase 1 before any rename!
    {
        fs::path out = tmp.path / "dir_target";
        fs::create_directories(out);
        for (size_t i = 0; i < 32; ++i) {
            if (i == 17) {
                fs::create_directories(out / "f_17.o");
            } else if (i % 2 == 0) {
                write_file(out / ("f_" + std::to_string(i) + ".o"), "orig-" + std::to_string(i));
            }
        }
        PendingOutputs pending;
        for (size_t i = 0; i < 32; ++i) {
            std::string path = (out / ("f_" + std::to_string(i) + ".o")).string();
            pending.stage(path);
            write_file(path, "new-" + std::to_string(i));
        }
        bool threw = false;
        try {
            pending.publish();
        } catch (const std::runtime_error& e) {
            threw = true;
            check(std::string(e.what()).find("cannot replace") != std::string::npos,
                  std::string("unexpected error for directory target: ") + e.what());
        }
        check(threw, "expected publish() to reject directory destination");
        assert_no_staging_or_backup_leftovers(out);
        for (size_t i = 0; i < 32; ++i) {
            fs::path p = out / ("f_" + std::to_string(i) + ".o");
            if (i == 17) {
                check(fs::is_directory(p), "directory target should remain intact");
            } else if (i % 2 == 0) {
                check(read_file(p) == "orig-" + std::to_string(i), "existing file modified after Phase 1 failure");
            } else {
                check(!fs::exists(p), "new file exposed after Phase 1 failure");
            }
        }
    }

    // 4b. FIFO destination
    {
        fs::path out = tmp.path / "fifo_target";
        fs::create_directories(out);
        fs::path fifo_path = out / "pipe.o";
        check(::mkfifo(fifo_path.c_str(), 0644) == 0, "mkfifo failed");
        PendingOutputs pending;
        std::string path = fifo_path.string();
        pending.stage(path);
        write_file(path, "data");
        bool threw = false;
        try {
            pending.publish();
        } catch (const std::runtime_error& e) {
            threw = true;
            check(std::string(e.what()).find("cannot replace") != std::string::npos,
                  std::string("unexpected error for FIFO target: ") + e.what());
        }
        check(threw, "expected publish() to reject FIFO destination");
        assert_no_staging_or_backup_leftovers(out);
    }

    // 4c. Empty staged file rejected when allow_empty=false, accepted when allow_empty=true
    {
        fs::path out = tmp.path / "empty_staged";
        fs::create_directories(out);
        {
            PendingOutputs pending;
            std::string path = (out / "zero.o").string();
            pending.stage(path);
            write_file(path, "");
            bool threw = false;
            try {
                pending.publish(false);
            } catch (const std::runtime_error& e) {
                threw = true;
                check(std::string(e.what()).find("missing or empty output") != std::string::npos,
                      std::string("unexpected error for empty output: ") + e.what());
            }
            check(threw, "expected empty staged output to be rejected when allow_empty=false");
            assert_no_staging_or_backup_leftovers(out);
            check(!fs::exists(out / "zero.o"), "empty output should not exist after failure");
        }
        {
            PendingOutputs pending;
            std::string path = (out / "zero.i").string();
            pending.stage(path);
            write_file(path, "");
            pending.publish(true);
            assert_no_staging_or_backup_leftovers(out);
            check(fs::exists(out / "zero.i") && fs::file_size(out / "zero.i") == 0,
                  "expected empty output to succeed when allow_empty=true");
        }
    }
}

// 5. Mid-batch Phase 2 rename failure -> full atomic rollback of published rebuilds, symlinks, and new files
static void test_mid_batch_rename_rollback() {
    TempDir tmp("gpucc-pending-rollback");
    fs::path out = tmp.path / "objs";
    fs::path sym_target = tmp.path / "target.o";
    fs::create_directories(out);
    write_file(sym_target, "TARGET_CONTENT");

    const size_t n = 64;
    for (size_t i = 0; i < n; ++i) {
        fs::path dest = out / ("m_" + std::to_string(i) + ".o");
        if (i % 3 == 0) {
            write_file(dest, "existing-" + std::to_string(i));
        } else if (i % 3 == 1) {
            fs::create_symlink(sym_target, dest);
        }
        // i % 3 == 2: does not exist yet (clean target)
    }

    PendingOutputs pending;
    for (size_t i = 0; i < n; ++i) {
        std::string path = (out / ("m_" + std::to_string(i) + ".o")).string();
        pending.stage(path);
        write_file(path, "new-data-" + std::to_string(i));
    }

    FailRenameHook hook{32, EIO, {0}};
    bool threw = false;
    try {
        pending.publish_with_hook(false, hook);
    } catch (const std::runtime_error& e) {
        threw = true;
        check(std::string(e.what()).find("failed to publish") != std::string::npos,
              std::string("unexpected error on rename failure: ") + e.what());
    }
    check(threw, "expected publish to throw on mid-batch rename failure");
    check(hook.succeeded_before_fail.load() > 0, "expected some renames to occur before mid-batch failure");
    assert_no_staging_or_backup_leftovers(out);

    // Verify exact original state restored for every single index!
    for (size_t i = 0; i < n; ++i) {
        fs::path dest = out / ("m_" + std::to_string(i) + ".o");
        struct stat st{};
        if (i % 3 == 0) {
            check(::lstat(dest.c_str(), &st) == 0 && S_ISREG(st.st_mode),
                  "existing regular file missing after rollback at " + std::to_string(i));
            check(read_file(dest) == "existing-" + std::to_string(i),
                  "existing regular file content not restored at " + std::to_string(i));
        } else if (i % 3 == 1) {
            check(::lstat(dest.c_str(), &st) == 0 && S_ISLNK(st.st_mode),
                  "existing symlink not restored after rollback at " + std::to_string(i));
            check(fs::read_symlink(dest) == sym_target,
                  "restored symlink target mismatch at " + std::to_string(i));
        } else {
            check(::lstat(dest.c_str(), &st) != 0 && errno == ENOENT,
                  "newly published file was not unlinked during rollback at " + std::to_string(i));
        }
    }
    check(read_file(sym_target) == "TARGET_CONTENT", "symlink target corrupted during rollback");
}

// 6. Real kernel EACCES Phase 2 rename failure (when non-root) + multi-directory staging
static void test_multi_dir_and_real_eacces() {
    TempDir tmp("gpucc-pending-multidir");
    fs::path dir_a = tmp.path / "dir_a";
    fs::path dir_b = tmp.path / "dir_b";
    fs::create_directories(dir_a);
    fs::create_directories(dir_b);

    // 6a. Successful multi-directory publish
    {
        PendingOutputs pending;
        for (size_t i = 0; i < 20; ++i) {
            std::string p = ((i % 2 == 0 ? dir_a : dir_b) / ("u_" + std::to_string(i) + ".o")).string();
            pending.stage(p);
            write_file(p, "multi-" + std::to_string(i));
        }
        pending.publish();
        assert_no_staging_or_backup_leftovers(dir_a);
        assert_no_staging_or_backup_leftovers(dir_b);
        for (size_t i = 0; i < 20; ++i) {
            fs::path p = (i % 2 == 0 ? dir_a : dir_b) / ("u_" + std::to_string(i) + ".o");
            check(read_file(p) == "multi-" + std::to_string(i), "multi-dir content mismatch");
        }
    }

    // 6b. Real kernel EACCES on dir_b during Phase 2 rename (non-root)
    if (::geteuid() != 0) {
        fs::path ro_dir = tmp.path / "ro_dir";
        fs::create_directories(ro_dir);
        PendingOutputs pending;
        for (size_t i = 0; i < 24; ++i) {
            std::string p = (dir_a / ("u_" + std::to_string(i * 2) + ".o")).string();
            if (i < 10) {
                pending.stage(p);
                write_file(p, "updated-" + std::to_string(i));
            } else if (i == 12) {
                std::string ro_file = (ro_dir / "blocked.o").string();
                pending.stage(ro_file);
                write_file(ro_file, "blocked");
            } else {
                std::string fresh = (dir_a / ("fresh_" + std::to_string(i) + ".o")).string();
                pending.stage(fresh);
                write_file(fresh, "fresh");
            }
        }
        check(::chmod(ro_dir.c_str(), 0555) == 0, "chmod 0555 failed");
        bool threw = false;
        try {
            pending.publish();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ::chmod(ro_dir.c_str(), 0755);
        check(threw, "expected EACCES failure when renaming into read-only directory");
        assert_no_staging_or_backup_leftovers(dir_a);
        // Existing files in dir_a must be restored to "multi-*"
        for (size_t i = 0; i < 10; ++i) {
            fs::path p = dir_a / ("u_" + std::to_string(i * 2) + ".o");
            check(read_file(p) == "multi-" + std::to_string(i * 2),
                  "dir_a existing file not restored after EACCES in ro_dir");
        }
        for (size_t i = 10; i < 24; ++i) {
            if (i == 12) continue;
            fs::path fresh = dir_a / ("fresh_" + std::to_string(i) + ".o");
            check(!fs::exists(fresh), "dir_a fresh file left behind after EACCES in ro_dir");
        }
    }
}

// 7. Relative filename in current working directory (empty parent_path) and /dev/null skip
static void test_relative_cwd_and_devnull() {
    TempDir tmp("gpucc-pending-cwd");
    fs::path old_cwd = fs::current_path();
    fs::current_path(tmp.path);
    try {
        PendingOutputs pending;
        std::string devnull = "/dev/null";
        pending.stage(devnull);
        check(devnull == "/dev/null", "/dev/null should not be staged");

        std::string rel_path = "a.out";
        std::string rel_name;
        pending.stage(rel_path, &rel_name);
        check(rel_path.rfind(".gpucc-", 0) == 0, "expected relative staged path in cwd");
        write_file(rel_path, "elf-binary");
        pending.publish();
        assert_no_staging_or_backup_leftovers(tmp.path);
        check(read_file(tmp.path / "a.out") == "elf-binary", "relative cwd publish mismatch");
    } catch (...) {
        fs::current_path(old_cwd);
        throw;
    }
    fs::current_path(old_cwd);
}

int main() {
    try {
        test_clean_small_and_large();
        test_rebuild_regular_files();
        test_rebuild_over_symlinks();
        test_reject_invalid_destinations();
        test_mid_batch_rename_rollback();
        test_multi_dir_and_real_eacces();
        test_relative_cwd_and_devnull();
        std::printf("PASS test_pending_outputs (all 7 suites passed)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL test_pending_outputs: %s\n", e.what());
        return 1;
    }
}
