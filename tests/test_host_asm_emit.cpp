#include "host_asm_emit.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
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

static void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

static bool is_valid_elf64(const std::vector<uint8_t>& bytes) {
    return bytes.size() >= 64 &&
           bytes[0] == 0x7f && bytes[1] == 'E' && bytes[2] == 'L' && bytes[3] == 'F' &&
           bytes[4] == 2; // ELFCLASS64
}

static off_t file_size_of(const std::string& path) {
    struct stat st{};
    check(lstat(path.c_str(), &st) == 0, "lstat failed");
    return st.st_size;
}

static bool dir_is_empty(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    check(d != nullptr, "opendir failed");
    bool empty = true;
    while (struct dirent* ent = readdir(d)) {
        if (std::strcmp(ent->d_name, ".") != 0 && std::strcmp(ent->d_name, "..") != 0) {
            empty = false;
            break;
        }
    }
    closedir(d);
    return empty;
}

struct TempWorkspace {
    std::string dir;
    TempWorkspace(const char* prefix = "/tmp/gpucc_test_asm_XXXXXX") {
        std::vector<char> buf(prefix, prefix + std::strlen(prefix) + 1);
        check(mkdtemp(buf.data()) != nullptr, "mkdtemp workspace failed");
        dir.assign(buf.data());
    }
    ~TempWorkspace() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

struct UnlinkGuard {
    std::vector<std::string> paths;
    ~UnlinkGuard() {
        for (const auto& p : paths) unlink(p.c_str());
    }
};

struct StderrCapture {
    std::string path;
    int saved_fd = -1;

    explicit StderrCapture(const std::string& capture_path) : path(capture_path) {
        fflush(stderr);
        saved_fd = dup(STDERR_FILENO);
        check(saved_fd >= 0, "dup stderr failed");
        int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
        check(fd >= 0, "open stderr capture failed");
        check(dup2(fd, STDERR_FILENO) >= 0, "dup2 stderr failed");
        close(fd);
    }

    std::string finish() {
        if (saved_fd >= 0) {
            fflush(stderr);
            dup2(saved_fd, STDERR_FILENO);
            close(saved_fd);
            saved_fd = -1;
        }
        std::ifstream in(path);
        return std::string((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    }

    ~StderrCapture() {
        if (saved_fd >= 0) {
            fflush(stderr);
            dup2(saved_fd, STDERR_FILENO);
            close(saved_fd);
        }
    }
};

static void test_predictable_symlinks_not_followed() {
    TempWorkspace ws;
    std::string canary_obj = ws.dir + "/canary_obj";
    std::string canary_asm = ws.dir + "/canary_asm";
    {
        int f1 = open(canary_obj.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        check(f1 >= 0, "create canary_obj failed");
        close(f1);
        int f2 = open(canary_asm.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        check(f2 >= 0, "create canary_asm failed");
        close(f2);
    }

    pid_t pid = getpid();
    const uint32_t uid = 42;
    UnlinkGuard symlinks;
    for (uint32_t seq = 0; seq < 2; ++seq) {
        char opath[128], spath[128];
        snprintf(opath, sizeof(opath), "/dev/shm/gpucc_as_%d_%u_%u.o", (int)pid, uid, seq);
        snprintf(spath, sizeof(spath), "/tmp/gpucc_as_%d_%u_%u.s", (int)pid, uid, seq);
        if (symlink(canary_obj.c_str(), opath) != 0) {
            // Exercise the same check in the fallback directory when /dev/shm is unavailable.
            check(errno == ENOENT || errno == ENOTDIR || errno == EROFS || errno == EACCES ||
                  errno == ENOSPC || errno == EDQUOT, "symlink opath failed");
            snprintf(opath, sizeof(opath), "/tmp/gpucc_as_%d_%u_%u.o", (int)pid, uid, seq);
            check(symlink(canary_obj.c_str(), opath) == 0, "symlink fallback opath failed");
        }
        symlinks.paths.push_back(opath);
        check(symlink(canary_asm.c_str(), spath) == 0, "symlink spath failed");
        symlinks.paths.push_back(spath);
    }

    const std::string asm_src = ".text\n.byte 0x90\n";
    setenv("GPUCC_KEEP_ASM", "1", 1);
    std::vector<uint8_t> out_obj;
    std::string err_log;
    {
        StderrCapture cap(ws.dir + "/stderr.log");
        bool ok = host_asm::assemble_gas_to_obj(asm_src, uid, out_obj);
        err_log = cap.finish();
        check(ok, "assemble_gas_to_obj failed under symlink test");
    }
    unsetenv("GPUCC_KEEP_ASM");

    check(is_valid_elf64(out_obj), "assembled output is not valid ELF64");
    check(file_size_of(canary_obj) == 0, "canary_obj was written through predictable symlink");
    check(file_size_of(canary_asm) == 0, "canary_asm was written through predictable symlink");

    // Verify kept .s path was logged to stderr, has mode 0600, and contains asm_src.
    const std::string marker = "kept assembly for uid=42 at ";
    size_t pos = err_log.find(marker);
    check(pos != std::string::npos, "stderr missing kept assembly path log");
    size_t start = pos + marker.size();
    size_t end = err_log.find('\n', start);
    std::string kept_path = err_log.substr(start, end == std::string::npos ? std::string::npos : end - start);
    symlinks.paths.push_back(kept_path);

    struct stat st{};
    check(lstat(kept_path.c_str(), &st) == 0, "lstat on kept .s failed");
    check(S_ISREG(st.st_mode), "kept .s is not a regular file");
    check((st.st_mode & 0777) == 0600, "kept .s does not have 0600 permissions");
    std::ifstream in(kept_path);
    std::string kept_contents((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    check(kept_contents == asm_src, "kept .s contents mismatch");
}

static void test_normal_and_error_cleanup() {
    unsetenv("GPUCC_KEEP_ASM");
    TempWorkspace tmp_root;

    std::vector<uint8_t> out_obj;
    bool ok = host_asm::detail::assemble_gas_to_obj_in_dir(
        ".text\n.globl f\nf:\n\tmovl $42, %eax\n\tret\n",
        7, out_obj, tmp_root.dir.c_str(), "/tmp");
    check(ok, "normal assembly failed");
    check(is_valid_elf64(out_obj), "normal assembly did not produce ELF64");
    check(dir_is_empty(tmp_root.dir), "temp directory leaked after successful assembly");

    TempWorkspace err_ws;
    std::vector<uint8_t> bad_obj;
    {
        StderrCapture cap(err_ws.dir + "/stderr.log");
        bool bad_ok = host_asm::detail::assemble_gas_to_obj_in_dir(
            ".text\n\tnot_a_real_x86_instruction_xyz\n",
            8, bad_obj, tmp_root.dir.c_str(), "/tmp");
        (void)cap.finish();
        check(!bad_ok, "invalid assembly unexpectedly succeeded");
    }
    check(dir_is_empty(tmp_root.dir), "temp directory leaked after failed assembly");
}

static void test_fallback_when_primary_unavailable() {
    unsetenv("GPUCC_KEEP_ASM");
    TempWorkspace fallback_root;

    // 1. Non-existent primary directory.
    std::vector<uint8_t> out_obj;
    bool ok = host_asm::detail::assemble_gas_to_obj_in_dir(
        ".text\n.byte 0xc3\n", 9, out_obj,
        "/nonexistent_gpucc_primary_dir_12345", fallback_root.dir.c_str());
    check(ok, "fallback from nonexistent primary failed");
    check(is_valid_elf64(out_obj), "fallback output is not ELF64");
    check(dir_is_empty(fallback_root.dir), "fallback temp directory leaked");

    // 2. Read-only primary directory (when running non-root).
    if (geteuid() != 0) {
        TempWorkspace ro_primary;
        check(chmod(ro_primary.dir.c_str(), 0500) == 0, "chmod 0500 failed");
        out_obj.clear();
        ok = host_asm::detail::assemble_gas_to_obj_in_dir(
            ".text\n.byte 0x90\n", 10, out_obj,
            ro_primary.dir.c_str(), fallback_root.dir.c_str());
        chmod(ro_primary.dir.c_str(), 0700);
        check(ok, "fallback from read-only primary failed");
        check(is_valid_elf64(out_obj), "read-only fallback output is not ELF64");
        check(dir_is_empty(fallback_root.dir), "fallback temp directory leaked after ro test");
    }
}

static void test_concurrent_calls() {
    unsetenv("GPUCC_KEEP_ASM");
    TempWorkspace tmp_root;
    constexpr int kThreads = 8;
    constexpr int kIters = 5;
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < kIters; ++i) {
                std::vector<uint8_t> out_obj;
                // Deliberately reuse the same uid across threads to verify no collisions.
                bool ok = host_asm::detail::assemble_gas_to_obj_in_dir(
                    ".text\n.byte 0x90\n", (uint32_t)(i % 2), out_obj,
                    tmp_root.dir.c_str(), "/tmp");
                if (!ok || !is_valid_elf64(out_obj)) {
                    failures.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    check(failures.load() == 0, "concurrent assemble_gas_to_obj calls had failures");
    check(dir_is_empty(tmp_root.dir), "temp directory leaked after concurrent calls");

    // Verify private temp dir permissions are 0700.
    host_asm::detail::TempObjDirGuard perm_guard;
    check(host_asm::detail::make_private_temp_dir(tmp_root.dir.c_str(), "/tmp", perm_guard.dir),
          "make_private_temp_dir failed");
    struct stat st{};
    check(lstat(perm_guard.dir.c_str(), &st) == 0, "lstat on private temp dir failed");
    check(S_ISDIR(st.st_mode), "private temp dir is not a directory");
    check((st.st_mode & 0777) == 0700, "private temp dir does not have 0700 permissions");
}

int main() {
    test_predictable_symlinks_not_followed();
    test_normal_and_error_cleanup();
    test_fallback_when_primary_unavailable();
    test_concurrent_calls();
    std::puts("test_host_asm_emit: all checks passed");
    return 0;
}
