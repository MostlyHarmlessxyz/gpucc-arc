#pragma once
#include "vfs_thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// A later wave can fail preprocessing while the preceding wave is writing.
// Keep these objects (and precreated empty files) private until every wave
// succeeds. Each staging directory is on the destination filesystem.
struct PendingOutputs {
    static constexpr size_t kMinParallelFiles = 16;
    static constexpr size_t kMaxPublishWorkers = 6;

    struct DirState {
        std::string dest_dir;
        std::string stage_dir;
        int dest_fd = -1;
        int stage_fd = -1;
    };

    struct FileEntry {
        uint32_t dir_idx = 0;
        std::string stage_name;
        std::string dest_name;
        std::string dest_path;
    };

    struct NoopPublishHook {
        void on_phase1_worker() const noexcept {}
        void on_phase2_worker() const noexcept {}
        void on_phase3_worker() const noexcept {}
        int before_rename(size_t) const noexcept { return 0; }
    };

    std::unordered_map<std::string, uint32_t> dir_map;
    std::vector<DirState> dir_list;
    std::vector<FileEntry> files;
    size_t last_publish_workers_ = 0;

    PendingOutputs() = default;
    PendingOutputs(const PendingOutputs&) = delete;
    PendingOutputs& operator=(const PendingOutputs&) = delete;

    static std::string errno_message(int err) {
        return std::generic_category().message(err);
    }

    static size_t publish_worker_count(size_t nfiles, size_t max_workers = kMaxPublishWorkers) {
        if (nfiles < kMinParallelFiles) return 1;
        size_t n = std::thread::hardware_concurrency();
        if (n > max_workers) n = max_workers;
        if (n < 2) n = 2;
        size_t pool_workers = global_vfs_pool().num_workers();
        if (pool_workers < 1) pool_workers = 1;
        if (n > pool_workers) n = pool_workers;
        if (n > nfiles) n = nfiles;
        return n < 1 ? 1 : n;
    }

    size_t last_publish_workers() const { return last_publish_workers_; }

    void stage(std::string& path, std::string* relative = nullptr) {
        if (path == "/dev/null") return;
        std::filesystem::path p(path);
        std::filesystem::path parent = p.parent_path();
        std::string parent_key = parent.string();
        std::string open_parent = parent_key.empty() ? std::string(".") : parent_key;

        uint32_t dir_idx = 0;
        auto it = dir_map.find(parent_key);
        if (it != dir_map.end()) {
            dir_idx = it->second;
        } else {
            int dest_fd = ::open(open_parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dest_fd < 0) {
                int err = errno;
                throw std::runtime_error("failed to stage output " + path + ": " + errno_message(err));
            }
            std::string pattern = parent_key.empty()
                                      ? std::string(".gpucc-XXXXXX")
                                      : (parent / ".gpucc-XXXXXX").string();
            if (!::mkdtemp(pattern.data())) {
                int err = errno;
                ::close(dest_fd);
                throw std::runtime_error("failed to stage output " + path + ": " + errno_message(err));
            }
            int stage_fd = ::open(pattern.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (stage_fd < 0) {
                int err = errno;
                ::close(dest_fd);
                ::rmdir(pattern.c_str());
                throw std::runtime_error("failed to stage output " + path + ": " + errno_message(err));
            }
            dir_idx = static_cast<uint32_t>(dir_list.size());
            dir_list.push_back(DirState{open_parent, std::move(pattern), dest_fd, stage_fd});
            dir_map.emplace(std::move(parent_key), dir_idx);
        }

        const auto& dir = dir_list[dir_idx];
        std::string name = std::to_string(files.size());
        std::string dest_name = p.filename().string();
        if (dest_name.empty()) dest_name = ".";
        std::string staged_path = dir.stage_dir + "/" + name;
        files.push_back(FileEntry{dir_idx, name, std::move(dest_name), path});
        path = std::move(staged_path);
        if (relative) *relative = (std::filesystem::path(dir.stage_dir).filename() / name).string();
    }

    void cleanup() {
        for (const auto& f : files) {
            const auto& d = dir_list[f.dir_idx];
            if (d.stage_fd >= 0) {
                ::unlinkat(d.stage_fd, f.stage_name.c_str(), 0);
            } else {
                std::string full = d.stage_dir + "/" + f.stage_name;
                ::unlink(full.c_str());
            }
        }
        files.clear();
        for (auto& d : dir_list) {
            if (d.stage_fd >= 0) {
                ::close(d.stage_fd);
                d.stage_fd = -1;
            }
            if (d.dest_fd >= 0) {
                ::close(d.dest_fd);
                d.dest_fd = -1;
            }
            if (!d.stage_dir.empty()) {
                ::rmdir(d.stage_dir.c_str());
            }
        }
        dir_list.clear();
        dir_map.clear();
    }

    template <typename Hook>
    void publish_with_hook(bool allow_empty, const Hook& hook) {
        const size_t n = files.size();
        if (n == 0) {
            last_publish_workers_ = 0;
            cleanup();
            return;
        }

        const size_t nworkers = publish_worker_count(n);
        last_publish_workers_ = nworkers;

        // Per-index state: each index i is written by at most one worker in a phase
        // and only read on the main thread after all workers for that phase finish.
        std::vector<uint8_t> has_backup(n, 0);
        std::vector<uint8_t> published(n, 0);
        std::atomic<bool> any_backup{false};

        auto rollback = [&]() {
            for (size_t i = 0; i < n; ++i) {
                const auto& f = files[i];
                const auto& d = dir_list[f.dir_idx];
                if (!published[i]) {
                    if (has_backup[i]) {
                        std::string backup = f.stage_name + ".old";
                        ::unlinkat(d.stage_fd, backup.c_str(), 0);
                    }
                    continue;
                }
                int rc = 0;
                if (has_backup[i]) {
                    std::string backup = f.stage_name + ".old";
                    rc = ::renameat(d.stage_fd, backup.c_str(), d.dest_fd, f.dest_name.c_str());
                } else {
                    rc = ::unlinkat(d.dest_fd, f.dest_name.c_str(), 0);
                }
                if (rc != 0) {
                    int err = errno;
                    fprintf(stderr, "gpucc: failed to restore %s: %s\n",
                            f.dest_path.c_str(), errno_message(err).c_str());
                }
            }
            cleanup();
        };

        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string err_msg;

        auto record_error = [&](std::string msg) {
            {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (err_msg.empty()) err_msg = std::move(msg);
            }
            failed.store(true, std::memory_order_release);
        };

        auto validate_and_backup_one = [&](size_t i) -> bool {
            const auto& f = files[i];
            const auto& d = dir_list[f.dir_idx];
            struct stat st{};
            if (::fstatat(d.stage_fd, f.stage_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 ||
                !S_ISREG(st.st_mode) || (!allow_empty && !st.st_size)) {
                record_error("missing or empty output " + f.dest_path);
                return false;
            }
            if (::fstatat(d.dest_fd, f.dest_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
                int err = errno;
                if (err == ENOENT) return true;
                record_error("cannot stat " + f.dest_path + ": " + errno_message(err));
                return false;
            }
            if (!S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode)) {
                record_error("cannot replace " + f.dest_path);
                return false;
            }
            std::string backup = f.stage_name + ".old";
            if (::linkat(d.dest_fd, f.dest_name.c_str(), d.stage_fd, backup.c_str(), 0) != 0) {
                int err = errno;
                record_error("cannot preserve " + f.dest_path + ": " + errno_message(err));
                return false;
            }
            has_backup[i] = 1;
            any_backup.store(true, std::memory_order_relaxed);
            return true;
        };

        auto rename_one = [&](size_t i) -> bool {
            const auto& f = files[i];
            const auto& d = dir_list[f.dir_idx];
            if (int hook_err = hook.before_rename(i)) {
                record_error("failed to publish " + f.dest_path + ": " + errno_message(hook_err));
                return false;
            }
            if (::renameat(d.stage_fd, f.stage_name.c_str(), d.dest_fd, f.dest_name.c_str()) != 0) {
                int err = errno;
                record_error("failed to publish " + f.dest_path + ": " + errno_message(err));
                return false;
            }
            published[i] = 1;
            return true;
        };

        auto unlink_backup_one = [&](size_t i) {
            if (!has_backup[i]) return;
            const auto& f = files[i];
            const auto& d = dir_list[f.dir_idx];
            std::string backup = f.stage_name + ".old";
            ::unlinkat(d.stage_fd, backup.c_str(), 0);
        };

        try {
            if (nworkers <= 1) {
                // Single-threaded fast path for small batches (< kMinParallelFiles)
                hook.on_phase1_worker();
                for (size_t i = 0; i < n; ++i) {
                    if (!validate_and_backup_one(i)) break;
                }
                if (failed.load(std::memory_order_acquire)) {
                    throw std::runtime_error(err_msg);
                }

                hook.on_phase2_worker();
                for (size_t i = 0; i < n; ++i) {
                    if (!rename_one(i)) break;
                }
                if (failed.load(std::memory_order_acquire)) {
                    throw std::runtime_error(err_msg);
                }

                if (any_backup.load(std::memory_order_relaxed)) {
                    hook.on_phase3_worker();
                    for (size_t i = 0; i < n; ++i) unlink_backup_one(i);
                }
            } else {
                constexpr size_t kChunk = 8;

                // Phase 1: Parallel validate staged outputs and hard-link existing targets to .old
                std::atomic<size_t> next_idx{0};
                global_vfs_pool().run_workers(nworkers, [&](size_t) {
                    hook.on_phase1_worker();
                    while (!failed.load(std::memory_order_acquire)) {
                        size_t start = next_idx.fetch_add(kChunk, std::memory_order_relaxed);
                        if (start >= n) break;
                        size_t end = std::min(start + kChunk, n);
                        for (size_t i = start; i < end && !failed.load(std::memory_order_acquire); ++i) {
                            if (!validate_and_backup_one(i)) break;
                        }
                    }
                });
                if (failed.load(std::memory_order_acquire)) {
                    throw std::runtime_error(err_msg);
                }

                // Phase 2: Parallel renameat publication after all Phase 1 checks & backups succeed
                next_idx.store(0, std::memory_order_relaxed);
                global_vfs_pool().run_workers(nworkers, [&](size_t) {
                    hook.on_phase2_worker();
                    while (!failed.load(std::memory_order_acquire)) {
                        size_t start = next_idx.fetch_add(kChunk, std::memory_order_relaxed);
                        if (start >= n) break;
                        size_t end = std::min(start + kChunk, n);
                        for (size_t i = start; i < end && !failed.load(std::memory_order_acquire); ++i) {
                            if (!rename_one(i)) break;
                        }
                    }
                });
                if (failed.load(std::memory_order_acquire)) {
                    throw std::runtime_error(err_msg);
                }

                // Phase 3: Parallel unlinkat of .old backups before rmdir
                if (any_backup.load(std::memory_order_relaxed)) {
                    next_idx.store(0, std::memory_order_relaxed);
                    global_vfs_pool().run_workers(nworkers, [&](size_t) {
                        hook.on_phase3_worker();
                        while (true) {
                            size_t start = next_idx.fetch_add(kChunk, std::memory_order_relaxed);
                            if (start >= n) break;
                            size_t end = std::min(start + kChunk, n);
                            for (size_t i = start; i < end; ++i) {
                                unlink_backup_one(i);
                            }
                        }
                    });
                }
            }
        } catch (...) {
            rollback();
            throw;
        }

        files.clear();
        cleanup(); // the fast cold path exits without running destructors
    }

    void publish(bool allow_empty = false) {
        publish_with_hook(allow_empty, NoopPublishHook{});
    }

    ~PendingOutputs() { cleanup(); }
};
