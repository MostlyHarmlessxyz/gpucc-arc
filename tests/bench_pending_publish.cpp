#include "pending_outputs.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// Exact pre-optimization serial PendingOutputs implementation (src/main.cu:525-597)
// kept here for reproducible before-vs-after benchmarking.
struct SerialPendingOutputs {
    std::unordered_map<std::string, std::string> dirs;
    std::vector<std::pair<std::string, std::string>> files;

    void stage(std::string& path) {
        if (path == "/dev/null") return;
        auto parent = fs::path(path).parent_path();
        auto& dir = dirs[parent.string()];
        if (dir.empty()) {
            auto pattern = (parent / ".gpucc-XXXXXX").string();
            if (!::mkdtemp(pattern.data()))
                throw std::runtime_error("failed to stage output " + path + ": " + strerror(errno));
            dir = std::move(pattern);
        }
        std::string name = std::to_string(files.size());
        files.emplace_back(dir + "/" + name, path);
        path = files.back().first;
    }

    void cleanup() {
        for (const auto& file : files) ::unlink(file.first.c_str());
        files.clear();
        for (const auto& dir : dirs) if (!dir.second.empty()) ::rmdir(dir.second.c_str());
        dirs.clear();
    }

    void publish(bool allow_empty = false) {
        std::vector<std::string> backups(files.size());
        size_t published = 0;
        try {
            for (size_t i = 0; i < files.size(); ++i) {
                const auto& [staged, dest] = files[i];
                struct stat st{};
                if (::stat(staged.c_str(), &st) || !S_ISREG(st.st_mode) || (!allow_empty && !st.st_size))
                    throw std::runtime_error("missing or empty output " + dest);
                if (::lstat(dest.c_str(), &st)) {
                    if (errno == ENOENT) continue;
                    throw std::runtime_error("cannot stat " + dest + ": " + strerror(errno));
                }
                if (!S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode))
                    throw std::runtime_error("cannot replace " + dest);
                auto backup = staged + ".old";
                if (::link(dest.c_str(), backup.c_str()))
                    throw std::runtime_error("cannot preserve " + dest + ": " + strerror(errno));
                backups[i] = std::move(backup);
            }
            for (const auto& file : files) {
                if (::rename(file.first.c_str(), file.second.c_str()))
                    throw std::runtime_error("failed to publish " + file.second + ": " + strerror(errno));
                ++published;
            }
        } catch (...) {
            for (size_t i = 0; i < files.size(); ++i) {
                if (i >= published) {
                    if (!backups[i].empty()) ::unlink(backups[i].c_str());
                    continue;
                }
                const auto& dest = files[i].second;
                int rc = backups[i].empty() ? ::unlink(dest.c_str()) : ::rename(backups[i].c_str(), dest.c_str());
                if (rc) fprintf(stderr, "gpucc: failed to restore %s: %s\n", dest.c_str(), strerror(errno));
            }
            throw;
        }
        for (const auto& path : backups) if (!path.empty()) ::unlink(path.c_str());
        files.clear();
        cleanup();
    }

    ~SerialPendingOutputs() { cleanup(); }
};

static void create_dummy_files(const std::vector<std::string>& paths, const char* payload, size_t len) {
    for (const auto& p : paths) {
        int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) throw std::runtime_error("open failed: " + p);
        ssize_t w = ::write(fd, payload, len);
        ::close(fd);
        if (w != static_cast<ssize_t>(len)) throw std::runtime_error("write failed: " + p);
    }
}

template <typename PendingT>
static double run_once(const fs::path& base_dir, size_t nfiles, bool rebuild, size_t* workers_out = nullptr) {
    fs::path out = base_dir / "out";
    std::error_code ec;
    fs::remove_all(out, ec);
    fs::create_directories(out);

    const char old_payload[] = "OLD_OBJ_BYTES_0123456789";
    const char new_payload[] = "NEW_OBJ_BYTES_9876543210";

    std::vector<std::string> dest_paths;
    dest_paths.reserve(nfiles);
    for (size_t i = 0; i < nfiles; ++i) {
        dest_paths.push_back((out / ("tu_" + std::to_string(i) + ".o")).string());
    }
    if (rebuild) {
        create_dummy_files(dest_paths, old_payload, sizeof(old_payload) - 1);
    }

    PendingT pending;
    std::vector<std::string> staged_paths = dest_paths;
    for (auto& p : staged_paths) pending.stage(p);
    create_dummy_files(staged_paths, new_payload, sizeof(new_payload) - 1);

    auto t0 = std::chrono::steady_clock::now();
    pending.publish();
    auto t1 = std::chrono::steady_clock::now();

    if constexpr (std::is_same_v<PendingT, PendingOutputs>) {
        if (workers_out) *workers_out = pending.last_publish_workers();
    }

    fs::remove_all(out, ec);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static double median_of(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int main() {
    // Warm up global_vfs_pool threads before timing
    global_vfs_pool().parallel_for(32, [](size_t) {}, 2);

    std::string tmpl = "/tmp/gpucc-bench-publish-XXXXXX";
    if (!::mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    fs::path root = tmpl;

    const std::vector<size_t> counts = {250, 500, 1000, 1891};
    constexpr int kRuns = 5;

    std::printf("PendingOutputs::publish microbenchmark (median of %d runs, hw_threads=%u, pool_workers=%zu)\n",
                kRuns, std::thread::hardware_concurrency(), global_vfs_pool().num_workers());
    std::printf("%-8s %-8s %12s %12s %10s %8s\n",
                "Mode", "Files", "Serial(ms)", "Parallel(ms)", "Speedup", "Workers");
    std::printf("----------------------------------------------------------------\n");

    double last_clean_speedup = 0.0;
    double last_rebuild_speedup = 0.0;
    size_t last_workers = 0;

    try {
        for (bool rebuild : {false, true}) {
            for (size_t n : counts) {
                std::vector<double> serial_ms, par_ms;
                serial_ms.reserve(kRuns);
                par_ms.reserve(kRuns);
                size_t workers = 0;
                for (int r = 0; r < kRuns; ++r) {
                    serial_ms.push_back(run_once<SerialPendingOutputs>(root, n, rebuild));
                    par_ms.push_back(run_once<PendingOutputs>(root, n, rebuild, &workers));
                }
                double s_med = median_of(serial_ms);
                double p_med = median_of(par_ms);
                double speedup = s_med / std::max(p_med, 1e-6);
                std::printf("%-8s %-8zu %12.2f %12.2f %9.2fx %8zu\n",
                            rebuild ? "rebuild" : "clean", n, s_med, p_med, speedup, workers);
                if (n == 1891) {
                    if (rebuild) last_rebuild_speedup = speedup;
                    else last_clean_speedup = speedup;
                    last_workers = workers;
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Benchmark error: %s\n", e.what());
        std::error_code ec;
        fs::remove_all(root, ec);
        return 1;
    }

    std::error_code ec;
    fs::remove_all(root, ec);

    if (last_workers < 2) {
        std::fprintf(stderr, "FAIL: expected multi-threaded publish on 1891 files, got workers=%zu\n", last_workers);
        return 1;
    }
    std::printf("PASS bench_pending_publish (1891 clean=%.2fx, rebuild=%.2fx, workers=%zu)\n",
                last_clean_speedup, last_rebuild_speedup, last_workers);
    return 0;
}
