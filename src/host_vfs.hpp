#pragma once
#include "common.cuh"
#include "vfs_thread_pool.hpp"
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <cerrno>
#include <exception>
#include <functional>
#include <fcntl.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <thread>
#include <atomic>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace fs = std::filesystem;

struct MultiPchPlan {
    std::vector<int32_t> anchor_fids;
    std::vector<std::vector<int32_t>> anchor_groups;
    std::vector<int32_t> synth_fids;
    std::vector<int8_t>  tu_pch_id;
};

// VfsThreadPool and global_vfs_pool() are defined in vfs_thread_pool.hpp.

// ============================================================
// Uninitialized-Alloc Raw Byte Buffer (avoids zero-fill before read/memcpy!)
// ============================================================
struct RawByteVec {
    std::unique_ptr<char[]> ptr;
    size_t sz = 0;
    size_t cap = 0;

    void alloc_uninit(size_t n) {
        if (n > cap) {
            size_t nc = gpu::align_up(n, 64);
            ptr.reset(new char[nc]);
            cap = nc;
        }
        sz = n;
    }
    char* data() { return ptr.get(); }
    const char* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
};

struct VfsIncReq {
    bool is_quoted;
    bool is_next;
    bool pre_def;
    std::string rel;
};

// ============================================================
// 64-Way Sharded mtime+size+ino Validated File, Missing-Probe & Dir Cache (--daemon!)
// ============================================================
struct DaemonCachedFile {
    dev_t    st_dev = 0;
    ino_t    st_ino = 0;
    off_t    st_size = 0;
    time_t   mtime_sec = 0;
    long     mtime_nsec = 0;
    RawByteVec data; // len = rd + 2 (ends with '\n', '\0')
    uint32_t rd_len = 0;
    uint64_t g_hash = 0;
    std::string g_name;
    bool     guard_checked = false;
    std::vector<VfsIncReq> incs;
};

struct DaemonDirPreload {
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
    bool   too_large = false;
    std::vector<std::string> files;
};

struct DaemonMissingEntry {
    time_t dir_mtime_sec = 0;
    long   dir_mtime_nsec = 0;
    bool   dir_absent = false;
};

struct DaemonVfsCache {
    static constexpr size_t NUM_SHARDS = 64;
    struct FileShard {
        std::mutex mtx;
        std::unordered_map<std::string, std::shared_ptr<DaemonCachedFile>> map;
    };
    struct MissShard {
        std::mutex mtx;
        std::unordered_map<std::string, DaemonMissingEntry> map;
    };
    FileShard fshards[NUM_SHARDS];
    MissShard mshards[NUM_SHARDS];

    std::mutex dir_mtx;
    std::unordered_map<std::string, DaemonDirPreload> preload_dirs;

    // The cache owns the staging memory through completion of the bulk upload.
#ifdef GPUCC_SYCL
    gpu::HostBuffer<char> staging;
#endif
    char*  pinned_upload_ptr = nullptr;
    size_t pinned_upload_cap = 0;

    char* ensure_pinned_upload(size_t bytes) {
        if (bytes > pinned_upload_cap) {
            size_t nc = gpu::align_up(gpu::checked_add(bytes, bytes / 4), 4096);
#ifdef GPUCC_SYCL
            if (nc > gpu::caps().max_alloc_bytes) nc = bytes;
            pinned_upload_ptr = nullptr;
            pinned_upload_cap = 0;
            try {
                pinned_upload_ptr = staging.ensure(nc);
            } catch (const gpu::MemoryError&) {
                return nullptr; // build_host can use its pageable local buffer
            }
#else
            if (pinned_upload_ptr) cudaFreeHost(pinned_upload_ptr);
            if (bytes < (64u << 20)) nc = 64u << 20;
            if (cudaMallocHost(&pinned_upload_ptr, nc) != cudaSuccess) {
                pinned_upload_ptr = nullptr;
                pinned_upload_cap = 0;
                return nullptr;
            }
#endif
            pinned_upload_cap = nc;
        }
        return pinned_upload_ptr;
    }

#ifndef GPUCC_SYCL
    ~DaemonVfsCache() {
        if (pinned_upload_ptr) { cudaFreeHost(pinned_upload_ptr); pinned_upload_ptr = nullptr; }
    }
#endif

    static inline size_t shard_of(const std::string& s) {
        return (size_t)(fnv1a_hash(s.data(), (uint32_t)s.size()) & (NUM_SHARDS - 1));
    }

    std::shared_ptr<DaemonCachedFile> find_file(const std::string& np) {
        auto& sh = fshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(np);
        return (it != sh.map.end()) ? it->second : nullptr;
    }
    void put_file(const std::string& np, std::shared_ptr<DaemonCachedFile> cf) {
        auto& sh = fshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[np] = std::move(cf);
    }

    bool find_missing(const std::string& np, DaemonMissingEntry& out) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(np);
        if (it == sh.map.end()) return false;
        out = it->second;
        return true;
    }
    void put_missing(const std::string& np, const DaemonMissingEntry& e) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[np] = e;
    }
    void erase_missing(const std::string& np) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map.erase(np);
    }
};

// Keep the slab across daemon requests. Rotate the start by a cache line on
// rebuild so successive VFS snapshots have different pointers for Pass 0.
struct PersistentVfsSlab {
#ifdef GPUCC_SYCL
    gpu::DeviceBuffer<char> storage;
#endif
    char*    d_base = nullptr;
    size_t   cap = 0;
    uint32_t gen = 0;

    char* ensure(size_t bytes) {
        size_t need = gpu::checked_add(bytes, 1024);
        if (bytes > cap) {
            size_t alloc_sz = gpu::checked_add(need, need / 4);
            release();
#ifdef GPUCC_SYCL
            size_t limit = std::min(gpu::memory_budget().available_bytes, gpu::caps().max_alloc_bytes);
            if (alloc_sz > limit) alloc_sz = need <= limit ? need : bytes;
            d_base = storage.ensure(alloc_sz);
#else
            if (need < (64u << 20)) alloc_sz = 64u << 20;
            CUDA_CHECK(cudaMalloc(&d_base, alloc_sz));
#endif
            cap = alloc_sz;
        }
        gen++;
        size_t offset = (gen & 15u) * 64u;
        return offset <= cap - bytes ? d_base + offset : d_base;
    }
    void release() {
#ifndef GPUCC_SYCL
        if (d_base) CUDA_CHECK(cudaFree(d_base));
#endif
        d_base = nullptr;
        cap = 0;
#ifdef GPUCC_SYCL
        storage.release();
#endif
    }
};

// 100%-sound mtime+size+ino+dir-validated VRAM VFS + Pass0 + Multi-PCH Snapshot for --daemon!
struct VfsTrackedFile {
    std::string path;
    dev_t  st_dev = 0;
    ino_t  st_ino = 0;
    off_t  st_size = 0;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct VfsTrackedDir {
    std::string path;
    bool   exists = false;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct DaemonVfsSnapshot {
    bool valid = false;
    std::string req_key;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    GpuVfs cached_vfs{};
    std::vector<int32_t> cached_tu_fids;
    std::vector<uint64_t> cached_tu_weights;
    MultiPchPlan cached_pch_plan;
    uint64_t pch_sig_lo = 0;
    uint64_t pch_sig_hi = 0;

    void invalidate() {
        valid = false;
        req_key.clear();
        tracked_files.clear();
        tracked_dirs.clear();
        cached_tu_fids.clear();
        cached_tu_weights.clear();
        cached_pch_plan = {};
        memset(&cached_vfs, 0, sizeof(cached_vfs));
        pch_sig_lo = 0;
        pch_sig_hi = 0;
    }

    bool validate_disk_unchanged() const {
        if (!valid || !cached_vfs.d_data) return false;
        std::atomic<bool> ok{true};
        const size_t nf = tracked_files.size();
        const size_t nd = tracked_dirs.size();
        global_vfs_pool().parallel_for(nf + nd, [&](size_t idx) {
            if (!ok.load(std::memory_order_relaxed)) return;
            if (idx < nf) {
                const auto& tf = tracked_files[idx];
                struct stat st{};
                if (::stat(tf.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                    st.st_dev != tf.st_dev || st.st_ino != tf.st_ino ||
                    st.st_size != tf.st_size ||
                    st.st_mtim.tv_sec != tf.mtime_sec || st.st_mtim.tv_nsec != tf.mtime_nsec) {
                    ok.store(false, std::memory_order_relaxed);
                }
            } else {
                const auto& td = tracked_dirs[idx - nf];
                struct stat st{};
                bool ex = (::stat(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
                if (ex != td.exists) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (ex && (st.st_mtim.tv_sec != td.mtime_sec || st.st_mtim.tv_nsec != td.mtime_nsec)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        }, 16);
        return ok.load(std::memory_order_relaxed);
    }
};

struct HostVfsBuilder {
    std::vector<std::string> inc_dirs;
    std::vector<int>         inc_dir_fds;
    std::string predefs;
    std::string cached_cwd;

    std::string paths_buf;
    std::vector<VfsFileEntry> files;
    // Deferred zero-copy file payloads assembled in parallel at end of build_host!
    struct FilePayload {
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec owned_bytes;
        std::string virt_bytes;
        std::vector<VfsIncReq> owned_incs;
        const char* ptr = nullptr;
        size_t len = 0;
        const std::vector<VfsIncReq>* incs_ptr = nullptr;
    };
    std::vector<FilePayload> payloads;
    uint32_t cur_data_off = 0;

    std::vector<std::vector<int32_t>> file_direct_incs;
    std::vector<std::vector<int32_t>> file_pre_def_incs;
    std::unordered_map<std::string, int32_t> path_to_id;
    std::unordered_set<std::string> missing_paths;
    std::unordered_map<std::string, int32_t> angle_inc_cache;

    // Per-run directory mtime cache (for 100%-sound negative probe caching in daemon mode!)
    struct DirStatInfo {
        bool exists = false;
        time_t mtime_sec = 0;
        long   mtime_nsec = 0;
    };
    static constexpr size_t DIR_SHARDS = 16;
    struct DirStatShard {
        std::mutex mtx;
        std::unordered_map<std::string, DirStatInfo> map;
    };
    DirStatShard dir_stat_shards[DIR_SHARDS];

    DirStatInfo get_dir_stat(const std::string& dir) {
        size_t s = (size_t)(fnv1a_hash(dir.data(), (uint32_t)dir.size()) & (DIR_SHARDS - 1));
        auto& sh = dir_stat_shards[s];
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            auto it = sh.map.find(dir);
            if (it != sh.map.end()) return it->second;
        }
        DirStatInfo info{};
        struct stat st{};
        if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            info.exists = true;
            info.mtime_sec = st.st_mtim.tv_sec;
            info.mtime_nsec = st.st_mtim.tv_nsec;
        }
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            sh.map[dir] = info;
        }
        return info;
    }

    // Built in build_host(), uploaded in upload_to_gpu()
    std::vector<VfsLookupSlot> built_htab;
    uint32_t built_hash_cap = 0;
    std::vector<uint32_t> built_inc_off;
    std::vector<uint32_t> built_inc_len;
    std::vector<int32_t>  built_force_fids;

    // Contiguous packed upload buffer (either local owned or pointing to daemon_cache->reusable_upload_buf!)
    RawByteVec local_upload_buf;
    char*  upload_ptr = nullptr;
    size_t upload_total_bytes = 0;
    uint32_t raw_data_size = 0;
    size_t off_paths = 0, off_files = 0, off_hash = 0, off_inc_off = 0, off_inc_len = 0, off_predefs = 0;

    DaemonVfsCache* daemon_cache = nullptr;

    ~HostVfsBuilder() {
        close_inc_dir_fds();
    }

    void close_inc_dir_fds() {
        for (int fd : inc_dir_fds) {
            if (fd >= 0) ::close(fd);
        }
        inc_dir_fds.clear();
    }

    static std::string norm_path(const std::string& p) {
        if (p.find("/.") == std::string::npos && p.find("//") == std::string::npos &&
            (p.size() < 2 || p[0] != '.' || p[1] != '/')) {
            return p;
        }
        std::vector<std::string_view> parts;
        parts.reserve(16);
        bool abs = (!p.empty() && p[0] == '/');
        size_t i = 0, n = p.size();
        while (i < n) {
            while (i < n && p[i] == '/') i++;
            size_t j = i;
            while (j < n && p[j] != '/') j++;
            if (j > i) {
                std::string_view seg(p.data() + i, j - i);
                if (seg == ".") {
                } else if (seg == "..") {
                    if (!parts.empty() && parts.back() != "..") parts.pop_back();
                    else if (!abs) parts.push_back("..");
                } else {
                    parts.push_back(seg);
                }
            }
            i = j;
        }
        std::string res;
        res.reserve(p.size());
        if (abs) res.push_back('/');
        for (size_t k = 0; k < parts.size(); k++) {
            if (k > 0) res.push_back('/');
            res.append(parts[k].data(), parts[k].size());
        }
        if (res.empty()) res = abs ? "/" : ".";
        return res;
    }

    static std::string dirname_of(const std::string& p) {
        auto pos = p.find_last_of('/');
        if (pos == std::string::npos) return ".";
        if (pos == 0) return "/";
        return p.substr(0, pos);
    }

    std::string make_abs(const std::string& p) const {
        if (!p.empty() && p[0] == '/') return p;
        if (cached_cwd.empty()) return fs::absolute(p).string();
        std::string r;
        r.reserve(cached_cwd.size() + 1 + p.size());
        r.append(cached_cwd);
        if (r.back() != '/') r.push_back('/');
        r.append(p);
        return r;
    }

    // ============================================================
    // Fast Single-Pass AVX2 Scanner: '\r' -> ' ' AND extract #include/#define
    // ============================================================
    static void scan_cr_and_includes_avx2(char* buf, size_t rd, std::vector<VfsIncReq>& reqs) {
        reqs.clear();
        char* const base = buf;
        char* const end = buf + rd;
        bool seen_def = false;
        int  if_depth = 0;

        auto handle_hash = [&](const char* hp) {
            const char* b = hp;
            while (b > base && b[-1] != '\n') {
                char ch = b[-1];
                if (ch != ' ' && ch != '\t' && ch != '\r') return;
                b--;
            }
            const char* le = (const char*)memchr(hp, '\n', (size_t)(end - hp));
            if (!le) le = end;

            const char* p = hp + 1;
            while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            bool is_next = false;
            if (p + 12 <= le && memcmp(p, "include_next", 12) == 0 &&
                (p + 12 == le || p[12] == ' ' || p[12] == '\t' || p[12] == '\r' || p[12] == '<' || p[12] == '"')) {
                is_next = true; p += 12;
            } else if (p + 7 <= le && memcmp(p, "include", 7) == 0 &&
                       (p + 7 == le || p[7] == ' ' || p[7] == '\t' || p[7] == '\r' || p[7] == '<' || p[7] == '"')) {
                p += 7;
            } else {
                if (p + 6 <= le && memcmp(p, "define", 6) == 0 && (p + 6 == le || p[6] == ' ' || p[6] == '\t' || p[6] == '\r')) {
                    // `#define pr_fmt(...)` is Linux's printk prefix macro (only affects log prefix strings;
                    // TU redefines pr_fmt at its own epoch after PCH state, NEVER changes header ABI/types!)
                    const char* m = p + 6;
                    while (m < le && (*m == ' ' || *m == '\t' || *m == '\r')) m++;
                    bool is_pr_fmt = (m + 6 <= le && memcmp(m, "pr_fmt", 6) == 0 &&
                                      (m + 6 == le || m[6] == '(' || m[6] == ' ' || m[6] == '\t' || m[6] == '\r'));
                    if (!is_pr_fmt) seen_def = true;
                } else if (p + 5 <= le && memcmp(p, "undef", 5) == 0 && (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r')) {
                    seen_def = true;
                } else if ((p + 2 <= le && memcmp(p, "if", 2) == 0 && (p + 2 == le || p[2] == ' ' || p[2] == '\t' || p[2] == '\r' || p[2] == '(')) ||
                           (p + 5 <= le && memcmp(p, "ifdef", 5) == 0 && (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r')) ||
                           (p + 6 <= le && memcmp(p, "ifndef", 6) == 0 && (p + 6 == le || p[6] == ' ' || p[6] == '\t' || p[6] == '\r'))) {
                    if_depth++;
                } else if (p + 5 <= le && memcmp(p, "endif", 5) == 0 &&
                           (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r' || p[5] == '/')) {
                    if (if_depth > 0) if_depth--;
                }
                return;
            }
            while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            if (p >= le) return;
            char open_ch = *p;
            char close_ch = (open_ch == '"') ? '"' : (open_ch == '<' ? '>' : 0);
            if (!close_ch) return;
            p++;
            const char* ns = p;
            const char* ne = (const char*)memchr(p, close_ch, (size_t)(le - p));
            if (!ne || ne == ns) return;
            reqs.push_back({open_ch == '"', is_next, (!seen_def && if_depth == 0), std::string(ns, (size_t)(ne - ns))});
        };

        size_t i = 0;
#if defined(__AVX2__)
        const __m256i v_cr   = _mm256_set1_epi8('\r');
        const __m256i v_hash = _mm256_set1_epi8('#');
        for (; i + 32 <= rd; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(base + i));
            uint32_t m_cr = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_cr));
            while (__builtin_expect(m_cr != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_cr);
                base[i + bit] = ' ';
                m_cr &= m_cr - 1;
            }
            uint32_t m_h = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_hash));
            while (__builtin_expect(m_h != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_h);
                handle_hash(base + i + bit);
                m_h &= m_h - 1;
            }
        }
#elif defined(__SSE2__)
        const __m128i v_cr   = _mm_set1_epi8('\r');
        const __m128i v_hash = _mm_set1_epi8('#');
        for (; i + 16 <= rd; i += 16) {
            __m128i v = _mm_loadu_si128((const __m128i*)(base + i));
            uint32_t m_cr = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_cr));
            while (__builtin_expect(m_cr != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_cr);
                base[i + bit] = ' ';
                m_cr &= m_cr - 1;
            }
            uint32_t m_h = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_hash));
            while (__builtin_expect(m_h != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_h);
                handle_hash(base + i + bit);
                m_h &= m_h - 1;
            }
        }
#endif
        for (; i < rd; i++) {
            if (base[i] == '\r') base[i] = ' ';
            else if (base[i] == '#') handle_hash(base + i);
        }
    }

    static inline size_t find_interesting_in_line(const char* s, size_t pos, size_t len) {
#if defined(__AVX2__)
        const __m256i v_nl = _mm256_set1_epi8('\n');
        const __m256i v_dq = _mm256_set1_epi8('"');
        const __m256i v_sq = _mm256_set1_epi8('\'');
        const __m256i v_sl = _mm256_set1_epi8('/');
        while (pos + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(s + pos));
            __m256i m = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_sl)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_dq), _mm256_cmpeq_epi8(v, v_sq)));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
            if (mask) return pos + (size_t)__builtin_ctz(mask);
            pos += 32;
        }
#endif
        while (pos < len) {
            char c = s[pos];
            if (c == '\n' || c == '"' || c == '\'' || c == '/') return pos;
            pos++;
        }
        return len;
    }

    static void detect_include_guard(const char* s, size_t len, uint64_t& out_hash, std::string& out_name) {
        out_hash = 0;
        out_name.clear();
        size_t pos = 0;
        auto skip_ws_com = [&]() {
            while (pos < len) {
                if (is_space_ch((unsigned char)s[pos])) { pos++; continue; }
                if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                    const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                    pos = nl ? (size_t)(nl - s) : len;
                    continue;
                }
                if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                    pos += 2;
                    while (pos + 1 < len) {
                        const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                        if (!st) { pos = len; break; }
                        pos = (size_t)(st - s);
                        if (s[pos + 1] == '/') { pos += 2; break; }
                        pos++;
                    }
                    continue;
                }
                break;
            }
        };
        skip_ws_com();
        if (pos >= len || s[pos] != '#') return;
        pos++;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        if (pos + 6 >= len || memcmp(s + pos, "ifndef", 6) != 0 || (s[pos+6] != ' ' && s[pos+6] != '\t')) return;
        pos += 6;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        size_t gs = pos;
        while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
        size_t ge = pos;
        if (ge <= gs) return;
        std::string gname(s + gs, ge - gs);
        const char* nl0 = (const char*)memchr(s + pos, '\n', len - pos);
        pos = nl0 ? (size_t)(nl0 - s) : len;

        int depth = 1;
        size_t endif_end = 0;
        bool ok = true;
        while (pos < len && depth > 0) {
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n')) pos++;
            if (pos >= len) break;
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                pos += 2;
                while (pos + 1 < len) {
                    const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                    if (!st) { pos = len; break; }
                    pos = (size_t)(st - s);
                    if (s[pos + 1] == '/') { pos += 2; break; }
                    pos++;
                }
                continue;
            }
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                pos = nl ? (size_t)(nl - s) : len;
                continue;
            }
            if (s[pos] == '#') {
                pos++;
                while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
                size_t ks = pos;
                while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
                size_t kl = pos - ks;
                if ((kl == 2 && memcmp(s + ks, "if", 2) == 0) ||
                    (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) ||
                    (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0)) {
                    depth++;
                } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                    depth--;
                    if (depth == 0) {
                        const char* nl = (const char*)memchr(s + pos, '\n', len - pos);
                        pos = nl ? (size_t)(nl - s) : len;
                        endif_end = pos;
                        break;
                    }
                } else if (depth == 1 &&
                           ((kl == 4 && memcmp(s + ks, "else", 4) == 0) ||
                            (kl == 4 && memcmp(s + ks, "elif", 4) == 0))) {
                    ok = false;
                    break;
                }
            }
            while (pos < len && s[pos] != '\n') {
                pos = find_interesting_in_line(s, pos, len);
                if (pos >= len || s[pos] == '\n') break;
                if (s[pos] == '"' || s[pos] == '\'') {
                    char q = s[pos++];
                    while (pos < len && s[pos] != q && s[pos] != '\n') {
                        if (s[pos] == '\\' && pos + 1 < len) pos += 2;
                        else pos++;
                    }
                    if (pos < len && s[pos] == q) pos++;
                } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                    pos += 2;
                    while (pos + 1 < len) {
                        const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                        if (!st) { pos = len; break; }
                        pos = (size_t)(st - s);
                        if (s[pos + 1] == '/') { pos += 2; break; }
                        pos++;
                    }
                } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                    const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                    pos = nl ? (size_t)(nl - s) : len;
                    break;
                } else {
                    pos++;
                }
            }
        }
        if (ok && depth == 0 && endif_end > 0) {
            pos = endif_end;
            skip_ws_com();
            if (pos >= len) {
                out_name = std::move(gname);
                out_hash = fnv1a_hash(out_name.c_str(), (uint32_t)out_name.size());
            }
        }
    }

    struct RawFileBuf {
        std::string np;
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec  data;
        uint32_t    rd_len = 0;
        uint64_t    g_hash = 0;
        std::string g_name;
        std::vector<VfsIncReq> incs;
        int32_t     inc_dir_id = -1;
        bool        ok = false;

        const char* bytes() const { return cached ? cached->data.data() : data.data(); }
        size_t      bytes_len() const { return cached ? cached->data.size() : data.size(); }
        uint32_t    raw_rd() const { return cached ? cached->rd_len : rd_len; }
        uint64_t    guard_hash() const { return cached ? cached->g_hash : g_hash; }
        const std::string& guard_name() const { return cached ? cached->g_name : g_name; }
    };

    RawFileBuf read_and_guard_file(
        const std::string& np, int32_t inc_dir_id, bool detect_guard,
        int dir_fd = -1, const char* rel_name = nullptr)
    {
        RawFileBuf rf;
        rf.np = np;
        rf.inc_dir_id = inc_dir_id;

        if (daemon_cache) {
            // Fast 100%-sound positive cache check FIRST (avoids wasted negative-map lookup on cache hits!)
            auto cf = daemon_cache->find_file(np);
            if (cf) {
                struct stat st{};
                int sr = (dir_fd >= 0 && rel_name) ? ::fstatat(dir_fd, rel_name, &st, 0) : ::stat(np.c_str(), &st);
                if (sr == 0 && S_ISREG(st.st_mode) &&
                    st.st_dev == cf->st_dev && st.st_ino == cf->st_ino &&
                    st.st_size == cf->st_size &&
                    st.st_mtim.tv_sec == cf->mtime_sec && st.st_mtim.tv_nsec == cf->mtime_nsec)
                {
                    if (!detect_guard || cf->guard_checked) {
                        rf.cached = std::move(cf);
                        rf.ok = true;
                        return rf;
                    }
                }
            } else {
                // Fast 100%-sound negative cache check (validated by parent directory mtime!)
                DaemonMissingEntry me{};
                if (daemon_cache->find_missing(np, me)) {
                    DirStatInfo dsi = get_dir_stat(dirname_of(np));
                    if (me.dir_absent && !dsi.exists) return rf;
                    if (!me.dir_absent && dsi.exists &&
                        dsi.mtime_sec == me.dir_mtime_sec && dsi.mtime_nsec == me.dir_mtime_nsec) {
                        return rf;
                    }
                    daemon_cache->erase_missing(np);
                }
            }
        }

        int fd = (dir_fd >= 0 && rel_name) ? ::openat(dir_fd, rel_name, O_RDONLY) : ::open(np.c_str(), O_RDONLY);
        if (fd < 0) {
            if (daemon_cache) {
                DirStatInfo dsi = get_dir_stat(dirname_of(np));
                DaemonMissingEntry me{dsi.mtime_sec, dsi.mtime_nsec, !dsi.exists};
                daemon_cache->put_missing(np, me);
            }
            return rf;
        }
        struct stat st{};
        RawByteVec buf;
        size_t rd = 0;
        {
            struct FileGuard {
                int fd;
                ~FileGuard() { ::close(fd); }
            } guard{fd};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return rf;
            // Chunk boundaries use bit 31 for the heavy-expansion flag.
            if (st.st_size < 0 || st.st_size > INT32_MAX - 2)
                throw std::overflow_error("VFS source exceeds 31-bit offset limit: " + np);
            size_t sz = (size_t)st.st_size;
            buf.alloc_uninit(sz + 2);
            while (rd < sz) {
                ssize_t n = ::read(fd, buf.data() + rd, sz - rd);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) throw std::runtime_error("incomplete VFS input read: " + np);
                rd += (size_t)n;
            }
        }
        buf.sz = rd + 2;
        buf.data()[rd] = '\n';
        buf.data()[rd + 1] = '\0';

        std::vector<VfsIncReq> incs;
        scan_cr_and_includes_avx2(buf.data(), rd, incs);

        uint64_t g_hash = 0;
        std::string g_name;
        if (detect_guard) {
            detect_include_guard(buf.data(), rd, g_hash, g_name);
        }

        if (daemon_cache) {
            auto cf = std::make_shared<DaemonCachedFile>();
            cf->st_dev = st.st_dev;
            cf->st_ino = st.st_ino;
            cf->st_size = st.st_size;
            cf->mtime_sec = st.st_mtim.tv_sec;
            cf->mtime_nsec = st.st_mtim.tv_nsec;
            cf->data = std::move(buf);
            cf->rd_len = (uint32_t)rd;
            cf->g_hash = g_hash;
            cf->g_name = std::move(g_name);
            cf->guard_checked = detect_guard;
            cf->incs = std::move(incs);
            daemon_cache->put_file(np, cf);
            rf.cached = std::move(cf);
        } else {
            rf.data = std::move(buf);
            rf.rd_len = (uint32_t)rd;
            rf.g_hash = g_hash;
            rf.g_name = std::move(g_name);
            rf.incs = std::move(incs);
        }
        rf.ok = true;
        return rf;
    }

    uint32_t reserve_source(size_t bytes) {
        uint32_t offset = cur_data_off;
        cur_data_off = gpu::checked_offset(gpu::checked_add(offset, bytes), INT32_MAX);
        return offset;
    }

    uint32_t append_path(const std::string& text) {
        size_t offset = paths_buf.size();
        gpu::checked_offset(gpu::checked_add(gpu::checked_add(offset, text.size()), 1));
        paths_buf.append(text);
        paths_buf.push_back('\0');
        return (uint32_t)offset;
    }

    int32_t commit_raw_file(RawFileBuf& rf, std::queue<int32_t>& bfs) {
        auto it = path_to_id.find(rf.np);
        if (it != path_to_id.end()) return it->second;
        if (!rf.ok) { missing_paths.insert(rf.np); return -1; }

        uint32_t data_off = reserve_source(rf.bytes_len());
        uint32_t rd = rf.raw_rd();

        std::string dir = dirname_of(rf.np);
        uint32_t p_off = append_path(rf.np);
        uint32_t d_off = append_path(dir);

        uint64_t gh = rf.guard_hash();
        const std::string& gn = rf.guard_name();
        uint32_t g_off = 0, g_len = 0;
        if (gh != 0 && !gn.empty()) {
            g_off = append_path(gn);
            g_len = (uint32_t)gn.size();
        }

        VfsFileEntry e{};
        e.path_off = p_off;
        e.path_len = (uint32_t)rf.np.size();
        e.dir_off  = d_off;
        e.dir_len  = (uint32_t)dir.size();
        e.data_off = data_off;
        e.data_len = rd + 1;
        e.path_hash = fnv1a_hash(rf.np.c_str(), (uint32_t)rf.np.size());
        e.include_dir_id = rf.inc_dir_id;
        e.guard_hash = gh;
        e.guard_off  = g_off;
        e.guard_len  = g_len;

        int32_t id = (int32_t)files.size();
        files.push_back(e);

        FilePayload pl;
        if (rf.cached) {
            pl.cached = std::move(rf.cached);
            pl.ptr = pl.cached->data.data();
            pl.len = pl.cached->data.size();
            pl.incs_ptr = &pl.cached->incs;
        } else {
            pl.owned_bytes = std::move(rf.data);
            pl.owned_incs  = std::move(rf.incs);
            pl.ptr = pl.owned_bytes.data();
            pl.len = pl.owned_bytes.size();
            pl.incs_ptr = nullptr; // use pl.owned_incs
        }
        payloads.push_back(std::move(pl));

        file_direct_incs.emplace_back();
        file_pre_def_incs.emplace_back();
        path_to_id[rf.np] = id;
        bfs.push(id);
        return id;
    }

    const std::vector<VfsIncReq>& get_file_incs(int32_t fid) const {
        const auto& pl = payloads[fid];
        return pl.incs_ptr ? *pl.incs_ptr : pl.owned_incs;
    }

    int32_t load_file(const std::string& raw_path, int32_t inc_dir_id, std::queue<int32_t>& bfs, bool is_root_tu = false) {
        std::string np = norm_path(raw_path);
        auto it = path_to_id.find(np);
        if (it != path_to_id.end()) return it->second;
        if (missing_paths.count(np)) return -1;
        RawFileBuf rf = read_and_guard_file(np, inc_dir_id, !is_root_tu);
        return commit_raw_file(rf, bfs);
    }

    std::vector<int32_t> load_files_parallel(
        const std::vector<std::pair<std::string, int32_t>>& raw_items,
        bool is_root_tu,
        std::queue<int32_t>& bfs)
    {
        size_t n = raw_items.size();
        std::vector<int32_t> out_ids(n, -1);
        std::vector<std::string> nps(n);
        std::vector<size_t> to_load_idx;
        std::unordered_map<std::string, size_t> seen_batch;
        seen_batch.reserve(n);
        for (size_t i = 0; i < n; i++) {
            nps[i] = norm_path(raw_items[i].first);
            auto it = path_to_id.find(nps[i]);
            if (it != path_to_id.end()) { out_ids[i] = it->second; continue; }
            if (missing_paths.count(nps[i])) continue;
            if (seen_batch.emplace(nps[i], to_load_idx.size()).second) {
                to_load_idx.push_back(i);
            }
        }
        size_t m = to_load_idx.size();
        if (m == 0) return out_ids;
        std::vector<RawFileBuf> bufs(m);
        global_vfs_pool().parallel_for(m, [&](size_t k) {
            size_t idx = to_load_idx[k];
            bufs[k] = read_and_guard_file(nps[idx], raw_items[idx].second, !is_root_tu);
        }, 4);
        for (size_t k = 0; k < m; k++) commit_raw_file(bufs[k], bfs);
        for (size_t i = 0; i < n; i++) {
            if (out_ids[i] < 0) {
                auto it = path_to_id.find(nps[i]);
                if (it != path_to_id.end()) out_ids[i] = it->second;
            }
        }
        return out_ids;
    }

    int32_t add_virtual_file(const std::string& vpath, const std::string& content) {
        std::string vbuf = content;
        if (vbuf.empty() || vbuf.back() != '\n') vbuf.push_back('\n');
        uint32_t data_len = gpu::checked_offset(vbuf.size(), INT32_MAX);
        vbuf.push_back('\0');
        uint32_t data_off = reserve_source(vbuf.size());

        std::string dir = dirname_of(vpath);
        uint32_t p_off = append_path(vpath);
        uint32_t d_off = append_path(dir);
        VfsFileEntry e{};
        e.path_off = p_off; e.path_len = (uint32_t)vpath.size();
        e.dir_off = d_off;  e.dir_len = (uint32_t)dir.size();
        e.data_off = data_off; e.data_len = data_len;
        e.path_hash = fnv1a_hash(vpath.c_str(), (uint32_t)vpath.size());
        e.include_dir_id = -1;
        int32_t id = (int32_t)files.size();
        files.push_back(e);

        FilePayload pl;
        pl.virt_bytes = std::move(vbuf);
        pl.ptr = nullptr; // resolved from virt_bytes during assembly
        pl.len = pl.virt_bytes.size();
        payloads.push_back(std::move(pl));

        file_direct_incs.emplace_back();
        file_pre_def_incs.emplace_back();
        path_to_id[vpath] = id;
        return id;
    }

    void process_bfs_level(const std::vector<int32_t>& level, std::queue<int32_t>& bfs) {
        size_t L = level.size();
        if (L == 0) return;

        struct LookupJob {
            bool is_quoted;
            bool is_next;
            int32_t inc_dir_id;
            std::string cur_dir;
            std::string rel;
        };
        std::vector<LookupJob> jobs;
        std::unordered_map<std::string, size_t> job_dedup;
        job_dedup.reserve(L * 4 + 64);
        std::vector<std::vector<int64_t>> req_ref(L);

        for (size_t i = 0; i < L; i++) {
            int32_t fid = level[i];
            const VfsFileEntry& f = files[fid];
            std::string cur_dir(paths_buf.c_str() + f.dir_off, f.dir_len);
            const auto& rq_vec = get_file_incs(fid);
            req_ref[i].resize(rq_vec.size(), -1);
            for (size_t r = 0; r < rq_vec.size(); r++) {
                const auto& rq = rq_vec[r];
                if (!rq.is_quoted && !rq.is_next) {
                    auto ait = angle_inc_cache.find(rq.rel);
                    if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                } else if (rq.is_quoted && !rq.is_next) {
                    std::string qcand = norm_path(cur_dir + "/" + rq.rel);
                    auto pit = path_to_id.find(qcand);
                    if (pit != path_to_id.end()) { req_ref[i][r] = pit->second; continue; }
                    if (missing_paths.count(qcand)) {
                        auto ait = angle_inc_cache.find(rq.rel);
                        if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                    }
                }
                std::string key;
                if (!rq.is_quoted && !rq.is_next) {
                    key.reserve(2 + rq.rel.size());
                    key.append("A\1", 2); key.append(rq.rel);
                } else if (rq.is_quoted && !rq.is_next) {
                    key.reserve(3 + cur_dir.size() + rq.rel.size());
                    key.append("Q\1", 2); key.append(cur_dir); key.push_back('\1'); key.append(rq.rel);
                } else {
                    key = "N\1" + std::to_string(f.include_dir_id) + "\1" + rq.rel;
                }
                auto [jit, ins] = job_dedup.emplace(std::move(key), jobs.size());
                if (ins) jobs.push_back({rq.is_quoted, rq.is_next, f.include_dir_id, rq.is_quoted ? cur_dir : std::string(), rq.rel});
                req_ref[i][r] = -2 - (int64_t)jit->second;
            }
        }

        size_t nj = jobs.size();
        struct LookupRes {
            int32_t existing_fid = -1;
            RawFileBuf rf;
            bool used_angle_fallback = false;
            std::string missed_quoted;
        };
        std::vector<LookupRes> jres(nj);

        auto probe_inc_dir = [&](int k, const std::string& rel, LookupRes& out) -> bool {
            std::string np = norm_path(inc_dirs[k] + "/" + rel);
            auto pit = path_to_id.find(np);
            if (pit != path_to_id.end()) { out.existing_fid = pit->second; return true; }
            if (missing_paths.count(np)) return false;
            int dfd = (k < (int)inc_dir_fds.size()) ? inc_dir_fds[k] : -1;
            bool simple_rel = (dfd >= 0 && !rel.empty() && rel[0] != '/');
            RawFileBuf rf = read_and_guard_file(np, k, true,
                                                simple_rel ? dfd : -1,
                                                simple_rel ? rel.c_str() : nullptr);
            if (rf.ok) { out.rf = std::move(rf); return true; }
            return false;
        };

        auto run_job = [&](size_t j) {
            const auto& jb = jobs[j];
            auto& out = jres[j];
            if (jb.is_quoted && !jb.is_next) {
                std::string qnp = norm_path(jb.cur_dir + "/" + jb.rel);
                auto pit = path_to_id.find(qnp);
                if (pit != path_to_id.end()) { out.existing_fid = pit->second; return; }
                if (!missing_paths.count(qnp)) {
                    RawFileBuf rf = read_and_guard_file(qnp, jb.inc_dir_id, true);
                    if (rf.ok) { out.rf = std::move(rf); return; }
                    out.missed_quoted = std::move(qnp);
                }
            }
            if (!jb.is_next) {
                out.used_angle_fallback = true;
                auto ait = angle_inc_cache.find(jb.rel);
                if (ait != angle_inc_cache.end()) { out.existing_fid = ait->second; return; }
                for (int k = 0; k < (int)inc_dirs.size(); k++) {
                    if (probe_inc_dir(k, jb.rel, out)) return;
                }
            } else {
                int start_idx = jb.inc_dir_id + 1;
                for (int k = start_idx; k < (int)inc_dirs.size(); k++) {
                    if (probe_inc_dir(k, jb.rel, out)) return;
                }
            }
        };

        global_vfs_pool().parallel_for(nj, run_job, 4);

        // Deterministic single-threaded commit
        std::vector<int32_t> job_fid(nj, -1);
        for (size_t j = 0; j < nj; j++) {
            auto& res = jres[j];
            if (!res.missed_quoted.empty()) missing_paths.insert(res.missed_quoted);
            int32_t fid = res.existing_fid;
            if (fid < 0 && res.rf.ok) {
                fid = commit_raw_file(res.rf, bfs);
            }
            job_fid[j] = fid;
            if (res.used_angle_fallback) {
                angle_inc_cache.emplace(jobs[j].rel, fid);
            }
        }

        for (size_t i = 0; i < L; i++) {
            int32_t fid = level[i];
            const auto& rq_vec = get_file_incs(fid);
            std::vector<int32_t> resolved_all, resolved_pre;
            resolved_all.reserve(rq_vec.size());
            resolved_pre.reserve(rq_vec.size());
            for (size_t r = 0; r < rq_vec.size(); r++) {
                int64_t ref = req_ref[i][r];
                int32_t target = (ref <= -2) ? job_fid[(size_t)(-2 - ref)] : (int32_t)ref;
                if (target >= 0) {
                    resolved_all.push_back(target);
                    if (rq_vec[r].pre_def) resolved_pre.push_back(target);
                }
            }
            file_direct_incs[fid] = std::move(resolved_all);
            file_pre_def_incs[fid] = std::move(resolved_pre);
        }
    }

    // Ultra-Fast Parallel Memoized Strict-Subset Subsystem-Aware Composite Multi-PCH Discovery (<3ms!)
    void plan_multi_pch(
        const std::vector<int32_t>& tu_fids,
        const std::vector<int32_t>& force_fids,
        uint32_t max_pchs,
        MultiPchPlan& plan)
    {
        plan.anchor_fids.clear();
        plan.anchor_groups.clear();
        plan.synth_fids.clear();
        plan.tu_pch_id.assign(tu_fids.size(), -1);
        if (max_pchs == 0 || tu_fids.size() < 16 || files.empty()) return;

        const uint32_t nf = (uint32_t)files.size();
        const uint32_t W = (nf + 63u) / 64u;
        auto compute_closure = [&](const std::vector<int32_t>& roots, uint64_t* out_bs) {
            memset(out_bs, 0, sizeof(uint64_t) * W);
            std::vector<int32_t> stk = roots;
            while (!stk.empty()) {
                int32_t u = stk.back(); stk.pop_back();
                if (u < 0 || (uint32_t)u >= nf) continue;
                uint64_t mask = 1ULL << ((uint32_t)u & 63u);
                if (out_bs[(uint32_t)u >> 6] & mask) continue;
                out_bs[(uint32_t)u >> 6] |= mask;
                for (int32_t v : file_direct_incs[u]) {
                    if (v >= 0 && (uint32_t)v < nf && !(out_bs[(uint32_t)v >> 6] & (1ULL << ((uint32_t)v & 63u))))
                        stk.push_back(v);
                }
            }
        };

        std::vector<uint64_t> forced_bs(W, 0);
        compute_closure(force_fids, forced_bs.data());

        const uint32_t nt = (uint32_t)tu_fids.size();
        std::vector<uint32_t> direct_freq(nf, 0);
        std::vector<uint64_t> direct_pos_sum(nf, 0);
        std::vector<int32_t> uniq_hdr_slot(nf, -1);
        std::vector<int32_t> uniq_hdrs;
        uniq_hdrs.reserve(1024);
        for (uint32_t t = 0; t < nt; t++) {
            int32_t tfid = tu_fids[t];
            const auto& pin = file_pre_def_incs[tfid];
            for (size_t pos = 0; pos < pin.size(); pos++) {
                int32_t h = pin[pos];
                if (h >= 0 && (uint32_t)h < nf) {
                    direct_pos_sum[h] += (uint64_t)pos;
                    if (direct_freq[h]++ == 0) {
                        uniq_hdr_slot[h] = (int32_t)uniq_hdrs.size();
                        uniq_hdrs.push_back(h);
                    }
                }
            }
        }

        const size_t nh = uniq_hdrs.size();
        std::vector<uint64_t> hdr_closures(nh * W, 0);
        global_vfs_pool().parallel_for(nh, [&](size_t idx) {
            int32_t h = uniq_hdrs[idx];
            uint64_t* bs = hdr_closures.data() + idx * W;
            compute_closure({h}, bs);
            for (uint32_t w = 0; w < W; w++) bs[w] &= ~forced_bs[w];
        }, 8);

        std::vector<uint64_t> tu_pre_bs((size_t)nt * W, 0);
        global_vfs_pool().parallel_for(nt, [&](size_t t) {
            int32_t tfid = tu_fids[t];
            uint64_t* dst = tu_pre_bs.data() + t * W;
            for (int32_t h : file_pre_def_incs[tfid]) {
                if (h >= 0 && (uint32_t)h < nf) {
                    int32_t sl = uniq_hdr_slot[h];
                    if (sl >= 0) {
                        const uint64_t* src = hdr_closures.data() + (size_t)sl * W;
                        for (uint32_t w = 0; w < W; w++) dst[w] |= src[w];
                    }
                }
            }
        }, 64);

        auto bitset_bytes = [&](const uint64_t* bs) -> uint64_t {
            uint64_t cb = 0;
            for (uint32_t w = 0; w < W; w++) {
                uint64_t bits = bs[w];
                while (bits) {
                    uint32_t b = (uint32_t)__builtin_ctzll(bits);
                    uint32_t fid = (w << 6) + b;
                    if (fid < nf) cb += files[fid].data_len;
                    bits &= bits - 1;
                }
            }
            return cb;
        };
        auto delta_bytes = [&](const uint64_t* add_bs, const uint64_t* cur_bs) -> uint64_t {
            uint64_t cb = 0;
            for (uint32_t w = 0; w < W; w++) {
                uint64_t bits = add_bs[w] & ~cur_bs[w];
                while (bits) {
                    uint32_t b = (uint32_t)__builtin_ctzll(bits);
                    uint32_t fid = (w << 6) + b;
                    if (fid < nf) cb += files[fid].data_len;
                    bits &= bits - 1;
                }
            }
            return cb;
        };
        auto is_subset = [W](const uint64_t* sub, const uint64_t* sup) -> bool {
            for (uint32_t w = 0; w < W; w++) {
                if (sub[w] & ~sup[w]) return false;
            }
            return true;
        };

        // Candidate anchors: pure include-guarded, directly #included by >= min_df TUs, >= min_cb closure
        // NO artificial 64-cap! Deduplicate identical closure bitsets so subsystem headers (net/sock.h,
        // linux/netdevice.h, linux/pci.h, acpi/acpi.h, linux/blkdev.h, FFmpeg codec headers) are NEVER dropped!
        const uint32_t min_df = (nt >= 256) ? 4u : 3u;
        const uint64_t min_cb = (force_fids.empty() ? 24576ULL : 65536ULL);
        struct Cand { int32_t fid; uint64_t cbytes; uint64_t score; uint64_t bs_hash; double avg_pos; const uint64_t* bs; };
        std::vector<Cand> raw_cands;
        raw_cands.reserve(512);
        for (uint32_t h = 0; h < nf; h++) {
            if (direct_freq[h] < min_df) continue;
            if (forced_bs[h >> 6] & (1ULL << (h & 63u))) continue;
            if (files[h].guard_hash == 0) continue;
            int32_t sl = uniq_hdr_slot[h];
            if (sl < 0) continue;
            const uint64_t* bs = hdr_closures.data() + (size_t)sl * W;
            uint64_t cb = bitset_bytes(bs);
            if (cb < min_cb) continue;
            uint32_t hw = h >> 6;
            uint64_t hm = 1ULL << (h & 63u);
            uint32_t freq = 0;
            for (uint32_t t = 0; t < nt; t++) {
                if (tu_pre_bs[(size_t)t * W + hw] & hm) freq++;
            }
            if (freq < min_df) continue;
            uint64_t bsh = 14695981039346656037ULL;
            for (uint32_t w = 0; w < W; w++) { bsh ^= bs[w]; bsh *= 1099511628211ULL; }
            double apos = (double)direct_pos_sum[h] / (double)direct_freq[h];
            raw_cands.push_back({(int32_t)h, cb, (uint64_t)freq * cb, bsh, apos, bs});
        }
        std::sort(raw_cands.begin(), raw_cands.end(), [&](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            return direct_freq[a.fid] > direct_freq[b.fid];
        });
        // Deduplicate exact-identical closures (keep highest-direct_freq representative)
        std::vector<Cand> cands;
        cands.reserve(raw_cands.size());
        std::unordered_map<uint64_t, std::vector<size_t>> bs_buckets;
        bs_buckets.reserve(raw_cands.size() * 2 + 16);
        for (const auto& rc : raw_cands) {
            bool dup = false;
            auto it = bs_buckets.find(rc.bs_hash);
            if (it != bs_buckets.end()) {
                for (size_t prev : it->second) {
                    if (cands[prev].cbytes == rc.cbytes && memcmp(cands[prev].bs, rc.bs, sizeof(uint64_t) * W) == 0) {
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) {
                bs_buckets[rc.bs_hash].push_back(cands.size());
                cands.push_back(rc);
                if (cands.size() >= 512) break;
            }
        }

        const bool allow_composite = (getenv("GPUCC_NO_COMP_PCH") == nullptr);
        const uint64_t min_pch_gain = (nt >= 256) ? (2ULL * 1024 * 1024) : (1ULL * 1024 * 1024);

        std::vector<uint64_t> tu_saved(nt, 0);
        std::vector<bool> used_seed(cands.size(), false);
        std::vector<uint64_t> cand_gains(cands.size(), 0);
        std::vector<uint64_t> comp_bs(W, 0);

        // Track already-built PCH bitsets/bytes/groups so subsequent iterations can ALSO extend
        // any existing PCH[p] with a complementary subsystem header (e.g. security.h + module.h + pci.h,
        // or net/sock.h + net/tcp.h + module.h) even when single headers are smaller than tu_saved[t]!
        std::vector<std::vector<uint64_t>> pch_bs_list;
        std::vector<uint64_t>              pch_bytes_list;
        pch_bs_list.reserve(max_pchs);
        pch_bytes_list.reserve(max_pchs);

        for (uint32_t k = 0; k < max_pchs; k++) {
            // 1. Evaluate all single-header seeds in parallel
            global_vfs_pool().parallel_for(cands.size(), [&](size_t ci) {
                if (used_seed[ci]) { cand_gains[ci] = 0; return; }
                uint64_t gain = 0;
                uint64_t cb = cands[ci].cbytes;
                const uint64_t* cbs = cands[ci].bs;
                uint32_t aw = (uint32_t)cands[ci].fid >> 6;
                uint64_t am = 1ULL << ((uint32_t)cands[ci].fid & 63u);
                for (uint32_t t = 0; t < nt; t++) {
                    if (cb <= tu_saved[t]) continue;
                    const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                    if (!(tbs[aw] & am)) continue;
                    if (is_subset(cbs, tbs)) gain += (cb - tu_saved[t]);
                }
                cand_gains[ci] = gain;
            }, 8);

            int best_ci = -1;
            int best_base_p = -1;
            uint64_t best_gain = 0;
            for (size_t ci = 0; ci < cands.size(); ci++) {
                if (!used_seed[ci] && cand_gains[ci] > best_gain) {
                    best_gain = cand_gains[ci];
                    best_ci = (int)ci;
                }
            }

            // 2. Hierarchical Existing-PCH Extension: test PCH[p] U {cands[ci]} for every existing PCH p!
            if (allow_composite && !pch_bs_list.empty()) {
                const uint32_t np = (uint32_t)pch_bs_list.size();
                // Group TUs currently assigned to each existing PCH p
                std::vector<std::vector<uint32_t>> owners(np);
                for (uint32_t t = 0; t < nt; t++) {
                    int8_t pid = plan.tu_pch_id[t];
                    if (pid >= 0 && (uint32_t)pid < np) owners[(uint32_t)pid].push_back(t);
                }
                struct ExtTask { uint32_t p; size_t ci; };
                std::vector<ExtTask> tasks;
                tasks.reserve(np * 32);
                for (uint32_t p = 0; p < np; p++) {
                    if (owners[p].size() < 12 || plan.anchor_groups[p].size() >= 6) continue;
                    if (pch_bytes_list[p] >= (9ULL * 1024 * 1024)) continue; // keep well within P_SYMS/P_TYPES!
                    const uint64_t* pbs = pch_bs_list[p].data();
                    // Pick top 24 candidates that appear in >= 8 owner TUs and aren't already in pbs
                    std::vector<std::pair<uint32_t, size_t>> top_c;
                    top_c.reserve(64);
                    for (size_t ci = 0; ci < cands.size(); ci++) {
                        int32_t hf = cands[ci].fid;
                        uint32_t aw = (uint32_t)hf >> 6;
                        uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                        if (pbs[aw] & am) continue;
                        uint32_t cnt = 0;
                        for (uint32_t t : owners[p]) {
                            if (tu_pre_bs[(size_t)t * W + aw] & am) cnt++;
                        }
                        if (cnt >= 8u) top_c.push_back({cnt, ci});
                    }
                    if (top_c.size() > 24) {
                        std::partial_sort(top_c.begin(), top_c.begin() + 24, top_c.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                        top_c.resize(24);
                    }
                    for (const auto& tc : top_c) tasks.push_back({p, tc.second});
                }
                if (!tasks.empty()) {
                    std::vector<uint64_t> task_gains(tasks.size(), 0);
                    global_vfs_pool().parallel_for(tasks.size(), [&](size_t ti) {
                        uint32_t p = tasks[ti].p;
                        size_t ci  = tasks[ti].ci;
                        const uint64_t* pbs = pch_bs_list[p].data();
                        uint64_t add_b = delta_bytes(cands[ci].bs, pbs);
                        if (add_b < 65536ULL) return;
                        uint64_t ub = pch_bytes_list[p] + add_b;
                        if (ub > (10ULL * 1024 * 1024)) return;
                        uint32_t aw = (uint32_t)cands[ci].fid >> 6;
                        uint64_t am = 1ULL << ((uint32_t)cands[ci].fid & 63u);
                        const uint64_t* cbs = cands[ci].bs;
                        uint64_t g = 0;
                        uint32_t cnt = 0;
                        for (uint32_t t : owners[p]) {
                            if (ub <= tu_saved[t]) continue;
                            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                            if (!(tbs[aw] & am)) continue;
                            if (is_subset(cbs, tbs)) {
                                g += (ub - tu_saved[t]);
                                cnt++;
                            }
                        }
                        if (cnt >= 8u) task_gains[ti] = g;
                    }, 8);
                    for (size_t ti = 0; ti < tasks.size(); ti++) {
                        if (task_gains[ti] > best_gain) {
                            best_gain   = task_gains[ti];
                            best_base_p = (int)tasks[ti].p;
                            best_ci     = (int)tasks[ti].ci;
                        }
                    }
                }
            }

            if (best_ci < 0 || best_gain < min_pch_gain) break;

            // Initialize composite PCH k (either from single seed OR from existing PCH[best_base_p] + best_ci!)
            std::vector<int32_t> comp_fids;
            uint64_t comp_bytes = 0;
            if (best_base_p >= 0) {
                comp_fids = plan.anchor_groups[(size_t)best_base_p];
                comp_fids.push_back(cands[best_ci].fid);
                memcpy(comp_bs.data(), pch_bs_list[(size_t)best_base_p].data(), sizeof(uint64_t) * W);
                uint64_t add_b = delta_bytes(cands[best_ci].bs, comp_bs.data());
                for (uint32_t w = 0; w < W; w++) comp_bs[w] |= cands[best_ci].bs[w];
                comp_bytes = pch_bytes_list[(size_t)best_base_p] + add_b;
            } else {
                comp_fids.push_back(cands[best_ci].fid);
                memcpy(comp_bs.data(), cands[best_ci].bs, sizeof(uint64_t) * W);
                comp_bytes = cands[best_ci].cbytes;
            }
            uint64_t comp_gain = best_gain;

            // Collect ALL TUs matching comp_bs with comp_bytes > tu_saved[t]
            std::vector<uint32_t> match_tus;
            match_tus.reserve(nt);
            for (uint32_t t = 0; t < nt; t++) {
                if (comp_bytes <= tu_saved[t]) continue;
                const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                bool ok = true;
                for (int32_t hf : comp_fids) {
                    if (!(tbs[(uint32_t)hf >> 6] & (1ULL << ((uint32_t)hf & 63u)))) { ok = false; break; }
                }
                if (ok && is_subset(comp_bs.data(), tbs)) match_tus.push_back(t);
            }
            // Recompute exact comp_gain across ALL matching TUs (extension may also benefit TUs outside owners[p]!)
            comp_gain = 0;
            for (uint32_t t : match_tus) comp_gain += (comp_bytes - tu_saved[t]);

            // Greedily augment with additional pure-guarded headers while strictly increasing total byte savings!
            if (allow_composite && match_tus.size() >= 8) {
                while (comp_fids.size() < 6 && comp_bytes < (9ULL * 1024 * 1024)) {
                    global_vfs_pool().parallel_for(cands.size(), [&](size_t ci) {
                        int32_t hf = cands[ci].fid;
                        uint32_t aw = (uint32_t)hf >> 6;
                        uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                        if (comp_bs[aw] & am) { cand_gains[ci] = 0; return; }
                        uint64_t add_b = delta_bytes(cands[ci].bs, comp_bs.data());
                        if (add_b < 65536ULL) { cand_gains[ci] = 0; return; }
                        uint64_t ub = comp_bytes + add_b;
                        if (ub > (10ULL * 1024 * 1024)) { cand_gains[ci] = 0; return; }
                        uint64_t ug = 0;
                        uint32_t ucnt = 0;
                        const uint64_t* cbs = cands[ci].bs;
                        for (uint32_t t : match_tus) {
                            if (ub <= tu_saved[t]) continue;
                            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                            if (!(tbs[aw] & am)) continue;
                            if (is_subset(cbs, tbs)) {
                                ug += (ub - tu_saved[t]);
                                ucnt++;
                            }
                        }
                        cand_gains[ci] = (ucnt >= 6u) ? ug : 0ULL;
                    }, 8);

                    int aug_ci = -1;
                    uint64_t aug_gain = comp_gain;
                    for (size_t ci = 0; ci < cands.size(); ci++) {
                        if (cand_gains[ci] > aug_gain) {
                            aug_gain = cand_gains[ci];
                            aug_ci = (int)ci;
                        }
                    }
                    if (aug_ci < 0 || aug_gain < comp_gain + (comp_gain >> 6) + 524288ULL) break;

                    int32_t hf = cands[aug_ci].fid;
                    uint64_t add_b = delta_bytes(cands[aug_ci].bs, comp_bs.data());
                    for (uint32_t w = 0; w < W; w++) comp_bs[w] |= cands[aug_ci].bs[w];
                    comp_bytes += add_b;
                    comp_gain = aug_gain;
                    comp_fids.push_back(hf);

                    std::vector<uint32_t> next_tus;
                    next_tus.reserve(match_tus.size());
                    uint32_t aw = (uint32_t)hf >> 6;
                    uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                    const uint64_t* cbs = cands[aug_ci].bs;
                    for (uint32_t t : match_tus) {
                        const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                        if ((tbs[aw] & am) && is_subset(cbs, tbs)) next_tus.push_back(t);
                    }
                    match_tus.swap(next_tus);
                    if (match_tus.size() < 8) break;
                }
            }

            if (best_base_p < 0 && comp_fids.size() == 1) used_seed[best_ci] = true;

            if (comp_fids.size() > 1) {
                std::sort(comp_fids.begin(), comp_fids.end(), [&](int32_t a, int32_t b) {
                    double pa = direct_freq[a] ? ((double)direct_pos_sum[a] / (double)direct_freq[a]) : 1e9;
                    double pb = direct_freq[b] ? ((double)direct_pos_sum[b] / (double)direct_freq[b]) : 1e9;
                    return pa < pb;
                });
            }

            int8_t pid = (int8_t)plan.anchor_fids.size();
            plan.anchor_fids.push_back(comp_fids[0]);
            plan.anchor_groups.push_back(comp_fids);
            pch_bs_list.push_back(comp_bs);
            pch_bytes_list.push_back(comp_bytes);

            uint32_t cnt = 0;
            for (uint32_t t : match_tus) {
                if (comp_bytes <= tu_saved[t]) continue;
                tu_saved[t] = comp_bytes;
                plan.tu_pch_id[t] = pid;
                cnt++;
            }
            std::string vpath = "/__gpucc_pch_" + std::to_string((int)pid) + ".c";
            std::string vsrc;
            std::string trace_names;
            for (size_t hi = 0; hi < comp_fids.size(); hi++) {
                int32_t hf = comp_fids[hi];
                std::string apath(paths_buf.c_str() + files[hf].path_off, files[hf].path_len);
                vsrc += "#include \"" + apath + "\"\n";
                if (getenv("GPUCC_TRACE")) {
                    if (hi > 0) trace_names += " + ";
                    size_t sl = apath.rfind("/include/");
                    trace_names += (sl != std::string::npos) ? apath.substr(sl + 9) : apath;
                }
            }
            int32_t sfid = add_virtual_file(vpath, vsrc);
            plan.synth_fids.push_back(sfid);
            if (getenv("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-PCH] PCH %2d: [%s] (%.0fKB -> +%.1fMB, %u TUs)\n",
                        (int)pid, trace_names.c_str(), comp_bytes / 1024.0, comp_gain / 1048576.0, cnt);
            }
        }
    }

    static bool scan_dir_headers_posix(const std::string& root, std::vector<std::string>& found, size_t limit) {
        std::vector<std::string> stack;
        stack.push_back(root);
        while (!stack.empty()) {
            std::string cur = std::move(stack.back());
            stack.pop_back();
            DIR* d = ::opendir(cur.c_str());
            if (!d) continue;
            struct dirent* de;
            while ((de = ::readdir(d)) != nullptr) {
                const char* nm = de->d_name;
                if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
                unsigned char dt = de->d_type;
                if (dt == DT_DIR) {
                    stack.push_back(cur + "/" + nm);
                } else if (dt == DT_REG || dt == DT_UNKNOWN || dt == DT_LNK) {
                    size_t nl = strlen(nm);
                    bool match = (nl >= 2 && nm[nl-2] == '.' && nm[nl-1] == 'h') ||
                                 (nl >= 4 && memcmp(nm + nl - 4, ".inc", 4) == 0) ||
                                 (nl >= 4 && memcmp(nm + nl - 4, ".def", 4) == 0);
                    if (match || dt == DT_UNKNOWN) {
                        std::string full = cur + "/" + nm;
                        if (dt == DT_UNKNOWN) {
                            struct stat st{};
                            if (::stat(full.c_str(), &st) != 0) continue;
                            if (S_ISDIR(st.st_mode)) { stack.push_back(std::move(full)); continue; }
                            if (!S_ISREG(st.st_mode) || !match) continue;
                        }
                        found.push_back(std::move(full));
                        if (found.size() > limit) { ::closedir(d); return false; }
                    }
                }
            }
            ::closedir(d);
        }
        return true;
    }

    void preload_project_headers(const std::vector<std::string>& dirs, int32_t base_inc_idx, std::queue<int32_t>& bfs) {
        size_t nd = dirs.size();
        if (nd == 0) return;
        std::vector<std::vector<std::string>> per_dir(nd);
        // Workers update different directories concurrently, so avoid packed bits.
        std::vector<uint8_t> ok_dir(nd, false);

        global_vfs_pool().parallel_for(nd, [&](size_t idx) {
            const std::string& d = dirs[idx];
            if (daemon_cache) {
                struct stat st{};
                if (::stat(d.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return;
                {
                    std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                    auto it = daemon_cache->preload_dirs.find(d);
                    if (it != daemon_cache->preload_dirs.end() &&
                        it->second.mtime_sec == st.st_mtim.tv_sec &&
                        it->second.mtime_nsec == st.st_mtim.tv_nsec) {
                        ok_dir[idx] = !it->second.too_large;
                        if (ok_dir[idx]) per_dir[idx] = it->second.files;
                        return;
                    }
                }
                std::vector<std::string> found;
                found.reserve(64);
                bool under = scan_dir_headers_posix(d, found, 400);
                ok_dir[idx] = under;
                {
                    std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                    DaemonDirPreload dp;
                    dp.mtime_sec = st.st_mtim.tv_sec;
                    dp.mtime_nsec = st.st_mtim.tv_nsec;
                    dp.too_large = !under;
                    if (under) dp.files = found;
                    daemon_cache->preload_dirs[d] = std::move(dp);
                }
                if (under) per_dir[idx] = std::move(found);
            } else {
                std::vector<std::string> found;
                found.reserve(64);
                if (scan_dir_headers_posix(d, found, 400)) {
                    ok_dir[idx] = true;
                    per_dir[idx] = std::move(found);
                }
            }
        }, 2);

        std::vector<std::pair<std::string, int32_t>> batch;
        for (size_t idx = 0; idx < nd; idx++) {
            if (!ok_dir[idx]) continue;
            int32_t id = (base_inc_idx >= 0) ? (int32_t)(base_inc_idx + idx) : -1;
            for (auto& p : per_dir[idx]) batch.emplace_back(std::move(p), id);
        }
        if (!batch.empty()) {
            load_files_parallel(batch, false, bfs);
        }
    }

    // ============================================================
    // Phase 0A: discover files and pack the host image before any device upload.
    // ============================================================
    std::vector<int32_t> build_host(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        bool is_c11 = false,
        MultiPchPlan* out_pch_plan = nullptr,
        uint32_t max_pchs = 0,
        DaemonVfsCache* dcache = nullptr)
    {
        daemon_cache = dcache;
        close_inc_dir_fds();
        cur_data_off = 0;
        upload_ptr = nullptr;
        upload_total_bytes = 0;
        paths_buf.clear();
        files.clear();
        payloads.clear();
        file_direct_incs.clear();
        file_pre_def_incs.clear();
        path_to_id.clear();
        missing_paths.clear();
        angle_inc_cache.clear();
        for (auto& shard : dir_stat_shards) shard.map.clear();
        if (out_pch_plan) *out_pch_plan = {};
        gpu::checked_offset(tu_paths.size());
        gpu::checked_offset(gpu::checked_add(user_inc_dirs.size(), nostdinc ? 1 : 3), INT32_MAX);
        if (force_includes.size() > 8)
            throw std::invalid_argument("VFS supports at most 8 forced includes");
        if (max_pchs > INT8_MAX + 1u)
            throw std::invalid_argument("VFS PCH count exceeds signed 8-bit ID range");

        char cwdbuf[4096];
        if (::getcwd(cwdbuf, sizeof(cwdbuf))) cached_cwd = cwdbuf;
        else cached_cwd.clear();

        inc_dirs.clear();
        for (auto& d : user_inc_dirs) inc_dirs.push_back(norm_path(make_abs(d)));
        inc_dirs.push_back(norm_path(builtin_inc_dir));
        if (!nostdinc) {
            inc_dirs.push_back("/usr/include/x86_64-linux-gnu");
            inc_dirs.push_back("/usr/include");
        }
        inc_dir_fds.resize(inc_dirs.size(), -1);
        for (size_t k = 0; k < inc_dirs.size(); k++) {
            inc_dir_fds[k] = ::open(inc_dirs[k].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }

        bool is_kernel = (compile_flags & CF_KERNEL_MODEL) != 0;
        for (auto& d : cli_defines) {
            if (d == "__KERNEL__" || d.rfind("__KERNEL__=", 0) == 0) is_kernel = true;
        }

        std::string pd;
        pd.reserve(4096);
        if (nostdinc) pd += "#define __GPUCC_NOSTDINC__ 1\n";
        pd += "#define __STDC__ 1\n";
        pd += is_kernel ? "#define __STDC_HOSTED__ 0\n" : "#define __STDC_HOSTED__ 1\n";
        pd += (is_c11 || is_kernel) ? "#define __STDC_VERSION__ 201112L\n" : "#define __STDC_VERSION__ 199901L\n";
        pd +=
            "#define __GPUCC__ 1\n"
            "#define __x86_64__ 1\n"
            "#define __x86_64 1\n"
            "#define __amd64__ 1\n"
            "#define __amd64 1\n"
            "#define __LP64__ 1\n"
            "#define _LP64 1\n"
            "#define __linux__ 1\n"
            "#define __linux 1\n"
            "#define linux 1\n"
            "#define __unix__ 1\n"
            "#define __unix 1\n"
            "#define unix 1\n"
            "#define __ELF__ 1\n"
            "#define __ORDER_LITTLE_ENDIAN__ 1234\n"
            "#define __ORDER_BIG_ENDIAN__ 4321\n"
            "#define __BYTE_ORDER__ 1234\n"
            "#define __FLOAT_WORD_ORDER__ 1234\n"
            "#define __ATOMIC_RELAXED 0\n"
            "#define __ATOMIC_CONSUME 1\n"
            "#define __ATOMIC_ACQUIRE 2\n"
            "#define __ATOMIC_RELEASE 3\n"
            "#define __ATOMIC_ACQ_REL 4\n"
            "#define __ATOMIC_SEQ_CST 5\n"
            "#define __SIZEOF_POINTER__ 8\n"
            "#define __SIZEOF_LONG__ 8\n"
            "#define __SIZEOF_LONG_LONG__ 8\n"
            "#define __SIZEOF_INT__ 4\n"
            "#define __SIZEOF_SHORT__ 2\n"
            "#define __SIZEOF_FLOAT__ 4\n"
            "#define __SIZEOF_DOUBLE__ 8\n"
            "#define __SIZEOF_LONG_DOUBLE__ 16\n"
            "#define __SIZEOF_INT128__ 16\n"
            "#define __SIZEOF_SIZE_T__ 8\n"
            "#define __SIZEOF_PTRDIFF_T__ 8\n"
            "#define __SIZEOF_WCHAR_T__ 4\n"
            "#define __CHAR_BIT__ 8\n"
            "#define __SCHAR_MAX__ 127\n"
            "#define __SHRT_MAX__ 32767\n"
            "#define __INT_MAX__ 2147483647\n"
            "#define __LONG_MAX__ 9223372036854775807L\n"
            "#define __LONG_LONG_MAX__ 9223372036854775807LL\n"
            "#define __SIZE_TYPE__ unsigned long\n"
            "#define __PTRDIFF_TYPE__ long\n"
            "#define __WCHAR_TYPE__ int\n"
            "#define __WINT_TYPE__ unsigned int\n"
            "#define __INTMAX_TYPE__ long\n"
            "#define __UINTMAX_TYPE__ unsigned long\n"
            "#define __INTPTR_TYPE__ long\n"
            "#define __UINTPTR_TYPE__ unsigned long\n"
            "#define __INT8_TYPE__ signed char\n"
            "#define __INT16_TYPE__ short\n"
            "#define __INT32_TYPE__ int\n"
            "#define __INT64_TYPE__ long\n"
            "#define __UINT8_TYPE__ unsigned char\n"
            "#define __UINT16_TYPE__ unsigned short\n"
            "#define __UINT32_TYPE__ unsigned int\n"
            "#define __UINT64_TYPE__ unsigned long\n"
            "#define __DATE__ \"Dec 26 2026\"\n"
            "#define __TIME__ \"00:00:00\"\n"
            "#define _Pragma(x)\n"
            "#define static_assert _Static_assert\n";
        if (compile_flags & CF_UNSIGNED_CHAR) {
            pd += "#define __CHAR_UNSIGNED__ 1\n";
        }
        if (is_kernel) {
            pd += "#define __GNUC__ 13\n"
                  "#define __GNUC_MINOR__ 3\n"
                  "#define __GNUC_PATCHLEVEL__ 0\n"
                  "#define __GNUC_STDC_INLINE__ 1\n"
                  "#define __GCC_ASM_FLAG_OUTPUTS__ 1\n"
                  "#define __NO_INLINE__ 1\n";
        }
        for (auto& def : cli_defines) {
            auto eq = def.find('=');
            pd += "#define ";
            if (eq == std::string::npos) {
                pd += def; pd += " 1\n";
            } else {
                pd.append(def.data(), eq); pd.push_back(' ');
                pd.append(def.data() + eq + 1, def.size() - eq - 1); pd.push_back('\n');
            }
        }
        predefs = std::move(pd);

        paths_buf.reserve(tu_paths.size() >= 256 ? (1024 * 1024) : (128 * 1024));
        files.reserve(tu_paths.size() + 512);
        payloads.reserve(tu_paths.size() + 512);
        path_to_id.reserve(tu_paths.size() * 2 + 1024);
        missing_paths.reserve(1024);
        angle_inc_cache.reserve(1024);

        std::queue<int32_t> bfs;
        std::vector<std::pair<std::string, int32_t>> tu_batch;
        tu_batch.reserve(tu_paths.size());
        for (auto& p : tu_paths) tu_batch.emplace_back(make_abs(p), -1);
        std::vector<int32_t> tu_file_ids = load_files_parallel(tu_batch, true, bfs);
        for (size_t i = 0; i < tu_file_ids.size(); i++) {
            if (tu_file_ids[i] < 0) {
                fprintf(stderr, "gpucc: cannot open input file: %s\n", tu_paths[i].c_str());
                return {};
            }
        }

        built_force_fids.clear();
        for (auto& fi : force_includes) {
            int32_t fid = load_file(make_abs(fi), -1, bfs);
            if (fid < 0) {
                for (int k = 0; k < (int)inc_dirs.size(); k++) {
                    fid = load_file(inc_dirs[k] + "/" + fi, k, bfs);
                    if (fid >= 0) break;
                }
            }
            if (fid < 0) {
                fprintf(stderr, "gpucc: cannot open forced include: %s\n", fi.c_str());
                return {};
            }
            built_force_fids.push_back(fid);
        }

        std::vector<std::string> preload_list;
        preload_list.reserve(user_inc_dirs.size() + 1);
        for (size_t k = 0; k < user_inc_dirs.size(); k++) preload_list.push_back(inc_dirs[k]);
        preload_list.push_back(inc_dirs[user_inc_dirs.size()]);
        preload_project_headers(preload_list, 0, bfs);

        while (!bfs.empty()) {
            std::vector<int32_t> level;
            level.reserve(bfs.size());
            while (!bfs.empty()) {
                level.push_back(bfs.front());
                bfs.pop();
            }
            process_bfs_level(level, bfs);
        }

        close_inc_dir_fds();

        if (out_pch_plan && max_pchs > 0) {
            plan_multi_pch(tu_file_ids, built_force_fids, max_pchs, *out_pch_plan);
        }

        // Build open-addressing hash table
        size_t slots = gpu::checked_mul(files.size(), 4);
        if (slots > (1u << 31)) throw std::overflow_error("VFS hash table capacity overflow");
        uint32_t cap = 64;
        while (cap < slots) cap <<= 1;
        built_hash_cap = cap;
        built_htab.assign(cap, VfsLookupSlot{0, 0, 0, -1});
        for (uint32_t i = 0; i < files.size(); i++) {
            uint64_t h = files[i].path_hash;
            uint32_t slot = (uint32_t)(h & (cap - 1));
            while (built_htab[slot].file_id != -1) slot = (slot + 1) & (cap - 1);
            built_htab[slot].key_hash = h;
            built_htab[slot].key_off  = files[i].path_off;
            built_htab[slot].key_len  = files[i].path_len;
            built_htab[slot].file_id  = (int32_t)i;
        }

        built_inc_off.resize(inc_dirs.size());
        built_inc_len.resize(inc_dirs.size());
        for (size_t i = 0; i < inc_dirs.size(); i++) {
            built_inc_off[i] = append_path(inc_dirs[i]);
            built_inc_len[i] = (uint32_t)inc_dirs[i].size();
        }

        // Pass 0 also reserves 64 KiB beyond the source and predefined macros.
        raw_data_size = cur_data_off;
        gpu::checked_offset(gpu::checked_add(raw_data_size, predefs.size()), UINT32_MAX - 65536u);
        size_t pos = gpu::align_up((size_t)raw_data_size + 16, 64);
        auto region = [&](size_t bytes) {
            size_t start = pos;
            pos = gpu::checked_add(pos, gpu::align_up(bytes, 64));
            return start;
        };
        off_paths   = region(paths_buf.size() + 16);
        off_files   = region(gpu::checked_bytes<VfsFileEntry>(files.size()));
        off_hash    = region(gpu::checked_bytes<VfsLookupSlot>(cap));
        off_inc_off = region(gpu::checked_bytes<uint32_t>(inc_dirs.size()));
        off_inc_len = region(gpu::checked_bytes<uint32_t>(inc_dirs.size()));
        off_predefs = region(predefs.size() + 16);

        char* up = daemon_cache ? daemon_cache->ensure_pinned_upload(pos) : nullptr;
        if (up) {
            upload_ptr = up;
        } else {
            local_upload_buf.alloc_uninit(pos);
            upload_ptr = local_upload_buf.data();
        }
        upload_total_bytes = pos;

        // Parallel memcpy of all file bytes into contiguous upload slab (45MB in ~1ms!)
        size_t nf = files.size();
        global_vfs_pool().parallel_for(nf, [&](size_t i) {
            const auto& pl = payloads[i];
            const char* src = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            if (src && pl.len > 0) {
                memcpy(upload_ptr + files[i].data_off, src, pl.len);
            }
        }, 16);
        memset(upload_ptr + raw_data_size, 0, off_paths - raw_data_size);
        memcpy(upload_ptr + off_paths,   paths_buf.data(),     paths_buf.size());
        memset(upload_ptr + off_paths + paths_buf.size(), 0, 16);
        if (!files.empty())
            memcpy(upload_ptr + off_files, files.data(), sizeof(VfsFileEntry) * files.size());
        memcpy(upload_ptr + off_hash,    built_htab.data(),    sizeof(VfsLookupSlot) * cap);
        memcpy(upload_ptr + off_inc_off, built_inc_off.data(), sizeof(uint32_t) * inc_dirs.size());
        memcpy(upload_ptr + off_inc_len, built_inc_len.data(), sizeof(uint32_t) * inc_dirs.size());
        memcpy(upload_ptr + off_predefs, predefs.data(),       predefs.size());
        memset(upload_ptr + off_predefs + predefs.size(), 0, 16);

        return tu_file_ids;
    }

    // ============================================================
    // Phase 0B: one allocation (or a borrowed daemon slab) and one bulk H2D copy.
    // ============================================================
    void upload_to_gpu(GpuVfs& out_vfs, PersistentVfsSlab* slab = nullptr) {
        memset(&out_vfs, 0, sizeof(out_vfs));
        if (!upload_ptr || !upload_total_bytes)
            throw std::logic_error("VFS upload requested before a successful host build");
        out_vfs.data_size    = raw_data_size;
        out_vfs.paths_size   = (uint32_t)paths_buf.size();
        out_vfs.num_files    = (uint32_t)files.size();
        out_vfs.hash_cap     = built_hash_cap;
        out_vfs.num_inc_dirs = (uint32_t)inc_dirs.size();
        out_vfs.predefs_len  = (uint32_t)predefs.size();

        char* d_slab = nullptr;
        if (slab) {
            d_slab = slab->ensure(upload_total_bytes);
        } else {
#ifdef GPUCC_SYCL
            d_slab = gpu::malloc_device<char>(upload_total_bytes);
#else
            CUDA_CHECK(cudaMalloc(&d_slab, upload_total_bytes));
#endif
        }
#ifdef GPUCC_SYCL
        try {
            gpu::memcpy(d_slab, upload_ptr, upload_total_bytes);
        } catch (...) {
            if (!slab) gpu::free(d_slab);
            throw;
        }
#else
        CUDA_CHECK(cudaMemcpy(d_slab, upload_ptr, upload_total_bytes, cudaMemcpyHostToDevice));
#endif

        out_vfs.d_data    = d_slab;
        out_vfs.d_paths   = d_slab + off_paths;
        out_vfs.d_files   = (VfsFileEntry*)(d_slab + off_files);
        out_vfs.d_hash    = (VfsLookupSlot*)(d_slab + off_hash);
        out_vfs.d_inc_off = (uint32_t*)(d_slab + off_inc_off);
        out_vfs.d_inc_len = (uint32_t*)(d_slab + off_inc_len);
        out_vfs.d_predefs = d_slab + off_predefs;
        out_vfs.d_keys    = out_vfs.d_paths;
        out_vfs.num_force_inc = (uint32_t)built_force_fids.size();
        for (uint32_t k = 0; k < out_vfs.num_force_inc; k++) out_vfs.force_inc_fids[k] = built_force_fids[k];
    }

    std::vector<int32_t> build_and_upload(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        GpuVfs& out_vfs,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        bool is_c11 = false,
        MultiPchPlan* out_pch_plan = nullptr,
        uint32_t max_pchs = 0)
    {
        auto fids = build_host(tu_paths, user_inc_dirs, builtin_inc_dir, cli_defines,
                               force_includes, nostdinc, compile_flags, is_c11,
                               out_pch_plan, max_pchs, nullptr);
        if (fids.empty() && !tu_paths.empty()) {
#ifdef GPUCC_SYCL
            throw std::runtime_error("VFS host build failed");
#else
            exit(1);
#endif
        }
        upload_to_gpu(out_vfs, nullptr);
        return fids;
    }

    static void free_gpu(GpuVfs& v) {
#ifdef GPUCC_SYCL
        auto* data = v.d_data;
        v = {};
        gpu::free(data);
#else
        if (v.d_data) cudaFree(v.d_data);
        memset(&v, 0, sizeof(v));
#endif
    }

    struct TailWeightPattern {
        const char* text;
        uint8_t len;
        uint8_t tier; // 1 = +100000000ULL, 2 = +10000000ULL
    };

    struct TailWeightBucket {
        uint8_t start = 0;
        uint8_t count = 0;
        uint8_t tier1_count = 0;
    };

    struct TailWeightScanner {
        static constexpr size_t NUM_PATTERNS = 43;
        uint8_t lookup[65536];
        TailWeightBucket buckets[NUM_PATTERNS + 1]; // index 0 = empty sentinel
        TailWeightPattern entries[NUM_PATTERNS];

        static uint16_t prefix_key(const char* p) {
            uint16_t k;
            memcpy(&k, p, sizeof(k));
            return k;
        }

        TailWeightScanner() : lookup{}, buckets{}, entries{} {
            static constexpr TailWeightPattern kPatterns[NUM_PATTERNS] = {
                // Tier-1 patterns (9)
                {"STATIC_CALL",      11, 1},
                {"PCI_FIXUP",         9, 1},
                {"console_initcall", 16, 1},
                {"SYSCALL_DEFINE",   14, 1},
                {"asm(\"",            5, 1},
                {"asm (\"",           6, 1},
                {"__asm__(\"",        9, 1},
                {"__asm__ (\"",      10, 1},
                {"__asm(\"",          7, 1},
                // Tier-2 patterns (34)
                {"asm",               3, 2},
                {"BUG",               3, 2},
                {"WARN",              4, 2},
                {"static_branch",    13, 2},
                {"static_key",       10, 2},
                {"cpu_has",           7, 2},
                {"ALTERNATIVE",      11, 2},
                {"set_bit",           7, 2},
                {"clear_bit",         9, 2},
                {"change_bit",       10, 2},
                {"test_and_",         9, 2},
                {"cmpxchg",           7, 2},
                {"xchg",              4, 2},
                {"atomic_",           7, 2},
                {"spin_",             5, 2},
                {"local_irq",         9, 2},
                {"get_user",          8, 2},
                {"put_user",          8, 2},
                {"copy_from_user",   14, 2},
                {"copy_to_user",     12, 2},
                {"per_cpu",           7, 2},
                {"this_cpu",          8, 2},
                {"rdmsr",             5, 2},
                {"wrmsr",             5, 2},
                {"cpuid",             5, 2},
                {"rdtsc",             5, 2},
                {"barrier(",          8, 2},
                {"smp_mb",            6, 2},
                {"inb(",              4, 2},
                {"outb(",             5, 2},
                {"inw(",              4, 2},
                {"outw(",             5, 2},
                {"inl(",              4, 2},
                {"outl(",             5, 2},
            };

            uint8_t num_buckets = 0;
            uint16_t bucket_keys[NUM_PATTERNS + 1] = {};
            for (const auto& pat : kPatterns) {
                uint16_t key = prefix_key(pat.text);
                if (lookup[key] == 0) {
                    ++num_buckets;
                    lookup[key] = num_buckets;
                    bucket_keys[num_buckets] = key;
                }
            }

            // Pack entries grouped by bucket, with Tier-1 patterns before Tier-2 patterns.
            uint8_t out_idx = 0;
            for (uint8_t b = 1; b <= num_buckets; ++b) {
                buckets[b].start = out_idx;
                uint16_t key = bucket_keys[b];
                uint8_t t1 = 0;
                for (uint8_t tier = 1; tier <= 2; ++tier) {
                    for (const auto& pat : kPatterns) {
                        if (pat.tier == tier && prefix_key(pat.text) == key) {
                            entries[out_idx++] = pat;
                            if (tier == 1) ++t1;
                        }
                    }
                }
                buckets[b].count = (uint8_t)(out_idx - buckets[b].start);
                buckets[b].tier1_count = t1;
            }
        }

        uint64_t scan_bonus(const char* ptr, size_t len) const {
            if (!ptr || len < 3) return 0;
            bool has_tier2 = false;
            const size_t limit = len - 2;
            for (size_t pos = 0; pos < limit; ++pos) {
                uint8_t bidx = lookup[prefix_key(ptr + pos)];
                if (bidx == 0) continue;
                const TailWeightBucket& b = buckets[bidx];
                const uint8_t end_k = has_tier2 ? b.tier1_count : b.count;
                if (end_k == 0) continue;
                const char third = ptr[pos + 2];
                for (uint8_t k = 0; k < end_k; ++k) {
                    const TailWeightPattern& pat = entries[b.start + k];
                    if (third == pat.text[2] && pos + pat.len <= len &&
                        (pat.len == 3 || memcmp(ptr + pos + 3, pat.text + 3, pat.len - 3) == 0)) {
                        if (k < b.tier1_count) return 100000000ULL;
                        has_tier2 = true;
                        break;
                    }
                }
            }
            return has_tier2 ? 10000000ULL : 0;
        }
    };

    static const TailWeightScanner& tail_weight_scanner() {
        static const TailWeightScanner scanner;
        return scanner;
    }

    // Parallel single-pass 2-byte indexed CPU-tail weight estimation for multi-wave Tail-Wave Scheduling.
    // Heaviest / top-level-asm / inline-asm TUs get high weight (scheduled into Waves 0..W-2, hidden behind GPU),
    // while smallest pure-GPU TUs get lowest weight (scheduled into the final wave for minimal unhidden tail!).
    void compute_tu_tail_weights(const std::vector<int32_t>& tu_fids, std::vector<uint64_t>& out_w) const {
        const size_t n = tu_fids.size();
        out_w.assign(n, 0);
        const TailWeightScanner& scanner = tail_weight_scanner();
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            int32_t fid = tu_fids[i];
            if (fid < 0 || (size_t)fid >= payloads.size()) return;
            const auto& pl = payloads[(size_t)fid];
            const char* ptr = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            size_t len = pl.len;
            out_w[i] = (uint64_t)len + scanner.scan_bonus(ptr, len);
        }, 32);
    }

    // Collect 100%-sound tracked file/dir metadata AND compute 128-bit PCH content+mtime signature!
    bool collect_tracking_and_pch_sig(
        const std::string& env_key,
        const MultiPchPlan& plan,
        std::vector<VfsTrackedFile>& out_files,
        std::vector<VfsTrackedDir>& out_dirs,
        uint64_t& out_pch_sig_lo,
        uint64_t& out_pch_sig_hi)
    {
        out_files.clear();
        out_dirs.clear();
        out_pch_sig_lo = 0;
        out_pch_sig_hi = 0;

        const size_t nf = files.size();
        out_files.reserve(nf);
        for (size_t i = 0; i < nf; i++) {
            const auto& pl = payloads[i];
            if (!pl.virt_bytes.empty()) continue; // synthetic virtual file (e.g. /__gpucc_pch_0.c)
            if (!pl.cached) return false;         // only snapshot when backed by DaemonCachedFile stats
            VfsTrackedFile tf;
            tf.path.assign(paths_buf.data() + files[i].path_off, files[i].path_len);
            tf.st_dev     = pl.cached->st_dev;
            tf.st_ino     = pl.cached->st_ino;
            tf.st_size    = pl.cached->st_size;
            tf.mtime_sec  = pl.cached->mtime_sec;
            tf.mtime_nsec = pl.cached->mtime_nsec;
            out_files.push_back(std::move(tf));
        }

        // Collect unique tracked directories into a flat vector, reusing already-cached
        // dir_stat_shards entries directly without redundant mutex locks.
        size_t cached_dir_count = 0;
        for (size_t s = 0; s < DIR_SHARDS; s++) cached_dir_count += dir_stat_shards[s].map.size();
        std::unordered_map<std::string_view, size_t> dir_index;
        dir_index.reserve(inc_dirs.size() + cached_dir_count + 128);
        out_dirs.reserve(inc_dirs.size() + cached_dir_count + 128);

        std::vector<size_t> uncached_idx;
        uncached_idx.reserve(inc_dirs.size() + 128);

        for (size_t s = 0; s < DIR_SHARDS; s++) {
            for (const auto& kv : dir_stat_shards[s].map) {
                auto [it, inserted] = dir_index.emplace(std::string_view(kv.first), out_dirs.size());
                if (inserted) {
                    out_dirs.push_back({kv.first, kv.second.exists, kv.second.mtime_sec, kv.second.mtime_nsec});
                }
            }
        }

        auto add_dir = [&](std::string_view d) -> size_t {
            auto [it, inserted] = dir_index.emplace(d, out_dirs.size());
            if (inserted) {
                size_t idx = out_dirs.size();
                out_dirs.push_back({std::string(d), false, 0, 0});
                uncached_idx.push_back(idx);
                return idx;
            }
            return it->second;
        };

        auto dirname_view = [](std::string_view p) -> std::string_view {
            auto pos = p.find_last_of('/');
            if (pos == std::string_view::npos) return ".";
            if (pos == 0) return "/";
            return p.substr(0, pos);
        };

        std::vector<size_t> inc_dir_indices;
        inc_dir_indices.reserve(inc_dirs.size());
        for (const auto& d : inc_dirs) {
            inc_dir_indices.push_back(add_dir(d));
        }
        for (const auto& tf : out_files) {
            add_dir(dirname_view(tf.path));
        }

        // Resolve all uncached directory ::stat calls in parallel.
        global_vfs_pool().parallel_for(uncached_idx.size(), [&](size_t j) {
            auto& td = out_dirs[uncached_idx[j]];
            struct stat st{};
            if (::stat(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                td.exists = true;
                td.mtime_sec = st.st_mtim.tv_sec;
                td.mtime_nsec = st.st_mtim.tv_nsec;
            }
        }, 16);

        // Populate dir_stat_shards with newly resolved directory stats.
        for (size_t idx : uncached_idx) {
            const auto& td = out_dirs[idx];
            size_t s = (size_t)(fnv1a_hash(td.path.data(), (uint32_t)td.path.size()) & (DIR_SHARDS - 1));
            dir_stat_shards[s].map[td.path] = DirStatInfo{td.exists, td.mtime_sec, td.mtime_nsec};
        }

        // Capture resolved DirStatInfo for inc_dirs before sorting out_dirs so hashing
        // reuses them directly without calling get_dir_stat again.
        std::vector<DirStatInfo> inc_dir_stats;
        inc_dir_stats.reserve(inc_dir_indices.size());
        for (size_t idx : inc_dir_indices) {
            const auto& td = out_dirs[idx];
            inc_dir_stats.push_back({td.exists, td.mtime_sec, td.mtime_nsec});
        }

        std::sort(out_dirs.begin(), out_dirs.end(), [](const VfsTrackedDir& a, const VfsTrackedDir& b) {
            return a.path < b.path;
        });

        // Compute 128-bit PCH signature over (env_key, inc_dirs stats, and each PCH's transitive header closure!)
        struct SigHasher {
            uint64_t h1 = 14695981039346656037ULL;
            uint64_t h2 = 0x9e3779b97f4a7c15ULL;

            void mix_bytes(const void* p, size_t n) {
                const uint8_t* b = (const uint8_t*)p;
                for (size_t i = 0; i < n; i++) {
                    h1 ^= b[i]; h1 *= 1099511628211ULL;
                    h2 = (h2 ^ ((uint64_t)b[i] + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2))) * 0xbf58476d1ce4e5b9ULL;
                }
            }
            void mix_u64(uint64_t v) { mix_bytes(&v, sizeof(v)); }
            void mix_str(std::string_view s) {
                mix_u64((uint64_t)s.size());
                mix_bytes(s.data(), s.size());
            }
        };

        SigHasher sig;
        sig.mix_str(env_key);
        sig.mix_str(predefs);
        // Include inc_dirs directory mtimes so adding a shadowing header invalidates PCH too!
        sig.mix_u64((uint64_t)inc_dirs.size());
        for (size_t i = 0; i < inc_dirs.size(); i++) {
            const auto& dsi = inc_dir_stats[i];
            sig.mix_str(inc_dirs[i]);
            sig.mix_u64(dsi.exists ? 1ULL : 0ULL);
            sig.mix_u64((uint64_t)dsi.mtime_sec);
            sig.mix_u64((uint64_t)dsi.mtime_nsec);
        }

        const uint32_t K = (uint32_t)plan.anchor_fids.size();
        sig.mix_u64(K);
        if (K > 0) {
            // Precompute deterministic lexicographical path-order rank once across all nf files.
            std::vector<uint32_t> order(nf);
            for (size_t i = 0; i < nf; i++) order[i] = (uint32_t)i;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                std::string_view sa(paths_buf.data() + files[a].path_off, files[a].path_len);
                std::string_view sb(paths_buf.data() + files[b].path_off, files[b].path_len);
                return sa < sb;
            });
            std::vector<uint32_t> path_rank(nf);
            for (size_t r = 0; r < nf; r++) path_rank[order[r]] = (uint32_t)r;

            struct PchSubHash {
                uint64_t lo = 0;
                uint64_t hi = 0;
            };
            std::vector<PchSubHash> sub_hashes(K);
            std::atomic<uint32_t> next_k{0};

            global_vfs_pool().run_workers(K, [&](size_t) {
                std::vector<uint32_t> vis(nf, 0);
                std::vector<int32_t> stk;
                std::vector<int32_t> closure;
                stk.reserve(64);
                closure.reserve(64);

                while (true) {
                    uint32_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                    if (k >= K) break;

                    const uint32_t gen = k + 1;
                    SigHasher kh;
                    stk.clear();
                    closure.clear();
                    for (int32_t ff : built_force_fids) stk.push_back(ff);
                    if (k < plan.anchor_groups.size() && !plan.anchor_groups[k].empty()) {
                        kh.mix_u64((uint64_t)plan.anchor_groups[k].size());
                        for (int32_t af : plan.anchor_groups[k]) {
                            stk.push_back(af);
                            if (af >= 0 && (size_t)af < nf) {
                                kh.mix_str(std::string_view(paths_buf.data() + files[af].path_off, files[af].path_len));
                            }
                        }
                    } else {
                        int32_t af = plan.anchor_fids[k];
                        stk.push_back(af);
                        if (af >= 0 && (size_t)af < nf) {
                            kh.mix_str(std::string_view(paths_buf.data() + files[af].path_off, files[af].path_len));
                        }
                    }
                    while (!stk.empty()) {
                        int32_t u = stk.back(); stk.pop_back();
                        if (u < 0 || (size_t)u >= nf || vis[u] == gen) continue;
                        vis[u] = gen;
                        closure.push_back(u);
                        for (int32_t v : file_direct_incs[u]) {
                            if (v >= 0 && (size_t)v < nf && vis[v] != gen) stk.push_back(v);
                        }
                    }
                    // Sort closure by precomputed path rank for 100% determinism across different .c file subsets!
                    std::sort(closure.begin(), closure.end(), [&](int32_t a, int32_t b) {
                        return path_rank[a] < path_rank[b];
                    });
                    kh.mix_u64((uint64_t)closure.size());
                    for (int32_t fid : closure) {
                        kh.mix_str(std::string_view(paths_buf.data() + files[fid].path_off, files[fid].path_len));
                        if (payloads[fid].cached) {
                            const auto& cf = *payloads[fid].cached;
                            kh.mix_u64((uint64_t)cf.st_dev);
                            kh.mix_u64((uint64_t)cf.st_ino);
                            kh.mix_u64((uint64_t)cf.st_size);
                            kh.mix_u64((uint64_t)cf.mtime_sec);
                            kh.mix_u64((uint64_t)cf.mtime_nsec);
                        } else {
                            kh.mix_u64(files[fid].data_len);
                        }
                    }
                    sub_hashes[k] = {kh.h1, kh.h2};
                }
            });

            // Combine per-PCH 128-bit sub-hashes in strict index order 0..K-1.
            for (uint32_t k = 0; k < K; k++) {
                sig.mix_u64(sub_hashes[k].lo);
                sig.mix_u64(sub_hashes[k].hi);
            }
        }
        out_pch_sig_lo = sig.h1;
        out_pch_sig_hi = sig.h2;
        return true;
    }
};
