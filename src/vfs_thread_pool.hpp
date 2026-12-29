#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// ============================================================
// Lightweight Reusable Host Thread Pool (zero per-level spawn overhead!)
// ============================================================
struct VfsThreadPool {
    std::vector<std::thread> workers;
    std::mutex call_mtx;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(size_t)> cur_fn;
    std::atomic<size_t> next_idx{0};
    size_t total_items = 0;
    size_t gen = 0;
    size_t active_workers = 0;
    std::exception_ptr error;
    bool stop = false;

    static unsigned default_threads() {
        unsigned n = std::thread::hardware_concurrency();
        if (n > 16) n = 16;
        if (n < 2) n = 2;
        return n;
    }

    explicit VfsThreadPool(unsigned nthr = default_threads()) {
        workers.reserve(nthr);
        for (unsigned t = 0; t < nthr; t++) {
            workers.emplace_back([this]() {
                size_t my_gen = 0;
                while (true) {
                    std::function<void(size_t)> fn;
                    size_t n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = cur_fn;
                        n = total_items;
                    }
                    while (true) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) break;
                        try {
                            fn(i);
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(mtx);
                            if (!error) error = std::current_exception();
                            break;
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~VfsThreadPool() {
        {
            std::lock_guard<std::mutex> call_lk(call_mtx);
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    size_t num_workers() const { return workers.size(); }

    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn, size_t min_par = 8) {
        if (n == 0) return;
        if (n < min_par || workers.size() <= 1) {
            for (size_t i = 0; i < n; i++) fn(i);
            return;
        }
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> call_lk(call_mtx);
            {
                std::lock_guard<std::mutex> lk(mtx);
                cur_fn = fn;
                error = nullptr;
                total_items = n;
                next_idx.store(0, std::memory_order_relaxed);
                active_workers = workers.size();
                gen++;
            }
            cv_work.notify_all();
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
            cur_fn = nullptr;
            err = error;
            error = nullptr;
        }
        if (err) std::rethrow_exception(err);
    }

    template <typename Fn>
    void run_workers(size_t nworkers, Fn&& fn) {
        if (nworkers == 0) return;
        size_t limit = workers.empty() ? 1 : workers.size();
        if (nworkers > limit) nworkers = limit;
        parallel_for(nworkers, std::forward<Fn>(fn), 2);
    }
};

inline VfsThreadPool& global_vfs_pool() {
    static VfsThreadPool* pool = new VfsThreadPool();
    return *pool;
}
