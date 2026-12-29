#pragma once

// The OpenMP device-only TU has no SYCL runtime. Use global-address-space
// atomics for the same device USM tables used by the SYCL workers.
namespace gpu {

enum class memory_order { relaxed = __ATOMIC_RELAXED, acquire = __ATOMIC_ACQUIRE,
                          acq_rel = __ATOMIC_ACQ_REL };

template<class T> using Global = T __attribute__((address_space(1)));

template<class T> struct XeAtomic {
    Global<T>* ptr;
    T load(memory_order order = memory_order::relaxed) const {
        return __atomic_load_n(ptr, int(order));
    }
    void store(T value) const { __atomic_store_n(ptr, value, __ATOMIC_RELAXED); }
    bool compare_exchange_strong(T& expected, T value,
                                 memory_order success = memory_order::relaxed,
                                 memory_order failure = memory_order::relaxed) const {
        return __atomic_compare_exchange_n(ptr, &expected, value, false, int(success), int(failure));
    }
    T fetch_add(T x) const { return __atomic_fetch_add(ptr, x, __ATOMIC_RELAXED); }
    T fetch_or(T x) const { return __atomic_fetch_or(ptr, x, __ATOMIC_RELAXED); }
    T fetch_max(T x) const { return __atomic_fetch_max(ptr, x, __ATOMIC_RELAXED); }
};

template<class T> inline XeAtomic<T> device_atomic(T& v) { return {(Global<T>*)&v}; }
template<class T> inline T load_acquire(const T& v) {
    return __atomic_load_n((Global<const T>*)&v, __ATOMIC_ACQUIRE);
}
template<class T> inline int leading_zeros(T x) {
    return sizeof(T) == 8 ? __builtin_clzll(x) : __builtin_clz(x);
}
template<class T> inline int first_set(T x) {
    return sizeof(T) == 8 ? __builtin_ffsll(x) : __builtin_ffs(x);
}
template<class T> inline int popcount(T x) {
    return sizeof(T) == 8 ? __builtin_popcountll(x) : __builtin_popcount(x);
}

// A limit hit discards the speculative result and retries with the USM stack.
struct NativeStack {
    unsigned scratch = 0, private_bytes = 0;
    bool exhausted = false;
#ifndef GPUCC_ARCH_D_ONLY
    uint32_t* plans = nullptr;
    uint32_t tu = 0;
#endif

    bool failed() const { return exhausted || scratch || private_bytes; }
};

struct NativeFrame {
    NativeStack& stack;
    const unsigned scratch, private_bytes;
    NativeFrame(NativeStack& s, unsigned a, unsigned b) : stack(s), scratch(a), private_bytes(b) {
        stack.scratch += scratch;
        stack.private_bytes += private_bytes;
    }
    ~NativeFrame() {
        stack.scratch -= scratch;
        stack.private_bytes -= private_bytes;
    }
    bool ok(unsigned scratch_limit, unsigned private_limit) const {
        if (stack.scratch > scratch_limit || stack.private_bytes > private_limit)
            stack.exhausted = true;
        return !stack.exhausted;
    }
};
} // namespace gpu
