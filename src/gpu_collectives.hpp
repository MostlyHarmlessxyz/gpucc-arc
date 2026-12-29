#pragma once

#include "gpu_runtime.hpp"
#include <sycl/ext/oneapi/sub_group_mask.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace gpu {

// Every lane must participate, including lanes outside the logical input.
// Mask operations require subgroups no wider than 32 on the A750.
inline uint32_t ballot(sycl::sub_group sg, bool predicate) {
    uint32_t mask;
    sycl::ext::oneapi::group_ballot(sg, predicate).extract_bits(mask);
    return mask;
}

inline uint32_t match_any(sycl::sub_group sg, uint32_t key) {
    uint32_t mask = 0;
    for (uint32_t i = 0; i < sg.get_local_linear_range(); ++i) {
        uint32_t other = sycl::group_broadcast(sg, key, i);
        if (other == key) mask |= 1u << i;
    }
    return mask;
}

// Keep the caller's own value at the edges, including in short subgroups.
template <typename T>
inline T shuffle(sycl::sub_group sg, T value, uint32_t source) {
    if (source >= sg.get_local_linear_range()) source = sg.get_local_linear_id();
    return sycl::select_from_group(sg, value, sycl::id<1>(source));
}

template <typename T>
inline T shuffle_up(sycl::sub_group sg, T value, uint32_t delta) {
    return shuffle(sg, value, sg.get_local_linear_id() - delta);
}

template <typename T>
inline T shuffle_down(sycl::sub_group sg, T value, uint32_t delta) {
    uint32_t lane = sg.get_local_linear_id();
    return shuffle(sg, value, delta < sg.get_local_linear_range() ? lane + delta : lane);
}

template <typename T>
inline T shuffle_xor(sycl::sub_group sg, T value, uint32_t mask) {
    return shuffle(sg, value, sg.get_local_linear_id() ^ mask);
}

inline void barrier(sycl::sub_group sg) {
    sycl::group_barrier(sg);
}

inline void barrier(sycl::nd_item<1> item) {
    sycl::group_barrier(item.get_group());
}

inline bool barrier_any(sycl::nd_item<1> item, bool predicate) {
    barrier(item);
    return sycl::any_of_group(item.get_group(), predicate);
}

// Counters use relaxed ordering. Publish associated data with release/acquire.
template <typename T>
inline auto device_atomic(T& word) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(word);
}

template <typename T>
inline auto local_atomic(T& word) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>(word);
}

template <typename T>
inline T load_acquire(const T& word) {
    // SYCL atomic_ref requires mutable storage even for a read-only consumer.
    return device_atomic(const_cast<T&>(word)).load(sycl::memory_order::acquire);
}

template <typename T>
inline void store_release(T& word, T value) {
    device_atomic(word).store(value, sycl::memory_order::release);
}

template <typename T>
inline int popcount(T bits) {
    return static_cast<int>(sycl::popcount(bits));
}

template <typename T>
inline int leading_zeros(T bits) {
    return static_cast<int>(sycl::clz(bits));
}

// One-based index of the lowest set bit, or zero for an empty mask.
template <typename T>
inline int first_set(T bits) {
    return bits ? static_cast<int>(sycl::ctz(bits)) + 1 : 0;
}

inline uint32_t funnel_shift_right(uint32_t lo, uint32_t hi, uint32_t shift) {
    shift &= 31u;
    return shift ? (lo >> shift) | (hi << (32u - shift)) : lo;
}

// A single accessor backs all arrays, including explicitly vector-aligned
// hash tables. Account for padding and any separately allocated scratch.
struct alignas(16) SlmWord {
    std::byte data[16];
};
using SlmStorage = sycl::local_accessor<SlmWord, 1>;

template <typename T>
struct SlmSlot {
    size_t offset;

    T* get(const SlmStorage& storage) const {
        auto base = storage.get_multi_ptr<sycl::access::decorated::no>().get();
        return reinterpret_cast<T*>(reinterpret_cast<std::byte*>(base) + offset);
    }
};

class SlmLayout {
    size_t available_;
    size_t used_ = 0;

public:
    explicit SlmLayout(size_t limit, size_t scratch_bytes = 0) {
        if (scratch_bytes > limit) throw std::length_error("SLM scratch exceeds device limit");
        available_ = limit - scratch_bytes;
    }

    template <typename T>
    SlmSlot<T> add(size_t count, size_t alignment = alignof(T)) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (alignment < alignof(T) || alignment > alignof(SlmWord))
            throw std::invalid_argument("unsupported SLM alignment");
        size_t offset = align_up(used_, alignment);
        size_t end = checked_add(offset, checked_bytes<T>(count));
        if (align_up(end, sizeof(SlmWord)) > available_)
            throw std::length_error("work-group SLM exceeds device limit");
        used_ = end;
        return {offset};
    }

    size_t bytes() const { return align_up(used_, sizeof(SlmWord)); }

    SlmStorage allocate(sycl::handler& cgh) const {
        return SlmStorage(sycl::range<1>(bytes() / sizeof(SlmWord)), cgh);
    }
};

} // namespace gpu
