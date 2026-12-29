#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gpu {

static_assert(sizeof(size_t) == 8, "gpucc requires 64-bit host sizes");

inline size_t checked_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::overflow_error("GPU size addition overflow");
    return a + b;
}

inline size_t checked_mul(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) throw std::overflow_error("GPU size multiplication overflow");
    return a * b;
}

template <typename T>
inline size_t checked_bytes(size_t count) {
    return checked_mul(count, sizeof(T));
}

inline size_t align_up(size_t n, size_t alignment) {
    if (!alignment || (alignment & (alignment - 1)))
        throw std::invalid_argument("GPU alignment must be a nonzero power of two");
    return checked_add(n, alignment - 1) & ~(alignment - 1);
}

// Use the payload limit of the destination field when high bits encode tags.
inline uint32_t checked_offset(size_t n, uint32_t limit = UINT32_MAX) {
    if (n > limit) throw std::overflow_error("GPU offset exceeds " + std::to_string(limit));
    return static_cast<uint32_t>(n);
}

struct MemoryError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace gpu
