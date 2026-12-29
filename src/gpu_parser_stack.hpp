#pragma once

#include <cstdint>
#include <new>
#include <type_traits>

namespace gpu {

// One stack per active parser. Only the byte arena is in device USM. Keep the
// cursor private to the work-item and share it between nested parser groups.
// A failed push leaves all caller frames intact. The kernel must reject that
// job and report the failure with its stage, TU and function before publishing.
class ParserStack {
public:
    static constexpr uint32_t alignment = 16;
    enum class Error : uint8_t { none, bad_storage, overflow, invalid_state };

    // A trailing header lets the dispatcher locate a variable-size frame
    // without reserving the largest frame at every level.
    struct Header {
        uint16_t routine;
        uint16_t pc;
        uint32_t span;
    };

    ParserStack(unsigned char* storage, uint32_t capacity)
        : data_(storage), capacity_(capacity) {
        if ((!storage && capacity) || reinterpret_cast<uintptr_t>(storage) % alignment)
            error_ = Error::bad_storage;
    }

    template <class T>
    static constexpr uint32_t bytes() {
        static_assert(alignof(T) <= alignment);
        static_assert(std::is_trivially_destructible_v<T>);
        static_assert(sizeof(T) <= UINT32_MAX - sizeof(Header) - (alignment - 1));
        return (sizeof(T) + sizeof(Header) + alignment - 1) & ~(alignment - 1);
    }

    template <class T>
    T* push(uint16_t routine) {
        constexpr auto span = bytes<T>();
        if (error_ != Error::none) return nullptr;
        if (span > capacity_ - used_) {
            error_ = Error::overflow;
            failed_routine_ = routine;
            return nullptr;
        }
        auto* frame = new (data_ + used_) T;
        used_ += span;
        new (data_ + used_ - sizeof(Header)) Header{routine, 0, span};
        if (used_ > peak_) peak_ = used_;
        return frame;
    }

    // The dispatcher calls top/frame/pop only on its own nonempty stack.
    // The header's routine selects the exact type used in push<T>.
    Header& top() {
        return *std::launder(reinterpret_cast<Header*>(data_ + used_ - sizeof(Header)));
    }

    template <class T>
    T& frame() {
        return *std::launder(reinterpret_cast<T*>(data_ + used_ - bytes<T>()));
    }

    void pop() { used_ -= top().span; }

    // Only pass marks returned by used() at the start of a nested dispatch.
    // Discarding frames must never clear the first error or the high-water mark.
    void unwind(uint32_t mark) {
        if (mark <= used_) used_ = mark;
        else invalid_state();
    }

    void invalid_state() {
        if (error_ == Error::none) error_ = Error::invalid_state;
    }

    uint32_t used() const { return used_; }
    uint32_t peak() const { return peak_; }
    Error error() const { return error_; }
    uint16_t failed_routine() const { return failed_routine_; }

private:
    unsigned char* data_;
    uint32_t capacity_;
    uint32_t used_ = 0;
    uint32_t peak_ = 0;
    uint16_t failed_routine_ = 0;
    Error error_ = Error::none;
};

// ConstEval has reference members. Construct it in its parent's frame at the
// original declaration site, once the referenced cursor is live.
template <class T>
struct ParserSlot {
    static_assert(std::is_trivially_destructible_v<T>);
    alignas(T) unsigned char data[sizeof(T)];
    T& get() { return *std::launder(reinterpret_cast<T*>(data)); }
};

} // namespace gpu
