#include "../src/gpu_parser_stack.hpp"
#include "../src/gpu_runtime.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>

using Stack = gpu::ParserStack;

struct Cursor {
    uint32_t& position;
};

struct alignas(16) Pending {
    uint32_t value;
    gpu::ParserSlot<Cursor> cursor;
};

struct Leaf {
    uint32_t value;
};

constexpr uint32_t pending_bytes = Stack::bytes<Pending>();
constexpr uint32_t leaf_bytes = Stack::bytes<Leaf>();
static_assert(leaf_bytes == 16 && pending_bytes == 32);
constexpr uint32_t depth = 32;
constexpr uint32_t capacity = depth * pending_bytes + leaf_bytes;
constexpr uint32_t stride = capacity + Stack::alignment;

class TestParserStack;

// Exercise the same suspend, dispatch and resume pattern as the generated
// parser. Each lane uses a different number of frames in a separate arena.
static int exercise(unsigned char* storage, uint32_t lane) {
    Stack stack(storage, capacity);
    uint32_t levels = 1 + lane % depth;
    uint32_t result = 0;
    for (uint32_t i = 0; i < levels; ++i) {
        auto* f = stack.push<Pending>(1);
        if (!f || reinterpret_cast<uintptr_t>(f) % alignof(Pending)) return 1;
        if (stack.top().pc || stack.top().span != pending_bytes) return 2;
        f->value = lane + i;
        new (f->cursor.data) Cursor{f->value};
        stack.top().pc = 1;
    }
    auto* leaf = stack.push<Leaf>(2);
    if (!leaf || stack.peak() != levels * pending_bytes + leaf_bytes) return 3;
    leaf->value = 17;
    while (stack.used()) {
        auto& header = stack.top();
        if (header.routine == 2) {
            result = stack.frame<Leaf>().value;
        } else {
            auto& f = stack.frame<Pending>();
            if (header.routine != 1 || header.pc != 1 || &f.cursor.get().position != &f.value)
                return 4;
            result += f.cursor.get().position;
        }
        stack.pop();
    }
    if (result != 17 + levels * lane + (levels - 1) * levels / 2) return 5;

    // Reuse storage for a different frame type. Leave one byte too little
    // for a second frame and verify the failed push cannot damage its caller.
    Stack short_stack(storage, leaf_bytes + pending_bytes - 1);
    leaf = short_stack.push<Leaf>(3);
    if (!leaf) return 6;
    leaf->value = lane;
    const auto base = short_stack.used();
    if (short_stack.push<Pending>(4) || short_stack.error() != Stack::Error::overflow ||
        short_stack.failed_routine() != 4 || short_stack.used() != base ||
        short_stack.peak() != base || short_stack.frame<Leaf>().value != lane)
        return 7;
    short_stack.unwind(0);
    if (short_stack.used() || short_stack.push<Leaf>(5) ||
        short_stack.error() != Stack::Error::overflow || short_stack.failed_routine() != 4)
        return 8;

    Stack unaligned(storage + 1, capacity);
    if (unaligned.error() != Stack::Error::bad_storage || unaligned.push<Leaf>(0)) return 9;
    Stack empty(nullptr, 0);
    if (empty.push<Leaf>(0) || empty.error() != Stack::Error::overflow) return 10;
    Stack missing(nullptr, capacity);
    if (missing.error() != Stack::Error::bad_storage) return 11;
    return 0;
}

int main() {
    try {
        constexpr uint32_t lanes = 128;
        gpu::DeviceBuffer<unsigned char> arenas;
        gpu::DeviceBuffer<int> status;
        auto* storage = arenas.ensure(lanes * stride);
        auto* errors = status.ensure(lanes);
        gpu::memset(storage, 0xa7, lanes * stride);
        gpu::queue().parallel_for<TestParserStack>(
            sycl::nd_range<1>(lanes, 32), [=](sycl::nd_item<1> item) {
                uint32_t lane = item.get_global_linear_id();
                auto* arena = storage + lane * stride;
                int error = exercise(arena, lane);
                for (uint32_t i = capacity; i < stride; ++i)
                    if (arena[i] != 0xa7) error = 12;
                errors[lane] = error;
            });
        std::vector<int> results(lanes);
        gpu::memcpy(results.data(), errors, lanes * sizeof(int));
        for (uint32_t i = 0; i < lanes; ++i) {
            if (results[i])
                throw std::runtime_error("lane " + std::to_string(i) + " failed check " +
                                         std::to_string(results[i]));
        }
        puts("SYCL parser stack tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "SYCL parser stack test failed: %s\n", e.what());
        return 1;
    }
}
