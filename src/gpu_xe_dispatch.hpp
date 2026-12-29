#pragma once
#include <stddef.h>

namespace gpu {

// Adjacent one-item groups contend heavily on DG2 when both have long,
// independent scalar parses. Space the active groups two slots apart.
// Keep scratch allocation, task strides and result indices dense.
inline constexpr size_t scalar_groups(size_t workers) {
    return workers ? workers * 2 - 1 : 0;
}

inline constexpr size_t scalar_worker(size_t group) {
    return group & 1 ? size_t(-1) : group / 2;
}

template<class Work>
inline void run_scalar_group(size_t group, const Work& work) {
    const auto index = scalar_worker(group);
    if (index != size_t(-1)) work.run(index);
}

} // namespace gpu
