#define GPUCC_ARCH_D_ONLY
#include "gpu_parse_worker.hpp"
#include "gpu_xe_dispatch.hpp"

namespace gpu::d {

// Keep the large explicit-stack image reusable across changes to the
// planner and stitch kernels, including for native jobs that need replay.
class ParseStack;

void submit_stack(ParseWork work) {
    KernelTimer::record(queue().parallel_for<ParseStack>(
            sycl::nd_range<1>(scalar_groups(work.active), 1),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(8)]] {
        run_scalar_group(item.get_group_linear_id(), work);
    }));
}

} // namespace gpu::d
