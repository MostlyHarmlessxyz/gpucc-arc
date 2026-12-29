#ifdef GPUCC_ARCH_D_ONLY
#include "gpu_parse_worker.hpp"
using Work = gpu::d::ParseWork;
#else
#include "gpu_decl_worker.hpp"
using Work = gpu::d::DeclWork;
#endif

#include "gpu_xe_dispatch.hpp"

#pragma omp declare target
extern "C" void gpucc_worker(void* args, unsigned index) {
    gpu::run_scalar_group(index, *static_cast<const Work*>(args));
}
#pragma omp end declare target
