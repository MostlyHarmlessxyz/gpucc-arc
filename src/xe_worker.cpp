#ifdef GPUCC_ARCH_D_ONLY
#include "gpu_parse_worker.hpp"
using Work = gpu::d::ParseWork;
#else
#include "gpu_decl_worker.hpp"
using Work = gpu::d::DeclWork;
#endif

#pragma omp declare target
extern "C" void gpucc_worker(void* args, unsigned index) {
    static_cast<const Work*>(args)->run(index);
}
#pragma omp end declare target
