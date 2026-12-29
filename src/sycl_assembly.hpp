#pragma once
#include "sycl_program.hpp"

namespace gpu::d {

struct Assembly;
std::shared_ptr<Assembly> capture_assembly(const Batch& batch, const Program& program,
        const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, const TuDesc* tus, uint32_t n);
void finish_assembly(std::shared_ptr<Assembly> inputs, CompiledObjResult& out);

} // namespace gpu::d
