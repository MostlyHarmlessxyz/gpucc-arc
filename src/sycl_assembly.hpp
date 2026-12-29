#pragma once
#include "sycl_program.hpp"

namespace host_asm {
struct MiniFuncDesc;
struct MiniAliasDesc;
} // namespace host_asm

namespace gpu::d {

struct Assembly;
struct AssemblyPlan;

struct AssemblyScratch {
    DeviceBuffer<AssemblyPlan> storage;
    DeviceBuffer<host_asm::MiniFuncDesc> funcs;
    DeviceBuffer<host_asm::MiniAliasDesc> aliases;
    DeviceBuffer<IrOp> ops;
    DeviceBuffer<char> names, text;
};

std::shared_ptr<Assembly> capture_assembly(const Batch& batch, const Program& program,
        const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, const TuDesc* tus, uint32_t n,
        AssemblyScratch& scratch);
std::shared_ptr<Assembly> capture_assembly(const Batch& batch, const Program& program,
        const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, const TuDesc* tus, uint32_t n);
void finish_assembly(std::shared_ptr<Assembly> inputs, CompiledObjResult& out);

} // namespace gpu::d
