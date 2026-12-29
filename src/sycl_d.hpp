#pragma once
#include "compiler_api.hpp"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"

namespace gpu::d {

// The backing tables stay resident from declaration through ELF emission.
// Each TU owns a slice of every table and a separate pair of hash tables.
struct Batch {
    DeviceBuffer<TuEnv> envs;
    DeviceBuffer<TypeRec> types;
    DeviceBuffer<FieldRec> fields;
    DeviceBuffer<FuncParamRec> params;
    DeviceBuffer<SymRec> symbols;
    DeviceBuffer<int32_t> hashes;
    DeviceBuffer<uint8_t> rodata, data;
    DeviceBuffer<RelocRec> data_relocs;
    DeviceBuffer<char> names, assembly;
    DeviceBuffer<CustomSecRec> sections;
    DeviceBuffer<CustomDataItem> items;
    DeviceBuffer<FuncJob> raw, jobs;
    DeviceBuffer<uint32_t> counts;
    uint32_t job_cap = 0, sym_cap = 0;

    void declare(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, uint32_t flags,
                 const GpuPchContext* pch = nullptr, const int8_t* ids = nullptr);
    uint32_t select(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, const GpuPchContext* pch = nullptr);
};

} // namespace gpu::d
