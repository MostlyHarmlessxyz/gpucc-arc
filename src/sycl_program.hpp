#pragma once
#include "sycl_d.hpp"
#include "gpu_ir.cuh"

struct FuncScratch;

namespace gpu::d {

struct ParseWork;
void submit_stack(ParseWork work);
void match_pairs(TokenStreamSoA stream);
void release_match_cache();

struct RetryParse {
    bool split = false;
};

struct Program {
    DeviceBuffer<IrOp> ops;
    DeviceBuffer<IrFuncMeta> meta;
    DeviceBuffer<uint32_t> order;
    DeviceBuffer<FuncScratch> native_scratch;
    uint32_t capacity = 0;
    double sort_ms = 0;

    void parse(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
               uint32_t n, uint32_t functions, bool allow_native = false, bool expand_splits = false,
               bool match_ts = true, bool match_pch = true);
};

struct MachineCode {
    EmitScratch scratch;
    DeviceBuffer<uint8_t> text;
    DeviceBuffer<RelocRec> relocs;
    DeviceBuffer<uint32_t> positions, starts, candidates, canonical;
    DeviceBuffer<struct CodeTile> tiles;
    DeviceBuffer<struct CodeSizes> counters;
    void lower(Batch& batch, Program& program, uint32_t n, uint32_t functions, CompileProfile& prof);
};

} // namespace gpu::d
