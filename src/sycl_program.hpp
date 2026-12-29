#pragma once
#include "sycl_d.hpp"
#include "gpu_ir.cuh"

struct FuncScratch;
struct ParFuncDesc;
struct ParChunkResult;

namespace gpu::d {

struct Failure;
struct SplitPlan;
struct Task;
struct ParseWorker;
struct ParseWork;
void submit_stack(ParseWork work);
void release_native_parse_args();

struct RetryParse {
    bool split = false;
};

struct Program {
    DeviceBuffer<IrOp> ops;
    DeviceBuffer<IrFuncMeta> meta;
    DeviceBuffer<uint32_t> order;
    DeviceBuffer<FuncScratch> native_scratch;
    DeviceBuffer<Failure> errors;
    DeviceBuffer<SplitPlan> plans;
    DeviceBuffer<uint32_t> sorter;
    DeviceBuffer<uint8_t> sort_scratch;
    DeviceBuffer<ParFuncDesc> descriptors;
    DeviceBuffer<ParChunkResult> parts;
    DeviceBuffer<IrOp> scratch_ir;
    DeviceBuffer<Task> list;
    DeviceBuffer<uint8_t> needs_retry;
    DeviceBuffer<ParseWorker> storage;
    uint32_t capacity = 0;
    double sort_ms = 0;

    void parse(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
               uint32_t n, uint32_t functions, bool allow_native = false, bool expand_splits = false);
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
