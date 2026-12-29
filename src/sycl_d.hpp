#pragma once
#include "compiler_api.hpp"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"

struct ElfOutputDesc;

namespace gpu {

struct ReachScratch {
    DeviceBuffer<uint32_t> symbols, frontier, status, offsets;
    DeviceBuffer<uint8_t> scan;
};

} // namespace gpu

namespace gpu::d {

struct DeclWorker;
namespace registration { struct Name; }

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
    DeviceBuffer<DeclWorker> decl_workers;
    DeviceBuffer<uint32_t> decl_indices;
    DeviceBuffer<registration::Name> decl_names;
    ReachScratch reach_scratch;
    uint32_t job_cap = 0, sym_cap = 0;

    void declare(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, uint32_t flags,
                 const GpuPchContext* pch = nullptr, const int8_t* ids = nullptr);
    uint32_t select(const TokenStreamSoA& ts, TuDesc* tus, uint32_t n, const GpuPchContext* pch = nullptr);
    void release_scratch();
};

void release_native_decl_args();

namespace post { struct Progress; }

// A resident D pipeline keeps this workspace separate from declaration
// tables. Direct encoders need it only while writing the current wave.
struct EmitScratch {
    // Reachability and ELF layout use this map at different times.
    DeviceBuffer<uint32_t> symbol_map;
    DeviceBuffer<ElfOutputDesc> elf_layout;
    DeviceBuffer<uint32_t> elf_offsets, elf_errors;
    DeviceBuffer<uint8_t> elf_output, elf_scan;
    DeviceBuffer<uint32_t> frontier;
    DeviceBuffer<post::Progress> progress;
};

void emit(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, TuDesc* tus,
          uint32_t n, uint32_t functions, const uint8_t* code, const RelocRec* relocs,
          CompiledObjResult& out, CompileProfile& prof, EmitScratch& scratch);

void emit(Batch& batch, const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts, TuDesc* tus,
          uint32_t n, uint32_t functions, const uint8_t* code, const RelocRec* relocs,
          CompiledObjResult& out, CompileProfile& prof);

} // namespace gpu::d
