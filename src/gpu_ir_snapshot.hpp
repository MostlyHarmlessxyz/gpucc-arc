#pragma once

#include "sycl_program.hpp"

namespace gpu::d {

class MatchParsedWave;
class PackParsedOps;
class BindParsedWave;
template<bool Restore> class CopyParsedTables;

// The pipeline owns one parsed wave. Its type tables, static data, strings,
// assembly, hashes and job order remain read-only after D1. Back up just
// the parts that pruning, register allocation and ELF layout overwrite.
// No pointers into the frontend's reusable source buffer are dereferenced
// on a hit until the current source has been bound.
class ParsedWave {
    struct Region {
        uint8_t* working;
        size_t offset, bytes;
    };
    DeviceBuffer<uint8_t> storage;
    size_t bytes = 0;
    uint32_t n, flags, source_size, tokens, functions, op_count;
    std::weak_ptr<void> pch_tables;
    bool with_pch;
    std::string parser;
    size_t source, descriptors, mapping = 0, mismatch, region_offset, region_count;
    size_t meta, ops;

    template<class T>
    size_t reserve(size_t count) {
        const size_t offset = align_up(bytes, alignof(T));
        bytes = checked_add(offset, checked_bytes<T>(count));
        return offset;
    }

    // A batch can have hundreds of small disjoint symbol and relocation
    // tables. Submit their transfers together. The dense IR uses one DMA.
    template<bool Restore>
    void copy_tables() const {
        constexpr size_t width = 128;
        auto* data = storage.data();
        const auto* regions = reinterpret_cast<const Region*>(data + region_offset);
        KernelTimer::record(queue().parallel_for<CopyParsedTables<Restore>>(
                sycl::nd_range<1>(region_count * width, width), [=](sycl::nd_item<1> it) {
            const auto r = regions[it.get_group_linear_id()];
            auto* dst = Restore ? r.working : data + r.offset;
            const auto* src = Restore ? data + r.offset : r.working;
            for (size_t i = it.get_local_linear_id() * 4; i < r.bytes; i += width * 4)
                std::memcpy(dst + i, src + i, 4);
        }));
    }

    static const char* parser_mode() {
        const char* mode = std::getenv("GPUCC_XE_PARSER");
        return mode ? mode : "native";
    }

    static void copy(void* dst, const void* src, size_t size) {
        if (size) KernelTimer::record(queue().memcpy(dst, src, size));
    }

public:
    // The owner must discard this object before reusing any pipeline
    // workspace for another parse. A low budget just disables retention.
    bool capture(Batch& batch, Program& program, const TokenStreamSoA& ts, TuDesc* tus,
                 uint32_t count, uint32_t jobs, uint32_t options,
                 const GpuPchContext* pch, const int8_t* ids) {
        n = count;
        functions = jobs;
        flags = options;
        parser = parser_mode();
        tokens = ts.total_tokens;
        source_size = ts.src_size;
        with_pch = pch != nullptr;
        if (pch) {
            if (!pch->tables || !ids) return false;
            pch_tables = pch->tables;
            mapping = reserve<int8_t>(n);
        }
        mismatch = reserve<uint32_t>(1);
        source = reserve<char>(source_size);
        descriptors = reserve<TuDesc>(n);
        std::vector<Region> regions;
        auto save_region = [&](auto* working, size_t size) {
            using T = std::remove_pointer_t<decltype(working)>;
            static_assert(sizeof(T) % 4 == 0 && std::is_trivially_copyable_v<T>);
            if (!size) return;
            const auto offset = reserve<T>(size);
            auto* start = reinterpret_cast<uint8_t*>(working);
            const size_t length = checked_bytes<T>(size);
            constexpr size_t block = 16384;
            for (size_t i = 0; i < length; i += block)
                regions.push_back({start + i, offset + i, std::min(block, length - i)});
        };
        save_region(batch.envs.data(), n);
        save_region(batch.jobs.data(), functions);

        std::vector<TuEnv> envs(n);
        gpu::memcpy(envs.data(), batch.envs.data(), checked_bytes<TuEnv>(n));
        for (const auto& e : envs) {
            if (e.num_syms > e.max_syms || e.num_data_relocs > e.max_data_relocs ||
                e.num_custom_secs > e.max_custom_secs || e.num_cdata_items > e.max_cdata_items)
                return false;
            save_region(e.syms, e.num_syms);
            save_region(e.data_relocs, e.num_data_relocs);
            save_region(e.custom_secs, e.num_custom_secs);
            save_region(e.cdata_items, e.num_cdata_items);
        }

        // Strip unused space between the variable-length IR slices. Branch
        // targets are function-relative and job order is unchanged.
        std::vector<IrFuncMeta> layout(functions);
        gpu::memcpy(layout.data(), program.meta.data(), checked_bytes<IrFuncMeta>(functions));
        size_t used = 0;
        for (auto& fm : layout) {
            if (fm.ir_off > program.capacity || fm.ir_len > program.capacity - fm.ir_off) return false;
            fm.ir_off = checked_offset(used);
            used = checked_add(used, fm.ir_len);
        }
        if (used > program.capacity) return false;
        op_count = checked_offset(used);
        region_count = regions.size();
        region_offset = reserve<Region>(region_count);
        meta = reserve<IrFuncMeta>(functions);
        ops = reserve<IrOp>(op_count);
        if (bytes > caps().max_alloc_bytes || bytes > memory_budget().available_bytes) return false;
        uint8_t* data;
        try {
            data = storage.ensure(bytes);
        } catch (const MemoryError&) {
            return false;
        }
        copy(data + source, ts.d_src, source_size);
        copy(data + descriptors, tus, checked_bytes<TuDesc>(n));
        if (pch) copy(data + mapping, ids, n);
        gpu::upload_async(data + region_offset, regions.data(), checked_bytes<Region>(region_count));
        copy_tables<false>();
        if (functions) {
            auto* packed = reinterpret_cast<IrFuncMeta*>(data + meta);
            auto* output = reinterpret_cast<IrOp*>(data + ops);
            const auto* input = program.ops.data();
            const auto* original = program.meta.data();
            gpu::upload_async(packed, layout.data(), checked_bytes<IrFuncMeta>(functions));
            constexpr size_t width = 128;
            KernelTimer::record(queue().parallel_for<PackParsedOps>(
                    sycl::nd_range<1>(size_t(functions) * width, width), [=](sycl::nd_item<1> it) {
                const auto j = it.get_group_linear_id();
                const auto from = original[j], to = packed[j];
                for (size_t i = it.get_local_linear_id(); i < to.ir_len; i += width)
                    output[to.ir_off + i] = input[from.ir_off + i];
            }));
        }
        return true;
    }

    bool restore(Batch& batch, Program& program, const TokenStreamSoA& ts, TuDesc* tus,
                 uint32_t count, uint32_t options, const GpuPchContext* pch,
                 const int8_t* ids, CompileProfile& profile) const {
        if (n != count || source_size != ts.src_size ||
            flags != options || parser != parser_mode() || with_pch != bool(pch)) return false;
        if (pch && (!ids || !pch->tables || pch_tables.lock() != pch->tables)) return false;

        auto* data = storage.data();
        const auto* old = reinterpret_cast<const TuDesc*>(data + descriptors);
        const auto* previous = reinterpret_cast<const char*>(data + source);
        const auto* map = with_pch ? reinterpret_cast<const int8_t*>(data + mapping) : nullptr;
        auto* different = reinterpret_cast<uint32_t*>(data + mismatch);
        KernelTimer::record(queue().fill(different, 0u, 1));
        const auto* input = ts.d_src;
        const auto length = ts.src_size;
        KernelTimer::record(queue().parallel_for<MatchParsedWave>(
                sycl::range<1>(std::max(count, length)), [=](sycl::id<1> id) {
            const uint32_t i = id[0];
            bool changed = i < length && input[i] != previous[i];
            if (i < count) {
                const auto& a = tus[i];
                const auto& b = old[i];
                changed |= a.error_code || a.tu_id != b.tu_id || a.vfs_file_id != b.vfs_file_id ||
                           a.pp_off != b.pp_off || a.pp_len != b.pp_len ||
                           (map && ids[i] != map[i]);
            }
            if (changed) device_atomic(*different).store(1u);
        }));
        uint32_t changed;
        gpu::memcpy(&changed, different, sizeof(changed));
        if (changed) return false;

        copy_tables<true>();
        copy(program.meta.data(), data + meta, checked_bytes<IrFuncMeta>(functions));
        copy(program.ops.data(), data + ops, checked_bytes<IrOp>(op_count));
        auto* envs = batch.envs.data();
        const auto* header = pch ? pch->pch_ts.d_src : nullptr;
        KernelTimer::record(queue().parallel_for<BindParsedWave>(sycl::range<1>(count), [=](sycl::id<1> id) {
            envs[id].wave_src = input;
            envs[id].pch_src = header;
            tus[id].tok_start = old[id].tok_start;
            tus[id].tok_count = old[id].tok_count;
            tus[id].func_start = old[id].func_start;
            tus[id].func_count = old[id].func_count;
        }));
        program.capacity = op_count;
        profile.total_funcs = functions;
        profile.total_tokens = tokens;
        return true;
    }
};

} // namespace gpu::d
