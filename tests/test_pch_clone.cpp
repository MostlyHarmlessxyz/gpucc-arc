#include "../src/gpu_pch_sycl.hpp"

namespace {

// Keep guards after the last live symbol, the unaligned data tail and both
// hash tables. A full-image comparison also checks the unused job slots.
struct Pools {
    TypeRec types[20];
    FieldRec fields[3];
    FuncParamRec params[2];
    SymRec syms[261];
    int32_t sym_hash[TU_SYM_HASH_CAP], tag_hash[TU_SYM_HASH_CAP];
    uint8_t rodata[4], data[311];
    RelocRec relocs[2];
    char names[16];
    CustomSecRec sections[2];
    CustomDataItem items[2];
    char text[32];
};

template <class T>
void verify(const char* label, const std::vector<T>& expected, const gpu::DeviceBuffer<T>& device) {
    std::vector<T> actual(expected.size());
    const size_t bytes = expected.size() * sizeof(T);
    gpu::memcpy(actual.data(), device.data(), bytes);
    const auto* a = reinterpret_cast<const uint8_t*>(actual.data());
    const auto* b = reinterpret_cast<const uint8_t*>(expected.data());
    for (size_t i = 0; i < bytes; ++i) {
        if (a[i] != b[i]) throw std::runtime_error(std::string(label) + " mismatch at entry " +
            std::to_string(i / sizeof(T)) + " byte " + std::to_string(i % sizeof(T)));
    }
}

struct Batch {
    uint32_t n, stride;
    std::vector<TuEnv> env;
    std::vector<Pools> pools;
    std::vector<FuncJob> jobs;
    std::vector<uint32_t> counts;
    gpu::DeviceBuffer<TuEnv> d_env;
    gpu::DeviceBuffer<Pools> d_pools;
    gpu::DeviceBuffer<FuncJob> d_jobs;
    gpu::DeviceBuffer<uint32_t> d_counts;

    Batch(uint32_t n, uint32_t stride) : n(n), stride(stride), env(n), pools(n),
            jobs(n * stride), counts(n + 1, UINT32_MAX) {
        d_env.ensure(n);
        d_pools.ensure(n);
        d_jobs.ensure(jobs.size());
        d_counts.ensure(counts.size());
        if (!jobs.empty()) std::memset(jobs.data(), 0x35, jobs.size() * sizeof(FuncJob));
        std::memset(pools.data(), 0xa5, n * sizeof(Pools));
        for (uint32_t t = 0; t < n; ++t) {
            auto& e = env[t];
            auto* p = d_pools.data() + t;
            e.types = p->types;           e.max_types = 20;
            e.fields = p->fields;         e.max_fields = 3;
            e.params = p->params;         e.max_params = 2;
            e.syms = p->syms;             e.max_syms = 260;
            e.sym_hash = p->sym_hash;     e.tag_hash = p->tag_hash;
            e.rodata = p->rodata;         e.rodata_cap = 4;
            e.data = p->data;             e.data_cap = 309;
            e.data_relocs = p->relocs;    e.max_data_relocs = 2;
            e.synth_names = p->names;     e.synth_cap = 16;
            e.custom_secs = p->sections;  e.max_custom_secs = 2;
            e.cdata_items = p->items;     e.max_cdata_items = 2;
            e.asm_text = p->text;         e.asm_text_cap = 32;
            e.wave_src = p->text;         e.pch_src = d_pools.data()->names;
            e.single_threaded = 1;        e.compile_flags = 123 + t;
        }
    }

    void upload() {
        gpu::memcpy(d_env.data(), env.data(), n * sizeof(TuEnv));
        gpu::memcpy(d_pools.data(), pools.data(), n * sizeof(Pools));
        gpu::memcpy(d_jobs.data(), jobs.data(), jobs.size() * sizeof(FuncJob));
        gpu::memcpy(d_counts.data(), counts.data(), counts.size() * sizeof(uint32_t));
    }

    void verify_all() const {
        verify("environments", env, d_env);
        verify("pools", pools, d_pools);
        verify("jobs", jobs, d_jobs);
        verify("counts", counts, d_counts);
    }
};

void fixture(Batch& src) {
    for (unsigned k = 0; k < src.n; ++k) {
        auto& e = src.env[k];
        auto& p = src.pools[k];
        std::memset(&p, 0, sizeof(p));
        e.num_types = 19;  p.types[18].size = 48 + k;
        e.num_fields = 2;  p.fields[0].name_off = 12 + k; p.fields[0].name_len = 3;
        p.fields[1].name_off = 72; // zero length
        e.num_params = 1;  p.params[0].name_len = 1;
        e.num_syms = k ? 257 : 2;
        p.syms[0].name_len = 3; // a valid name at offset zero
        p.syms[0].asm_name_len = 4; p.syms[0].asm_name_off = 17;
        p.syms[0].alias_len = 3; p.syms[0].alias_off = 22;
        p.syms[1].name_len = 2; p.syms[1].name_off = 0x80000001u; // synthetic
        p.syms[e.num_syms - 1].alias_len = 1;
        p.syms[e.num_syms - 1].alias_off = 43;
        p.syms[e.num_syms].name_len = 1; // unused
        p.sym_hash[TU_SYM_HASH_CAP - 1] = 1; p.tag_hash[317] = 2 + k;
        e.rodata_size = 2; p.rodata[1] = 23 + k;
        e.data_size = k ? 301 : 3; p.data[e.data_size - 1] = 33;
        e.bss_size = 521 + k;
        e.num_data_relocs = 1; p.relocs[0].addend = -8;
        e.synth_used = 4; std::memcpy(p.names, "_ab", 4);
        e.num_custom_secs = 1; p.sections[0].name_len = 6; p.sections[0].name_off = 27;
        e.num_cdata_items = 1; p.items[0].size = 13;
        e.asm_text_used = 5; std::memcpy(p.text, "nop\n", 5);
        e.num_top_asms = 1; e.top_asm_lens[0] = 4; e.has_real_asm = 1;
        e.pack_align = 2; e.pack_sp = 8; e.pack_stk[7] = 4;
        e.single_threaded = 0; e.compile_flags = 0;
        src.counts[k] = k ? 257 : 0;
        for (uint32_t j = 0; j < src.counts[k]; ++j) {
            auto& job = src.jobs[k * src.stride + j];
            job.tu_id = k; job.sym_id = j; job.body_start = 400 + j; job.func_flags = j & 1;
        }
    }
}

void expect_tags(Batch& src) {
    for (unsigned k = 0; k < src.n; ++k) {
        auto& p = src.pools[k];
        p.syms[0].name_off = 0x40000000u;
        p.syms[0].asm_name_off |= 0x40000000u;
        p.syms[0].alias_off |= 0x40000000u;
        p.syms[src.env[k].num_syms - 1].alias_off |= 0x40000000u;
        p.fields[0].name_off |= 0x40000000u;
        p.params[0].name_off = 0x40000000u;
        p.sections[0].name_off |= 0x40000000u;
        for (uint32_t j = 0; j < src.counts[k]; ++j)
            src.jobs[k * src.stride + j].func_flags |= 256;
    }
}

void expect_tu(Batch& dst, uint32_t t, const Batch& src, int id) {
    auto& p = dst.pools[t];
    auto& e = dst.env[t];
    std::memset(p.syms, 0, e.max_syms * sizeof(SymRec));
    std::memset(p.data, 0, e.data_cap);
    dst.counts[t] = 0;
    if (id < 0) {
        std::fill_n(p.sym_hash, TU_SYM_HASH_CAP, -1);
        std::fill_n(p.tag_hash, TU_SYM_HASH_CAP, -1);
        return;
    }
    const auto& in = src.pools[id];
    const auto& s = src.env[id];
    std::copy_n(in.sym_hash, TU_SYM_HASH_CAP, p.sym_hash);
    std::copy_n(in.tag_hash, TU_SYM_HASH_CAP, p.tag_hash);
    std::copy_n(in.types, e.num_types = s.num_types, p.types);
    std::copy_n(in.fields, e.num_fields = s.num_fields, p.fields);
    std::copy_n(in.params, e.num_params = s.num_params, p.params);
    std::copy_n(in.syms, e.num_syms = s.num_syms, p.syms);
    std::copy_n(in.rodata, e.rodata_size = s.rodata_size, p.rodata);
    std::copy_n(in.data, e.data_size = s.data_size, p.data);
    std::copy_n(in.relocs, e.num_data_relocs = s.num_data_relocs, p.relocs);
    std::copy_n(in.names, e.synth_used = s.synth_used, p.names);
    std::copy_n(in.sections, e.num_custom_secs = s.num_custom_secs, p.sections);
    std::copy_n(in.items, e.num_cdata_items = s.num_cdata_items, p.items);
    std::copy_n(in.text, e.asm_text_used = s.asm_text_used, p.text);
    e.bss_size = s.bss_size; e.has_real_asm = s.has_real_asm;
    e.num_top_asms = s.num_top_asms;
    e.top_asm_lens[0] = s.top_asm_lens[0]; e.top_asm_offs[0] = s.top_asm_offs[0];
    e.pack_align = s.pack_align; e.pack_sp = s.pack_sp;
    std::copy_n(s.pack_stk, 8, e.pack_stk);
    dst.counts[t] = src.counts[id];
    for (uint32_t j = 0; j < dst.counts[t]; ++j) {
        auto& job = dst.jobs[t * dst.stride + j];
        job = src.jobs[id * src.stride + j];
        job.tu_id = t;
    }
}

template <class E, class F>
void reject(const char* detail, F operation, const Batch& unchanged) {
    try {
        operation();
    } catch (const E& error) {
        if (!std::strstr(error.what(), detail)) throw;
        unchanged.verify_all();
        return;
    }
    throw std::runtime_error(std::string("accepted invalid ") + detail);
}

void run() {
    gpu::tag_pch(nullptr, nullptr, nullptr, 0, 0);
    gpu::clone_pch({}, nullptr, nullptr, nullptr, nullptr, 0, 0);
    Batch src(2, 257), dst(4, 263);
    fixture(src);
    dst.env[0].max_syms = src.env[1].num_syms;
    dst.env[0].data_cap = src.env[1].data_size;
    dst.upload();
    auto tag = [&] {
        gpu::tag_pch(src.d_env.data(), src.d_jobs.data(), src.d_counts.data(), src.n, src.stride);
    };
    src.env[1].num_fields = 4;
    src.upload();
    reject<gpu::MemoryError>("tag 1: fields", tag, src);
    src.env[1].num_fields = 2;
    src.env[1].num_top_asms = 65;
    src.upload();
    reject<gpu::MemoryError>("tag 1: top-level assembly", tag, src);
    src.env[1].num_top_asms = 1;
    src.env[1].pack_sp = 9;
    src.upload();
    reject<gpu::MemoryError>("tag 1: pragma pack stack", tag, src);
    src.env[1].pack_sp = 8;
    src.upload();
    tag();
    tag(); // repeat tagging must preserve offsets and flags
    expect_tags(src);
    src.verify_all();

    GpuPchContext context;
    context.num_pchs = src.n;
    context.pch_max_jobs = src.stride;
    context.d_pch_envs = src.d_env.data();
    context.d_pch_raw_jobs = src.d_jobs.data();
    context.d_pch_fcnt = src.d_counts.data();
    gpu::DeviceBuffer<int8_t> map;
    int8_t ids[] = {1, -1, 0, 1};
    auto clone = [&] {
        gpu::memcpy(map.ensure(dst.n), ids, dst.n);
        gpu::clone_pch(context, map.data(), dst.d_env.data(), dst.d_jobs.data(),
                       dst.d_counts.data(), dst.n, dst.stride);
    };
    context.pch_ts.src_size = 0x40000001u;
    reject<std::overflow_error>("offset", clone, dst);
    context.pch_ts.src_size = 0;
    for (int id : {-2, 2}) {
        ids[3] = id;
        reject<std::invalid_argument>("TU 3: invalid id", clone, dst);
    }
    ids[3] = 1;
    dst.env[3].max_data_relocs = 0;
    dst.upload();
    reject<gpu::MemoryError>("TU 3: data relocations", clone, dst);
    dst.env[3].max_data_relocs = 2;
    dst.upload();
    context.pch_max_jobs = 256;
    reject<gpu::MemoryError>("function jobs", clone, dst);
    context.pch_max_jobs = src.stride;
    dst.stride = 256;
    reject<gpu::MemoryError>("function jobs", clone, dst);
    dst.stride = 263;
    clone();
    for (unsigned t = 0; t < dst.n; ++t) expect_tu(dst, t, src, ids[t]);
    dst.verify_all();
    src.verify_all();

    Batch plain(1, 0);
    plain.upload();
    gpu::clone_pch({}, nullptr, plain.d_env.data(), nullptr, plain.d_counts.data(), 1, 0);
    expect_tu(plain, 0, src, -1);
    plain.verify_all();
}

} // namespace

int main() try {
    gpu::set_profiling(true);
    double ms = 0.0;
    try {
        gpu::KernelTimer timer;
        run();
        ms = timer.finish();
    } catch (...) {
        gpu::set_profiling(false);
        throw;
    }
    gpu::set_profiling(false);
    if (!(ms > 0)) throw std::runtime_error("PCH GPU events missing");
    if (gpu::memory_budget().allocated_bytes) throw std::runtime_error("PCH leaked GPU memory");
    puts("PCH tagging, cloning and capacity checks passed");
    return 0;
} catch (const std::exception& error) {
    fprintf(stderr, "test_pch_clone: %s\n", error.what());
    return 1;
}
