#include "../src/gpu_types.cuh"
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

struct Fixture {
    TypeRec types[48];
    FieldRec fields[32];
    char names[2];
};

static Fixture make_fixture() {
    Fixture data{};
    TuEnv env{};
    env.types = data.types;
    tu_init_builtin_types(env);
    data.names[0] = 'x';
    data.names[1] = 'y';
    auto aggregate = [&](int id, uint8_t kind, unsigned first, unsigned count) {
        auto& t = data.types[id];
        t.kind = kind;
        t.members_start = first;
        t.members_count = count;
        t.size = 16;
    };
    auto field = [&](int i, int tid, unsigned offset, int name) {
        auto& f = data.fields[i];
        f.type_id = tid;
        f.offset = offset;
        f.is_anon = name < 0;
        if (!f.is_anon) {
            f.name_hash = fnv1a_hash(data.names + name, 1);
            f.name_off = name;
            f.name_len = 1;
        }
    };
    // First anonymous branch misses, second contains a nested union.
    // Its field must win before a direct field of the same name later on.
    aggregate(18, TY_STRUCT, 0, 3);
    aggregate(19, TY_STRUCT, 3, 1);
    aggregate(20, TY_STRUCT, 4, 1);
    aggregate(21, TY_UNION, 5, 1);
    field(0, 19, 0, -1);
    field(1, 20, 4, -1);
    field(2, TID_I16, 14, 0);
    field(3, TID_F32, 0, 1);
    field(4, 21, 4, -1);
    field(5, TID_I32, 0, 0);
    data.types[22].kind = TY_ARRAY;
    data.types[22].size = 16;
    data.types[22].base = TID_F64;
    data.types[22].array_len = 2;
    aggregate(23, TY_UNION, 6, 2);
    field(6, 22, 0, 0);
    field(7, TID_I32, 0, 1);
    aggregate(24, TY_STRUCT, 8, 1);
    field(8, TID_F80, 0, 0);
    for (int i = 0; i < 9; ++i) {
        aggregate(25 + i, TY_STRUCT, 9 + i, 1);
        field(9 + i, i ? 24 + i : TID_F64, 0, i ? -1 : 0);
    }
    for (int i = 34; i < 40; ++i) {
        auto& t = data.types[i];
        t.kind = (i < 36) ? TY_PTR : (i < 38) ? TY_ARRAY : TY_FUNC;
        t.base = i < 36 ? TID_I32 : i - 2;
        t.is_complete = 1;
        t.array_len = 3;
        t.members_count = 2;
    }
    data.types[40] = data.types[39];
    data.types[40].members_count = 1;
    data.types[41] = data.types[37];
    data.types[41].array_len = 4;
    data.types[42] = data.types[41];
    data.types[42].is_complete = 0;
    data.types[43].kind = TY_ENUM;
    data.types[44].kind = TY_ENUM;
    data.types[44].is_unsigned = 1;
    data.types[45] = data.types[22];
    data.types[45].base = UINT32_MAX;
    return data;
}

static int traverse(Fixture& data) {
    TuEnv env{};
    env.types = data.types;
    env.max_types = 48;
    env.fields = data.fields;
    env.max_fields = 32;
    FieldRec field{};
    uint32_t offset = 0;
    auto find = [&](uint32_t tid) {
        return tu_find_field(env, data.names, tid, fnv1a_hash("x", 1), "x", 1, field, offset);
    };
    if (!find(18) || field.type_id != TID_I32 || offset != 8) return 1;
    if (!find(33) || field.type_id != TID_F64 || offset != 0) return 2;
    if (find(19) || find(UINT32_MAX) || find(TID_I32)) return 3;

    auto cls = classify_sysv_agg(env, 18);
    if (cls.lo != SYSV_SSE || cls.hi != SYSV_INT || cls.n_eightbytes != 2) return 4;
    cls = classify_sysv_agg(env, 23);
    if (cls.lo != SYSV_INT || cls.hi != SYSV_SSE || cls.n_eightbytes != 2) return 5;
    if (classify_sysv_agg(env, 24).n_eightbytes != 0) return 6;
    uint8_t classes[2]{};
    if (!sysv_merge_field(env, 32, 0, classes) || classes[0] != SYSV_SSE) return 7;
    if (sysv_merge_field(env, 33, 0, classes) || classify_sysv_agg(env, 33).n_eightbytes) return 8;
    if (sysv_merge_field(env, 45, 0, classes) || sysv_merge_field(env, UINT32_MAX, 0, classes)) return 9;
    if (!ty_are_compatible(env, 38, 39) || ty_are_compatible(env, 38, 40)) return 10;
    if (ty_are_compatible(env, 36, 41) || !ty_are_compatible(env, 36, 42)) return 11;
    if (!ty_are_compatible(env, TID_I32, 43) || !ty_are_compatible(env, 44, TID_U32) ||
        ty_are_compatible(env, TID_I32, 44)) return 12;
    if (ty_are_compatible(env, 18, 19) || !ty_are_compatible(env, 18, 18)) return 13;
    if (ty_are_compatible(env, 38, 39, TYPE_WALK_DEPTH) ||
        !ty_are_compatible(env, 34, 35, TYPE_WALK_DEPTH)) return 14;
    return 0;
}

class TestTypeTraversal;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static int test_serial_allocations() {
    uint32_t used = 0;
    if (tu_alloc_aligned(&used, 32, 1, 0, true) != 0 || used != 1) return 1;
    if (tu_alloc_aligned(&used, 32, 9, 16, true) != 16 || used != 32) return 2;
    if (tu_alloc_aligned(&used, 32, 1, 1, true) != UINT32_MAX || used <= 32) return 3;
    if (tu_alloc_aligned(&used, 32, 4, 4, true) != UINT32_MAX || used <= 32) return 4;
    used = 0;
    if (tu_alloc_aligned(&used, 64, UINT32_MAX, 16, true) != UINT32_MAX || used <= 64) return 5;
    used = 1;
    if (tu_alloc_aligned(&used, 64, 4, 3, true) != UINT32_MAX || used <= 64) return 6;
    TuEnv env{};
    env.single_threaded = 1;
    env.bss_size = INT32_MAX - 2;
    if (tu_alloc_bss(env, 4, 8) != UINT32_MAX || env.bss_size <= INT32_MAX) return 7;
    char names[8]{};
    env.synth_names = names;
    env.synth_cap = sizeof(names);
    if (tu_alloc_synth(env, 8) || tu_alloc_synth(env, 1) != UINT32_MAX ||
        env.synth_used <= env.synth_cap) return 8;
    env.asm_text = names;
    env.asm_text_cap = sizeof(names);
    if (tu_alloc_asm_text(env, 7) || tu_alloc_asm_text(env, UINT32_MAX) != UINT32_MAX ||
        env.asm_text_used <= env.asm_text_cap) return 9;
    TuEnv empty{};
    empty.single_threaded = 1;
    if (tu_alloc_asm_text(empty, 1) != UINT32_MAX || !empty.asm_text_used ||
        tu_alloc_synth(empty, 1) != UINT32_MAX || !empty.synth_used) return 10;
    tu_get_or_add_custom_sec(empty, ".custom", 0, 7, false, true, false, 4);
    if (!empty.num_custom_secs) return 11;
    return 0;
}

constexpr uint32_t lanes = 512;

struct SharedTables {
    TuEnv env;
    TypeRec types[TID_FIRST_CUSTOM + lanes];
    SymRec symbols[lanes];
    int32_t hash[TU_SYM_HASH_CAP];
    CustomSecRec sections[4];
    char source[64] = ".dup.dup.many.many.bss.test.bss.keep";
    char pch[8] = ".dup";
    uint8_t data[lanes * 16];
    uint32_t limited_used;
    uint32_t offsets[lanes], limited[lanes], pointers[lanes];
    int errors[lanes];
};

class InitParserTables;
class ConcurrentParserTables;
class CheckSectionLimit;

static void test_concurrent_tables() {
    auto host = std::make_unique<SharedTables>();
    gpu::DeviceBuffer<SharedTables> buffer;
    auto* d = buffer.ensure(1);
    auto& h = *host;
    std::fill_n(h.hash, TU_SYM_HASH_CAP, -1);
    h.env.types = d->types;
    h.env.max_types = TID_FIRST_CUSTOM + lanes;
    h.env.sym_hash = d->hash;
    h.env.syms = d->symbols;
    h.env.max_syms = lanes;
    h.env.data = d->data;
    h.env.data_cap = sizeof(h.data);
    h.env.custom_secs = d->sections;
    h.env.max_custom_secs = 4;
    h.env.wave_src = d->source;
    h.env.pch_src = d->pch;
    gpu::memcpy(d, &h, sizeof(h));
    gpu::queue().single_task<InitParserTables>([=] {
        auto& e = d->env;
        e.single_threaded = 1;
        tu_init_builtin_types(e);
        tu_get_or_add_custom_sec(e, d->source, 0, 4, false, true, false, 4);
        // PCH tagging happens after registration and before cloning.
        d->sections[0].name_off |= 0x40000000u;
        tu_prepare_custom_sections(e);
        e.single_threaded = 0;
    });
    gpu::queue().parallel_for<ConcurrentParserTables>(
        sycl::nd_range<1>(lanes, 32), [=](sycl::nd_item<1> item) {
            uint32_t i = item.get_global_linear_id();
            auto& e = d->env;
            d->pointers[i] = tu_make_ptr(e, TID_I32);
            d->offsets[i] = tu_alloc_data(e, 3, 16);
            d->limited[i] = tu_alloc_aligned(&d->limited_used, 128, 1, 4, false);
            SymRec sym{};
            // All workers contend on the same hash head.
            sym.name_hash = 7u + i * TU_SYM_HASH_CAP;
            sym.name_len = 4;
            sym.val = i;
            int32_t sid = tu_add_sym(e, e.sym_hash, sym);
            int32_t found = tu_find_sym(e, d->source, e.sym_hash, sym.name_hash, d->source, 4);
            if (sid < 0 || uint32_t(sid) >= tu_symbol_count(e) || found != sid ||
                e.syms[sid].val != i) d->errors[i] = 1;

            // Equal names at distinct offsets must share one record. Each
            // attribute comes from a different work-item.
            auto section = [&](uint32_t off, uint32_t len, bool exec, bool write, bool nobits) {
                return tu_get_or_add_custom_sec(e, d->source, off, len, exec, !write, nobits,
                                                i == 127 ? 64 : 8);
            };
            if (section(4, 4, false, i == 1, false) != SEC_FIRST_CUSTOM) d->errors[i] = 2;
            if (section(i % 2 ? 8 : 13, 5, i == 2, i == 3, false) != SEC_FIRST_CUSTOM + 1)
                d->errors[i] = 3;
            if (section(18, 9, false, true, i != 111) != SEC_FIRST_CUSTOM + 2) d->errors[i] = 4;
            if (section(27, 9, false, true, true) != SEC_FIRST_CUSTOM + 3) d->errors[i] = 5;
        });
    gpu::memcpy(&h, d, sizeof(h));
    check(h.env.num_syms == lanes, "symbol reservations");
    check(h.env.num_types <= h.env.max_types, "type pool exhausted");
    check(h.env.data_size == sizeof(h.data), "data allocation total");
    check(h.limited_used > 128, "concurrent exhaustion was not latched");
    std::vector<bool> used(lanes), limited(32), linked(lanes);
    for (uint32_t i = 0; i < lanes; ++i) {
        if (h.errors[i])
            throw std::runtime_error("table publication check " + std::to_string(h.errors[i]));
        uint32_t off = h.offsets[i];
        check(off % 16 == 0 && off < sizeof(h.data) && !used[off / 16], "overlapping data");
        used[off / 16] = true;
        uint32_t small = h.limited[i];
        if (small != UINT32_MAX) {
            check(small % 4 == 0 && small < 128 && !limited[small / 4], "bad limited allocation");
            limited[small / 4] = true;
        }
        uint32_t id = h.pointers[i];
        check(id == h.types[TID_I32].ptr_tid && id < h.env.num_types &&
              h.types[id].kind == TY_PTR && h.types[id].base == TID_I32, "unpublished pointer type");
    }
    check(std::count(limited.begin(), limited.end(), true) == 32, "premature exhaustion");
    int32_t head = h.hash[7];
    for (uint32_t i = 0; i < lanes; ++i) {
        check(head >= 0 && uint32_t(head) < lanes && !linked[head], "broken hash chain");
        linked[head] = true;
        head = h.symbols[head].next_hash;
    }
    check(head == -1, "invalid hash tail");
    check(h.env.num_custom_secs == 4, "duplicate custom section");
    for (const auto& cs : h.sections)
        check(cs.align == 64 && cs.is_write, "lost section attributes");
    check(h.sections[0].name_off == 0x40000000u && h.sections[1].is_exec &&
          !h.sections[2].is_nobits && h.sections[3].is_nobits, "section flag merge");
    gpu::queue().single_task<CheckSectionLimit>([=] {
        tu_get_or_add_custom_sec(d->env, d->source, 0, 8, false, true, false, 4);
    });
    gpu::memcpy(&h, d, sizeof(h));
    check(h.env.num_custom_secs > h.env.max_custom_secs, "section exhaustion was not latched");
}

int main() {
    try {
        Fixture input = make_fixture();
        gpu::DeviceBuffer<Fixture> data;
        gpu::DeviceBuffer<int> status;
        auto* fixture = data.ensure(1);
        auto* output = status.ensure(1);
        gpu::memcpy(fixture, &input, sizeof(input));
        gpu::queue().single_task<TestTypeTraversal>([=] {
            int serial = test_serial_allocations();
            *output = serial ? 100 + serial : traverse(*fixture);
        });
        int result;
        gpu::memcpy(&result, output, sizeof(result));
        if (result) throw std::runtime_error("failed check " + std::to_string(result));
        test_concurrent_tables();
        puts("SYCL type traversal tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "SYCL type traversal test failed: %s\n", e.what());
        return 1;
    }
}
