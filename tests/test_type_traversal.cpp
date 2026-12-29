#include "../src/gpu_types.cuh"
#include <cstdio>
#include <stdexcept>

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

int main() {
    try {
        Fixture input = make_fixture();
        gpu::DeviceBuffer<Fixture> data;
        gpu::DeviceBuffer<int> status;
        auto* fixture = data.ensure(1);
        auto* output = status.ensure(1);
        gpu::memcpy(fixture, &input, sizeof(input));
        gpu::queue().single_task<TestTypeTraversal>([=] { *output = traverse(*fixture); });
        int result;
        gpu::memcpy(&result, output, sizeof(result));
        if (result) throw std::runtime_error("failed check " + std::to_string(result));
        puts("SYCL type traversal tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "SYCL type traversal test failed: %s\n", e.what());
        return 1;
    }
}
