#include "../src/gpu_reach_sycl.hpp"

namespace {

template <class T>
T* upload(gpu::DeviceBuffer<T>& d, const std::vector<T>& values) {
    gpu::memcpy(d.ensure(values.size()), values.data(), values.size() * sizeof(T));
    return d.data();
}

struct Tokens {
    std::vector<char> src;
    std::vector<uint8_t> kind;
    std::vector<uint32_t> off, len;
    std::vector<uint64_t> val;
    gpu::DeviceBuffer<char> d_src;
    gpu::DeviceBuffer<uint8_t> d_kind;
    gpu::DeviceBuffer<uint32_t> d_off, d_len;
    gpu::DeviceBuffer<uint64_t> d_val;

    uint32_t name(const std::string& text) {
        uint32_t start = src.size();
        src.insert(src.end(), text.begin(), text.end());
        return start;
    }

    void token(uint8_t k, const std::string& text = {}) {
        kind.push_back(k);
        off.push_back(name(text));
        len.push_back(text.size());
        val.push_back(k == TK_IDENT ? fnv1a_hash(text.data(), text.size()) : 0);
    }

    void call(const std::string& text) {
        token(TK_IDENT, text);
        token(TK_LPAREN);
        token(TK_RPAREN);
    }

    TokenStreamSoA stream() {
        TokenStreamSoA ts{};
        ts.d_src = upload(d_src, src);
        ts.d_kind = upload(d_kind, kind);
        ts.d_off = upload(d_off, off);
        ts.d_len = upload(d_len, len);
        ts.d_val = upload(d_val, val);
        ts.src_size = ts.src_cap = src.size();
        ts.total_tokens = ts.cap_tokens = kind.size();
        return ts;
    }
};

struct Batch {
    static constexpr uint32_t job_cap = 555, sym_cap = 561;
    uint32_t n;
    Tokens wave, pch;
    std::vector<SymRec> syms, expected;
    std::vector<FuncJob> raw, live;
    std::vector<int32_t> hashes;
    std::vector<uint32_t> counts;
    std::vector<TuDesc> tus;
    std::vector<TuEnv> envs;

    explicit Batch(uint32_t n) : n(n), syms(n * sym_cap), expected(syms), raw(n * job_cap),
            hashes(n * TU_SYM_HASH_CAP, -1), counts(n + 1), tus(n), envs(n) {
        for (uint32_t t = 0; t < n; ++t) {
            tus[t].tu_id = t;
            tus[t].error_code = -7;
            tus[t].func_start = tus[t].func_count = UINT32_MAX;
            envs[t].max_syms = sym_cap;
            envs[t].num_syms = 1; // job indices differ from symbol indices
        }
    }

    template <class Body>
    void add(uint32_t t, const std::string& name, uint32_t flags, bool keep, Body body,
             uint8_t initial_ref = 0, bool taken = false) {
        Tokens& tokens = (flags & 256u) ? pch : wave;
        uint32_t sid = envs[t].num_syms++;
        auto& sym = syms.at(t * sym_cap + sid);
        sym.name_hash = fnv1a_hash(name.data(), name.size());
        sym.name_off = tokens.name(name) | ((flags & 256u) ? 0x40000000u : 0u);
        sym.name_len = name.size();
        sym.kind = SYM_FUNC;
        sym.linkage = flags & 1u ? LINK_STATIC : LINK_GLOBAL;
        sym.section = SEC_TEXT;
        sym.is_defined = 1;
        sym.is_referenced = initial_ref;
        sym.is_weak = 1; // a byte adjacent to is_referenced
        sym.type_id = 900 + sid;
        auto& head = hashes[t * TU_SYM_HASH_CAP + (sym.name_hash & (TU_SYM_HASH_CAP - 1))];
        sym.next_hash = head;
        head = sid;
        auto& want = expected[t * sym_cap + sid];
        want = sym;
        if (taken) want.is_referenced = 1;
        if (!keep) {
            want.linkage = LINK_LOCAL;
            want.is_defined = 0;
        }

        auto& job = raw.at(t * job_cap + counts[t]++);
        job.tu_id = t;
        job.sym_id = sid;
        job.type_id = sid % 2 ? sym.type_id : 0;
        job.func_flags = flags;
        job.body_start = tokens.kind.size();
        tokens.token(TK_LBRACE);
        body(tokens);
        tokens.token(TK_RBRACE);
        job.body_end = tokens.kind.size() - 1;
        job.tok_len = job.body_end - job.body_start + 1;
        if (keep) {
            live.push_back(job);
            live.back().type_id = sym.type_id;
        }
    }

    void check() {
        auto ts = wave.stream(), pts = pch.stream();
        gpu::DeviceBuffer<TuDesc> dt;
        gpu::DeviceBuffer<TuEnv> de;
        gpu::DeviceBuffer<SymRec> ds;
        gpu::DeviceBuffer<FuncJob> dr, jobs;
        gpu::DeviceBuffer<uint32_t> dc;
        gpu::DeviceBuffer<int32_t> dh;
        upload(ds, syms);
        upload(dh, hashes);
        for (uint32_t t = 0; t < n; ++t) {
            envs[t].syms = ds.data() + t * sym_cap;
            envs[t].sym_hash = dh.data() + t * TU_SYM_HASH_CAP;
            envs[t].wave_src = ts.d_src;
            envs[t].pch_src = pts.d_src;
        }
        gpu::KernelTimer timer;
        uint32_t count = gpu::compact_live(ts, pts, upload(dt, tus), upload(de, envs), n, sym_cap,
                                           upload(dr, raw), upload(dc, counts), job_cap, jobs);
        if (count != live.size()) throw std::runtime_error("live count " + std::to_string(count) +
                                                           ", expected " + std::to_string(live.size()));
        if (!(timer.finish() > 0)) throw std::runtime_error("missing reachability events");
        std::vector<TuDesc> actual(n);
        gpu::memcpy(actual.data(), dt.data(), n * sizeof(TuDesc));
        uint32_t end = 0;
        for (uint32_t t = 0; t < n; ++t) {
            uint32_t start = end;
            while (end < count && live[end].tu_id == t) ++end;
            if (actual[t].func_start != start || actual[t].func_count != end - start ||
                actual[t].tu_id != t || actual[t].error_code != -7)
                throw std::runtime_error("descriptor mismatch TU " + std::to_string(t));
        }
        std::vector<FuncJob> out(count);
        gpu::memcpy(out.data(), jobs.data(), count * sizeof(FuncJob));
        for (uint32_t i = 0; i < count; ++i)
            if (std::memcmp(&out[i], &live[i], sizeof(FuncJob)))
                throw std::runtime_error("job mismatch " + std::to_string(i));
        std::vector<SymRec> symbols(syms.size());
        gpu::memcpy(symbols.data(), ds.data(), symbols.size() * sizeof(SymRec));
        for (size_t i = 0; i < symbols.size(); ++i)
            if (std::memcmp(&symbols[i], &expected[i], sizeof(SymRec)))
                throw std::runtime_error("symbol mismatch TU " + std::to_string(i / sym_cap) +
                                         ", symbol " + std::to_string(i % sym_cap));
    }
};

void empty(Tokens&) {}

void graphs() {
    Batch b(5);
    for (int i = 0; i < 99; ++i) {
        b.add(0, "f" + std::to_string(i), i ? 1 : 0, true, [=](Tokens& s) {
            s.call("f" + std::to_string(i));
            s.call("f" + std::to_string(i == 98 ? 46 : i + 1));
        });
    }
    b.add(0, "unused", 1, false, [](Tokens& s) { s.call("other"); });
    b.add(0, "other", 1, false, [](Tokens& s) { s.call("unused"); });
    // TU 1 has no jobs, TU 2 has no roots. Reuse names across TU boundaries.
    b.add(2, "f1", 1, false, [](Tokens& s) { s.call("f1"); });
    b.add(3, "f1", 257, true, [](Tokens& s) { s.call("wave"); });
    b.add(3, "wave", 1, true, [](Tokens& s) { s.call("f1"); });
    b.add(3, "root", 0, true, [](Tokens& s) {
        s.call("f1");
        s.token(TK_DOT); s.call("member");
        s.token(TK_ARROW); s.call("field");
        for (int i = 0; i < 256; ++i) s.token(TK_SEMI);
        s.call("only");
        s.token(TK_BUILTIN_MEMCPY); s.token(TK_BUILTIN_MEMSET);
        s.token(TK_BUILTIN_MEMMOVE); s.token(TK_BUILTIN_MEMCMP); s.token(TK_BUILTIN_STRLEN);
    });
    b.add(3, "member", 1, false, empty);
    b.add(3, "field", 1, false, empty);
    b.add(3, "only", 3, false, [](Tokens& s) { s.call("under"); });
    b.add(3, "under", 1, true, empty);
    for (const char* name : {"memcpy", "memset", "memmove", "memcmp", "strlen"})
        b.add(3, name, 1, true, empty);
    b.add(3, "init", 1, true, [](Tokens& s) { s.call("from_init"); }, 4);
    b.add(3, "from_init", 1, true, empty);
    // Multiple producers racing to mark the same inline-only helper. The
    // final non-call reference must survive even after it is already live.
    for (int i = 0; i < 549; ++i) {
        b.add(4, "r" + std::to_string(i), i % 3 == 0 ? 1 : 0, i % 3 != 0,
              [](Tokens& s) { s.call("target"); s.token(TK_IDENT, "target"); });
    }
    b.add(4, "target", 3, true, empty, 0, true);
    b.check();
}

void redefinition() {
    Batch b(1);
    b.add(0, "unused", 1, false, empty);
    b.add(0, "f", 0, true, empty);
    // The PCH contains an extern inline copy of f. The later body in
    // this TU shares its symbol and supersedes it in declaration order.
    b.raw[2] = b.raw[1];
    b.raw[1].func_flags = 257;
    b.pch.token(TK_LBRACE);
    b.pch.call("unused");
    b.pch.token(TK_RBRACE);
    b.raw[1].body_start = 0;
    b.raw[1].body_end = 4;
    b.raw[1].tok_len = 5;
    ++b.counts[0];
    b.add(0, "root", 0, true, [](Tokens& s) { s.call("f"); });
    b.check();
}

void alias_targets() {
    Batch b(1);
    b.add(0, "target", 1, true, [](Tokens& s) { s.call("child"); });
    b.add(0, "child", 1, true, empty);
    b.add(0, "renamed", 257, true, empty);
    b.add(0, "dead", 1, false, empty);
    b.syms[3].asm_name_off = b.pch.name("public_name") | 0x40000000u;
    b.syms[3].asm_name_len = 11;
    b.expected[3] = b.syms[3];
    // Neither function has a C caller. The only uses are alias attributes
    // naming the C identifier and the PCH function's assembly name.
    auto alias = [&](std::string name, std::string target, uint32_t sid) {
        uint32_t index = b.envs[0].num_syms++;
        auto& sym = b.syms[index];
        sym.kind = SYM_FUNC;
        sym.linkage = LINK_GLOBAL;
        sym.is_alias = sym.is_defined = 1;
        sym.name_off = b.wave.name(name);
        sym.name_len = name.size();
        sym.name_hash = fnv1a_hash(name.data(), name.size());
        sym.alias_off = b.wave.name(target);
        sym.alias_len = target.size();
        auto& head = b.hashes[sym.name_hash & (TU_SYM_HASH_CAP - 1)];
        sym.next_hash = head;
        head = index;
        b.expected[index] = sym;
        b.expected[sid].is_referenced |= 4;
    };
    alias("exported", "target", 1);
    alias("also_exported", "target", 1);
    alias("wrapped", "public_name", 3);
    b.check();
}

void reuse_scratch() {
    Batch b(2);
    b.add(0, "entry", 0, true, [](Tokens& s) { s.call("helper"); });
    b.add(0, "helper", 1, true, [](Tokens&) {});
    b.add(0, "dead", 1, false, [](Tokens&) {});
    b.add(1, "main", 0, true, [](Tokens&) {});
    auto ts = b.wave.stream(), pts = b.pch.stream();
    gpu::DeviceBuffer<TuDesc> dt;
    gpu::DeviceBuffer<TuEnv> de;
    gpu::DeviceBuffer<SymRec> ds;
    gpu::DeviceBuffer<FuncJob> dr, jobs;
    gpu::DeviceBuffer<uint32_t> dc;
    gpu::DeviceBuffer<int32_t> dh;
    auto* d_syms = upload(ds, b.syms);
    auto* d_hashes = upload(dh, b.hashes);
    for (uint32_t t = 0; t < b.n; ++t) {
        b.envs[t].syms = d_syms + size_t(t) * Batch::sym_cap;
        b.envs[t].sym_hash = d_hashes + size_t(t) * TU_SYM_HASH_CAP;
    }
    auto* tus = upload(dt, b.tus);
    auto* envs = upload(de, b.envs);
    auto* raw = upload(dr, b.raw);
    auto* counts = upload(dc, b.counts);
    gpu::ReachScratch scratch;
    uint32_t first = gpu::compact_live(ts, pts, tus, envs, b.n, Batch::sym_cap,
                                       raw, counts, Batch::job_cap, jobs, scratch);
    if (first != b.live.size()) throw std::runtime_error("unexpected first reachability count");
    upload(dt, b.tus);
    upload(ds, b.syms);
    const auto before = gpu::allocation_stats();
    uint32_t second = gpu::compact_live(ts, pts, tus, envs, b.n, Batch::sym_cap,
                                        raw, counts, Batch::job_cap, jobs, scratch);
    const auto after = gpu::allocation_stats();
    if (second != first) throw std::runtime_error("unexpected second reachability count");
    if (after.allocations != before.allocations || after.releases != before.releases)
        throw std::runtime_error("steady-state reachability performed USM allocations or releases");
}

} // namespace

int main() try {
    gpu::DeviceBuffer<FuncJob> out;
    if (gpu::compact_live({}, {}, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, out))
        throw std::runtime_error("empty batch has live jobs");
    Batch(2).check();
    Batch dead(1);
    dead.add(0, "f", 1, false, [](Tokens& s) { s.call("f"); });
    dead.check();
    redefinition();
    alias_targets();
    graphs();
    reuse_scratch();
    puts("SYCL reachability tests passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_reach: %s\n", e.what());
    return 1;
}
