#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include <stdexcept>

namespace {

using Strings = std::vector<std::string>;
using FileIds = std::vector<int32_t>;
bool dump_pp = false;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// All inputs, including angle includes, come from this private directory.
struct Project {
    std::string root;
    Project() {
        char path[] = "/tmp/gpucc-pp-XXXXXX";
        check(mkdtemp(path) != nullptr, "cannot create preprocessor fixture directory");
        root = path;
    }
    ~Project() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::string write(const std::string& name, const std::string& text) const {
        std::string path = root + "/" + name;
        fs::create_directories(fs::path(path).parent_path());
        std::ofstream out(path);
        out << text;
        out.close();
        check(out.good(), "cannot write " + path);
        return path;
    }
};

void copy_bytes(void* dst, const void* src, size_t bytes) {
#ifdef GPUCC_SYCL
    gpu::memcpy(dst, src, bytes);
#else
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
#endif
}

void release(void* p) {
#ifdef GPUCC_SYCL
    gpu::free(p);
#else
    if (p) CUDA_CHECK(cudaFree(p));
#endif
}

template <typename T>
struct Upload {
    T* ptr = nullptr;
    explicit Upload(const std::vector<T>& host) {
        if (host.empty()) return;
#ifdef GPUCC_SYCL
        ptr = gpu::malloc_device<T>(host.size());
#else
        CUDA_CHECK(cudaMalloc(&ptr, host.size() * sizeof(T)));
#endif
        copy_bytes(ptr, host.data(), host.size() * sizeof(T));
    }
    ~Upload() { release(ptr); }
};

enum class Mode { normal, save, refresh };

struct Batch {
    GpuVfs vfs{};
    MultiPchPlan plan;
    FileIds files;
    TokenStreamSoA stream{};

    Batch(const Project& project, const Strings& paths, const Strings& defs = {},
          const Strings& forced = {}, uint32_t max_pchs = 0) {
        HostVfsBuilder builder;
        files = builder.build_host(paths, {project.root + "/inc"}, project.root, defs,
                                   forced, true, CF_NONE, false, &plan, max_pchs);
        check(files.size() == paths.size(), "VFS input count");
        builder.upload_to_gpu(vfs);
        check(vfs.num_force_inc == forced.size(), "missing forced header");
        check(vfs.d_paths == vfs.d_data + builder.off_paths &&
              vfs.d_predefs == vfs.d_data + builder.off_predefs &&
              (char*)vfs.d_files == vfs.d_data + builder.off_files, "split VFS upload slab");
    }
    ~Batch() {
        pp_invalidate_cache();
        release(stream.d_src);
        HostVfsBuilder::free_gpu(vfs);
    }

    Strings run(const std::string& label, Mode mode = Mode::normal,
                const std::vector<int8_t>& pch_ids = {}) {
        const FileIds& ids = mode == Mode::normal ? files : plan.synth_fids;
        check(!ids.empty() && (pch_ids.empty() || pch_ids.size() == ids.size()), label + ": TU count");
        std::vector<TuDesc> tus(ids.size());
        for (uint32_t i = 0; i < ids.size(); ++i) {
            tus[i].tu_id = i;
            tus[i].vfs_file_id = ids[i];
        }
        Upload<TuDesc> device(tus);
        Upload<int8_t> mapping(pch_ids);
        double ms = 0;
        if (mode == Mode::refresh)
            run_gpu_pp_refresh_pch_states(vfs, device.ptr, tus.size(), ms);
        else
            run_gpu_preprocessor(vfs, device.ptr, tus.size(), stream, ms, mode == Mode::save, mapping.ptr);
        copy_bytes(tus.data(), device.ptr, tus.size() * sizeof(TuDesc));
        for (const auto& tu : tus)
            check(!tu.error_code, label + " TU " + std::to_string(tu.tu_id) + " preprocessing error " +
                  std::to_string(tu.error_code) + " at line " + std::to_string(tu.error_line) +
                  ": " + std::string(tu.error_msg, strnlen(tu.error_msg, sizeof(tu.error_msg))));
        if (mode == Mode::refresh) return {};

        check(stream.d_src && stream.src_size <= stream.src_cap, label + ": invalid source buffer");
        std::vector<char> bytes(stream.src_size);
        copy_bytes(bytes.data(), stream.d_src, bytes.size());
        Strings result;
        size_t offset = 0;
        for (const auto& tu : tus) {
            const std::string where = label + " TU " + std::to_string(result.size());
            check(tu.tu_id == result.size() && tu.vfs_file_id == ids[result.size()], where + ": ID changed");
            check(tu.pp_off == offset && tu.pp_len && offset + tu.pp_len <= bytes.size(),
                  where + ": invalid source range");
            const char* src = bytes.data() + offset;
            check(memchr(src, 0, tu.pp_len) == src + tu.pp_len - 1, where + ": invalid terminator");
            result.emplace_back(src, tu.pp_len - 1);
            if (dump_pp) {
                // Deterministic records include the final NUL and every whitespace byte.
                printf("%s %u %u %u\n", label.c_str(), tu.tu_id, tu.pp_off, tu.pp_len);
                check(fwrite(src, 1, tu.pp_len, stdout) == tu.pp_len, "writing preprocessor dump");
            }
            offset += tu.pp_len;
        }
        check(offset == stream.src_size, label + ": unclaimed output bytes");
        return result;
    }
};

// Ignore spacing around tokens for semantic checks, preserving stringified text.
void expect(const std::string& actual, const std::string& expected, const std::string& where) {
    std::string result;
    bool quoted = false, space = false;
    for (char c : actual) {
        if (!quoted && is_space_ch(c)) {
            space = true;
            continue;
        }
        if (space && !result.empty() && is_ident_cont_ch(result.back()) && is_ident_cont_ch(c))
            result += ' ';
        space = false;
        if (c == '"') quoted = !quoted;
        result += c;
    }
    check(result == expected, where + ": expected " + expected + ", got " + result.substr(0, 512));
}

void test_small() {
    Project p;
    const std::string forced = p.write("forced.h", "#define FORCE 5\nint forced = FORCE;\n");
    p.write("inc/sub/leaf.h", "#pragma once\n#define LEAF 31\nint leaf = LEAF;\n");
    p.write("inc/outer.h", "#ifndef OUTER_H\n#define OUTER_H\n#include \"sub/leaf.h\"\n"
                         "int outer = CLI;\n#endif\n");
    Strings paths = {
        p.write("macros.c", "#include <outer.h>\n#include <outer.h>\n#include <sub/leaf.h>\n"
                            "#define CAT(a,b) a ## b\n#define STR(x) #x\n"
                            "#define SUM(a,b) ((a) + \\\n (b))\n"
                            "int CAT(val,ue) = SUM(LEAF, FORCE);\n"
                            "const char *name = STR(alpha + beta);\n"),
        p.write("if.c", "#define LOCAL 4\n#if defined(MISSING)\nwrong_1\n"
                        "#elif defined(ENABLED) && CLI == 7 && (LOCAL << 1) == 8\n"
                        "#ifndef LEAF\nint branch = ENABLED;\n#endif\n"
                        "#else\nwrong_2\n#endif\n#undef LOCAL\n"
                        "#ifdef LOCAL\nwrong_3\n#else\nint other = CLI;\n#endif\n"),
        p.write("continuation.c", "#define ID(x) x\nint conditional = ID(\n"
                                  "#if ENABLED\nFORCE\n#else\n0\n#endif\n);\n")
    };
    Batch batch(p, paths, {"ENABLED", "CLI=7"}, {forced});
    Strings out = batch.run("small");
    expect(out[0], "int forced=5;int leaf=31;int outer=7;int value=((31)+(5));"
                   "const char*name=\"alpha + beta\";", "nested headers and macros");
    expect(out[1], "int forced=5;int branch=1;int other=7;", "conditional directives and isolation");
    expect(out[2], "int forced=5;int conditional=5;", "directives inside a macro call");
    check(batch.run("warm") == out, "warm preprocessing changed bytes");
#ifdef GPUCC_SYCL
    if (!dump_pp) {
        // All requests use the same uploaded files and the same wave size.
        // An ID permutation or duplicate still changes the macro epochs.
        const auto saved = batch.files;
        batch.files = {saved[2], saved[1], saved[0]};
        check(batch.run("reordered") == Strings{out[2], out[1], out[0]}, "reordered file IDs");
        batch.files = {saved[1], saved[1], saved[0]};
        check(batch.run("duplicates") == Strings{out[1], out[1], out[0]}, "duplicate file IDs");
        batch.files = saved;
        check(batch.run("restored") == out, "original file order");
    }
#endif
    pp_invalidate_cache();
    check(batch.run("cold") == out, "cache invalidation changed bytes");

    // Reuse the same slab, file count and predefine length. Without invalidation
    // the cached forced-header template still expands FORCE to 5.
    VfsFileEntry entry{};
    copy_bytes(&entry, batch.vfs.d_files + batch.vfs.force_inc_fids[0], sizeof(entry));
    const std::string edited = "#define FORCE 6\nint forced = FORCE;\n";
    check(entry.data_len == edited.size() + 1, "forced header size including VFS newline changed");
    copy_bytes(batch.vfs.d_data + entry.data_off, edited.data(), edited.size());
    pp_invalidate_cache();
    Strings updated = batch.run("edited");
    expect(updated[0], "int forced=6;int leaf=31;int outer=7;int value=((31)+(6));"
                       "const char*name=\"alpha + beta\";", "invalidated template");
    expect(updated[1], "int forced=6;int branch=1;int other=7;", "invalidated branch");
    expect(updated[2], "int forced=6;int conditional=6;", "invalidated argument");
}

void test_pch() {
    Project p;
    // Two independent guarded closures, each over 96 KiB and used by 16 TUs.
    auto header = [&](const std::string& group, const std::string& value) {
        // Break the planner's size tie so readdir order cannot affect dump order.
        const std::string pad = "/*" + std::string(group == "a" ? 102400 : 103424, 'x') + "*/\n";
        p.write(group + ".h", "#ifndef GUARD_" + group + "\n#define GUARD_" + group + "\n" +
                pad + "#define VALUE " + value + "\n#define ADD(x) ((x)+VALUE)\n"
                "int marker_" + group + " = VALUE;\n#endif\n");
    };
    auto source = [&](int i, int n) {
        return p.write(std::to_string(i) + ".c", std::string("#include \"") + (i % 2 ? "b" : "a") +
                       ".h\"\nint result = ADD(" + std::to_string(n) + ");\n");
    };
    header("a", "37");
    header("b", "53");
    Strings paths;
    for (int i = 0; i < 32; ++i) paths.push_back(source(i, i));
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 1) source(0, 999);     // New source offsets, same headers.
        if (pass == 2) header("a", "71");  // Equal-size header edit must replace the saved definition.
        Batch batch(p, paths, {}, {}, 2);
        const auto& ids = batch.plan.tu_pch_id;
        check(batch.plan.synth_fids.size() == 2 && ids.size() == paths.size(), "expected two PCHs");
        check(ids[0] != ids[1], "PCH groups merged");
        for (size_t i = 0; i < ids.size(); ++i)
            check(ids[i] >= 0 && ids[i] < 2 && ids[i] == ids[i % 2], "invalid PCH assignment");
        const std::string label = "pch-" + std::to_string(pass);
        Strings markers = {"int marker_a=" + std::string(pass == 2 ? "71" : "37") + ";", "int marker_b=53;"};
        if (pass == 1) {
            batch.run(label + "-refresh", Mode::refresh);
        } else {
            Strings saved = batch.run(label + "-save", Mode::save);
            for (int g = 0; g < 2; ++g) expect(saved[ids[g]], markers[g], label + " header");
        }
        Strings tails = batch.run(label + "-tails", Mode::normal, ids);
#ifdef GPUCC_SYCL
        if (!dump_pp) {
            check(batch.run(label + "-warm", Mode::normal, ids) == tails, "repeated PCH mapping");
            auto partial = ids;
            partial[0] = -1;
            auto mixed = batch.run(label + "-mixed", Mode::normal, partial);
            check(mixed[0] != tails[0] && mixed[1] == tails[1], "changed PCH mapping");
            check(batch.run(label + "-mapped", Mode::normal, ids) == tails, "restored PCH mapping");
            batch.run(label + "-refresh-again", Mode::refresh);
            check(batch.run(label + "-after-refresh", Mode::normal, ids) == tails, "PCH refresh");
        }
#endif
        Strings full = batch.run(label + "-full");
        for (size_t i = 0; i < ids.size(); ++i) {
            std::string value = i % 2 ? "53" : (pass == 2 ? "71" : "37");
            std::string arg = std::to_string(pass && i == 0 ? 999 : i);
            std::string tail = "int result=((" + arg + ")+" + value + ");";
            std::string where = label + " TU " + std::to_string(i);
            expect(tails[i], tail, where + " cloned");
            expect(full[i], markers[i % 2] + tail, where + " unshared");
        }
    }
}

// __LINE__ crosses a 256-byte DFA chunk in a gap over 4096 bytes. If this
// gap is incorrectly flagged for raw copy, the builtin reaches the lexer.
void test_boundary() {
    Project p;
    std::string src = "int line = ";
    src.resize(252, ' ');
    src += "__LINE__;\n" + std::string(5000, ' ') + "\n";
    Batch batch(p, {p.write("boundary.c", src)});
    expect(batch.run("boundary")[0], "int line=1;", "split builtin");
}

void test_recovery() {
    Project p;
    const auto ok = p.write("ok.c", "#if 0\n#include \"missing.h\"\n#endif\nint ok;\n");
    Batch batch(p, {ok, p.write("bad.c", "#include \"missing.h\"\n")});
    try {
        batch.run("missing");
        throw std::runtime_error("accepted unresolved active include");
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        check(message.find("TU 1") != std::string::npos && message.find("include") != std::string::npos,
              "missing include diagnostic: " + message);
    }
    batch.files.resize(1);
    expect(batch.run("recovered")[0], "int ok;", "recovery after failed batch");
}

// The original CUDA forced-header pass silently discarded chunks beyond 8 MiB.
void test_overflow() {
    Project p;
    std::string header = "#define BLOCK \"" + std::string(1024, 'x') + "\"\n"
                         "static const char payload[] =\n";
    for (int i = 0; i < 36; ++i) {
        header += "#if 1\n";
        for (int j = 0; j < 256; ++j) header += "BLOCK\n";
        header += "#endif\n";
    }
    Batch batch(p, {p.write("large.c", "int after = 9;\n")}, {}, {p.write("large.h", header + ";\n")});
    const Strings out = batch.run("overflow");
    const auto count = std::count(out[0].begin(), out[0].end(), 'x');
    check(count == 9 * 1024 * 1024, "forced-header expansion truncated (expected 9 MiB of payload, got " +
          std::to_string(count) + " bytes)");
    check(out[0].find("int after") != std::string::npos, "missing source after forced header");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool small = false, overflow = false, boundary = false, recovery = false;
        for (int i = 1; i < argc; ++i) {
            std::string opt = argv[i];
            if (opt == "--dump-pp") dump_pp = true;
            else if (opt == "--small") small = true;
            else if (opt == "--check-overflow") overflow = true;
            else if (opt == "--check-boundary") boundary = true;
            else if (opt == "--check-recovery") recovery = true;
            else throw std::runtime_error("unknown option " + opt);
        }
#ifndef GPUCC_SYCL
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 49152));
#endif
        if (boundary) test_boundary();
        if (overflow) test_overflow();
        if (recovery) test_recovery();
        if (!boundary && !overflow && !recovery) {
            test_small();
            if (!small) test_pch();
        }
        pp_release_cache();
        if (dump_pp) check(fflush(stdout) == 0, "flushing preprocessor dump");
        else puts("preprocessor tests passed");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "test_preprocess: %s\n", e.what());
        return 1;
    }
}
