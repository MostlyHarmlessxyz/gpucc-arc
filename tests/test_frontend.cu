#include "../src/compiler_api.hpp"
#include "../src/host_vfs.hpp"
#include <chrono>
#include <inttypes.h>
#include <stdexcept>

namespace {

template <class T>
std::vector<T> download(const T* src, size_t count) {
    if (!src) throw std::runtime_error("missing frontend output");
    std::vector<T> out(count);
#ifdef GPUCC_SYCL
    gpu::memcpy(out.data(), src, gpu::checked_bytes<T>(count));
#else
    CUDA_CHECK(cudaMemcpy(out.data(), src, gpu::checked_bytes<T>(count), cudaMemcpyDeviceToHost));
#endif
    return out;
}

void release(void* ptr) {
    if (!ptr) return;
#ifdef GPUCC_SYCL
    gpu::free(ptr);
#else
    CUDA_CHECK(cudaFree(ptr));
#endif
}

struct Batch {
    GpuVfs vfs{};
    TokenStreamSoA ts{};
    TuDesc* d_tus = nullptr;

    ~Batch() {
        gpu_frontend_release_cache();
        release(d_tus);
        release(ts.d_src);
        release(ts.d_kind);
        release(ts.d_off);
        release(ts.d_len);
        release(ts.d_val);
        release(ts.d_flags);
        release(ts.d_match);
        release(ts.d_depth);
        release(ts.d_line);
        HostVfsBuilder::free_gpu(vfs);
    }

    void upload_tus(const std::vector<int32_t>& ids) {
        std::vector<TuDesc> tus(ids.size());
        for (uint32_t t = 0; t < ids.size(); ++t) {
            tus[t].tu_id = t;
            tus[t].vfs_file_id = ids[t];
        }
        const size_t bytes = gpu::checked_bytes<TuDesc>(ids.size());
#ifdef GPUCC_SYCL
        d_tus = gpu::malloc_device<TuDesc>(ids.size());
        gpu::memcpy(d_tus, tus.data(), bytes);
#else
        CUDA_CHECK(cudaMalloc(&d_tus, bytes));
        CUDA_CHECK(cudaMemcpy(d_tus, tus.data(), bytes, cudaMemcpyHostToDevice));
#endif
    }
};

struct Counts {
    uint32_t top_braces = 0, unmatched = 0;
};

Counts verify(const Batch& batch, const std::vector<int32_t>& ids, bool dump_pp, bool dump_tokens) {
    const auto& ts = batch.ts;
    const uint32_t n = ts.total_tokens;
    if (!n || n > ts.cap_tokens || !ts.src_size || ts.src_size > ts.src_cap)
        throw std::runtime_error("invalid frontend buffer sizes");
    auto tus = download(batch.d_tus, ids.size());
    auto source = download(ts.d_src, ts.src_size);
    auto kind = download(ts.d_kind, n);
    auto off = download(ts.d_off, n);
    auto len = download(ts.d_len, n);
    auto match = download(ts.d_match, n);
    auto depth = download(ts.d_depth, n);
    std::vector<uint16_t> flags;
    std::vector<uint64_t> values;
    if (dump_tokens) {
        flags = download(ts.d_flags, n);
        values = download(ts.d_val, n);
    }
    Counts counts;
    size_t byte = 0, token = 0;
    for (size_t t = 0; t < tus.size(); ++t) {
        const TuDesc& tu = tus[t];
        const std::string where = "TU " + std::to_string(t);
        if (tu.error_code)
            throw std::runtime_error(where + " frontend error " + std::to_string(tu.error_code) +
                                     " at line " + std::to_string(tu.error_line) + " " +
                                     std::string(tu.error_msg, strnlen(tu.error_msg, sizeof(tu.error_msg))));
        const size_t byte_end = byte + tu.pp_len, tok_end = token + tu.tok_count;
        if (tu.tu_id != t || tu.vfs_file_id != ids[t] || !tu.pp_len || !tu.tok_count ||
            tu.pp_off != byte || byte_end > source.size() || tu.tok_start != token || tok_end > n)
            throw std::runtime_error(where + " invalid descriptor or buffer range");
        if (memchr(source.data() + byte, 0, tu.pp_len) != source.data() + byte_end - 1)
            throw std::runtime_error(where + " invalid preprocessed terminator");
        if (dump_tokens)
            printf("TU %u %u %u %u %u\n", tu.tu_id, tu.pp_off, tu.pp_len, tu.tok_start, tu.tok_count);
        int32_t level = 0;
        size_t next = byte;
        for (uint32_t i = tu.tok_start; i < tok_end; ++i) {
            const bool eof = i + 1 == tok_end;
            const size_t end = size_t(off[i]) + len[i];
            if (kind[i] >= TK_COUNT || !len[i] || off[i] < next || (kind[i] == TK_EOF) != eof ||
                (eof ? (len[i] != 1 || end != byte_end) : (end >= byte_end)))
                throw std::runtime_error(where + " invalid token span or kind at " + std::to_string(i));
            next = end;
            if (level != depth[i])
                throw std::runtime_error(where + " incorrect brace depth at " + std::to_string(i));
            const uint32_t j = match[i];
            if (kind[i] == TK_LBRACE || kind[i] == TK_RBRACE) {
                const bool open = kind[i] == TK_LBRACE;
                if (open && !level) ++counts.top_braces;
                if (j == UINT32_MAX) {
                    ++counts.unmatched;
                } else if (j < token || j >= tok_end || match[j] != i ||
                           (open ? (j <= i || kind[j] != TK_RBRACE || depth[j] != level + 1)
                                 : (j >= i || kind[j] != TK_LBRACE || depth[j] != level - 1))) {
                    throw std::runtime_error(where + " invalid brace pair at " + std::to_string(i));
                }
                level += open ? 1 : -1;
            } else if (j != UINT32_MAX) {
                throw std::runtime_error(where + " unexpected match at " + std::to_string(i));
            }
            if (dump_tokens) {
                // Only these four kinds have a defined value in the lexer.
                bool valued = kind[i] == TK_IDENT || kind[i] == TK_INT ||
                              kind[i] == TK_FLOAT || kind[i] == TK_CHAR;
                uint64_t value = valued ? values[i] : 0;
                printf("%u %u %u %u %u %016" PRIx64 " %d %u\n",
                       i, kind[i], off[i], len[i], flags[i], value, depth[i], j);
            }
        }
        if (dump_pp && fwrite(source.data() + byte, 1, tu.pp_len - 1, stdout) != tu.pp_len - 1)
            throw std::runtime_error("writing preprocessed source");
        token = tok_end;
        byte = byte_end;
    }
    if (token != n || byte != source.size())
        throw std::runtime_error("tokens or bytes beyond the last TU");
    return counts;
}

} // namespace

int main(int argc, char** argv) try {
    std::vector<std::string> files, incs, defs, forced;
    bool dump_pp = false, dump_tokens = false, nostdinc = false;
    uint32_t flags = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg.rfind("-I", 0) == 0) incs.push_back(arg.size() == 2 ? value() : arg.substr(2));
        else if (arg.rfind("-D", 0) == 0) defs.push_back(arg.size() == 2 ? value() : arg.substr(2));
        else if (arg == "-include") forced.push_back(value());
        else if (arg == "-nostdinc") nostdinc = true;
        else if (arg == "-funsigned-char") flags |= CF_UNSIGNED_CHAR;
        else if (arg == "--dump-pp") dump_pp = true;
        else if (arg == "--dump-tokens") dump_tokens = true;
        else if (arg[0] == '-') throw std::runtime_error("unknown option " + arg);
        else files.push_back(arg);
    }
    if (files.empty()) throw std::runtime_error("expected at least one input file");
#ifdef GPUCC_SYCL
    (void)gpu::queue();
#else
    CUDA_CHECK(cudaFree(nullptr));
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 49152));
#endif
    HostVfsBuilder builder;
    Batch batch;
    const char* inc_dir = getenv("GPUCC_INCLUDE_DIR");
    auto start = std::chrono::steady_clock::now();
    auto ids = builder.build_and_upload(files, incs, inc_dir ? inc_dir : "include", defs,
                                        batch.vfs, forced, nostdinc, flags);
    double vfs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (ids.size() != files.size()) throw std::runtime_error("invalid VFS file count");
    batch.upload_tus(ids);
    CompileProfile p{};
    gpu_run_frontend(batch.vfs, batch.d_tus, ids.size(), batch.ts, p);
    Counts counts = verify(batch, ids, dump_pp, dump_tokens);
    FILE* stats = dump_pp || dump_tokens ? stderr : stdout;
    fprintf(stats, "TUs=%zu VFS_files=%u VFS_MB=%.2f PP_MB=%.2f Tokens=%u TopBraces=%u Unmatched=%u\n",
            ids.size(), batch.vfs.num_files, batch.vfs.data_size / 1048576.0, batch.ts.src_size / 1048576.0,
            batch.ts.total_tokens, counts.top_braces, counts.unmatched);
    fprintf(stats, "Times: VFS+H2D=%.2fms | GPU_PP=%.2fms | GPU_DFA=%.2fms (%.1f GB/s) | "
                   "GPU_Tok=%.2fms | GPU_Idx=%.2fms | Total_GPU=%.2fms\n",
            vfs_ms, p.gpu_preprocess_ms, p.gpu_lex_dfa_ms,
            p.gpu_lex_dfa_ms > 0 ? batch.ts.src_size / 1e6 / p.gpu_lex_dfa_ms : 0,
            p.gpu_lex_tok_ms, p.gpu_struct_idx_ms,
            p.gpu_preprocess_ms + p.gpu_lex_dfa_ms + p.gpu_lex_tok_ms + p.gpu_struct_idx_ms);
    if (fflush(stdout) || ferror(stdout)) throw std::runtime_error("writing frontend output");
    return counts.unmatched ? 1 : 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_frontend: %s\n", e.what());
    return 1;
}
