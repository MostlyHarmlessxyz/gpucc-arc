#include "../src/gpu_struct_index.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Kinds = std::vector<uint8_t>;

template <class T>
struct DeviceArray {
    T* data = nullptr;
    size_t bytes;

    explicit DeviceArray(const std::vector<T>& input) : bytes(input.size() * sizeof(T)) {
#ifdef GPUCC_SYCL
        data = gpu::malloc_device<T>(input.size());
        gpu::memcpy(data, input.data(), bytes);
#else
        CUDA_CHECK(cudaMalloc(&data, bytes));
        CUDA_CHECK(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
#endif
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    void read(std::vector<T>& output) const {
#ifdef GPUCC_SYCL
        gpu::memcpy(output.data(), data, bytes);
#else
        CUDA_CHECK(cudaMemcpy(output.data(), data, bytes, cudaMemcpyDeviceToHost));
#endif
    }
    ~DeviceArray() {
#ifdef GPUCC_SYCL
        gpu::free(data);
#else
        CUDA_CHECK(cudaFree(data));
#endif
    }
};

void run(const std::string& label, const Kinds& kinds) {
    const uint32_t n = kinds.size();
    const uint32_t count = std::count(kinds.begin(), kinds.end(), TK_EOF);
    if (!n || !count) throw std::runtime_error("fixture missing EOF");

    // Record signed depth before each token. On malformed input the original
    // indexer clamps only the pairing level, preserving negative depths.
    std::vector<int32_t> expected_depth(n);
    std::vector<uint32_t> expected_match(n, UINT32_MAX), last_open, starts{0};
    int32_t depth = 0;
    for (uint32_t i = 0; i < n; ++i) {
        expected_depth[i] = depth;
        if (kinds[i] == TK_EOF) {
            starts.push_back(i + 1);
            last_open.clear();
            depth = 0;
        } else if (kinds[i] == TK_LBRACE || kinds[i] == TK_RBRACE) {
            const bool opening = kinds[i] == TK_LBRACE;
            if (!opening) --depth;
            const size_t level = depth < 0 ? 0 : depth;
            if (last_open.size() <= level) last_open.resize(level + 1, UINT32_MAX);
            uint32_t& prev = last_open[level];
            if (opening) {
                prev = i;
                ++depth;
            } else if (prev != UINT32_MAX) {
                expected_match[i] = prev;
                expected_match[prev] = i;
                prev = UINT32_MAX;
            }
        }
    }

    std::vector<TuDesc> tus(count);
    for (uint32_t t = 0; t < count; ++t) {
        tus[t].tu_id = t;
        tus[t].vfs_file_id = 100 + t;
        tus[t].tok_start = tus[t].tok_count = UINT32_MAX;
        tus[t].error_code = t == 0 ? -7 : 0;
    }
    // Poison both result arrays and guard their partial final vector.
    constexpr int32_t poison = 0x51515151;
    std::vector<int32_t> depths(n + 16, poison);
    std::vector<uint32_t> matches(n + 16, poison);
    DeviceArray<TuDesc> d_tus(tus);
    DeviceArray<uint8_t> d_kinds(kinds);
    DeviceArray<int32_t> d_depths(depths);
    DeviceArray<uint32_t> d_matches(matches);
    TokenStreamSoA ts{};
    ts.total_tokens = ts.cap_tokens = n;
    ts.d_kind = d_kinds.data;
    ts.d_depth = d_depths.data;
    ts.d_match = d_matches.data;
    double ms = -1;
    if (kinds.back() != TK_EOF) {
        try {
            run_gpu_structural_indexer(ts, d_tus.data, count, ms);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("EOF") != std::string::npos) return;
            throw;
        }
        throw std::runtime_error("accepted tokens after the last EOF");
    }
    run_gpu_structural_indexer(ts, d_tus.data, count, ms);
    d_tus.read(tus);
    d_depths.read(depths);
    d_matches.read(matches);
    if (!(ms >= 0) || ts.total_tokens != n) throw std::runtime_error(label + " invalid stream metadata");
    for (uint32_t t = 0; t < count; ++t) {
        const TuDesc& tu = tus[t];
        if (tu.tu_id != t || tu.vfs_file_id != int32_t(100 + t) ||
            tu.error_code != (t == 0 ? -7 : 0) || tu.tok_start != starts[t] ||
            tu.tok_count != starts[t + 1] - starts[t])
            throw std::runtime_error(label + " invalid descriptor for TU " + std::to_string(t));
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (depths[i] != expected_depth[i] || matches[i] != expected_match[i]) {
            fprintf(stderr, "%s token %u kind %u expected depth %d match %u, got depth %d match %u\n",
                    label.c_str(), i, kinds[i], expected_depth[i], expected_match[i], depths[i], matches[i]);
            throw std::runtime_error("structural index mismatch");
        }
    }
    for (size_t i = n; i < depths.size(); ++i)
        if (depths[i] != poison || matches[i] != poison)
            throw std::runtime_error(label + " wrote past logical end");
}

Kinds nested(size_t count) {
    Kinds kinds(count, TK_LBRACE);
    kinds.push_back(TK_IDENT);
    kinds.insert(kinds.end(), count, TK_RBRACE);
    kinds.push_back(TK_EOF);
    return kinds;
}

Kinds boundaries() {
    Kinds kinds(15, TK_IDENT);
    kinds.insert(kinds.end(), {TK_LBRACE, TK_RBRACE});
    kinds.resize(4095, TK_INT);
    kinds.insert(kinds.end(), {TK_LBRACE, TK_RBRACE});
    // EOF on the last token of one tile and the first token of the next.
    kinds.resize(8191, TK_IDENT);
    kinds.insert(kinds.end(), {TK_EOF, TK_EOF, TK_LBRACE, TK_EOF, TK_RBRACE, TK_EOF});
    // Many equal sort keys and an outer pair spanning multiple tiles.
    kinds.push_back(TK_LBRACE);
    for (int i = 0; i < 8193; ++i)
        kinds.insert(kinds.end(), {TK_LBRACE, TK_LBRACE, TK_RBRACE, TK_RBRACE});
    kinds.insert(kinds.end(), {TK_RBRACE, TK_EOF});
    return kinds;
}

Kinds many_tus() {
    // TU 0 and TU 65536 would collide if the TU id were truncated. The
    // nested TU also forces more than 32 bits for the combined sort key.
    Kinds kinds{TK_LBRACE, TK_EOF};
    auto deep = nested(32769);
    kinds.insert(kinds.end(), deep.begin(), deep.end());
    kinds.insert(kinds.end(), 65534, TK_EOF);
    kinds.insert(kinds.end(), {TK_RBRACE, TK_LBRACE, TK_RBRACE, TK_EOF});
    return kinds;
}

} // namespace

int main() try {
    TokenStreamSoA empty{};
    double ms = -1;
    run_gpu_structural_indexer(empty, nullptr, 0, ms);
    if (ms != 0) throw std::runtime_error("empty stream should require no GPU work");
    run("no braces", {TK_LPAREN, TK_LBRACK, TK_RBRACK, TK_RPAREN, TK_EOF});
    run("single unmatched", {TK_LBRACE, TK_EOF});
    run("unmatched across TUs", {TK_LBRACE, TK_LBRACE, TK_RBRACE, TK_EOF,
                                  TK_RBRACE, TK_IDENT, TK_LBRACE, TK_LBRACE, TK_RBRACE,
                                  TK_RBRACE, TK_EOF, TK_LBRACE, TK_RBRACE, TK_EOF});
    run("vector and tile crossings", boundaries());
    run("deep nesting", nested(65536));
    run("wide depth", nested(65537));
    run("wide TU ids", many_tus());
    run("missing final EOF", {TK_EOF, TK_LBRACE});
    run("reuse after wide keys", {TK_EOF});
    idx_release_cache();
    puts("structural index tests passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_struct_index: %s\n", e.what());
    return 1;
}
