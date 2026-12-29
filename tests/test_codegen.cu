#include "sycl_program.hpp"
#include "host_vfs.hpp"
#include <sys/mman.h>
#include <stdexcept>

namespace {

int execute(const std::vector<uint8_t>& text, int arg) {
    auto* page = mmap(nullptr, text.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) throw std::runtime_error("allocating test program");
    memcpy(page, text.data(), text.size());
    if (mprotect(page, text.size(), PROT_READ | PROT_EXEC)) throw std::runtime_error("protecting test program");
    int result = reinterpret_cast<int (*)(int)>(page)(arg);
    munmap(page, text.size());
    return result;
}

} // namespace

int main() try {
    char path[] = "/tmp/gpucc-codegen-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) throw std::runtime_error("creating temporary C source");
    close(fd);
    std::ofstream src(path);
    src << "int answer(int x) {return 6*7;}\n"
           "int sum(int n) {int s=0; for(int i=0;i<n;++i) if(i%2) s+=i; return s;}\n"
           "int pick(int n) {switch(n) {\n";
    for (int k = 0; k < 1200; ++k) src << "case " << k << ": return " << (41 + k * 3) << ";\n";
    src << "default: return -7;}}\n"
           "int same_answer(int x) {return 6*7;}\n";
    src.close();
    if (!src) throw std::runtime_error("writing C source");
    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto ids = builder.build_and_upload({path}, {}, "include", {}, vfs, {}, true);
    unlink(path);
    TuDesc desc{};
    desc.vfs_file_id = ids.at(0);
    gpu::DeviceBuffer<TuDesc> storage;
    auto tus = storage.ensure(1);
    gpu::memcpy(tus, &desc, sizeof(desc));
    CompileProfile prof{};
    TokenStreamSoA ts{};
    gpu_run_frontend(vfs, tus, 1, ts, prof);
    gpu::d::Batch batch;
    batch.declare(ts, tus, 1, CF_NONE);
    auto n = batch.select(ts, tus, 1);
    if (n != 4) throw std::runtime_error("unexpected job count");
    gpu::d::Program program;
    program.parse(batch, ts, {}, 1, n);
    gpu::d::MachineCode code;
    code.lower(batch, program, 1, n, prof);
    std::vector<FuncJob> jobs(n);
    gpu::memcpy(jobs.data(), batch.jobs.data(), gpu::checked_bytes<FuncJob>(n));
    if (!(jobs[3].func_flags & 512u) || jobs[0].code_off != jobs[3].code_off)
        throw std::runtime_error("identical functions were encoded twice");
    for (size_t i = 0; i < n; ++i) {
        auto job = jobs[i];
        if (job.error_code || !job.code_len || job.reloc_count ||
            size_t(job.code_off) + job.code_len > code.text.capacity())
            throw std::runtime_error("invalid text span or unexpected relocation in job " + std::to_string(i));
        std::vector<uint8_t> text(job.code_len);
        gpu::memcpy(text.data(), code.text.data() + job.code_off, job.code_len);
        for (int arg : {-2, 0, 1, 20, 121, 689, 1199, 1200}) {
            const int expected = (i == 0 || i == 3) ? 42 : i == 1 ? (arg <= 0 ? 0 : (arg/2)*(arg/2))
                : arg < 0 || arg >= 1200 ? -7 : 41 + arg*3;
            const int result = execute(text, arg);
            if (result != expected)
                throw std::runtime_error("job " + std::to_string(i) + " with argument " + std::to_string(arg) +
                    " returned " + std::to_string(result) + ", expected " + std::to_string(expected));
        }
    }
    gpu_release_stream(ts);
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    puts("Native A750 IR, branches and switch code generation passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_codegen: %s\n", e.what());
    return 1;
}
