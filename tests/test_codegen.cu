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

// Exercise the production tile scans, including a second group of 32
// tiles, a partial tile and branches to the end of a function.
void check_tiles(gpu::d::Batch& batch, gpu::d::Program& program, gpu::d::MachineCode& code,
                 uint32_t symbol) {
    constexpr uint32_t n = 2 * 32 * 32 + 3;
    std::vector<IrOp> ops(n);
    X64IrRec record{ops.data(), 0, n, 0, false, 0};
    const uint32_t targets[] = {0, 31, 32, 33, 1023, 1024, 1025, n};
    for (uint32_t i = 0; i < n; ++i) {
        const auto to = targets[(i / 32) % 8];
        if (i % 32 == 31) record.emit_ir(IR_JCC, CC_E, 0, to);
        else if (i % 32 == 0) record.emit_ir(IR_JMP, 0, 0, to);
        else if (i % 3 == 0) record.call_sym(symbol);
        else if (i % 3 == 1) record.emit_ir(IR_RAW_BYTES, 1, 0, 0x90);
        else record.emit_ir(IR_NOP);
    }
    FuncJob job{};
    job.sym_id = symbol;
    job.func_flags = 32u;
    IrFuncMeta meta{0, n, 0, 0};
    uint32_t order = 0;
    gpu::memcpy(batch.jobs.data(), &job, sizeof(job));
    gpu::memcpy(program.meta.data(), &meta, sizeof(meta));
    gpu::memcpy(program.order.data(), &order, sizeof(order));
    program.capacity = n;
    gpu::memcpy(program.ops.ensure(n), ops.data(), n * sizeof(IrOp));
    CompileProfile profile{};
    code.lower(batch, program, 1, 1, profile);
    gpu::memcpy(&job, batch.jobs.data(), sizeof(job));

    std::vector<uint8_t> expected(8 * n), actual(job.code_len);
    std::vector<RelocRec> reference(n), relocs(job.reloc_count);
    X64Asm serial{expected.data(), 0, 8 * n, reference.data(), 0, n, false};
    std::vector<uint32_t> offsets(n + 1);
    for (uint32_t i = 0; i < n; ++i) {
        offsets[i] = serial.pos;
        emit_one_ir_op(ops[i], meta, serial);
    }
    offsets[n] = serial.pos;
    for (uint32_t i = 0; i < n; ++i)
        if (ops[i].op == IR_JMP || ops[i].op == IR_JCC)
            serial.patch_branch(offsets[i + 1] - 4, offsets.at(ops[i].imm));
    if (serial.overflow || job.code_len != serial.pos || job.reloc_count != serial.num_relocs)
        throw std::runtime_error("tile sizes differ from serial encoding");
    gpu::memcpy(actual.data(), code.text.data() + job.code_off, actual.size());
    gpu::memcpy(relocs.data(), code.relocs.data() + job.reloc_off, relocs.size() * sizeof(RelocRec));
    if (std::memcmp(actual.data(), expected.data(), serial.pos) ||
        std::memcmp(relocs.data(), reference.data(), relocs.size() * sizeof(RelocRec)))
        throw std::runtime_error("tile branches or relocation offsets differ from serial encoding");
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
    // Run an identical second wave and verify zero steady-state USM allocations or releases.
    gpu::memcpy(tus, &desc, sizeof(desc));
    const auto before = gpu::allocation_stats();
    gpu_run_frontend(vfs, tus, 1, ts, prof);
    batch.declare(ts, tus, 1, CF_NONE);
    if (batch.select(ts, tus, 1) != n)
        throw std::runtime_error("unexpected job count on second wave");
    program.parse(batch, ts, {}, 1, n);
    code.lower(batch, program, 1, n, prof);
    const auto after = gpu::allocation_stats();
    if (after.allocations != before.allocations || after.releases != before.releases)
        throw std::runtime_error("steady-state second wave performed USM allocations or releases");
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
    check_tiles(batch, program, code, jobs.front().sym_id);
    gpu_release_stream(ts);
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    puts("Native A750 IR, branches and switch code generation passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_codegen: %s\n", e.what());
    return 1;
}
