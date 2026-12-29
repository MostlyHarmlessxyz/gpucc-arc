#include "sycl_program.hpp"
#include "gpu_elf.cuh"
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

void check_rodata_zero_init() {
    char path[] = "/tmp/gpucc-rodata-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) throw std::runtime_error("creating temporary rodata C source");
    close(fd);
    std::ofstream src(path);
    src << R"(
const char *g_s1 = "abc";
int g_ro_i __attribute__((section(".rodata")));
const char *g_s2 = "x";
char g_ro_a __attribute__((section(".rodata"))) __attribute__((aligned(16)));
long long g_ro_q __attribute__((section(".rodata")));

int probe(void) {
    const char *l_s1 = "defgh";
    static int l_ro_i __attribute__((section(".rodata")));
    const char *l_s2 = "y";
    static char l_ro_a __attribute__((section(".rodata"))) __attribute__((aligned(16)));
    static long long l_ro_q __attribute__((section(".rodata")));
    return (int)(g_s1[0] + g_s2[0] + l_s1[0] + l_s2[0] + g_ro_i + g_ro_a + g_ro_q + l_ro_i + l_ro_a + l_ro_q);
}
)";
    src.close();
    if (!src) throw std::runtime_error("writing rodata C source");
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
    batch.rodata.ensure(256 * 1024);
    gpu::memset(batch.rodata.data(), 0xa5, 256 * 1024);
    batch.declare(ts, tus, 1, CF_NONE);
    auto n = batch.select(ts, tus, 1);
    if (n != 1) throw std::runtime_error("expected 1 live function in rodata test");
    gpu::d::Program program;
    program.parse(batch, ts, {}, 1, n);
    gpu::d::MachineCode code;
    code.lower(batch, program, 1, n, prof);
    CompiledObjResult out;
    gpu::d::emit(batch, ts, {}, tus, 1, n, code.text.data(), code.relocs.data(), out, prof);
    if (out.tu_size.size() != 1 || out.tu_size[0] < sizeof(Elf64_Ehdr_Dev))
        throw std::runtime_error("missing ELF output in rodata test");
    const uint8_t* elf = out.elf_buf.data();
    const auto* eh = reinterpret_cast<const Elf64_Ehdr_Dev*>(elf);
    const auto* sh = reinterpret_cast<const Elf64_Shdr_Dev*>(elf + eh->e_shoff);
    const char* shstrtab = reinterpret_cast<const char*>(elf + sh[eh->e_shstrndx].sh_offset);
    const Elf64_Shdr_Dev* ro_sh = nullptr;
    for (uint16_t i = 0; i < eh->e_shnum; ++i) {
        if (std::strcmp(shstrtab + sh[i].sh_name, ".rodata") == 0) {
            ro_sh = &sh[i];
            break;
        }
    }
    if (!ro_sh || !ro_sh->sh_size || ro_sh->sh_offset + ro_sh->sh_size > out.tu_size[0])
        throw std::runtime_error("missing or empty .rodata section in emitted ELF");
    const uint8_t* ro = elf + ro_sh->sh_offset;
    const size_t ro_size = ro_sh->sh_size;
    std::vector<bool> is_string(ro_size, false);
    for (const std::string& lit : {"abc", "x", "defgh", "y"}) {
        bool found = false;
        for (size_t i = 0; i + lit.size() + 1 <= ro_size; ++i) {
            if (std::memcmp(ro + i, lit.data(), lit.size() + 1) == 0) {
                for (size_t j = 0; j < lit.size() + 1; ++j) is_string[i + j] = true;
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("missing string literal '" + lit + "' in ELF .rodata");
    }
    for (size_t i = 0; i < ro_size; ++i) {
        if (!is_string[i] && ro[i] != 0)
            throw std::runtime_error("non-zero padding or uninitialized byte in ELF .rodata at offset " +
                                     std::to_string(i));
    }
    gpu_release_stream(ts);
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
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
    check_tiles(batch, program, code, jobs.front().sym_id);
    gpu_release_stream(ts);
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    check_rodata_zero_init();
    puts("Native A750 IR, branches and switch code generation passed");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "test_codegen: %s\n", e.what());
    return 1;
}
