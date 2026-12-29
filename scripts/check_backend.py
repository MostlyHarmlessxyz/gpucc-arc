#!/usr/bin/env python3
"""Compare native Arch D executables with GCC and exercise object, archive and daemon output."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
# Keep GPU selection (including CUDA_VISIBLE_DEVICES), but never inherit a
# user's daemon socket, PCH overrides or memory limits.
ENV = {key: value for key, value in os.environ.items() if not key.startswith("GPUCC_")}
ENV.update(LC_ALL="C", GPUCC_INCLUDE_DIR=str(ROOT / "include"))
PREPROCESS_ERRORS = (
    ('#include "gpucc_missing_active_header.h"\n', b"active #include"),
    ("#if +\n#endif\n", b"#if expression"),
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(cmd, env=ENV, check=True, timeout=1200):
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(f"{shlex.join(map(str, cmd))} returned {result.returncode}\n"
                           + (result.stdout + result.stderr).decode(errors="replace"))
    return result


def check_preprocess_error(result, diagnostic):
    # A later undefined-symbol error from ld must not count as a frontend rejection.
    require(result.returncode == 1 and re.search(rb"TU \d+: .*" + re.escape(diagnostic), result.stderr),
            f"expected {diagnostic.decode()} diagnostic, got exit {result.returncode}\n"
            + result.stderr[-800:].decode(errors="replace"))


def execute(path):
    result = run([path], check=False, timeout=30)
    return result.returncode, result.stdout, result.stderr


def reference(tmp, inputs, status=0):
    exe = tmp / "reference"
    run(["gcc", *inputs, "-o", exe])
    result = execute(exe)
    require(result[0] == status, f"GCC reference failed {result!r}")
    return result


def compare(exe, expected):
    actual = execute(exe)
    require(actual == expected, f"{exe.name} differs from GCC\nexpected {expected!r}\nobserved {actual!r}")


def profile(result, tus, *, pchs=0, daemon=False, batch=None):
    text = result.stdout.decode()
    head = re.search(r"^\[gpucc profile\] Arch=D TUs=(\d+) Waves=(\d+) Funcs=(\d+) Tokens=(\d+) "
                     r"PP=\d+\.\d+MB Code=\d+\.\d+KB.*", text, re.M)
    require(head, f"missing Arch D profile\n{text}")
    count, waves, funcs, tokens = map(int, head.groups())
    require(count == tus and 1 <= waves <= tus and funcs > 0 and tokens > 0, head[0])
    require(("[Daemon]" in head[0]) == daemon, head[0])
    require(("[Multi-PCH]" in head[0]) == bool(pchs), head[0])
    require(re.findall(r"PCH\((\d+)\)=", text) == ([str(pchs)] if pchs else []), text)
    fields = ["PP", "DFA", "Tok", "Idx", "Decl", "Sort", "ParseIR", "OptRA", "Lower", "ELF"]
    if pchs:
        fields.append(f"PCH({pchs})")
    times = {key: float(ms) for key, ms in re.findall(r"([\w+()]+)=(\d+\.\d+)ms", text)}
    for key in [*fields, "HostVFS+H2D", "D2H", "Disk", "GPU_Total", "Wall_Total"]:
        require(key in times and math.isfinite(times[key]), f"missing or invalid {key}\n{text}")
    # Each stage and the total are rounded separately to 0.01 ms.
    require(times["Wall_Total"] > 0 and times["GPU_Total"] > 0, text)
    require(abs(sum(times[k] for k in fields) - times["GPU_Total"]) < .07, text)
    if "Device=" in text:
        require(re.search(r"Device=.*A750.* \| Init=\d+\.\d+ms \| PeakUSM=[1-9]\d*B \| Retries=\d+", text),
                text)
    if batch:
        sizes = [int(n) for n in re.findall(rb"\[TRACE-WAVE \d+\] tus=(\d+)", result.stderr)]
        require(len(sizes) == waves and sum(sizes) == tus and all(0 < n <= batch for n in sizes),
                f"invalid wave sizes {sizes} for {head[0]}")
    return waves


def program(tmp, gpucc, sources, *, flags=(), gpu_flags=(), status=0):
    expected = reference(tmp, [*sources, *flags], status)
    exe = tmp / "observed"
    result = run([gpucc, "--profile", *gpu_flags, *sources, *flags, "-o", exe])
    profile(result, len(sources))
    compare(exe, expected)


def smoke(tmp, gpucc):
    main = tmp / "main.c"
    main.write_text("int main(void) { return 42; }\n")
    program(tmp, gpucc, [main], status=42)
    chain = tmp / "chain.c"
    chain.write_text("static inline int f0(int x) { return 7*x; }\n" + "".join(
        f"static inline int f{i}(int x) {{ return f{i-1}(x) + 1; }}\n" for i in range(1, 65)) +
        "int entry(int x) { return f64(x); }\n")
    main.write_text(
        "extern int entry(int), printf(const char *, ...);\n"
        "extern long write(int, const void *, unsigned long);\n"
        "int fib(int n) { return n < 2 ? n : fib(n-1) + fib(n-2); }\n"
        "int main(int argc, char **argv) {\n"
        '    printf("%d %d\\n", fib(argc + 9), entry(argc + 2));\n'
        '    return write(2, "chain\\n", 6) != 6;\n}\n')
    program(tmp, gpucc, [main, chain])
    # A failed frontend or IR pass must never publish a partial object.
    obj = tmp / "unchanged.o"
    obj.write_bytes(b"existing")
    for stmt in ("goto missing", "break", "continue"):
        main.write_text("int f(void) { " + stmt + "; return 1; }\n")
        result = run([gpucc, "-c", main, "-o", obj], check=False)
        require(result.returncode != 0 and obj.read_bytes() == b"existing",
                f"unresolved statement published output: {stmt}")


def elf(tmp, gpucc):
    src, obj, main = tmp / "module.c", tmp / "module.o", tmp / "main.c"
    src.write_text(
        "extern int external, scale(int);\n"
        "int *address = &external;\n"
        "int target(int x) { return scale(x) + *address; }\n"
        'int alternate(int) __attribute__((weak, alias("target")));\n')
    main.write_text(
        "extern int alternate(int), *address;\n"
        "int external = 12;\nint scale(int x) { return x * 5; }\n"
        "int main(void) { return address != &external || alternate(6) != 42; }\n")
    expected = reference(tmp, [main, src])
    run([gpucc, "--arch=D", "-c", src, "-o", obj])
    report = run(["readelf", "-hWsr", obj]).stdout.decode()
    require("ELF64" in report and re.search(r"Type:\s+REL\b", report)
            and "X86-64" in report, report)
    symbols = {}
    for line in report.splitlines():
        row = line.split()
        if len(row) == 8 and row[3] == "FUNC" and row[6] != "UND":
            symbols[row[7]] = (row[4], row[6], row[1])
    require("alternate" in symbols and "target" in symbols and
            symbols["alternate"][0] == "WEAK" and symbols["target"][0] == "GLOBAL" and
            symbols["alternate"][1:] == symbols["target"][1:], report)
    require(re.search(r"R_X86_64_64\s+\w+\s+external\b", report), report)
    code = run(["objdump", "-dr", obj]).stdout.decode()
    require(re.search(r"\bcallq?\b", code) and re.search(r"R_X86_64_(?:PLT32|PC32)\s+scale\b", code), code)
    exe = tmp / "linked"
    run([gpucc, main, obj, "-o", exe])
    compare(exe, expected)


class Project:
    """Two independent guarded header closures, each used by 16 interleaved TUs."""

    def __init__(self, tmp, long_names=True):
        self.tmp = tmp
        self.src = tmp / "src"
        self.src.mkdir()
        self.sources, self.members = [], []
        for group in range(2):
            (self.src / str(group)).mkdir()
            self.header(group, 37 + 16 * group)
        for i in range(32):
            name = "entry" if i < 2 else f"unit{i}"
            if long_names and i in (2, 31):
                name = f"member_with_a_long_name_{i}"
            self.sources.append(self.src / str(i % 2) / (name + ".c"))
            self.members.append((f"{i:04}_" if i < 2 else "") + name + ".o")
            self.unit(i, i)
        driver = tmp / "driver.c"
        driver.write_text("extern int printf(const char *, ...);\n" +
                          "".join(f"int unit{i}(void);\n" for i in range(32)) +
                          "int main(void) {\n" +
                          "".join(f'    printf("%d\\n", unit{i}());\n' for i in range(32)) +
                          "    return 0;\n}\n")
        self.driver = tmp / "driver.o"
        run(["gcc", "-c", driver, "-o", self.driver])
        self.args = ["-I", self.src, *self.sources]
        self.expected = self.oracle()

    def header(self, group, base):
        (self.src / f"shared{group}.h").write_text(
            f"#ifndef GROUP_{group}\n#define GROUP_{group}\n/*" + "x" * (100 * 1024 + group * 1024) +
            f"*/\n#define BASE {base}\n#define INDEX(i) ((i) + BASE)\n"
            "typedef struct { unsigned char tag; int index; } Pair;\n"
            "static int seed = BASE * 2;\n"
            "static inline int adjust(int x) { return x + seed; }\n#endif\n")

    def unit(self, i, value):
        self.sources[i].write_text(
            f'#include "shared{i % 2}.h"\nstatic Pair pair = {{{i}, INDEX({value})}};\n'
            f"int unit{i}(void) {{ return adjust(pair.index) + pair.tag; }}\n")

    def oracle(self):
        return reference(self.tmp, [*self.args, self.driver])

    def link(self, objects):
        exe = self.tmp / "linked"
        run(["gcc", self.driver, *objects, "-o", exe])
        compare(exe, self.expected)

    def archive(self, gpucc, env, budget=None):
        archive = self.tmp / "libunits.a"
        batch = 32 if budget else 7
        result = run([gpucc, "--profile", "--emit-archive", archive, "--batch-size", str(batch),
                      *self.args], env)
        waves = profile(result, 32, batch=batch, pchs=0 if budget else 2)
        if budget:
            stats = re.search(rb"PeakUSM=(\d+)B \| Retries=(\d+)", result.stdout)
            require(stats and 0 < int(stats[1]) <= budget << 20 and int(stats[2]) and waves > 1,
                    f"expected a successful split under {budget} MiB\n{result.stdout.decode()}")
        names = run(["ar", "t", archive]).stdout.decode().splitlines()
        require(names == self.members, f"incorrect archive order or member names {names}")
        # Check the original archive before indexing it for demand loading on older linkers.
        self.link(["-Wl,--whole-archive", archive, "-Wl,--no-whole-archive"])
        run(["ranlib", archive])
        self.link([archive])
        # Force an error after at least one successful wave. No partial
        # archive or duplicate members should replace the published file.
        original = archive.read_bytes()
        for code, diagnostic in PREPROCESS_ERRORS:
            self.sources[-1].write_text(code)
            result = run([gpucc, "--emit-archive", archive, "--batch-size", "7", *self.args],
                         env, check=False)
            check_preprocess_error(result, diagnostic)
            require(b"[TRACE-WAVE 0] tus=" in result.stderr, "expected a completed first wave")
            require(archive.read_bytes() == original, "later failed wave changed the published archive")


def pch(tmp, gpucc):
    project = Project(tmp)
    env = {**ENV, "GPUCC_TRACE": "1"}
    out = tmp / "objects"
    result = run([gpucc, "--profile", "--outdir", out, *project.args], env)
    profile(result, 32, pchs=2)
    require(len(re.findall(rb"\[TRACE-PCH\] PCH\s+\d+: .* 16 TUs\)", result.stderr)) == 2,
            f"expected two groups of 16 TUs\n{result.stderr.decode()}")
    require(sorted(p.name for p in out.iterdir()) == sorted(project.members), "incorrect --outdir names")
    project.link([out / name for name in project.members])
    # Multi-wave --outdir must overlap writes on writer_thr, precreate staged files, and stage via pinned host buffers.
    multi_out = tmp / "objects_multi"
    multi = run([gpucc, "--profile", "--outdir", multi_out, "--batch-size", "8", *project.args], env)
    multi_waves = profile(multi, 32, pchs=2, batch=8)
    require(multi_waves == 4, f"expected 4 waves for multi-wave --outdir, got {multi_waves}")
    trace_out = re.findall(
        rb"\[TRACE-OUT (\d+)\] tus=(\d+) async=(\d+) precreated=(\d+) fast_notrunc=(\d+) pinned=(\d+)",
        multi.stderr,
    )
    require(len(trace_out) == multi_waves and all(
        int(a) == 1 and int(pr) == 1 and int(fn) == 1 and int(pin) == 1
        for _, _, a, pr, fn, pin in trace_out
    ), f"expected async+precreated+fast_notrunc+pinned on all waves:\n{multi.stderr.decode()}")
    require(sorted(p.name for p in multi_out.iterdir()) == sorted(project.members), "incorrect multi-wave --outdir names")
    project.link([multi_out / name for name in project.members])
    exe = tmp / "uncached"
    result = run([gpucc, "--profile", *project.args, project.driver, "-o", exe],
                 {**env, "GPUCC_NO_PCH": "1"})
    profile(result, 32)
    compare(exe, project.expected)
    project.archive(gpucc, env)


def budget(tmp, gpucc, mb):
    # Short member names exercise the incremental archive writer during retries.
    project = Project(tmp, long_names=False)
    env = {**ENV, "GPUCC_VRAM_BUDGET_MB": str(mb), "GPUCC_NO_PCH": "1", "GPUCC_TRACE": "1"}
    project.archive(gpucc, env, mb)
    out = tmp / "existing.o"
    out.write_bytes(b"original")
    result = run([gpucc, "-I", project.src, "-c", project.sources[0], "-o", out],
                 {**env, "GPUCC_VRAM_BUDGET_MB": "1"}, check=False)
    require(result.returncode == 1 and b"single TU" in result.stderr, result.stderr)
    require(out.read_bytes() == b"original", "low-budget failure overwrote the previous object")

    # The initial VFS alone exceeds this budget, but each TU fits. An
    # ordered sequence catches stale file IDs and duplicated retry output.
    sources = [tmp / f"image{i}.c" for i in range(16)]
    for i, path in enumerate(sources):
        path.write_text("/*" + "x" * (1 << 20) + f"*/\nint unit{i};\n")
    result = run([gpucc, "-E", "--batch-size", "1", *sources],
                 {**ENV, "GPUCC_VRAM_BUDGET_MB": "16"})
    require(re.findall(rb"int unit(\d+);", result.stdout) == [str(i).encode() for i in range(16)],
            "per-batch VFS changed the order or number of preprocessed inputs")


def preprocessing_output(tmp, gpucc):
    src, out = tmp / "input.c", tmp / "existing.i"
    src.write_text("".join(f"int value{i};\n" for i in range(500)))
    out.write_bytes(b"original")

    def limit_output():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))

    command = [gpucc, "-E", src, "-o", out]
    result = subprocess.run(command, env=ENV, cwd=ROOT, capture_output=True, timeout=120,
                            preexec_fn=limit_output)
    require(result.returncode == 1 and b"cannot write" in result.stderr, result.stderr)
    require(out.read_bytes() == b"original", "short -E write replaced the previous output")
    require(not list(tmp.glob(".gpucc-*")), "failed -E publication left temporary files")
    run(command)
    require(out.read_bytes() == run([gpucc, "-E", src]).stdout, "-E file and stdout differ")
    src.write_text("int value(void) { return 42; }\n")
    run([gpucc, "-c", src, "-o", os.devnull])


def wait_socket(path, present, server=None):
    deadline = time.monotonic() + 30
    while path.is_socket() != present:
        if server is not None and server.poll() is not None:
            raise RuntimeError(f"daemon exited with status {server.returncode}")
        require(time.monotonic() < deadline, f"timed out waiting for daemon socket {path}")
        time.sleep(.02)


def daemon_output(tmp, gpucc, client, env):
    src = tmp / "large.c"
    src.write_text('const char data[] = "' + "a" * (256 << 10) + '";\n')
    expected = run([gpucc, "--client", "-E", src], env).stdout
    count = 256
    require(len(expected) * count > 64 << 20, "fixture must cross the old response limit")
    for command in ([gpucc, "--client"], [client]):
        with tempfile.TemporaryFile() as output:
            result = subprocess.run([*command, "-E", "--batch-size", "8", *([src] * count)],
                                    cwd=ROOT, env=env, stdout=output, stderr=subprocess.PIPE, timeout=180)
            require(result.returncode == 0, result.stderr)
            output.seek(0)
            require(all(output.read(len(expected)) == expected for _ in range(count)) and not output.read(1),
                    f"{command[0]} truncated or altered daemon output")
        with open("/dev/full", "wb") as full:
            result = subprocess.run([*command, "-E", src], cwd=ROOT, env=env,
                                    stdout=full, stderr=subprocess.PIPE, timeout=30)
            require(result.returncode != 0, f"{command[0]} ignored a failed stdout write")


def daemon(tmp, gpucc, client):
    project = Project(tmp)
    sock, exe = tmp / "daemon.sock", tmp / "resident"
    env = {**ENV, "GPUCC_DAEMON_SOCK": str(sock), "GPUCC_DAEMON_BIN": str(gpucc), "GPUCC_TRACE": "1"}
    args = ["--profile", *project.args, project.driver, "-o", exe]

    def request(command, expected, tier=None):
        exe.unlink(missing_ok=True)
        result = run([*command, *args], env)
        profile(result, 32, pchs=2, daemon=True)
        hits = re.findall(rb"Tier-(\d+) VRAM PCH cache HIT", result.stderr)
        require(hits == ([] if tier is None else [str(tier).encode()]), result.stderr.decode())
        if b"Device=Intel" in result.stdout:
            plans = re.findall(rb"\[TRACE-PP\] plan (hit|miss) tus=32 ", result.stderr)
            require(plans == [b"hit" if tier == 1 else b"miss"], result.stderr.decode())
            require(b"[TRACE-PP] expansion chunks=" in result.stderr, "macro expansion was skipped")
        compare(exe, expected)

    server = subprocess.Popen([gpucc, "--daemon", "--daemon-sock", sock], cwd=ROOT, env=env)
    try:
        wait_socket(sock, True, server)
        request([client], project.expected)
        request([gpucc, "--client"], project.expected, 1)
        project.unit(7, 107)
        edited = project.oracle()
        require(edited != project.expected, "source edit did not affect the reference")
        request([client], edited, 2)
        project.header(0, 137)
        changed = project.oracle()
        require(changed != edited, "header edit did not affect the reference")
        request([client], changed)
        for code, diagnostic in PREPROCESS_ERRORS:
            before = exe.read_bytes()
            project.sources[7].write_text(code)
            failure = run([client, *args], env, check=False)
            check_preprocess_error(failure, diagnostic)
            require(exe.read_bytes() == before, "failed daemon request damaged existing executable")
            project.unit(7, 107)
            request([client], changed)
        daemon_output(tmp, gpucc, client, env)
        require(server.poll() is None, "resident process was replaced")
    finally:
        try:
            run([client, "--daemon-stop"], env, timeout=30)
            require(server.wait(timeout=30) == 0, "daemon failed to stop cleanly")
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
    wait_socket(sock, False)
    # Exercise the C client's auto-spawn path against the exact same binary.
    try:
        request([client], changed)
        require(sock.is_socket(), "auto-start did not leave a resident daemon")
    finally:
        run([gpucc, "--daemon-stop", "--daemon-sock", sock], env, timeout=30)
        wait_socket(sock, False)


def spirv(tmp, gpucc):
    env = {**ENV, "SYCL_DUMP_IMAGES": "1", "SYCL_CACHE_PERSISTENT": "1"}
    for key in ("IGC_EnableDPEmulation", "OverrideDefaultFP64Settings"):
        env.pop(key, None)
    result = subprocess.run([gpucc, "-c", ROOT / "tests/float_bits.c", "-o", "float.o"],
                            cwd=tmp, env=env, capture_output=True, timeout=1200)
    require(result.returncode == 0, result.stderr.decode())
    modules = list(tmp.glob("*.spv"))
    require(modules, "no SPIR-V images dumped, select the SYCL JIT executable")
    kernels = 0
    for module in modules:
        assembly = run(["spirv-dis", module]).stdout
        kernels += assembly.count(b"OpEntryPoint Kernel")
        require(not re.search(rb"OpCapability Float64|OpTypeFloat 64\b|__devicelib_.*fp64", assembly),
                f"unexpected double precision in {module.name}")
        imports = re.findall(rb'OpExtInstImport "([^"]+)"', assembly)
        require(all(name == b"OpenCL.std" or name.startswith(b"NonSemantic.") for name in imports),
                f"inspect device imports in {module.name}: {imports!r}")
    require(kernels, "no device entry points")
    print(f"Inspected {len(modules)} SPIR-V images and {kernels} kernel entries")


def experimental(tmp, gpucc):
    helpers = tmp / "helpers.c"
    driver = tmp / "driver.c"
    helpers.write_text(
        "int square(int n) { return n*n; }\n"
        "int sum(int n) { int r = 0; for (int i=0; i<n; ++i) r+=i; return r; }\n"
    )
    driver.write_text(
        "extern int printf(const char *, ...);\n"
        "extern int square(int), sum(int);\n"
        "int main(void) { int r = square(6)+sum(4); printf(\"%d\\n\", r); return r; }\n"
    )
    expected = reference(tmp, [driver, helpers], 42)
    for arch in "ABC":
        exe = tmp / arch
        result = run([gpucc, "--profile", f"--arch={arch}", driver, helpers, "-o", exe])
        require(f"Arch={arch} TUs=2".encode() in result.stdout, result.stdout.decode())
        compare(exe, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    parser.add_argument("--client", type=Path, default=ROOT / "build/gpucc-client")
    parser.add_argument("--budget-mb", type=int, help="also force SYCL batch retries, e.g. 48")
    parser.add_argument("--experimental", action="store_true", help="also check architectures A, B and C")
    parser.add_argument("--check-spirv", action="store_true", help="inspect SYCL JIT device images")
    options = parser.parse_args()
    gpucc = options.gpucc.resolve(strict=True)
    client = options.client.resolve(strict=True)
    cases = {"smoke": smoke, "ELF": elf, "Multi-PCH": pch, "preprocessing output": preprocessing_output,
             "daemon": partial(daemon, client=client)}
    for suite, flags, defines in [
        ("c99_torture", ["-lm"], []),
        ("kernel_features_test", ["-funsigned-char"], ["-D__GNUC__=13"]),
        ("asm_torture", [], []),
        ("float_bits", [], []),
    ]:
        cases[suite] = partial(program, sources=[ROOT / "tests" / (suite + ".c")],
                               flags=flags, gpu_flags=defines)
    if options.budget_mb is not None:
        if options.budget_mb < 1:
            parser.error("--budget-mb must be positive")
        cases["VRAM budget"] = partial(budget, mb=options.budget_mb)
    if options.experimental:
        cases["A/B/C"] = experimental
    if options.check_spirv:
        cases["SPIR-V"] = spirv
    failures = []
    for name, test in cases.items():
        try:
            with tempfile.TemporaryDirectory(prefix="gpucc-d-") as tmp:
                test(Path(tmp), gpucc)
            print(f"PASS {name}", flush=True)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            failures.append(name)
            print(f"FAIL {name}\n{exc}", flush=True)
    if failures:
        raise SystemExit("Arch D failures: " + ", ".join(failures))


if __name__ == "__main__":
    main()
