#!/usr/bin/env python3
"""Compare A750 preprocessing builds and an optional CUDA fixture dump."""

import argparse
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ("aot", "jit")
ENV = {**os.environ, "GPUCC_INCLUDE_DIR": str(ROOT / "include")}


def run(cmd, env=ENV, check=True):
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=600, env=env)
    if check and result.returncode:
        raise RuntimeError(f"{cmd[0]} returned {result.returncode}\n{result.stderr.decode(errors='replace')}")
    return result


def binary(mode, target="gpucc"):
    return ROOT / "build" / "sycl" / mode / target


def compare(actual, expected, label):
    if actual != expected:
        raise RuntimeError(f"{label} differs")


def fixtures(reference):
    data = None
    for mode in MODES:
        result = run([binary(mode, "test_preprocess"), "--dump-pp"])
        if not result.stdout:
            raise RuntimeError("empty preprocessor fixture dump")
        if data is None:
            data = result.stdout
        compare(result.stdout, data, f"{mode} fixture dump")
        run([binary(mode, "test_preprocess"), "--check-overflow", "--check-boundary", "--check-recovery"])
    if reference:
        compare(data, reference.read_bytes(), "CUDA fixture dump")
    print(f"Preprocessor fixtures matched ({len(data)} bytes)")


def suites(temp):
    # Match the host compiler's feature selection in glibc. gpucc does not
    # normally define __GNUC__ or __GNUC_MINOR__ in userspace mode.
    version = run(["gcc", "-dumpfullversion"]).stdout.decode().strip().split(".")
    defines = ["-D__GNUC__=" + version[0], "-D__GNUC_MINOR__=" + version[1]]
    probe = temp / "limits.c"
    probe.write_text(
        "#include <limits.h>\n"
        "_Static_assert(INT_MAX == 2147483647, \"limits\");\n"
        "_Static_assert(__ATOMIC_RELAXED == 0 && __ATOMIC_CONSUME == 1 && "
        "__ATOMIC_ACQUIRE == 2 && __ATOMIC_RELEASE == 3 && "
        "__ATOMIC_ACQ_REL == 4 && __ATOMIC_SEQ_CST == 5, \"atomic orders\");\n"
    )
    for mode in MODES:
        for flags in [[], ["-nostdinc"]]:
            preprocessed = temp / "limits.i"
            run([binary(mode), "-E", *flags, *defines, probe, "-o", preprocessed])
            run(["gcc", "-fsyntax-only", preprocessed])
    for name in ("c99_torture", "kernel_features_test", "asm_torture"):
        flags = ["-funsigned-char"] if name == "kernel_features_test" else []
        src = ROOT / "tests" / (name + ".c")
        original, observed = temp / "original", temp / "observed"
        run(["gcc", *flags, src, "-lm", "-o", original])
        expected = run([original])
        for mode in MODES:
            source = run([binary(mode), "-E", *defines, *flags, src]).stdout
            path = temp / (name + ".i")
            path.write_bytes(source)
            # The oracle uses GCC for both executables to isolate preprocessing.
            run(["gcc", *flags, path, "-lm", "-o", observed])
            result = run([observed], check=False)
            compare((result.returncode, result.stdout, result.stderr),
                    (expected.returncode, expected.stdout, expected.stderr), f"{mode} {name}")
        print(f"{name} matched GCC")


def failures(temp):
    path = temp / "out.i"
    src = temp / "example.c"
    path.write_bytes(b"preserve")
    for mode in MODES:
        cmd = [binary(mode), "-E", "-nostdinc", src, "-o", path]
        for code, env, message in [
            ("#if +\n#endif\n", ENV, b"TU 0"),
            ("int x;\n", {**ENV, "GPUCC_VRAM_BUDGET_MB": "1"}, b"single TU"),
            ("int x;\n", {**ENV, "ONEAPI_DEVICE_SELECTOR": "opencl:cpu"}, b"A750"),
        ]:
            src.write_text(code)
            result = run(cmd, env, check=False)
            if result.returncode != 1 or message not in result.stderr:
                raise RuntimeError(f"{mode} incorrect diagnostic {result.stderr!r}")
            compare(path.read_bytes(), b"preserve", "existing output")
    print("Errors preserved existing outputs")


def workloads():
    zlib = ROOT / "benchmarks" / "zlib-1.3.1"
    sqlite = ROOT / "benchmarks" / "sqlite-amalgamation-3470200"
    zfiles = sorted(f for f in zlib.glob("*.c") if f.name not in ("example.c", "minigzip.c"))
    if len(zfiles) != 15 or not (sqlite / "shell.c").is_file():
        raise RuntimeError("expected unpacked zlib 1.3.1 and SQLite 3.47.2 in benchmarks/")
    yield "zlib", [f"-I{zlib}", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1", *zfiles]
    yield "sqlite", [f"-I{sqlite}", "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1",
                     "-DSQLITE_OMIT_LOAD_EXTENSION", sqlite / "sqlite3.c", sqlite / "shell.c"]


def benchmark():
    # Each sample starts a new process. The OS and driver caches stay warm.
    for name, args in workloads():
        expected = None
        for mode in MODES:
            cmd = [binary(mode), "-E", "--profile", *args]
            times, device, peaks = [], [], []
            for _ in range(5):
                start = time.perf_counter()
                result = run(cmd)
                times.append(1000 * (time.perf_counter() - start))
                if expected is None:
                    expected = result.stdout
                compare(result.stdout, expected, f"{name} {mode}")
                device.append(float(re.search(rb"GPU preprocess ([\d.]+) ms", result.stderr)[1]))
                peaks.append(int(re.search(rb"peak device USM (\d+) bytes", result.stderr)[1]))
            p95 = sorted(times)[math.ceil(.95 * len(times)) - 1]
            print(f"{name} {mode}  wall median {median(times):.1f} ms  P95 {p95:.1f} ms  "
                  f"kernel median {median(device):.1f} ms  peak {max(peaks) / 2**20:.1f} MiB")
            if name == "zlib":
                small = run(cmd, {**ENV, "GPUCC_VRAM_BUDGET_MB": "16"})
                compare(small.stdout, expected, "zlib memory retry")
                if int(re.search(rb"in (\d+) batches", small.stderr)[1]) <= 1:
                    raise RuntimeError("expected multi-batch retry under 16 MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-dump", type=Path, help="output of CUDA test_preprocess --dump-pp")
    parser.add_argument("--benchmarks", action="store_true", help="also preprocess zlib and SQLite")
    options = parser.parse_args()
    fixtures(options.cuda_dump)
    with tempfile.TemporaryDirectory() as tmp:
        suites(Path(tmp))
        failures(Path(tmp))
    if options.benchmarks:
        benchmark()
