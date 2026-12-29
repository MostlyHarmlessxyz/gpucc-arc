#!/usr/bin/env python3
"""Benchmark Arch D on the same inputs with either a SYCL or CUDA gpucc.

One untimed compile primes OS and driver caches. Cold samples then start new
processes. Each workload gets a private daemon and a separate gpucc-client.
Compilation includes object publication. Linking is timed separately, and
each executable is checked against GCC outside the timed intervals.
"""

import argparse
import ctypes
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import tempfile
import threading
import time

from check_backend import ENV, ROOT, Project, profile, require, run
from check_preprocess import workloads


SUITES = {
    "c99": ("c99_torture.c", [], ["-lm"]),
    "kernel": ("kernel_features_test.c", ["-funsigned-char"], []),
    "asm": ("asm_torture.c", [], []),
}
NAMES = (*SUITES, "pch", "zlib", "sqlite")
COLD, WARM = 5, 20


class NvmlPeak:
    """Sample total device usage independently of the compiler's allocator."""

    class Memory(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in ("total", "free", "used")]

    def __init__(self):
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        require(uuid.startswith("GPU-") and "," not in uuid, "bind one GPU by UUID for --nvml")
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self.device = ctypes.c_void_p()
        require(self.nvml.nvmlInit_v2() == 0, "NVML initialization failed")
        rc = self.nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(self.device))
        require(rc == 0, f"NVML cannot find {uuid}")
        self.stop = threading.Event()
        self.error = False
        self.thread = threading.Thread(target=self.sample)

    def used(self):
        memory = self.Memory()
        if self.nvml.nvmlDeviceGetMemoryInfo(self.device, ctypes.byref(memory)):
            self.error = True
        return memory.used

    def sample(self):
        while not self.stop.wait(.005):
            self.peak = max(self.peak, self.used())

    def __enter__(self):
        self.idle = self.peak = self.used()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()
        if exc[0] is None:
            require(not self.error, "NVML memory query failed")


@dataclass
class Workload:
    args: list
    members: list
    link: list
    expected: tuple
    sql: bytes = b""


def execute(exe, sql):
    args = [exe]
    if sql:
        args.extend(["-batch", "-bail", "-init", "/dev/null", ":memory:"])
    result = subprocess.run(args, input=sql, cwd=exe.parent, env=ENV, capture_output=True, timeout=60)
    return result.returncode, result.stdout, result.stderr


def setup(name, tmp):
    if name == "pch":
        p = Project(tmp)
        return Workload(p.args, p.members, [p.driver], p.expected)

    sql = b""
    if name in SUITES:
        source, flags, link = SUITES[name]
        args = [*flags, ROOT / "tests" / source]
    elif name == "zlib":
        args = dict(workloads())[name]
        # Same 4 MiB input and compression level as bench_runtime.py. The
        # driver is compiled once by GCC, outside the 15 measured library TUs.
        driver = tmp / "roundtrip.c"
        driver.write_text(r"""
#include <stdio.h>
#include <string.h>
#include "zlib.h"
static unsigned char src[4 * 1024 * 1024], dst[sizeof(src) + 65536], check[sizeof(src)];
int main(void) {
    for (size_t i = 0; i < sizeof(src); i++) src[i] = (i * 31 + (i >> 7)) & 63;
    uLongf size = sizeof(dst), restored = sizeof(check);
    if (compress2(dst, &size, src, sizeof(src), 6) != Z_OK) return 1;
    if (uncompress(check, &restored, dst, size) != Z_OK) return 2;
    if (restored != sizeof(src) || memcmp(src, check, restored)) return 3;
    printf("zlib 4MB->%lu OK\n", (unsigned long)size);
    return 0;
}
""")
        link = [tmp / "roundtrip.o"]
        run(["gcc", "-O2", args[0], "-c", driver, "-o", link[0]])
    else:
        args = dict(workloads())[name]
        link = ["-lm", "-lpthread", "-ldl"]
        sql = (
            "CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);\nBEGIN;\n" +
            "".join(f"INSERT INTO t VALUES({i},{i * 37 % 1000},'row_{i}');\n" for i in range(10000)) +
            "COMMIT;\nSELECT COUNT(*), SUM(k), AVG(k) FROM t WHERE k > 250;\n"
            "SELECT k, COUNT(*) FROM t GROUP BY k ORDER BY COUNT(*) DESC, k LIMIT 5;\n"
        ).encode()
    reference = tmp / "reference"
    run(["gcc", *args, *link, "-o", reference])
    expected = execute(reference, sql)
    require(expected[0] == 0 and expected[1], f"{name} GCC reference failed {expected!r}")
    if name == "kernel":
        args = ["-D__GNUC__=13", *args]
    members = [path.stem + ".o" for path in args if isinstance(path, Path)]
    return Workload(args, members, link, expected, sql)


def timed(cmd, env):
    start = time.perf_counter()
    result = run(cmd, env)
    return result, (time.perf_counter() - start) * 1000


def summary(rows):
    stats = {}
    for key in rows[0]:
        values = sorted(row[key] for row in rows)
        stats[key] = {"median": median(values), "p95": values[math.ceil(.95 * len(values)) - 1]}
    return stats


def ready(server, sock):
    deadline = time.monotonic() + 30
    while True:
        require(server.poll() is None, f"daemon exited with {server.returncode}")
        with socket.socket(socket.AF_UNIX) as probe:
            if probe.connect_ex(str(sock)) == 0:
                return
        require(time.monotonic() < deadline, f"daemon not listening on {sock}")
        time.sleep(.001)


def benchmark(name, tmp, gpucc, client, xe_parser=None, no_ir_reuse=False):
    workload = setup(name, tmp)
    sock = tmp / "daemon.sock"
    env = {**ENV, "SYCL_CACHE_PERSISTENT": "1", "GPUCC_DAEMON_BIN": str(gpucc),
           "GPUCC_DAEMON_SOCK": str(sock)}
    if xe_parser:
        env["GPUCC_XE_PARSER"] = xe_parser
    if no_ir_reuse:
        env["GPUCC_NO_IR_REUSE"] = "1"
    out, exe = tmp / "objects", tmp / "observed"
    out.mkdir()
    objects = [out / member for member in workload.members]
    args = ["--arch=D", "--profile", "--batch-size", "16" if name == "c99" else "96",
            "--outdir", out, *workload.args]

    def sample(resident, verify=False):
        for obj in objects:
            obj.unlink(missing_ok=True)
        trace = verify and xe_parser is not None
        result, wall = timed([client if resident else gpucc, *args],
                             {**env, "GPUCC_TRACE": "1"} if trace else env)
        if trace:
            log = result.stderr
            selected = (b"[TRACE-D0] native" in log, b"[TRACE-D1] native" in log)
            require(b"Device=Intel" in result.stdout and
                    selected == (xe_parser != "stack", xe_parser == "native"),
                    f"{name} did not select the requested A750 parser {xe_parser}")
            if b"native stack limit" in log or b"[TRACE-D0]" in log and b"retry=1" in log:
                print(f"  {name} used an explicit-stack retry during verification", flush=True)
        waves = profile(result, len(objects), pchs=2 if name == "pch" else 0, daemon=resident)
        require(sorted(out.iterdir()) == sorted(objects), f"{name} object list differs")
        _, link = timed(["gcc", *objects, *workload.link, "-o", exe], env)
        actual = execute(exe, workload.sql)
        require(actual == workload.expected,
                f"{name} differs from GCC\nexpected {workload.expected!r}\nobserved {actual!r}")
        stats = {k: float(v) for k, v in re.findall(r"([\w+()]+)=(\d+\.\d+)ms", result.stdout.decode())}
        stats.update(process_ms=wall, link_ms=link, end_to_end_ms=wall + link, waves=waves)
        memory = re.search(rb"PeakUSM=(\d+)B \| Retries=(\d+)", result.stdout)
        if memory:
            stats.update(peak_usm_bytes=int(memory[1]), retries=int(memory[2]))
        hits = re.search(rb"\bIRHits=(\d+)", result.stdout)
        if hits:
            stats["ir_hits"] = int(hits[1])
            require(not stats["ir_hits"] or (resident and not no_ir_reuse), "unexpected IR reuse")
        return stats

    sample(False, verify=True)
    cold = [sample(False) for _ in range(COLD)]
    started = time.perf_counter()
    server = subprocess.Popen([gpucc, "--daemon", "--daemon-sock", sock], cwd=ROOT, env=env)
    try:
        ready(server, sock)
        startup = (time.perf_counter() - started) * 1000
        first = sample(True)
        warm = [sample(True) for _ in range(WARM)]
        # This measures a client process, request and reply without a compile.
        # It includes process startup and CLI parsing, not just socket I/O.
        ipc = []
        for _ in range(WARM):
            result, elapsed = timed([client, "--help"], env)
            require(b"Usage: gpucc" in result.stdout, "daemon did not return usage text")
            ipc.append({"client_help_ms": elapsed})
        require(server.poll() is None, "daemon was replaced during benchmark")
    finally:
        try:
            run([client, "--daemon-stop"], env, timeout=30)
            require(server.wait(timeout=30) == 0 and not sock.exists(), "daemon failed to stop")
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()

    samples = [*cold, first, *warm]
    peak = max((s["peak_usm_bytes"] for s in samples if "peak_usm_bytes" in s), default=None)
    return {
        "tus": len(objects), "peak_usm_bytes": peak, "max_waves": max(s["waves"] for s in samples),
        "daemon_startup_ms": startup, "first_compile": first,
        "startup_plus_first_compile_ms": startup + first["process_ms"],
        "cold": summary(cold), "warm": summary(warm), "ipc": summary(ipc),
        "samples": {"cold": cold, "warm": warm, "ipc": ipc},
    }


def display(name, report):
    def pair(group, key):
        values = report[group][key]
        return f"{values['median']:.2f}/{values['p95']:.2f}"

    peak = report["peak_usm_bytes"]
    memory = f"{peak / 2**20:.1f} MiB" if peak else "unreported"
    print(f"{name}  {report['tus']} TUs  max waves {report['max_waves']}  peak USM {memory}")
    print(f"  daemon startup {report['daemon_startup_ms']:.2f} ms  "
          f"first compile {report['first_compile']['process_ms']:.2f} ms  "
          f"client --help {pair('ipc', 'client_help_ms')} ms")
    for mode in ("cold", "warm"):
        rows = report["samples"][mode]
        reuse = f"  IR hits {sum(s['ir_hits'] for s in rows)}/{len(rows)}" if "ir_hits" in rows[0] else ""
        print(f"  {mode}  wall {pair(mode, 'process_ms')} ms  GPU {pair(mode, 'GPU_Total')} ms  "
              f"compile + link {pair(mode, 'end_to_end_ms')} ms{reuse}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    parser.add_argument("--client", type=Path, default=ROOT / "build/gpucc-client")
    parser.add_argument("--workload", action="append", choices=NAMES, help="repeat to select multiple inputs")
    parser.add_argument("--json", type=Path, help="write all stage timings and individual samples")
    parser.add_argument("--xe-parser", choices=("stack", "decl", "native"),
                        help="select the A750 AOT parser for both cold and resident samples")
    parser.add_argument("--nvml", action="store_true", help="sample the UUID-bound CUDA GPU every 5 ms")
    parser.add_argument("--no-ir-reuse", action="store_true",
                        help="run D0 and D1 on every SYCL daemon request")
    options = parser.parse_args()
    if options.nvml and options.xe_parser:
        parser.error("--xe-parser requires the A750 AOT binary")
    if options.nvml and options.no_ir_reuse:
        parser.error("--no-ir-reuse is a SYCL daemon option")
    gpucc = options.gpucc.resolve(strict=True)
    client = options.client.resolve(strict=True)
    report = {"gpucc": str(gpucc), "client": str(client), "cold_runs": COLD, "warm_runs": WARM,
              "workloads": {}, "errors": {}}
    if options.xe_parser:
        report["xe_parser"] = options.xe_parser
    if options.no_ir_reuse:
        report["no_ir_reuse"] = True
    print("Timing pairs are median/P95 in ms. OS and driver caches are warm.", flush=True)
    for name in options.workload or NAMES:
        try:
            with tempfile.TemporaryDirectory(prefix="gpucc-bench-") as tmp:
                if options.nvml:
                    with NvmlPeak() as memory:
                        result = benchmark(name, Path(tmp), gpucc, client)
                    result.update(cuda_idle_bytes=memory.idle, cuda_peak_bytes=memory.peak)
                else:
                    result = benchmark(name, Path(tmp), gpucc, client, options.xe_parser, options.no_ir_reuse)
            report["workloads"][name] = result
            display(name, result)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            report["errors"][name] = str(exc)
            print(f"FAIL {name}\n{exc}", flush=True)
        if options.json:
            options.json.write_text(json.dumps(report, indent=2) + "\n")
    if report["errors"]:
        raise SystemExit("Failed workloads: " + ", ".join(report["errors"]))


if __name__ == "__main__":
    main()
