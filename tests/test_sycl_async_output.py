#!/usr/bin/env python3
"""Verify multi-wave SYCL async output, OutdirPrecreator fast_notrunc, and host USM staging."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_backend import ENV, Project, compare, profile, reference, require, run, wait_socket

TRACE_OUT_RE = re.compile(
    rb"\[TRACE-OUT (\d+)\] tus=(\d+) async=(\d+) precreated=(\d+) fast_notrunc=(\d+) pinned=(\d+)"
)


def parse_trace_out(stderr):
    rows = []
    for match in TRACE_OUT_RE.finditer(stderr):
        wave, tus, is_async, precreated, fast_notrunc, pinned = map(int, match.groups())
        rows.append({
            "wave": wave,
            "tus": tus,
            "async": is_async,
            "precreated": precreated,
            "fast_notrunc": fast_notrunc,
            "pinned": pinned,
        })
    return rows


def check_multi_wave_outdir(tmp, gpucc, client, budget_mb=None):
    project = Project(tmp)
    env = {**ENV, "GPUCC_TRACE": "1"}

    # 1. Cold-start multi-wave --outdir (32 TUs, --batch-size 8 -> 4 waves)
    out = tmp / "cold_objs"
    result = run([gpucc, "--profile", "--outdir", out, "--batch-size", "8", *project.args], env)
    waves = profile(result, 32, pchs=2, batch=8)
    require(waves == 4, f"expected 4 waves, got {waves}")
    rows = parse_trace_out(result.stderr)
    require(len(rows) == waves, f"expected {waves} TRACE-OUT lines, got {rows}")
    for idx, row in enumerate(rows):
        require(row["wave"] == idx, f"unexpected wave index in {row}")
        require(row["async"] == 1, f"async_output was disabled on wave {idx}: {row}")
        require(row["precreated"] == 1, f"wave_precreated was disabled on wave {idx}: {row}")
        require(row["fast_notrunc"] == 1, f"fast_notrunc was not taken on wave {idx}: {row}")
        require(row["pinned"] == 1, f"pinned host USM staging was not used on wave {idx}: {row}")
    require(sorted(p.name for p in out.iterdir()) == sorted(project.members),
            "incorrect --outdir names in cold multi-wave run")
    project.link([out / name for name in project.members])

    # 2. Multi-wave --outdir with inline assembly (exercises finish_assembly + pinned buffer)
    asm_dir = tmp / "asm_src"
    asm_dir.mkdir()
    asm_sources, asm_members = [], []
    for i in range(36):
        src = asm_dir / f"asm_unit{i}.c"
        if i % 9 == 0:
            src.write_text(
                f"long asm_fn{i}(long x) {{\n"
                f'    asm volatile("addq %1, %0" : "+r"(x) : "i"({i + 1}));\n'
                f"    return x;\n}}\n"
            )
        else:
            src.write_text(f"long asm_fn{i}(long x) {{ return x + {i + 1}; }}\n")
        asm_sources.append(src)
        asm_members.append(f"asm_unit{i}.o")
    asm_driver = tmp / "asm_driver.c"
    asm_driver.write_text(
        "extern int printf(const char *, ...);\n"
        + "".join(f"long asm_fn{i}(long);\n" for i in range(36))
        + "int main(void) {\n    long acc = 0;\n"
        + "".join(f"    acc += asm_fn{i}({i});\n" for i in range(36))
        + '    printf("%ld\\n", acc);\n    return 0;\n}\n'
    )
    asm_expected = reference(tmp, [*asm_sources, asm_driver])
    asm_out = tmp / "asm_objs"
    asm_res = run([gpucc, "--profile", "--outdir", asm_out, "--batch-size", "8", *asm_sources], env)
    asm_waves = profile(asm_res, 36, batch=8)
    require(asm_waves == 5, f"expected 5 waves for 36 TUs, got {asm_waves}")
    asm_rows = parse_trace_out(asm_res.stderr)
    require(len(asm_rows) == asm_waves, f"expected {asm_waves} TRACE-OUT lines, got {asm_rows}")
    require(all(r["async"] == 1 and r["precreated"] == 1 and r["fast_notrunc"] == 1 and r["pinned"] == 1
                for r in asm_rows), f"expected async+precreated+fast_notrunc+pinned on all asm waves: {asm_rows}")
    asm_exe = tmp / "asm_linked"
    run(["gcc", asm_driver, *(asm_out / name for name in asm_members), "-o", asm_exe])
    compare(asm_exe, asm_expected)

    # 3. Resident --daemon repeated multi-wave --outdir builds
    sock = tmp / "daemon.sock"
    denv = {**env, "GPUCC_DAEMON_SOCK": str(sock), "GPUCC_DAEMON_BIN": str(gpucc)}
    server = subprocess.Popen([gpucc, "--daemon", "--daemon-sock", sock], cwd=ROOT, env=denv)
    try:
        wait_socket(sock, True, server)
        for rep in range(2):
            dout = tmp / f"daemon_objs_{rep}"
            dres = run([client, "--profile", "--outdir", dout, "--batch-size", "8", *project.args], denv)
            dwaves = profile(dres, 32, pchs=2, daemon=True, batch=8)
            require(dwaves == 4, f"expected 4 daemon waves, got {dwaves}")
            drows = parse_trace_out(dres.stderr)
            require(len(drows) == dwaves and all(
                r["async"] == 1 and r["precreated"] == 1 and r["fast_notrunc"] == 1 and r["pinned"] == 1
                for r in drows
            ), f"daemon repeat {rep} missing async/precreated/fast_notrunc/pinned: {drows}")
            project.link([dout / name for name in project.members])
    finally:
        try:
            run([client, "--daemon-stop"], denv, timeout=30)
            require(server.wait(timeout=30) == 0, "daemon failed to stop cleanly")
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()

    # 4. Optional forced OOM wave-splitting retry with --outdir
    if budget_mb is not None:
        oom_out = tmp / "oom_objs"
        oom_env = {**env, "GPUCC_VRAM_BUDGET_MB": str(budget_mb), "GPUCC_NO_PCH": "1"}
        oom_res = run([gpucc, "--profile", "--outdir", oom_out, "--batch-size", "32", *project.args], oom_env)
        oom_waves = profile(oom_res, 32, batch=32)
        require(oom_waves > 1, f"expected OOM split into >1 waves under {budget_mb} MiB")
        oom_rows = parse_trace_out(oom_res.stderr)
        require(len(oom_rows) == oom_waves, f"expected {oom_waves} TRACE-OUT lines, got {oom_rows}")
        require(all(r["precreated"] == 1 and r["fast_notrunc"] == 1 for r in oom_rows),
                f"OOM wave-split lost range precreation: {oom_rows}")
        require(any(r["async"] == 1 for r in oom_rows[:-1]),
                f"OOM wave-split did not overlap early waves: {oom_rows}")
        project.link([oom_out / name for name in project.members])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    parser.add_argument("--client", type=Path, default=ROOT / "build/gpucc-client")
    parser.add_argument("--budget-mb", type=int, help="also verify --outdir OOM wave-splitting retries")
    options = parser.parse_args()
    gpucc = options.gpucc.resolve(strict=True)
    client = options.client.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="gpucc-sycl-async-") as tmp:
        check_multi_wave_outdir(Path(tmp), gpucc, client, options.budget_mb)
    print("PASS sycl async output", flush=True)


if __name__ == "__main__":
    main()
