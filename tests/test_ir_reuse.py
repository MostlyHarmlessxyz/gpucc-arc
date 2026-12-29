#!/usr/bin/env python3
"""Check Arch D daemon IR reuse, invalidation and repeated object emission."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_backend import ENV, Project, compare, profile, reference, require, run, wait_socket


# The ordinary data word shifts the two relocation offsets from 8/16 in
# the TU data pool to 0/8 in .refs. Applying this mapping twice corrupts b.
MODULE = """
#include "config.h"
extern int left, right;
long seed = 5;
int *a __attribute__((section(".refs"))) = &left;
int *b __attribute__((section(".refs"))) = &right;
int target(int x) {
    static int calls = 11;
    char low = x;
    return ++calls + seed + *a + 3 * *b + low + BONUS + 17;
}
int alternate(int x) __attribute__((weak, alias("target")));
"""

DRIVER = r"""
extern int printf(const char *, ...), target(int), alternate(int);
int left = 3, right = 9;
long bump(long x) {
    asm volatile("addq %1, %0" : "+r"(x) : "i"(15));
    return x;
}
int main(void) {
    int x = alternate(255);
    int y = target(3);
    printf("%d %d %ld\n", x, y, bump(2));
    return 0;
}
"""


def exercise(tmp, client, env):
    src, out, exe = tmp / "src", tmp / "objects", tmp / "observed"
    src.mkdir()
    out.mkdir()
    module, driver, config = src / "module.c", src / "driver.c", src / "config.h"
    module.write_text(MODULE)
    driver.write_text(DRIVER)
    config.write_text("#define BONUS 23\n")
    objects = [out / "module.o", out / "driver.o"]
    cmd = [client, "--arch=D", "--profile", "-nostdinc", "--outdir", out, module, driver]
    hit = b"[TRACE-D] IR hit"

    def compile_pair(label, flags=(), previous=None):
        expected = reference(tmp, [module, driver, *flags])
        require(expected != previous, f"{label} did not change the GCC result")
        baseline = None
        for repeat in (False, True):
            for obj in objects:
                obj.unlink(missing_ok=True)
            result = run([*cmd, *flags], env)
            require(result.stderr.count(hit) == int(repeat), f"{label} repeat={repeat}: {result.stderr!r}")
            require(profile(result, 2, daemon=True) == 1, "expected a single wave")
            require(f"IRHits={int(repeat)}".encode() in result.stdout, "incorrect reuse counter")
            require(b"[TRACE-PP] expansion chunks=" in result.stderr, "macro expansion was skipped")
            require((b"[TRACE-LEX]" in result.stderr) != repeat, "unexpected tokenization")
            for stage in (b"Lower", b"ELF"):
                timing = re.search(stage + rb"=(\d+\.\d+)ms", result.stdout)
                require(timing and float(timing[1]) > 0, f"{label} missing current stage: {result.stdout!r}")
            current = [obj.read_bytes() for obj in objects]
            if repeat:
                require(current == baseline, f"{label} IR reuse changed object bytes")
            baseline = current
            run(["gcc", *objects, "-o", exe])
            compare(exe, expected)
        return expected

    initial = compile_pair("initial")
    relocs = run(["readelf", "-Wr", objects[0]]).stdout
    require(b".rela.refs" in relocs and
            set(re.findall(rb"R_X86_64_64\s+\w+\s+(left|right)\b", relocs)) == {b"left", b"right"}, relocs)
    edited = MODULE.replace("+ 17;", "+ 31;")
    module.write_text(edited)
    body = compile_pair("equal-length body edit", previous=initial)
    config.write_text("#define BONUS 47\n")
    header = compile_pair("header edit", previous=body)
    flags = ["-funsigned-char"]
    unsigned = compile_pair("unsigned char", flags, header)

    before = [obj.read_bytes() for obj in objects]
    module.write_text(edited + "int broken(void) { goto missing; }\n")
    failure = run([*cmd, *flags], env, check=False)
    require(failure.returncode == 1 and b"unresolved jump target" in failure.stderr and
            hit not in failure.stderr, failure.stderr)
    require([obj.read_bytes() for obj in objects] == before, "failed request replaced an object")
    module.write_text(edited)
    require(compile_pair("recovery", flags) == unsigned, "recovery changed the reference result")

    # The same request split across two waves must not restore a partial
    # snapshot, even if the first input has the same source buffer address.
    split = run([*cmd, *flags, "--batch-size", "1"], env)
    require(profile(split, 2, daemon=True, batch=1) == 2 and hit not in split.stderr, "split wave hit")
    run(["gcc", *objects, "-o", exe])
    compare(exe, unsigned)
    require(compile_pair("after split", flags) == unsigned, "wrong result after split waves")

    # A data-only TU has no IR operations and no function jobs.
    data = src / "data.c"
    obj = out / "data.o"
    data.write_text("int value = 123; int *ptr = &value;\n")
    for repeat in (False, True):
        result = run([client, "--profile", "-nostdinc", "-c", data, "-o", obj], env)
        require(b"Funcs=0" in result.stdout and (hit in result.stderr) == repeat, "data-only dispatch")
        if repeat:
            require(obj.read_bytes() == first, "data-only object changed on reuse")
        else:
            first = obj.read_bytes()
        obj.unlink()


def pch_state(tmp, client, env):
    # Edit only an initializer in the PCH. The preprocessed tails and
    # their TU ordering stay identical but the cloned data must change.
    tmp.mkdir()
    project = Project(tmp)
    exe = tmp / "observed"
    args = [client, "--profile", *project.args, project.driver, "-o", exe]
    for edited in (False, True):
        expected = project.expected
        if edited:
            header = project.src / "shared0.h"
            header.write_text(header.read_text().replace("seed = BASE * 2", "seed = BASE * 3"))
            expected = project.oracle()
            require(expected != project.expected, "PCH fixture did not change")
        for repeat in (False, True):
            result = run(args, env)
            require(profile(result, 32, pchs=2, daemon=True) == 1, "expected one PCH wave")
            require(f"IRHits={int(repeat)}".encode() in result.stdout, "wrong PCH reuse decision")
            compare(exe, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    parser.add_argument("--client", type=Path, default=ROOT / "build/gpucc-client")
    options = parser.parse_args()
    gpucc, client = (path.resolve(strict=True) for path in (options.gpucc, options.client))
    with tempfile.TemporaryDirectory(prefix="gpucc-ir-") as directory:
        tmp = Path(directory)
        sock = tmp / "daemon.sock"
        env = {**ENV, "GPUCC_DAEMON_SOCK": str(sock), "GPUCC_DAEMON_BIN": str(gpucc), "GPUCC_TRACE": "1"}
        server = subprocess.Popen([gpucc, "--daemon", "--daemon-sock", sock], cwd=ROOT, env=env)
        try:
            wait_socket(sock, True, server)
            exercise(tmp, client, env)
            pch_state(tmp / "pch", client, env)
            run([client, "--daemon-stop"], env, timeout=30)
            require(server.wait(timeout=30) == 0, "daemon failed to stop cleanly")
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
    print("PASS daemon IR reuse, object emission, invalidation and recovery")
