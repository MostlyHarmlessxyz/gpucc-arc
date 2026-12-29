#!/usr/bin/env python3
"""Check mixed Arch D function waves and per-function stack retries against GCC."""

import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_backend import ENV, compare, reference, require, run


def mixed_jobs(tmp, count, deep_static):
    # Keep one writer of static storage per TU so object bytes are comparable
    # even when the two parsers process functions in a different order.
    helpers = tmp / "helpers.c"
    state = tmp / "state.c"
    driver = tmp / "driver.c"
    functions = []
    calls = []
    for i in range(count):
        prefix = "~" * 64 if i in (0, count // 2, count - 1) else ""
        functions.append(f"int f{i}(int x) {{ return {prefix}(x + {i}); }}")
        calls.append(f"    total += f{i}(x);")
    helpers.write_text("\n".join(functions) + """
int sum(int x) {
    int total = 0;
""" + "\n".join(calls) + """
    return total;
}
int sibling(int x) {
    static int table[] = {5, 9};
    return ++table[x & 1];
}
""")
    # Encounter both a static initializer and a string before the stack guard.
    # A second copy of either allocation can leave runtime output unchanged.
    state.write_text("""
int step(int x) {
    static int counter = 11;
    const char *key = "retry-key";
    for (int i = 0; i < x; ++i) {
        if (i & 1) counter += key[i & 3];
        else counter -= i;
    }
    return """ + "~" * (64 if deep_static else 0) + """(x + counter);
}
""")
    driver.write_text(r"""
extern int printf(const char *, ...);
extern int sum(int), sibling(int), step(int);
int main(void) {
    for (int i = 0; i < 8; ++i)
        printf("%d %d %d\n", sum(i), sibling(i), step(i));
    return 17;
}
""")
    return [helpers, state, driver]


def local_prototype(tmp):
    # This block-scope declaration publishes an external symbol without
    # either an explicit 'extern' or an identifier immediately before '('.
    caller = tmp / "caller.c"
    driver = tmp / "driver.c"
    caller.write_text("""
int publish(int x) {
    int (adjust)(int);
    int y = """ + "~" * 64 + """(x + 1);
    return (adjust)(y);
}
""")
    driver.write_text(r"""
extern int printf(const char *, ...);
extern int publish(int);
int adjust(int x) { return 3 * x - 7; }
int main(void) {
    printf("%d\n", publish(7));
    return 17;
}
""")
    return [caller, driver]


def check_wave(tmp, gpucc, inputs, local_count=0):
    expected = reference(tmp, inputs, status=17)
    for mode in ("stack", "native", "auto"):
        env = {**ENV, "GPUCC_TRACE": "1"}
        if mode != "auto":
            env["GPUCC_XE_PARSER"] = mode
        out = tmp / mode
        log = run([gpucc, "--arch=D", "--outdir", out, *inputs], env).stderr
        if mode == "stack":
            require(b"native workers=" not in log, f"unexpected native dispatch: {log!r}")
        elif local_count:
            require(f"retrying 3 of {local_count} functions".encode() in log and
                    b"replaying wave" not in log and log.count(b"[TRACE-D0] native") == 1,
                    f"expected only failed functions to be retried: {log!r}")
        else:
            require(b"native stack limit, replaying wave" in log and
                    log.count(b"[TRACE-D0] native") == 2,
                    f"expected a clean declaration pass after a shared write: {log!r}")
        objects = [out / source.with_suffix(".o").name for source in inputs]
        exe = out / "program"
        run(["gcc", *objects, "-o", exe])
        compare(exe, expected)
        if mode != "stack":
            for obj in objects:
                require(obj.read_bytes() == (tmp / "stack" / obj.name).read_bytes(),
                        f"{mode} {obj.name} differs from explicit-stack output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    compiler = parser.parse_args().gpucc.resolve(strict=True)
    for count, deep_static in [(8, False), (64, False), (64, True)]:
        with tempfile.TemporaryDirectory(prefix="gpucc-jobs-") as directory:
            tmp = Path(directory)
            check_wave(tmp, compiler, mixed_jobs(tmp, count, deep_static), 0 if deep_static else count + 4)
            scope = "wave replay" if deep_static else "three local retries"
            print(f"PASS {count + 4} functions across three TUs, {scope}")
    with tempfile.TemporaryDirectory(prefix="gpucc-prototype-") as directory:
        tmp = Path(directory)
        check_wave(tmp, compiler, local_prototype(tmp))
        print("PASS parenthesized local function declaration before a deep expression")
