#!/usr/bin/env python3
"""Compare Arch D parser builds and execute their object files against GCC."""

import argparse
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_backend import ENV, compare, reference, require, run


DECLARATIONS = """
struct Packet {
    int tag;
    union Payload {
        struct Pair { int left, right; } pair;
        long word;
    } data;
};
enum {
    width = sizeof(struct Pair) == 2 * sizeof(int) ? (3 << 1) - 2 : 1,
    bias = width > 2 ? (sizeof(int (*)[width]) == 8 ? 13 : 17) : 19
};
static struct Packet packets[] = {
    {3, {{5, 7}}},
    {11, {{bias, 23}}}
};
static int plus(int a, int b) { return a + b; }
static int minus(int a, int b) { return a - b; }
static int (*ops[2])(int, int) = {plus, minus};
static int (*choose(int x))(int, int) { return ops[x & 1]; }
int dispatch(int x) {
    int (*fn)(int, int) = choose(x);
    struct Packet *p = &packets[x & 1];
    __typeof__(p->data.pair) value = p->data.pair;
    int rows[2][width] = {{1, 2, 3, 4}, {5, 6, 7, 8}};
    int (*row)[width] = rows;
    return fn(value.left, value.right) + p->tag + row[x & 1][x % width];
}
"""

CONTROL = """
extern int odd(int);
int even(int n) { return n == 0 ? 1 : odd(n - 1); }
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
static int step(int n) { return 3 * n + 1; }
int nested(int n) {
    int total = 0;
    for (int i = 0; i <= n; ++i) {
        int k = i;
        do {
            if (k && (k % 5 == 0 || i < 2)) continue;
            switch (k & 3) {
                case 0: total += i ? (k ? k + 2 : 3) : 1; break;
                case 1: total -= k; break;
                default: if (i > 3) total += k * i; else total += 4;
            }
        } while (--k > 0);
    }
    return step(step(step(step(step(step(step(step(total))))))));
}
"""

DRIVER = r"""
extern int printf(const char *, ...);
extern int dispatch(int), nested(int), even(int), fib(int);
int odd(int n) { return n == 0 ? 0 : even(n - 1); }
int main(void) {
    for (int i = 0; i < 12; ++i)
        printf("%d %d %d %d\n", dispatch(i), nested(i), odd(i), fib(i));
    return 0;
}
"""


def differential(tmp, compilers):
    sources = [tmp / name for name in ("decl.c", "control.c", "driver.c")]
    for source, code in zip(sources, (DECLARATIONS, CONTROL, DRIVER)):
        source.write_text(code)
    expected = reference(tmp, sources)
    baseline = None
    for name, compiler, env in compilers:
        out = tmp / name
        run([compiler, "--arch=D", "--outdir", out, *sources], env)
        objects = [out / source.with_suffix(".o").name for source in sources]
        exe = out / "program"
        run(["gcc", *objects, "-o", exe])
        compare(exe, expected)
        if baseline is None:
            baseline = out
        else:
            for obj in objects:
                require(obj.read_bytes() == (baseline / obj.name).read_bytes(),
                        f"{obj.name} differs from the reference compiler")
    print("PASS nested declarations, expressions, control flow and recursive calls across TUs")


def replay(tmp, compilers):
    # The fallback must reconstruct the symbol table and static initializer
    # pools, even if other jobs in the same wave already appended to them.
    nested = "".join(f"struct N{i} {{ " for i in range(25)) + "int n; " + "} v; " * 24 + "};"
    for label, decl, expr, trace in (
        ("shallow", "", "x+1", None),
        ("declarations", nested, "x+1", b"[TRACE-D0] native workers=1 retry=1"),
        ("function", "", "~" * 64 + "(x+1)", b"[TRACE-D1] native stack limit, retrying 1 of 3 functions"),
    ):
        source = tmp / f"{label}.c"
        source.write_text(decl + f"""
int pick(int x) {{ static int table[] = {{5, 9}}; return table[x & 1]; }}
int nested(int x) {{ return {expr}; }}
int main(void) {{ return pick(1) + nested(2) != 12; }}
""")
        expected = reference(tmp, [source])
        for name, compiler, env in compilers:
            exe = tmp / f"{label}-{name}"
            result = run([compiler, "--arch=D", source, "-o", exe], env, timeout=60)
            compare(exe, expected)
            if name == "candidate":
                log = result.stderr
                require(b"[TRACE-D0] native workers=" in log and b"[TRACE-D1] native workers=" in log,
                        f"native workers missing for {label}: {log!r}")
                if trace:
                    require(trace in log, f"no replay for {label}: {log!r}")
                else:
                    require(b"retry=1" not in log and b"native stack limit" not in log,
                            f"shallow input fell back: {log!r}")
        print(f"PASS {label} parser path")


def dispatch(tmp, compiler):
    env = {**ENV, "GPUCC_TRACE": "1"}
    for count in (32, 33):
        functions = [f"int f{i}(int x) {{ return x + {i}; }}" for i in range(count - 1)]
        calls = " + ".join(f"f{i}(1)" for i in range(count - 1))
        source = tmp / "dispatch.c"
        source.write_text("\n".join(functions + [
            f"int main(void) {{ return ({calls}) != {count * (count - 1) // 2}; }}"
        ]))
        exe = tmp / "auto"
        result = run([compiler, "--arch=D", source, "-o", exe], env)
        log = result.stderr
        require(f"[TRACE-D1] functions={count} ".encode() in log, f"wrong job count: {log!r}")
        require(b"[TRACE-D0] native workers=1 retry=0" in log and
                f"[TRACE-D1] native workers={count} tasks={count}".encode() in log and
                b"native stack limit" not in log, f"unexpected automatic parser choice: {log!r}")
        compare(exe, reference(tmp, [source]))
        print(f"PASS automatic parser selection for {count} functions")


def limits(tmp, compilers):
    # Named inner tags force the declaration parser to visit each level.
    structs = ("".join(f"struct S{i} {{\n" for i in range(1024)) + "int x;\n" +
               "} child;\n" * 1023 + "};\nint main(void) { return sizeof(struct S0) != sizeof(int); }\n")
    depth = rb"D1 TU 0 function \d+ at token \d+ exceeded the parser depth limit"
    for case, code, diagnostic in (
        ("structs", structs, rb"D0 TU 0 parser stack exhausted in routine \d+"),
        ("unary", "int f(int x) { return " + "~" * 160 + "x; }\n", depth),
        ("branches", "int f(int x) { " + "if (x) " * 150 + "return 1; return 0; }\n", depth),
    ):
        src = tmp / f"{case}.c"
        src.write_text(code)
        run(["gcc", "-c", src, "-o", tmp / "valid.o"])
        for name, compiler, env in compilers:
            obj = tmp / f"{case}.o"
            obj.write_bytes(b"existing")
            result = run([compiler, "--arch=D", "-c", src, "-o", obj], env, check=False, timeout=60)
            require(result.returncode == 1 and re.search(diagnostic, result.stderr),
                    f"{name} {case}: expected parser rejection, got {result.returncode}\n"
                    + result.stderr.decode(errors="replace"))
            require(obj.read_bytes() == b"existing", f"{name} {case} published a partial object")
        print(f"PASS bounded rejection of deep {case}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="defaults to the same binary with explicit stacks")
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    options = parser.parse_args()
    compilers = [("baseline", (options.reference or options.gpucc).resolve(strict=True),
                  {**ENV, "GPUCC_XE_PARSER": "stack"}),
                 ("candidate", options.gpucc.resolve(strict=True),
                  {**ENV, "GPUCC_XE_PARSER": "native", "GPUCC_TRACE": "1"})]
    with tempfile.TemporaryDirectory(prefix="gpucc-parser-") as directory:
        differential(Path(directory), compilers)
        dispatch(Path(directory), compilers[1][1])
        replay(Path(directory), compilers)
        limits(Path(directory), compilers)
