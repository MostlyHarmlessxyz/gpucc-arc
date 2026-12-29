#!/usr/bin/env python3
"""Check mixed Arch D function waves and per-function stack retries against GCC."""

import argparse
from pathlib import Path
import re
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
    return """ + "~" * 64 + """(x + 1);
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


def scheduling_inputs(tmp):
    # 64 ordinary functions, two split switches and main give a prime job
    # count, so every smaller pool with at least two workers has a partial row.
    inputs = []
    declarations = ["extern int printf(const char *, ...);"]
    calls = []
    for unit, arms in enumerate((761, 367)):
        source = tmp / f"unit{unit}.c"
        inputs.append(source)
        lines = [f"int pick{unit}(int x) {{ switch (x) {{"]
        lines.extend(f"case {i}: return {5 * i + unit};" for i in range(arms))
        lines.append(f"default: return -{unit + 1}; }} }}")
        declarations.append(f"extern int pick{unit}(int);")
        calls.append(f'for (int x = -1; x <= {arms}; ++x) printf("%d\\n", pick{unit}(x));')
        for i in range(unit, 64, 2):
            body = "x += 1; " * (i % 7)
            lines.append(f"int f{i}(int x) {{ {body}return x + {10 * i}; }}")
            declarations.append(f"extern int f{i}(int);")
            calls.append(f'printf("%d\\n", f{i}({i}));')
        source.write_text("\n".join(lines) + "\n")
    driver = tmp / "main.c"
    driver.write_text("\n".join([*declarations, "int main(void) {", *calls, "return 0; }", ""]))
    return [*inputs, driver]


def check_scheduling(tmp, gpucc):
    inputs = scheduling_inputs(tmp)
    expected = reference(tmp, inputs)
    for budget in (None, "20"):
        env = {**ENV, "GPUCC_TRACE": "1"}
        if budget:
            env["GPUCC_VRAM_BUDGET_MB"] = budget
        exe = tmp / ("bounded" if budget else "normal")
        log = run([gpucc, "--arch=D", *inputs, "-o", exe], env).stderr
        trace = re.search(rb"\[TRACE-D1\] functions=67 workers=(\d+) .*"
                          rb"switches=2 chunks=(\d+) retries=0\b", log)
        require(trace, f"expected one wave with two successful splits: {log!r}")
        workers, chunks = map(int, trace.groups())
        require(chunks >= 4, f"missing switch chunks: {log!r}")
        if budget:
            require(1 < workers < 67 and 67 % workers != 0, f"expected partial final row: {log!r}")
        else:
            require(workers == 67, f"expected one worker per function: {log!r}")
        compare(exe, expected)
        print(f"PASS 67 functions across three TUs, {workers} workers, {chunks} switch chunks")


def variadic_typedefs(tmp, gpucc):
    # A logger installed through a variadic configuration API must survive
    # the round trip as a full pointer. A floating typedef uses the FP area.
    source = tmp / "varargs.c"
    source.write_text("""
#include <stdarg.h>
static int square(int v) { return v * v; }
static int read_args(int n, ...) {
    typedef int (*Callback)(int);
    typedef double Real;
    va_list ap;
    va_start(ap, n);
    Callback f = va_arg(ap, Callback);
    Real r = va_arg(ap, Real);
    va_end(ap);
    if (f != square) return 1;
    if (r != 1.75) return 2;
    return f(n) != 49;
}
int main(void) { return read_args(7, square, 1.75); }
""")
    expected = reference(tmp, [source])
    for mode in ("stack", "native"):
        exe = tmp / mode
        run([gpucc, "--arch=D", source, "-o", exe], {**ENV, "GPUCC_XE_PARSER": mode})
        compare(exe, expected)
    print("PASS block-scope typedefs for variadic callbacks and floating arguments")


def empty_statements(tmp, gpucc):
    source = tmp / "empty.c"
    # The integer and closing parentheses alone do not end a statement.
    source.write_text(r"""
extern int printf(const char *, ...);
static int calls;
int mark(int digit) { calls = 10 * calls + digit; return digit; }
int alternate(int digit) { return mark(digit + 1); }
static int cells[] = {10, 20};
int *slots(void) { return cells; }
void call_statements(void) {
    int x = 1;
    calls = 0;
    mark(x++);
    {
        int (*mark)(int) = alternate;
        mark(x++);
    }
    mark(mark(++x) + 1);
    mark(6), mark(7);
    slots()[x++ & 1]++;
    x++;
    goto target;
    mark(8);
target:
    mark(x);
    printf("%d %d %d %d\n", calls, x, cells[0], cells[1]);
}
int main(void) {
    int x = 3;
    ;;; (void)0; (void)mark(1);
    ((void)0); ((void)(x++));
    (void)(0); (void)(0 + mark(2));
    ((void)(0)); ((void)(0)), mark(3);
    (((void)((0)))); (void)(0, ++x);
    printf("%d %d\n", x, calls);
    call_statements();
    (void)0;
}
""")
    expected = reference(tmp, [source])
    for mode in ("stack", "native"):
        exe = tmp / mode
        env = {**ENV, "GPUCC_XE_PARSER": mode, "GPUCC_TRACE": "1"}
        log = run([gpucc, "--arch=D", source, "-o", exe], env).stderr
        require((b"[TRACE-D1] native workers=" in log) == (mode == "native") and
                b"native stack limit" not in log and b"replaying wave" not in log,
                f"unexpected {mode} dispatch for empty and call statements: {log!r}")
        compare(exe, expected)
    print("PASS empty statements, direct and shadowed calls, postfix and comma side effects")


def parameter_replay(tmp, gpucc):
    # An identifier in an old-style definition cannot refer to a typedef
    # introduced later. A repeated array typedef can replace a type in place.
    cases = [
        ("int twice(v) { return v+v; } typedef double v;",
         "return twice(5) != 10;"),
        ("typedef int A[4]; int get(A *a); typedef int A[4]; "
         "int get(A *a) { return (*a)[1]; }",
         "A a = {1,2,3,4}; return get(&a) != 2;"),
    ]
    for declarations, body in cases:
        source = tmp / "parameters.c"
        source.write_text(f"{declarations}\nint main(void) {{ {body} }}\n")
        expected = reference(tmp, ["-std=gnu11", "-Wno-implicit-int", source])
        for mode in ("native", "stack"):
            exe = tmp / mode
            env = {**ENV, "GPUCC_XE_PARSER": mode, "GPUCC_TRACE": "1"}
            log = run([gpucc, "--arch=D", source, "-o", exe], env).stderr
            require(log.count(b"[TRACE-D0] retrying parameters") == int(mode == "native"),
                    f"unexpected parameter replay in {mode}: {log!r}")
            compare(exe, expected)
    print("PASS parameter replay for late and rebound typedefs")


def delimiter_order(tmp, gpucc):
    # Two unmatched closers straddle a 128-item scan boundary. Lane zero
    # sees the later error, so the diagnostic must use the minimum position.
    source = tmp / "malformed.c"
    obj = tmp / "existing.o"
    for padding in (126, 254):
        source.write_text("int f(void){" + ";" * padding + ")]" + ";" * 1000 + "return 3;}\n")
        obj.write_bytes(b"existing")
        result = run([gpucc, "--arch=D", "-nostdinc", "-c", source, "-o", obj], check=False)
        require(result.returncode == 1 and
                f"at token {6 + padding} unmatched delimiter".encode() in result.stderr,
                f"expected the first delimiter error: {result.stderr!r}")
        require(obj.read_bytes() == b"existing", "invalid delimiters replaced existing object")
    print("PASS first delimiter error across scan boundaries")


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
    with tempfile.TemporaryDirectory(prefix="gpucc-schedule-") as directory:
        check_scheduling(Path(directory), compiler)
    with tempfile.TemporaryDirectory(prefix="gpucc-variadic-") as directory:
        variadic_typedefs(Path(directory), compiler)
    with tempfile.TemporaryDirectory(prefix="gpucc-empty-") as directory:
        empty_statements(Path(directory), compiler)
    with tempfile.TemporaryDirectory(prefix="gpucc-parameters-") as directory:
        parameter_replay(Path(directory), compiler)
    with tempfile.TemporaryDirectory(prefix="gpucc-delimiters-") as directory:
        delimiter_order(Path(directory), compiler)
