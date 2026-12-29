"""Exercise native D1 region splitting, replay and bounded worker storage."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def run(cmd, env=None, timeout=1200):
    result = subprocess.run(cmd, capture_output=True, env=env, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{cmd} returned {result.returncode}\n{result.stderr.decode()}")
    return result


def test(gpucc, root, n, retry=False, single=False):
    source = root / "cases.c"
    main = root / "main.c"
    obj = root / "cases.o"
    exe = root / "verify"
    lines = ["int pick(int x){ switch (x) {"]
    for i in range(n):
        # The declaration in the first arm invalidates the speculative split.
        action = "; int y=7; return y;" if not i and retry else f"return {i*5+7};"
        lines.append(f"case {i}: {action}")
    source.write_text("\n".join([*lines, "default:return -2;}}", ""]))
    main.write_text("extern int pick(int);\n"
                    f"int main(void) {{ for (int i = -1; i <= {n}; ++i) "
                    f"if (pick(i) != (i < 0 || i == {n} ? -2 : 5*i+7)) return 1; return 0; }}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUCC_")}
    env["GPUCC_TRACE"] = "1"
    if single:
        # With the smaller preprocessor output buffers, 7 MiB admits three
        # workers for the 830-arm fixture. Keep all nine chunks on one.
        env["GPUCC_VRAM_BUDGET_MB"] = "6"
    previous = None
    for _ in range(2):
        log = run([gpucc, "-nostdinc", "-c", source, "-o", obj], env).stderr.decode()
        trace = re.search(r"TRACE-D1.*workers=(\d+).*switches=1 chunks=(\d+) retries=(\d+)", log)
        if not trace:
            raise RuntimeError(f"no split for {n} arms\n{log}")
        workers, chunks, retries = map(int, trace.groups())
        if chunks < 2 or retries != int(retry) or (single and workers != 1):
            raise RuntimeError(f"unexpected scheduling\n{log}")
        current = obj.read_bytes()
        if previous is not None and current != previous:
            raise RuntimeError(f"object changed for {n} arms")
        previous = current
        run(["gcc", main, obj, "-o", exe])
        run([exe], timeout=10)
    print(f"PASS {n} arms, {chunks} chunks, {workers} workers, {retries} retries")


def extended(gpucc, root, replay):
    source, main = root / "flow.c", root / "driver.c"
    obj, exe, ref = root / "flow.o", root / "flow", root / "reference"
    # More than 128 successive fallthroughs must span a chunk boundary.
    arms = "\n".join(f"case {i}: total += {i};" + ("" if i < 160 else " break;")
                     for i in range(5, 605))
    # A declaration at switch scope aborts the chunk *after* its nested
    # block has appended static storage and a string to the TU.
    abort = "int y = 7; total += y;" if replay else ""
    source.write_text("""
int adjust(int, const char *);
int pick(int x) {
    int total = 1;
    for (int pass = 0; pass < 2; ++pass) {
        if (x == -2) goto late;
        switch (x) {
        case 0: {
            static int visits = 5;
            total += adjust(++visits, "split-state");
        }
        """ + abort + """
        break;
        case 1: goto late;
        case 2: goto done;
        case 3: early: total += 11; continue;
        case 4:
            switch (pass) { case 0: total += 13; break; default: total -= 3; }
            break;
        """ + arms + """
        case 605: late: total += 17; break;
        case 606: goto early;
        default: total -= 9;
        }
        total += 32;
    }
done:
    return total;
}
int adjust(int n, const char *s) { static int bias = 3; return n + s[bias++ & 3]; }
""")
    main.write_text(r"""
extern int printf(const char *, ...), pick(int);
int main(void) {
    for (int i = -2; i <= 607; ++i) printf("%d\n", pick(i));
    return 0;
}
""")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUCC_")}
    env.update(GPUCC_TRACE="1", LC_ALL="C")
    log = run([gpucc, "-nostdinc", "-c", source, "-o", obj], env).stderr.decode()
    trace = re.search(r"TRACE-D1.*switches=(\d+) chunks=(\d+) retries=(\d+)", log)
    if replay:
        if ("[TRACE-D1] switch split failed, replaying wave" not in log or
                log.count("[TRACE-D0] native workers=") != 2 or not trace or
                trace.groups() != ("0", "0", "0")):
            raise RuntimeError(f"expected clean whole-wave replay\n{log}")
    elif (not trace or trace[1] != "1" or int(trace[2]) < 2 or trace[3] != "0" or
          "replaying wave" in log):
        raise RuntimeError(f"expected successful split\n{log}")
    symbols = run(["readelf", "-sW", obj], env).stdout
    if len(re.findall(rb"\bOBJECT\s+LOCAL\b", symbols)) != 2 or obj.read_bytes().count(b"split-state\0") != 1:
        raise RuntimeError(f"unexpected static storage or string copies\n{symbols.decode()}")
    run(["gcc", main, source, "-o", ref])
    run(["gcc", main, obj, "-o", exe])
    if run([exe], timeout=10).stdout != run([ref], timeout=10).stdout:
        raise RuntimeError(f"switch control flow differs from GCC (replay={replay})")
    print(f"PASS extended switch control flow and static storage (replay={replay})")


def check_split(gpucc, source, counts, *, split=True):
    exe, ref = source.with_suffix(""), source.with_suffix(".gcc")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUCC_")}
    env["GPUCC_TRACE"] = "1"
    log = run([gpucc, "-nostdinc", source, "-o", exe], env).stderr.decode()
    trace = re.search(r"\[TRACE-D1\] functions=2 workers=\d+ IR capacity=\d+ "
                      rf"switches=0 chunks=(\d+) retries=0 {counts}$", log, re.M)
    chunks = int(trace[1]) if trace else -1
    scheduled = chunks >= 2 if split else chunks == 0
    if not scheduled or "replaying wave" in log or "native stack limit" in log:
        raise RuntimeError(f"unexpected {source.stem} scheduling (expected {counts})\n{log}")
    run(["gcc", source, "-o", ref])
    if run([exe], timeout=10).stdout != run([ref], timeout=10).stdout:
        raise RuntimeError(f"{source.stem} output differs from GCC")
    return chunks


def if_chain(gpucc, root):
    source = root / "chain.c"
    arms = []
    for i in range(321):
        # A mid-chain jump skips the adjustment in the skeleton.
        jump = " goto done;" if i == 160 else ""
        arms.append(f"if (x == {i}) {{ total += {5 * i + 1};{jump} }}")
    source.write_text("""
extern int printf(const char *, ...);
int pick(int x) {
    int total = x + 3;
    """ + "\n    else ".join(arms) + r"""
    else { total -= 13; }
    total += 17;
done:
    return total;
}
int main(void) {
    for (int i = -1; i <= 321; ++i) printf("%d\n", pick(i));
    return 0;
}
""")
    chunks = check_split(gpucc, source, "chains=1 sequences=0")
    print(f"PASS 321 braced conditions, final else and goto, {chunks} chunks")


def loop_chain(gpucc, root):
    # Two long arms put the cut just before slot 2. The continue must
    # reach the for increment, while a matched arm still runs the suffix.
    source = root / "loop_chain.c"
    body = """
extern int printf(const char *, ...);
int pick(int x) {
    int total = x, visits = 0;
    for (int i = 0; i < 8; ++i) {
        int slot = (x + i) % 6;
        if (++visits > 0 && slot == 0) {
            continue;
        } else if (slot == 1) {
            int n = 2;
            do {
""" + "                total += n;\n" * 150 + """
            } while (--n);
        } else if (slot == 2) {
            total += i;
        } else if (slot == 3) {
            break;
        } else if (slot == 4) {
            goto done;
        } else {
""" + "            total -= i + 1;\n" * 100 + r"""
        }
        total += i + 17;
    }
    total += 101;
done:
    return 100 * total + visits;
}
int main(void) {
    for (int x = 0; x < 6; ++x) printf("%d\n", pick(x));
    return 0;
}
"""
    source.write_text(body)
    chunks = check_split(gpucc, source, "chains=1 sequences=0")
    if chunks != 2:
        raise RuntimeError(f"expected two loop chain fragments, got {chunks}")
    # A nested switch must not gain access to the lower loop threshold.
    source.write_text(body.replace("total += i;", "switch (i) { default: total += i; }"))
    check_split(gpucc, source, "chains=0 sequences=0", split=False)
    print("PASS two loop chain fragments, continue, break, goto and nested switch exclusion")


def assignments(gpucc, root):
    source = root / "assignments.c"
    # Each fragment depends on the preceding value of x. Observe every store.
    stores = "\n".join(f"x += {i + 1}; a[{i}] = x;" for i in range(360))
    source.write_text("""
extern int printf(const char *, ...);
void fill(int *a, int x) {
""" + stores + r"""
}
int main(void) {
    int a[360];
    for (int x = -19; x <= 19; x += 38) {
        fill(a, x);
        for (int i = 0; i < 360; ++i) printf("%d\n", a[i]);
    }
    return 0;
}
""")
    chunks = check_split(gpucc, source, "chains=0 sequences=1")
    print(f"PASS 360 dependent assignments and stores, {chunks} chunks")

    # Change only the prefix. A full, large branch gets one extra task,
    # while an unbraced enclosing conditional must retain control of it.
    branch = "if (x > 0) {" + "x += 2;" * 96 + "} else {" + "x -= 3;" * 96 + "}"
    original = source.read_text()
    for prefix, extra in [(branch, 1), ("if (x < 0) " + branch, 0)]:
        source.write_text(original.replace(stores, prefix + "\n" + stores))
        actual = check_split(gpucc, source, "chains=0 sequences=1")
        if actual != chunks + extra:
            raise RuntimeError(f"expected {chunks + extra} tasks for branch prefix, got {actual}")
    print("PASS assignment suffix with independent and nested branch prefixes")


def statements(gpucc, root):
    # Both unbraced else clauses must stay with their respective if.
    branches = [f"if (x & {1 << (i % 5)}) if (x & {1 << ((i + 1) % 5)}) "
                f"total += {i}; else total ^= {i}; else total += {i + 1};" for i in range(140)]
    for name, split, statement in [
        ("statements", True, "while (j < 3) { total += j++; }"),
        ("do_while", False, "do { total += j++; } while (j < 3);"),
        ("constant_p", False, "if (__builtin_constant_p(x)) total += 12;"),
    ]:
        source = root / f"{name}.c"
        source.write_text("\n".join([
            "extern int printf(const char *, ...);",
            "int pick(int x) {",
            "    int total = x + 7, j = x % 4;",
            "    if (x < 0) goto done;",
            "    for (int i = 0; i < 3; ++i) { int term = x + i; total += term; }",
            *branches[:70],
            "    if (x == 9) return total * 3;",
            statement,
            *branches[70:],
            "done: return total + 17;",
            "}",
            "int main(void) {",
            '    for (int x = -1; x < 32; ++x) printf("%d\\n", pick(x));',
            "    return 0;",
            "}", ""]))
        chunks = check_split(gpucc, source, f"chains=0 sequences={int(split)}", split=split)
        print(f"PASS {source.stem} control flow, {chunks} chunks")


def dead_after_return(gpucc, root):
    source, obj, exe = root / "dead.c", root / "dead.o", root / "dead"
    # A new fragment starting at x = 2 must not resurrect the dead call.
    source.write_text("extern int missing(void);\nint main(void) { int x; x = 0; {" +
                      ";" * 4096 + "} return x; x = 2; return missing(); }\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUCC_")}
    run([gpucc, "-nostdinc", "-c", source, "-o", obj], env)
    if re.search(rb"\bmissing\b", run(["readelf", "-rW", obj]).stdout):
        raise RuntimeError("unreachable call emitted a relocation")
    run(["gcc", obj, "-o", exe])
    run([exe], timeout=10)
    print("PASS no call to an undefined function after a return")


def case_scope(gpucc, root):
    source, exe = root / "scope.c", root / "scope"
    # The break bypasses a declaration whose scope still covers case 1.
    source.write_text("""
int v = 11;
int f(int x) {
    switch (x) {
    case 0: {""" + ";" * 4096 + """} break;
    static int v = 7;
    case 1: return v;
    default: break;
    }
    return 0;
}
int main(void) { return f(1) != 7; }
""")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUCC_")}
    run([gpucc, "-nostdinc", source, "-o", exe], env)
    run([exe], timeout=10)
    print("PASS case label uses the local static after a break")


def nested_labels(gpucc, root):
    source, exe = root / "labels.c", root / "labels"
    source.write_text("""
int pick(int x) {
    int y = 0;
    switch (x) {
    case 0: {""" + ";" * 1001 + """}
        if (x < 0) case 1: case 2: y += 7;
        break;
    default: y = 1;
    }
    return y;
}
int main(void) {
    return pick(0) != 0 || pick(1) != 7 || pick(2) != 7 || pick(3) != 1;
}
""")
    run([gpucc, "-nostdinc", source, "-o", exe])
    run([exe], timeout=10)
    print("PASS consecutive labels inside an unbraced conditional")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=Path("build/gpucc"))
    compiler = parser.parse_args().gpucc.resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        test(compiler, Path(directory), 300, retry=True)
        test(compiler, Path(directory), 830, single=True)
        test(compiler, Path(directory), 3600)
        extended(compiler, Path(directory), replay=False)
        extended(compiler, Path(directory), replay=True)
        if_chain(compiler, Path(directory))
        loop_chain(compiler, Path(directory))
        assignments(compiler, Path(directory))
        statements(compiler, Path(directory))
        dead_after_return(compiler, Path(directory))
        case_scope(compiler, Path(directory))
        nested_labels(compiler, Path(directory))
