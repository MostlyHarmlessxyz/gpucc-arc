#!/usr/bin/env python3
"""Compare exact -E output from a reference and candidate gpucc."""

import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_backend import PREPROCESS_ERRORS, check_preprocess_error, require, run
from check_preprocess import compare, workloads


def cases(tmp):
    def write(name, text):
        path = tmp / name
        path.write_text(text)
        return path

    small = write("small.c", r"""#define VALUE 11
#define READ() VALUE
int before = READ();
#define VALUE 23
int after = READ();
#undef VALUE
int VALUE;
#define VALUE 41
#define ADD(a,b) ((a) + \
                  (b))
int sum = ADD(
    ADD(1,
        2),
#if defined(VALUE) && VALUE > 40
    READ()
#else
    0
#endif
);
#line 200 "generated.c"
const char *file = __FILE__;
int line = __LINE__;
""")
    yield "macro history and multiline arguments", ["-nostdinc", small], None

    write("nested.h", "#define ALIAS (42)\n")
    # The VFS discovers literal includes before macro expansion.
    conditions = write("conditions.c", r"""#if 0
#include "nested.h"
#endif
#define HEADER "nested.h"
#include HEADER
#define ALWAYS(x) 0xffffffffffffffffULL
#define MASK (0xffffffffffffffffULL)
#define ZERO (0)
#if MASK
int nonzero;
#endif
#if !ZERO && (MASK > 0) && (ALWAYS(ignored) > ALIAS)
int unsigned_branch;
#endif
#undef MASK
#define MASK (-1)
#if MASK > 0
wrong
#elif MASK < 0 && ALIAS == 42
int signed_branch;
#endif
""")
    yield "signed, unsigned and computed include", ["-nostdinc", conditions], None

    chain = write("chain.c", r"""#define A 1
#define B (0)
#define USE A
#if defined(A) && !defined MISSING && A && !B
int conjunction;
#endif
#if B || !A || defined MISSING || !defined(__LINE__)
wrong
#elif USE && !B
int alias;
#endif
#undef A
#if defined(A) || !defined(B)
wrong
#elif defined B && !defined(A)
int after_undef;
#endif
#define A 0
#if A || B && !defined(MISSING)
wrong
#elif !A && !B && defined(A) && defined(B) && !MISSING
int longer;
#endif
""")
    yield "conditional chains across macro epochs", ["-nostdinc", chain], None

    # The alias at the end must still bind to the following parentheses
    # when a single replacement outgrows the initial output buffer.
    large = write("large.c", '#define LARGE "' + 'q' * 2048 +
                  '"\n#define PLUS(x) (x + 1)\n#define ALIAS PLUS\nconst char *s = ' +
                  'LARGE ' * 20 + '; int n = ALIAS(41);\n')
    yield "expanded output retry", ["-nostdinc", large], None

    # Cross DFA tile and large gap boundaries with identifiers, comments and splices.
    text = "#define LONG_MACRO 17\n"
    for offset, token in [(256, "LONG_MACRO"), (4096, "/* gap */ 2"), (8192, "1\\\n2")]:
        text += f"int x{offset} = "
        text = text.ljust(offset - 1) + token + ";\n"
    boundary = write("boundary.c", text + 'char *s = "LONG_MACRO";\n')
    yield "token boundaries", ["-nostdinc", boundary], None

    empty = write("empty.h", "")
    forced = write("forced.h", "#define POSITIVE(n) ((n) > 0)\n"
                   "#if CLI == 7\n#define BASE 5\nint forced = BASE;\n#endif\n")
    write("shared.h", """#ifndef SHARED_H
#define SHARED_H
#include "empty.h"
#if defined(BASE) && BASE == 5 && MODE == 0
#define RESULT (BASE + CLI)
#elif defined(BASE) && POSITIVE(BASE)
#define RESULT BASE
#else
#define RESULT CLI
#endif
int selected = RESULT;
#endif
""")
    # Reuse one forced header template across batches with distinct dependencies.
    units = []
    for i in range(65):
        change = ("", "#define BASE 29\n", "#undef BASE\n")[i % 3]
        units.append(write(f"unit{i}.c", f"#define MODE {i % 2}\n{change}"
                           '#include "shared.h"\n#include "shared.h"\n'
                           f"int unit{i} = RESULT + {i};\n"))
    yield "forced headers across batches", [
        "-nostdinc", "-DCLI=7", "-include", empty, "-include", forced, "--batch-size", "32", *units
    ], None

    for i, (code, diagnostic) in enumerate(PREPROCESS_ERRORS):
        src = write(f"conditional{i}.c", f"#if ACTIVE\n{code}#endif\nint ok;\n")
        label = diagnostic.decode().removeprefix("active ")
        yield f"inactive {label}", ["-nostdinc", "-DACTIVE=0", src], None
        yield f"active {label}", ["-nostdinc", "-DACTIVE=1", small, src], diagnostic


def check(compilers, name, args, diagnostic=None):
    results = [run([compiler, "-E", *args], check=diagnostic is None) for compiler in compilers]
    reference, candidate = results
    if diagnostic:
        for result in results:
            check_preprocess_error(result, diagnostic)
        compare(candidate.stderr, reference.stderr, f"{name} diagnostic")
    else:
        require(reference.stdout, f"{name} produced no output")
    compare(candidate.stdout, reference.stdout, f"{name} output")
    print(f"PASS {name} ({len(reference.stdout)} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    parser.add_argument("--benchmarks", action="store_true", help="also preprocess zlib and SQLite")
    options = parser.parse_args()
    compilers = [path.resolve(strict=True) for path in (options.reference, options.gpucc)]
    with tempfile.TemporaryDirectory(prefix="gpucc-pp-") as directory:
        for case in cases(Path(directory)):
            check(compilers, *case)
    if options.benchmarks:
        for name, args in workloads():
            check(compilers, name, args)
