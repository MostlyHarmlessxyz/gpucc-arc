"""Exercise native D1 switch splitting, replay and bounded worker storage."""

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=Path("build/gpucc"))
    compiler = parser.parse_args().gpucc.resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        test(compiler, Path(directory), 300, retry=True)
        test(compiler, Path(directory), 830, single=True)
        test(compiler, Path(directory), 3600)
