#!/usr/bin/env python3
"""Count static instructions in the DG2 assembly emitted by the native build.

Pass a D0 or D1 directory, or the *_entry_*.asm file itself. Instruction
sites include all paths, even cold ones. Use the stage timers for runtime
comparisons. Spill and fill counts include saves across calls. The byte
columns sum the encoded payload widths once per site, without weighting
by how many times each path executes.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

from check_xe_stack import CALL, require


FP_MESSAGE = re.compile(r"(load|store)\.ugm\.d32x(8|16|32|64)t\.a32")


def routines(path):
    # Cooperative SYCL kernels may have no stack frame at all. A label
    # starts a new routine only when a call targets it, including clones.
    with path.open() as stream:
        header = stream.readline()
        require(header.startswith("//.kernel "), f"{path}: missing kernel header")
        kernel = header.split()[1]
        labels = {kernel}
        for line in stream:
            if "call" in line and not line.startswith("//") and (match := CALL.search(line)):
                labels.add(match[2])
    return kernel, labels


def count_sites(lines, kernel, labels):
    counts = {name: Counter() for name in labels}
    starts = {kernel: 1}
    current = counts[kernel]
    expected = None
    for number, line in enumerate(lines, 1):
        if line.startswith("//.instCount "):
            expected = int(line.split()[-1])
        code, _, comment = line.partition("//")
        code = code.strip()
        if not code:
            continue
        if code.endswith(":"):
            if code[:-1] in counts:
                current = counts[code[:-1]]
                starts[code[:-1]] = number
            continue
        # Predicates and write-enable markers precede the opcode.
        fields = code.split(None, 2)
        op = fields[int(fields[0].startswith("("))]
        current["insn"] += 1
        if op.startswith("load.ugm."):
            current["load"] += 1
            if ".d8u32." in op:
                current["byte"] += 1
        elif op.startswith("store.ugm."):
            current["store"] += 1
        elif op.startswith("sync."):
            current["sync"] += 1
        elif op == "call":
            match = CALL.search(code)
            require(match, f"unknown call format on line {number}")
            current["stack" if match[1] == "r127.0" else "local"] += 1
        if "spill to FP[" in comment or "fill from FP[" in comment:
            spill = "spill to FP[" in comment
            match = FP_MESSAGE.fullmatch(op)
            require(match and match[1] == ("store" if spill else "load"),
                    f"unknown frame transfer on line {number}: {op}")
            key = "spill" if spill else "fill"
            current[key] += 1
            current[key + "_B"] += 4 * int(match[2])
    total = sum(counts.values(), Counter())
    require(starts.keys() == counts.keys(), f"{kernel}: missing targets {counts.keys() - starts.keys()}")
    require(expected == total["insn"], f"{kernel}: counted {total['insn']} instructions, expected {expected}")
    return total, counts, starts


def inspect(path, top):
    if path.is_dir():
        entries = list(path.glob("*_entry_*.asm"))
        require(len(entries) == 1, f"{path}: expected one entry assembly")
        path = entries[0]
    kernel, labels = routines(path)
    with path.open() as stream:
        total, counts, starts = count_sites(stream, kernel, labels)
    labels = sorted(counts, key=lambda k: (-counts[k]["insn"], starts[k]))[:top]
    symbols = [re.sub(r"_GenXClone(?:_\d+)?$", "", re.sub(r"^L_f\d+_", "", k)) for k in labels]
    names = subprocess.check_output(["c++filt", "--no-params", *symbols], text=True).splitlines() if labels else []
    columns = ("insn", "load", "byte", "store", "spill", "fill", "spill_B", "fill_B", "sync", "stack", "local")
    print(path)
    print(" ".join(f"{key:>7}" for key in columns), "   line  function")
    print(" ".join(f"{total[key]:7}" for key in columns), f"      -  {kernel} (total)")
    for label, name in zip(labels, names, strict=True):
        cells = " ".join(f"{counts[label][key]:7}" for key in columns)
        print(f"{cells} {starts[label]:7}  {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--top", type=int, default=10, help="largest routines per image, 0 for totals")
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top must be nonnegative")
    for path in args.paths:
        inspect(path, args.top)
