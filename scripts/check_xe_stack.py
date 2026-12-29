#!/usr/bin/env python3
"""Check the native parser's frame charges against the final Xe-HPG assembly.

Run after ocloc with IGC_DumpToCurrentDir=1 IGC_VISAOptions=-output in a
directory containing one kernel image. The two stacks grow independently.
Check both bounds separately, in bytes per SIMD thread.
"""

import argparse
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from pathlib import Path
import re
import subprocess


LIMITS = (116 * 1024, 96 * 1024)
STACK_BYTES = 128 * 1024
CALL = re.compile(r"\bcall\s+\(.*?\)\s+(\S+)\s+(\S+)")

# (scratch, private) bounds in KiB. Calls with many live registers mostly
# consume scratch, whereas local arrays consume private storage.
FRAME_KIB = {
    # IGC folds these into their callers. If it emits a separate call the
    # assembly check below also checks that frame against its own charge.
    "eval_primary": (0.5, 0.5),
    "try_fast_eval_int_const": (0.5, 0.5),
    "skip_gnu_attrs": (0.5, 0.5),
    "parse_const_expr": (0.5, 0.5),
    "eval_const_expr_lt": (0.5, 0.5),
    "parse_type_name": (0.75, 0.75),
    "eval_prec": (1.25, 1.25),
    "check_const_p_range": (1.25, 1.25),
    "ensure_type_complete": (1.25, 1.25),
    "eval_cond": (4, 4),
    "eval_unary": (2, 2),
    "parse_enum_spec": (3, 3),
    "parse_type_specifiers": (4, 4),
    "parse_declarator": (4, 4),
    "parse_struct_body_fields_dev": (5, 5),
    "parse_struct_or_union": (7, 7),
    "emit_global_init": (4, 4),
    "eval_global_scalar_init": (5, 5),
    "try_fast_eval_int_const_full": (7, 7),
    "resolve_expr_type_id": (11, 11),
    "emit_binary_op": (1.75, 1.75),
    "emit_cast_slow": (1.25, 1.25),
    "emit_cast": (0.5, 0.5),
    "skip_dead_expr": (1, 1),
    "skip_dead_stmt": (1, 1),
    "gen_expr": (0.5, 0.5),
    "gen_cond": (0.5, 0.5),
    "gen_cond_tail": (1.75, 0.5),
    "gen_primary": (1.25, 0.5),
    "gen_primary_addr": (1.75, 1.25),
    # va_arg keeps a block-scope typedef table live across parse_type_name.
    "gen_primary_builtin": (2.25, 2.75),
    "gen_primary_stmt_expr": (1.5, 0.5),
    "try_gen_primary_complit": (1.75, 1.25),
    "gen_addr": (1.5, 0.5),
    "gen_postfix_addr": (2, 1.25),
    "gen_postfix": (2.25, 1.25),
    "gen_unary": (2, 1),
    "gen_assign": (2.5, 0.75),
    "gen_local_init": (2.25, 2),
    "gen_stmt": (3.25, 1.5),
    "gen_stmt_switch": (2.75, 1),
    "is_range_const_bool": (2.75, 2.75),
    "is_range_pure_const": (4, 4),
    "gen_call": (2.5, 4.5),
    "gen_binop": (4.25, 6),
    "try_gen_call_inline": (5, 7.25),
    "gen_local_decl": (4.75, 12),
    "gen_inline_asm": (5, 20),
}


def frame_bytes(name):
    return tuple(int(1024 * v) for v in FRAME_KIB[name])


@dataclass
class Frame:
    calls: set = field(default_factory=set)
    scratch: int = 0
    private: int = 0
    changes: list = field(default_factory=list)
    writes: int = 0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_image(path, kernel):
    # Verify what the Level Zero runtime will allocate. IGC's warning reports
    # the initial estimate, before any private-memory override.
    info = subprocess.check_output(["readelf", "-p", ".ze_info", path], text=True)
    info = info.partition("kernels_misc_info:")[0].replace("\\n", "")
    sections = re.split(r"\n\s*- name:\s+", info)
    entry = [s for s in sections if s.splitlines()[0].strip() == kernel]
    require(len(entry) == 1, f"{path}: no unique kernel {kernel} in .ze_info")
    fields = dict(re.findall(r"(\w+):[ \t]+(\w+)", entry[0]))
    require(fields.get("simd_size") == "8" and fields.get("grf_count") == "128"
            and fields.get("has_stack_calls") == "true", f"{kernel}: unexpected Xe stack ABI")
    for key in ("spill_size", "private_size"):
        require(int(fields.get(key, 0)) >= STACK_BYTES, f"{kernel}: missing or insufficient {key}")


def assembly(path):
    # Only call targets start new functions. The other labels include basic
    # blocks and return sites. Local subroutines share the caller's frame.
    calls = {}
    with path.open() as source:
        kernel = source.readline().removeprefix("//.kernel ").strip()
        for line in source:
            if "call" not in line or line.startswith("//"):
                continue
            m = CALL.search(line)
            if m:
                register, target = m.groups()
                require(target not in calls or calls[target] == (register == "r127.0"),
                        f"inconsistent calling convention for {target}")
                calls[target] = register == "r127.0"
            elif re.search(r"\bcall\w*\s+\(", line):
                raise ValueError(f"unsupported call in {kernel}: {line.strip()}")

    frames = {kernel: Frame()}
    label = kernel
    current = frames[label]
    total = None
    negatives = {}
    with path.open() as source:
        for line in source:
            if line.startswith("//.spill size "):
                total = int(line.split()[-1])
            elif line.endswith(":\n") and line[:-2] in calls:
                label = line[:-2]
                require(label not in frames, f"duplicate call target {label}")
                current = frames[label] = Frame()
                negatives.clear()
            elif "call" in line and not line.startswith("//") and (m := CALL.search(line)):
                current.calls.add(m[2])
            elif "vISA_SP +=" in line or ("r127.2<1>" in line and "mov " in line):
                m = re.search(r"r127\.2<1>:\w+.*?\s(0x[0-9A-Fa-f]+):", line)
                require(m and not current.scratch, f"unexpected scratch prologue in {label}")
                current.scratch = int(m[1], 16)
            elif "mov (1|M0)" in line and " -" in line:
                m = re.search(r"(r\d+\.\d+)<1>:d\s+(-\d+):\w+.*; \$(\d+)", line)
                if m:
                    negatives[m[1], m[3]] = int(m[2])
            elif "r127.6<" in line and "addc " in line:
                # The first add allocates locals. Argument pushes before a
                # call use positive immediates. Pops materialize a negative
                # constant in a register with the same vISA instruction ID.
                m = re.search(r"r127\.6<0;1,0>:ud\s+(0x[\da-fA-F]+|r\d+\.\d+).*; \$(\d+)", line)
                require(m, f"unrecognized private stack adjustment in {label}")
                delta = int(m[1], 16) if m[1].startswith("0x") else negatives.get(m.groups())
                require(delta, f"unknown private stack adjustment in {label}: {line.strip()}")
                current.changes.append(delta)
            elif "r127.6<1>" in line and "mov (1|M0)" in line:
                current.writes += 1

    require(not calls.keys() - frames.keys(), f"missing targets {calls.keys() - frames.keys()}")
    for name, f in frames.items():
        stack_call = name == kernel or calls[name]
        require(bool(f.scratch) == stack_call, f"unexpected frame for {name}")
        require(f.writes == len(f.changes) + (name == kernel), f"untracked private SP write in {name}")
        if stack_call:
            require(f.changes and f.changes[0] > 0, f"missing private frame in {name}")
        args = f.changes[int(stack_call):]
        require(len(args) % 2 == 0 and all(a > 0 and a == -b for a, b in zip(args[::2], args[1::2])),
                f"unbalanced argument stack in {name}")
        f.private = (f.changes[0] if stack_call else 0) + max(args, default=0)
    require(total == sum(f.scratch for f in frames.values()), f"{kernel}: inconsistent vISA spill total")
    return kernel, frames


def guards(frames):
    # Import here because the source generator uses frame_bytes().
    from lower_device_recursion import DECL, FUNC, GROUPS

    modules = {name: module for module in (DECL, FUNC)
               for _, group in GROUPS[module] for name in group.split()}
    labels = [label for label, f in frames.items() if f.scratch and label.startswith("L_f")]
    symbols = [re.sub(r"_GenXClone(?:_\d+)?$", "", re.sub(r"^L_f\d+_", "", name)) for name in labels]
    names = subprocess.check_output(["c++filt", "--no-params", *symbols], text=True).splitlines()
    result = {}
    for label, full_name in zip(labels, names, strict=True):
        name = full_name.split("::")[-1]
        if name in modules:
            result[label] = (name, frame_bytes(name))
    require(result, "no guarded stack calls found")
    return result


def check(kernel, frames, verbose=False):
    guarded = guards(frames)
    # Cut edges at the next guard. Charge any remaining nonrecursive
    # helper chain to the preceding guard (or to the kernel at the root).
    # An unguarded cycle makes this topological sort fail.
    edges = {name: f.calls - guarded.keys() for name, f in frames.items()}
    sizes = {}
    errors = []
    for label in TopologicalSorter(edges).static_order():
        f = frames[label]
        sizes[label] = tuple(own + max((sizes[callee][i] for callee in edges[label]), default=0)
                             for i, own in enumerate((f.scratch, f.private)))
        if label in guarded:
            name, charge = guarded[label]
            scratch, private = sizes[label]
            detail = f"{name}: scratch {scratch}, private {private}, charge {charge} bytes"
            if verbose:
                print(detail)
            if scratch > charge[0] or private > charge[1]:
                errors.append(detail)

    # The callee prologue runs before NativeFrame can reject the call.
    for i, kind in enumerate(("scratch", "private")):
        root = sizes[kernel][i]
        extra = max(sizes[label][i] for label in guarded)
        if root + LIMITS[i] + extra > STACK_BYTES:
            errors.append(f"{kind}: root {root} + {LIMITS[i]} + unchecked {extra} exceeds 128 KiB")
    require(not errors, f"{kernel}: native stack limit exceeded\n" + "\n".join(errors))
    print(f"{kernel}: verified {len(guarded)} native frames, root scratch/private {sizes[kernel]} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--kernel")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    try:
        files = list(args.directory.glob("*_entry_*.asm"))
        images = list(args.directory.glob("*.bin"))
        require(len(files) == len(images) == 1, f"expected one assembly and one image in {args.directory}")
        kernel, frames = assembly(files[0])
        require(not args.kernel or kernel == args.kernel, f"expected {args.kernel}, got {kernel}")
        check_image(images[0], kernel)
        check(kernel, frames, args.verbose)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Xe stack check: {exc}\n")


if __name__ == "__main__":
    main()
