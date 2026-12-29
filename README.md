# gpucc-arc

**An experimental C compiler that runs on the Intel Arc A750 and emits
x86-64 Linux object files.** The default build uses Intel oneAPI SYCL and
Level Zero. The CUDA backend remains available for NVIDIA GPUs.

This is a fork of Kristian Klemon's [gpucc](https://github.com/kklemon/gpucc)
at [`15c7fcf`](https://github.com/kklemon/gpucc/commit/15c7fcf6ddff818b627531815f4acb3fce88c94c).
The original project provides the CUDA compiler, C frontend, intermediate
representation (IR), x86-64 encoder and ELF emitter. This fork adds an
Intel GPU backend and tunes the compiler for the A750's 8 GiB of memory.
The executables keep their original names, `gpucc` and `gpucc-client`.

[Arc setup and tests](docs/intel-arc.md) · [Performance](#full-parse-performance) · [Upstream RFC](https://github.com/kklemon/gpucc/issues/9) · [MIT license](LICENSE)

## Try it on an Arc A750

Use x86-64 Linux with Intel oneAPI DPC++/C++ and its OpenMP GPU offload
tools, the Intel compute runtime, `ocloc`, Level Zero headers and loader,
Clang, Python 3.10+, `uv`, GNU Make 4.3+, GCC and binutils. Check that
`sycl-ls` lists the A750 under Level Zero. The compiler checks for PCI ID
`8086:56a1` and stops if the device is unavailable.

```fish
git clone https://github.com/MostlyHarmlessxyz/gpucc-arc.git
cd gpucc-arc
make -j4
./build/gpucc --profile tests/c99_torture.c -lm -o build/torture
./build/torture
```

The last command should report `C99 TORTURE SUITE: 39 PASSED, 0 FAILED`.
Run `make test` for the standard suites and `make test-sycl-stages` for
individual GPU stages. The first build can take several minutes and
several GiB of RAM per concurrent parser compilation. See the
[tested toolchain](docs/intel-arc.md#validated-environment) for versions.

## What runs on the GPU

With the default Architecture D pipeline, the A750 preprocesses and
tokenizes C, indexes braces, resolves declarations, parses function
bodies and generates IR. It also optimizes IR, allocates registers,
encodes x86-64 instructions and emits ELF64 objects. The host collects
source files, schedules work, handles assembly that needs a host
assembler, writes the objects and runs the system linker.

- **Parsing.** The ahead-of-time (AOT) build uses bounded native GPU
  recursion for declaration analysis (D0) and function parsing (D1).
  The SYCL stack implementation runs on the GPU as well. Independent
  declarations and parts of large functions can run in parallel.
- **Floating point.** Integer arithmetic implements binary32 and binary64
  literal conversion and constant folding on a device without hardware FP64.
- **Memory.** The Intel backend budgets device allocations and can retry
  smaller batches. A single translation unit must still fit in memory.
- **Repeat builds.** The daemon can reuse IR for an unchanged preprocessed
  input after checking the compilation settings. The measurements below
  disable that optimization.

## Full-parse performance

Median warm client time in milliseconds, including object writes and
excluding linking. Lower is better.

| Workload | Arc A750 · AOT | RTX 3090 · CUDA 11.8 |
|---|---:|---:|
| [C99 torture](tests/c99_torture.c) | 24.13 | 13.77 |
| [Kernel features](tests/kernel_features_test.c) | 13.62 | 6.38 |
| [Inline assembly](tests/asm_torture.c) | 12.16 | 14.31 |
| Two precompiled headers | 10.07 | 4.72 |
| zlib 1.3.1 | 33.44 | 20.33 |
| SQLite 3.47.2 | 117.65 | 72.70 |

Each row covers 40 A750 requests and 20 RTX 3090 requests. The hosts used
different CPUs and system headers. All 240 A750 requests reran lexing,
D0 and D1 with zero IR hits. File data, directive plans and configured
precompiled headers stayed warm. Only inline assembly finished faster
on the A750.

For context, the [first complete A750 measurements](docs/intel-arc.md#architecture-d-measurements-before-the-parser-refactor)
recorded 1,437.5 ms for SQLite and 198.2 ms for zlib using AOT. Those
historical results predate the parser and code generation changes.

To run the C99 benchmark on the A750, use the harness from the repository
root. It checks the generated program against GCC.

```fish
uv run --no-project python -B scripts/bench_arc.py --no-ir-reuse --workload c99
```

See [full results and P95 timings](docs/intel-arc.md#full-parsing-on-the-a750-and-rtx-3090)
and [daemon reuse rules](docs/intel-arc.md#resident-arch-d-requests).

## Other builds

For the SYCL just-in-time build, run `make -j4 BACKEND=sycl SYCL_MODE=jit`.
For an RTX 3090 with the CUDA toolkit installed, run

```fish
make -j4 BACKEND=cuda GPU_ARCH=sm_86
make test BACKEND=cuda GPU_ARCH=sm_86
```

The last build selects the executable at `build/gpucc`. Run
`make -j4 BACKEND=sycl SYCL_MODE=aot` to switch back to the A750.

## Scope and limitations

C99 and GNU C support is incomplete. Diagnostics are limited, some flags
are ignored, and large or deeply nested inputs can hit parser limits.
See [known limitations](docs/intel-arc.md#limitations) before trying a new
codebase. The A750 is the only Intel GPU validated here.

The original [architecture](docs/architecture.md), [benchmark](docs/benchmarks.md),
[Linux boot](docs/linux-kernel.md) and [daemon](docs/daemon.md) documents
describe the upstream CUDA implementation. The Linux boot and FFmpeg
results have yet to be reproduced on Arc.
