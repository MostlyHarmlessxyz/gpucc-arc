# Intel Arc A750

The default build runs **preprocessing** on an Arc A750 through SYCL and Level
Zero. Use `-E` to inspect the source that would enter the lexer. The Intel
executable currently rejects requests for object code. Use `BACKEND=cuda` for
the complete compiler, including architectures A through D and daemon mode.

## Build and run

Run these commands from the repository root. The build looks for `icpx` on
PATH and in the system and per-user oneAPI compiler installations. Set
`ICPX=/path/to/icpx` on the make command line to select another installation.
The SYCL loader and Level Zero adapter must be visible to the dynamic linker.

```fish
make -j
./build/gpucc -E --profile tests/c99_torture.c -o build/torture.i

make -j BACKEND=sycl SYCL_MODE=jit
./build/gpucc -E -DVALUE=7 -Iinclude example.c
make -j BACKEND=sycl SYCL_MODE=aot

make -j BACKEND=cuda GPU_ARCH=sm_86
make test BACKEND=cuda GPU_ARCH=sm_86
```

The release target uses `-std=c++17 -O2 -fsycl -fsycl-device-code-split=per_source`
with `-fsycl-targets=spir64_gen -Xs "-device acm-g10"`. JIT uses
`-fsycl-targets=spir64`. Artifacts live under `build/sycl/{aot,jit}` and
`build/cuda/<architecture>`. The active compiler at `build/gpucc` is a hard
link so executable-relative builtin header discovery still works. Set
`GPUCC_INCLUDE_DIR` when running a mode-specific executable outside the repo.
The standalone `build/gpucc-client` needs only GCC and the C runtime.

`-E` accepts ordinary input, include, macro and batch options. With several
files it writes the expanded sources to stdout in argument order. A single
source can use `-o`. The driver keeps the VFS on the device across waves and
retries a smaller undelivered wave on memory exhaustion. A single TU that
does not fit fails with a diagnostic. Set `GPUCC_VRAM_BUDGET_MB` to a
nonnegative integer to restrict the process's device USM budget in MiB.

## Validated environment

| Component | Value |
|---|---|
| Host | Arch Linux x86-64, i915 |
| oneAPI DPC++/C++ | 2026.3.0_625-1 |
| Intel compute runtime | 26.44.40734.8-1 |
| Intel graphics compiler | 1:2.44.5-1 |
| Level Zero loader | 1.34.0-1 |
| GCC and Clang | 16.2.1 and 23.1.7 |
| GPU | Arc A750, PCI 8086:56a1, IP 12.55.8 |
| Execution resources | 448 EUs, 28 Xe-cores, 8 hardware threads per EU |
| Global memory | 8,128 MiB, single allocation up to 4,294,959,104 bytes |
| Local memory | 65,536 bytes per group, up to 1,024 work-items |
| Subgroups | 8, 16 and 32 lanes |
| Arithmetic | 64-bit atomics available, no hardware FP64 |

The runtime checks the backend, vendor and PCI device ID. An unavailable
A750 is an error even if an integrated Intel GPU or an OpenCL CPU device is
available. It reserves the larger of 512 MiB and 15% of total memory. Peak
USM in the profile counts live application allocations and excludes
driver-managed resources. Device kernels use integer encodings for the
standalone floating-point tests. FP64 driver emulation is unnecessary.

## Verification

```fish
make -j BACKEND=sycl SYCL_MODE=jit all test-sycl-stages
make -j BACKEND=sycl SYCL_MODE=aot all test-sycl-stages
uv run --no-project python -B scripts/check_preprocess.py
uv run --no-project python -B scripts/check_preprocess.py --benchmarks
```

The stage tests cover USM, async errors, atomic publication, subgroups,
local memory, hierarchical scans, noncommuting nine-state DFA composition,
stable radix sorting, integer IEEE arithmetic, bounded parser stacks, VFS
uploads and preprocessing. The macro tests exercise two guarded header
closures of over 96 KiB across 32 TUs, cloning and refreshing snapshots,
source and header changes, boundary-spanning macros, error recovery and
a forced-header expansion containing 9 MiB of payload.

The comparison script checks the exact JIT and AOT fixture bytes and runs
both original and preprocessed programs through GCC as a test oracle. It
compares exit status, stdout and stderr. It passes GCC's major and minor
versions to the preprocessor because the project's default userspace
predefines omit them. Otherwise glibc emits compatibility typedefs for
`_Float32` and related types that conflict with GCC's builtin types.
The `-E` implementation itself does all C preprocessing on the GPU.

For the original CUDA comparison, copy `tests/test_preprocess.cu` into
a checkout of `15c7fcf`. On an idle RTX 3090 with CUDA 11.8, bind the
selected card by UUID in `CUDA_VISIBLE_DEVICES` and run

```fish
mkdir -p build
/usr/local/cuda-11.8/bin/nvcc -O2 -std=c++17 -arch=sm_86 tests/test_preprocess.cu -o build/test_preprocess
./build/test_preprocess --dump-pp > build/cuda.pp
```

Copy the binary dump back and run
`uv run --no-project python -B scripts/check_preprocess.py --cuda-dump build/cuda.pp`.
The fixture uses private headers and preserves TU byte ranges, whitespace
and NUL terminators. On the current CUDA tree, use
`make test-preprocess BACKEND=cuda GPU_ARCH=sm_86` for the additional
overflow and recovery cases.

## Preprocessing measurements

`--benchmarks` uses the unpacked `benchmarks/zlib-1.3.1` and
`benchmarks/sqlite-amalgamation-3470200` trees. Each row covers five
separate processes with warm OS and driver caches. Wall time includes
startup, output capture and shutdown. P95 uses nearest rank, the maximum
of five samples. The kernel column sums individual device execution
intervals for each run and reports their median. A first uncached JIT
build can add tens of seconds of host compilation.

| Sources | Mode | Median wall | P95 wall | Median kernels | Peak USM |
|---|---|---:|---:|---:|---:|
| zlib 1.3.1, 15 TUs | AOT | 211.6 ms | 224.7 ms | 62.2 ms | 2,276.2 MiB |
| zlib 1.3.1, 15 TUs | JIT | 214.0 ms | 219.9 ms | 57.5 ms | 2,276.2 MiB |
| SQLite 3.47.2, 2 TUs | AOT | 366.5 ms | 400.3 ms | 197.7 ms | 2,295.2 MiB |
| SQLite 3.47.2, 2 TUs | JIT | 346.4 ms | 356.9 ms | 190.6 ms | 2,295.2 MiB |

Both modes produced identical bytes. A 16 MiB budget split zlib into five
waves and preserved the output. The default favors more independent
expansion workers. The directive and expansion kernels use SIMD16 and
128 GRFs. Trials of SIMD16/32 with 128/256 GRFs all matched the fixture.
The Intel compiler reported spills in both kernels in all four builds.
SIMD32 increased spills, and the 256-GRF mode did not show a consistent
enough improvement to enable it by default.

## Remaining work

CUDA runtime comparison requires an idle reference card. The SYCL lexer,
structural index, declaration environments, native IR and x86 lowering,
ELF generation and daemon are still pending. Only preprocessing macro
snapshots are available on Intel. The full `make test BACKEND=sycl`
continues to require native object generation and fails at the first C99
compilation until that work is complete.

The floating-point routines and parser stack are independently tested.
`uv run --no-project python -B scripts/lower_device_recursion.py --out build/parser-headers`
uses the Clang JSON AST to transform 317 parser calls in 11 recursive
groups into explicit continuations. Generated headers go in the build
tree. This is a standalone source transformation. Type traversal, the
remaining D helpers and per-worker stack integration are still required.
