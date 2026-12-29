# Intel Arc A750

The default build targets the Intel Arc A750 through SYCL and Level Zero.
Architecture D runs the C frontend, IR generation, register allocation,
x86-64 encoding and ELF64 emission on the GPU. GNU assembly can use the
in-process assembler or GNU `as`. Executable builds use the host C driver
only to link completed objects.

## Build and run

Run these commands from the repository root on x86-64 Linux with Intel
oneAPI DPC++/C++ including its OpenMP GPU offload tools, the Intel compute
runtime, `ocloc`, the Level Zero headers and loader, Clang, Python 3.10+,
`uv`, GNU Make 4.3+, GCC and binutils. The build looks for `icpx` on PATH,
then in
`/opt/intel/oneapi/compiler/latest` and `~/intel/oneapi/compiler/latest`.
Override it with `ICPX=/path/to/icpx`. The SYCL and Level Zero libraries
must be visible to the dynamic loader. Check `sycl-ls` for a Level Zero
A750 entry.

```fish
make -j4
make test
./build/gpucc --profile tests/c99_torture.c -lm -o build/torture
./build/torture
./build/gpucc -E tests/c99_torture.c -o build/torture.i
./build/gpucc -c tests/asm_torture.c -o build/asm.o
readelf -hSWr build/asm.o
```

To try JIT and then restore the default AOT build, run

```fish
make -j4 BACKEND=sycl SYCL_MODE=jit
make -j4 BACKEND=sycl SYCL_MODE=aot
```

Both SYCL modes compile shared `.cu` files as C++17 with `-x c++ -O2
-fsycl -fsycl-device-code-split=per_source`. AOT uses
`-fsycl-targets=spir64_gen -Xs "-device acm-g10"` and a relocatable
device image per source file. The standalone tests can reuse these images.
JIT uses `-fsycl-targets=spir64`. It moves the expensive Intel device
compilation to first use. Allow several minutes and several GiB of host
memory per concurrent parser compilation. Set `SYCL_CACHE_PERSISTENT=1`
to reuse JIT images across processes. The first build of a new parser
image can still take minutes.

Intermediates live under `build/sycl/{aot,jit}` and
`build/cuda/<architecture>`. The active compiler at `build/gpucc` is a hard
link so executable-relative builtin header discovery still works. Set
`GPUCC_INCLUDE_DIR` to an absolute path when running a mode-specific
executable outside the repo. The standalone `build/gpucc-client` needs
only GCC and the C runtime.

For a private daemon, use a separate socket for each backend and mode.

```fish
set -lx GPUCC_DAEMON_SOCK (mktemp -d)/gpucc.sock
set -lx GPUCC_DAEMON_BIN (realpath build/gpucc)
./build/gpucc --client --profile -c tests/asm_torture.c -o build/asm.o
./build/gpucc-client --profile -c tests/asm_torture.c -o build/asm.o
./build/gpucc --daemon-stop
rmdir (dirname $GPUCC_DAEMON_SOCK)
```

### Optional CUDA build

On an RTX 3090 host with the CUDA toolkit installed, use

```fish
make -j4 BACKEND=cuda GPU_ARCH=sm_86
make test BACKEND=cuda GPU_ARCH=sm_86
```

This selects the CUDA compiler at `build/gpucc`. If both backends share
a build directory, run `make -j4` to select the default AOT compiler again.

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

## Native parser images

The AOT build compiles the recursive workers separately with the oneAPI
OpenMP device compiler. The only C++ for OpenCL code is the one-pointer
entry in `src/xe_entry.clcpp`. The build links its LLVM bitcode with the
worker, translates the result to SPIR-V and runs `ocloc` for DG2. Disabling
switch lookup-table conversion avoids 19-bit and 40-bit integers in the
function parser that caused the tested graphics compiler to fail. The
resulting native images are linked into the executable. They use the same
Level Zero context, in-order SYCL queue, profiling events and device USM
as the rest of the pipeline. No second host runtime schedules the work.

Both paths share the declaration and function workers. The JIT build uses
the explicit stack. The default AOT build uses native recursion for
declarations and for Architecture D function parsing at all wave sizes.
Set `GPUCC_XE_PARSER` before starting an AOT process or daemon to override
the selection.

| Mode | Declaration pass | Function parsing and IR |
|---|---|---|
| `stack` | SYCL, explicit stack | SYCL, explicit stack |
| `decl` | Native recursion | SYCL, explicit stack |
| `native` | Native recursion | Native recursion |

The native declaration pass first identifies common function signatures in
parallel. Each candidate spans at most 128 tokens, with up to eight
parameters and three pointer levels per type. The planner recognizes
sign-first integer spellings such as `unsigned long long int` and
distinguishes explicit `signed char` from plain `char`. An accepted header
contains no internal semicolon or brace, so different workers can record
the results in disjoint portions of a one-word-per-token buffer. The
planner also recognizes simple typedefs, unsized outer array parameters,
callback fields and signatures with one simple callback parameter.

For a wave without an input PCH whose largest TU has at least 4,096 tokens,
the GPU can use two more words per token and a per-TU name table. It
identifies consecutive independent headers, computes their relative
type, symbol, parameter and job offsets, then lets the TU worker reserve
all four ranges once per run. After validating the reservations, separate
work-items publish each header. Repeated declarations share the first
symbol slot. The last definition supplies the final function type, while
each declaration retains its own parameter range.

Names used outside the planned declarations and bodies stay on the
source-order path, so initializers and expressions such as
`__typeof__(f())` can inspect earlier functions. A name collision sends
both names through that path. File-scope assembly disables grouping for
the TU because it can refer to functions in strings. The TU worker also
registers individual headers when the wave lacks space for grouping.

After registration, one work-item per accepted nonempty header resolves
its parameters. A symbol must precede the recorded end of the symbol
table at that declaration. If a typedef was rebound in place or an
identifier could refer to an old-style parameter, D0 restores the
original TU and PCH state and runs again with planning disabled.
The general parser also handles waves without enough space for plans.

The parallel pass reads existing pointer types and records any remaining
pointer depth in the upper two bits of the type ID. Planning
requires enough free bits for this temporary representation. One SIMD32
subgroup per TU scans for unresolved return and parameter types. Its leader
interns return pointers first and clears all temporary bits before
PCH tagging or function compilation. This avoids duplicate allocations.
Internal type numbers can differ from the explicit-stack parser.

The same prepass recognizes file-scope tables with up to 4,096 integer
or character literals, including optional unary signs. It handles flat
arrays, complete rows of a rectangular matrix and records with two union
fields initialized through their first integer members. Each literal
records its distance to the outer brace and its element index. D0 checks
the actual types, sizes and offsets, completes inferred lengths and
reserves zeroed storage in source order. Only after every TU succeeds
does a separate kernel write each element. Negation uses the literal's
promoted type before conversion to the destination. Ragged rows,
designators and compound expressions use the ordinary initializer.

The SYCL declaration tests check inferred lengths, zero padding, late
fallback to the general initializer and both plain character modes.
An explicit file-scope array whose dimension or byte size would wrap
the 32-bit layout fields is rejected before publishing an object.
Nested structs share 2,048 scratch slots per worker. Only fields already
parsed in the enclosing structs occupy slots during a nested definition.
Exhaustion is an error. This also preserves the tail of large callback
tables such as SQLite's 270-member extension API.

The native workers use SIMD8. Each hardware thread has separate 128 KiB
scratch and private stacks. The guards track them independently, with
limits of 116 KiB and 96 KiB respectively. The build checks each charge
against the final DG2 assembly and Level Zero metadata with
`scripts/check_xe_stack.py`. It accounts for helper calls and reserves
space for the kernel and the callee that first hits the guard. A different
compiler or register allocation can change these sizes. Review the
reported frames before changing the bounds.

### Inspecting DG2 assembly

The AOT build retains IGC's `*_entry_*.asm` files alongside the native
images. On a separate test host, copy those directories from the build
host together with the matching executable. To inspect the largest
routines, run

```fish
uv run --no-project python -B scripts/inspect_xe.py build/sycl/aot/native/d0 build/sycl/aot/native/d1 --top 12
uv run --no-project python -B tests/test_xe_isa.py
```

The tool checks the instruction total against `.instCount` and prints
the assembly line where each routine starts. Call targets separate
routines, including compiler-generated clones. `load` and `store` count
UGM instructions, with byte loads also listed under `byte`. `spill` and
`fill` count annotated frame accesses, including register saves across
calls. `spill_B` and `fill_B` sum the encoded payload sizes of those
instructions once per site. `stack` and `local` count call sites using the
stack and local calling conventions. A site may execute many times or never execute.
Use the stage timers to measure its effect on compilation.

The native declaration image has exclusive access to its TU tables.
The function image uses concurrent publication, and neither image uses
the CUDA declaration cache. Specializing these choices removes repeated
mode loads and branches. The shared parser retains runtime selection for
other backends. After a length check, D0 compares names four bytes at a
time, overlapping the last word to avoid reading beyond the name.

The D1 planner assigns 128 work-items to a function. They check
delimiter pairs and reduce eligibility flags and switch spans together.
Ties select the earliest switch. Tag resolution and fragment boundaries
stay in source order. Up to 128 functions use one stable ranking kernel.
Larger batches sort only the significant bits of the longest token count.
The IR checker uses the same group size to validate
branch destinations. The native parser also recognizes empty statements
and discarded integer literals from disabled assertions directly in the
block loop. A standalone direct call in a compound block goes straight
to the call generator after checking for local shadowing and confirming
the callee is a function. Indirect calls and expressions with postfix
operators retain normal expression parsing. Falling off the end of
`int main` returns zero.

Native D1 workers use device stacks and omit the 256 KiB explicit frame
array per worker. The pipeline can keep its scratch allocation for another
batch with the same worker count when memory permits. Each dispatch resets
the per-worker tables. An explicit-stack retry releases the native pool
before allocating frames for the failed jobs. This storage optimization
also applies when `GPUCC_NO_IR_REUSE=1`.

### Stack recovery

When a function hits a guard, the driver checks whether its body only
uses scalar parameters, literals and supported expressions or branches.
If every failed job qualifies, the explicit-stack worker retries just
those functions in their original IR slots. Declarations, strings, calls
and assembly can modify shared state. When a failed job might have done
so, the driver rebuilds declarations and replays the wave. A declaration
stack miss also starts from clean tables. Use `GPUCC_TRACE=1` to see the
number of local retries or a full replay. Both paths run on the GPU.

## Execution and limits

* The runtime checks the Level Zero backend, Intel vendor and PCI device ID.
  An unavailable A750 is an error even if an integrated GPU or CPU is
  visible. The queue is in order and profiling is enabled.
* The directive pass and both D parsers use one-item groups. On the A750,
  adjacent long-running groups slow each other down. For `W` active
  workers, the scheduler launches `2W - 1` groups. Group `2i` runs worker
  `i` and odd groups exit before touching scratch storage. Allocation,
  task strides and trace counts all use `W`. This also applies to switch
  fragments and retries. The mapping is independent of residency order.
* The host packs the file closure into one transfer. Both preprocessors
  check allocation and output limits before gathering expanded chunks.
  The lexer scans nine-state transitions in source order. The structural
  index uses stable radix sorting and sizes the pair key for the TU count
  and brace depth.
* For the explicit stack, `scripts/lower_device_recursion.py` reads Clang's JSON
  AST and rewrites 317 calls in 11 groups of mutually recursive parser
  routines into bounded dispatch loops. A worker has a private view of its
  token streams and a separate stack in device USM. Editing the parser can
  change the call graph. The script rejects unrecognized cycles and changed
  call counts. Inspect the original routines and the corresponding generated
  headers under the mode's `generated/` directory before updating the groups.
  This transformation concerns the compiler's implementation. Input C
  programs can still call themselves recursively.
* The integer IEEE routines round decimal and hexadecimal literals to nearest
  with ties to even. Float literals round directly to binary32 before being
  widened to the token representation. The target uses x86 SSE instructions.
  The existing binary64 computation convention for `long double` remains.
  No FP64 driver emulation is needed.
* D follows reachable functions to a fixed point and sorts jobs by length.
  It can split large switches, braced `if` / `else if` chains and long
  runs of assignments, as well as sequences of complete statements at
  function scope. A braced `for` loop can contain a split conditional
  chain. The loop header, increment, prefix and suffix stay in the
  skeleton, including the targets of `break` and `continue`.
  A large, fully braced `if/else` immediately before
  an assignment sequence can form an additional fragment containing
  the condition and both arms. The skeleton records the surrounding
  control flow and visible locals. Once those snapshots are ready,
  fragments run alongside ordinary functions. Each stitch group copies IR in source
  order and resolves branches, including named jumps between fragments.
  A sequence fragment ending in dead code before the last fragment
  invalidates the split. This prevents the next fragment from emitting
  unreachable calls. A failed split that could have published symbols or
  data causes a fresh declaration pass and a replay with the extended
  splitting rules disabled.
  Isolated switch failures still retry locally. Only identical optimized
  IR without relocations is eligible for sharing machine-code generation.
  Each emitted function keeps its own symbol and address.
* Architectures A, B and C are experimental direct encoders. A assigns a
  TU to a work-item, B distributes a TU's functions over a SIMD16
  subgroup, and C schedules functions in descending token-count order.
  Use D for GNU inline assembly and multi-PCH.
* The runtime reserves the larger of 512 MiB and 15% of total VRAM.
  AOT budgets another 512 MiB per possible native kernel handle. The
  default and `native` allow two handles, `decl` one and `stack` none.
  These private stacks are driver allocations outside the tracked USM total.
  `--batch-size` is an upper bound. The driver discards idle workspaces,
  can abandon cached PCH state, reduces a pending wave and, if needed,
  rebuilds its file closure. A single TU that cannot fit fails with a
  diagnostic. Set `GPUCC_VRAM_BUDGET_MB` before process or daemon startup to
  cap device USM in MiB. The reported peak tracks the process's USM
  allocations. Driver allocations can add to the physical peak.

## Preprocessing on Arc

The directive and expansion kernels use SIMD8. The VFS pass decodes short
`#if` and `#elif` chains in parallel. It recognizes up to four identifier
or `defined` tests joined by a single kind of logical operator. The
interpreter resolves names at their current macro epoch and falls back
to the general evaluator for expressions outside that subset. Simple
integer macros retain the value and signedness parsed at definition time.

An unchanged VFS snapshot can reuse the last wave's macro history, chunk
boundaries and TU ranges. The ordered file IDs and PCH mapping must match.
The daemon also checks source and include directories. Writing new files
into a tracked input directory can invalidate the snapshot, so use a
separate output directory when measuring repeated compiles.
Saving or refreshing PCH state, replacing the VFS, or a failed preprocessing
pass invalidates reuse. Multi-wave requests can replace the saved wave.
The expander still runs on every request. Each worker starts with a 16 KiB
output buffer, claims more chunks as it finishes and retries with larger
buffers if needed. An ordered scan and gather preserve the original bytes.
Use `GPUCC_TRACE=1` to see plan hits, misses, expansion sizes and timings.

## Resident Arch D requests

The SYCL daemon can retain one wave of unoptimized IR after successful
compilation. It still expands macros on every request. Before tokenization,
the GPU checks every preprocessed byte, the ordered file IDs and TU
boundaries, compiler flags, parser mode, PCH table lifetime and per-TU
PCH mapping. A change invalidates the whole wave. Reuse requires a single
wave and enough space in the device memory budget.

The saved state contains dense IR slices and the mutable tables from the
end of D1. Read-only type and data storage stays in the resident pipeline.
Restoration rebinds source pointers and resets the job flags, symbol values,
section layout and relocation offsets that later stages modify. Every hit
runs post-IR reachability, register allocation, x86 encoding, assembly,
ELF layout and object output again.

`--profile` reports `IRHits=1` on a hit. The input check and restoration
are included in `PP`. On a hit the lexer, indexer, D0, sort and D1 times
are zero. On a miss `ParseIR` includes device work for recording the IR.
Set `GPUCC_NO_IR_REUSE=1` **before starting the daemon** to exercise the
whole parser on every request. Existing VFS and directive caches still
operate in that mode.

## Verification

```fish
make -j BACKEND=sycl SYCL_MODE=jit all test-sycl-stages
make -j BACKEND=sycl SYCL_MODE=aot all test-sycl-stages
uv run --no-project python -B scripts/check_preprocess.py
uv run --no-project python -B scripts/check_backend.py --experimental --budget-mb 48
uv run --no-project python -B tests/test_switches.py
uv run --no-project python -B tests/test_parser_recursion.py
uv run --no-project python -B tests/test_parser_jobs.py
uv run --no-project python -B tests/test_ir_reuse.py
uv run --no-project python -B tests/test_xe_stack.py
```

To compare the preprocessor with an earlier executable, run
`uv run --no-project python -B tests/test_pp_equivalence.py --reference /path/to/previous/gpucc --benchmarks`.
It compares the bytes emitted by `-E` and checks diagnostics for invalid
active directives. Omit `--benchmarks` to use only generated fixtures.

The parser test compares objects from both paths, checks nested expressions
and declarations against GCC, and requires traces of native execution and
successful replay. Deep inputs must preserve existing output on failure.
Pass `--reference` with an earlier AOT binary to compare across revisions.

The backend checks compile real executables and compare stdout, stderr
and exit status with GCC. They also inspect ELF symbols and relocations,
link across compilers, compare two PCH groups against disabled PCH,
test archive splitting, and exercise cold and resident error recovery.
The switch test runs each generated function for every arm, compares
objects across repeated builds and checks the trace for single-worker
execution and forced retry. With a 6 MiB USM budget, one worker handles
all nine chunks of the 830-arm switch. The mixed scheduling test checks
67 functions across three TUs with two split switches. A 20 MiB budget
reduced the worker pool from 67 to nine and preserved the GCC results.
Further cases check nested switches, fallthrough, transfers across
fragment boundaries, local static bindings after a jump, and replay after
static storage and strings have been allocated. The conditional-chain
test exercises 321 arms and a final `else`. The assignment test compares
all 360 stores with GCC to check ordering.

The variadic test passes a function pointer and a double through local
typedefs. Resolving `va_arg` against only file-scope types previously
truncated the SQLite shell's logging callback. The regression checks
the pointer and the floating value before invoking the callback.

The separate preprocessor check uses GCC to compile both the source and
the expanded `.i` file to isolate frontend behavior. It supplies GCC's
major and minor versions to select the same glibc definitions. Otherwise
glibc can emit typedefs for `_Float32` and related types that conflict
with a modern GCC's builtin types.

## CUDA differential

For an independent reference, place `tests/test_preprocess.cu` and
`tests/test_lexer.cu` in a checkout of `15c7fcf`. The fixture sources
and all included headers are generated locally in the tests. Use an
idle RTX 3090, with `CUDA_VISIBLE_DEVICES` set to its UUID. On the
reference host run

```fish
mkdir -p build
for stage in preprocess lexer
    /usr/local/cuda-11.8/bin/nvcc -O2 -std=c++17 -arch=sm_86 tests/test_$stage.cu -o build/test_$stage
end
./build/test_preprocess --dump-pp > build/cuda.pp
./build/test_lexer --dump-tokens > build/cuda.tokens
```

After copying the two dumps to the local build directory, run

```fish
uv run --no-project python -B scripts/check_preprocess.py --cuda-dump build/cuda.pp
for mode in jit aot
    ./build/sycl/$mode/test_lexer --dump-tokens > build/$mode.tokens
    cmp build/cuda.tokens build/$mode.tokens
end
```

The A750 modes matched the original CUDA dumps byte for byte. The
preprocessor dump was 13,925 bytes, including whitespace and TU terminators.
The 74,439-byte lexer dump covered 2,030 tokens across eight TUs.
Separate regression inputs exercise changes where the original CUDA
results were incorrect. These include a forced header expanding to 9 MiB
of payload, a builtin macro crossing a 256-byte boundary and a TU nested
65,537 braces deep. The standalone CUDA frontend uses the driver's
48 KiB stack setting.

The CUDA 11.8 regression after the directive changes passed the three
compiler suites, the overflow, boundary and recovery tests, and all ten
groups in `scripts/check_backend.py --experimental`. Its preprocessor
dump matched the original dump and the A750 AOT fixture byte for byte.

## Timing methodology

Unpack zlib 1.3.1 and SQLite 3.47.2 under `benchmarks/zlib-1.3.1` and
`benchmarks/sqlite-amalgamation-3470200`. Use a separate output file
for each executable.

```fish
for mode in aot jit
    uv run --no-project python -B scripts/bench_arc.py --gpucc build/sycl/$mode/gpucc --json build/bench-$mode.json
end
for parser in stack decl native
    uv run --no-project python -B scripts/bench_arc.py --gpucc build/sycl/aot/gpucc --xe-parser $parser --json build/bench-$parser.json
end
uv run --no-project python -B scripts/bench_arc.py --no-ir-reuse --json build/bench-full.json
```

Each workload has a verification run, five independent processes, an explicit
daemon launch and first request, then 20 requests via the C client. OS and
driver caches stay warm. The script records compile wall time including
object output, link time, their sum, per-stage profiles and wave counts.
The client `--help` measurement includes process startup, argument handling
and a socket round trip. P95 is the nearest rank, so the five-process P95
is the maximum. The generated programs must reproduce GCC's stdout, stderr
and exit code. The zlib driver checks a 4 MiB round trip. The SQLite test
inserts 10,000 rows and checks the query results.

The SYCL profile counts actual kernel durations. Host time spent generating
device code can dominate a first JIT request. In one uncached D run on a
minimal program the compiler reported 409.6 seconds of wall time and
9.34 ms of device time. This observation is outside the warm-cache table.
Intel's compiler reported register spills in the general parser, preprocessor
and register allocator. SIMD16 and SIMD32 preprocessor trials with 128 and
256 GRFs all matched the fixture. SIMD32 increased spills and the larger
register file gave inconsistent timing improvements, so 128 GRFs remains
the default.

## Full parsing on the A750 and RTX 3090

The A750 comparison used `2a74b2e` and `3e4c575` in both orders. Both
daemons ran with `GPUCC_NO_IR_REUSE=1`. All 240 warm requests on the new
build reported zero IR hits and positive DFA, tokenization, indexing, D0
and D1 times. The VFS, directive plans and configured PCHs remained warm.
All workloads ran in one wave without memory retries and matched GCC.

The table gives median / P95 wall time in milliseconds, including object
writes and excluding linking. Each A750 column covers 40 warm requests
per workload. The CUDA column covers 20 fresh measurements on an idle
RTX 3090 using the existing CUDA 11.8 SM86 build. The two hosts used
the same workload versions and arguments but different CPUs and system
headers. The last column gives the A750 time at 110% of the CUDA median.

| Workload | Previous A750 | New A750 | RTX 3090 | 110% limit |
|---|---:|---:|---:|---:|
| C99 | 28.84 / 31.25 | 24.13 / 25.28 | 13.77 / 14.08 | 15.15 |
| Kernel | 14.98 / 15.98 | 13.62 / 15.88 | 6.38 / 6.57 | 7.01 |
| Inline asm | 13.67 / 15.50 | 12.16 / 13.29 | 14.31 / 15.51 | 15.74 |
| Two PCHs | 11.54 / 13.49 | 10.07 / 11.37 | 4.72 / 5.10 | 5.20 |
| zlib | 39.52 / 42.31 | 33.44 / 35.44 | 20.33 / 20.57 | 22.36 |
| SQLite | 160.69 / 180.54 | 117.65 / 121.19 | 72.70 / 74.09 | 79.97 |

Only inline assembly met the limit. SQLite's old build varied from
150.75 to 170.96 ms across the two runs. The new build measured 117.59
and 118.03 ms. Median device time for D0 fell from 76.83 to 52.74 ms
and D1 from 37.28 to 36.31 ms. Peak tracked USM fell from 2,869.73 to
2,115.48 MiB. On zlib the loop split raised the fragment count from
17 to 19 with no retries. D1 fell from 13.19 to 11.03 ms. New-process
P95 increased for C99, Kernel and the two-PCH project.

The final DG2 dumps contain 166,606 D0 and 464,314 D1 instructions.
The D0 struct parser grew from 7,748 to 9,544 instructions while its
annotated spill and fill payloads fell from 6,656 / 7,808 to
2,816 / 4,192 bytes. In D1, `gen_binop` still has 7,200 bytes of
annotated spills and 10,560 bytes of fills across its static sites.
Changing the caller-save partition to register 88 or overriding the
spill cache policy gave no consistent speedup. Register 105 caused
`gen_assign` to require 2,752 bytes of scratch against a 2,560-byte
charge. The stack check rejected that image before execution.

## Tiled x86 generation and IR reuse

The A750 comparison used `dd4e4ee` and `77981e8`. Each configuration ran
in both orders, with 40 warm requests and ten new processes per workload.
Each pair below is median / P95 compiler wall time in milliseconds,
including object output and excluding linking. All requests completed in
one wave and the programs matched GCC. The historical RTX 3090 reference
used 20 warm requests on another host. No uncontended card was available
for a new comparison.

| Workload | Previous A750 | A750 without IR reuse | A750 default | Earlier RTX 3090 |
|---|---:|---:|---:|---:|
| C99 | 30.16 / 31.72 | 28.92 / 30.80 | 6.85 / 7.13 | 13.93 / 14.47 |
| Kernel | 14.60 / 15.21 | 14.83 / 16.89 | 5.31 / 5.79 | 6.26 / 6.46 |
| Inline asm | 14.18 / 15.14 | 14.19 / 15.13 | 6.60 / 7.27 | 13.34 / 13.89 |
| Two PCHs | 10.51 / 11.33 | 10.82 / 11.89 | 4.96 / 5.75 | 4.65 / 5.63 |
| zlib | 41.72 / 42.68 | 38.57 / 39.95 | 10.33 / 10.86 | 21.03 / 21.34 |
| SQLite | 169.07 / 171.12 | 150.34 / 151.48 | 21.26 / 21.97 | 73.84 / 76.12 |

All 40 default warm requests for each workload reused the parsed wave.
Those medians were within 10% of the earlier CUDA times or faster.
The CUDA implementation performed parsing on each request. With the
parser enabled on every request, SQLite still took 2.04 times the CUDA
reference and zlib took 1.83 times. The Kernel and two-PCH full-parse
medians increased by 0.23 and 0.31 ms, respectively.

The production D3 path assigns one SIMD32 subgroup to each 32-op tile.
It computes the encoded sizes once, scans tile totals per function and
emits all tiles in parallel. Each branch reads the precomputed byte
position of its target, including the end of a function. The earlier
sizing and lowering kernels contained 44,657 static instructions in
the DG2 dumps. The new indexing, sizing, layout and emission kernels
contain 27,885 in total. The former lowering kernel is still present
in the image for direct tests. The dump builds reproduced both linked
lowering objects byte for byte.

With IR reuse disabled, median `Lower` time fell from 18.36 to 0.30 ms
for SQLite and from 3.20 to 0.11 ms for zlib. Total compiler time fell
11.08% and 7.55% respectively. Retaining the working buffers increased
peak tracked USM in this mode by 42.16 MiB and 3.26 MiB. Default warm
requests use the compacted IR and reached peaks of 2,825 and 1,122 MiB.

New processes never used the snapshot. The default new-process median
fell from 438.59 to 418.85 ms on SQLite and from 250.15 to 244.71 ms on
zlib. For 20 additional daemon requests with a different SQLite version
string each time, every request missed both caches. Median / P95 wall
time fell from 270.88 / 271.90 to 253.90 / 255.47 ms. Each shell reported
the updated version and reproduced the reference queries.

## Parallel parameter construction and field layout

The comparison uses `edd0104` and `5e3c452`. The native D0 entry now
handles consecutive simple signatures in its own loop. During struct
layout it reads each pending field, completes array dimensions when
needed and writes the final record directly. This removes a copy and
a separate pass over fields looking for arrays.

| Native D0 assembly | Before | After |
|---|---:|---:|
| Instructions in the image | 163,140 | 165,114 |
| Instructions in `parse_struct_or_union` | 8,024 | 7,748 |
| UGM loads in `parse_struct_or_union` | 536 | 518 |
| Entry spill / fill bytes across static sites | 2,080 / 4,224 | 1,824 / 3,488 |
| Root scratch / private frame (B) | 1,280 / 4,368 | 1,216 / 4,048 |

The larger D0 image spent less time in the serial worker. Separate
diagnostic builds measured the following median device event times
across 11 warm requests in milliseconds. The completion pass wrote only
literal arrays in the older build. It also wrote 16,954 parameters for
8,521 SQLite headers and 11,183 parameters for 5,090 zlib headers in
the newer build. The final pass scans for missing pointer types.

| Workload | Native worker before | Native worker after | Completion before | Completion after | Pointer types after |
|---|---:|---:|---:|---:|---:|
| SQLite | 104.687 | 73.335 | 0.029 | 0.310 | 0.787 |
| zlib | 9.711 | 7.353 | 0.012 | 0.081 | 0.043 |

The SIMD8 completion and SIMD32 pointer kernels had no annotated frame
loads or stores in the diagnostic dumps. Both use the existing token
plan and parameter storage. A test with 257 prototypes sharing three
pointer levels allocated exactly three pointer types. A separate test
with 512 distinct prototypes, repeated declarations and nine definitions
produced the same object bytes on the old native, new native and
explicit-stack paths.

The D1 native worker image remained byte-identical. The planner moved
one complete 4,274-token conditional out of the SQLite skeleton, increasing
the fragment count from 171 to 172. The zlib count remained at 17.
Neither workload required replay.

The uninstrumented builds ran in both orders on the same A750. The
table gives median / P95 wall time in milliseconds for 40 warm requests
and ten fresh processes per version and workload. Timings include object
writes and exclude linking. Every sample ran in one wave without a
memory retry and the executables matched the GCC references.

| Workload | Warm before | Warm after | New process before | New process after |
|---|---:|---:|---:|---:|
| C99 | 33.54 / 35.04 | 31.15 / 32.24 | 251.48 / 266.00 | 232.68 / 242.53 |
| Kernel | 16.01 / 17.26 | 15.40 / 16.57 | 220.29 / 227.87 | 206.60 / 219.20 |
| Inline asm | 14.60 / 15.39 | 14.61 / 16.48 | 212.64 / 227.62 | 210.34 / 227.14 |
| Two PCHs | 11.17 / 12.16 | 10.89 / 12.58 | 210.80 / 218.13 | 200.40 / 207.14 |
| zlib | 45.24 / 47.30 | 42.91 / 44.67 | 264.10 / 293.64 | 248.76 / 258.11 |
| SQLite | 208.94 / 216.53 | 174.65 / 180.63 | 491.95 / 515.63 | 441.71 / 452.13 |

On SQLite the warm median fell 16.41%. D0 fell from 107.38 to 76.40 ms
and D1 from 43.49 to 37.89 ms. Peak tracked USM rose by 0.43 MiB.
On zlib the warm median fell 5.17%. D0 fell from 10.78 to 8.64 ms and
D1 changed by less than 0.05 ms. Peak tracked USM was unchanged. Warm
P95 increased for inline assembly and the two-PCH project.

With a different SQLite version string on each of 20 requests per
version, median / P95 wall time fell from 313.04 / 319.70 to
279.96 / 287.73 ms. Each request missed the directive cache. Every
generated shell reported the updated version and matched the query
results. CUDA preprocessing of the four production translation units
matched the preceding regression build after whitespace normalization.

## DG2 call frames and long-running tasks

The comparison below uses `32ebd0b` and `ff558fe`. Both AOT builds use
SIMD8 and 128 GRFs. Frame bytes sum the payloads of annotated instructions
across the entire image. The last column is IGC's separate `.spill size`
field. Neither quantity measures runtime memory traffic.

| Image | Instructions | UGM loads | UGM stores | Spill bytes | Fill bytes | Scratch frame sum (B) |
|---|---:|---:|---:|---:|---:|---:|
| D0 before | 205,714 | 8,120 | 4,443 | 50,304 | 69,248 | 33,600 |
| D0 after | 163,140 | 6,824 | 3,441 | 37,888 | 48,992 | 27,840 |
| D1 before | 503,207 | 25,768 | 18,453 | 122,752 | 155,392 | 83,712 |
| D1 after | 464,485 | 24,525 | 17,560 | 111,712 | 134,336 | 78,400 |

In separate diagnostic images, device clock reads lowered to moves from
`tm0.0`. Timestamps at top-level declaration boundaries attributed about
46% of the `sqlite3.c` declaration loop to 5,497 already planned function
headers out of 6,992 declarations. Two tree initializers accounted for
about 30% of the loop in zlib's `trees.c`. The tree and CRC tables now
use parallel writes. The complete `.data` sections of `trees.o` and
`crc32.o` matched the earlier output byte for byte.

The two D0 copies of `try_parse_fast_fnptr_field_dev` originally contained
20,090 and 19,734 instructions. Native workers never create deferred
structs. Removing that path and moving array dimension evaluation out
of the common field routine leaves one 3,022-instruction routine and
an 8,564-instruction evaluator. The build verified 16 guarded D0 frames
and 41 guarded D1 frames with unchanged stack allocations.

The old `gen_stmt`, `gen_assign` and `gen_binop` prologues each saved
2,112 bytes of registers including the frame header. Standalone direct
calls can now bypass those three entries. Timing individual tasks also
identified `sqlite3Select` and `deflate` as the longest jobs in their
respective second waves. Splitting complete statements gave four and
five fragments respectively. SQLite used 171 fragments across 19
functions and zlib used 17 across three, with no replay in either run.

The uninstrumented AOT runs used the same workstation with the competing
compute workload stopped. We ran the old and new versions in both orders,
giving 40 daemon requests and ten fresh processes per version and workload.
All runs completed in one wave and matched GCC. The pairs below give
median / P95 compiler wall time in milliseconds including object writes
and excluding linking.

| Workload | Warm before | Warm after | New process before | New process after |
|---|---:|---:|---:|---:|
| C99 | 35.68 / 37.94 | 34.20 / 35.11 | 255.77 / 262.11 | 240.26 / 260.66 |
| Kernel | 17.22 / 19.19 | 16.52 / 18.55 | 228.55 / 249.35 | 212.56 / 252.30 |
| Inline asm | 15.31 / 16.39 | 15.08 / 16.26 | 229.14 / 242.92 | 210.36 / 254.89 |
| Two PCHs | 11.40 / 13.91 | 11.23 / 12.73 | 211.56 / 229.02 | 202.97 / 235.24 |
| zlib | 54.45 / 56.37 | 45.88 / 50.72 | 278.32 / 311.04 | 259.43 / 275.37 |
| SQLite | 227.20 / 234.95 | 209.67 / 215.84 | 516.86 / 529.81 | 493.42 / 510.03 |

Warm median time fell 7.72% on SQLite and 15.74% on zlib. On SQLite,
D0 fell from 113.63 to 107.26 ms and D1 from 53.61 to 43.58 ms. On zlib,
D0 fell from 14.65 to 10.96 ms and D1 from 18.20 to 13.64 ms. More
fragments increased peak tracked USM by 9.19 MiB for SQLite and 0.86 MiB
for zlib. New-process P95 rose for Kernel, inline assembly and two PCHs.
With ten samples this percentile is the slowest observation.

Changing the SQLite version string on each of 20 additional requests
forced fresh preprocessing. Median / P95 wall time fell from
332.14 / 368.73 to 319.92 / 340.59 ms. Each generated shell reported
the new version and reproduced the reference query results.

The corresponding CUDA 11.8 `sm_86` build passed the C99, kernel and
inline assembly suites on an RTX 3090, plus all ten backend test groups
including A/B/C. Its 13,925-byte preprocessor fixture matched the A750
output. This run exercised the modified shared parser. The CUDA device
images contained changes in both code and constant sections.

## DG2 instruction counts and parallel checks

The native SIMD8 dumps for the same A750 target give these static counts.
Each row includes the entry point and its called routines. The two
columns for frame accesses are subsets of stores and loads.

| Image | Instructions | UGM loads | UGM stores | Spill sites | Fill sites | Sync sites |
|---|---:|---:|---:|---:|---:|---:|
| D0 before | 253,191 | 11,140 | 5,386 | 684 | 1,047 | 18,809 |
| D0 after | 205,714 | 8,120 | 4,443 | 673 | 1,009 | 12,716 |
| D1 before | 576,895 | 31,309 | 20,101 | 1,319 | 1,915 | 47,510 |
| D1 after | 503,207 | 25,768 | 18,453 | 1,285 | 1,849 | 38,716 |

In the signature lookup loop the original DG2 code loaded both names
with `load.ugm.d8u32.a64.ca.ca`. For names of four or more bytes the
new loop uses `load.ugm.d32.a64.ca.ca`. Register saves are still substantial.
The number of D0 stack call sites stayed at 149. Despite fewer spill
and fill sites, IGC's `.spill size` rose from 33,280 to 33,600 bytes for
D0 and from 83,584 to 83,712 bytes for D1. This field sums scratch frames
across routines. The checks on individual frames and live call chains
still passed with the same 128 KiB stack allocations.

Separate diagnostic builds kept the native parser images fixed and
timed the D1 checks with queue events. Across seven runs per build in
alternating order, median SQLite planning time fell from 18.176 to
1.079 ms and IR verification from 5.927 to 0.132 ms. On zlib these
times fell from 5.843 to 0.516 ms and from 1.376 to 0.036 ms. The
planner itself grew from 14,519 to 16,084 static instructions as it
distributed the scans and reduced the results across each group.

The complete AOT comparison used `351f816` and `1be448e`. Running the
two builds in opposite orders gave 40 warm requests and ten new processes
per build and workload. Each pair shows median / P95 compiler wall time
in milliseconds with object writes included and linking measured separately.
All samples completed in one wave and the executables matched GCC.

| Workload | Warm before | Warm after | New process before | New process after |
|---|---:|---:|---:|---:|
| C99 | 36.23 / 37.16 | 34.72 / 36.47 | 253.39 / 284.48 | 254.91 / 279.99 |
| Kernel | 16.18 / 17.26 | 16.27 / 17.74 | 228.49 / 235.47 | 219.51 / 228.30 |
| Inline asm | 15.19 / 16.03 | 15.08 / 16.56 | 224.81 / 256.47 | 223.14 / 238.57 |
| Two PCHs | 11.08 / 13.18 | 11.00 / 12.09 | 220.64 / 247.78 | 212.11 / 238.65 |
| zlib | 61.82 / 65.40 | 52.92 / 54.81 | 288.03 / 304.74 | 274.24 / 300.03 |
| SQLite | 269.68 / 275.40 | 227.86 / 236.62 | 547.96 / 597.38 | 514.32 / 568.66 |

On SQLite, warm median D0 time fell from 129.80 to 113.98 ms and D1
from 79.22 to 54.03 ms. On zlib they fell from 15.20 to 13.93 ms and
from 25.09 to 17.71 ms. The Kernel warm median increased by 0.09 ms.
Warm P95 rose on Kernel and inline asm, and the C99 new-process median
increased by 1.52 ms. Peak tracked USM stayed within 0.02 MiB of the
previous values on both library workloads.

In a separate run with tracing enabled, changing the SQLite version
string on every request forced 20 directive cache misses per build.
The resulting shells reported the requested version and matched the
GCC query results. Median / P95 compiler time fell from 374.63 / 378.05
to 330.47 / 333.83 ms.

For the CUDA 11.8 `sm_86` build, comparison of the five extracted device
images with the preceding regression build found identical contents in
all 178 `.text.*` and 207 `.nv.constant*` sections. The standalone
preprocessor also matched the 13,925-byte A750 output and passed the
overflow, boundary and recovery checks on a 3090.

## Parallel array initialization and function parsing

These runs compare A750 AOT builds of `50f5ed3` and `40a2a08`. The
new build includes the declaration changes in `6a34a00`. Two runs in
opposite order gave 40 unchanged daemon requests and ten new processes
per build and workload. Each pair shows median / P95 compiler wall time
in milliseconds, including object writes and excluding linking. Every
request completed in one wave, and every executable matched GCC.

| Workload | Warm before | Warm after | New process before | New process after |
|---|---:|---:|---:|---:|
| C99 | 37.38 / 39.77 | 36.18 / 38.03 | 255.21 / 276.14 | 256.94 / 267.02 |
| Kernel | 16.29 / 18.49 | 16.09 / 17.16 | 217.76 / 259.82 | 224.12 / 244.60 |
| Inline asm | 15.10 / 17.04 | 14.86 / 16.23 | 211.80 / 232.73 | 213.19 / 244.45 |
| Two PCHs | 11.03 / 13.04 | 10.43 / 11.39 | 204.69 / 243.53 | 207.02 / 217.85 |
| zlib | 69.82 / 72.96 | 60.61 / 67.05 | 287.73 / 309.05 | 290.58 / 305.16 |
| SQLite | 351.88 / 358.31 | 266.39 / 270.76 | 638.05 / 662.56 | 551.63 / 574.58 |

SQLite warm median time fell 24.3%. D0 fell from 144.71 to 129.07 ms
and D1 from 144.43 to 78.28 ms. The 3,017-function trace showed five
switches, two conditional chains and two runs of assignments split into
128 fragments without replay. A separate test changed the SQLite version
string before every daemon request and queried it in each linked shell.
All 20 timed requests missed the directive cache. With tracing enabled,
compiler time fell from 447.13 / 450.41 to 366.09 / 370.92 ms.

The zlib trace showed 12 fragments across `inflate` and `inflateBack`.
D1 fell from 31.12 to 24.70 ms. The callback test verified the decoded
bytes at four compression levels and four input chunk sizes. The SQLite
shell also matched GCC on pragmas, command processing, recursive queries,
window functions, triggers and the diagnostic for a missing table.

New-process medians rose by 1.39 to 6.36 ms on all workloads except
SQLite. The extra fragment storage increased peak tracked USM from
2,791 to 2,818 MiB for SQLite and from 1,118 to 1,121 MiB for zlib.
The earlier RTX 3090 reference in the next section used a different host.

## Scalar work-group scheduling

The A750 measurements compare AOT builds of `31392eb` and `43bfb71`.
Two runs in opposite order gave 40 warm requests and ten new processes
per build and workload. The RTX 3090 reference used CUDA 11.8 and
`sm_86`, with 20 warm requests and five new processes on an idle GPU.
All requests completed in one wave. Each executable matched GCC.

Each pair is median / P95 compiler wall time in milliseconds, including
object writes and excluding linking. Warm requests reuse unchanged
inputs. The two GPU models ran on different hosts, so the comparison
includes differences in host processing, system headers and drivers.

| Workload | A750 warm before | A750 warm after | 3090 warm | A750 new process before | A750 new process after | 3090 new process |
|---|---:|---:|---:|---:|---:|---:|
| C99 | 35.07 / 39.83 | 34.33 / 36.04 | 13.93 / 14.47 | 241.62 / 263.17 | 241.07 / 265.05 | 334.06 / 387.49 |
| Kernel | 16.18 / 18.87 | 15.38 / 15.78 | 6.26 / 6.46 | 213.51 / 235.49 | 205.06 / 232.90 | 322.72 / 333.81 |
| Inline asm | 14.91 / 16.06 | 14.00 / 15.20 | 13.34 / 13.89 | 216.10 / 243.55 | 217.36 / 229.80 | 322.05 / 350.15 |
| Two PCHs | 10.74 / 11.80 | 10.23 / 12.03 | 4.65 / 5.63 | 211.83 / 224.81 | 189.11 / 219.38 | 356.33 / 392.69 |
| zlib | 68.75 / 72.01 | 66.42 / 72.91 | 21.03 / 21.34 | 309.30 / 333.50 | 282.99 / 302.35 | 378.13 / 384.94 |
| SQLite | 490.87 / 502.62 | 344.88 / 356.34 | 73.84 / 76.12 | 822.21 / 841.47 | 628.95 / 642.15 | 444.25 / 445.09 |

SQLite warm median time fell by 29.7%. Median declaration time fell
from 190.36 to 145.02 ms and function parsing and IR generation from
240.83 to 143.20 ms. The corresponding 3090 times were 21.76 and
19.75 ms. The A750's tracked USM peak stayed at 2,791 MiB for SQLite
and 1,118 MiB for zlib. Warm P95 increased slightly for zlib and Two
PCHs, as did the new-process median for inline asm and P95 for C99.

In a separate SQLite test, each daemon request changed the version
string in a temporary copy of `sqlite3.c` and recompiled both TUs.
Every trace showed a directive plan miss. Each linked shell returned
the new string from `SELECT sqlite_version();` and reproduced the GCC
query results. With tracing enabled, 20 requests after the first compile
took 626.25 / 633.66 ms before and 448.51 / 454.98 ms after.

## Preprocessor measurements

These A750 AOT runs compare `9eaccac` and `7c66646`. Two full benchmark
runs per build provide 40 warm daemon samples and ten new processes per
workload. The table shows pooled medians in milliseconds. PP is device
time for preprocessing. Warm compiler time includes object output and
excludes linking. Both builds reuse the validated VFS on unchanged
requests. The new build also reuses the most recent directive plan.

| Workload | Warm PP before | Warm PP after | Warm compiler before | Warm compiler after | Cold PP before | Cold PP after |
|---|---:|---:|---:|---:|---:|---:|
| C99 | 31.31 | 1.99 | 74.13 | 35.36 | 53.02 | 35.14 |
| Kernel | 14.88 | 1.23 | 31.81 | 17.54 | 30.56 | 21.18 |
| Inline asm | 12.03 | 0.49 | 28.26 | 17.69 | 28.53 | 21.81 |
| Two PCHs | 0.60 | 0.26 | 13.77 | 11.67 | 0.46 | 0.41 |
| zlib | 46.53 | 3.64 | 119.51 | 73.43 | 69.38 | 48.95 |
| SQLite | 160.88 | 7.62 | 650.34 | 497.07 | 202.57 | 134.34 |

Host load varied during the runs. SQLite new-process wall time fell from
943.70 to 875.58 ms at the median, while P95 increased from 1127.32 to
1274.64 ms. The zlib new-process medians were close at 364.16 and
361.77 ms. The warm speedups depend on an unchanged input snapshot.

In a separate five-process comparison alternating the two executables
with `-E`, SQLite device time fell from 191.19 to 128.42 ms and zlib
from 60.82 to 43.26 ms. Peak device USM for `-E` fell from 2295 to
1009 MiB for SQLite and from 2276 to 989 MiB for zlib. Every output
matched byte for byte.

## Parallel signature planning and independent stack limits

These A750 AOT measurements compare `4b43746` with `8581209` on the same
machine. The earlier version switched waves above 32 live functions to
explicit stacks. The new version used native recursion at both stages.
Times are compiler wall times in milliseconds. Pairs show median / P95.
The ratio compares warm medians. Every run linked and passed the GCC
output and exit-status comparison.

| Workload | Earlier warm | New warm | Speedup | New process |
|---|---:|---:|---:|---:|
| C99 | 71.61 / 72.23 | 66.65 / 76.88 | 1.07× | 258.90 / 284.03 |
| Kernel | 32.01 / 32.43 | 30.86 / 37.47 | 1.04× | 213.38 / 232.68 |
| Inline asm | 28.35 / 29.25 | 26.53 / 27.72 | 1.07× | 214.89 / 219.81 |
| Two PCHs | 10.99 / 15.17 | 11.92 / 12.73 | 0.92× | 203.95 / 208.86 |
| zlib | 138.71 / 139.63 | 111.38 / 114.78 | 1.25× | 312.58 / 320.28 |
| SQLite | 886.28 / 893.37 | 637.94 / 640.40 | 1.39× | 855.01 / 864.42 |

The earlier guard charged each stack the larger of the two frame sizes.
When forced to run natively, 3 of 152 zlib jobs and 21 of 3,017 SQLite
jobs hit that guard. The independent guards completed both workloads
without replay. SQLite's median function parsing and IR time fell from
404.00 to 240.21 ms. Its declaration pass took 274.13 ms on the earlier
build, 216.39 ms with serial signature recognition (`eb0bfe3`) and
190.04 ms with parallel recognition.

The full suite showed higher P95 times for C99 and Kernel and a higher
median for Two PCHs. In three more runs alternating the order of the
two builds (60 warm samples each), C99 P95 went from 81.07 to 69.46 ms
and Kernel P95 from 34.04 to 32.57 ms. The Two PCHs median was 10.30 ms
before and 10.32 ms after. Treat that workload as effectively unchanged.

## Earlier Architecture D parser comparison

The reference is a fresh A750 AOT run of `c357c66` with SIMD16 explicit
stacks. The two intermediate columns isolate SIMD8 and native declaration
parsing. The default column uses the automatic selection in `f72e285`.
Times are compiler wall times in milliseconds, including object writes.
The first three timing columns are warm medians. Pairs show median / P95.
Speedup compares the reference and default warm medians.

| Workload | Reference | SIMD8 stack | SIMD8 decl | Default warm | Speedup | Default new process |
|---|---:|---:|---:|---:|---:|---:|
| C99 | 117.2 | 92.9 | 77.8 | 71.6 / 72.2 | 1.64× | 262.2 / 277.1 |
| Kernel | 48.3 | 39.4 | 34.3 | 32.3 / 34.2 | 1.49× | 234.6 / 256.7 |
| Inline asm | 40.1 | 33.2 | 29.3 | 27.9 / 28.9 | 1.43× | 219.3 / 245.4 |
| Two PCHs | 11.9 | 12.8 | 10.8 | 10.7 / 12.4 | 1.11× | 209.3 / 215.7 |
| zlib | 199.6 | 156.2 | 139.1 | 139.2 / 140.6 | 1.43× | 356.6 / 374.9 |
| SQLite | 1431.4 | 1046.4 | 889.3 | 890.5 / 897.0 | 1.61× | 1125.0 / 1163.1 |

On SQLite the median declaration phase dropped from 641.0 to 274.2 ms.
Function parsing and IR generation dropped from 582.9 to 404.6 ms using
SIMD8 explicit stacks. On C99, where the default also used native function
parsing, those two phases dropped from 47.4 and 26.9 ms to 18.3 and
11.2 ms respectively.

Forcing `native` for the larger waves triggered an explicit-stack retry
on both workloads. Warm compiler wall time rose to 195.0 / 200.4 ms for
zlib and 1334.2 / 1343.2 ms for SQLite. All measured executables passed
the same GCC comparisons, including requests that required replay.

## Architecture D measurements before the parser refactor

These are the first complete measurements recorded in `c357c66`.
The [full-parse comparison](#full-parsing-on-the-a750-and-rtx-3090)
uses a later baseline (`2a74b2e`) to isolate the latest parser changes.

Each pair is median / P95 in milliseconds. The process and client columns
include object writes. Linking and execution are outside those columns.
Startup and first compilation are separate single measurements. Peak
memory is in MiB. All six workloads used one wave per request.

| Build | Workload | New process | Startup + first | Warm client | Warm GPU | Peak |
|---|---|---:|---:|---:|---:|---:|
| A750 AOT | C99 | 345.3 / 373.1 | 127.2 + 232.2 | 120.9 / 125.3 | 113.8 / 117.4 | 435.4 |
| A750 AOT | Kernel | 243.8 / 259.8 | 114.8 + 140.1 | 48.8 / 51.8 | 42.2 / 45.3 | 136.0 |
| A750 AOT | Inline asm | 267.3 / 289.4 | 124.1 + 134.5 | 38.0 / 40.5 | 29.5 / 31.9 | 103.5 |
| A750 AOT | Two PCHs | 232.3 / 265.6 | 126.9 + 103.8 | 12.4 / 13.4 | 3.6 / 4.1 | 149.1 |
| A750 AOT | zlib | 426.6 / 431.0 | 110.0 + 304.2 | 198.2 / 201.5 | 188.2 / 191.3 | 2406.0 |
| A750 AOT | SQLite | 1705.5 / 1755.9 | 108.5 + 1595.0 | 1437.5 / 1447.6 | 1414.0 / 1419.5 | 4077.5 |
| A750 JIT | C99 | 311.1 / 368.0 | 111.5 + 192.7 | 113.8 / 114.6 | 107.2 / 107.7 | 435.4 |
| A750 JIT | Kernel | 249.8 / 258.8 | 107.1 + 118.0 | 45.8 / 49.7 | 39.6 / 40.0 | 136.0 |
| A750 JIT | Inline asm | 212.7 / 218.7 | 121.9 + 113.8 | 37.2 / 37.9 | 28.8 / 29.2 | 103.5 |
| A750 JIT | Two PCHs | 204.5 / 217.8 | 122.4 + 98.2 | 12.1 / 12.9 | 3.5 / 3.5 | 149.1 |
| A750 JIT | zlib | 398.7 / 429.4 | 113.7 + 289.0 | 197.0 / 200.8 | 187.4 / 190.2 | 2406.0 |
| A750 JIT | SQLite | 1670.6 / 1700.8 | 107.5 + 1569.1 | 1425.8 / 1434.1 | 1401.7 / 1407.1 | 4077.5 |
| 3090 original | C99 | 359.7 / 380.7 | 577.4 + 163.4 | 14.5 / 17.6 | 11.9 / 13.7 | 7697.3 |
| 3090 original | Kernel | 355.6 / 376.8 | 548.3 + 125.3 | 6.1 / 7.2 | 4.0 / 4.2 | 7307.3 |
| 3090 original | Inline asm | 371.2 / 380.7 | 483.2 + 158.1 | 15.8 / 16.9 | 3.2 / 3.3 | 7267.3 |
| 3090 original | Two PCHs | 402.5 / 429.3 | 465.4 + 118.8 | 4.8 / 7.8 | 1.3 / 1.4 | 7319.3 |
| 3090 original | zlib | 357.5 / 496.8 | 597.6 + 179.8 | 20.6 / 22.7 | 17.3 / 18.5 | 8513.3 |
| 3090 original | SQLite | 513.3 / 525.4 | 555.7 + 250.2 | 74.1 / 76.8 | 66.8 / 68.7 | 9071.3 |
| 3090 updated | C99 | 374.6 / 421.8 | 566.0 + 176.0 | 14.4 / 15.6 | 11.8 / 13.5 | 7701.3 |
| 3090 updated | Kernel | 339.0 / 353.6 | 596.9 + 153.1 | 6.5 / 6.8 | 4.1 / 4.4 | 7309.3 |
| 3090 updated | Inline asm | 345.7 / 358.2 | 530.6 + 163.9 | 14.8 / 19.7 | 3.1 / 3.2 | 7271.3 |
| 3090 updated | Two PCHs | 358.6 / 427.3 | 452.1 + 143.7 | 4.7 / 5.4 | 1.3 / 1.4 | 7323.3 |
| 3090 updated | zlib | 303.0 / 345.5 | 479.7 + 170.8 | 20.3 / 21.5 | 17.2 / 17.4 | 8513.3 |
| 3090 updated | SQLite | 426.5 / 470.1 | 502.3 + 272.7 | 73.2 / 76.1 | 67.8 / 69.0 | 9073.3 |

The A750 ran locally. The RTX 3090 ran on a shared host with an idle
card selected by UUID. Both CUDA builds used CUDA 11.8 and native
`sm_86` code. The original revision was `15c7fcf`. Host CPUs, drivers,
filesystem caches and system headers differ. The measurements describe
these installations and do not isolate a hardware speed ratio.

For the A750, peak memory tracks application device USM. The CUDA
column reports whole-card NVML samples, including driver memory.

| Build | Range of median client help times across workloads (ms) |
|---|---:|
| A750 AOT | 0.59–0.69 |
| A750 JIT | 0.56–0.64 |
| 3090 original | 1.12–2.47 |
| 3090 updated | 0.86–1.13 |

## Validation notes

* The original standalone CUDA frontend could fail with an illegal access
  even on `int main(void) { return 42; }`. CUDA 11.8 Compute Sanitizer
  identified a stack overflow in `k_vfs_fold_tmpl_ifs` with the default
  stack. With only the per-thread limit changed to 49,152 bytes the same
  executable went from six memcheck errors to zero. The standalone test
  now sets the same stack size as the compiler. Memcheck on the updated
  frontend with that input and the three repository programs reported
  zero errors.
* The original forced-header overflow case returned 8,126,464 payload
  bytes. The updated preprocessor returns all 9,437,184 bytes. Expansion
  storage and output lengths are checked before gather.
* The CUDA template folder and fallback evaluator reject incomplete
  conditional expressions such as `#if +` in active branches. The archive
  and daemon tests verify that a failed request preserves existing output.
* Both the initial call graph traversal and post-IR pruning must finish
  visiting reachable functions. The former 64-round post-IR limit dropped
  the leaf of a longer chain and produced a call to address zero. The
  regression links and executes the chain across two translation units.
* Offline extraction of the JIT executable with `clang-offload-extract`
  yielded 20 SPIR-V modules with 135 kernel entries, including the
  sizing, emission and IR snapshot kernels. Neither these modules nor
  the two native workers' SPIR-V inputs requested Float64 or contained
  a double-precision type. To check the images at runtime
  with `spirv-dis` from SPIRV-Tools, run
  `uv run --no-project python -B scripts/check_backend.py --gpucc build/sycl/jit/gpucc --check-spirv`
  after building the JIT compiler. The test unsets the FP64 emulation
  overrides before compiling a program containing floating constants.
* Test and benchmark sockets are private. For CUDA memory measurements,
  select a single idle GPU by UUID through `CUDA_VISIBLE_DEVICES` and
  pass `--nvml` to `scripts/bench_arc.py`. It records total device usage
  at 5 ms intervals. NVML includes the driver and can miss shorter peaks.
  Its results are distinct from the tracked SYCL allocation totals.

## Limitations

The byte comparisons preserve two existing frontend limitations. A
`#line` directive does not change the physical source location used for
`__LINE__` and `__FILE__`. A computed include can fail when its expanded
target is missing from the host-discovered file closure.

The A750 port retains scalar type resolution and expression parsing.
CUDA retains additional specialized warp paths and an optional Lean
parser. The benchmark harness leaves the CUDA Lean parser disabled.
Extended splitting normally requires at least 2,400 tokens in the
function and a region covering at least half of it. An `if` chain
directly inside a braced `for` loop can qualify at 1,200 tokens if
the function contains no `switch` and the chain covers at least half
the function. Simple `switch` regions have a separate 650-token minimum.
Kernel-model code, inline assembly, packing pragmas, computed jumps,
`__builtin_constant_p` and other unsupported constructs stay on the
conservative path. Oversized unsplittable bodies can hit parser limits.
The type walker falls back to the ABI memory class when an aggregate
exceeds its traversal limit. Interoperability beyond that limit is
untested. The host linker can warn about unused declarations such as
`tmpnam` from system headers in generated symbol tables.

The adaptive USM budget and `GPUCC_VRAM_BUDGET_MB` apply to the Intel
backend. CUDA retains its native memory pools and device-specific
allocation tiers. CUDA 11.8 reports several indeterminate stack sizes and
warns about the operator and type stacks in the bounded numeric evaluator.
The evaluator checks its stack counts before a reduction.

The original NVIDIA benchmark numbers for other workloads, including
Linux and FFmpeg, have not been reproduced on the A750.
