# Reproduce the GPU measurements

The [GPU journey](gpu-computing.md) explains what each experiment teaches. Start with
`just gpu::info` on a Metal-equipped Mac. All seven crates share one Cargo workspace and lockfile.
The default members build the portable CPU, Python and live components. GPU recipes
enable the matching backend feature (`metal`, `wgpu` or `cubecl`). Run `just ci` for
the portable workflow and `just gpu::check` for backend compilation and linting.
Use `just gpu::test` on a physical GPU. Run all recipes from the repository root;
the root `justfile` declares the [`gpu`](../gpu.just) module.

Use the [historical million-path experiment](#historical-million-path-benchmark) to reproduce the original GPU findings, or the [unified benchmark](#unified-european-gbm-benchmark) for the later controlled and optimized comparison. The [RNG chapter](random-number-generation.md) isolates sample generation from pricing.

## Benchmark environment

| | Recorded configuration |
|---|---|
| Hardware | Apple M3 Max, 10 performance and 4 efficiency CPU cores, 30 GPU cores, 36 GB unified memory |
| OS and build | macOS 26.6.2 arm64, stable Rust 1.100.0, LLVM 23.1.5, release LTO, one codegen unit |
| Runtime | AC power, power mode 0, default Rayon thread count, no custom Rust compiler flags |
| GPU software | objc2-metal 0.3.2, wgpu 30.0.2, CubeCL 0.11.4. Native Metal fast math disabled; wgpu and CubeCL used backend compiler defaults |
| Device inspection | The inspected pipeline reported 32 lanes per SIMD group, up to 1,024 threads per group, 32 KiB of group memory and a recommended working set of 30,150,672,384 bytes |

Benchmarks ran serially. Timing repetitions reuse a seed, so they measure latency
variation on a fixed workload. A **warm median** is the middle measured time after a
warm-up, with pipelines and buffers ready. Full pricing time includes draws, submission,
synchronization, output access and aggregation as applicable. A GPU timestamp covers
only the device interval. Component medians need not sum to the median total.

Thermal state and concurrent system load were unquantified. Only Xcode Command Line Tools
were available. Metal exposed timestamp sampling at stage boundaries; lane utilization,
register pressure and occupancy were unmeasured. To inspect first-call costs or latency
tails, run the shared-draw benchmark with 101 repetitions. Driver caches may persist across
processes.

![Cold setup and warm measurement lifecycle](assets/benchmark-lifecycle.svg)

## Interpret timing boundaries

The shared-draw Metal run at one million paths records 0.097 ms of device time,
but 11.166 ms of full pricing time. Host dispatch includes device execution and
waiting: do not add device time to it again. The Philox-plus-tree comparison
against Rayon changes RNG and precision, so it measures complete implementations,
not pure hardware speedup. See [performance engineering](gpu-architecture.md#8-performance-engineering).

<a name="reproduce-the-readme-table"></a>

## Historical million-path benchmark

| Implementation | Random draws | Payoffs | Mean and variance | Warm median |
|---|---|---|---|---:|
| Sequential Rust | CPU, ChaCha8 | CPU | CPU | 14.72 ms |
| Parallel Rust (Rayon) | CPU, ChaCha8 | CPU | CPU | 1.60 ms |
| Native Metal, shared draws | CPU, ChaCha8 | GPU | CPU | 11.17 ms |
| wgpu, shared draws | CPU, ChaCha8 | GPU | CPU | 11.75 ms |
| CubeCL, shared draws | CPU, ChaCha8 | GPU | CPU | 13.83 ms |
| Native Metal, GPU draws | GPU, Philox | GPU | CPU | 4.750 ms |
| Native Metal, GPU draws and reduction | GPU, Philox | GPU | GPU | **0.269 ms** |

These are the historical complete-price warm medians, retained independently of the newer unified session. The first five rows share logical ChaCha8 samples; the last two use Philox. GPU payoffs use FP32, whereas the native CPU reference uses FP64. The final row uses GPU aggregation.

Price a European call with 1,000,000 paths, forward 67,931.42, strike 72,000, expiry
0.21 years, annual volatility 0.3833 and zero rate. Each GPU group contains 128 threads.
The seed is 42. CPU arithmetic is FP64 (64-bit floating point). The Apple GPU kernels use
FP32 (32-bit), which can change arithmetic results even on identical draws.

```sh
just gpu::bench metal  1000000 128 11 42 call
just gpu::bench wgpu   1000000 128 11 42 call
just gpu::bench cubecl 1000000 128 11 42 call
just gpu::reduce all   1000000 128 101 42 call
```

The first command supplies the sequential CPU, Rayon and shared-draw Metal rows.
The next two use the same Rust harness and logical draws. Each warms up once and times
11 calls. CPU normals are rounded once for GPU input. The first three commands use
ChaCha8; the reduction command uses GPU Philox draws. Read its `cpu` and `tree` rows
for the last two historical table times. Both price identical GPU paths with a warm-up and 101
timed calls. The tree's p95 and p99 were 0.349 and 0.593 ms. These are separate benchmark
runs on the same host. The 6× comparison includes changes in RNG and precision.
[Metal](../benchmarks/results/metal.csv) · [wgpu](../benchmarks/results/wgpu.csv) · [CubeCL](../benchmarks/results/cubecl.csv) · [Reduction](../benchmarks/results/reduction.csv)

For an arithmetic control, run `just gpu::cpu-control parallel 1000000 128 11 42 call`.
It computes payoffs on the CPU in FP32 with the same input and host FP64 reduction as
the shared-draw GPU experiment. Run `just gpu::validate` to check shared-sample pricing
against the CPU reference and analytical Black-76 prices across seeds and contracts.
[Validation results](../benchmarks/results/validation.csv)

![Controlled precision, hardware, RNG and aggregation experiments](assets/benchmark-controls.svg)

### Historical Python baseline and comparability

The [earlier CPU benchmark](journey.md#3-the-same-in-rust-then-in-parallel) includes
NumPy, sequential and parallel Numba, and sequential and parallel Rust through PyO3.
It uses the same nominal GBM fixture and one million paths, but a different run and
toolchain. The Python harness warms Numba before timing, uses five repetitions by
default for this fixture, and includes the Python/Rust call boundary. NumPy uses
its own random generator, and Numba's parallel RNG is not deterministic across runs.
The GPU benchmark uses native Rust executables, different repetition counts and
in its fully GPU-native case different RNG and precision.

![Historical Python/Rust and later native GPU measurements](assets/benchmark-python-gpu.svg)

Run `just bench-py` to reproduce the Python/Rust comparison (the full command also
requires the local market snapshot). See [benchmarks/scripts/bench.py](../benchmarks/scripts/bench.py).
The historical panels remain separate runs. The [unified European GBM benchmark](#unified-european-gbm-benchmark)
now runs the controlled and optimized categories in a single session. Its recorded
3 December 2026 results use a different path count; retain the historical results
as their own fixtures.

## Run another experiment

| Question | Example command | Recorded results |
|---|---|---|
| What do dispatch, arithmetic and memory access cost? | `just gpu::fundamentals 1000003 128 11`; `just gpu::private` measures staging through private storage | [Fundamentals](../benchmarks/results/fundamentals.csv) |
| What changes when the GPU generates the draws? | `just gpu::rng 1000000 128 11 42 call` | [Philox](../benchmarks/results/philox.csv) · [shared-draw control](../benchmarks/results/philox-shared-control.csv) |
| How does reduction order affect accuracy and repeatability? | `just gpu::reduce all 1000000 128 21 42 call` | [Reductions](../benchmarks/results/reduction.csv) · [CPU control](../benchmarks/results/reduction-cpu-control.csv) |
| How do Heston paths perform with discrete monitoring? | `just gpu::paths qe asian 100003 76 5` | [Paths](../benchmarks/results/paths.csv) |
| Can strikes share terminals when computing Greeks? | `just gpu::greeks 100003 8 11 42` | [Greeks](../benchmarks/results/greeks.csv) |
| Does near-barrier replay improve nested risk accuracy? | `just gpu::risk 10000 1000 1 5 1 10001` | [Risk](../benchmarks/results/risk.csv) |

For a complete serial sweep, choose `metal`, `wgpu`, `cubecl`, `reduce`, `paths`, `greeks`
or `risk`. CSV goes to stdout and build and device details go to stderr.

```sh
mkdir -p out
just gpu::sweep risk > out/risk.csv
```

<details>
<summary>Argument order and benchmark fixtures</summary>

- **Terminal GBM.** After the backend or reduction method, supply paths, width,
  repetitions, seed, call/put, strike, expiry, volatility and forward. Reduction methods
  are `cpu`, `local`, `tree`, `simd` and `atomic`. The latter uses concurrent additions
  whose order can change across runs.
- **Heston.** Choose `euler` or `qe`, then `call`, `put`, `asian`, `barrier` or
  `barrier-early`. Optional arguments are paths, steps, repetitions, seed, width,
  paths per thread, forward, strike, expiry, barrier, initial variance, reversion speed,
  long-run variance, volatility of variance and correlation. Asian monitoring averages
  post-step forwards; the barrier includes the starting forward and knocks out at equality.
- **Greeks.** Supply paths, contracts, repetitions, seed, relative forward bump, absolute
  volatility bump and width. Each expiry has four strikes; maturities advance by 0.21
  years. The default bumps are 0.01 and 0.01. Vega is per one volatility point. Each CSV
  row gives one instrument's numerical results alongside the time for the **entire book**.
- **Risk.** Supply outer scenarios, inner paths, five-position book blocks, repetitions,
  seed, batch rows, width and confidence. The sample book contains four vanilla positions
  and a daily monitored knock-out. Each block shares one pool of inner draws across today's
  seven quadrature valuations and tomorrow's scenarios. The CPU selects
  `max(1, ceil((1 − confidence) × scenarios))` losses in FP64. For 10,000 scenarios
  and 0.99 confidence, binary floating-point rounding gives 101 tail members.

</details>

<details>
<summary>Engineering notes and deeper investigations</summary>

- **Random streams.** Philox4x32-10 keys each draw by seed and counter
  `[path_id, 0, time_step, dimension]`. A change in group width preserves the draws.
  Mapping to open-interval uniforms avoids log(0) in the Box–Muller normal transform.
  Its finite FP32 resolution bounds the radius at about 5.77, a limitation for extreme tails.
- **Precision.** The reduction tree merges counts, means and squared deviations in pairs.
  Subtracting a common offset helps preserve small variance for deep in-the-money options.
  Same-shock replay isolates rounding differences; independent seeds are needed to study
  Monte Carlo convergence.
- **Backends.** Metal compiles shader source at runtime. wgpu translates WGSL to Metal
  through Naga. CubeCL specializes Rust kernels and feeds generated Metal code through
  wgpu. Use `CARLO_SHADER_LOG=1` with the wgpu benchmark or `CUBECL_DEBUG_LOG=stderr`
  with CubeCL to inspect generated code. The Heston, Greeks and risk experiments ran on
  native Metal. The experimental metal-oxide path required a pinned nightly compiler and
  the Xcode Metal Toolchain at assessment time.
- **Historical record.** The original phase reports retain exact buffer layouts, acceptance
  tolerances, counter tests, profiling limits and optimization comparisons.
  [Phase reports at the published revision](https://github.com/fran0x/carlo/tree/b652e37/docs/gpu)

</details>

## Unified European GBM benchmark

`just bench-all --reps 101` runs the frozen European call across all implementations
and writes CSV to stdout. Add `--cpu-only` for a portable run. Set `--paths`,
`--seed` and `--width` to change the case. Each row gives the forward, strike,
maturity, volatility and logical sample count. Run one command at a time.

| Comparison | What each row measures |
|---|---|
| Controlled | Sequential Rust, Rayon, Metal, wgpu and CubeCL consume the same ChaCha8 draws. Each timed price includes host RNG, FP32 conversion, FP32 payoff evaluation and ordered FP64 host reduction. The paired error is the difference from Carlo's FP64 price on those draws. |
| Optimized | NumPy, sequential and parallel Numba, sequential Rust and Rayon use their usual FP64 pricing pipelines. Metal generates Philox normals and reduces FP32 moments on the GPU. Each row has its own RNG and aggregation costs. Compare price and standard error with Black-76. |

Each implementation runs once before timing the warm repetitions. The first call
is recorded separately and can include Numba JIT or CubeCL lazy compilation.
Device setup and explicit pipeline compilation are reported where the runtime
exposes them. A fresh process can still reuse a driver or Numba disk cache.
CPU optimized rows time the Python call, including the binding for Rust.
Warm end-to-end time covers pricing with resources available. Device time covers
only GPU work. p95 and p99 use nearest-rank observations with at least 100 warm runs.
A blank field means the metric is unavailable or inapplicable.

GPU development and the macOS compilation job use Rust 1.100.0. The portable
crates retain their Rust 1.88 minimum. Cargo resolves optional packages into the
common lockfile. A default locked build selects only the portable crates.
The backend crates own device buffers and runtime-specific unsafe calls.

### Measured on 3 December 2026

![Unified GBM benchmark with separate optimized and controlled panels](assets/unified-gbm-2026-12-03.svg)

Apple M3 Max, 14 CPU cores, 30 GPU cores, 36 GB unified memory, macOS 26.6.2 arm64,
Rust 1.100.0 release with LTO, Python 3.13.14, NumPy 2.5.4 and Numba 0.68.1.
Runs were serial, with default Rayon settings, 14 Numba threads and no custom Rust
flags. System load and thermal state were unmeasured. The call used 100,003 paths,
seed 42, GPU width 128, one first call and 101 warm repetitions.

| Implementation | Controlled, median ms | Optimized, median ms |
|---|---:|---:|
| NumPy | | 0.964 |
| Numba sequential | | 3.617 |
| Numba parallel | | 0.687 |
| Rust sequential | 1.123 | 1.525 |
| Rust Rayon | 1.304 | 0.233 |
| Native Metal | 1.576 | 0.249 |
| wgpu | 1.676 | |
| CubeCL | 2.145 | |

The controlled Metal kernel took 0.018 ms inside a 1.576 ms price. Moving RNG and
aggregation onto Metal brought the complete price to 0.249 ms, close to the optimized
Rayon time of 0.233 ms on this case. The controlled GPU prices differed from the
shared-sample FP64 price of 3,119.026676 by less than 0.00058. Its standard error
was 20.205169 and Black-76 gave 3,127.490665. The optimized Philox estimate used
different paths and has no paired-error entry. The CSV includes all first-call,
warm-tail and device timings. The parallel Numba price is the last measured estimate.
[Recorded GBM rows](../benchmarks/results/unified-gbm-2026-12-03.csv)

For the migration check, the CPU suite passed before and after consolidation
(28 core, 5 live and 9 Python tests), as did five hardware-independent benchmark
tests and eight physical-device tests. All 45 shared-draw validation rows from
`just gpu::validate` matched the pre-migration run at `b708a54` byte for byte.
The dated files above are separate from the original sweeps.
