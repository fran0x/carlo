# carlo

**An experimental laboratory for high-performance quantitative computing with Rust and Python.**

Carlo explores the intersection of financial mathematics, numerical methods and
computer architecture. It follows quantitative finance problems from their
mathematical foundations through software implementation to execution on modern
CPUs and GPUs.

Starting with the Black–Scholes pricing framework and Monte Carlo simulation,
the project progressively introduces stochastic volatility, path-dependent
derivatives, Greeks, portfolio risk, parallel computing and GPU acceleration.
Bitcoin options and public Deribit market data provide a practical setting for
connecting mathematical models with real financial instruments.

The aim is not just to calculate a price faster, but to understand **why an
algorithm performs differently across architectures, where its bottlenecks are,
and what numerical accuracy is lost or preserved along the way**.

![Three pillars of Carlo: financial mathematics, numerical methods and computer architecture](docs/assets/carlo-research-pillars.svg)

Carlo is a research and educational project, not a trading system.

## Start reading

Choose an entry point according to your interests. The documentation connects
theory, illustrated explanations, source code and reproducible experiments.

| Guide | What you will learn |
|---|---|
| [Financial mathematics and Monte Carlo](docs/concepts.md) | Options, Black–Scholes, Black-76, GBM, Heston, Greeks and risk |
| [The experimental journey](docs/journey.md) | How the project evolves from Python to Rust and GPU computing |
| [CPU and GPU architecture](docs/gpu-architecture.md) | Hardware, memory, SIMD, execution models and numerical precision |
| [GPU experiments and findings](docs/gpu-computing.md) | Where GPU acceleration wins, where it loses, and why |
| [Reproducing the experiments](docs/gpu-benchmarks.md) | Benchmark fixtures, commands, controls and recorded measurements |
| [Interpreting the results](docs/reading-results.md) | Sampling error, calibration, risk and latency |
| [Random number generation](docs/random-number-generation.md) | ChaCha8, Philox, Gaussian sampling, parallel streams and RNG benchmarks |
| [Glossary](docs/glossary.md) | Financial and hardware terminology |

## What the experiments reveal

| Observation | Engineering lesson |
|---|---|
| Historical sequential Rust took 17.0 ms; vectorized NumPy took 11.1 ms | Language choice alone does not determine performance. NumPy executes optimized native code. |
| Parallel Rust reduced the historical GBM time to 2.6 ms | Work decomposition and multicore execution matter. |
| The first Metal pricer took 11.17 ms; native parallel Rust took 1.60 ms | A fast GPU kernel can be surrounded by expensive host-side work. |
| GPU-native random generation and reduction brought pricing to 0.269 ms | Optimize the entire computational pipeline, not just arithmetic. |
| Batched Rayon reduced an eight-contract Greeks calculation from 7.835 to 0.813 ms; batched Metal took 0.420 ms | Reuse work across instruments before comparing hardware. |
| FP32 rounding near a knock-out barrier caused a scenario error of about 260; selective FP64 replay reduced it to 0.0344 | A correct aggregate can conceal an incorrect scenario. Hybrid execution can improve accuracy. |

These observations come from distinct recorded experiments, not a single
universal benchmark. See the [journey](docs/journey.md) and
[GPU findings](docs/gpu-computing.md) for the corresponding fixtures and limitations.

<a name="cpu-vs-gpu-on-the-m3-max"></a>

## Performance: from Python to GPU-native computing

How long does it take to estimate the price of one European BTC call using
one million GBM simulation paths?

In the later Apple M3 Max benchmark, the complete GPU-native Metal calculation
took **0.269 ms**, compared with **1.60 ms** for parallel Rust: approximately
**5.95× faster**, or an effective 3.72 billion terminal paths per second.
This is an implementation-level comparison, not an isolated hardware speedup.

![Historical Python/Rust and later GPU benchmark panels](docs/assets/benchmark-python-gpu.svg)

The earlier Python/Rust measurements use the same nominal fixture but a different
toolchain and benchmark run. Rust in that experiment is called through PyO3;
NumPy and Numba have their own random-number implementations. The panels should
not be used to calculate controlled cross-run speedups.

### Unified benchmark — 3 December 2026

The unified runner now compares the implementations in one serial benchmark session.
The recorded M3 Max run used **100,003 paths**, seed 42, one warm-up and 101 timed
repetitions per implementation. The optimized pipelines use their own generators
and arithmetic; the controlled pipelines share ChaCha8 draws, FP32 payoffs and
FP64 host aggregation.

![Unified GBM benchmark: optimized and controlled implementations](docs/assets/unified-gbm-2026-12-03.svg)

At this workload size, optimized Rayon (0.233 ms) narrowly beat GPU-native Metal
(0.249 ms). The shared-draw GPU implementations retain host RNG and aggregation;
their timings do not represent fully GPU-native execution. These measurements
complement, rather than replace, the historical million-path results below.

[Recorded unified CSV](benchmarks/results/unified-gbm-2026-12-03.csv) ·
[Methodology](docs/gpu-benchmarks.md#unified-european-gbm-benchmark)

### Historical GPU benchmark: execution pipeline

**Machine:** Apple M3 Max, 14 CPU cores (10 performance + 4 efficiency), 30 GPU
cores, 36 GB unified memory, macOS 26.6.2 arm64, Rust 1.100.0, optimized release
build, AC power.

| Implementation | Random draws | Payoffs | Mean and variance | Warm median |
|---|---|---|---|---:|
| Sequential Rust | CPU, ChaCha8 | CPU | CPU | 14.72 ms |
| Parallel Rust (Rayon) | CPU, ChaCha8 | CPU | CPU | 1.60 ms |
| Native Metal, shared draws | CPU, ChaCha8 | GPU | CPU | 11.17 ms |
| wgpu, shared draws | CPU, ChaCha8 | GPU | CPU | 11.75 ms |
| CubeCL, shared draws | CPU, ChaCha8 | GPU | CPU | 13.83 ms |
| Native Metal, GPU draws | GPU, Philox | GPU | CPU | 4.750 ms |
| Native Metal, GPU draws and reduction | GPU, Philox | GPU | GPU | **0.269 ms** |

Each time measures a complete price after warm-up, including synchronization
and aggregation as applicable. CPU reference calculations use FP64; GPU kernels
use FP32. The first five rows share logical random samples (rounded for GPU
input), while the last two use Philox. Small workloads can still favor the CPU.

[Understand the results](docs/gpu-computing.md) ·
[Reproduce the benchmark](docs/gpu-benchmarks.md#reproduce-the-readme-table)

## The learning journey

![Nine stages of the Carlo learning journey](docs/assets/journey-roadmap.svg)

The [full journey](docs/journey.md) explains the implementation, evidence and
lessons behind every stage, from a market snapshot to GPU-native Monte Carlo.

## Architecture

All seven Rust crates share a single Cargo workspace and lockfile. Offline
research and live repricing use the Rust CPU pricing core; GPU executables use
the same financial references and shared benchmark infrastructure. The core does
not depend on GPU runtimes.

![Carlo architecture: unified Cargo workspace with opt-in GPU backends](docs/assets/carlo-architecture-unified.svg)

| Component | Responsibility |
|---|---|
| [`crates/carlo`](crates/carlo) | Financial models, analytical Black-76, deterministic CPU Monte Carlo, Greeks and portfolio risk |
| [`python`](python) | Market-data retrieval, NumPy/Numba baselines, calibration and analysis |
| [`crates/carlo-py`](crates/carlo-py) | PyO3 bindings connecting Python workflows to the Rust core |
| [`crates/carlo-live`](crates/carlo-live) | Read-only Deribit ticker consumption and live CPU repricing |
| [`crates/carlo-bench`](crates/carlo-bench) | Shared benchmark fixtures, timings, numerical controls and RNG experiments |
| [`crates/carlo-metal`](crates/carlo-metal) | Native Metal pricing, RNG, reductions, Heston, Greeks and risk |
| [`crates/carlo-wgpu`](crates/carlo-wgpu) | Shared-draw terminal pricing via wgpu/WGSL |
| [`crates/carlo-cubecl`](crates/carlo-cubecl) | Shared-draw terminal pricing using CubeCL's Metal backend |
| [`benchmarks/scripts`](benchmarks/scripts) | Unified benchmark runner, RNG runner, validation, sweeps and plotting |
| [`benchmarks/results`](benchmarks/results) | Historical and current recorded CSV measurements |
| [`justfile`](justfile) and [`gpu.just`](gpu.just) | Root developer interface and GPU recipe module |

Ordinary Cargo commands select the default members (`carlo`, `carlo-py`,
`carlo-live`). GPU binaries require the explicit `metal`, `wgpu` or `cubecl`
feature. The shared lockfile includes optional dependencies even when they are
not compiled. Native Metal and the current CubeCL configuration require macOS.

### From Black–Scholes to Monte Carlo

Black-76 is the forward-price formulation of the Black–Scholes–Merton framework
under consistent carry, volatility and discounting assumptions. Carlo uses
observed expiry forwards and a zero-interest-rate convention.

Black-76 provides the analytical reference for European GBM pricing. Monte Carlo
estimates the same expectation numerically and extends naturally to more complex
models and path-dependent contracts. The financial model, numerical algorithm
and execution backend are distinct choices.

[Mathematical derivation and implementation](docs/concepts.md#blackscholes-and-black-76-the-same-pricing-framework)

## Technology stack

| Layer | Technologies |
|---|---|
| Financial models and risk | Black-76, GBM, Heston, Asian and knock-out payoffs, Greeks, VaR and expected shortfall |
| Numerical methods | Monte Carlo, common random numbers, Euler and martingale-corrected QE, hierarchical moments |
| Python | NumPy, Numba, SciPy, QuantLib, pandas |
| Rust | Rayon, PyO3, ChaCha8 |
| GPU | Metal via objc2-metal, wgpu/WGSL, CubeCL Rust-based kernels |
| GPU algorithms | Philox, Box–Muller, threadgroup reductions, batched simulation and guarded FP64 replay |
| Market data | Deribit public REST and WebSocket APIs |
| Validation | Analytical references, paired numerical comparisons, statistical checks and reproducible benchmarks |

The [hardware guide](docs/gpu-architecture.md) discusses SIMD, memory hierarchy,
threadgroups, occupancy, arithmetic intensity and precision. These are engineering
concepts explored in the lab, not a claim that every possible optimization has
been implemented or measured.

## Correctness and reproducibility

- Invalid numerical inputs are checked and return errors in the supported pricing APIs.
- The CPU Monte Carlo engine uses fixed random streams and a fixed merge order so
  sequential and parallel Rust runs are bit-identical for the same configuration.
- GPU experiments use shared-sample validation, FP64 references and analytical
  comparisons where applicable; CPU/GPU bitwise equality is not assumed.
- Benchmark reports distinguish device timing from complete pricing latency, and
  recorded measurements from conceptual illustrations.
- Only the `fetch` and `live` workflows contact Deribit, through public, read-only
  market-data APIs.
- Linux CI runs `just ci` and CPU benchmark/RNG smoke tests with locked dependencies.
  macOS CI builds, lints and runs hardware-independent tests for GPU crates.
  Physical GPU tests are run explicitly on suitable hardware. Dependency audits
  run weekly and on dependency changes.

## Quick start

Install [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/) and
[just](https://github.com/casey/just). The Python workflow uses Python 3.13,
managed by uv.

### CPU and Python — no market data required

```bash
just tools        # check prerequisites and install Python dependencies
just ci           # formatting, lints, tests and Rust API docs
just bench-rs     # CPU microbenchmarks (Criterion)
```

### Market data, calibration and pricing

These workflows use public data and do not require a trading account.

```bash
just fetch        # download a local Deribit snapshot
just calibrate    # fit Heston; write data/heston.json and out/smile.png
just checks       # compare models and implementations against the snapshot
just bench-py     # Python/Rust timings in out/bench.md; requires snapshot
just live --instrument BTC-29JAN27-72000-C --max-messages 50
```

The live instrument is an example from the recorded experiment; select a
currently listed instrument when necessary.

### GPU computing — Apple Silicon / Metal

GPU experiments share the root Cargo workspace. Each GPU recipe enables its backend
feature automatically. The following commands use fixed financial fixtures.

```bash
just gpu::info                              # inspect device and pipeline limits
just gpu::check                             # format and lint GPU crates
just gpu::test                              # include physical-device tests
just gpu::fundamentals 1000003 128 11         # compute and memory experiments
just gpu::bench metal 1000000 128 11 42 call  # shared-draw terminal pricing
just gpu::bench wgpu 1000000 128 11 42 call
just gpu::bench cubecl 1000000 128 11 42 call
just gpu::reduce all 1000000 128 101 42 call  # GPU RNG and reduction comparison
```

All commands run from the repository root. The root `justfile` declares `mod gpu`, loading `gpu.just`;
there is no separate GPU workspace or separate command entry point. Run `just`
for the complete recipe list, `just --list gpu` for module recipes (legacy `gpu-*` aliases remain supported), or follow the [GPU reproduction guide](docs/gpu-benchmarks.md).

### Unified benchmarks and random numbers

These fixed-fixture experiments do not require a market-data snapshot. Omit
`--cpu-only` on a supported physical GPU to include the GPU implementations.
Run performance measurements serially.

```bash
mkdir -p out
just bench-all --cpu-only --paths 100003 --reps 101 > out/gbm-cpu.csv
just bench-all --paths 100003 --reps 101 > out/gbm.csv
just rng-bench --cpu-only --paths 100003 --reps 101 > out/rng-cpu.csv
just rng-bench --paths 100003 --reps 101 > out/rng.csv
```

[Unified benchmark methodology](docs/gpu-benchmarks.md#unified-european-gbm-benchmark) ·
[RNG chapter](docs/random-number-generation.md) ·
[Recorded RNG results](benchmarks/results/rng-2026-12-03.csv)

### Contributing

The default branch is protected. Create a feature branch, validate the change
locally, and open a pull request. The `ci` and `gpu-build` checks must pass before
squash merging; resolve review conversations and keep the branch up to date.
Run physical-device tests on a suitable GPU for GPU execution changes. Do not
push directly to `main` or bypass its ruleset.

## Scope and limitations

- Carlo does not place trades or model orders, fees, funding or backtests.
  Pricing uses a zero-interest-rate convention.
- VaR uses a built-in sample book and assumed market shocks, not imported private
  positions or historically estimated shocks by default.
- Heston approximates the observed volatility surface. Model/market differences
  are not trading signals.
- Advanced GPU experiments use native Metal on Apple Silicon. The terminal GBM
  experiments compare Metal, wgpu and CubeCL; equivalent advanced implementations
  across every backend are not claimed.
- FP32 GPU arithmetic can introduce numerical errors, especially for small
  finite differences and discontinuous barrier payoffs.
- Published CPU and market comparisons refer to the dated snapshot and machine
  described in the [journey](docs/journey.md#reproducing-these-numbers); GPU
  results use the [recorded GPU environment](docs/gpu-benchmarks.md#benchmark-environment).
  Results will vary with hardware, software and workload.
- Downloaded market data is not committed because Deribit's redistribution terms
  are unchecked. The fitted `data/heston.json` parameters are included.

## Licence

[MIT](LICENSE). The licence does not cover Deribit data you download.
