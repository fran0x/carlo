# carlo

[![CI](https://github.com/fran0x/carlo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/fran0x/carlo/actions/workflows/ci.yml)
[![Audit](https://github.com/fran0x/carlo/actions/workflows/audit.yml/badge.svg?branch=main)](https://github.com/fran0x/carlo/actions/workflows/audit.yml)
![Rust (CPU core MSRV)](https://img.shields.io/badge/Rust%20core-1.88%2B-orange?logo=rust)
![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An experimental laboratory for high-performance quantitative computing with Rust and Python.**

Carlo explores financial mathematics, numerical methods and computer architecture through derivatives pricing and Monte Carlo simulation.

Using Bitcoin options and public Deribit market data, it follows a quantitative problem from the Black–Scholes framework and stochastic volatility to parallel CPU execution, GPU acceleration and numerical validation. The goal is to understand why algorithms perform differently across architectures, where their bottlenecks lie and how to preserve numerical accuracy.

![Three pillars of Carlo: financial mathematics, numerical methods and computer architecture](docs/assets/carlo-research-pillars.svg)

## Start reading

| Guide | What it covers |
|---|---|
| [Financial mathematics and Monte Carlo](docs/concepts.md) | Options, Black–Scholes, Black-76, GBM, Heston, Greeks and risk |
| [The experimental journey](docs/journey.md) | From Python and market data to Rust and GPU computing |
| [CPU and GPU architecture](docs/gpu-architecture.md) | Memory, SIMD, execution models and precision |
| [GPU experiments and findings](docs/gpu-computing.md) | Where acceleration wins, where it loses, and why |
| [Reproducing the experiments](docs/gpu-benchmarks.md) | Benchmark fixtures, controls, commands and results |
| [Random number generation](docs/random-number-generation.md) | ChaCha8, Philox, Gaussian sampling and reproducible streams |
| [Interpreting the results](docs/reading-results.md) | Sampling error, calibration, risk and latency |
| [Glossary](docs/glossary.md) | Financial and hardware terminology |

<a name="cpu-vs-gpu-on-the-m3-max"></a>

## Performance: from Python to GPU-native computing

A historical Apple M3 Max experiment priced one European GBM call with one million paths in **1.60 ms using Rayon** and **0.269 ms using GPU-native Metal** (5.95× faster). The two implementations use different random generators and precision, so this is not an isolated hardware speedup.

The unified benchmark recorded on **3 December 2026** compares optimized implementations and shared-draw controls in one session, using 100,003 paths and 101 warm repetitions. At this smaller workload, Rayon (0.233 ms) narrowly beat GPU-native Metal (0.249 ms).

![Unified GBM benchmark: optimized and controlled implementations](docs/assets/unified-gbm-2026-12-03.svg)

### What the experiments reveal

- Sequential Rust can lose to optimized NumPy: language choice alone does not determine performance.
- A fast GPU kernel can be surrounded by expensive host-side random generation and aggregation; moving the complete pipeline onto the GPU can change the outcome.
- Sharing simulated terminals across strikes improves both CPU and GPU performance. Compare against an optimized CPU baseline.
- Correct aggregate risk measures can conceal incorrect individual valuations. Selective FP64 replay reduced a recorded near-barrier scenario error from about 260 to 0.0344.

[Historical measurements and methodology](docs/gpu-benchmarks.md#reproduce-the-readme-table) · [Unified benchmark](docs/gpu-benchmarks.md#unified-european-gbm-benchmark) · [Recorded CSV](benchmarks/results/unified-gbm-2026-12-03.csv)

## Architecture

Seven Rust crates share one Cargo workspace and lockfile. The financial core remains independent of GPU runtimes; native Metal, wgpu and CubeCL are opt-in backend executables.

![Carlo architecture: unified workspace and opt-in GPU backends](docs/assets/carlo-architecture-unified.svg)

```text
carlo/
├── Cargo.toml / Cargo.lock
├── justfile
├── gpu.just                 # Just module
├── crates/
│   ├── carlo/               # financial models and CPU reference
│   ├── carlo-py/            # Python bindings
│   ├── carlo-live/          # live market-data repricing
│   ├── carlo-bench/         # shared benchmark infrastructure
│   ├── carlo-metal/
│   ├── carlo-wgpu/
│   └── carlo-cubecl/
├── benchmarks/              # scripts and recorded results
├── python/                  # reference implementations
├── data/                    # snapshots and calibration
└── docs/                    # illustrated guides
```

Default Cargo builds select `carlo`, `carlo-py` and `carlo-live`. GPU commands enable their respective backend features. Native Metal and the current CubeCL configuration require macOS.

Carlo uses the zero-rate forward formulation of Black–Scholes, known as Black-76, as an analytical reference for Monte Carlo. See [the mathematical relationship](docs/concepts.md#blackscholes-and-black-76-the-same-pricing-framework).

## Quick start

Install [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just). Run from the repository root; uv manages Python 3.13.

```bash
just tools
just ci

# CPU benchmarks; no market snapshot required
just bench-all --cpu-only
just rng-bench --cpu-only

# GPU experiments on a Metal-equipped Mac
just gpu::info
just gpu::bench metal
just gpu::reduce

# Discover recipes
just --list
just --list gpu
```

Omit `--cpu-only` for the full benchmark on supported GPU hardware. GPU recipes are defined in the root [`gpu.just`](gpu.just) module; legacy `gpu-*` aliases remain supported.

For market data, run `just fetch` before calibration and snapshot-dependent checks. See [the journey](docs/journey.md) for the full workflow and [benchmark guide](docs/gpu-benchmarks.md) for GPU fixtures and validation.

## Correctness and contributing

Fixed CPU streams and merge order give bit-identical sequential and parallel Rust results for the same configuration. GPU experiments use analytical references and paired numerical checks rather than assuming bitwise CPU/GPU equivalence.

The default branch is protected: submit changes through pull requests, pass Linux `ci` and macOS `gpu-build`, and squash merge. Run `just gpu::test` on a physical GPU for device changes. Dependency audits run weekly and on dependency changes.

## Scope and licence

Carlo is a research and educational project, not a trading system. It uses public, read-only Deribit data, zero-rate pricing and a sample portfolio with assumed risk shocks. Benchmark results depend on hardware, software and workload; model outputs are not trading signals.

[MIT](LICENSE). Downloaded market data is not redistributed under the project licence.
