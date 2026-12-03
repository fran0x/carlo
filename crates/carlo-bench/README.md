# carlo-bench

Shared benchmark infrastructure for comparing Carlo's CPU reference with the Metal, wgpu and CubeCL terminal GBM executables. It keeps financial fixtures, validation and timing conventions consistent without forcing the backends into a common device abstraction.

## Why this crate exists

A GPU kernel can be fast while the full pricing pipeline is slow. A useful experiment must distinguish random-number generation, conversion, dispatch, synchronization, payoff evaluation and aggregation. A **paired comparison** uses the same logical draws on two implementations to separate arithmetic differences from Monte Carlo sampling noise.

The benchmark library depends on [`carlo`](../carlo) with its experiment helpers enabled. Each backend owns its resources, compilation and dispatch; this crate defines the common case and host-side reference.

```text
carlo reference (FP64)
        |
carlo-bench: fixture, draws, timings, checks
        |
        +-- Metal
        +-- wgpu
        +-- CubeCL
```

## Source map

| File | Responsibility |
|---|---|
| [`lib.rs`](src/lib.rs) | Case parsing, FP32 constants, shared-draw benchmark harness, FP64 moments and stage timings |
| [`philox.rs`](src/philox.rs) | CPU reference for counter-based Philox generation |
| [`cpu-fp32.rs`](src/bin/cpu-fp32.rs) | CPU arithmetic control using FP32 payoffs and host FP64 moments |
| [`rng-samples.rs`](src/bin/rng-samples.rs) | Generate and time raw words, uniforms and Gaussian samples |

`Case` defaults to a European call with forward 67,931.42, strike 72,000, expiry 0.21 years, volatility 0.3833, seed 42 and one million paths. The shared harness compares both CPU execution modes, validates individual payoffs against FP32/FP64 references and reports paired price error and timing data.

## Run experiments

From the repository root:

```sh
cargo test --locked --release -p carlo-bench
just gpu::cpu-control sequential 100003 128 11 42 call
just bench-all --cpu-only --paths 100003 --reps 101
just rng-bench --cpu-only --paths 100003 --reps 101
```

The CPU control does not require a GPU despite its position in the Just GPU module. Python orchestration lives in [benchmark scripts](../../benchmarks/scripts), and recorded CSVs in [benchmark results](../../benchmarks/results).

For meaningful measurements, use release builds, run experiments serially and distinguish first-call, warm end-to-end and optional device timing. The controlled and optimized categories answer different questions; neither establishes a universal hardware speedup.

**Read next:** [Benchmark methodology](../../docs/gpu-benchmarks.md) · [RNG experiments](../../docs/random-number-generation.md) · [Workspace overview](../../README.md)
