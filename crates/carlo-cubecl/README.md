# carlo-cubecl

The Rust-authored kernel experiment in Carlo's GPU laboratory. It implements the same shared-draw terminal GBM payoff calculation as the native Metal and wgpu backends.

## What is CubeCL?

[CubeCL](https://github.com/tracel-ai/cubecl) is a GPU computing framework with a Rust-based kernel domain-specific language (DSL). It lets developers express kernels using Rust syntax and specializes them for supported compute backends. It is not a mechanism for running arbitrary Rust programs, ordinary standard-library code or an existing Rayon loop on a GPU.

The `#[cube(launch)]` attribute identifies a kernel that CubeCL processes into its compute representation and launch interface. The host invokes the generated interface, supplying device buffers and dispatch geometry. Carlo selects CubeCL's wgpu-based Metal runtime on macOS, using the `wgpu-msl` feature.

```text
Rust host + Rust-based kernel DSL
  -> CubeCL macro / kernel representation / specialization
  -> generated MSL via the Metal backend
  -> wgpu-managed device and dispatch
  -> physical Apple GPU
```

This differs from wgpu's hand-written WGSL and native Metal's hand-written MSL. It explores the trade-off between a higher-level kernel authoring model and the compilation and runtime machinery behind it.

![GPU backend choices](../../docs/assets/rust-backends.svg)

## Source map

| File | Responsibility |
|---|---|
| [`main.rs`](src/main.rs) | Platform-specific CLI entry point |
| [`metal.rs`](src/metal.rs) | CubeCL kernel, Metal runtime selection, buffers and dispatch |

The terminal payoff kernel uses the same arithmetic as the other shared-input GPU experiments. Its logical invocation index is `ABSOLUTE_POS`; a bounds check handles partially filled dispatch groups. [`carlo-bench`](../carlo-bench) supplies the shared CPU draws, FP64 aggregation and accuracy checks.

## Run

The current configuration requires macOS and a physical Metal GPU. It is explicitly enabled by the `cubecl` feature; the manifest pins CubeCL 0.11.4.

From the repository root:

```sh
cargo build --locked --release -p carlo-cubecl --features cubecl
just gpu::bench cubecl 1000000 128 11 42 call
CUBECL_DEBUG_LOG=stderr just gpu::bench cubecl 100003 128 3 42 call
cargo test --locked --release -p carlo-cubecl --features cubecl
```

Lazy specialization and compilation can affect the first invocation. Compare first-call and warmed-up timings separately, and disable debug logging for measured runs.

## Trade-offs

CubeCL offers a Rust-oriented way to write compute kernels, but introduces DSL constraints and specialization/runtime overhead. The comparison measures this particular Metal-backed implementation, not every CubeCL backend. Advanced Heston, Greeks, Philox and risk pipelines remain native Metal experiments in Carlo.

**Read next:** [Native Metal](../carlo-metal) · [wgpu](../carlo-wgpu) · [GPU architecture](../../docs/gpu-architecture.md) · [Benchmark methodology](../../docs/gpu-benchmarks.md) · [Workspace overview](../../README.md)
