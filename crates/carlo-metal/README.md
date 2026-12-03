# carlo-metal

Native Apple GPU experiments for Monte Carlo pricing and risk. This is Carlo's most extensive GPU backend: it progresses from shared-input GBM payoff evaluation to device-side random generation, reduction, path-dependent pricing, batched Greeks and hybrid portfolio risk.

## What is Metal?

[Metal](https://developer.apple.com/metal/) is Apple's low-level graphics and compute API. It exposes GPU devices, command queues, buffers and compute pipelines. **Metal Shading Language (MSL)** is the C++-based language in which GPU kernels are written.

Rust is the host language here, not the kernel language. [objc2-metal](https://docs.rs/objc2-metal/) provides Rust bindings to Apple's Objective-C Metal framework. The host compiles MSL shader source, creates pipelines and buffers, encodes dispatches and waits for completion. Unsafe runtime interactions remain inside the backend.

```text
Rust host
  -> objc2-metal / Apple Metal API
  -> MSL source compiled into a compute pipeline
  -> GPU threadgroups and SIMD lanes
  -> shared buffers / numerical results
```

Apple Silicon's unified physical memory lets suitable shared buffers be accessed by both CPU and GPU, but does not eliminate synchronization, conversion or memory-traffic costs. Native Metal gives the lab fine-grained control over these costs.

![Host, kernel and result boundaries](../../docs/assets/host-kernel.svg)

## Source map

| File | Responsibility |
|---|---|
| [`main.rs`](src/main.rs), [`metal.rs`](src/metal.rs) | Platform entry point, device/queue/library setup, common dispatch and fundamental experiments |
| [`experiments.metal`](src/experiments.metal) | Terminal GBM, arithmetic and memory kernels |
| [`metal/rng.rs`](src/metal/rng.rs) | Philox and Gaussian generation experiments |
| [`metal/reduction.rs`](src/metal/reduction.rs), [`reduction.metal`](src/reduction.metal) | Device-side moments and reduction strategies |
| [`metal/paths.rs`](src/metal/paths.rs), [`paths.metal`](src/paths.metal) | Heston paths, Euler/QE and monitored payoffs |
| [`metal/greeks.rs`](src/metal/greeks.rs), [`greeks.metal`](src/greeks.metal) | Shared terminal paths and batched sensitivities |
| [`metal/risk.rs`](src/metal/risk.rs), [`risk.metal`](src/risk.metal) | Nested portfolio pricing, CPU tail selection and guarded FP64 replay |

## Run

Requires macOS, a Metal-capable GPU and the explicit `metal` feature. The recorded GPU experiments and macOS CI use Rust 1.100.0. Run from the repository root:

```sh
just gpu::info
just gpu::bench metal 1000000 128 11 42 call
just gpu::reduce all 1000000 128 101 42 call
just gpu::paths qe asian 100003 76 5
cargo test --locked --release -p carlo-metal --features metal
just gpu::test
```

The final command includes physical-device tests for the GPU crates. See the [GPU Just module](../../gpu.just) for additional experiments.

## Trade-offs

Native Metal is Apple-specific but offers direct access to hardware capabilities and resource management. The GPU arithmetic is FP32, not general-purpose FP64. The CPU reference uses FP64, and device-side Philox does not reproduce ChaCha8 samples. Shared-draw comparisons and selective CPU replay isolate different numerical error sources.

The shared-input terminal GBM experiment is comparable with [wgpu](../carlo-wgpu) and [CubeCL](../carlo-cubecl). The advanced native Metal pipelines are not implemented across all three backends.

**Read next:** [GPU architecture](../../docs/gpu-architecture.md) · [GPU experiments](../../docs/gpu-computing.md) · [Reproduction guide](../../docs/gpu-benchmarks.md) · [Workspace overview](../../README.md)
