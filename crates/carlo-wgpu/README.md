# carlo-wgpu

A portable-API implementation of the shared-draw European GBM GPU experiment. It provides a point of comparison with direct native Metal and Rust-authored CubeCL kernels while retaining the same financial fixture and host-side measurement harness.

## What is wgpu?

[wgpu](https://wgpu.rs/) is a Rust implementation of the WebGPU graphics and compute API. Its abstraction can target native APIs including Metal, Vulkan and Direct3D 12. It lets host code manage adapters, devices, queues, buffers and pipelines through a common interface rather than directly invoking each platform's API.

**WGSL** (WebGPU Shading Language) is the kernel language used here. **Naga**, wgpu's shader translation and validation infrastructure, translates the shader for the selected backend. On the recorded Mac, that backend is Metal.

```text
Rust host
  -> wgpu / WebGPU API
  -> WGSL shader -> Naga validation and translation
  -> native backend (Metal on the measured Mac)
  -> physical GPU
```

Unlike native Metal, this approach places a portability layer between the host and hardware. Portability is a design capability, not a claim that Carlo has measured or validated every operating system and GPU combination.

![GPU backend choices](../../docs/assets/rust-backends.svg)

## Source map

| File | Responsibility |
|---|---|
| [`main.rs`](src/main.rs) | Adapter selection, buffer and pipeline setup, compute dispatch, readback and optional timestamp queries |
| [`gbm.wgsl`](src/gbm.wgsl) | FP32 terminal GBM payoff kernel |
| [`shader_log.rs`](src/shader_log.rs) | Opt-in shader diagnostic logging |

[`carlo-bench`](../carlo-bench) supplies the common case, CPU ChaCha8 draws, ordered host FP64 moments and validation. The shader consumes shared FP32 inputs and writes per-path payoffs; the host reads and aggregates them.

## Run

Enable the explicit `wgpu` feature and use a supported physical GPU. The program rejects software-only adapters. From the repository root:

```sh
cargo build --locked --release -p carlo-wgpu --features wgpu
just gpu::bench wgpu 1000000 128 11 42 call
CARLO_SHADER_LOG=1 just gpu::bench wgpu 100003 128 3 42 call
cargo test --locked --release -p carlo-wgpu --features wgpu
```

Use a separate diagnostic run for shader logging rather than enabling it during published performance measurements. Physical-device tests can be run with `just gpu::test`.

## Trade-offs

wgpu offers a portable programming model and shader validation, with different pipeline creation, dispatch and buffer/readback costs from direct Metal. The measured comparison is end-to-end on one Apple GPU. The project does not implement GPU-native Philox, Heston, Greeks or nested risk in this backend.

**Read next:** [Native Metal](../carlo-metal) · [CubeCL](../carlo-cubecl) · [GPU architecture](../../docs/gpu-architecture.md) · [Benchmark methodology](../../docs/gpu-benchmarks.md) · [Workspace overview](../../README.md)
