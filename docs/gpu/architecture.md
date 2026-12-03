# How a terminal payoff reaches the GPU

```text
seed → 256 ordered Carlo streams → FP64 normals → FP32 normals
                                                     │
        Metal shared buffer / wgpu write / CubeCL write
                                                     ↓
             grid → threadgroup → SIMD group → path i
                                                     ↓
             payoff[i] → host FP64 moments → price, SE
```

All three implementations specialize the same operation. The host computes drift and diffusion in FP64, then rounds the coefficients, forward, strike and input sample to FP32. Expiry is in years. A put uses sign -1 and a call uses +1.

```rust
let terminal = forward * (drift + diffusion * z).exp();
let payoff = (sign * (terminal - strike)).max(0.0);
```

A 128-thread group on the inspected Metal pipeline spans four 32-lane SIMD groups. A bounds check handles the last group's excess lanes. Parallelism is across paths. No lane needs a neighbour's value. GPU threads produce FP32 payoffs in their original order. Host-side Welford accumulation estimates sample variance with divisor n−1. For a singleton Carlo reports zero SE.

## Runtime boundaries

| | Native Metal | wgpu | CubeCL |
|---|---|---|---|
| Input language | MSL | WGSL | Rust subset in a `#[cube(launch)]` function |
| Compiler path on this Mac | Metal runtime compiler | Naga → MSL → Metal | CubeCL IR → native MSL → Metal via wgpu |
| Parameter layout | C-compatible 24-byte record with one u32 and five f32 fields | Five contiguous f32s, input length from storage binding | Five contiguous f32s, length from launch metadata |
| Memory | Shared MTLBuffers and direct host copies | Input and output storage buffers, staging buffer mapped after submission | Persistent input/output handles, queued writes and blocking readback |
| Synchronization | Commit and wait for command completion | Poll submission, await map callback, read and unmap | Ordered client stream, profile window and read_one |
| Device timing boundary | Single-kernel command buffer | Beginning/end of compute pass | Device-timed profile window around launch |
| Setup | Device, library and pipeline constructed explicitly | Adapter limits, required timestamp feature when advertised, WGSL specialization | Explicit Metal selector and native MSL compatibility check; compilation on first launch |

Metal's typed Objective-C calls still require unsafe Rust for binding buffers and accessing shared pointers. The host checks byte lengths, keeps references alive until completion, and restricts pointer reads to initialized outputs. CubeCL's unsafe launch arguments associate an allocation with its element count. wgpu enforces resource usage through storage bindings and a separate readback buffer. The shader grid can use two dimensions when its one-dimensional group count would exceed the adapter limit.

The GBM workload uses 16 host bytes/path (FP64 normals, FP32 inputs, FP32 outputs). Native device allocations add approximately 8 bytes/path, wgpu approximately 12 including staging. CubeCL also needs at least 8 device bytes/path plus transient upload/readback storage. These are logical allocation estimates. Unified memory, allocator pools and driver resources make them different from measured physical residency.

## Precision and profiling

Native MSL explicitly disables fast math. wgpu 30.0.2 translates WGSL using Naga and sets Metal's preserve-invariance option. CubeCL's MSL goes through wgpu's MSL passthrough. Both paths use the backend's Metal math defaults. The launch code requests no additional fast-math optimizations. Instruction contraction and exponential approximations can differ across these compilers. CPU FP32 provides a second arithmetic reference. An absolute payoff error scaled to forward or strike remains interpretable near zero intrinsic value.

Use `CARLO_SHADER_LOG=1 just gpu-bench wgpu 257 32 1` or `CUBECL_DEBUG_LOG=stderr just gpu-bench cubecl 257 32 1` for generated source. Keep logging disabled during benchmarks. Physical instruction selection, register pressure and GPU occupancy require different evidence from a source listing. Activity Monitor can show aggregate GPU activity during a sweep. With full Xcode installed, capture a Metal System Trace for a release binary and inspect idle intervals around commit, compute and readback. The measured timings here come from API timestamps.

## Subsequent experiments

| Phase | Question and first comparison |
|---|---|
| 4. Random streams | [Native Metal results](random-number-generation.md). Compare the existing CPU generator with Philox on GPU. Define a disjoint counter layout for path, step and dimension, verify published known answers, then Box–Muller endpoints, moments, quantiles and stream correlations. Preserve the existing shared-input path to isolate RNG changes. |
| 5. Aggregation | [Native Metal reduction results](parallel-reduction.md). Compare CPU FP64 Welford with group-local and hierarchical pairwise moments. Sweep widths and reduction order; include CPU/GPU synchronization and bytes returned. |
| 6. Exotics | [Native Heston results](path-dependent.md). Compare Euler and QE on shared shocks, discrete Asian and barrier monitoring, early exit and multiple paths per thread. |
| 7. Greeks | Share path draws across finite-difference bumps and evaluate cancellation across bump sizes against analytical Greeks. Reuse terminals across same-model strikes. |
| 8. Risk | Batch outer scenarios and stream inner paths. Preserve today's quadrature valuation, common draws, loss ordering and tail convention; compare VaR and ES against the existing book. |
