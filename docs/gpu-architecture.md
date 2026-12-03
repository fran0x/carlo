# CPU and GPU architecture: from Rust to Monte Carlo

This chapter explains the hardware behind [Carlo's experiments](gpu-computing.md).
Diagrams are conceptual, not physical die layouts or measured execution traces.

## 1. CPU versus GPU

A CPU spends substantial hardware resources on caches, branch prediction and
out-of-order execution to reduce the latency of complex instruction streams.
A GPU emphasizes parallel arithmetic and schedules other ready groups when
one group stalls. Both support parallelism; neither is universally faster.

![Conceptual CPU and GPU resource allocation](assets/cpu-gpu-architecture.svg)

| Dimension | CPU | GPU |
|---|---|---|
| Execution | Independent instruction streams, SIMD, multicore | Many logical threads, grouped SIMD lanes |
| Strength | Small requests and complex decisions | Large batches of similar operations |
| Latency hiding | Caches, speculation, out-of-order work | Scheduling other ready groups |
| Finance example | Market-data and order processing | Monte Carlo and portfolio scenarios |

Latency is time per request; throughput is completed work per unit time.
For example, a hypothetical CPU completing one path per microsecond delivers
one million paths/s. A GPU completing 10,000 paths in 100 microseconds
delivers 100 million paths/s, but the batch takes longer to return.
These are teaching numbers, not measurements.

## 2. Apple M3 Max and unified memory

The recorded machine has 14 CPU cores (10 performance, 4 efficiency), 30 GPU
cores and 36 GB of unified memory. The 30-core configuration has a rated
300 GB/s memory bandwidth, not a measured application bandwidth.

![Shared physical memory and synchronization](assets/unified-memory.svg)

Suitable shared Metal buffers avoid explicit copies between distinct physical
memory pools. Allocations, conversions, cache traffic and synchronization
still matter. Both processors compete for bandwidth. Private storage can
still benefit GPU-only resources. A CPU must wait for output-producing work
to finish before consuming it.

![Conceptual GPU storage hierarchy](assets/memory-hierarchy.svg)

A GPU core is not equivalent to a CPU core: 30 GPU cores do not imply 30
concurrent software threads. Logical invocations are mapped onto hardware
by the scheduler.

## 3. Host, kernel and dispatch

![Host submission, device execution and result consumption](assets/host-kernel.svg)

The host manages devices, pipelines and resources. A kernel is a function
executed by many logical invocations. The measured Metal pipeline reports
32 SIMD lanes, up to 1,024 threads per group and 32 KiB of group memory.
Query actual pipeline limits rather than hardcoding these.

![Grid, threadgroups and SIMD lanes with padding](assets/dispatch-hierarchy.svg)

Uniform dispatch of one million paths at width 128 requires 7,813 groups
and 64 padding threads. A bounds check prevents invalid accesses. In a
reduction, padding lanes contribute neutral values and still reach barriers.
Not all groups execute simultaneously.

## 4. SIMD, divergence and memory

CPU SIMD operates on several values with one instruction. GPU threads
execute in SIMD groups (a SIMT-like model). Rayon distributes work across
CPU cores; it is complementary to vectorization.

![Active-lane masks in divergent SIMD execution](assets/branch-divergence.svg)

Divergence can reduce useful work; early termination may still save time.
Carlo's Heston QE and barrier kernels illustrate this trade-off. The recorded
alternating and contiguous branch experiment at width 32 has very similar
device timings, so it does not demonstrate a universal divergence penalty.

Neighboring lanes accessing neighboring addresses can improve memory
transactions (coalescing). Structure of arrays may help when lanes consume
the same field; array of structures can be appropriate when lanes use all
fields. Carlo's terminal shaders read contiguous draws and write contiguous
payoffs. Path kernels retain price, variance and monitoring state locally.

![Contiguous versus scattered memory access](assets/memory-coalescing.svg)

Occupancy describes resident execution capacity relative to hardware limits.
Registers, threadgroup memory and group size constrain it. High occupancy is
not the same as high arithmetic utilization; neither was measured here.

![Conceptual occupancy and resource pressure](assets/occupancy-registers.svg)

## 5. Rust kernel choices

![Metal, wgpu and CubeCL execution paths](assets/rust-backends.svg)

| Backend | Actual source | Trade-off |
|---|---|---|
| Metal | [experiments.metal](../crates/carlo-metal/src/experiments.metal) | Direct Apple API |
| wgpu | [gbm.wgsl](../crates/carlo-wgpu/src/gbm.wgsl) | Portable API and shader language |
| CubeCL | [metal.rs](../crates/carlo-cubecl/src/metal.rs) | Rust-based kernel DSL and specialization |

The actual CubeCL terminal payoff kernel:

```rust
#[cube(launch)]
fn gbm(z: &[f32], p: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < z.len() {
        let terminal = p[0] * f32::exp(p[2] + p[3] * z[i]);
        out[i] = f32::max(p[4] * (terminal - p[1]), 0.);
    }
}
```

The three backends compare equivalent shared-draw arithmetic. Advanced RNG,
reduction, Heston, Greeks and risk experiments use native Metal; they are
not full-pipeline comparisons across all three backends.

## 6. Monte Carlo on parallel hardware

Under Carlo's zero-rate forward GBM convention:

$$
F_T^{(i)}=F_0\exp(-\tfrac12\sigma^2T+\sigma\sqrt T Z_i),
\qquad \widehat C=\frac1N\sum_{i=1}^{N}\max(F_T^{(i)}-K,0).
$$

The CPU [engine](../crates/carlo/src/engine.rs) uses 256 fixed chunks with
ChaCha8 streams and merges in chunk order, making sequential and parallel
results identical. GPU threads can instead each compute an independent path.

![Independent paths and sequential time steps](assets/parallel-paths.svg)

Sampling error falls as the inverse square root of independent path count.
Sixfold throughput buys about sqrt(6) times less sampling error for a fixed
time if variance and other conditions are unchanged, not sixfold precision.
More paths do not fix model or discretization bias.

Path-dependent instruments retain sequential time steps within each path.
Asian options need a running sum, and barriers need a breach flag rather
than an entire stored trajectory. See [paths.metal](../crates/carlo-metal/src/paths.metal).

## 7. Redesign the entire pipeline

![Evolution from host-driven to GPU-native pricing](assets/pipeline-redesign.svg)

Philox maps seed, path, step and dimension to a key and counter. Logical
draws do not depend on group width. Box-Muller converts open-interval
uniforms to normals; finite FP32 resolution limits the extreme tails. The [RNG chapter](random-number-generation.md) explains stream mapping, transformations and measured generation costs.

The [reduction kernel](../crates/carlo-metal/src/reduction.metal) merges count, mean
and squared deviations (M2). One million FP32 payoffs represent 4 MB of
logical output; the final tree summary is 12 bytes. This is output size,
not measured memory traffic or PCIe transfer.

![Hierarchical moment reduction](assets/tree-reduction.svg)

## 8. Performance engineering

### Arithmetic intensity and roofline

Arithmetic intensity is operations per byte moved at a specified memory
boundary. Vector addition has one addition per 12 logical bytes (two FP32
inputs and one output), ignoring cache effects. Heston can reuse local state
and perform many more operations per byte.

$$
P\leq\min(P_{peak},B\times I).
$$

Bandwidth limits the low-intensity regime; peak computation limits the
high-intensity regime. Dependencies, special functions and divergence can
lower actual performance. Carlo has not measured its roofline positions.

![Conceptual roofline](assets/roofline.svg)

### Fixed overhead and crossover

$$
T_{CPU}=Nt_c,\qquad T_{GPU}=T_0+Nt_g.
$$

If the effective GPU per-path cost is smaller, the simplified crossover is
$N^*=T_0/(t_c-t_g)$. With hypothetical 100 microsecond overhead and 10 versus
100 million paths/s, crossover is about 1,111 paths. Real crossover depends
on workload and resource reuse.

![Hypothetical CPU/GPU crossover](assets/cpu-gpu-crossover.svg)

![Recorded shared-draw pricing latency](assets/gpu-latency.svg)

| One million paths | Warm median |
|---|---:|
| Sequential Rust | 14.72 ms |
| Rayon | 1.60 ms |
| Metal, CPU draws and aggregation | 11.17 ms |
| wgpu, CPU draws and aggregation | 11.75 ms |
| CubeCL, CPU draws and aggregation | 13.83 ms |
| Metal, GPU draws and CPU aggregation | 4.750 ms |
| Metal, GPU draws and tree reduction | 0.269 ms |

Source: [recorded fixtures and CSVs](gpu-benchmarks.md#reproduce-the-readme-table).
The last row is about 5.95 times faster than Rayon, but changes RNG and
precision too. It is an end-to-end implementation comparison.

![Conceptual host and device timing boundaries](assets/execution-timeline.svg)

Measure the entire chain and device intervals separately. Host dispatch can
include device execution, so do not sum overlapping intervals. Separate cold
setup from warm execution and compare with a strong batched CPU baseline.

## 9. Numerical precision

| Format | Significant binary bits | Approximate decimal digits |
|---|---:|---:|
| FP16 | 11 | 3.3 |
| FP32 | 24 | 7.2 |
| FP64 | 53 | 15.9 |

![IEEE 754 FP32 and FP64 layouts](assets/floating-point-layout.svg)

Metal does not expose general-purpose native FP64 shader arithmetic.
FP64 host aggregation cannot recover information lost during FP32 paths.

![Shared-draw precision validation](assets/precision-validation.svg)

Shared samples isolate arithmetic differences; independent seeds investigate
sampling uncertainty. Black-76 is an analytical reference under equivalent
GBM assumptions, not a market prediction.

Gamma divides a second difference by the square of a bump, amplifying
cancellation. Carlo's pathwise second difference recovers a sign lost in
rounded aggregate prices, but sampling uncertainty remains.

Barrier rounding can change a discontinuous payoff. The recorded risk
experiment had an individual scenario error of about 260; replaying 64
of 10,007 nested valuations in FP64 reduced the maximum scenario error
to 0.0344. Tail membership alone did not reveal the problem.

## 10. Nested Monte Carlo and trading architecture

![Outer market scenarios and inner pricing paths](assets/nested-monte-carlo.svg)

10,000 scenarios times 1,000 inner paths gives 10 million inner paths per
nested instrument, before time stepping and today's quadrature valuations.
Carlo uses Metal for nested payoffs, CPU portfolio assembly and tail
selection, with FP64 replay for ambiguous barrier cases.

A hypothetical trading engine could consume versioned GPU-produced pricing
and risk snapshots without blocking on GPU completion in the latency-sensitive
order path. Carlo itself is a pricing and research lab, not an execution engine.

## 11. Run the experiments

| Question | Existing command |
|---|---|
| Device capabilities | `just gpu::info` |
| Arithmetic and memory | `just gpu::fundamentals 1000003 128 11` |
| Backend comparison | `just gpu::bench metal 1000000 128 11 42 call` (repeat for wgpu and cubecl) |
| GPU random numbers | `just gpu::rng 1000000 128 11 42 call` |
| Reduction | `just gpu::reduce all 1000000 128 101 42 call` |
| Guarded risk | `just gpu::risk 10000 1000 1 5 1 10001` |

Read [the measured experiments](gpu-computing.md), [reproduction guide](gpu-benchmarks.md)
and [glossary](glossary.md). Apple's [compute documentation](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu)
and [grid sizing guide](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes)
explain the native API.

The central question is not whether GPUs are faster, but under which
workloads, sizes, accuracy requirements and architectural trade-offs they win.
