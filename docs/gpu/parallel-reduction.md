# Reducing Monte Carlo payoffs on Metal

Phase 4 put Philox sampling and GBM pricing on the M3 Max. The CPU still visited every payoff to estimate its mean and standard error. Phase 5 asks how much of that work the GPU can absorb while preserving the financial estimate.

## Reproduce

```sh
just gpu-reduce all 1000000 128 21 42 call
just gpu-reduce tree 1000000 128 21 42 call
just gpu-test
bash gpu/reduction-sweep.sh > out/reduction.csv
```

Create `out/` first on a fresh checkout. After the method, the arguments are paths, threadgroup width, timed repetitions, seed, right, strike, expiry, annual volatility and forward. `all` compares identical Philox paths against the host FP64 reference every repetition. Selecting a GPU method runs it directly and marks the unmeasured reference errors as NaN.

## One record per group

Each real path contributes the record `(1, payoff − anchor, 0)`. Excess lanes in the last threadgroup contribute an empty record and participate in every barrier. Given two nonempty records with counts, means and sums of squared deviations, the merge is:

```text
n     = na + nb
delta = mean_b − mean_a
mean  = mean_a + delta × nb / n
M2    = M2a + M2b + delta² × na × nb / n
```

The integer count is exact. The GPU computes the mean and M2 in FP32. Finalization restores the anchor and derives sample variance as M2/(n−1), standard error as sqrt(variance/n), and a normal-approximation 95% confidence interval as mean ± 1.96 SE. For a singleton Carlo reports zero SE; such a sample cannot quantify uncertainty. [Chan, Golub and LeVeque](https://repository.hkust.edu.hk/ir/Record/1783.1-49446)

| Method | Where work runs | Host reads |
|---|---|---:|
| `cpu` | Metal writes each FP32 payoff; CPU accumulates Welford moments in FP64 | 4 bytes/path |
| `local` | Each threadgroup reduces its paths in a shared-memory tree; CPU merges group records in order in FP64 | 12 bytes/group |
| `tree` | Same first pass, then GPU passes merge records until one remains | 12 bytes |
| `simd` | Shuffle operations combine lanes in each SIMD group, then threadgroup memory combines those results. Subsequent passes use the same tree as above | 12 bytes |
| `atomic` | First produce group records. SIMD groups combine weighted group means and atomically add them into a global sum. A second dispatch adds group M2 and the correction about the global mean | 8 bytes |

All GPU reductions fuse path generation, payoff evaluation and the first local reduction. The tree reuses two distinct buffers. Successive encoders in one command buffer use tracked resources, with a single host wait at completion. For one million paths at width 128 the record counts are 7,813 → 62 → 1. The atomic variant uses 32-bit compare-and-swap on FP32 bit patterns. Concurrent additions can complete in different orders, so repeated estimates can differ. The deterministic methods check exact repeatability for a fixed launch configuration. Reported host bytes are logical reads from unified memory.

## Why centering matters

On a deep ITM put with strike 100,000, expiry 10⁻⁸ years and volatility 0.01, the FP64 sample variance of the GPU payoffs was 0.004635305. An initial uncentered FP32 tree produced 0.004641909, a 0.14% relative error. A small spread around a large level leaves few significant digits for updating intermediate means. Subtracting the same anchor from every payoff preserves mathematical variance. Carlo uses FP32 intrinsic value as the anchor when it exceeds forward × volatility × sqrt(expiry), otherwise zero. It restores the offset in FP64 after merging. The centered tree agreed to within 10⁻⁹ absolute variance on the same paths.

Device tests exercise a singleton, exact and partial groups, multiple merge levels, a constant-zero payoff, the tight-spread put, high volatility and invalid widths. The sample sweep checks absolute mean error against 5×10⁻⁶ × max(1, |reference mean|) and variance error against 10⁻¹² + 5×10⁻⁶ × |reference variance|. The experimental atomic path uses a looser relative tolerance of 0.002. These are engineering checks on this workload. FP32 group M2 can still overflow on extreme inputs; invalid moments raise an error.

## Results on the M3 Max

The fixed tree took **0.269 ms** for one million paths, 17.7× faster than reading the same payoffs and reducing them in FP64 on the CPU. The tree price was 3134.174316406, compared with 3134.174328750 using host FP64 moments. Its sample variance differed by 0.665 out of 41,028,630 (1.62×10⁻⁸ relative). The tree SE was 6.405359512 and its approximate 95% interval was [3121.619812, 3146.728821]. [Measured sweep](reduction.csv)

| One million paths, width 128 | GPU command median | Warm total median | p95 | p99 | Bytes read by host |
|---|---:|---:|---:|---:|---:|
| Host FP64 moments | 0.183 ms | 4.750 ms | 5.280 ms | 5.400 ms | 4,000,000 |
| Group-local with FP64 finish | 0.080 ms | 0.450 ms | 0.604 ms | 0.909 ms | 93,756 |
| Hierarchical tree | 0.084 ms | 0.269 ms | 0.349 ms | 0.593 ms | 12 |
| SIMD first pass and tree finish | 0.085 ms | 0.263 ms | 0.371 ms | 0.424 ms | 12 |
| Two-pass atomic finish | 0.167 ms | 0.355 ms | 0.471 ms | 0.836 ms | 8 |

The device interval spans a whole command buffer, including all its GPU passes. The host interval includes encoding, commit, wait and computing the final moments. CPU reference calculation and validation are outside the GPU method's timer. Pipelines and buffers are reused. The table uses 101 timed observations after one warm-up, with nearest-rank percentiles. Ordinary size and width sweeps use 21 observations and report NaN for percentiles. The CSV records the first estimate and maximum absolute errors across all repetitions. A standalone GPU method records NaN for errors when it has no reference. Runs were serial in method order on macOS 26.6.2 arm64, stable Rust 1.100.0, release profile, AC power. Thermal state and background load were unquantified.

At 1,000 paths the tree and host finish took 0.250 and 0.302 ms. At ten million the same methods took 0.974 and 41.770 ms. On the 1,000,003-path put, widths 64 and 128 had similar tree medians (0.238 and 0.240 ms); width 32 took 0.584 ms. Changing width moved the reported FP32 variance slightly even when the reported means agreed. At a fixed width the local, tree and SIMD results repeated exactly. On the million-path call, the atomic mean moved by up to 0.001536 from its first result in 101 observations. Atomic addition order is unsuitable when exact repeatability is part of the pricing contract.

The existing Rayon pricer took 1.616 ms in a separate million-path control. That comparison includes different RNGs and financial arithmetic precision. The 17.7× paired comparison above measures the effect of fusing the local reduction with payoff generation and completing aggregation on the GPU. [CPU pricing control](reduction-cpu-control.csv)

**Carry the fixed tree into phase 6.** It uses a reproducible merge order, returns one record and performed close to the SIMD variant. Keep the local FP64 finish as a precision comparison. The next workload is Heston and path-dependent pricing, beginning with Carlo's existing discretization and monitoring dates.
