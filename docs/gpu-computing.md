# When does a GPU help Monte Carlo pricing?

A GPU can price many independent futures at once. Carlo's first GPU pricer did exactly
that and still lost to parallel Rust. Following one option through the calculation explains
why. For the machine, workload and benchmarks behind these results, see the
[reproduction guide](gpu-benchmarks.md).

For the underlying computer architecture, dispatch hierarchy, memory model and
precision trade-offs, see the illustrated [hardware guide](gpu-architecture.md).
This chapter concentrates on recorded experiments.

## How do CPUs and GPUs divide the work?

Start with the [four-path example](concepts.md#cpu-and-gpu-basics) for the arithmetic.
For a million paths, Carlo's CPU engine divides the work into 256 batches. Rayon workers
take batches as they become available. Each worker accumulates its own payoff statistics;
Carlo merges the batches in a fixed order so scheduling does not change the result.

On Metal, the CPU **dispatches** a function called a **kernel**. In the shared-draw pricer,
thread 0 reads draw 0 and writes payoff 0, thread 1 handles path 1, and so on. The host
chooses 128 threads per **threadgroup**. On the measured M3 Max pipeline, that is four
**SIMD groups** of 32 lanes each. Within a SIMD group, lanes execute an instruction
together on different paths. If a barrier knocks out some paths early, their lanes can
sit idle while the remaining paths continue.

Apple Silicon has **unified memory**: both processors can access the same physical memory.
They still need **synchronization**. If the CPU averages the payoffs, it must wait for
the GPU to finish writing them, then read a million values. If GPU threads combine the
payoffs first, the CPU can read one small summary when the work completes.

## 1. Where did the time go?

For a European call under geometric
Brownian motion (GBM), one normal draw gives the expiry price. The payoff is the amount
by which that price exceeds the strike, or zero. The average payoff is the estimated option
price under Carlo's zero-rate convention.

In our first experiment, the CPU generated a million draws, the GPU calculated each payoff,
and the CPU took their average and estimated the uncertainty. The Metal command took
**0.097 ms**. Generating the draws took **6.20 ms** and computing the statistics took
**4.04 ms**. The full call took **11.17 ms**. Rayon could do the whole job in **1.60 ms**.

Metal, wgpu and CubeCL ran this same calculation on the same Apple GPU. Native Metal uses
Apple's shader language; wgpu takes a portable WGSL shader; CubeCL compiles a kernel
written in Rust. All three produced the same price to five decimal places. Their full
latencies differed, so a comparison of shader times alone would miss part of the cost.
[Historical shared-draw benchmark table](gpu-benchmarks.md#reproduce-the-readme-table)

![Warm pricing latency by path count for three shared-draw GPU implementations and both CPU controls](assets/gpu-latency.svg)

![Recorded CPU and GPU timing components, with nested device interval](assets/gpu-stage-timings.svg)

## 2. What changes if the GPU does more of the work?

Each GPU thread can generate its own
random draw with Philox, using the seed and the path number. A path gets the same draw
regardless of which threadgroup runs it. This brought full pricing time to **4.750 ms**.

The remaining cost was reading a million payoffs to calculate their statistics. A
**reduction** combines many values into a small summary. Threads in each group combine
their counts, means and squared deviations; subsequent groups merge those summaries.
The CPU reads a 12-byte summary. The full price then took **0.269 ms**. [Reduction measurements](../benchmarks/results/reduction.csv)

Does the faster calculation give the same answer? Compare the two aggregations on
**identical payoffs**. The 64-bit CPU mean was 3,134.174329; the 32-bit GPU tree returned
3,134.174316. Their difference was about 0.000012, while the Monte Carlo **standard error**
(the estimated sampling uncertainty of the mean) was 6.405. A new random seed changes
the simulated paths and would mix those two sources of error.

![Deterministic counter-based GPU random streams](assets/philox-counter.svg)

![Hierarchical moment reduction](assets/tree-reduction.svg)

## 3. What if the price depends on the whole path?

An Asian call depends on the average price at its monitoring dates. A knock-out call pays
zero if a monitored price reaches its barrier. With Heston stochastic volatility, each
date depends on the previous price and variance. A GPU thread steps through one path in
order. It can keep a running sum or a barrier flag without storing the whole path.

For 100,003 paths and 76 dates, the Asian call with Carlo's martingale-corrected
quadratic-exponential (QE) scheme took **2.294 ms** on Metal and **32.032 ms** on Rayon.
At 1,003 paths, Rayon won, **0.390 ms** to **0.890 ms**. The CPU uses 64-bit arithmetic and
ChaCha8 draws; Metal uses 32-bit arithmetic and Philox. Replaying the same GPU draws on
the CPU gave a mean payoff difference of −0.0061 across 2,048 checked paths. [Heston measurements](../benchmarks/results/paths.csv)

![Measured small and large QE Asian workloads](assets/heston-crossover-measured.svg)

## 4. What can a book of options share?

Four options with different strikes but the same expiry can share one simulated terminal
price. **Greeks** measure how an option's value changes when an input moves. Carlo bumps
the forward or volatility, prices again, and reuses the same random draws so that sampling
noise does not swamp the difference.

For eight contracts at two expiries and 100,003 paths per contract, five separate Rayon
pricing calls per contract took **7.835 ms**. Sharing draws and terminal prices brought
batched Rayon to **0.813 ms**. Metal shared each terminal across four strikes, combined
payoffs in groups, and let the CPU finish the sums in 64-bit arithmetic: **0.420 ms** for
the book. At 10,003 paths, batched Rayon finished first.

Gamma measures curvature and is especially sensitive to rounding. With a tiny forward
bump (0.001%), subtracting three rounded prices even gave a negative gamma for a vanilla
put. Computing that second difference on each path before averaging recovered the sign.
The 64-bit replay still had high sampling uncertainty because few paths finished close
enough to the strike to contribute. [Batched Greeks measurements](../benchmarks/results/greeks.csv)

![Shared simulated terminals and recorded whole-book timing](assets/batched-strikes.svg)

![Small-bump finite-difference cancellation](assets/gamma-cancellation.svg)

## 5. Can a risk number look right while a scenario is wrong?

**Nested Monte Carlo** simulates tomorrow's market, then uses a second set of paths to
revalue a knock-out option in each market scenario. Carlo orders the resulting portfolio
losses. **Value at Risk (VaR)** is the loss at the chosen cutoff; **expected shortfall**
is the mean of the selected tail losses.

For 10,000 scenarios and 1,000 inner paths, Rayon took **30.85 ms**. With nested payoffs
on Metal and portfolio assembly and tail selection on the CPU, all methods picked the
same 101 worst scenarios. Yet one 32-bit knock-out valuation changed an individual
scenario's portfolio loss by about **260**: rounding near the barrier could change whether
the option paid anything at all.

The hybrid implementation flagged those close calls and replayed 64 of 10,007 nested
valuations on the CPU in 64-bit arithmetic. The largest scenario error fell to **0.0344**,
and the complete risk call took **10.04 ms**, including replay. Comparing the final VaR
alone would have hidden the error. [Nested risk measurements](../benchmarks/results/risk.csv)

![Illustrative barrier crossing and actual guarded-replay errors](assets/guarded-barrier-replay.svg)

![Selective CPU FP64 replay after GPU pricing](assets/risk-hybrid-pipeline.svg)


## 6. What does the unified benchmark add?

The recorded 3 December 2026 session measures 100,003 paths. Optimized Rayon took 0.233 ms and Metal with GPU Philox and tree aggregation took 0.249 ms. The shared-draw FP32-payoff controls took 1.123 ms (sequential Rust), 1.304 ms (parallel Rust) and 1.576 ms (Metal). These are different pipeline categories; compare within each category. The smaller workload reinforces the importance of fixed overhead and does not invalidate the historical million-path result.

[Unified benchmark methodology and recorded results](gpu-benchmarks.md#unified-european-gbm-benchmark) · [RNG costs and reproducibility](random-number-generation.md)
