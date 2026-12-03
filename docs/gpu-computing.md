# When does a GPU help Monte Carlo pricing?

A GPU can price many independent futures at once. Carlo's first GPU pricer did exactly
that and still lost to parallel Rust. Following one option through the calculation explains
why. For the machine, workload and benchmarks behind these results, see the
[reproduction guide](gpu-benchmarks.md).

## How do CPUs and GPUs divide the work?

Imagine pricing an option by simulating 100,000 possible futures, called **paths**.
On the **CPU**, a core can quickly follow a sequence of instructions, even when the
next instruction depends on an earlier result. Carlo uses Rayon, a Rust library, to
spread batches of paths across CPU cores. Each worker can advance through its batch
independently.

On the **GPU**, the CPU submits a **dispatch** asking many threads to run the same
function, called a **kernel**. For this simulation, each thread follows one path.
Metal organizes threads into **threadgroups** that can share temporary storage.
Within a threadgroup, smaller sets of threads execute an instruction together on
different data. These are **SIMD groups** (single instruction, multiple data). If one
path hits a barrier early, some lanes can sit idle while others finish their paths.

**Latency** is how long you wait for one result. **Throughput** is how many paths you
can process per second. A GPU dispatch costs time to submit and synchronize. A small
batch can finish sooner on the CPU; a large batch of independent paths can spread
that dispatch cost across enough work for the GPU to finish first. In a multi-day
simulation, tomorrow's price still depends on today's. The opportunity for parallelism
is across independent futures.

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
[Shared-draw benchmark table](../README.md#cpu-vs-gpu-on-the-m3-max)

![Warm pricing latency by path count for three shared-draw GPU implementations and both CPU controls](assets/gpu-latency.svg)

## 2. What changes if the GPU does more of the work?

Each GPU thread can generate its own
random draw with Philox, using the seed and the path number. A path gets the same draw
regardless of which threadgroup runs it. This brought full pricing time to **4.750 ms**.

The remaining cost was reading a million payoffs to calculate their statistics. A
**reduction** combines many values into a small summary. Threads in each group combine
their counts, means and squared deviations; subsequent groups merge those summaries.
Only 12 bytes reach the CPU. The full price then took **0.269 ms**. Apple Silicon's
**unified memory** lets both processors access the same physical memory. The CPU still
has to wait for the GPU and read any values it needs. [Reduction measurements](../gpu/results/reduction.csv)

Does the faster calculation give the same answer? Compare the two aggregations on
**identical payoffs**. The 64-bit CPU mean was 3,134.174329; the 32-bit GPU tree returned
3,134.174316. Their difference was about 0.000012, while the Monte Carlo **standard error**
(the estimated sampling uncertainty of the mean) was 6.405. A new random seed changes
the simulated paths and would mix those two sources of error.

## 3. What if the price depends on the whole path?

An Asian call depends on the average price at its monitoring dates. A knock-out call pays
zero if a monitored price reaches its barrier. With Heston stochastic volatility, each
date depends on the previous price and variance. A GPU thread steps through one path in
order. It can keep a running sum or a barrier flag without storing the whole path.

For 100,003 paths and 76 dates, the Asian call with Carlo's martingale-corrected
quadratic-exponential (QE) scheme took **2.294 ms** on Metal and **32.032 ms** on Rayon.
At 1,003 paths, Rayon won, **0.390 ms** to **0.890 ms**. The CPU uses 64-bit arithmetic and
ChaCha8 draws; Metal uses 32-bit arithmetic and Philox. Replaying the same GPU draws on
the CPU gave a mean payoff difference of −0.0061 across 2,048 checked paths. [Heston measurements](../gpu/results/paths.csv)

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
enough to the strike to contribute. [Batched Greeks measurements](../gpu/results/greeks.csv)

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
alone would have hidden the error. [Nested risk measurements](../gpu/results/risk.csv)
