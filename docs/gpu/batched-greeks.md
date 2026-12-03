# Batched European prices and Greeks

A forward bump leaves the GBM growth factor unchanged. Strikes at the same expiry share the same simulated terminal forward. Phase 7 tests how much those two properties buy when a batch must return a price, delta, gamma and vega for every option.

## Reproduce the experiment

```sh
just gpu-greeks 100003 8 11 42
just gpu-greeks 100003 8 5 42 0.00001 0.00001 128
bash gpu/greeks-sweep.sh > /tmp/carlo-greeks.csv
```

Arguments are paths, contract count, timed repetitions, seed, relative forward bump, absolute volatility bump and group width. Defaults are 100,003, 8, 7, 42, 0.01, 0.01 and 128. The benchmark book takes the first 1–32 contracts of a fixture. Each maturity has a 60,000 call, 68,000 put, 72,000 call and 80,000 put. Expiries advance in increments of 0.21 years. All contracts use a 67,931.42 forward, 0.3833 annual volatility and zero rate.

Each path uses one standard normal for all five revaluations. Both CPU controls and the GPU reuse draws across strikes and maturities. Each maturity recomputes its growth factor using its own time to expiry. Sharing a marginal normal across maturities is valid for this book of individual European prices. A joint market path for risk would require the appropriate time-increment correlations.

## Where the work runs

| Implementation | RNG | Revaluation and reuse | Aggregation and finite differences |
|---|---|---|---|
| Carlo sequential / Rayon | CPU ChaCha, same seed on every pricing call | CPU FP64, five complete price calls per instrument | Carlo CPU moments, then CPU FP64 differences |
| Batched Rayon | CPU Philox and FP32 normal transform, once per path for the whole book | CPU FP64, same-maturity terminals shared across strikes, including the extra gamma diagnostic | CPU FP64 block sums, ordered merge and differences |
| Metal, one contract per tile | GPU Philox, keyed by path independently of contract and scenario | GPU FP32, separate path groups for each instrument and revaluation | GPU FP32 group sums, CPU FP64 finish and differences |
| Metal, four contracts per tile | Same GPU Philox mapping | GPU FP32, one terminal per path and scenario shared across up to four same-maturity strikes | Identical GPU and CPU reduction stages |

The Metal grid has dimensions (path group, contract tile, scenario). Five scenarios compute base, forward up/down and volatility up/down payoffs. A sixth computes a direct gamma numerator. Every group uses the same fixed-width pairwise reduction, and every live contract writes a partial sum for each scenario. The two GPU layouts must produce identical results, including with a partial tile or path group. GPU memory for output is `24 × contracts × ceil(paths / width)` bytes. No production buffer holds the path-by-contract matrix. The host FP64 finish was chosen to expose cancellation in the first-stage sums while allowing direct inspection of all six outputs.

## Why gamma needs a separate check

Let `F` be the forward, `b` the relative forward bump and `h = F × b`. Carlo computes delta as `(up − down)/(2h)` and gamma as `(up − 2 × base + down)/h²`. Vega is `0.01 × (vol_up − vol_down)/(2 × vol_bump)`, per one volatility point. The CPU finish uses FP64 even when the underlying group sums came from Metal FP32.

For a sampled base terminal `S` and strike `K`, the central second difference of the call or put **payoff** has the exact numerator

```text
max(S × b − abs(S − K), 0)
```

Away from the strike, all three payoffs lie on the same straight line and the numerator vanishes. At the kink it forms a triangle. Averaging this numerator before dividing by `h²` avoids subtracting three separately rounded prices. This identity relies on linear scaling of the GBM terminal with the initial forward and the vanilla payoff shape.

A diagnostic dispatch exports the actual Metal FP32 normals. The CPU replays **all** of them in FP64 for every instrument and applies the ordinary five-price stencil path by path. Welford moments of these paired per-path differences give Monte Carlo standard errors that account for covariance across bumps. The CSV includes that reference, both GPU gamma estimates, the analytical Black-76 derivatives, and central differences of analytical Black-76 prices at the same bump. Those comparisons distinguish arithmetic error, sampling variation and finite-bump bias.

The executable checks bounds on paired differences before reporting results. A price tolerance of two parts per million of the larger of forward and strike propagates through each price-difference denominator. For the direct gamma, only paths within a terminal-roundoff allowance of the triangle can contribute error; the check uses its slope to bound that contribution. The ordinary gamma tolerance grows as the bump shrinks. Passing that check alone says little about a small-bump gamma's practical accuracy. The report below gives the observed errors.

## M3 Max measurements

Each cell below is the median warm time in milliseconds to return the **entire eight-contract book**, including price, delta, gamma and vega for each contract. Seed 42, width 128, default bumps. The CPU and GPU batch implementations also return the direct gamma diagnostic. [Per-contract results across 13 configurations](greeks.csv)

| Execution and work placement | 1,003 paths | 10,003 paths | 100,003 paths | 1,000,003 paths |
|---|---:|---:|---:|---:|
| Sequential CPU, five ChaCha FP64 prices per contract | 1.773 | 5.418 | 54.985 | 584.202 |
| Rayon CPU, five ChaCha FP64 prices per contract | 2.897 | 3.254 | 7.835 | 58.510 |
| Batched Rayon CPU, Philox per path, FP64 shared terminals and sums | **0.079** | **0.197** | 0.813 | 6.745 |
| Metal, GPU terminal per contract and scenario, CPU finishes group sums | 0.217 | 0.322 | 1.350 | 3.372 |
| Metal, GPU terminal shared across four strikes, CPU finishes group sums | 0.208 | 0.238 | **0.420** | **1.402** |

At 100,003 paths, sharing a GPU terminal across four strikes reduced warm latency by 3.21×. The four-strike GPU batch was 18.7× faster than Carlo's existing Rayon calls, and 1.94× faster than the batched CPU control. At one million paths the latter advantage reached 4.81×. The batched CPU won at both smaller sizes. These small-book measurements bracket a crossover between 10,003 and 100,003 paths; the crossover can move with book composition and machine load. The batched CPU uses a host FP32 Philox normal transform and FP64 financial arithmetic. The GPU uses FP32 financial arithmetic and evaluates the normal transform once per tile and scenario. These are implementation comparisons with explicitly different work reuse and precision.

At 100,003 paths the four-strike device command took 0.206 ms and the warm host call took 0.420 ms. The host read 150,144 bytes of group sums. At 1,000,003 paths these figures were 0.869 ms, 1.402 ms and 1,500,096 bytes. Encoding, submission, synchronization and the host finish all contribute to the difference. Device creation, pipeline setup, static allocations and replay are outside warm latency. Each method performed one warm-up and 5–11 timed calls. Methods ran serially on a 30-core M3 Max, macOS 26.6.2 arm64, Rust 1.100.0 release build, AC power and Metal fast math disabled. Thermal state and background system load were unquantified. These sample counts measure medians; the sweep does not estimate p99.

## How small can the bump be?

This is the 68,000-strike put at 0.21 years, seed 42 and 100,003 paths. Gamma values and standard errors are multiplied by one million for readability. Each row uses the same normals; only the bump changes. The analytical instantaneous Black-76 gamma is 33.322 on this scale.

| Relative forward bump | GPU gamma from three prices | GPU gamma from per-path triangle | FP64 replay gamma | Replay Monte Carlo SE |
|---:|---:|---:|---:|---:|
| 1% | 33.7230 | 33.7233 | 33.7233 | 0.565 |
| 0.1% | 34.2014 | 34.2015 | 34.2020 | 1.831 |
| 0.01% | 108.6853 | 29.4351 | 29.4414 | 5.387 |
| 0.001% | −28.1024 | 27.2695 | 27.4129 | 19.393 |

Two effects are visible. Subtracting separately rounded group sums amplified small errors enough to reverse gamma's sign. Directly accumulating the triangular numerator recovered a close approximation to the FP64 result. Even FP64 became statistically noisy at tiny bumps: fewer terminal prices landed in the narrow interval around the strike that contributes to gamma. The default 1% bump performed well for this book. Deeply out-of-the-money instruments, very short maturities and exotic payoff discontinuities need their own checks.

At default bumps, across eight contracts, two maturities and three seeds (42–44), maximum absolute differences from the shared-shock FP64 replay were 0.00150 for price, 0.00000205 for delta, 0.000000000284 for ordinary gamma and 0.0000921 for vega per vol point. The largest deviation from analytical finite-bump Greeks was 2.33 paired Monte Carlo standard errors. The three seeds provide a regression comparison; a coverage study would require more independent runs.

The two Metal layouts reproduced all per-instrument values exactly across the measured repetitions and against each other. Device tests also cover one path, a partial group, a partial maturity tile, nonzero high seed bits, small bumps, and rejection of bumps that round away in FP32. Phase 8 can use the measured batched CPU control when it compares GPU revaluations of outer risk scenarios. The marginal common-normal construction here must be replaced with Carlo's scenario and portfolio dependence conventions for that work.
