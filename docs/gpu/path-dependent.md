# Heston and discrete monitoring on Metal

For Heston, each monitoring date depends on the previous forward and variance. Carlo parallelizes across independent paths. The native Metal kernel takes the same approach and generates both shocks at the point of use. All monetary values use Carlo's zero-rate forward convention.

## From shocks to a price

1. A lane owns a logical path ID. For date `j`, two Philox counters use `[path, 0, j, dimension]` with dimensions zero and one and the same 64-bit seed. Each counter supplies a Box–Muller normal. Changing the grid or skipping subsequent dates on a knocked-out path leaves the other paths' shocks unchanged.
2. **Full-truncation Euler** uses positive variance in the diffusion and drift terms and carries the raw updated variance into the next date. The variance shock combines the first normal and the independent second normal using the supplied correlation.
3. **Martingale-corrected QE** uses the first normal to sample the conditional variance, then the second to advance the log-forward. The host derives step coefficients from Carlo's FP64 QE constructor and rounds them once. The shader preserves the CPU's branch at ψ = 1.5 and fallback when the exponential moment is undefined. It computes the upper normal tail with an FP32 erfc approximation and evaluates small log(1+x) corrections with a cubic series for |x| < 0.001. Both implementations use equal trapezoidal weights.
4. A European option uses the last forward. An arithmetic Asian call accumulates the post-step forwards and divides by the step count. The up-and-out call starts monitoring at inception and knocks out at equality or above. Full monitoring runs all dates and retains one hit flag. Early exit stops at the first hit. A crossing between dates has no effect unless the forward is also at or above the barrier on a monitoring date.
5. The first dispatch reduces payoffs into group moments. Subsequent dispatches merge them in a fixed tree, returning a single 12-byte record. With multiple paths per thread, a lane processes path IDs separated by the total logical lane count. Each path still needs only the current forward, variance and payoff-specific state. The production allocation scales with the number of groups.

## Reproduce

```sh
just gpu-paths qe asian 100003 76 5
just gpu-paths euler barrier-early 100003 76 5 42 128 1 67931.42 60000 0.21 70000
bash gpu/path-sweep.sh > /tmp/carlo-paths.csv
just gpu-test
```

The two required selectors in a fully specified command are `euler|qe` and `call|put|asian|barrier|barrier-early`. Optional arguments follow in this order.

```text
paths steps repetitions seed width paths_per_thread forward strike expiry barrier v0 kappa theta xi rho
```

The default contract uses 100,003 paths, 76 steps, five measured repetitions, seed 42, width 128 and one path per lane. Forward is 67,931.42, strike 72,000, expiry 0.21 years and barrier 90,000. Heston parameters in argument order are 0.16, 2, 0.2, 1.2 and −0.3. These violate the Feller condition and exercise behavior near zero variance.

## Numerical checks

A separate diagnostic dispatch saves payoff, hit flag, steps executed and the actual FP32 shock pairs for the first 2,048 paths (capped at 1,048,576 pairs). Carlo replays those shocks in FP64 with the same monitoring dates and stepping functions as its production path pricer. For paths with matching hit status, the allowed absolute payoff difference is 0.0002 times the larger of monitored peak and strike. A different barrier classification is allowed only within the same distance of the barrier. The CSV counts flips, reports the maximum error among matched paths and includes every path in the signed mean difference. This tolerance is an experimental acceptance threshold. Near a discontinuity, even a small price-state error can change the whole payoff.

The production reduction also runs over that prefix. Its mean and standard error must each agree with host FP64 moments of the diagnostic's GPU payoffs within 0.00001 times the larger of one and the absolute reference value. Each timed GPU repetition must reproduce the warm-up moments exactly. CPU sequential and Rayon prices and standard errors must match exactly. Those CPU benchmarks use Carlo's own ChaCha streams. Their differences from GPU prices include sampling error.

The device interval covers the first dispatch and all reduction passes. Warm wall time adds host encoding, submission, synchronization and final moment access. Setup, validation and CPU reference runs are outside those intervals. CPU timings include complete pricing calls. Each process warms up each mode once and records five observations. The table below reports medians. Repeated timing at a fixed seed gives no new independent samples for estimating a confidence interval.

## M3 Max results

The sweep ran serially on a 30-core M3 Max, macOS 26.6.2 arm64, Rust 1.100.0 release profile, AC power and Metal fast math disabled. Thermal state and background system load were unquantified. Each Asian case below used 100,003 paths, 76 dates, width 128 and one path per lane. [All 22 measured cases](paths.csv)

| Asian call | GPU command | Warm GPU pricing | Sequential CPU | Rayon CPU | GPU price ± one SE |
|---|---:|---:|---:|---:|---:|
| Euler | 1.154 ms | 1.436 ms | 185.325 ms | 17.328 ms | 1,263.087 ± 9.491 |
| QE | 2.080 ms | 2.294 ms | 336.764 ms | 32.032 ms | 1,270.539 ± 9.514 |

Warm pricing was 12.1× faster than Rayon for Euler and 14.0× for QE in these cases. The GPU processed 5.29 billion and 3.31 billion nominal path steps per second respectively, including synchronization. The comparison includes FP32 versus FP64 arithmetic and Philox versus ChaCha. At 1,003 paths QE Asian took 0.890 ms versus 0.390 ms on Rayon. At 10,003 paths the times were 0.713 and 3.475 ms. The sampled sizes bracket a crossover for this particular contract and machine.

**Early exit.** At barrier 70,000 and strike 60,000, Euler early exit executed an average of 24.77 of the 76 dates in the diagnostic prefix. Its warm median increased from 1.453 to 2.955 ms. QE averaged 25.68 dates and decreased from 1.795 to 1.621 ms. Both produced exactly the same aggregate results as full monitoring within each scheme. Paths within a SIMD group can hit on different dates, so fewer logical path steps need not translate to proportionally fewer group instructions. The timings and step counts are observed. Lane utilization, register pressure and occupancy were unavailable with the installed command-line tools.

**Paths per lane.** At one, two and four paths per lane, Euler Asian warm medians were 1.436, 2.776 and 2.291 ms. QE medians were 2.294, 2.386 and 1.747 ms. Changing the lane count changes both dispatch size and the order in which FP32 moments are combined. Five observations per configuration support a workload-specific comparison. They do not establish an optimal launch geometry or tail-latency estimate.

**Precision.** For the 76-date Asian cases, maximum paired payoff differences were 0.0954 (Euler) and 0.1058 (QE). Signed mean differences were −0.00595 and −0.00608. No barrier classification flipped in the checked prefixes. The largest matched-path difference across the sweep was 0.1779 in the 252-step QE Asian run. The same seed recurs across cases, so those prefixes overlap. The measurements do not bound errors for arbitrary parameters, long horizons or barriers closer to a monitored forward.

Phase 7 can reuse the path-indexed shocks across matching contracts and finite-difference bumps. The shared-shock FP64 replay gives a way to measure cancellation in small bumps before evaluating batched Greek throughput.
