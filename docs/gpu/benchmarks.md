# What accelerated on the M3 Max?

For a million-path European call, every GPU completed payoff arithmetic in under 0.18 ms. The fastest full GPU pipeline took 11.17 ms. Carlo's existing Rayon FP64 pricer took 1.60 ms in the same native Metal sweep.

![End-to-end latency over five path counts for three GPU backends and the two CPU references](latency.svg)

## Warm performance

One warm-up and 11 timed repetitions, 128 threads per group, seed 42. CPU baselines in the plot come from the native sweep. Each downloadable dataset includes its own interleaved CPU controls. One terminal time step makes paths/s equal to simulated steps/s.

| Backend, 1M paths | Device interval | Upload through readback | Full pipeline | Million paths/s | Speedup vs sequential / Rayon FP64 |
|---|---:|---:|---:|---:|---:|
| [Native Metal](metal.csv) | 0.097 ms | 0.945 ms | 11.166 ms | 89.56 | 1.32× / 0.14× |
| [WGSL via wgpu](wgpu.csv) | 0.106 ms | 1.341 ms | 11.755 ms | 85.07 | 1.25× / 0.14× |
| [CubeCL via MSL](cubecl.csv) | 0.173 ms | 2.903 ms | 13.829 ms | 72.31 | 1.09× / 0.12× |

All three crossed sequential FP64 between 100,000 and one million paths. Rayon remained faster at every measured size through ten million. The crossover is a bracket across sampled sizes, specific to this Mac, seed and implementation.

An equivalent CPU FP32 pipeline helps explain that result. At one million paths it took 11.112 ms using sequential payoff arithmetic (1.249 ms for payoff evaluation) and 10.496 ms using Rayon payoff arithmetic (0.400 ms for evaluation). Both use the same staged RNG and FP64 reduction as the GPU. Thus the comparison with sequential FP64 mixes precision, loop structure and device placement. The existing Rayon pricer parallelizes RNG and moments across streams as well.

## Cold decisions and latency tails

A separate run used 101 timed observations. Each backend ran in its own fresh process with ordinary driver caches. First total starts after explicit device and buffer setup and includes lazy work on the first dispatch.

| Backend | Device init | Explicit pipeline | First total | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| Metal | 36.85 ms | 0.562 ms, plus 0.717 ms for library | 16.520 ms | 11.331 ms | 11.612 ms | 11.868 ms |
| wgpu | 22.02 ms | 0.324 ms | 19.584 ms | 11.723 ms | 12.224 ms | 13.041 ms |
| CubeCL | 29.87 ms | Lazy, inside first launch | 63.919 ms | 13.427 ms | 14.144 ms | 14.277 ms |

Native buffers took 0.027 ms to request, wgpu staging and binding setup took 0.209 ms. CubeCL queues memory operations and specializes the Rust kernel at launch. Its first total includes that compilation and initial profiling work. The native GPU duration spans one command buffer; WGSL timestamps bracket the compute pass; CubeCL brackets the launch with its device profiler. The last two also require retrieving timestamp results. These differences limit conclusions about shader speed alone.

A separate traced million-path native dispatch spent 68 µs copying input, 17 µs encoding, 719 µs committing and waiting, and 72 µs copying output. This is one warm observation. Instrumentation is disabled in the reported sweep. At ten million paths wgpu's device interval fell below Metal's, yet its complete pipeline took longer. GPU timestamp rankings alone would give a different answer to the pricing question.

## Accuracy and compiler behavior

The million-path call was 3128.95502 across backends. Black-76 gives 3127.49066, inside the estimated 95% interval [3116.4418, 3141.4683]. Comparing the same FP64 paths instead gives a price difference below 0.000575 (less than 0.000019% of the reference price).

The [validation matrix](validation.csv) contains five contracts, three seeds and three GPU backends at 100,003 paths. Cases include calls, puts, a deep ITM and a deep OTM call at very short expiry, and 200% annual volatility. The largest absolute paired price difference was 0.001279 and the largest individual payoff error was 0.017074. Among cases with positive estimated SE the largest absolute Black-76 residual was 1.27 SE. Three seeds illustrate sampling variation and do not estimate 95% coverage reliably. A sampled zero price supplies no meaningful relative-error denominator.

Generated MSL at width 32 showed Naga emitting a bounds check and `metal::exp(drift + vol * z)`. CubeCL flattened the group and lane IDs, checked the logical length, and emitted `fma(vol, z, drift)` followed by `exp`. Source differences do not establish which machine instructions the Apple compiler ultimately selected. WGSL and CubeCL nevertheless produced the same reported aggregate price in these sweeps. Native Metal gave the lowest full latency among the three GPU paths here; CubeCL delivered a working Rust kernel with a larger measured host and profiling cost. No comparison on another GPU family has been made.

## What changed when more work moved to Metal?

At one million paths, generating draws on the CPU cost 6.20 ms and reducing payoffs on the CPU cost 4.04 ms. With GPU Philox draws and GPU payoff evaluation, the pipeline including CPU FP64 moments took 4.746 ms. Moving aggregation to a fixed GPU tree brought warm latency to 0.269 ms. The later experiments use different random draws from the shared-sample backend comparison above. [GPU random sampling](random-number-generation.md) · [GPU payoff reduction](parallel-reduction.md)
