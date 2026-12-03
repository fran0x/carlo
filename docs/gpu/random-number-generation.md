# Generating a GBM path entirely on the GPU

Moving random sampling onto the M3 Max cut the warm million-path Metal call from 10.660 ms to 4.746 ms. The two runs use different generators. Holding the generator fixed, moving Philox from a sequential CPU loop into the pricing kernel cut 22.820 ms to 4.746 ms. Carlo's existing parallel FP64 pricer took 1.585 ms. [Philox sweep](philox.csv) · [Shared-input control from the same session](philox-shared-control.csv)

## Reproduce the comparison

```sh
just gpu-rng-price 1000000 128 11 42 call
just gpu-rng       1000000 128 11 42 call
just gpu-bench metal 1000000 128 11 42 call
just gpu-test
```

All three commands accept the same paths, width, repetitions, seed, right, strike, expiry, volatility and forward. The first runs just the fused kernel and reduces its shared payoff buffer directly on the CPU. The second runs the timing and accuracy controls below. The third uses Carlo's ChaCha8 samples. Native Metal was selected for phase 4 because it had the lowest measured host overhead in phase 3; WGSL and CubeCL still provide shared-input GBM comparisons.

## Stream contract

Philox4x32-10 takes a 128-bit counter and a 64-bit key. One path requires no mutable RNG state. Each round permutes four 32-bit words using the high and low halves of two unsigned products. The key advances modulo 2³². Rust uses widening products in the reference implementation and MSL uses `mulhi` plus ordinary unsigned multiplication. Both are checked against the upstream known-answer vectors. [Random123 reference vectors](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors)

| Input | Mapping, in word order |
|---|---|
| Key | Low and high 32-bit halves of the user seed |
| Counter | `[path_id, 0, time_step, random_dimension]`, each a u32 |
| Terminal GBM | One draw per logical path, step 0, dimension 0 |
| Uniforms | First and second output words, each mapped to `((word >> 9) + 0.5) / 2²³` |
| Normal | `sqrt(-2 ln(u₁)) × cos(2π u₂)` |

Distinct supported path, step and dimension tuples have distinct counters for a fixed key. A thread's position within a group, group width and execution order never enter the mapping. Each dimension receives its own counter. The current kernel uses the cosine output only. A change to this convention would change seeded paths.

The midpoint mapping is exactly representable in FP32, even at both endpoints. Its uniforms range from 2⁻²⁴ to 1−2⁻²⁴. This avoids log(0) and also bounds the Box–Muller radius at about 5.77. Extreme-tail applications need to evaluate that finite resolution before adopting this transform.

## What was measured

Apple M3 Max, macOS 26.6.2 arm64, Rust 1.100.0, release profile, AC power. One untimed warm-up and eleven timed repetitions, persistent pipelines and buffers, width 128. All GPU dispatches ran serially. Thermal and background-load effects were unquantified. Medians of separately measured phases need not sum to the median total.

| One million terminal paths, seed 42 | Median |
|---|---:|
| Sequential CPU Philox and Box–Muller into an FP32 array | 18.048 ms |
| Metal Philox and Box–Muller into a shared FP32 array, device interval | 0.183 ms |
| Same RNG dispatch, encoding through host completion | 0.828 ms |
| Host Philox → Metal GBM → CPU FP64 moments | 22.820 ms |
| Fused Metal Philox and GBM, device interval | 0.182 ms |
| Fused dispatch through readback and FP64 moments | 4.746 ms |
| FP64 moments within that total | 3.866 ms |

The fused price kernel writes just the payoff per path. The timed comparison copies those payoffs to the same kind of preallocated host array used by the shared-input control before accumulating FP64 Welford moments. Standalone pricing can read the Metal allocation directly. Device intervals are command-buffer timestamps. Host totals exclude pipeline setup and out-of-band validation.

At 1,000 paths the staged and fused Philox pipelines took 0.283 and 0.276 ms. Dispatch overhead leaves little benefit at that size. At ten million paths the corresponding totals were 222.926 and 41.686 ms. FP64 host reduction accounted for 38.722 ms of the latter. Phase 5 measures [hierarchical GPU reduction](parallel-reduction.md) on these paths.

## Numerical checks

Rust and Metal reproduced all four words of the zero, all-ones and digits-of-pi test vectors. A physical-device test generated 100,003 normals at a nonzero step and dimension, repeated the run and compared every result at widths 32, 64, 128, 256 and 512. The values matched exactly. For adjacent step and dimension streams, each GPU draw also agreed with the Rust transform within 0.000004.

For seed `0x1234567800000042`, step 7, dimension 9, the observed mean was −0.002789 and sample variance 1.001921. The 1st, 50th and 99th percentiles were −2.324424, −0.001086 and 2.312660. Correlation with the next dimension was −0.001707 and with the next step −0.000088. These are regression checks on designated streams. Statistical independence requires evidence beyond these summaries.

The million-path call returned 3134.174329 with SE 6.405359, about 1.04 SE above Black-76 at 3127.490665. Repricing each CPU Philox normal with FP64 GBM gave a paired mean price difference of +0.000462. Every path was checked within 0.00001 times the larger of terminal forward and strike. Additional call and put runs used three seeds, including one with nonzero high bits; their largest absolute paired mean difference was 0.001062. Monte Carlo sampling variation and FP32 pricing error are measured separately.
