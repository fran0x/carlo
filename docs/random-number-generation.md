# Random numbers in Monte Carlo

A GBM path needs a standard normal shock. The program first produces deterministic
integer words, then turns them into samples from the required distribution. Those
are different costs. Changing the generator can change every simulated path even
when the financial inputs, seed and Gaussian distribution stay the same.

## Following one path

A **seed** selects a starting point or key. A **stream** identifies a sequence
within an experiment. A **counter** identifies a position. Carlo uses those ideas
in two ways.

- **CPU pricing** splits the path count across 256 logical chunks. Each chunk
  initializes ChaCha8 from the same seed and selects its chunk number as the stream.
  ChaCha8 mixes a key, stream number and block counter over eight rounds to produce
  16 words at a time. Rust draws FP64 normals with the Ziggurat sampler in `rand_distr::StandardNormal`.
  This sampler uses a table of density strips and usually accepts a candidate
  immediately. A candidate near a strip boundary may need additional random words.
  Rayon can finish the chunks in any order. The CPU pricer merges their sample
  moments in chunk order, giving sequential and parallel pricing identical results.
  Changing the path count can move a path to another chunk. [ChaCha8 stream and block layout](https://docs.rs/rand_chacha/0.10.0/rand_chacha/struct.ChaCha8Rng.html)
- **GPU pricing** uses Philox4x32-10. The seed supplies two 32-bit key words.
  The four-word counter is `[path, 0, time_step, dimension]`. Ten mixing rounds
  produce four integer words directly from that address. Thread 17 can obtain
  path 17's shock without advancing through paths 0–16 or loading a generator state
  from memory. Changing threadgroup width leaves these addresses intact. [Random123](https://random123.com/)

This matters for Greeks. To estimate delta, price the bumped and unbumped forward
with the same shock for each path, then take the difference. These **common random
numbers** cancel much of the sampling noise. Sharing a seed across two libraries
only reproduces those shocks if the generator, stream mapping and transformation
also agree.

![Stateful CPU streams versus counter-addressed GPU paths](assets/rng-streams.svg)

## From bits to a normal shock

Carlo's Metal kernel takes the upper 23 bits of a Philox word and maps them to
the midpoint of one of 2²³ equally sized intervals in (0, 1). Two such uniforms
produce a normal draw via Box–Muller:

```text
u = ((a >> 9) + 0.5) / 2²³
v = ((b >> 9) + 0.5) / 2²³
z = sqrt(-2 log(u)) × cos(2πv)
```

The midpoint keeps the logarithm finite. It also limits the radius to about 5.77,
since the smallest possible `u` is 2⁻²⁴. Increasing path count cannot reach beyond
that radius with this transform. Integer Philox words can match exactly across
hardware while the final normals differ slightly through FP32 transcendental
functions. Rare-event and tail-risk experiments need to account for both limits.

![Integer words, uniforms and Gaussian transforms, including the finite FP32 Box–Muller radius](assets/rng-sampling.svg)

## Other generators in the comparison

| Implementation | State and sampling |
|---|---|
| Rust SmallRng | On the measured 64-bit target, xoshiro256++ uses four 64-bit state words. The experiment seeds each chunk with `seed + chunk` (wrapping). It uses the same FP64 uniform and normal samplers as the ChaCha8 control. Its algorithm can change across library versions or targets. |
| NumPy PCG64 | A 128-bit state and stream increment produce 64-bit words. NumPy's Generator supplies FP64 uniforms and Ziggurat normals. The experiment selects PCG64 explicitly. [NumPy PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) |
| Numba | The compiled legacy NumPy random API uses thread-local MT19937 state and a cached Gaussian partner in its polar normal sampler. The sequential generation test reseeds on every invocation. In Carlo's existing parallel Numba pricer, seeding the caller leaves the other workers' states free to advance. |

## Run the experiment

Run `just rng-bench --reps 101` or add `--cpu-only`. The CSV reports raw words,
uniforms and normals separately. Raw diagnostics scale integers by 2⁻³² or 2⁻⁶⁴.
The Philox raw row consumes one word per path counter, matching the addressing
scheme used for pricing. It does not measure consumption of all four output words.

Rust fills an existing FP64 buffer, including generator setup for all chunks.
NumPy and Numba allocate their output inside the timed call. Native Metal fills a
reused FP32 shared buffer. Host timing includes submission and waiting, while the
device column covers the command buffer. The output-byte count excludes generator
state and framework allocations. File writes, quantiles and validation run outside
the timed interval.

Compare the sample mean and variance with (0, 1) for normals and (½, 1/12) for
uniforms. The 1st and 99th normal percentiles should be near −2.326 and +2.326.
Lag-one correlation checks adjacent samples. The runner compares sequential and
parallel Rust arrays exactly, validates ChaCha8 against Carlo's actual pricing draws,
and checks Metal normals against CPU Philox. `just gpu::test` also checks known integer
vectors, multiple GPU widths and correlations across dimensions and steps. These
checks detect stream and indexing mistakes. Establishing statistical quality requires
broader tests across many seeds and lags.

![Measured raw, uniform and normal sample generation latency](assets/rng-2026-12-03.svg)

On the M3 Max, generating 100,003 normals (seed 42, 101 warm repetitions) took
0.517 ms with sequential ChaCha8 and 0.122 ms with Rayon. SmallRng took 0.076 ms
with Rayon. For the same Philox counters and Box–Muller transform, Rayon took
0.239 ms and Metal took 0.230 ms end to end, including a 0.010 ms device interval.
Across these generators and Python controls, normal sample means ranged from
−0.0043 to 0.0043 and sample variances from 0.9909 to 1.0076. Generator choice
also determines stream reproducibility and attainable tails. Carlo retains ChaCha8
for its CPU pricing reference. [Recorded RNG rows](../benchmarks/results/rng-2026-12-03.csv)
