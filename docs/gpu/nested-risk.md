# Nested Monte Carlo for one-day portfolio risk

Carlo's sample book combines four European positions and one daily monitored up-and-out call. The European positions have Black-76 prices. A knock-out needs a path simulation for every one-day market scenario. This experiment moves that nested revaluation to Metal and compares the resulting portfolio losses with Carlo's CPU engine on the same random draws.

## Run one book

```sh
just gpu-risk 2000 500 1 5 1 256 128 0.99
just gpu-sweep risk > /tmp/carlo-risk.csv
```

Arguments are outer scenarios, inner paths, five-position book blocks, timed repetitions, seed, scenario rows per command, threadgroup width and confidence. The example uses the defaults. Each additional block uses the sample book constructor with a 0.5% increment in its strike and barrier reference forward. Every position is valued at the same market forward of 67,931.42. These are synthetic size and accuracy experiments. Spot volatility is 0.45, volatility of implied volatility is 1.0, and their shock correlation is −0.4.

## How common draws reach the tail

1. **CPU generation.** Use the same stream per scenario, correlated one-day lognormal shocks and separate seeded ChaCha streams per inner path as `carlo::var::one_day`. The 76-day fixture leaves 75 monitoring dates after the horizon. Generate the inner cumulative normal sums once per complete risk call. All positions, scenarios and quadrature nodes share them.
2. **Book valuation.** Carlo evaluates the European positions in FP64. For today's knock-out price it averages seven next-day valuations using its Gauss–Hermite nodes and weights. For each outer scenario it requests a knock-out valuation at the scenario forward and scaled implied volatility. Today's value and the scenario value therefore share the same post-horizon paths. The benchmark host first visits the CPU valuation routine to collect nested calls and then replays it with their GPU prices. Its timing includes both visits.
3. **Nested work on Metal.** Transpose the shared cumulative draws into FP32 day-major order so adjacent GPU lanes read adjacent paths for a given date. For each live path, compare the cumulative daily log return to the log barrier. Equality knocks out. Only paths still alive at expiry need a terminal exponential. Each group returns a payoff sum and a count of paths whose monitored state came close to the FP32 barrier threshold.
4. **Portfolio and tail on CPU.** Merge partial sums in FP64, apply the CPU book's signed quantities and quadrature weights, and subtract today's value from each scenario value. Sort ascending by P&L. Carlo selects `max(1, ceil((1 − confidence) × scenarios))` observations using FP64 arithmetic. VaR is the negative of the last selected P&L; expected shortfall is the negative of their mean. The CSV records the actual tail count, including effects of representing the confidence in binary floating point.

| Timed implementation | Outer draws, inner draws and vanillas | Nested knock-outs and reductions | Tail |
|---|---|---|---|
| Sequential CPU | CPU FP64, Carlo ChaCha streams | CPU FP64 across scenarios and inner paths | CPU FP64 |
| Rayon CPU | Same draws, scenarios processed in parallel | CPU FP64 inner loop for each scenario | CPU FP64 |
| Metal, one group per nested valuation | CPU draws, FP64 vanillas, FP32 inner inputs | One GPU group walks all inner paths in strides, reduces locally, CPU finishes in FP64 | CPU FP64 |
| Metal, split inner paths | Same host preparation | Multiple GPU groups share each valuation, one path per lane, CPU merges their partial sums in FP64 | CPU FP64 |
| Hybrid, split inner paths with barrier replay | Same host preparation | Same Metal dispatch, then CPU FP64 reprices each full nested valuation containing a flagged path | CPU FP64 |

Rows on the GPU grid are independent valuations. Columns partition inner paths. Adding columns increases parallelism when there are few outer scenarios or many inner paths. It also increases partial-result traffic. Batching bounds GPU output storage. For `I` inner paths, `D` dates, `B` outer rows per command, `K` knock-outs and `G` groups per valuation, the three reusable device buffers occupy `4 × I × D + (B + 6) × K × (28 + 8 × G)` bytes for this fixture. Six extra nested calls per position accommodate today's seven nodes. The CPU retains the FP64 inner pool and scenario-level values. No implementation here allocates an outer-by-inner payoff matrix.

## Validation and timing boundaries

Each configuration checks every nested valuation against FP64 using identical shocks, then compares every scenario P&L, today's value, VaR, ES and tail membership. A decision close to the FP32 barrier can change a whole payoff. The diagnostic counts paths within a rounding allowance at a monitored date and includes the maximum possible surviving payoff divided by the path count in that valuation's error bound. A near-threshold count does not itself establish that the classification flipped. The observed paired errors and tail changes are separate CSV columns. The hybrid method tests the same flag during ordinary pricing, including timed runs. If at least one path reaches the uncertainty band, the CPU reruns that entire nested quote on the original FP64 inner pool. Its replay count is reported separately from the flagged path count. The other two methods always use the GPU quote. This directly measures the cost and benefit of selective FP64 revaluation.

Both CPU execution modes must agree bit for bit. Each Metal layout must reproduce its entire P&L vector on repeated calls. Tail IDs are compared with scenario index as a tie breaker. The VaR and ES differences must each fit within the largest paired P&L difference. That check follows from the ordered tail definition and complements the nested-price and book-value checks.

Full warm wall time includes generating draws anew, converting and writing shared buffers, encoding, waiting, CPU book assembly and the FP64 tail calculation. Metal device time sums command-buffer intervals across batches. Preparation time covers the initial draws, transpose and upload. Tail time includes copying the P&Ls for validation-preserving in-place sorting. Setup of reusable Metal buffers and pipelines, paired FP64 replay, comparisons and CSV printing are outside the timed interval. The CPU control calls the production function from start to finish. Each reported timing is a separate median.

## Results on the M3 Max

All 13 configurations ran serially on a 30-core M3 Max, macOS 26.6.2 arm64, release Rust 1.100.0 on AC power, with Metal fast math disabled. Each method warmed up once and recorded five timed calls. Thermal state and background system load were unquantified. The [39 result rows](risk.csv) include three seeds, up to 10,000 scenarios, up to 8,193 inner paths and up to 20 book positions.

The existing Criterion workload has 10,000 scenarios and 1,000 inner paths. The table uses the five-position book, seed 1 and a single batch of 10,001 rows including today. The error column is the largest absolute difference from CPU FP64 across **all** scenario P&Ls in forward-price currency units.

| Where nested revaluation runs | GPU commands | Complete risk call | Largest scenario P&L error |
|---|---:|---:|---:|
| Sequential CPU, FP64 nested paths and tail | — | 310.048 ms | Reference |
| Rayon CPU, parallel outer scenarios and FP64 inner paths | — | 30.850 ms | 0 |
| Metal, one group per knock-out, CPU FP64 book and tail | 3.521 ms | 7.950 ms | 259.995 |
| Metal, multiple groups per knock-out, CPU FP64 book and tail | 3.578 ms | 8.062 ms | 259.996 |
| Hybrid, multiple GPU groups plus CPU FP64 replay of flagged quotes | 3.577 ms | 10.039 ms | 0.0344 |

**A tail match can conceal a barrier error.** All three selected the same 101 worst scenarios. The CPU reported VaR 16,138.3270 and ES 18,735.3354; the hybrid reported 16,138.3165 and 18,735.3327. The uncorrected split layout had a nested quote error of 12.9999. The 20-unit long knock-out amplified that difference to approximately 260 on a scenario's P&L. Replaying 64 of 10,007 nested valuations in FP64 reduced the maximum quote error to 0.00160 and the maximum P&L error to 0.03441. The hybrid completed this workload 3.07× faster than Rayon, including those replays. The uncertainty band is an experimental numerical check with measured coverage on these fixtures.

**Batch size changes the winner.** At 2,000 scenarios and 500 inner paths, the hybrid took 14.667 ms with 32 rows per command, 4.255 ms with 256 and 2.739 ms with all 2,001 rows together. Rayon medians in those controls were 3.710–3.820 ms. Smaller batches bound device storage more tightly and introduce a commit and wait at each boundary. For the larger Criterion workload, the split layout requested 1,220,644 device-buffer bytes. Materializing one FP32 payoff per scenario and inner path would alone require 40 MB.

**Inner depth and book size matter.** At 513 scenarios the hybrid took 0.998 ms for 64 inner paths versus Rayon's 0.341 ms. At 2,048 inner paths it took 4.693 ms versus 5.355 ms. At 8,193 paths, CPU input preparation alone took 6.721 ms of the 18.597 ms hybrid total. At 2,000 scenarios and 500 inner paths, expanding the book from five to twenty positions raised hybrid latency from 4.255 ms to 8.484 ms and Rayon latency from 3.810 ms to 13.106 ms. More knock-outs reuse one inner pool, but the measured group layout and batch size are workload-specific.

**The CPU tail was inexpensive.** Copying and sorting the 10,000 P&Ls took 0.085 ms of the 10.039 ms hybrid total. The maximum ratio of median tail time to median warm total in the sweep was 1.04%. These measurements support retaining the CPU tail implementation at the tested sizes. Larger outer scenario counts could change that decision.

**Sampling uncertainty exceeds paired arithmetic differences here.** Across the 39 rows no selected tail member changed, the largest absolute VaR difference was 0.03464 and the largest ES difference was 0.01192. With 2,000 scenarios and 500 paths, the CPU VaRs for seeds 1, 2 and 3 were 16,399.67, 19,223.92 and 18,605.95. Changing the seed changes both outer and inner samples; these three runs do not establish risk-estimate convergence. More outer scenarios improve tail resolution and more inner paths improve each nested quote. The paired errors isolate implementation differences at fixed draws.

For further performance work, the deep-inner measurements identify CPU sample generation and transposition as a candidate. Moving those draws would require a separate same-stream control so that changing the RNG cannot obscure a change in portfolio losses.
