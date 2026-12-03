# The journey

This is the project from beginning to end: fetch a market snapshot, build the simplest pricer,
make it faster, add a richer model, measure risk, reprice live updates and investigate GPU acceleration. Each step
starts with a question and ends with a result you can reproduce. Terms in **bold** are defined
in the [glossary](glossary.md).

See [Reading the results](reading-results.md) for how to interpret prices, standard errors,
calibration diagnostics, risk measures and latency percentiles.

Set up the project first (see the [README](../README.md#quick-start)), then download the data.
Steps 1–8 use the 14 Nov 2026 snapshot or live updates. The GPU experiments in step 9 run from fixed inputs without a download.

## 1. Get real market data

*What do Bitcoin options cost right now?*

`python/deribit.py` downloads every BTC option from Deribit (about 1,000), keeps the 322 liquid
ones, and saves them with a year of daily prices in `data/`. Steps 2 to 7 read it.

```bash
just fetch    # download a snapshot (network, read-only)
```

## 2. Price with the simplest model, in Python

*Can a simulation reproduce the market price?*

The simplest model (**GBM**) moves the price randomly with constant volatility. For this model
an exact formula exists (**Black-76**), so the simulation can be checked against it.
Code: `python/pricing.py`.

```bash
just checks
```

- Black-76 matches Deribit's price with a median gap of 0.19 USD.
- The simulation lands within 2 standard errors of the formula for 93% of options, as expected
  for a 95% band.
- BTC actually moved with 42.3% volatility over the past year (realised), against 39.0% implied
  near the money.

**Lesson:** give each option its own random seed. With one shared seed, all the errors move
together and this check means nothing (it showed 63%).

## 3. The same in Rust, then in parallel

*Is Rust faster? By how much, and why?*

`crates/carlo` is the Rust library. Its engine splits the paths into 256 blocks, each with its
own random stream. That makes the answer identical whether the work runs on 1 core or 14.
Against Black-76, 95% of the options land within 2 standard errors.

```bash
just bench-py    # Python vs Rust → out/bench.md
just bench-rs    # Rust micro-benchmarks (criterion)
```

| 1M paths | NumPy | Numba, 1 thread | Numba, parallel | Rust, 1 thread | Rust, parallel |
|---|---:|---:|---:|---:|---:|
| Time | 11.1 ms | 40.5 ms | 5.1 ms | 17.0 ms | 2.6 ms |

**Lesson:** on one thread, Rust *loses* to NumPy. NumPy already runs optimised C, while the Rust
version uses ChaCha8 so that each block can have an independent random stream. That generator
is slower: 5.9 ms per million numbers, against 1.2 ms for `SmallRng`. Parallel Rust changes the
picture: it is 6–10× faster than its own single-thread run and 4–6× faster than NumPy on this
14-core machine.

The generator is the whole single-thread gap: the same loop with `SmallRng` takes 8.1 ms against
16.4 ms with ChaCha8 (`just bench-rs -- gbm_european`), so it beats NumPy's 10–11 ms. The library
keeps ChaCha8 because its independent streams make sequential and parallel runs bit-identical.

Compiler settings matter too (single thread; `just bench-rs --profile release-fast-build` for
the fast build, `RUSTFLAGS="-C target-cpu=native" just bench-rs` for the last column):

| | Fast build (`lto=false`, 16 units) | Release (`lto=true`, 1 unit) | + `target-cpu=native` |
|---|---:|---:|---:|
| Heston knock-out | 310 ms | 217 ms | 222 ms |
| GBM, 1M paths | 15.6 ms | 16.4 ms | 16.2 ms |

## 4. A realistic model, fitted to the market

*Why doesn't one volatility fit every option?*

Plot implied volatility against strike and the line is not flat. That curve is the
**volatility smile**. GBM cannot produce it; **Heston**, which lets volatility move as well as
price, can. `python/calibrate.py` fits Heston's five parameters with QuantLib, writes them to
`data/heston.json`, and saves the plot as `out/smile.png`.

```bash
just calibrate
just checks
```

- The fit misses the market by 2.3 volatility points on average (expiries of 30 days or more).
- The Rust simulation is then checked against QuantLib's exact Heston prices, with two ways of
  stepping through time: simple **Euler** steps and Andersen's **QE** scheme.

| Time steps | Euler: within 2 standard errors | QE: within 2 standard errors | Euler, time | QE, time |
|---|---:|---:|---:|---:|
| Weekly | 27% | 93% | | 5.5 ms |
| 1 per day | 80% | 93% | 19.5 ms | 35.7 ms |
| 8 per day | 100% | 100% | 154 ms | |

Share of 15 calibrated options within 2 standard errors of QuantLib (expect ~95%). Time: one
76-day call, 100k paths, parallel.

**Lessons:** coarse time steps can bias the price, and a better scheme can matter more than
simply adding steps. QE costs 1.8× more per step, but weekly QE reaches the same accuracy as
fine-grained Euler about 28× faster. That shortcut only works when the product allows it: a
knock-out monitored daily still needs daily steps.

The calibration also shows the limit of this model. Without bounds, the parameters drift to
implausible values; with bounds, one parameter still lands on its limit. Heston is useful here,
but it does not fully describe the BTC volatility surface.

## 5. Products only simulation can price

*What about options that depend on the whole path?*

With the fitted Heston model, `crates/carlo/src/paths.rs` prices two **exotics**: a knock-out call
(it expires worthless if BTC reaches the barrier) and an Asian call (its payoff uses the average
price). This example has 76 days left, a 67,978 USD forward, a 71,000 strike and an 88,000 barrier:

```bash
just checks
```

| Vanilla call | Knock-out, checked daily | Knock-out, checked hourly | Asian |
|---:|---:|---:|---:|
| 3,280 USD | 1,713 | 1,651 | 1,515 |

**Lesson:** checking the barrier less often misses touches in between, so it overprices the
knock-out.

## 6. Sensitivities and risk, against the clock

*How much could this book lose tomorrow, and can we compute it in under a second?*

- **Greeks** (`greeks.rs`): move one input a little, reprice, and measure the difference.
- **VaR** (`var.rs`, and `python/var_numpy.py` in NumPy): simulate 10,000 possible tomorrows,
  reprice a small book in each one, and read off the loss at the worst 1%. The knock-out has no
  formula, so every scenario runs its own simulation inside: 10,000 × 1,000 nested paths.

| 1-day 99% VaR | NumPy | Rust, 1 thread | Rust, parallel |
|---|---:|---:|---:|
| Time | 719 ms | 326 ms | 32 ms |

**Lesson: reuse the same random numbers when comparing two prices.**

- For Greeks, pricing with different random numbers buries the tiny difference in noise and
  makes gamma useless.
- For VaR, today's value and every scenario must share their random numbers too, or noise shifts
  every result. The first version had this bug (NumPy said 17,959, Rust 13,164). The fix values
  today as the average of tomorrow's value over the first day's move, computed on the
  scenarios' own paths (Gauss–Hermite quadrature). The two now agree to within ordinary noise
  (16,632 vs 16,138), and the shared paths also made the VaR 6–26× faster.

## 7. Python and Rust together

*Can Python keep the convenience and get Rust's speed?*

`crates/carlo-py` exposes the Rust library to Python as the `carlo_py` module (PyO3 + maturin), so
Python handles data and plots and Rust does the maths. Pricing all 322 options:

| NumPy, loop over options | Rust, one call per option | Rust, one call for the book |
|---:|---:|---:|
| 353 ms | 108 ms | 66 ms |

**Lesson:** each call across the language boundary has a cost, so send work in batches.

## 8. Live data

*How fast can we reprice when the market moves?*

`crates/carlo-live` subscribes to Deribit's live feed and reprices an option on every update. It
measures from the moment a message arrives to the moment the new price is ready. On Linux,
`--pin` ties the work to one CPU core to reduce latency jitter. macOS treats this as a hint, so
the program reports that and continues.

```bash
just live --instrument BTC-29JAN27-72000-C --max-messages 50 --verbose
```

At 100,000 paths per repricing, the median latency was about 5 ms.

## 9. GPU computing

*When does moving pricing work onto the GPU pay off?*

For one million European paths on the M3 Max, moving payoff evaluation onto Metal took 11.17 ms end to end while Rayon took 1.60 ms. The CPU still generated every random draw and aggregated every payoff. Moving both stages onto Metal reduced warm pricing time to 0.269 ms. [GPU reduction experiment](gpu/parallel-reduction.md)

Batching also helps the CPU. For eight European contracts with 100,003 paths each, five separate Rayon valuations per contract took 7.835 ms. Sharing simulated terminals across strikes brought batched Rayon to 0.813 ms and Metal to 0.420 ms. At 10,003 paths, batched Rayon was faster. Run `just gpu-greeks 100003 8 11 42` on a Metal-equipped Mac to compare all three with the same book. [Greeks and numerical accuracy](gpu/batched-greeks.md)

On the sample risk book, 10,000 outer scenarios and 1,000 inner paths took 30.85 ms on Rayon and 10.04 ms with Metal nested pricing plus selective CPU FP64 replay near barriers. One scenario differed by about 260 before replay even though the same scenarios fell in the worst 1%. [Nested risk measurements](gpu/nested-risk.md)

The [GPU chapter](gpu/README.md) covers device fundamentals through portfolio risk. Its measurements use a later Rust toolchain than steps 1–8. [Reproduction guide](gpu/reproducing.md)

## Reproducing these numbers

**Steps 1–8:** Apple Silicon, 14 cores, macOS; Python 3.13, NumPy 2.5, Numba 0.68; Rust 1.97.
Times are medians of several runs; yours will differ.

One practical version note: `rand` 0.10 moved `sample` to the `RngExt` trait, and PyO3 0.26+
renamed `allow_threads` to `detach`. Older examples found online may need those changes.
