# Reproduce the experiments

The reported builds used stable Rust 1.100.0. Use the root workspace for the existing CPU suite and the nested workspace for GPU experiments. Building the GPU workspace for the first time fetches Cargo dependencies. Runtime MSL compilation worked with the command-line tools selected on this Mac.

```sh
just ci
just gpu-info
just gpu-check
just gpu-test
just gpu-fundamentals 1000003 128 11
just gpu-private
just gpu-bench metal 1000000 128 11 42 call
just gpu-bench wgpu 1000000 128 11 42 call
just gpu-bench cubecl 1000000 128 11 42 call
just gpu-cpu-control sequential 1000000 128 11 42 call
just gpu-cpu-control parallel 1000000 128 11 42 call
just gpu-validate
```

The optional GBM arguments, in order, are path count, threadgroup width, timed repetitions, seed, call/put, strike, expiry, annual volatility and forward. One step, CPU ChaCha8 sampling and host FP64 reduction define this experiment. Device tests are marked ignored for ordinary Cargo test runs. The explicit `gpu-test` recipe opts into them. Native MSL and the selected CubeCL compiler require macOS. The WGSL binary also builds its native Vulkan and DX12 paths where available; this investigation exercised Metal.

## Native Metal workloads after terminal GBM

| Run one case | What the command compares |
|---|---|
| `just gpu-rng 1000000 128 11 42 call` | CPU and GPU Philox generation and fused GBM with CPU FP64 aggregation |
| `just gpu-reduce all 1000000 128 21 42 call` | GPU-generated payoffs with different CPU and GPU reduction methods |
| `just gpu-paths qe asian 100003 76 5` | Heston Asian pricing across 76 monitoring dates, with shared-shock CPU replay |
| `just gpu-greeks 100003 8 11 42` | Prices and Greeks for eight European contracts, including batched Rayon and two Metal layouts |
| `just gpu-risk 2000 500 1 5` | Five-position book, 2,000 scenarios and 500 shared inner paths, including CPU, Metal and selective FP64 barrier replay |

Heston and Greeks take different positional arguments from the terminal GBM recipes. The [Heston guide](path-dependent.md) lists the optional contract and variance parameters. The [Greeks guide](batched-greeks.md) defines the fixture, bump units and per-instrument CSV columns. The [risk guide](nested-risk.md) covers the portfolio fixture, row batches and tail metrics.

## Save a benchmark sweep

Run one sweep at a time and redirect stdout to a fresh CSV. Metadata goes to stderr. A CSV row records the median of each phase independently, so the component medians need not sum to the median total. The terminal GBM and reduction harnesses report nearest-rank p95 and p99 for at least 100 timed repetitions. Heston, batched Greeks and nested risk report medians.

```sh
mkdir -p out
just gpu-sweep metal > out/metal.csv
just gpu-sweep wgpu > out/wgpu.csv
just gpu-sweep cubecl > out/cubecl.csv
just gpu-sweep reduce > out/reduction.csv
just gpu-sweep paths > out/paths.csv
just gpu-sweep greeks > out/greeks.csv
just gpu-sweep risk > out/risk.csv
just gpu-bench metal 1000000 128 101
CARLO_STAGE_TIMES=1 just gpu-bench metal 1000000 128 2
```

Change the backend in the last two commands to repeat the percentile or host-stage measurements. Tracing includes additional timing and logging overhead. Device initialization and resource setup are outside warm latency. The first dispatch can include driver scheduling and lazy compilation. Driver caches may persist across process launches. These measurements do not establish an uncached compiler startup time.

The shared-sample terminal GBM benchmarks use 67,931.42 forward, 72,000 strike, 0.21 years and 0.3833 annualized volatility unless a command overrides them. Rebuild the comparison plot from the checked-in measurements with `uv run python gpu/plot.py`.
