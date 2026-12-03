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

To collect the published sweep, start with a release build, run each process by itself and save stdout. Metadata goes to stderr. A CSV row records the median of each phase independently, so the component medians need not sum to the median total. At least 100 timed repetitions enable nearest-rank p95 and p99 reporting.

```sh
cargo build --manifest-path gpu/Cargo.toml --release --workspace --locked
bash gpu/sweep.sh metal > out/metal.csv
bash gpu/sweep.sh wgpu > out/wgpu.csv
bash gpu/sweep.sh cubecl > out/cubecl.csv
just gpu-bench metal 1000000 128 101
CARLO_STAGE_TIMES=1 just gpu-bench metal 1000000 128 2
```

Create `out/` first on a clean checkout. Change the backend in the last two commands to repeat the percentile or host-stage measurements. Tracing includes additional timing and logging overhead. Device initialization and resource setup are outside warm latency. The first dispatch can include driver scheduling and lazy compilation. Driver caches may persist across process launches. These measurements do not establish an uncached compiler startup time.

The recorded inputs use 67,931.42 forward, 72,000 strike, 0.21 years and 0.3833 annualized volatility unless a command overrides them. Rebuild the comparison plot from the checked-in measurements with `uv run python gpu/plot.py`.
