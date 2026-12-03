# GPU computing with Carlo

## Starting point

At revision `4c2e16e`, the CPU pricer uses an annualized volatility, expiry in years and a forward with zero interest. A European path needs one normal draw. Carlo partitions paths across 256 ChaCha8 streams and merges Welford moments in stream order. Rayon changes who evaluates a stream while preserving the ordered merge. Black-76 supplies an analytical check and the FP64 engine supplies a same-seed simulation reference.

Heston adds full-truncation Euler and Andersen QE. Asian and barrier payoffs depend on monitoring dates. Greeks share draws across bumps. Portfolio risk reuses inner paths across scenario and current valuations. These contracts matter when extending GPU execution beyond European options. Python exposes pricing through PyO3 and the live client consumes the same CPU crate.

The sibling Cargo workspace under `gpu/` keeps GPU builds, toolchain constraints and dependency resolution isolated from Python, live pricing and CPU CI.

## CPU baseline, 3 December 2026

Apple M3 Max, 10 performance and 4 efficiency cores, 30 GPU cores, 36 GB unified memory, macOS 26.6.2 arm64. Rust 1.100.0, LLVM 23.1.5, release LTO, one codegen unit, RUSTFLAGS and RAYON_NUM_THREADS unset. Power mode 0, AC reported. Thermal warnings and background load were not quantified.

`just test` passed 28 pricing, 5 live and 9 Python tests. Run the existing benchmark with:

```sh
just bench-rs --bench pricing -- gbm_european --sample-size 20 --warm-up-time 1 --measurement-time 2
```

For one million paths, Criterion's estimated time and confidence interval were 15.239 ms [15.193, 15.313] sequential and 1.8038 ms [1.7363, 1.8936] parallel. The alternate sequential SmallRng loop took 7.7272 ms [7.6209, 7.8316]. It also uses a simpler accumulation, so this comparison includes more than generator cost.

## Device and technology choices

`just gpu-info` queries a compiled compute pipeline. The observed execution width was 32, with 1,024 maximum threads per group, 32,768 bytes of threadgroup memory and a recommended working set of 30,150,672,384 bytes. Individual kernels may have different limits.

- Native MSL uses objc2-metal 0.3.2 and runtime source compilation. This host has Command Line Tools, without the Xcode Metal debugger, offline Metal compiler or xctrace. Command-buffer timestamps remain available independently. [Bindings](https://docs.rs/objc2-metal/0.3.2)
- wgpu 30.0.2 supports WGSL, native Metal and Vulkan. Adapter identity and timestamp support must be checked at runtime. [wgpu](https://docs.rs/wgpu/30.0.2)
- CubeCL 0.11.4 lists Metal through wgpu-msl and a separate metal-native feature. The upstream installation guide recommends wgpu-msl on macOS. [CubeCL installation](https://burn.dev/books/cubecl/getting-started/installation.html)
- metal-oxide is early alpha. Kernel builds require a pinned nightly MIR compiler and the Xcode Metal Toolchain. Keep this as a future compiler experiment. [Upstream](https://github.com/rust-dd/metal-oxide)

## Experiment order

1. Measure vector arithmetic, divergence, dependent arithmetic and group-local reduction before pricing.
2. Run terminal GBM on shared samples, check both rights path by path, and reduce on CPU in FP64.
3. Repeat with WGSL and CubeCL before choosing a backend for counter-based RNG.
4. Validate Philox counters and Box–Muller, then hierarchical moments, Heston and exotics, common-random-number Greeks and finally nested risk. Preserve each financial reference when changing execution strategy.

## Terminal GBM

Run `just gpu-bench metal 1000000 128 11 42 call`. All backends use the same Rust harness. The CPU engine emits its FP64 normals in stream order. The harness rounds them once to FP32. Each lane computes one terminal forward and one intrinsic payoff. CPU Welford aggregation uses FP64. The paired CPU comparator includes RNG, pricing and aggregation in one call.

The [native sweep](metal.csv) crossed the sequential CPU between 100,000 and one million paths. At one million the median was 11.166 ms versus 14.718 ms sequential and 1.602 ms Rayon. RNG took 6.200 ms, FP64 reduction 4.037 ms and the GPU command 0.097 ms. The GPU pipeline lost to Rayon at every measured size through ten million. Input/output vectors and device buffers are reused; the warm total includes RNG, conversion, upload, dispatch, synchronization, readback and reduction. The first total includes the first dispatch after device creation, pipeline compilation and allocation. These three setup stages are printed separately. CPU reference execution and per-path validation are excluded from GPU times.

The million-path call was 3128.9550, compared with Black-76 at 3127.4907 and a Monte Carlo SE of 6.3843. Its same-seed FP64 price difference was +0.000574. The put at seed 43 differed by -0.000977. Every path is checked against FP64 within two parts per million of the larger of terminal forward and strike. The CSV also records the largest absolute differences against CPU FP32 and FP64. These controls distinguish arithmetic error from sampling error, including for a zero payoff. Repetitions at the same seed test repeatability, not sampling coverage.

[Native fundamentals and measurements](fundamentals.md)

[Execution model, precision and subsequent roadmap](architecture.md)

[Commands and measurement boundaries](reproducing.md)

[Backend comparison, precision results and latency chart](benchmarks.md)

[GPU-native random sampling](random-number-generation.md) covers the phase 4 Philox stream contract, M3 Max measurements and numerical checks.

[Parallel payoff reduction](parallel-reduction.md) compares FP64 host moments, local and hierarchical GPU trees, SIMD shuffles and atomic aggregation.

[Heston and path-dependent options](path-dependent.md) compares Euler and QE, running Asian averages and early barrier exit with shared-shock CPU replay.

[Batched European pricing and Greeks](batched-greeks.md) compares CPU and Metal execution layouts and measures small-bump gamma cancellation.
