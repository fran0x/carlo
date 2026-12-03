gpu_packages := "-p carlo-bench -p carlo-metal -p carlo-wgpu -p carlo-cubecl"
gpu_features := "metal,wgpu,cubecl"

# Inspect native Metal device and pipeline limits
gpu-info:
    cargo run --locked --release -p carlo-metal --features metal -- info

# Compare shared-buffer compute kernels with sequential and Rayon loops
gpu-fundamentals *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- fundamentals {{ARGS}}

gpu-check:
    cargo fmt --all -- --check
    cargo clippy --locked {{gpu_packages}} --features {{gpu_features}} --all-targets -- -D warnings

# Run device tests explicitly on a GPU-equipped machine
gpu-test:
    cargo test --locked --release {{gpu_packages}} --features {{gpu_features}}
    cargo test --locked --release {{gpu_packages}} --features {{gpu_features}} -- --ignored

# Terminal GBM: CPU normals, GPU payoffs, CPU FP64 reduction (metal, wgpu or cubecl)
gpu-bench backend="metal" *ARGS:
    cargo run --locked --release -p carlo-{{backend}} --features {{backend}} -- gbm {{ARGS}}

# Measure an explicit shared/private/shared staging round trip
gpu-private:
    cargo run --locked --release -p carlo-metal --features metal -- private

# Check paired errors and analytical prices across seeds and financial regimes
gpu-validate:
    cargo build --locked --release {{gpu_packages}} --features {{gpu_features}}
    python3 benchmarks/scripts/validation.py

# Same FP32 arithmetic, host RNG and FP64 reduction as the GPU pipeline
gpu-cpu-control mode="sequential" *ARGS:
    cargo run --locked --release -p carlo-bench --bin cpu-fp32 -- {{mode}} {{ARGS}}

# Metal Philox normals and fused terminal GBM; same arguments as gpu-bench
gpu-rng *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- philox {{ARGS}}

# Price GBM with Metal Philox draws and payoffs, then CPU FP64 reduction
gpu-rng-price *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- philox-price {{ARGS}}

# Compare CPU and Metal aggregation of Metal-generated GBM payoffs
gpu-reduce method="all" *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- reduce {{method}} {{ARGS}}

# Heston paths with a shared-shock CPU validation prefix and warm timings
gpu-paths scheme="euler" payoff="asian" *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- paths {{scheme}} {{payoff}} {{ARGS}}

# Compare per-contract CPU pricing, batched Rayon and two Metal layouts for GBM Greeks
gpu-greeks *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- greeks {{ARGS}}

# Write one serial benchmark sweep to stdout as CSV
gpu-sweep $experiment="metal":
    #!/usr/bin/env bash
    set -euo pipefail
    case "$experiment" in
        metal|wgpu|cubecl) exec bash benchmarks/scripts/sweep.sh "$experiment" ;;
        reduce) exec bash benchmarks/scripts/reduction-sweep.sh ;;
        paths) exec bash benchmarks/scripts/path-sweep.sh ;;
        greeks) exec bash benchmarks/scripts/greeks-sweep.sh ;;
        risk) exec bash benchmarks/scripts/risk-sweep.sh ;;
        *) echo "expected metal, wgpu, cubecl, reduce, paths, greeks or risk" >&2; exit 2 ;;
    esac

# Compare CPU risk, GPU nested pricing and selective FP64 barrier replay; CPU computes VaR/ES
gpu-risk *ARGS:
    cargo run --locked --release -p carlo-metal --features metal -- risk {{ARGS}}
