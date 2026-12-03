# Monte Carlo pricing of BTC options in Rust and Python.
#
# Network: only `fetch` and `live` talk to Deribit, and only to its public, read-only
# market-data API (no account, no orders). Everything else runs offline on the frozen
# snapshot in data/.

set shell := ["bash", "-uc"]

# List recipes
default:
    @just --list --unsorted

# Verify prerequisites and set up the Python environment
tools:
    #!/usr/bin/env bash
    set -euo pipefail
    for bin in cargo uv; do command -v "$bin" >/dev/null || { echo "missing: $bin"; exit 1; }; done
    uv sync --quiet
    echo "tooling ready"

# Format check, clippy, ruff (no changes)
check:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    uv run ruff check python
    uv run ruff format --check python

# Apply formatting and lint fixes
fix:
    cargo fmt --all
    cargo clippy --workspace --all-targets --fix --allow-dirty
    uv run ruff check --fix python
    uv run ruff format python

# Debug build
build:
    cargo build --workspace

# Release build of the Rust crates
release:
    cargo build --workspace --release

# Build the Python module into the uv environment (release mode)
py-build:
    uv run maturin develop --release --quiet -m crates/carlo-py/Cargo.toml

# Offline test suite: Rust (release, the simulations are slow in debug) and Python
test: py-build
    cargo test --workspace --release
    uv run pytest -q

# API docs; broken intra-doc links fail
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Refresh the measured latency chart and validate editable SVG sources
docs-assets:
    uv run python gpu/plot.py
    uv run python -c 'from pathlib import Path; import xml.etree.ElementTree as ET; files = sorted(Path("docs/assets").glob("*.svg")); assert files; [ET.parse(p) for p in files]; print(f"Validated {len(files)} SVG files")'

# Full gate: what CI would enforce
ci: check test doc

# Download a new Deribit snapshot into data/ (network, read-only)
fetch:
    uv run python python/deribit.py

# Calibrate Heston to the latest snapshot: data/heston.json, out/smile.png
calibrate:
    uv run python python/calibrate.py

# Correctness checks against the snapshot (steps 2-5)
checks: py-build
    uv run python python/checks.py

# Python vs Rust timings: out/bench.md
bench-py: py-build
    uv run python python/bench.py

# Criterion benchmarks of the Rust crate; pass e.g. `--profile release-fast-build`
bench-rs *ARGS:
    cargo bench -p carlo {{ARGS}}

# Follow live Deribit tickers and report repricing latency (network, read-only)
live *ARGS:
    cargo run -p carlo-live --release -- {{ARGS}}

# Inspect native Metal device and pipeline limits
gpu-info:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- info

# Compare shared-buffer compute kernels with sequential and Rayon loops
gpu-fundamentals *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- fundamentals {{ARGS}}

gpu-check:
    cargo fmt --manifest-path gpu/Cargo.toml --all -- --check
    cargo clippy --locked --manifest-path gpu/Cargo.toml --workspace --all-targets -- -D warnings

# Run device tests explicitly on a GPU-equipped machine
gpu-test:
    cargo test --locked --release --manifest-path gpu/Cargo.toml --workspace
    cargo test --locked --release --manifest-path gpu/Cargo.toml --workspace -- --ignored

# Terminal GBM: CPU normals, GPU payoffs, CPU FP64 reduction (metal, wgpu or cubecl)
gpu-bench backend="metal" *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-{{backend}} -- gbm {{ARGS}}

# Measure an explicit shared/private/shared staging round trip
gpu-private:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- private

# Check paired errors and analytical prices across seeds and financial regimes
gpu-validate:
    cargo build --locked --manifest-path gpu/Cargo.toml --release --workspace
    python3 gpu/validation.py

# Same FP32 arithmetic, host RNG and FP64 reduction as the GPU pipeline
gpu-cpu-control mode="sequential" *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release --bin cpu-fp32 -- {{mode}} {{ARGS}}

# Metal Philox normals and fused terminal GBM; same arguments as gpu-bench
gpu-rng *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- philox {{ARGS}}

# Price GBM with Metal Philox draws and payoffs, then CPU FP64 reduction
gpu-rng-price *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- philox-price {{ARGS}}

# Compare CPU and Metal aggregation of Metal-generated GBM payoffs
gpu-reduce method="all" *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- reduce {{method}} {{ARGS}}

# Heston paths with a shared-shock CPU validation prefix and warm timings
gpu-paths scheme="euler" payoff="asian" *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- paths {{scheme}} {{payoff}} {{ARGS}}

# Compare per-contract CPU pricing, batched Rayon and two Metal layouts for GBM Greeks
gpu-greeks *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- greeks {{ARGS}}

# Write one serial benchmark sweep to stdout as CSV
gpu-sweep $experiment="metal":
    #!/usr/bin/env bash
    set -euo pipefail
    case "$experiment" in
        metal|wgpu|cubecl) exec bash gpu/sweep.sh "$experiment" ;;
        reduce) exec bash gpu/reduction-sweep.sh ;;
        paths) exec bash gpu/path-sweep.sh ;;
        greeks) exec bash gpu/greeks-sweep.sh ;;
        risk) exec bash gpu/risk-sweep.sh ;;
        *) echo "expected metal, wgpu, cubecl, reduce, paths, greeks or risk" >&2; exit 2 ;;
    esac

# Compare CPU risk, GPU nested pricing and selective FP64 barrier replay; CPU computes VaR/ES
gpu-risk *ARGS:
    cargo run --locked --manifest-path gpu/Cargo.toml --release -p carlo-metal -- risk {{ARGS}}
