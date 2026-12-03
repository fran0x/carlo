# Monte Carlo pricing of BTC options in Rust and Python.
#
# Network: only `fetch` and `live` talk to Deribit, and only to its public, read-only
# market-data API (no account, no orders). Everything else runs offline on the frozen
# snapshot in data/.

# GPU recipes have their own namespace.
mod gpu

# Compatibility aliases for existing scripts and users.
alias gpu-info := gpu::info
alias gpu-fundamentals := gpu::fundamentals
alias gpu-check := gpu::check
alias gpu-test := gpu::test
alias gpu-bench := gpu::bench
alias gpu-private := gpu::private
alias gpu-validate := gpu::validate
alias gpu-cpu-control := gpu::cpu-control
alias gpu-rng := gpu::rng
alias gpu-rng-price := gpu::rng-price
alias gpu-reduce := gpu::reduce
alias gpu-paths := gpu::paths
alias gpu-greeks := gpu::greeks
alias gpu-sweep := gpu::sweep
alias gpu-risk := gpu::risk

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
    cargo clippy --locked --all-targets -- -D warnings
    uv run ruff check python benchmarks/scripts
    uv run ruff format --check python benchmarks/scripts

# Apply formatting and lint fixes
fix:
    cargo fmt --all
    cargo clippy --locked --all-targets --fix --allow-dirty
    uv run ruff check --fix python benchmarks/scripts
    uv run ruff format python benchmarks/scripts

# Debug build
build:
    cargo build --locked

# Release build of the Rust crates
release:
    cargo build --locked --release

# Build the Python module into the uv environment (release mode)
py-build:
    uv run maturin develop --locked --release --quiet -m crates/carlo-py/Cargo.toml >&2

# Offline test suite: Rust (release, the simulations are slow in debug) and Python
test: py-build
    cargo test --locked --release
    uv run pytest -q

# API docs; broken intra-doc links fail
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps

# Refresh measured charts from committed CSVs and validate documentation
docs-assets:
    uv run python benchmarks/scripts/plot.py
    uv run python benchmarks/scripts/check_docs.py

# Validate links, SVGs and reproducibility of the committed generated charts
docs-check: docs-assets
    git diff --exit-code -- docs/assets/gpu-latency.svg docs/assets/unified-gbm-2026-12-03.svg docs/assets/rng-2026-12-03.svg

# Full gate: what CI would enforce
ci: check test doc docs-check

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
    PYTHONPATH=python uv run --locked python benchmarks/scripts/bench.py

# Criterion benchmarks of the Rust crate; pass e.g. `--profile release-fast-build`
bench-rs *ARGS:
    cargo bench --locked -p carlo {{ARGS}}

# Follow live Deribit tickers and report repricing latency (network, read-only)
live *ARGS:
    cargo run --locked -p carlo-live --release -- {{ARGS}}

# Compare end-to-end European pricing pipelines serially (--cpu-only skips GPU builds)
bench-all *ARGS: py-build
    uv run --locked python benchmarks/scripts/bench_all.py {{ARGS}}

# Time generators separately from pricing and check streams outside the timer
rng-bench *ARGS:
    uv run --locked python benchmarks/scripts/rng_bench.py {{ARGS}}
