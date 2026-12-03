#!/usr/bin/env bash
# One process at a time; stdout is the per-instrument CSV.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --release --manifest-path gpu/Cargo.toml -p carlo-metal
first=true
measure() {
    local output
    output=$(gpu/target/release/carlo-metal greeks "$@")
    if "$first"; then
        echo "$output"
        first=false
    else
        echo "$output" | tail -n +2
    fi
}
for paths in 1003 10003 100003; do
    measure "$paths" 8 11 42
done
for contracts in 1 4 16 32; do
    measure 100003 "$contracts" 7 42
done
for seed in 43 44; do
    measure 100003 8 5 "$seed"
done
for bump in 0.001 0.0001 0.00001; do
    measure 100003 8 5 42 "$bump" "$bump"
done
measure 1000003 8 5 42
