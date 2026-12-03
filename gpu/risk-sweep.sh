#!/usr/bin/env bash
# End-to-end CPU and Metal pricing, one case at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --release --manifest-path gpu/Cargo.toml -p carlo-metal
first=true
measure() {
    local output
    output=$(gpu/target/release/carlo-metal risk "$@")
    if "$first"; then
        echo "$output"
        first=false
    else
        echo "$output" | tail -n +2
    fi
}
for outer in 128 2000 10000; do
    measure "$outer" 500 1 5
done
for inner in 64 2048 8193; do
    measure 513 "$inner" 1 5
done
for blocks in 2 4; do
    measure 2000 500 "$blocks" 5
done
for batch in 32 2001; do
    measure 2000 500 1 5 1 "$batch"
done
for seed in 2 3; do
    measure 2000 500 1 5 "$seed"
done
# Existing Criterion workload, issuing the entire scenario batch in one command.
measure 10000 1000 1 5 1 10001
