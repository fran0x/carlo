#!/usr/bin/env bash
# Emits a CSV on stdout. Run on an otherwise idle Metal device.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --release --manifest-path gpu/Cargo.toml -p carlo-metal
first=true
measure() {
    local output
    output=$(gpu/target/release/carlo-metal paths "$@")
    if "$first"; then
        echo "$output"
        first=false
    else
        echo "$output" | tail -n 1
    fi
}
for scheme in euler qe; do
    for payoff in call put asian barrier barrier-early; do
        measure "$scheme" "$payoff" 100003 76 5
    done
    for per_thread in 2 4; do
        measure "$scheme" asian 100003 76 5 42 128 "$per_thread"
    done
    for payoff in barrier barrier-early; do
        measure "$scheme" "$payoff" 100003 76 5 42 128 1 67931.42 60000 0.21 70000
    done
done
for paths in 1003 10003; do
    measure qe asian "$paths" 76 5
done
for steps in 8 252; do
    measure qe asian 100003 "$steps" 5
done
