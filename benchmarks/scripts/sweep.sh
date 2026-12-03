#!/usr/bin/env bash
# One process per size; keep only the first CSV header.
set -euo pipefail
cd "$(dirname "$0")/../.."
backend=${1:-metal}
for n in 1000 10000 100000 1000000 10000000; do
    just gpu::bench "$backend" "$n" 128 11 42 call | awk -v n="$n" 'NR>1 || n==1000'
done
just gpu::bench "$backend" 1000003 128 11 43 put | tail -1
