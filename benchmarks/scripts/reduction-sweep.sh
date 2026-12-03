#!/usr/bin/env bash
# All measurements are serial; each invocation warms its own pipelines.
set -euo pipefail
cd "$(dirname "$0")/../.."
{
    for n in 1000 10000 100000 1000000 10000000; do
        just gpu::reduce all "$n" 128 21 42 call
    done
    for width in 32 64 128 256 512; do
        just gpu::reduce all 1000003 "$width" 21 43 put
    done
    just gpu::reduce all 1000000 128 101 42 call
    just gpu::reduce all 100003 128 21 19 put 100000 0.00000001 0.01
} | awk 'NR == 1 || !/^method,/'
