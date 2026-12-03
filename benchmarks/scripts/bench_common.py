"""Shared command-line parameters, timing conventions and machine provenance."""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GBM_FIXTURE = (67_931.42, 72_000.0, 0.21, 0.3833)  # forward, strike, years, volatility


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--paths", type=int, default=100003)
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if not (2 <= args.paths < 2**32 and 0 <= args.seed < 2**32 and args.reps > 0 and args.width > 0):
        parser.error("require 2..2^32-1 paths, a u32 seed and positive reps and width")
    return args


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def build(backends):
    packages = ["-p", "carlo-bench"]
    for backend in backends:
        packages.extend(["-p", f"carlo-{backend}", "--features", backend])
    subprocess.run(["cargo", "build", "--release", "--locked", *packages], cwd=ROOT, check=True)
    metadata = json.loads(output("cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"))
    return Path(metadata["target_directory"]) / "release"


def environment():
    if platform.system() == "Darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
        profile = json.loads(output("system_profiler", "SPDisplaysDataType", "-json"))
        gpu = ", ".join(item["sppci_model"] for item in profile.get("SPDisplaysDataType", []) if "sppci_model" in item)
    else:
        gpu = ""
        cpu = platform.processor() or platform.machine()
    return dict(
        cpu=cpu,
        gpu=gpu,
        logical_cpus=os.cpu_count(),
        os=platform.platform(),
        rust=output("rustc", "-V"),
        python=platform.python_version(),
        numpy=np.__version__,
        numba=numba.__version__,
        numba_threads=numba.get_num_threads(),
        rayon_threads=os.getenv("RAYON_NUM_THREADS", "default"),
        profile="release, LTO, codegen-units=1",
        rustflags=os.getenv("RUSTFLAGS", ""),
    )


def latency(times):
    result = {"median_ms": np.median(times)}
    if len(times) >= 100:
        for p in (95, 99):
            result[f"p{p}_ms"] = np.percentile(times, p, method="inverted_cdf")
    return result


def measure(fn, reps):
    times = []
    for _ in range(reps + 1):
        start = time.perf_counter_ns()
        value = fn()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return value, {"first_ms": times[0], **latency(times[1:])}


def publish(rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
