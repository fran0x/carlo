"""Serial European GBM pricing with controlled and implementation-native pipelines."""

import csv
import re
import subprocess
import sys

import carlo_py
from bench_common import GBM_FIXTURE, ROOT, arguments, build, environment, measure, publish

sys.path.insert(0, str(ROOT / "python"))
from pricing import black76, mc_numba, mc_numpy  # noqa: E402


def native(command):
    run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    sys.stderr.write(run.stderr)
    run.check_returncode()
    (data,) = csv.DictReader(run.stdout.splitlines())
    row = {k: data[k] for k in ("price", "se", "device_ms") if data[k] != "NaN"}
    row["median_ms"] = float(data["total_ms"])
    if "paired_bias" in data:
        row.update(paired_error=data["paired_bias"], first_ms=data["first_total_ms"])
    for p in (95, 99):
        key = f"p{p}_ms"
        match = re.search(rf"total_{key}=([\d.]+)", run.stderr)
        if match:
            row[key] = match[1]
        elif data.get(key, "NaN") != "NaN":
            row[key] = data[key]
    for key, number, unit in re.findall(
        r"\b(device_init|init|library_compile|pipeline|first_total)=([\d.]+)(ns|µs|ms|s)\b", run.stderr
    ):
        field = {"device_init": "init_ms", "first_total": "first_ms"}.get(key, key + "_ms")
        row[field] = float(number) * {"ns": 1e-6, "µs": 0.001, "ms": 1, "s": 1000}[unit]
    return row


def main():
    a = arguments(__doc__)
    backends = [] if a.cpu_only else ["metal", "wgpu", "cubecl"]
    release = build(backends)
    f, k, t, vol = GBM_FIXTURE
    fixture = (f, k, t, vol, True, a.paths, a.seed)
    base = dict(
        forward=f,
        strike=k,
        years=t,
        sigma=vol,
        right="call",
        steps=1,
        paths=a.paths,
        seed=a.seed,
        warmups=1,
        reps=a.reps,
        black76=float(black76(f, k, t, vol)),
        **environment(),
    )
    rows = []

    def record(category, implementation, rng, precision, data, **extra):
        rows.append(
            dict(
                category=category,
                implementation=implementation,
                rng=rng,
                precision=precision,
                **base,
                **data,
                **extra,
                paths_per_s=a.paths * 1000 / data["median_ms"],
            )
        )

    for name, generator, fn in [
        ("NumPy", "PCG64", lambda: mc_numpy(*fixture)),
        ("Numba sequential", "MT19937", lambda: mc_numba(*fixture)),
        ("Numba parallel", "MT19937 per worker", lambda: mc_numba(*fixture, parallel=True)),
        ("Rust sequential", "ChaCha8", lambda: carlo_py.gbm_european(*fixture, False)),
        ("Rust Rayon", "ChaCha8", lambda: carlo_py.gbm_european(*fixture, True)),
    ]:
        (price, se), timing = measure(fn, a.reps)
        record("optimized", name, generator, "FP64", dict(price=price, se=se, **timing))
    args = list(map(str, (a.paths, a.width, a.reps, a.seed, "call", k, t, vol, f)))
    for mode in ("sequential", "parallel"):
        data = native([release / "cpu-fp32", mode, *args])
        record("controlled", f"Rust {mode}", "ChaCha8", "FP32 payoff / host FP64 moments", data)
    for backend in backends:
        data = native([release / f"carlo-{backend}", "gbm", *args])
        record("controlled", backend, "ChaCha8", "FP32 payoff / host FP64 moments", data, width=a.width)
    if "metal" in backends:
        data = native([release / "carlo-metal", "reduce", "tree", *args])
        record("optimized", "metal tree", "Philox4x32-10", "FP32 payoff / FP32 tree", data, width=a.width)
    publish(rows)


if __name__ == "__main__":
    main()
