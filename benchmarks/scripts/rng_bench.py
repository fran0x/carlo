"""Generate samples into memory, time generation, and check the resulting streams."""

import csv
import subprocess
import tempfile
from pathlib import Path

import numba
import numpy as np
from bench_common import arguments, build, environment, measure, publish


@numba.njit(cache=True)
def numba_draw(stage, n, seed):
    np.random.seed(seed)
    out = np.empty(n)
    if stage == "raw":
        for i in range(n):
            out[i] = np.random.randint(0, 2**32)
    elif stage == "uniform":
        for i in range(n):
            out[i] = np.random.random()
    else:
        for i in range(n):
            out[i] = np.random.standard_normal()
    return out


def numpy_draw(stage, n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    if stage == "raw":
        return rng.bit_generator.random_raw(n)
    if stage == "uniform":
        return rng.random(n)
    return rng.standard_normal(n)


def stats(values, stage, bits):
    if not np.isfinite(values).all():
        raise ValueError("nonfinite RNG output")
    x = values.astype(np.float64)
    if stage == "raw":
        x /= float(2**bits)
    if stage == "uniform" and not np.all((0 <= x) & (x < 1)):
        raise ValueError("uniform sample outside [0,1)")
    q01, q50, q99 = np.quantile(x, [0.01, 0.50, 0.99])
    corr = np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 2 and np.ptp(x) else ""
    return dict(mean=x.mean(), variance=x.var(ddof=1), q01=q01, q50=q50, q99=q99, lag1=corr)


def file_draw(command, path, dtype, n):
    result = subprocess.check_output(command, text=True)
    (row,) = csv.DictReader(result.splitlines())
    values = np.fromfile(path, dtype=dtype)
    if len(values) != n:
        raise ValueError("incomplete sample output")
    return values, {k: float(v) for k, v in row.items() if v}


def main():
    a = arguments(__doc__)
    release = build([] if a.cpu_only else ["metal"])
    rows = []
    machine = environment()

    def record(name, mode, stage, bits, values, times, **extra):
        rows.append(
            dict(
                generator=name,
                mode=mode,
                stage=stage,
                paths=a.paths,
                seed=a.seed,
                reps=a.reps,
                warmups=1,
                output_bytes=values.nbytes,
                raw_bits=bits if stage == "raw" else "",
                samples_per_s=a.paths * 1000 / times["median_ms"],
                **extra,
                **times,
                **stats(values, stage, bits),
                **machine,
            )
        )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "samples"
        for stage in ("raw", "uniform", "normal"):
            for name, bits, fn in [("PCG64", 64, numpy_draw), ("Numba MT19937", 32, numba_draw)]:
                values, times = measure(lambda fn=fn, stage=stage: fn(stage, a.paths, a.seed), a.reps)
                np.testing.assert_array_equal(values, fn(stage, a.paths, a.seed))
                record(name, "sequential", stage, bits, values, times)
            for name in ("ChaCha8", "SmallRng", "Philox"):
                reference = None
                for mode in ("sequential", "parallel"):
                    args = [release / "rng-samples", name, stage, mode, str(a.paths), str(a.reps), str(a.seed), path]
                    values, times = file_draw(args, path, "<f8", a.paths)
                    if reference is None:
                        reference = values
                    else:
                        np.testing.assert_array_equal(reference, values)
                    record(name, mode, stage, 32, values, times)
                if name == "Philox" and stage == "normal" and not a.cpu_only:
                    args = [
                        release / "carlo-metal",
                        "rng-samples",
                        path,
                        str(a.paths),
                        str(a.width),
                        str(a.reps),
                        str(a.seed),
                    ]
                    gpu, times = file_draw(args, path, "<f4", a.paths)
                    np.testing.assert_allclose(reference, gpu, rtol=0, atol=4e-6)
                    record(name, "metal", stage, 32, gpu, times, width=a.width)
    publish(rows)


if __name__ == "__main__":
    main()
