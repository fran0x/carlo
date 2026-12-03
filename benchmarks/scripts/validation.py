"""Repeat the shared-sample checks across seeds and financial regimes.

Run from the repository root after building release binaries. No Python packages needed.
"""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

metadata = subprocess.check_output(["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"], cwd=ROOT)
release = Path(json.loads(metadata)["target_directory"]) / "release"

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "backend",
        "right",
        "strike",
        "expiry",
        "vol",
        "seed",
        "paths",
        "price",
        "se",
        "black76",
        "paired_bias",
        "max_path_fp64",
    ]
)
for backend in ("metal", "wgpu", "cubecl"):
    for right, strike, expiry, vol in (
        ("call", "72000", "0.21", "0.3833"),
        ("put", "72000", "0.21", "0.3833"),
        ("call", "35000", "0.0001", "0.15"),
        ("call", "135000", "0.0001", "0.15"),
        ("put", "68000", "0.005", "2.0"),
    ):
        for seed in ("17", "42", "73"):
            args = [
                str(release / f"carlo-{backend}"),
                "gbm",
                "100003",
                "128",
                "2",
                seed,
                right,
                strike,
                expiry,
                vol,
            ]
            (row,) = csv.DictReader(io.StringIO(subprocess.check_output(args, text=True, cwd=ROOT)))
            writer.writerow(
                [
                    backend,
                    right,
                    strike,
                    expiry,
                    vol,
                    seed,
                    *(row[k] for k in ("paths", "price", "se", "black76", "paired_bias", "max_path_fp64")),
                ]
            )
