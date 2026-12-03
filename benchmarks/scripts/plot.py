"""Render the published latency sweep. Run with uv run python benchmarks/scripts/plot.py."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

directory = Path(__file__).resolve().parents[1] / "results"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "carlo-gbm"})
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for backend, color in [("metal", "#006d77"), ("wgpu", "#1a68b1"), ("cubecl", "#985b00")]:
    with (directory / f"{backend}.csv").open() as source:
        rows = [r for r in csv.DictReader(source) if r["right"] == "Call"]
    paths = [int(r["paths"]) for r in rows]
    if backend == "metal":
        for key, label, style in [("seq_ms", "CPU FP64 sequential", "--"), ("rayon_ms", "CPU FP64 Rayon", ":")]:
            ax.plot(paths, [float(r[key]) for r in rows], style, color="#393939", label=label)
    ax.plot(paths, [float(r["total_ms"]) for r in rows], "o-", color=color, label=backend)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="Simulation paths",
    ylabel="Median latency (ms)",
    title="European call pricing on the M3 Max",
)
ax.xaxis.set_major_locator(FixedLocator(paths))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k"))
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, ncol=2)
output = Path(__file__).resolve().parents[2] / "docs" / "assets" / "gpu-latency.svg"
fig.savefig(output, metadata={"Date": None})
output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
