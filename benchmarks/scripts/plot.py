"""Render the published latency sweep as a self-contained SVG.

Run with uv run python benchmarks/scripts/plot.py. Data are read from the committed CSVs.
"""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPU, GPU, BLUE, AMBER = "#64748b", "#0d9488", "#2563eb", "#d97706"
INK, MUTED, GRID = "#172b43", "#52647b", "#cbd5e1"


def text(x, y, value, size=14, color=MUTED, anchor="start", weight=400):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>'
    )


def line(x, y, x2, y2, color=GRID, width=1, dash=""):
    return (
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
    )


def main():
    series = []
    for name, color in [("metal", GPU), ("wgpu", BLUE), ("cubecl", AMBER)]:
        with (ROOT / "benchmarks" / "results" / f"{name}.csv").open() as source:
            rows = [r for r in csv.DictReader(source) if r["right"] == "Call"]
        if name == "metal":
            for key, label, c, dash in [
                ("seq_ms", "CPU sequential", CPU, "8 5"),
                ("rayon_ms", "CPU Rayon", "#334155", "3 4"),
            ]:
                series.append((label, c, dash, [(int(r["paths"]), float(r[key])) for r in rows]))
        series.append((name, color, "", [(int(r["paths"]), float(r["total_ms"])) for r in rows]))

    def x(n):
        return 100 + (math.log10(n) - 3) * 190

    def y(t):
        return 380 - (math.log10(t) + 2) * 54

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="480" viewBox="0 0 960 480" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">European call pricing on the M3 Max</title>',
        '<desc id="desc">Recorded shared-draw sweep; warm median end-to-end latency.</desc>',
        '<g font-family="system-ui, -apple-system, sans-serif">',
        '<rect x="1" y="1" width="958" height="478" rx="16" fill="#f8fafc" stroke="#cbd5e1"/>',
        text(32, 42, "European call pricing on the M3 Max", 27, INK, weight=700),
        text(32, 68, "Recorded shared-draw sweep · warm median end-to-end latency", 15),
    ]
    for i, label in enumerate(["1k", "10k", "100k", "1M", "10M"]):
        px = 100 + i * 190
        parts.extend([line(px, 110, px, 380), text(px, 404, label, anchor="middle")])
    for i, label in enumerate(["0.01", "0.1", "1", "10", "100", "1000"]):
        py = 380 - i * 54
        parts.extend([line(100, py, 860, py), text(85, py + 5, label, anchor="end")])
    for i, (name, color, dash, points) in enumerate(series):
        coords = " ".join(f"{x(n):.3f},{y(t):.3f}" for n, t in points)
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" '
            f'stroke-dasharray="{dash}" stroke-linejoin="round"/>'
        )
        for n, t in points:
            parts.append(f'<circle cx="{x(n):.3f}" cy="{y(t):.3f}" r="4" fill="{color}"/>')
        lx = 35 + i * 185
        parts.extend([line(lx, 435, lx + 25, 435, color, 3, dash), text(lx + 32, 440, name, color=color, weight=600)])
    parts.extend(
        [text(480, 467, "Simulation paths (log scale) · latency in ms (log scale)", 15, anchor="middle"), "</g></svg>"]
    )
    (ROOT / "docs" / "assets" / "gpu-latency.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
