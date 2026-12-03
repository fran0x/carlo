"""Render recorded latency and RNG comparisons as self-contained SVGs.

Run with uv run python benchmarks/scripts/plot.py. Data are read from the committed CSVs.
"""

import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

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


def latency_chart():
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


def rows_for(name):
    with (ROOT / "benchmarks" / "results" / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def panel_start(title, subtitle, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(subtitle)}</desc>',
        '<g font-family="system-ui, -apple-system, sans-serif">',
        f'<rect x="1" y="1" width="958" height="{height - 2}" rx="16" fill="#f8fafc" stroke="#cbd5e1"/>',
        text(32, 42, escape(title), 27, INK, weight=700),
        text(32, 68, escape(subtitle), 15),
    ]


def bar(parts, x, y, width, value, maximum, color):
    parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="13" rx="3" fill="#e2e8f0"/>')
    parts.append(f'<rect x="{x}" y="{y}" width="{width * value / maximum:.3f}" height="13" rx="3" fill="{color}"/>')


def finish(parts, name):
    parts.append("</g></svg>")
    (ROOT / "docs" / "assets" / f"{name}.svg").write_text("\n".join(parts) + "\n")


def subtitle_for(row, unit):
    return f"{row['cpu']} · {int(row['paths']):,} {unit} · seed {row['seed']} · {row['reps']} warm runs"


def unified_chart():
    name = "unified-gbm-2026-12-03"
    rows = rows_for(name)
    maximum = max(float(row["median_ms"]) for row in rows)
    parts = panel_start("Unified European GBM benchmark", subtitle_for(rows[0], "paths"), 640)
    y = 104
    for category, label in [
        ("optimized", "OPTIMIZED · natural execution pipelines"),
        ("controlled", "CONTROLLED · shared draws, FP32 payoffs, FP64 host moments"),
    ]:
        parts.append(text(32, y, label, 17, MUTED, weight=700))
        y += 14
        selected = sorted(
            (row for row in rows if row["category"] == category),
            key=lambda row: float(row["median_ms"]),
            reverse=True,
        )
        for row in selected:
            name_label = row["implementation"]
            value = float(row["median_ms"])
            color = GPU if name_label in {"metal", "metal tree", "wgpu", "cubecl"} else CPU
            if name_label == "NumPy":
                color = BLUE
            parts.append(text(32, y + 15, escape(name_label), 15, INK))
            bar(parts, 260, y + 2, 530, value, maximum, color)
            parts.append(text(928, y + 15, f"{value:.3f} ms", 15, INK, "end"))
            y += 36
        y += 24
    parts.append(text(32, 590, "Same linear scale. Optimized rows differ in RNG and precision.", 14))
    parts.append(text(32, 614, f"Source: {name}.csv · warm median end-to-end latency", 14))
    finish(parts, name)


def rng_chart():
    name = "rng-2026-12-03"
    rows = rows_for(name)
    maximum = max(float(row["median_ms"]) for row in rows)
    parts = panel_start("Random number generation costs", subtitle_for(rows[0], "samples"), 570)
    stages = ("raw", "uniform", "normal")
    pairs = list(dict.fromkeys((row["generator"], row["mode"]) for row in rows))
    index = {(row["generator"], row["mode"], row["stage"]): row for row in rows}
    for i, stage in enumerate(stages):
        parts.append(text(252 + i * 225, 112, stage.upper(), 16, MUTED, weight=700))
    for i, (generator, mode) in enumerate(pairs):
        y = 135 + i * 39
        parts.append(text(32, y + 13, escape(f"{generator} / {mode}"), 14, INK))
        for k, stage in enumerate(stages):
            x = 252 + k * 225
            row = index.get((generator, mode, stage))
            if row is None:
                parts.append(text(x, y + 13, "—", 14))
                continue
            value = float(row["median_ms"])
            color = GPU if mode == "metal" else BLUE if generator == "PCG64" else CPU
            bar(parts, x, y, 132, value, maximum, color)
            parts.append(text(x + 207, y + 13, f"{value:.3f}", 14, INK, "end"))
    parts.append(text(32, 512, "Warm median ms · shared scale · absent rows were not measured.", 14))
    parts.append(
        text(32, 534, "Raw word widths vary. Philox normals use FP32 on CPU and GPU; other generators use FP64.", 14)
    )
    parts.append(text(32, 556, f"Source: {name}.csv · allocation boundaries differ by implementation.", 14))
    finish(parts, name)


def main():
    latency_chart()
    unified_chart()
    rng_chart()


if __name__ == "__main__":
    main()
