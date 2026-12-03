# Documentation visuals

The SVG files are the editable illustration sources, designed to render on a
light neutral canvas in both GitHub themes. Slate represents CPU, teal GPU,
indigo memory or aggregates, amber control or trade-offs and red numerical
hazards. Illustrations are conceptual unless labeled as measured.

- Edit the SVG directly; no browser, diagram compiler or font downloads are required.
- Run `just docs-assets` to regenerate the latency sweep, unified GBM chart and RNG comparison from committed CSVs. Run `just docs-check` to check relative Markdown file links, SVG XML, unused SVGs and generated chart freshness; CI runs the same check.
- The convergence, volatility-skew and loss-distribution illustrations preserve
  the earlier fixed chart coordinates. Their historical Excalidraw originals
  remain available in Git history at commit `6e77b7e`.
- Do not interpret logical thread counts, conceptual rooflines or hypothetical
  crossover curves as measured hardware counters.

![Carlo visual design reference](visual-design-reference.svg)

The historical benchmark illustrations use the published values in `journey.md`
and `gpu-computing.md`; newer GPU measurements can be traced to `benchmarks/results/*.csv`.
The Python/GPU comparison deliberately separates the two historical runs. Conceptual
paths, sensitivity curves, occupancy and latency distributions are labeled as such.
