# Documentation visuals

The SVG files are the editable illustration sources, designed to render on a
light neutral canvas in both GitHub themes. Slate represents CPU, teal GPU,
indigo memory or aggregates, amber control or trade-offs and red numerical
hazards. Illustrations are conceptual unless labeled as measured.

- Edit the SVG directly; no browser, diagram compiler or font downloads are required.
- Run `just docs-assets` to refresh the measured latency sweep from the committed CSVs and parse all SVGs as XML.
- The convergence, volatility-skew and loss-distribution illustrations preserve
  the earlier fixed chart coordinates. Their historical Excalidraw originals
  remain available in Git history at commit `6e77b7e`.
- Do not interpret logical thread counts, conceptual rooflines or hypothetical
  crossover curves as measured hardware counters.
