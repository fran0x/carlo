# carlo-py

The Python extension for Carlo's Rust financial library. It lets Python retain its convenient market-data, calibration and analysis workflows while delegating expensive simulation to native Rust.

## What are PyO3 and maturin?

[PyO3](https://pyo3.rs/) provides Rust bindings to Python and lets Rust functions become importable Python extension functions. [maturin](https://www.maturin.rs/) builds and installs such extensions into Python environments. This crate produces a native module named `carlo_py`, not a separate pricing engine.

The Rust [numpy bindings](https://docs.rs/numpy/) exchange arrays with NumPy. Computation can detach from Python's GIL through PyO3's `Python::detach`, allowing Rust's Rayon workers to run independently of the Python interpreter.

```text
Python / NumPy
    |
    v  PyO3 extension boundary
carlo_py
    |
    v
carlo financial library (FP64, Rayon)
```

## API and implementation

The bindings live in [`src/lib.rs`](src/lib.rs). The native module is built as a `cdylib`; [`pyproject.toml`](pyproject.toml) describes its Python packaging.

| Function | Responsibility |
|---|---|
| `gbm_european` | European GBM price and standard error |
| `gbm_european_book` | Equal-length NumPy input arrays; returns price and error arrays |
| `heston_price` | Heston European, Asian or up-and-out valuation with Euler or QE |
| `sample_book` | Example portfolio |
| `sample_book_var` | One-day VaR and expected shortfall for the sample book |

For book pricing, work is parallelized across instruments, with sequential simulation inside each instrument. This avoids nested parallel scheduling and reduces calls across the Python/Rust boundary.

## Get started

From the repository root:

```sh
just tools
just py-build
uv run python -c 'import carlo_py; print(carlo_py.gbm_european(67931.42, 72000, 0.21, 0.3833, paths=100000))'
uv run pytest -q
```

```python
import carlo_py

price, se = carlo_py.gbm_european(
    67_931.42, 72_000, 0.21, 0.3833,
    paths=100_000, seed=42, parallel=True,
)
print(price, se)
```

The default project environment uses Python 3.13. The extension follows the core's zero-rate forward convention and exposes CPU calculations only. It is installed locally, not published to PyPI.

**Read next:** [Python/Rust journey](../../docs/journey.md) · [Core library](../carlo) · [Python reference implementations](../../python) · [Workspace overview](../../README.md)
