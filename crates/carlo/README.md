# carlo

The portable financial computation library at the centre of the Carlo workspace. It provides the analytical and Monte Carlo reference calculations used by the Python bindings, live repricer and GPU experiments. It has no dependency on a GPU runtime, Python interpreter or exchange connection.

## Concepts and technology

**Black-76** expresses European option prices in terms of an expiry forward. **Monte Carlo** estimates an expectation by sampling possible futures; GBM assumes constant volatility, while Heston models stochastic variance. **Rayon** is a Rust data-parallel library that distributes independent work across CPU threads. **ChaCha8** is an eight-round pseudorandom generator used here for reproducible logical streams.

## Source map

| Module | Responsibility |
|---|---|
| [`black76`](src/black76.rs) | Analytical European prices, Greeks and implied-volatility inversion |
| [`gbm`](src/gbm.rs) | Single-step GBM terminal simulation |
| [`paths`](src/paths.rs) | GBM/Heston paths, Euler and martingale-corrected QE, European, Asian and up-and-out payoffs |
| [`greeks`](src/greeks.rs) | Bump-and-reprice delta, gamma and vega using common random numbers |
| [`var`](src/var.rs) | One-day portfolio VaR and expected shortfall using full revaluation and nested simulation |
| [`engine`](src/engine.rs) | Shared sampling, execution and moment aggregation |

The public entry points are exported from [`lib.rs`](src/lib.rs). `Vanilla` describes a European contract, `Sim` selects the path count, seed and execution mode, and `Estimate` carries a price and its Monte Carlo standard error.

## Example

```rust
use carlo::{Exec, Right, Sim, Vanilla, black76, gbm};

fn main() -> Result<(), carlo::McError> {
    let option = Vanilla { k: 72_000.0, t: 0.21, right: Right::Call };
    let sim = Sim { paths: 100_000, seed: 42, exec: Exec::Parallel };
    let exact = black76::price(67_931.42, &option, 0.3833)?;
    let mc = gbm::european(67_931.42, &option, 0.3833, &sim)?;
    println!("Black-76: {exact:.2}; MC: {:.2} ± {:.2}", mc.price, mc.std_err);
    Ok(())
}
```

From the repository root:

```sh
cargo test --locked --release -p carlo
cargo doc --locked -p carlo --no-deps --open
just bench-rs
```

## Numerical contract

Inputs use the expiry forward, zero interest rates, annualised decimal volatility and time in years. CPU calculations use FP64. Fixed logical chunks, ChaCha8 streams and ordered aggregation make sequential and parallel estimates bit-identical for a fixed simulation configuration and implementation. Path simulation steps also determine monitoring dates; changing them can change the contract payoff.

The `gpu-experiments` feature exposes internal reference/replay helpers for experiments, not a GPU execution backend. This is a research library, not a published or production-certified pricing service.

**Read next:** [Financial concepts](../../docs/concepts.md) · [RNG design](../../docs/random-number-generation.md) · [Reading results](../../docs/reading-results.md) · [Workspace overview](../../README.md)
