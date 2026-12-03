# carlo-live

A read-only application that subscribes to Deribit option ticker updates, reprices the instruments with the CPU Monte Carlo library and records local repricing latency. It connects the offline financial experiments to a live market-data feed.

## Technology and design

A **WebSocket** is a persistent bidirectional connection that lets the exchange push ticker updates. Deribit exposes public JSON-RPC subscriptions, so no account or trading credentials are required.

[Tokio](https://tokio.rs/) is an asynchronous Rust runtime; [tokio-tungstenite](https://docs.rs/tokio-tungstenite/) provides WebSocket transport, with rustls for TLS. Carlo deliberately uses a current-thread runtime and sequential pricing for this application. It is a latency-measurement example, not a low-latency execution engine.

HDR Histogram records a distribution of local completion times rather than relying on a single average.

```text
Deribit public WebSocket
           |
           v  start timer on message receipt
Parse ticker + identify option
           |
           v
carlo::gbm::european (CPU)
           |
           v  stop timer
Latency histogram
```

## Source map

| File | Responsibility |
|---|---|
| [`main.rs`](src/main.rs) | CLI, connection, subscription, ticker parsing, repricing and timing |
| [`instrument.rs`](src/instrument.rs) | Deribit option-name parsing, strike, expiry and call/put interpretation |

Each update uses the expiry forward and mark implied volatility. The application measures message receipt through parsing and completed Monte Carlo pricing, excluding verbose output, exchange publication time, network transit before receipt and order execution.

## Run

From the repository root:

```sh
cargo test --locked -p carlo-live
just live --help
just live --instrument BTC-29JAN27-72000-C --paths 100000 --max-messages 50 --verbose
```

The instrument is an example; use a currently listed BTC option. Repeat `--instrument` for several contracts, or stop with Ctrl-C. Optional `--pin` requests CPU affinity; exact binding is supported on Linux, while macOS may not provide it.

This application uses public market data only. It does not submit orders, maintain positions, implement execution risk controls or promise production-grade reconnect behaviour.

**Read next:** [Live repricing experiment](../../docs/journey.md#8-live-data) · [Latency interpretation](../../docs/reading-results.md#timings-and-live-latency) · [Core library](../carlo) · [Workspace overview](../../README.md)
