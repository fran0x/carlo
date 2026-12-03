# Carlo's concepts in plain English

Start here if options, Monte Carlo or Value at Risk are new to you. This page explains what
carlo is trying to calculate before the [results guide](reading-results.md) explains its actual
output.

At its core, carlo asks four questions:

1. What might an option be worth under a chosen model?
2. How noisy is that calculation?
3. How much could a group of positions lose over one day?
4. Can the calculation run fast enough to be useful? See [CPU and GPU basics](#cpu-and-gpu-basics).

Pricing and risk share simulation techniques but need not use the same probability measure or paths: pricing uses risk-neutral dynamics, whereas risk uses assumed market shocks and conditional revaluation.

![Possible futures become either a model price or a loss distribution](assets/concepts-overview.svg)

## The basic objects

An **option** is a contract linked to an asset such as Bitcoin.

- A European **call** gives its holder a positive payoff when settlement finishes above the strike (before accounting for the premium).
- A European **put** gives its holder a positive payoff when settlement finishes below the strike.
- A **book** is a group of positions valued and managed together.
- **Volatility** describes how widely returns tend to move. Higher volatility means a wider
  range of plausible prices.

![Call and put expiration payoff functions](assets/option-payoffs.svg)

## Monte Carlo: try many possible futures

Monte Carlo simulation generates thousands or millions of possible price journeys, usually
called **paths**. For each path, carlo calculates what the option would pay. It averages those
payoffs to estimate the option's value.

Think of it like estimating the average result of a die by rolling it many times. More rolls make
the average steadier. They do not make the die itself more predictable.

A result such as:

```text
price: 3,128.95 ± 6.38
```

means:

- `3,128.95` is the estimated price under the model.
- `6.38` is the **standard error**, or remaining simulation noise.

It does not mean that the market price will stay within `6.38` of the estimate. Four times as
many paths should reduce this numerical noise by about half.

![Simulated trajectories and a separate numerical payoff example](assets/monte-carlo-payoffs.svg)

## CPU and GPU basics

A **CPU** (central processing unit) runs general-purpose programs. A **GPU** (graphics
processing unit) was designed to apply similar calculations to many pixels or vertices.
The same design works for numerical simulations: each simulated future can supply a
different input to the same calculation.

A **core** is hardware that executes instructions. A **thread** is one sequence of work
a program asks the hardware to run. Both processors can handle many threads over time.
Their designs favor different patterns of work:

| | CPU | GPU |
|---|---|---|
| How work progresses | Each core can follow its own sequence of instructions. Caches keep recently used data close, and branch prediction helps the core get ahead of decisions. | Many execution lanes apply an instruction to different inputs together. The GPU can schedule other ready groups while one group waits for data. |
| Where that helps | Following a chain of decisions, responding to one request quickly, or splitting independent tasks across several cores. | Applying the same calculation to a large batch, especially when neighboring lanes read neighboring values. |

**Try four paths.** Suppose a call has a strike of 100 and four simulated final prices
are 90, 105, 110 and 95. Each path pays the amount above 100, with a minimum of zero.
The payoffs are 0, 5, 10 and 0, so Carlo's zero-rate price estimate is **3.75**.
The four payoff calculations are independent. The final average depends on all four.

A CPU can run that loop on one core, process several numbers in a vector instruction,
or split a larger batch among cores. On a GPU, the CPU submits the payoff function once
and assigns a thread to each path. Sending just four paths would leave most lanes idle
and still incur the cost of submitting the job and waiting for the result. A million
paths give the GPU much more work to do per submission.

This distinction is **latency** versus **throughput**. Latency is how long you wait for
the price you requested. Throughput is how many paths finish per second. In a multi-day
simulation, day two of one path still needs day one's price. Thousands of *different*
paths can advance at the same time. [How Carlo maps paths onto the M3 Max](gpu-computing.md#how-do-cpus-and-gpus-divide-the-work)

### Model, sampler and execution engine

GBM or Heston defines the model; Monte Carlo estimates an expectation by sampling;
Rust, Rayon or Metal determines how arithmetic executes. Pricing uses risk-neutral
dynamics, while risk scenarios require assumptions about future market moves.
Changing hardware should not silently change the contract or probability measure.
See the [hardware guide](gpu-architecture.md).

## Three ways to describe the market

**Geometric Brownian motion (GBM)** is the simplest model here. The price moves randomly, while
volatility stays fixed.

**Black-76** gives an exact option price in that simple world. Carlo uses it as an answer key: if
the Monte Carlo result is close to Black-76, the simulation is probably doing what it should.

**Heston** is a richer model where volatility also changes. This lets it reproduce the broad
shape seen in option markets, where one flat volatility does not fit every strike. The fixed
example in this repository slopes down as the strike rises; traders usually call that a
**volatility skew**. More flexibility does not make Heston true; it remains a simplified
description of the market.

![Conceptual GBM and Heston trajectories](assets/gbm-heston.svg)

## Black–Scholes and Black-76: the same pricing framework

Monte Carlo is a numerical method, not an alternative financial model to Black–Scholes.
The classical Black–Scholes–Merton model assumes lognormal spot dynamics with constant
volatility. For a European call with deterministic interest rate $r$ and continuous
yield $q$, its spot-based formula is

$$
C=S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2).
$$
With the matching forward $F_0=S_0e^{(r-q)T}$, this becomes Black-76:

$$
C=e^{-rT}[F_0N(d_1)-KN(d_2)],\qquad
P=e^{-rT}[KN(-d_2)-F_0N(-d_1)],
$$
$$
d_1=\frac{\ln(F_0/K)+\frac12\sigma^2T}{\sigma\sqrt T},
\qquad d_2=d_1-\sigma\sqrt T.
$$
Here $N$ is the standard normal cumulative distribution function, $K$ the strike,
$T$ time to expiry in years and $\sigma$ annualized volatility. The formulations
are mathematically equivalent under consistent carry, volatility and discounting
assumptions; spot and forward Greeks are not automatically interchangeable.

Carlo implements the zero-interest-rate forward formulation in
[Rust](../crates/carlo/src/black76.rs) and [Python](../python/pricing.py).
It consumes the observed expiry forward rather than assuming it equals spot.
The Rust implementation also provides analytical forward Greeks and implied
volatility inversion. A standalone spot-based Black–Scholes implementation
is not required for this convention and is not introduced by this documentation.

For risk-neutral forward GBM, Monte Carlo samples

$$
F_T=F_0\exp(-\tfrac12\sigma^2T+\sigma\sqrt T Z),\qquad Z\sim N(0,1).
$$
Averaging the call payoffs estimates the same Black-76 expectation at zero rate.
Black-76 is the analytical reference for validating the simulation, not a market
forecast. For more complex dynamics or path-dependent contracts, simulation becomes
useful even when an analytical European GBM formula exists.

![Spot to forward transformation linking Black–Scholes and Black-76](assets/black-scholes-black76.svg)

## Calibration: fit the model to a snapshot

Calibration adjusts the Heston model's parameters until its prices resemble observed market
prices.

A good fit means that the model describes that market snapshot reasonably well. It does not mean
that the parameters are permanent facts or that the future will follow the model. A parameter
stuck at its allowed limit is a warning that the model may be straining to fit the data.

## Exotic options: the journey matters

Some options depend on the whole price path rather than only the final price.

- A **barrier option** can become worthless if the price touches a particular level.
- An **Asian option** uses an average price over time.

Monte Carlo is useful for these products because it produces the complete path. The same path can
tell us whether a barrier was touched, what the average was and what the final payoff became.

![European, Asian and knock-out payoffs on the same monitored trajectory](assets/path-dependent-payoffs.svg)

## Greeks: small-change gauges

Greeks describe how an option price responds to a small change in one input.

| Greek | Plain-English question |
|---|---|
| Delta | What happens if the underlying price moves a little? |
| Gamma | How quickly will delta itself change? |
| Vega | What happens if implied volatility moves? |
| Theta | What happens when one day passes? |

Traders use Greeks to plan hedges. They are local approximations, not estimates of the worst
possible loss. Large moves, barrier events and changes across the volatility surface need full
repricing or stress scenarios.

![Illustrative delta, gamma, vega and theta curves](assets/greeks-sensitivities.svg)

## VaR: where the bad tail begins

**Value at Risk (VaR)** starts with a book of positions. Carlo creates many possible one-day
market moves, recalculates the book in every scenario, and sorts the gains and losses.

If the output says:

```text
99% VaR: 16,138 USD
```

then, under the model and its inputs, about 99% of the scenarios lose no more than `16,138 USD`.
The worst 1% lose more. VaR is not the maximum possible loss; it only marks where the modelled
loss tail begins.

## Expected shortfall: how bad is the tail?

Expected shortfall asks what VaR leaves unanswered: once a loss crosses that line, how large is
it on average?

```text
99% VaR:             16,138 USD
Expected shortfall:  18,735 USD
```

Here the worst 1% starts near `16,138 USD`, and the average loss inside that tail is
`18,735 USD`. Expected shortfall should therefore be at least as large as VaR.

![Recorded NumPy sample loss distribution, distinct from the Rust figures above](assets/var-loss-distribution.svg)

## Nested Monte Carlo: a simulation inside a simulation

The outer simulation creates possible markets tomorrow. For each one, an inner simulation values
a complicated path-dependent option. This is called **nested Monte Carlo**.

It is useful when an option has no simple pricing formula, but it is expensive: every outer
scenario starts another collection of simulated paths.

![Outer risk scenarios and inner pricing simulations](assets/nested-monte-carlo.svg)

## What people use these numbers for

Model prices and risk estimates can help people:

- compare quotes and implementations;
- size hedges;
- set portfolio risk limits;
- allocate capital;
- test whether faster code still produces the right answer; and
- estimate the computing capacity needed for live pricing.

They should not be used alone as trading signals. Real decisions also need current market data,
actual positions, spreads, fees, liquidity assumptions, historical backtests, stress tests and
an allowance for model error.

The shortest mental model is:

- **Monte Carlo** tries many possible futures.
- **Greeks** describe small changes around today.
- **VaR** marks where the bad tail begins.
- **Expected shortfall** describes how painful that tail is.

Next, [read the results](reading-results.md) to see how these ideas appear in carlo's files and
terminal output.
