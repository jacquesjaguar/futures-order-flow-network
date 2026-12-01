# Order-flow networks in CME futures

**Does order flow in one market predict short-horizon price moves in another?**

> **Status:** in progress (December 2026 – February 2027). The order-flow metric library, its tests and the data pipeline are in place; results will be added as each step is completed, including negative ones.

## Research question

Does the order-flow imbalance (OFI) of other futures markets improve the **out-of-sample** prediction of a market's mid-price change over the next few seconds, beyond its own order flow, and can these lead–lag dependencies be summarised by a **directed graph that is stable over time**?

The six markets cover four asset classes traded on the same venue (CME Globex):

| Symbol | Contract | Asset class |
|---|---|---|
| ES | E-mini S&P 500 | equity index |
| NQ | E-mini Nasdaq-100 | equity index |
| ZN | 10-year US Treasury note | rates |
| 6E | Euro FX | currency |
| CL | WTI crude oil | energy |
| GC | Gold | metals |

This is an empirical extension of existing work, not a claim of novelty: Cont, Kukanov & Stoikov (2014) relate price changes to a market's own OFI, and Cont, Cucuringu & Zhang (2023) show that lagged OFI of other stocks carries predictive information that decays quickly. Here the question is taken across asset classes and read as a network.

## Data

| | |
|---|---|
| Source | [Databento](https://databento.com), dataset `GLBX.MDP3` (CME Globex), schema `mbp-1` (every change of the best bid/ask and their sizes) |
| Contracts | front month, volume-based roll (`ES.v.0`, …) |
| Sampling | second Tuesday of each month, January 2024 – November 2026 (35 days), 09:30–16:00 New York time |
| Split | train 2024 (12 days) · validation 2025 (12) · **test 2026 (11), locked until the end** |

`python scripts/download_databento.py` prints a cost estimate first; nothing is downloaded without `--download` and a budget. Raw data is not committed (licensed).

## Method

**Targets.** Two complementary targets for each market *i*:
- *Return:* mid-price change over the next *h* seconds, in basis points, `Y_i(t,h) = 1e4 · log(m_i(t+h) / m_i(t))`; *h* = 5 s (main), 1 s and 30 s (secondary).
- *Direction of the next mid-price move* (up / down), whenever it occurs. ES and ZN are large-tick contracts: the spread is almost always one tick and the mid moves rarely, so `Y_i(t,h)` is often exactly zero and a regression R² can be tiny even when the signal is real. The direction target (as in Gould & Bonart, 2016) and a microprice-based return are used as robustness checks.

**Features.** Best-level OFI of each market, aggregated on a time grid (1 s, and 100 ms to look for sub-second leads), normalised by that market's depth estimated on past data only.

| Model | Information used to predict market *i* |
|---|---|
| M0 | none (prediction = 0; base rate for the direction target) |
| M1 | own OFI, last *K* intervals, plus own past returns |
| M2 | M1 + lagged OFI of the five other markets (Ridge / LASSO; logistic version for the direction target) |

**The graph.** The cross-market coefficients of M2 define a weighted directed graph: an edge *j → i* means that order flow in *j* helps predict *i*. Reported: in/out-strength of each market, decay of edges with the lag, and stability of the graph between 2024, 2025 and 2026.

**Statistics.**
- Return target: out-of-sample R² and Diebold–Mariano tests of M2 vs M1 for each market, with HAC standard errors (overlapping targets) and block bootstrap.
- Direction target: log-loss and accuracy against the base rate, compared between M1 and M2 with the same loss-differential test.
- Edge significance with Benjamini–Hochberg control of the false discovery rate (many edges × lags).
- Results reported day by day.

**Controls against spurious lead–lag.**
- Own past returns and a common market factor in every model.
- Staleness of quotes (time since last update) as a control; check that edges survive at the finer 100 ms grid.
- Macro-release minutes (8:30, 10:00, 14:00 New York) flagged and analysed separately.

**Economic value.** Is the predicted move larger than half the spread plus fees? Sensitivity to cost assumptions.

## Known limitations

- 35 days only; regimes (rates cycle, oil shocks) may not repeat.
- Predictive is not causal: a common driver can create an edge.
- Top of book only; no queue positions or latency model; front-month rolls handled by the data vendor's volume rule.

## Repository layout

```
scripts/download_databento.py   cost estimate, then download (API key from environment)
src/lob/metrics.py              spreads, microprice, depth imbalance, OFI, impact regression
tests/                          unit tests on hand-built order books
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
export DATABENTO_API_KEY=...        # never commit it
python scripts/download_databento.py            # estimate only
```

## Roadmap

- [ ] Cost estimate, download and data-quality report (gaps, crossed quotes, roll dates)
- [ ] OFI per market; contemporaneous check of Cont–Kukanov–Stoikov on ES
- [ ] Targets, features and chronological split
- [ ] M0 and M1 for each market
- [ ] M2, the graph, and the main tests
- [ ] Stability of the graph across years; cost analysis
- [ ] Research note (6–8 pages) with results and limitations

## References

- Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.
- Cont, R., Cucuringu, M., & Zhang, C. (2023). Cross-impact of order flow imbalance in equity markets. *Quantitative Finance*, 23(10), 1373–1393.
- Gould, M. D., & Bonart, J. (2016). Queue imbalance as a one-tick-ahead price predictor in a limit order book. *Market Microstructure and Liquidity*, 2(2).
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*, 57(1), 289–300.
