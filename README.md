# Temporal order-flow imbalance in crypto spot markets

**Out-of-sample predictability and cross-exchange robustness**

> **Status:** in progress (December 2026 – February 2027). The metric library, its tests and the data pipeline are in place; results will be added as each step is completed, including negative ones.

## Research question

Does taking the **time structure** of order-flow imbalance (OFI) into account improve the prediction of short-horizon mid-price changes **out of sample**, relative to the classical aggregated OFI of Cont, Kukanov & Stoikov (2014), and does any gain **transfer across assets and exchanges** without recalibration?

This is a deliberately narrow, falsifiable extension of existing work, not a claim of novelty: Kolm, Turiel & Westray (2023) already show that lagged, multi-level OFI carries predictive information. The aim here is to test whether a simple, interpretable linear filter captures that information, and how robust it is across markets.

## Data

| | |
|---|---|
| Source | [Tardis.dev](https://docs.tardis.dev/downloadable-csv-files) `quotes` (best bid/ask prices and sizes), free for the first day of each month |
| Markets | Binance Spot and OKX Spot, BTC/USDT and ETH/USDT |
| Dates | 1st of each month, January 2024 – November 2026: 35 dates, 140 files |
| Split | train 2024 (12 days) · validation 2025 (12) · **test 2026 (11), locked until the end** |
| Implementation check | LOBSTER free sample (Nasdaq, 21 June 2012), used only to check the OFI computation against CKS 2014 |

`python scripts/download_tardis.py` fetches the files; raw data is not committed.

## Method

**Target.** Mid-price change over the next *h* seconds, in basis points: `Y(t,h) = 1e4 · log(m(t+h) / m(t))`, with *h* = 5 s (main) and 1 s, 10 s (secondary).

**Features.** Best-level OFI aggregated per second and normalised by depth estimated on past data only.

| Model | Prediction |
|---|---|
| M0 | zero (naive baseline) |
| QI | queue imbalance at time *t* (state of the book, no history) |
| M1 | classical OFI: equal-weight sum of the last 10 seconds |
| M2 | exponentially weighted OFI, decay chosen on the validation set |
| M3 | freely estimated filter over the last 10 seconds (Ridge) |

**Statistics.**
- Out-of-sample R², MSE and information coefficient against M0.
- Main test: loss differential M1 vs M3 (Diebold–Mariano), with HAC standard errors because 5-second targets sampled every second overlap; results checked on non-overlapping samples.
- Block bootstrap confidence intervals; results reported day by day; Holm correction for secondary comparisons.

**Robustness.** Transfer matrix: fit on one asset/exchange, evaluate on the others without recalibration.

**Economic value.** Break-even analysis: is the predicted move larger than half-spread plus fees? Sensitivity to fee levels.

**Extension (if time allows).** Cross-exchange lead–lag: does Binance OFI predict OKX mid-price changes, and the reverse?

## Known limitations

- Only 35 distinct dates; BTC/ETH and the two exchanges are strongly correlated, so the 140 files are far from independent.
- First-day-of-month sampling may not be representative (calendar effects).
- Top-of-book quotes only: no deeper levels, no queue positions, no latency model.

## Repository layout

```
scripts/download_tardis.py   free data download (idempotent)
src/lob/metrics.py           spreads, microprice, depth imbalance, OFI, impact regression
tests/                       unit tests on hand-built order books
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
python scripts/download_tardis.py --limit 1
```

## Roadmap

- [ ] Data download and quality report (gaps, crossed quotes, timestamps)
- [ ] OFI check on LOBSTER against CKS 2014
- [ ] Targets, features and chronological split
- [ ] M0, QI, M1 out of sample
- [ ] M2, M3 and the main loss-differential test
- [ ] Transfer matrix and cost analysis
- [ ] Research note (6–8 pages) with results and limitations

## References

- Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.
- Gould, M. D., & Bonart, J. (2016). Queue imbalance as a one-tick-ahead price predictor in a limit order book. *Market Microstructure and Liquidity*, 2(2).
- Kolm, P. N., Turiel, J., & Westray, N. (2023). Deep order flow imbalance: Extracting alpha at multiple horizons from the limit order book. *Mathematical Finance*, 33(4), 1044–1081.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
