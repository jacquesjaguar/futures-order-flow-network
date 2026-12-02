# Network momentum in CME futures

**Does following the trend of a market's "neighbours" — in a graph learned from prices — beat following each market's own trend, out of sample in 2023–2026 and after costs? And is the graph stable over time?**

> **Status:** in progress (December 2026 – February 2027). The data pipeline, the graph-learning code, the backtest and the tests are in place; results will be added step by step, including negative ones.

## Why this question

Trend following on futures is one of the oldest systematic strategies: buy what has been going up, sell what has been going down. *Network momentum* adds one idea: a market's future move may also follow the past trend of the markets it is linked to (for example copper and the Australian dollar, or crude oil and heating oil). Pu, Roberts, Dong & Zohren (2023) learn these links as a graph from prices only and report a strong improvement over single-market trend on 64 futures — but their data stops in **2022**.

This project is a **post-publication test** of that idea:
- on **2023–2026**, after the end of their data, with the calibration frozen at the end of 2022;
- on **38 CME futures across six asset classes** (equity indices, rates, currencies, energy, metals, agriculture);
- **after realistic trading and roll costs** (every futures position must be rolled to the next contract);
- with a study of **how stable the learned graph is** from month to month and across regimes (2020, the 2022 rate shock).

It is an empirical replication-and-extension, not a claim of a new method. Li & Ferreira (2025) study a related lead–lag trend strategy on commodity futures only.

## Data

| | |
|---|---|
| Source | [Databento](https://databento.com), dataset `GLBX.MDP3` (CME Globex, from June 2010), schema `ohlcv-1d` (daily bars) |
| Markets | 38 products (`scripts/download_databento.py --list`): ES NQ YM RTY NKD · ZT ZF ZN ZB UB SR3 · 6E 6J 6B 6A 6C 6S 6N 6M · CL BZ HO RB NG · GC SI HG PL PA · ZC ZW KE ZS ZM ZL LE GF HE |
| Contracts | front and next contract, volume-based roll (`ES.v.0`, `ES.v.1`, …) |
| Returns | roll-adjusted: each day's return is measured on the same real contract (no artificial jump at the roll) — see `src/nm/data.py` |
| Periods | **calibration 2010–2022** · **test 2023 – Nov. 2026, locked**: looked at once, at the end |

`python scripts/download_databento.py` prints a cost estimate first; nothing is downloaded without `--download` and a budget. Daily bars are small (tens of MB). Raw data is not committed (licensed).

## Method

**Trend features.** For each market and each day: past returns over 1 day, 1, 3, 6 and 12 months, divided by the market's current volatility (EWMA, 60 days).

**The graph.** At every month-end, using only the previous 252 days, each market is described by its trend features over that window. Two markets get a strong edge when these features move together. Weights are learned with the smooth-graph method of Kalofolias (2016), as in Pu et al. (2023):

  minimise  Σ W<sub>ij</sub> · distance<sub>ij</sub> − α · Σ log(degree<sub>i</sub>) + β · ‖W‖²  over symmetric W ≥ 0.

Baseline graph: thresholded absolute correlations of daily returns.

**Network signal.** The neighbours' trend of market *i* is the graph-weighted average of the other markets' features (normalised adjacency D<sup>−½</sup>WD<sup>−½</sup>).

**Strategies compared** (same sizing: each market at the same target volatility, positions decided at the close of *t*, earning the return of *t+1*):

| Strategy | Uses |
|---|---|
| TSMOM 12m | sign of each market's own 12-month return (Moskowitz, Ooi & Pedersen, 2012) |
| Individual | each market's own trend features (1d … 12m), linear combination |
| **Network** | the neighbours' trend features, through the learned graph |
| Combined | own + neighbours' features |
| Network (correlation graph) | same as Network, with the baseline graph |

Linear coefficients are fitted once on 2010–2022 (pooled ridge regression of the next day's volatility-scaled return) and then frozen. The graph keeps being re-learned each month with past data only.

**Costs.** Trading cost per unit of turnover (half-spread + slippage, per market, with a sensitivity analysis), plus the cost of rolling every open position to the next contract.

**Statistics.**
- Sharpe ratios, drawdowns, turnover; gross and net.
- Network vs Individual / TSMOM: test of equal Sharpe ratios with HAC errors (Ledoit & Wolf, 2008), and a paired block bootstrap.
- Regression of the network strategy on TSMOM: does it keep a positive alpha (something single-market trend does not already deliver)?
- Results by year and by asset class; hyper-parameters (α, β, lookback) chosen on the calibration period only.

**Stability of the graph.** Month-to-month overlap of the strongest edges (Jaccard index), which edges persist, and how the graph changes in stress periods.

## Known limitations

- 2023–2026 is under four years of daily data: a Sharpe difference has a wide confidence interval.
- Some contracts start later than 2010 (e.g. RTY on CME in 2017, SOFR futures in 2018); the universe grows over time.
- One data vendor, one roll rule (volume); costs are modelled, not measured from real fills.
- A good backtest is not causality: two markets can be linked because of a common driver.

## Repository layout

```
scripts/download_databento.py   cost estimate, then download (API key from environment)
src/nm/data.py                  roll-adjusted daily returns from front/next contracts
src/nm/features.py              volatility-normalised trend features
src/nm/graph.py                 graph learning (Kalofolias 2016), correlation baseline, stability
src/nm/pipeline.py              the strategies, fitted on calibration data only
src/nm/backtest.py              volatility targeting, trading and roll costs
src/nm/evaluation.py            Sharpe, HAC Sharpe-difference test, block bootstrap, alpha regression
tests/                          unit tests (roll handling, no look-ahead, graph recovery, costs)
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

- [ ] Cost estimate, download, data-quality report (gaps, roll dates, outliers)
- [ ] Single-market trend (TSMOM, Individual) on calibration data — sanity check against the literature
- [ ] Learned graph and correlation graph; network signal; choice of α, β, lookback on 2010–2022
- [ ] Cost model and sensitivity
- [ ] Locked test 2023–2026: all strategies, tests, alpha regression
- [ ] Stability of the graph over time
- [ ] Research note (6–8 pages) with results and limitations

## References

- Pu, X., Roberts, S., Dong, X., & Zohren, S. (2023). Network momentum across asset classes. arXiv:2308.11294.
- Li, L., & Ferreira, W. (2025). Follow the leader: enhancing systematic trend-following using network momentum. arXiv:2501.07135.
- Kalofolias, V. (2016). How to learn a graph from smooth signals. *AISTATS*.
- Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*, 104(2), 228–250.
- Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850–859.
