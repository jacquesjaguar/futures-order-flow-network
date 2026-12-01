# Limit-order-book microstructure across venues and asset classes

How does liquidity differ between an equity on a lit exchange and a crypto pair on a 24/7 venue, and does order-flow imbalance move prices the same way in both?

> **Status:** work in progress. The metric library and its tests are in place; the comparative study is being built notebook by notebook.

## Questions

1. **Liquidity:** quoted and effective spreads (in bps of the mid), top-of-book depth and depth imbalance, by venue and time of day.
2. **Price formation:** does best-level order-flow imbalance (OFI) explain short-horizon mid-price changes, and is the price-impact coefficient comparable across assets once normalised by depth?
3. **Market structure:** what differs between venues (tick size, trading hours, fragmentation, maker-taker fees) and how it shows up in the numbers.

## Metrics (`src/lob/metrics.py`)

| Function | Meaning |
|---|---|
| `quoted_spread_bps` | (ask − bid) / mid |
| `effective_spread_bps` | 2 · side · (trade price − mid) / mid |
| `microprice` | size-weighted mid |
| `depth_imbalance` | (bid size − ask size) / (bid size + ask size) |
| `order_flow_imbalance` | best-level OFI, Cont, Kukanov & Stoikov (2014) |
| `ofi_price_impact` | regression of Δmid on aggregated OFI: slope, R², n |
| `liquidity_summary` | one comparable row per venue / asset |

Every function is unit-tested on hand-built order books (`tests/`), including a simulated book where the true impact is known and must be recovered.

## Data (not committed)

Free sample data is enough to start, for example LOBSTER sample files (Nasdaq equities) and public historical best-bid/offer data published by some crypto exchanges. Raw files go in `data/` and are ignored by git.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

## Roadmap

- [ ] Loaders for one equity sample and one crypto pair into the common format
- [ ] Liquidity profile by time of day for each asset
- [ ] OFI price-impact regressions at 1 s, 10 s, 60 s; compare across assets
- [ ] Write-up: what the differences say about each market's structure

## Reference

Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.
