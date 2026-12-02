"""Estimate the cost of, then download, the daily CME futures bars used in this study.

Data: Databento, dataset GLBX.MDP3 (CME Globex, history from June 2010), schema
ohlcv-1d (one bar per contract per day). For each product two continuous series
are fetched: the front contract (rank 0) and the next one (rank 1), both rolled
by volume (e.g. ES.v.0 and ES.v.1). Databento continuous series are NOT
back-adjusted: each bar keeps the price and instrument_id of the real contract.
Having rank 1 lets us compute returns across a roll without an artificial jump
(see src/nm/data.py).

The API key is read from the DATABENTO_API_KEY environment variable.
Never write the key in a file of this repository.

Usage
-----
    python scripts/download_databento.py --list                  # the products, no API call
    python scripts/download_databento.py                         # cost estimate only (free)
    python scripts/download_databento.py --download --budget 20  # download if total <= 20 USD

Nothing is downloaded (and nothing is billed) without --download, and the
download is refused if the estimated total exceeds --budget.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DATASET = "GLBX.MDP3"
SCHEMA = "ohlcv-1d"

# 38 liquid CME Group futures, six asset classes.
PRODUCTS = {
    # equity indices
    "ES": ("E-mini S&P 500", "equity"),
    "NQ": ("E-mini Nasdaq-100", "equity"),
    "YM": ("E-mini Dow", "equity"),
    "RTY": ("E-mini Russell 2000", "equity"),
    "NKD": ("Nikkei 225 (USD)", "equity"),
    # interest rates
    "ZT": ("2-year T-note", "rates"),
    "ZF": ("5-year T-note", "rates"),
    "ZN": ("10-year T-note", "rates"),
    "ZB": ("30-year T-bond", "rates"),
    "UB": ("Ultra T-bond", "rates"),
    "SR3": ("3-month SOFR", "rates"),
    # currencies
    "6E": ("Euro", "fx"),
    "6J": ("Japanese yen", "fx"),
    "6B": ("British pound", "fx"),
    "6A": ("Australian dollar", "fx"),
    "6C": ("Canadian dollar", "fx"),
    "6S": ("Swiss franc", "fx"),
    "6N": ("New Zealand dollar", "fx"),
    "6M": ("Mexican peso", "fx"),
    # energy
    "CL": ("WTI crude oil", "energy"),
    "BZ": ("Brent crude oil", "energy"),
    "HO": ("Heating oil", "energy"),
    "RB": ("RBOB gasoline", "energy"),
    "NG": ("Natural gas", "energy"),
    # metals
    "GC": ("Gold", "metals"),
    "SI": ("Silver", "metals"),
    "HG": ("Copper", "metals"),
    "PL": ("Platinum", "metals"),
    "PA": ("Palladium", "metals"),
    # agriculture and livestock
    "ZC": ("Corn", "agri"),
    "ZW": ("Chicago wheat", "agri"),
    "KE": ("KC hard red wheat", "agri"),
    "ZS": ("Soybeans", "agri"),
    "ZM": ("Soybean meal", "agri"),
    "ZL": ("Soybean oil", "agri"),
    "LE": ("Live cattle", "agri"),
    "GF": ("Feeder cattle", "agri"),
    "HE": ("Lean hogs", "agri"),
}
RANKS = (0, 1)  # front and next contract


def symbols(products=PRODUCTS, ranks=RANKS) -> list[str]:
    return [f"{p}.v.{r}" for p in products for r in ranks]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2010-06-07")
    p.add_argument("--end", default="2026-12-01")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--list", action="store_true", help="print the products and exit")
    p.add_argument("--download", action="store_true")
    p.add_argument("--budget", type=float, default=0.0, help="maximum total cost in USD for --download")
    a = p.parse_args()

    syms = symbols()
    print(f"{len(PRODUCTS)} products, {len(syms)} continuous series, {a.start} -> {a.end}, schema {SCHEMA}")
    if a.list:
        for k, (name, cls) in PRODUCTS.items():
            print(f"{k:>4}  {cls:<7} {name}")
        return 0

    import databento as db  # imported here so --list works without the package

    client = db.Historical()  # uses DATABENTO_API_KEY
    total = client.metadata.get_cost(
        dataset=DATASET, start=a.start, end=a.end, symbols=syms,
        schema=SCHEMA, stype_in="continuous",
    )
    print(f"TOTAL estimated: {total:.2f} USD")

    if not a.download:
        print("Estimate only. Re-run with --download --budget <USD> to fetch the data.")
        return 0
    if total > a.budget:
        print(f"Refused: estimated total {total:.2f} USD exceeds budget {a.budget:.2f} USD.")
        return 1

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / f"{SCHEMA}_{a.start}_{a.end}.dbn.zst"
    client.timeseries.get_range(
        dataset=DATASET, start=a.start, end=a.end, symbols=syms,
        schema=SCHEMA, stype_in="continuous", path=target,
    )
    # also save a parquet copy with the continuous symbol on each row
    store = db.DBNStore.from_file(target)
    df = store.to_df(map_symbols=True)
    df.to_parquet(outdir / f"{SCHEMA}.parquet")
    print(f"saved {len(df)} bars to {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
