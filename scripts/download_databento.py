"""Estimate the cost of, then download, the CME futures data used in this study.

Data: Databento, dataset GLBX.MDP3 (CME Globex), front-month continuous contracts
rolled by volume (e.g. ES.v.0), US cash session 09:30-16:00 New York time,
on the second Tuesday of each month.

The API key is read from the DATABENTO_API_KEY environment variable.
Never write the key in a file of this repository.

Usage
-----
    python scripts/download_databento.py --list                 # the dates, no API call
    python scripts/download_databento.py                        # cost estimate only (free)
    python scripts/download_databento.py --schema bbo-1s        # estimate for a cheaper schema
    python scripts/download_databento.py --download --budget 100  # download if total <= 100 USD

Nothing is downloaded (and nothing is billed) without --download, and the
download is refused if the estimated total exceeds --budget.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DATASET = "GLBX.MDP3"
PRODUCTS = {
    "ES": "E-mini S&P 500 (equity index)",
    "NQ": "E-mini Nasdaq-100 (equity index)",
    "ZN": "10-year US Treasury note (rates)",
    "6E": "Euro FX (currency)",
    "CL": "WTI crude oil (energy)",
    "GC": "Gold (metals)",
}
SYMBOLS = [f"{p}.v.0" for p in PRODUCTS]          # front month, volume-based roll
SESSION = ("09:30", "16:00")                      # New York time
TZ = "America/New_York"


def second_tuesdays(start: date, end: date) -> list[date]:
    out, y, m = [], start.year, start.month
    while date(y, m, 1) <= end:
        first = date(y, m, 1)
        first_tue = first + timedelta(days=(1 - first.weekday()) % 7)
        out.append(first_tue + timedelta(days=7))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def window_utc(d: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    s = pd.Timestamp(f"{d} {SESSION[0]}", tz=TZ).tz_convert("UTC")
    e = pd.Timestamp(f"{d} {SESSION[1]}", tz=TZ).tz_convert("UTC")
    return s, e


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-11-30")
    p.add_argument("--schema", default="mbp-1", help="mbp-1 (event-level top of book) or bbo-1s (1-second snapshots)")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--list", action="store_true", help="print the dates and exit")
    p.add_argument("--download", action="store_true")
    p.add_argument("--budget", type=float, default=0.0, help="maximum total cost in USD for --download")
    a = p.parse_args()

    days = second_tuesdays(date.fromisoformat(a.start), date.fromisoformat(a.end))
    print(f"{len(days)} dates, symbols {', '.join(SYMBOLS)}, schema {a.schema}")
    if a.list:
        for d in days:
            s, e = window_utc(d)
            print(d, s.isoformat(), "->", e.isoformat())
        return 0

    import databento as db  # imported here so --list works without the package

    client = db.Historical()  # uses DATABENTO_API_KEY
    costs = {}
    for d in days:
        s, e = window_utc(d)
        costs[d] = client.metadata.get_cost(
            dataset=DATASET, start=s, end=e, symbols=SYMBOLS,
            schema=a.schema, stype_in="continuous",
        )
        print(f"{d}: {costs[d]:8.2f} USD")
    total = sum(costs.values())
    print(f"TOTAL estimated: {total:.2f} USD")

    if not a.download:
        print("Estimate only. Re-run with --download --budget <USD> to fetch the data.")
        return 0
    if total > a.budget:
        print(f"Refused: estimated total {total:.2f} USD exceeds budget {a.budget:.2f} USD.")
        return 1

    outdir = Path(a.out) / a.schema
    outdir.mkdir(parents=True, exist_ok=True)
    for d in days:
        target = outdir / f"{d}.dbn.zst"
        if target.exists() and target.stat().st_size > 0:
            continue
        s, e = window_utc(d)
        print(f"downloading {d}", flush=True)
        client.timeseries.get_range(
            dataset=DATASET, start=s, end=e, symbols=SYMBOLS,
            schema=a.schema, stype_in="continuous", path=target,
        )
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
