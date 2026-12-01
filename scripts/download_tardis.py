"""Download the free Tardis.dev quote files used in this study.

Tardis publishes the first day of every month without an API key:
    https://datasets.tardis.dev/v1/{exchange}/{data_type}/{YYYY}/{MM}/{DD}/{symbol}.csv.gz

Usage
-----
    python scripts/download_tardis.py --dry-run          # list the 140 files
    python scripts/download_tardis.py --limit 1          # download one file to check its size
    python scripts/download_tardis.py                    # download everything (several GB)

Files that already exist are skipped, so the script can be re-run safely.
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://datasets.tardis.dev/v1"
DATA_TYPE = "quotes"
MARKETS = {                       # Tardis exchange id -> symbols
    "binance": ["BTCUSDT", "ETHUSDT"],
    "okex": ["BTC-USDT", "ETH-USDT"],   # "okex" is Tardis' id for OKX Spot
}


def first_days(start: date, end: date) -> list[date]:
    """First day of each month from start to end (inclusive)."""
    out, y, m = [], start.year, start.month
    while date(y, m, 1) <= end:
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def url_for(exchange: str, symbol: str, d: date) -> str:
    return f"{BASE}/{exchange}/{DATA_TYPE}/{d:%Y/%m/%d}/{symbol}.csv.gz"


def is_valid_gzip(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-11-01")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="stop after N downloads")
    a = p.parse_args()

    days = first_days(date.fromisoformat(a.start), date.fromisoformat(a.end))
    jobs = [(ex, sym, d) for d in days for ex, syms in MARKETS.items() for sym in syms]
    print(f"{len(days)} dates x {sum(map(len, MARKETS.values()))} markets = {len(jobs)} files")

    done = 0
    for ex, sym, d in jobs:
        target = Path(a.out) / ex / sym / f"{d:%Y-%m-%d}.csv.gz"
        url = url_for(ex, sym, d)
        if a.dry_run:
            print(url)
            continue
        if target.exists() and is_valid_gzip(target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        print(f"downloading {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as e:  # skip this file and continue
            print(f"  FAILED: {e}", file=sys.stderr)
            tmp.unlink(missing_ok=True)
            continue
        if not is_valid_gzip(tmp):
            print("  FAILED: corrupt gzip", file=sys.stderr)
            tmp.unlink(missing_ok=True)
            continue
        tmp.rename(target)
        print(f"  ok ({target.stat().st_size / 1e6:.1f} MB)")
        done += 1
        if a.limit and done >= a.limit:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
