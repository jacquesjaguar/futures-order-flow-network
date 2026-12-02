"""From raw daily bars of the front and next contracts to roll-adjusted returns.

Databento continuous series (ES.v.0, ES.v.1, ...) are not back-adjusted: on a roll
day the front series jumps from one real contract to another, and a naive
close-to-close return would include the price gap between the two contracts
(contango/backwardation), which is not a profit anyone could earn.

Rule used here: the return on day t is the return of the contract that is the
front on day t, measured against that SAME contract's close on day t-1. On a roll
day that contract was the next contract (rank 1) the day before, so its t-1
close is taken from the rank-1 series. A day where this price is missing gets a
missing return (never a jump).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_symbol(sym: str) -> tuple[str, int]:
    """'ES.v.0' -> ('ES', 0)."""
    root, _, rank = sym.split(".")
    return root, int(rank)


def roll_adjusted_returns(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily simple returns of each product's front contract, without roll jumps.

    Parameters
    ----------
    bars : DataFrame with columns date, symbol ('ES.v.0', 'ES.v.1', ...),
           instrument_id, close. One row per series and day.

    Returns
    -------
    returns : DataFrame (dates x products) of simple returns, NaN where unknown.
    rolls   : DataFrame (dates x products) of booleans, True on days where the
              front contract changed (used to charge roll costs).
    """
    df = bars[["date", "symbol", "instrument_id", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    parts = df["symbol"].map(split_symbol)
    df["product"] = parts.map(lambda x: x[0])
    df["rank"] = parts.map(lambda x: x[1])

    # close of every real contract on every day, whatever its rank
    px = df.drop_duplicates(["date", "instrument_id"]).set_index(["instrument_id", "date"])["close"]

    out, rolls = {}, {}
    for prod, g in df[df["rank"] == 0].groupby("product"):
        g = g.sort_values("date")
        dates = g["date"].to_numpy()
        ids = g["instrument_id"].to_numpy()
        close = g["close"].to_numpy(dtype=float)
        r = np.full(len(g), np.nan)
        is_roll = np.zeros(len(g), dtype=bool)
        for k in range(1, len(g)):
            prev_date = dates[k - 1]
            if ids[k] != ids[k - 1]:
                is_roll[k] = True
            prev = px.get((ids[k], prev_date), np.nan)
            if np.isfinite(prev) and prev > 0:
                r[k] = close[k] / prev - 1.0
        out[prod] = pd.Series(r, index=pd.DatetimeIndex(dates))
        rolls[prod] = pd.Series(is_roll, index=pd.DatetimeIndex(dates))
    returns = pd.DataFrame(out).sort_index()
    roll_flags = pd.DataFrame(rolls).reindex(returns.index).fillna(False).astype(bool)
    return returns, roll_flags
