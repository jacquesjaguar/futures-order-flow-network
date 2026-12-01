"""Liquidity and order-flow metrics from top-of-book data.

Input: a DataFrame indexed by timestamp with columns
    bid_px, bid_sz, ask_px, ask_sz            (best quotes)
and, for trade-based metrics, a trades DataFrame with
    price, size, side   (side = +1 buyer-initiated, -1 seller-initiated).

The same functions are applied to every venue / asset class so that
results are directly comparable (spreads in basis points of the mid).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mid_price(book: pd.DataFrame) -> pd.Series:
    return (book["bid_px"] + book["ask_px"]) / 2


def quoted_spread_bps(book: pd.DataFrame) -> pd.Series:
    return (book["ask_px"] - book["bid_px"]) / mid_price(book) * 1e4


def microprice(book: pd.DataFrame) -> pd.Series:
    """Size-weighted mid: leans towards the side with less liquidity."""
    w = book["bid_sz"] / (book["bid_sz"] + book["ask_sz"])
    return w * book["ask_px"] + (1 - w) * book["bid_px"]


def depth_imbalance(book: pd.DataFrame) -> pd.Series:
    """(bid size - ask size) / (bid size + ask size), in [-1, 1]."""
    return (book["bid_sz"] - book["ask_sz"]) / (book["bid_sz"] + book["ask_sz"])


def order_flow_imbalance(book: pd.DataFrame) -> pd.Series:
    """Best-level order-flow imbalance of Cont, Kukanov & Stoikov (2014).

    e_n = 1{Pb_n >= Pb_{n-1}} qb_n - 1{Pb_n <= Pb_{n-1}} qb_{n-1}
        - 1{Pa_n <= Pa_{n-1}} qa_n + 1{Pa_n >= Pa_{n-1}} qa_{n-1}
    """
    pb, qb, pa, qa = (book[c] for c in ("bid_px", "bid_sz", "ask_px", "ask_sz"))
    pb0, qb0, pa0, qa0 = pb.shift(), qb.shift(), pa.shift(), qa.shift()
    e = (
        (pb >= pb0) * qb - (pb <= pb0) * qb0
        - (pa <= pa0) * qa + (pa >= pa0) * qa0
    )
    return e.iloc[1:]


def effective_spread_bps(trades: pd.DataFrame, book: pd.DataFrame) -> pd.Series:
    """2 * side * (trade price - prevailing mid) / mid, in bps."""
    mid = mid_price(book).reindex(trades.index, method="ffill")
    return 2 * trades["side"] * (trades["price"] - mid) / mid * 1e4


def ofi_price_impact(book: pd.DataFrame, freq: str = "10s") -> dict:
    """Regress mid-price changes on aggregated OFI over intervals of length `freq`.

    Returns slope (price impact per unit of OFI), R^2 and number of intervals.
    """
    ofi = order_flow_imbalance(book).resample(freq).sum()
    dmid = mid_price(book).resample(freq).last().diff()
    df = pd.concat([ofi.rename("ofi"), dmid.rename("dmid")], axis=1).dropna()
    x, y = df["ofi"].to_numpy(), df["dmid"].to_numpy()
    if len(df) < 3 or np.var(x) == 0:
        return {"beta": np.nan, "r2": np.nan, "n": len(df)}
    beta, alpha = np.polyfit(x, y, 1)
    resid = y - (alpha + beta * x)
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
    return {"beta": float(beta), "r2": float(r2), "n": len(df)}


def liquidity_summary(book: pd.DataFrame) -> pd.Series:
    """One row per venue/asset: comparable liquidity statistics."""
    qs = quoted_spread_bps(book)
    return pd.Series({
        "median_spread_bps": qs.median(),
        "mean_spread_bps": qs.mean(),
        "median_top_depth": (book["bid_sz"] + book["ask_sz"]).median(),
        "mean_abs_imbalance": depth_imbalance(book).abs().mean(),
        "n_updates": len(book),
    })
