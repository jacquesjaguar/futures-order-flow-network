import numpy as np
import pandas as pd

from lob import (
    quoted_spread_bps, microprice, depth_imbalance, order_flow_imbalance,
    effective_spread_bps, ofi_price_impact, liquidity_summary,
)


def book_from(rows):
    idx = pd.date_range("2026-01-05 09:30", periods=len(rows), freq="1s")
    return pd.DataFrame(rows, index=idx, columns=["bid_px", "bid_sz", "ask_px", "ask_sz"])


def test_spread_in_bps():
    b = book_from([(99.0, 10, 101.0, 10)])
    assert np.isclose(quoted_spread_bps(b).iloc[0], 200.0)


def test_microprice_leans_to_thin_side():
    b = book_from([(99.0, 90, 101.0, 10)])   # heavy bid, thin ask
    assert microprice(b).iloc[0] > 100.0
    assert depth_imbalance(b).iloc[0] > 0


def test_ofi_signs():
    # bid size grows at same price -> positive OFI; ask size grows -> negative OFI
    b = book_from([(99, 10, 101, 10), (99, 15, 101, 10), (99, 15, 101, 20)])
    e = order_flow_imbalance(b)
    assert e.iloc[0] == 5 and e.iloc[1] == -10


def test_effective_spread_buy_at_ask():
    b = book_from([(99.0, 10, 101.0, 10)])
    t = pd.DataFrame({"price": [101.0], "size": [1], "side": [1]}, index=b.index)
    assert np.isclose(effective_spread_bps(t, b).iloc[0], 200.0)


def test_ofi_impact_recovers_positive_beta():
    """Simulated book where the mid moves with OFI: the regression must find beta > 0."""
    rng = np.random.default_rng(0)
    n, mid, rows = 3000, 100.0, []
    for _ in range(n):
        qb, qa = rng.integers(1, 50, 2)
        mid += 0.0005 * (qb - qa) + rng.normal(0, 0.002)
        rows.append((mid - 0.01, qb, mid + 0.01, qa))
    res = ofi_price_impact(book_from(rows), freq="10s")
    assert res["beta"] > 0 and res["n"] > 100


def test_summary_has_expected_fields():
    b = book_from([(99, 10, 101, 10), (99.5, 5, 100.5, 7)])
    s = liquidity_summary(b)
    assert {"median_spread_bps", "median_top_depth", "n_updates"} <= set(s.index)
