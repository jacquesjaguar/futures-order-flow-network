"""Trend (momentum) features, all computed from data available at the close of day t."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 21, 63, 126, 252)   # about 1 day, 1, 3, 6 and 12 months
TRADING_DAYS = 252


def ewma_vol(returns: pd.DataFrame, span: int = 60) -> pd.DataFrame:
    """Daily volatility estimate at the close of t (uses returns up to and including t)."""
    return returns.ewm(span=span, min_periods=span).std()


def momentum_features(returns: pd.DataFrame, horizons=HORIZONS, span: int = 60,
                      clip: float = 5.0) -> dict[int, pd.DataFrame]:
    """Volatility-normalised past returns: r(t-h, t] / (sigma_t * sqrt(h)).

    One DataFrame (dates x assets) per horizon. Values are clipped to [-clip, clip]
    so a single extreme day cannot dominate a graph or a regression.
    """
    vol = ewma_vol(returns, span)
    logp = np.log1p(returns.fillna(0.0)).cumsum()
    feats = {}
    for h in horizons:
        past = logp - logp.shift(h)
        f = past / (vol * np.sqrt(h))
        feats[h] = f.clip(-clip, clip)
    return feats


def stack_features(feats: dict[int, pd.DataFrame], t) -> pd.DataFrame:
    """Assets x horizons matrix of the features observed at date t."""
    return pd.DataFrame({h: f.loc[t] for h, f in feats.items()})


def next_day_target(returns: pd.DataFrame, span: int = 60) -> pd.DataFrame:
    """Return of t+1 divided by the volatility known at t (the regression target)."""
    vol = ewma_vol(returns, span)
    return returns.shift(-1) / vol
