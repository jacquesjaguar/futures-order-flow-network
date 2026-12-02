"""Signals -> positions -> daily profit and loss, after transaction and roll costs.

Conventions
-----------
* A weight decided at the close of day t earns the return of day t+1.
* Each market is sized to the same ex-ante risk: weight = signal * target_vol / vol_t,
  with the signal clipped to [-1, 1]. The portfolio is the average over markets.
* Costs, in fractions of notional:
    - trading: cost[i] * |w_t - w_{t-1}|;
    - rolling: on a day where the front contract changes, the position is
      closed in the old contract and opened in the new one: 2 * cost[i] * |w_{t-1}|.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import TRADING_DAYS, ewma_vol


def risk_weights(signal: pd.DataFrame, returns: pd.DataFrame, target_vol: float = 0.15,
                 span: int = 60, max_leverage: float = 10.0) -> pd.DataFrame:
    """Volatility-targeted weights (dates x assets), decided at the close of each day."""
    vol_annual = ewma_vol(returns, span) * np.sqrt(TRADING_DAYS)
    w = signal.clip(-1.0, 1.0) * target_vol / vol_annual
    return w.clip(-max_leverage, max_leverage).fillna(0.0)


def backtest(weights: pd.DataFrame, returns: pd.DataFrame, rolls: pd.DataFrame | None = None,
             cost: pd.Series | float = 0.0) -> pd.DataFrame:
    """Daily portfolio returns: columns gross, trading_cost, roll_cost, net, turnover."""
    w = weights.reindex(returns.index).fillna(0.0)
    r_next = returns.shift(-1).fillna(0.0)          # return earned by the weight of day t
    n = w.shape[1]
    if np.isscalar(cost):
        cost = pd.Series(float(cost), index=w.columns)
    cost = cost.reindex(w.columns).fillna(0.0)

    gross = (w * r_next).sum(axis=1) / n
    dw = w.diff().abs()
    dw.iloc[0] = w.iloc[0].abs()
    trading = (dw * cost).sum(axis=1) / n

    if rolls is None:
        roll_cost = pd.Series(0.0, index=w.index)
    else:
        # roll happens on day t+1 (when the front changes) for the weight held from t
        roll_next = rolls.reindex(w.index).shift(-1).fillna(False).astype(float)
        roll_cost = (2.0 * w.abs() * roll_next * cost).sum(axis=1) / n

    out = pd.DataFrame({
        "gross": gross,
        "trading_cost": trading,
        "roll_cost": roll_cost,
    })
    out["net"] = out["gross"] - out["trading_cost"] - out["roll_cost"]
    out["turnover"] = dw.sum(axis=1) / n
    # the last day has no next-day return
    return out.iloc[:-1]
