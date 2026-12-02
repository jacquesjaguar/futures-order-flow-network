"""The three strategies compared in the study, built only from past data.

1. TSMOM 12m  : sign of the past 12-month return of each market (Moskowitz, Ooi & Pedersen, 2012).
2. Individual : linear combination of each market's own trend features (1d ... 12m).
3. Network    : linear combination of the neighbours' trend features, read through
                a graph re-learned every month on the past `lookback` days.
   (+ Combined: own and neighbours' features together.)

The linear coefficients are fitted once, on the calibration period (<= train_end),
and then frozen; the graph keeps being updated with past data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import momentum_features, next_day_target
from .graph import correlation_graph, normalised_adjacency, window_graph


def tsmom_signal(feats: dict[int, pd.DataFrame]) -> pd.DataFrame:
    return np.sign(feats[252])


def rebalance_dates(index: pd.DatetimeIndex, lookback: int, freq: str = "ME") -> list:
    """Last trading day of each month, once `lookback` days of history exist."""
    s = pd.Series(index, index=index)
    ends = s.groupby(index.to_period(freq[0])).max().tolist()
    first_ok = index[lookback] if len(index) > lookback else index[-1]
    return [d for d in ends if d >= first_ok]


def network_features_panel(feats: dict[int, pd.DataFrame], returns: pd.DataFrame,
                           lookback: int = 252, method: str = "learned",
                           alpha: float = 1.0, beta: float = 0.5, threshold: float = 0.3):
    """Neighbours' features for every day, and the sequence of graphs.

    The graph estimated at month-end d (data <= d) is used for days strictly after d,
    up to and including the next month-end.
    """
    index = returns.index
    dates = rebalance_dates(index, lookback)
    graphs, out = {}, {h: pd.DataFrame(np.nan, index=index, columns=returns.columns) for h in feats}
    for k, d in enumerate(dates):
        if method == "learned":
            W = window_graph(feats, d, lookback, alpha=alpha, beta=beta)
        elif method == "corr":
            W = correlation_graph(returns, d, lookback, threshold=threshold)
        else:
            raise ValueError(method)
        graphs[d] = W
        A = normalised_adjacency(W).to_numpy()
        nxt = dates[k + 1] if k + 1 < len(dates) else index[-1]
        period = index[(index > d) & (index <= nxt)]
        for h, f in feats.items():
            U = f.loc[period].fillna(0.0).to_numpy()
            out[h].loc[period] = U @ A.T
    return out, graphs


def _long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat({k: v.stack(future_stack=True) for k, v in frames.items()}, axis=1)


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    Xc = np.column_stack([np.ones(len(X)), X])
    P = lam * np.eye(Xc.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(Xc.T @ Xc + P, Xc.T @ y)


def linear_signal(features: dict[str, pd.DataFrame], returns: pd.DataFrame,
                  train_end, lam: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Pooled ridge regression of the next-day vol-scaled return on the given features.

    Fitted on dates <= train_end only (the target of train_end uses day train_end+1,
    so the last calibration day is dropped to avoid touching the test period).
    Returns the signal (dates x assets), scaled to unit in-sample std, and the coefficients.
    """
    target = next_day_target(returns)
    panel = _long(features)
    y_all = target.stack(future_stack=True).reindex(panel.index)
    dates = panel.index.get_level_values(0)
    cutoff = returns.index[returns.index <= pd.Timestamp(train_end)][-2]
    train = (dates <= cutoff) & panel.notna().all(axis=1).to_numpy() & y_all.notna().to_numpy()
    coef = ridge_fit(panel[train].to_numpy(), y_all[train].to_numpy(), lam)
    pred = coef[0] + panel.fillna(0.0).to_numpy() @ coef[1:]
    pred = pd.Series(pred, index=panel.index)
    scale = pred[train].std()
    sig = (pred / scale).unstack().reindex(index=returns.index, columns=returns.columns)
    return sig, coef


def build_signals(returns: pd.DataFrame, train_end="2022-12-31", lookback: int = 252,
                  method: str = "learned", **graph_kw) -> dict:
    feats = momentum_features(returns)
    net, graphs = network_features_panel(feats, returns, lookback=lookback, method=method, **graph_kw)
    own = {f"own_{h}": f for h, f in feats.items()}
    nbr = {f"net_{h}": f for h, f in net.items()}
    sig_ind, _ = linear_signal(own, returns, train_end)
    sig_net, _ = linear_signal(nbr, returns, train_end)
    sig_comb, _ = linear_signal({**own, **nbr}, returns, train_end)
    return {
        "tsmom_12m": tsmom_signal(feats),
        "individual": sig_ind,
        "network": sig_net,
        "combined": sig_comb,
        "graphs": graphs,
    }
