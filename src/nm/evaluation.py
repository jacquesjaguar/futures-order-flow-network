"""Performance measures and the tests used to compare two strategies."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import TRADING_DAYS


def sharpe(r: pd.Series) -> float:
    """Annualised Sharpe ratio of daily returns (no risk-free rate: futures are excess returns)."""
    r = pd.Series(r).dropna()
    s = r.std()
    return float(np.sqrt(TRADING_DAYS) * r.mean() / s) if s > 0 else np.nan


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough fall of the cumulative (additive) return."""
    c = pd.Series(r).fillna(0.0).cumsum()
    return float((c - c.cummax()).min())


def summary(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    return {
        "ann_return": float(r.mean() * TRADING_DAYS),
        "ann_vol": float(r.std() * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "days": int(len(r)),
    }


def newey_west_cov(Y: np.ndarray, lags: int | None = None) -> np.ndarray:
    """HAC (Bartlett kernel) long-run covariance of the rows of Y (T x k), Y demeaned."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    T = Y.shape[0]
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    S = Y.T @ Y / T
    for l in range(1, lags + 1):
        G = Y[l:].T @ Y[:-l] / T
        S += (1.0 - l / (lags + 1.0)) * (G + G.T)
    return S


def sharpe_diff_test(r1: pd.Series, r2: pd.Series, lags: int | None = None) -> dict:
    """Test of H0: Sharpe(r1) = Sharpe(r2), HAC delta method (Ledoit & Wolf, 2008, sec. 3.1).

    Returns the annualised difference, its standard error and a two-sided p-value.
    """
    from scipy.stats import norm

    df = pd.concat([pd.Series(r1), pd.Series(r2)], axis=1).dropna()
    x, y = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    T = len(x)
    m1, m2, g1, g2 = x.mean(), y.mean(), (x ** 2).mean(), (y ** 2).mean()
    v1, v2 = g1 - m1 ** 2, g2 - m2 ** 2
    diff = m1 / np.sqrt(v1) - m2 / np.sqrt(v2)
    grad = np.array([g1 / v1 ** 1.5, -g2 / v2 ** 1.5, -m1 / (2 * v1 ** 1.5), m2 / (2 * v2 ** 1.5)])
    Y = np.column_stack([x - m1, y - m2, x ** 2 - g1, y ** 2 - g2])
    Psi = newey_west_cov(Y, lags)
    se = float(np.sqrt(grad @ Psi @ grad / T))
    z = diff / se if se > 0 else np.nan
    a = np.sqrt(TRADING_DAYS)
    return {"diff": float(a * diff), "se": float(a * se), "z": float(z),
            "p_value": float(2 * (1 - norm.cdf(abs(z))))}


def block_bootstrap_sharpe_diff(r1: pd.Series, r2: pd.Series, block: int = 21,
                                n_boot: int = 2000, seed: int = 0) -> dict:
    """Circular block bootstrap of Sharpe(r1) - Sharpe(r2), keeping the two series paired.

    Returns the observed difference, a 95% interval and the share of resamples <= 0.
    """
    df = pd.concat([pd.Series(r1), pd.Series(r2)], axis=1).dropna().to_numpy()
    T = len(df)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, T, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        s = df[idx]
        diffs[b] = sharpe(pd.Series(s[:, 0])) - sharpe(pd.Series(s[:, 1]))
    obs = sharpe(pd.Series(df[:, 0])) - sharpe(pd.Series(df[:, 1]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(obs), "ci95": (float(lo), float(hi)),
            "share_le_0": float((diffs <= 0).mean())}


def alpha_regression(r: pd.Series, base: pd.Series, lags: int | None = None) -> dict:
    """r_t = a + b * base_t + e_t with HAC t-statistics. Annualised alpha.

    A positive, significant alpha means the strategy adds something that the
    baseline (e.g. single-market trend) does not already deliver.
    """
    df = pd.concat([pd.Series(r), pd.Series(base)], axis=1).dropna()
    y = df.iloc[:, 0].to_numpy()
    X = np.column_stack([np.ones(len(df)), df.iloc[:, 1].to_numpy()])
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ X.T @ y
    e = y - X @ coef
    T = len(y)
    S = newey_west_cov(X * e[:, None], lags)
    V = T * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    return {"alpha_ann": float(coef[0] * TRADING_DAYS), "t_alpha": float(coef[0] / se[0]),
            "beta": float(coef[1]), "t_beta": float(coef[1] / se[1])}
