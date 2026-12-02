"""Learning a graph between markets, and reading momentum through it.

Main graph: the smooth-signal graph learning of Kalofolias (2016), used by
Pu, Roberts, Dong & Zohren (2023) for network momentum. Each market is described
by its momentum features over a past window; two markets get a strong edge when
these features are close. The weights W solve

    min_W  sum_ij W_ij Z_ij  -  alpha * sum_i log(deg_i)  +  beta * ||W||^2
    s.t.   W symmetric, W_ij >= 0, W_ii = 0,

where Z_ij is the squared distance between the features of i and j. The log term
keeps every market connected; beta controls how many edges survive.

Baseline graph: absolute correlations of daily returns, thresholded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------- helpers on the upper triangle ----------

def _triu_index(n: int):
    return np.triu_indices(n, k=1)


def _degree_operator(n: int) -> np.ndarray:
    """S such that S @ w gives the degree of each node, w = upper-triangle weights."""
    iu, ju = _triu_index(n)
    m = len(iu)
    S = np.zeros((n, m))
    S[iu, np.arange(m)] = 1.0
    S[ju, np.arange(m)] = 1.0
    return S


def to_matrix(w: np.ndarray, n: int) -> np.ndarray:
    W = np.zeros((n, n))
    iu, ju = _triu_index(n)
    W[iu, ju] = w
    return W + W.T


# ---------- graph learning ----------

def pairwise_sq_dist(X: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between the rows of X (nodes x features)."""
    sq = (X ** 2).sum(axis=1)
    D = sq[:, None] + sq[None, :] - 2.0 * X @ X.T
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def learn_graph(Z: np.ndarray, alpha: float = 1.0, beta: float = 0.5,
                max_iter: int = 2000, tol: float = 1e-6) -> np.ndarray:
    """Kalofolias (2016) log-degree graph learning, primal-dual algorithm.

    Z : (n, n) symmetric matrix of squared distances. Returns W (n, n).
    Objective on the upper-triangle vector w:
        2 z'w - alpha * sum(log(S w)) + beta * ||w||^2,  w >= 0.
    """
    n = Z.shape[0]
    iu, ju = _triu_index(n)
    z = Z[iu, ju].astype(float)
    z = z / (z.mean() + 1e-12)                 # scale-free: alpha, beta keep their meaning
    S = _degree_operator(n)
    norm_S = np.sqrt(2.0 * (n - 1))
    mu = 2.0 * beta + norm_S
    gamma = 0.9 / mu

    w = np.zeros_like(z)
    v = S @ w
    for _ in range(max_iter):
        y = w - gamma * (2.0 * beta * w + S.T @ v)
        yb = v + gamma * (S @ w)
        p = np.maximum(0.0, y - 2.0 * gamma * z)                    # prox of 2 z'w + indicator(w>=0)
        pb = (yb - np.sqrt(yb ** 2 + 4.0 * alpha * gamma)) / 2.0    # prox of the conjugate of -alpha*log
        q = p - gamma * (2.0 * beta * p + S.T @ pb)
        qb = pb + gamma * (S @ p)
        w_new = w - y + q
        v = v - yb + qb
        if np.linalg.norm(w_new - w) <= tol * max(1.0, np.linalg.norm(w)):
            w = w_new
            break
        w = w_new
    return to_matrix(np.maximum(w, 0.0), n)


def window_graph(feats: dict[int, pd.DataFrame], end, lookback: int,
                 alpha: float = 1.0, beta: float = 0.5) -> pd.DataFrame:
    """Graph learned from the momentum features of the `lookback` days ending at `end`.

    Each market is described by the vector of all its features over the window
    (lookback x horizons), standardised; only dates <= end are used.
    """
    blocks = []
    for f in feats.values():
        win = f.loc[:end].iloc[-lookback:]
        blocks.append(win.T.to_numpy())          # assets x days
    X = np.concatenate(blocks, axis=1)
    X = np.nan_to_num(X)
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    assets = next(iter(feats.values())).columns
    W = learn_graph(pairwise_sq_dist(X), alpha=alpha, beta=beta)
    return pd.DataFrame(W, index=assets, columns=assets)


def correlation_graph(returns: pd.DataFrame, end, lookback: int,
                      threshold: float = 0.3) -> pd.DataFrame:
    """Baseline: |correlation| of daily returns over the window, below threshold set to 0."""
    win = returns.loc[:end].iloc[-lookback:]
    C = win.corr().abs().fillna(0.0)
    np.fill_diagonal(C.values, 0.0)
    return C.where(C >= threshold, 0.0)


# ---------- using the graph ----------

def normalised_adjacency(W: pd.DataFrame) -> pd.DataFrame:
    """D^-1/2 W D^-1/2 (isolated nodes get zero rows)."""
    d = W.sum(axis=1).to_numpy()
    inv = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    A = inv[:, None] * W.to_numpy() * inv[None, :]
    return pd.DataFrame(A, index=W.index, columns=W.columns)


def network_features(A: pd.DataFrame, U: pd.DataFrame) -> pd.DataFrame:
    """Neighbours' momentum: (A @ U)_i,h = sum_j A_ij * U_j,h. U is assets x horizons."""
    U = U.reindex(A.columns).fillna(0.0)
    return pd.DataFrame(A.to_numpy() @ U.to_numpy(), index=A.index, columns=U.columns)


# ---------- stability ----------

def top_edges(W: pd.DataFrame, k: int) -> set[tuple[str, str]]:
    """The k strongest undirected edges."""
    names = list(W.index)
    iu, ju = _triu_index(len(names))
    vals = W.to_numpy()[iu, ju]
    order = np.argsort(-vals)[:k]
    return {(names[iu[o]], names[ju[o]]) for o in order if vals[o] > 0}


def jaccard(a: set, b: set) -> float:
    """|a & b| / |a | b| (1 = same edges, 0 = no edge in common)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
