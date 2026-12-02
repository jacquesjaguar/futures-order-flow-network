import numpy as np
import pandas as pd
import pytest

from nm.data import roll_adjusted_returns
from nm.features import momentum_features
from nm.graph import learn_graph, pairwise_sq_dist, top_edges, jaccard, normalised_adjacency
from nm.backtest import backtest
from nm.evaluation import sharpe_diff_test, alpha_regression, sharpe
from nm.pipeline import build_signals


def test_roll_return_has_no_jump():
    # front contract A (id 1) at 100, 101; next contract B (id 2) at 110, 111, 112.
    # Roll on day 3: B becomes front. True return on day 3 = 112/111 - 1, not 112/101 - 1.
    d = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    bars = pd.DataFrame({
        "date": list(d) + list(d),
        "symbol": ["XX.v.0"] * 3 + ["XX.v.1"] * 3,
        "instrument_id": [1, 1, 2, 2, 2, 3],
        "close": [100.0, 101.0, 112.0, 110.0, 111.0, 120.0],
    })
    r, rolls = roll_adjusted_returns(bars)
    assert r.loc[d[1], "XX"] == pytest.approx(0.01)
    assert r.loc[d[2], "XX"] == pytest.approx(112 / 111 - 1)
    assert bool(rolls.loc[d[2], "XX"]) and not bool(rolls.loc[d[1], "XX"])


def test_features_use_only_the_past():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=400)
    r = pd.DataFrame(rng.normal(0, 0.01, (400, 3)), index=idx, columns=list("ABC"))
    f1 = momentum_features(r)
    r2 = r.copy()
    r2.iloc[300:] = 0.05                                   # change the future only
    f2 = momentum_features(r2)
    for h in f1:
        pd.testing.assert_frame_equal(f1[h].iloc[:300], f2[h].iloc[:300])


def test_learned_graph_finds_clusters():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 50), rng.normal(0, 1, 50)
    X = np.vstack([a + 0.1 * rng.normal(0, 1, 50) for _ in range(4)] +
                  [b + 0.1 * rng.normal(0, 1, 50) for _ in range(4)])
    W = learn_graph(pairwise_sq_dist(X), alpha=1.0, beta=0.5)
    assert np.allclose(W, W.T) and (W >= 0).all() and np.allclose(np.diag(W), 0)
    assert (W.sum(1) > 0).all()                            # every node keeps an edge
    within = W[:4, :4].sum() + W[4:, 4:].sum()
    between = W[:4, 4:].sum() * 2
    assert within > 5 * between


def test_normalised_adjacency_and_jaccard():
    W = pd.DataFrame([[0, 2, 0], [2, 0, 1], [0, 1, 0]], index=list("abc"), columns=list("abc"), dtype=float)
    A = normalised_adjacency(W)
    assert A.loc["a", "b"] == pytest.approx(2 / np.sqrt(2 * 3))
    assert top_edges(W, 1) == {("a", "b")}
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)


def test_backtest_costs():
    idx = pd.bdate_range("2024-01-01", periods=4)
    r = pd.DataFrame({"X": [0.0, 0.01, 0.01, 0.01]}, index=idx)
    w = pd.DataFrame({"X": [1.0, 1.0, 1.0, 1.0]}, index=idx)
    rolls = pd.DataFrame({"X": [False, False, True, False]}, index=idx)
    out = backtest(w, r, rolls, cost=0.001)
    assert out["gross"].tolist() == pytest.approx([0.01, 0.01, 0.01])
    assert out["trading_cost"].tolist() == pytest.approx([0.001, 0.0, 0.0])   # only the initial trade
    assert out["roll_cost"].tolist() == pytest.approx([0.0, 0.002, 0.0])     # roll before day 3


def test_sharpe_tests_sanity():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(0.001, 0.01, 2000))
    t = sharpe_diff_test(x, x)
    assert t["diff"] == pytest.approx(0.0, abs=1e-12)
    y = x + pd.Series(rng.normal(0, 0.001, 2000))
    a = alpha_regression(y, x)
    assert a["beta"] == pytest.approx(1.0, abs=0.05)
    assert abs(a["t_alpha"]) < 4


def test_pipeline_runs_on_synthetic_data():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2018-01-01", "2024-06-30")
    common = rng.normal(0, 0.008, len(idx))
    r = pd.DataFrame({c: 0.6 * common + rng.normal(0, 0.008, len(idx)) for c in "ABCDEF"}, index=idx)
    out = build_signals(r, train_end="2021-12-31", lookback=252)
    for k in ("tsmom_12m", "individual", "network", "combined"):
        assert out[k].shape == r.shape
    assert len(out["graphs"]) > 30
    assert np.isfinite(sharpe(backtest(out["network"].fillna(0), r)["net"]))
