import numpy as np
import pandas as pd
import pytest

from assetalchemy.core import performance as perf
from assetalchemy.core import risk as rsk

DATES = pd.bdate_range("2023-01-02", periods=120)


def _series(values) -> pd.Series:
    return pd.Series(values, index=DATES[: len(values)], dtype=float)


def _stats(returns: pd.Series, rf=None, min_obs=20, conf=0.95):
    index = perf.index_from_returns(returns)
    w = perf.resolve_window(index.index, returns.index[0], returns.index[0], returns.index[-1])
    return perf.window_stats(index, returns, w, periods_per_year=252, rf=rf, min_obs=min_obs, var_confidence=conf)


def test_volatility_is_annualized_sample_std():
    r = _series(np.tile([0.01, -0.005, 0.002, -0.001], 30))
    s = _stats(r)
    assert s["volatility"] == pytest.approx(np.std(r.to_numpy(), ddof=1) * np.sqrt(252))


def test_sharpe_and_sortino_hand_computed():
    r = _series(np.tile([0.01, -0.005], 60))
    y = 0.02
    rf_p = (1 + y) ** (1 / 252) - 1
    s = _stats(r, rf=pd.Series(rf_p, index=r.index))
    ex = r.to_numpy() - rf_p
    assert s["sharpe"] == pytest.approx(ex.mean() * 252 / (ex.std(ddof=1) * np.sqrt(252)))
    downside = np.sqrt(np.mean(np.minimum(ex, 0) ** 2)) * np.sqrt(252)
    assert s["sortino"] == pytest.approx(ex.mean() * 252 / downside)


def test_undefined_ratios_are_none_not_zero():
    flat = _series([0.001] * 60)
    s = _stats(flat, rf=pd.Series(0.0, index=flat.index))
    assert s["volatility"] == pytest.approx(0.0, abs=1e-12)
    assert s["sharpe"] is None and s["sortino"] is None and s["calmar"] is None
    short = _stats(_series([0.01, -0.01, 0.02]))
    assert short["volatility"] is None and short["var"] is None
    no_rf = _stats(_series(np.tile([0.01, -0.005], 30)))
    assert no_rf["sharpe"] is None


def test_max_drawdown_and_episodes():
    index = pd.Series([1.0, 1.2, 0.9, 1.0, 1.3, 1.04], index=DATES[:6])
    mdd, peak, trough = perf.max_drawdown(index)
    assert mdd == pytest.approx(0.9 / 1.2 - 1)
    assert peak == DATES[1] and trough == DATES[2]
    ep = rsk.drawdown_episodes(index)
    assert ep.iloc[0]["depth"] == pytest.approx(-0.25) and ep.iloc[0]["recovered"]
    assert ep.iloc[0]["recovery"] == DATES[4]
    assert ep.iloc[1]["depth"] == pytest.approx(1.04 / 1.3 - 1) and not ep.iloc[1]["recovered"]
    assert rsk.drawdown_series(index).min() == pytest.approx(-0.25)


def test_calmar_uses_annualized_return_over_drawdown():
    r = pd.Series(np.tile([0.004, -0.003, 0.002], 100), index=pd.bdate_range("2020-01-01", periods=300))
    r.iloc[50:60] = -0.01
    index = perf.index_from_returns(r)
    w = perf.resolve_window(index.index, r.index[0], "2020-01-01", r.index[-1], nominal_years=None)
    s = perf.window_stats(index, r, w, periods_per_year=252, rf=None, min_obs=20)
    assert s["annualized_return"] is not None
    assert s["calmar"] == pytest.approx(s["annualized_return"] / abs(s["max_drawdown"]))


def test_historical_var_and_cvar():
    values = np.linspace(-0.05, 0.049, 100)
    r = pd.Series(np.random.default_rng(1).permutation(values), index=DATES[:100])
    s = _stats(r)
    q = np.quantile(values, 0.05)
    assert s["var"] == pytest.approx(-q)
    assert s["cvar"] == pytest.approx(-values[values <= q].mean())
    assert _stats(r, conf=0.99)["var"] is None  # needs >= 500 observations


def test_correlation_covariance_and_diversification():
    a = np.tile([1, -1, 1, -1], 25) * 0.01
    b = np.tile([1, 1, -1, -1], 25) * 0.01
    rets = pd.DataFrame({"A": a, "B": b, "A2": 2 * a}, index=DATES[:100])
    corr, cov = rsk.dependence(rets, 20, 252)
    assert corr.at["A", "B"] == pytest.approx(0.0, abs=1e-12)
    assert corr.at["A", "A2"] == pytest.approx(1.0)
    assert cov.at["A", "A"] == pytest.approx(np.var(a, ddof=1) * 252)
    d = rsk.risk_decomposition(pd.Series({"A": 0.5, "B": 0.5}), rets, 252, 20)
    assert d["diversification_ratio"] == pytest.approx(np.sqrt(2))
    assert d["contributions"]["risk_contribution"].sum() == pytest.approx(d["portfolio_volatility"])
    assert d["contributions"]["risk_share"].sum() == pytest.approx(1.0)
    same = rsk.risk_decomposition(pd.Series({"A": 0.3, "A2": 0.7}), rets, 252, 20)
    assert same["diversification_ratio"] == pytest.approx(1.0)


def test_risk_decomposition_handles_insufficient_data():
    rets = pd.DataFrame({"A": [0.01, -0.01] * 5}, index=DATES[:10])
    d = rsk.risk_decomposition(pd.Series({"A": 1.0}), rets, 252, 20)
    assert d["diversification_ratio"] is None and "observations" in d["reason"]
    zero = rsk.risk_decomposition(pd.Series({"A": 1.0}), pd.DataFrame({"A": [0.0] * 40}, index=DATES[:40]), 252, 20)
    assert zero["diversification_ratio"] is None


def test_concentration_metrics():
    c = rsk.concentration(pd.Series({"A": 0.5, "B": 0.3, "C": 0.2}))
    assert c["hhi"] == pytest.approx(0.38)
    assert c["effective_n"] == pytest.approx(1 / 0.38)
    assert c["top1"] == pytest.approx(0.5) and c["top3"] == pytest.approx(1.0)
    assert rsk.concentration(pd.Series(dtype=float))["hhi"] is None


def test_distribution_stats():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 2000))
    d = perf.distribution_stats(r)
    assert abs(d["skew"]) < 0.2 and abs(d["kurtosis"]) < 0.3
    assert perf.distribution_stats(r.head(3))["skew"] is None
