import numpy as np
import pandas as pd
import pytest
from conftest import ISIN_A, ISIN_B, business_prices, px, rf_table, run, tx

from assetalchemy.core import performance as perf
from assetalchemy.core.models import PORTFOLIO_ID


def test_twr_hand_computed_with_start_of_day_inflows_end_of_day_outflows():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 110, "2024-01-17": 99, "2024-01-18": 108.9}})
    trades = tx(
        ("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0),
        ("X", ISIN_A, "2024-01-17", "Buy", 10, 99, 990, 0),
        ("X", ISIN_A, "2024-01-18", "Sell", 5, 108.9, 544.5, 0),
    )
    a = run(trades, prices)
    r = a.frame["return"].tolist()
    assert r[0] == pytest.approx(0.0)
    assert r[1] == pytest.approx(0.10)
    assert r[2] == pytest.approx(1980 / (1100 + 990) - 1)
    assert r[3] == pytest.approx((1633.5 + 544.5) / 1980 - 1)
    expected = 1.0 * 1.1 * (1980 / 2090) * 1.1 - 1
    assert a.summary("2024-01-01", "2024-01-31")["twr"] == pytest.approx(expected)


def test_fees_reduce_twr():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 100}})
    a = run(tx(("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 10)), prices)
    assert a.frame["return"].iloc[0] == pytest.approx(1000 / 1010 - 1)


def test_xirr_known_values():
    one = perf.xirr(pd.to_datetime(["2020-01-01", "2021-01-01"]), [-1000, 1100])
    assert one.rate == pytest.approx(1.1 ** (365 / 366) - 1, abs=1e-10)
    excel = perf.xirr(pd.to_datetime(["2008-01-01", "2008-03-01", "2008-10-30", "2009-02-15", "2009-04-01"]), [-10000, 2750, 4250, 3250, 2750])
    assert excel.rate == pytest.approx(0.373362535, abs=1e-8)
    assert excel.status == "ok"


def test_xirr_matches_independent_bisection():
    dates = pd.to_datetime(["2019-03-01", "2019-09-15", "2020-06-30", "2021-12-31", "2022-05-05"])
    flows = np.array([-5000, -2000, 1500, -1000, 8200.0])
    t = (dates - dates[0]).days.to_numpy() / 365.0

    def npv(rate):
        return float(np.sum(flows / (1 + rate) ** t))

    lo, hi = -0.5, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if npv(lo) * npv(mid) > 0 else (lo, mid)
    assert perf.xirr(dates, flows).rate == pytest.approx(lo, abs=1e-9)


def test_xirr_without_solution_is_unavailable():
    assert perf.xirr(pd.to_datetime(["2020-01-01", "2021-01-01"]), [-100, -50]).rate is None
    assert perf.xirr(pd.to_datetime(["2020-01-01"]), [-100]).status == "insufficient"


def test_single_investment_mwr_equals_annualized_twr():
    prices = px({ISIN_A: business_prices(ISIN_A, "2020-01-02", "2022-01-03", 100, 0.0003)})
    a = run(tx(("X", ISIN_A, "2020-01-02", "Buy", 10, 100, 1000, 0)), prices)
    s = a.summary(a.inception, a.as_of)
    days = (a.as_of - a.inception).days
    assert s["mwr"].rate == pytest.approx((1 + s["twr"]) ** (365 / days) - 1, rel=1e-9)


def test_calendar_year_and_partial_periods():
    prices = px({ISIN_A: business_prices(ISIN_A, "2020-03-02", "2022-06-30", 100, 0.0002)})
    a = run(tx(("X", ISIN_A, "2020-03-02", "Buy", 10, 100, 1000, 0)), prices)
    p = a.periods([PORTFOLIO_ID], horizons=(1,), trailing=False).set_index("label")
    idx = a.frame["twr_index"]
    full = idx.loc[pd.Timestamp("2021-12-31")] / idx.loc[pd.Timestamp("2020-12-31")] - 1
    assert p.at["2021", "return"] == pytest.approx(full)
    assert p.at["2021", "status"] == "complete"
    assert p.at["2020", "status"] == "partial (from inception)"
    assert p.at["2022", "status"] == "in progress"
    assert pd.isna(p.at["2022", "annualized_return"])


def test_multiannual_windows_are_unified_and_annualized():
    prices = px({ISIN_A: business_prices(ISIN_A, "2019-01-02", "2024-12-31", 100, 0.00025)})
    a = run(tx(("X", ISIN_A, "2019-01-02", "Buy", 10, 100, 1000, 0)), prices)
    p = a.periods([PORTFOLIO_ID], horizons=(1, 3, 5))
    three = p[(p["window_type"] == "calendar") & (p["period_years"] == 3) & (p["label"] == "2020–2022")].iloc[0]
    assert three["annualized_return"] == pytest.approx((1 + three["return"]) ** (1 / 3) - 1)
    trailing5 = p[(p["window_type"] == "trailing") & (p["period_years"] == 5)].iloc[0]
    assert trailing5["status"] == "complete"
    assert set(p["period_years"]) == {1, 3, 5}


def test_trailing_window_without_history_is_marked():
    prices = px({ISIN_A: business_prices(ISIN_A, "2023-06-01", "2024-12-31")})
    a = run(tx(("X", ISIN_A, "2023-06-01", "Buy", 1, 100, 100, 0)), prices)
    p = a.periods([PORTFOLIO_ID], horizons=(3,), calendar=False)
    row = p.iloc[0]
    assert row["status"] == "insufficient history" and pd.isna(row["annualized_return"])


def test_rolling_returns_on_constant_growth():
    prices = px({ISIN_A: business_prices(ISIN_A, "2018-01-01", "2021-12-31", 100, 0.0004)})
    a = run(tx(("X", ISIN_A, "2018-01-01", "Buy", 10, 100, 1000, 0)), prices)
    roll = a.rolling(PORTFOLIO_ID, 1)
    valid = roll["return"].dropna()
    assert valid.index[0] >= pd.Timestamp("2018-12-25")
    assert roll["return"].loc[:"2018-12-20"].isna().all()
    # 1-year windows contain ~260-262 business-day steps of +0.04%
    assert valid.loc["2019-01-02":].between(1.0004**259 - 1, 1.0004**263 - 1).all()
    assert roll["volatility"].loc["2019-01-10":].dropna().max() < 1e-6


def test_monthly_table_compounds():
    r = pd.Series([0.01, 0.02, -0.01], index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-02-01"]))
    table = perf.monthly_table(r)
    assert table.at[2024, 1] == pytest.approx(1.01 * 1.02 - 1)
    assert table.at[2024, 2] == pytest.approx(-0.01)


def test_carino_contributions_sum_to_twr(demo):
    for start in (demo.inception, pd.Timestamp("2022-01-01"), pd.Timestamp("2025-07-01")):
        c = demo.contributions(start, demo.as_of)
        twr = demo.summary(start, demo.as_of)["twr"]
        assert c["contribution"].sum() == pytest.approx(twr, abs=1e-10)


def test_instrument_series_selected_by_isin(demo):
    for iid in demo.priced_ids:
        e = demo.entity(iid)
        obs = demo.inputs.prices[demo.inputs.prices["instrument_id"] == iid].set_index("date")["price"].sort_index()
        assert e.index.index[0] == obs.index[0]
        assert e.index.iloc[-1] == pytest.approx(obs.iloc[-1] / obs.iloc[0])


def test_matching_rf_maturity_used_for_horizon(demo):
    p = demo.periods([PORTFOLIO_ID], horizons=(1, 3, 5))
    for n in (1, 3, 5):
        labels = p[p["period_years"] == n]["rf_label"]
        assert labels.str.startswith(f"{n}Y").all(), labels.tolist()


def test_negative_risk_free_rates_raise_sharpe():
    prices = px({ISIN_A: business_prices(ISIN_A, "2020-01-02", "2020-12-31", 100, 0.0003)})
    prices.loc[prices.index % 3 == 0, "Price"] *= 0.995
    trades = tx(("X", ISIN_A, "2020-01-02", "Buy", 10, prices["Price"].iloc[0], 10 * prices["Price"].iloc[0], 0))
    neg = run(trades, prices, rf=rf_table([(2020, "DE", -0.01, -0.01, -0.01, -0.01, -0.01, -0.01)]))
    pos = run(trades, prices, rf=rf_table([(2020, "DE", 0.02, 0.02, 0.02, 0.02, 0.02, 0.02)]))
    s_neg = neg.stats(PORTFOLIO_ID, "2020-01-01", "2020-12-31", 1)["sharpe"]
    s_pos = pos.stats(PORTFOLIO_ID, "2020-01-01", "2020-12-31", 1)["sharpe"]
    assert s_neg > s_pos
