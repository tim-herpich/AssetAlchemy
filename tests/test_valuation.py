import numpy as np
import pandas as pd
import pytest
from conftest import ISIN_A, ISIN_B, categories, px, run, tx

from assetalchemy.settings import AccountingMode, AnalysisSettings, CalendarMode


def test_weekend_and_holiday_gaps_carry_forward_in_business_calendar():
    prices = px({ISIN_A: {"2024-01-12": 100, "2024-01-15": 102, "2024-01-17": 104}})  # Tue 16th missing
    trades = tx(("X", ISIN_A, "2024-01-12", "Buy", 10, 100, 1000, 0))
    a = run(trades, prices, settings=AnalysisSettings(calendar_mode=CalendarMode.BUSINESS))
    assert pd.Timestamp("2024-01-13") not in a.frame.index  # weekend excluded
    assert a.frame.at[pd.Timestamp("2024-01-16"), "total_value"] == pytest.approx(1020)
    assert a.state.price_source.at[pd.Timestamp("2024-01-16"), ISIN_A] == 0
    assert a.frame.at[pd.Timestamp("2024-01-16"), "return"] == pytest.approx(0.0)
    assert a.frame.at[pd.Timestamp("2024-01-17"), "return"] == pytest.approx(104 / 102 - 1)


def test_long_gap_beyond_limit_excludes_dates_and_never_creates_minus_100pct():
    obs = {"2024-01-02": 100, "2024-01-03": 101, "2024-02-15": 110, "2024-02-16": 111}
    other = {d.strftime("%Y-%m-%d"): 50 for d in pd.bdate_range("2024-01-02", "2024-02-16")}
    prices = px({ISIN_A: obs, ISIN_B: other})
    trades = tx(("X", ISIN_A, "2024-01-02", "Buy", 10, 100, 1000, 0), ("X", ISIN_B, "2024-01-02", "Buy", 1, 50, 50, 0))
    a = run(trades, prices, settings=AnalysisSettings(max_carry_forward_days=10))
    assert "Position cannot be valued" in categories(a.findings)
    assert len(a.state.excluded_dates) > 0
    assert (a.frame["return"].dropna() > -0.5).all()
    assert a.frame["total_value"].min() > 0
    # The return across the excluded gap equals the price move (no value lost).
    seg = a.frame.loc["2024-01-03":"2024-02-15", "return"].iloc[1:]
    assert (1 + seg).prod() == pytest.approx((1100 + 50) / (1010 + 50))


def test_unlimited_carry_forward_flags_stale_prices():
    prices = px({ISIN_A: {"2024-01-02": 100, "2024-02-15": 110}, ISIN_B: {d.strftime("%Y-%m-%d"): 50 for d in pd.bdate_range("2024-01-02", "2024-02-16")}})
    trades = tx(("X", ISIN_A, "2024-01-02", "Buy", 10, 100, 1000, 0))
    a = run(trades, prices, settings=AnalysisSettings(max_carry_forward_days=None))
    assert len(a.state.excluded_dates) == 0
    assert "Stale valuation" in categories(a.findings)


def test_no_look_ahead_before_first_price():
    prices = px({ISIN_A: {"2024-01-17": 105, "2024-01-18": 106}})
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0))
    strict = run(trades, prices, settings=AnalysisSettings(use_transaction_prices=False))
    assert pd.Timestamp("2024-01-15") in strict.state.excluded_dates  # not back-filled with the future price
    assert "Position cannot be valued" in categories(strict.findings)
    lenient = run(trades, prices)
    assert lenient.frame.at[pd.Timestamp("2024-01-15"), "total_value"] == pytest.approx(1000)
    assert "Execution price used" in categories(lenient.findings)


def test_portfolio_value_is_sum_of_positions(demo):
    mv = demo.state.market_value.sum(axis=1)
    assert np.allclose(mv, demo.frame["securities_value"])
    assert np.allclose(demo.frame["securities_value"] + demo.frame["cash"], demo.frame["total_value"])


def test_quantities_reconcile_with_transactions(demo):
    t = demo.inputs.transactions
    signed = np.where(t["action"] == "Buy", t["quantity"], np.where(t["action"] == "Sell", -t["quantity"], 0.0))
    expected = pd.Series(signed, index=t.index).groupby(t["instrument_id"]).sum()
    final = demo.state.quantity.iloc[-1]
    for iid, q in expected.items():
        assert final[iid] == pytest.approx(q, abs=1e-6)


def test_cash_ledger_mode_measures_cash_drag():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 110, "2024-01-17": 121}})
    trades = tx(("X", ISIN_A, "2024-01-16", "Buy", 5, 110, 550, 0))
    cash = pd.DataFrame([{"Date": "2024-01-15", "Broker": "X", "Type": "Deposit", "Amount in €": 1100}])
    a = run(trades, prices, cash=cash)
    assert a.mode == AccountingMode.CASH_LEDGER
    f = a.frame
    assert f.at[pd.Timestamp("2024-01-15"), "total_value"] == pytest.approx(1100)
    assert f.at[pd.Timestamp("2024-01-16"), "cash"] == pytest.approx(550)
    # Day 3: 5 * 121 + 550 = 1155 vs 1100 -> +5% (half invested in a +10% move)
    assert f.at[pd.Timestamp("2024-01-17"), "return"] == pytest.approx(1155 / 1100 - 1)
    assert f["net_invested"].iloc[-1] == pytest.approx(1100)


def test_cash_ledger_negative_balance_is_flagged():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 100}})
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0))
    cash = pd.DataFrame([{"Date": "2024-01-16", "Broker": "X", "Type": "Deposit", "Amount in €": 200}])
    a = run(trades, prices, cash=cash)
    assert "Negative cash balance" in categories(a.findings)


def test_inferred_cash_mode_reinvests_proceeds_before_inferring_contributions():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 100, "2024-01-17": 100}, ISIN_B: {"2024-01-15": 50, "2024-01-16": 50, "2024-01-17": 50}})
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0), ("X", ISIN_A, "2024-01-16", "Sell", 5, 100, 500, 0), ("X", ISIN_B, "2024-01-17", "Buy", 14, 50, 700, 0))
    a = run(trades, prices, settings=AnalysisSettings(accounting_mode=AccountingMode.INFERRED_CASH))
    f = a.frame
    assert f["inflow"].tolist() == pytest.approx([1000, 0, 200])
    assert f["cash"].tolist() == pytest.approx([0, 500, 0])
    assert f["outflow"].sum() == 0
    sleeve = run(trades, prices)
    assert sleeve.frame["inflow"].sum() == pytest.approx(1700)
    assert sleeve.frame["outflow"].sum() == pytest.approx(500)
