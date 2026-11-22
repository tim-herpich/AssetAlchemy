import numpy as np
import pandas as pd
import pytest
from conftest import ISIN_A, ISIN_B, ISIN_C, business_prices, px, run, targets, tx

from assetalchemy.core import allocation as alloc
from assetalchemy.core.rebalancing import TradeCosts, full_rebalance, invest_contribution, water_fill
from assetalchemy.settings import AnalysisSettings, TargetPolicy

TG = pd.DataFrame({
    "year": [2024, 2024, 2024], "instrument_id": [ISIN_A, ISIN_B, ISIN_C], "instrument": ["A", "B", "C"],
    "target_weight": [0.6, 0.3, 0.1], "tolerance": [0.05, 0.05, 0.05], "source_row": [3, 4, 5],
})
NAMES = {ISIN_A: "A", ISIN_B: "B", ISIN_C: "C"}


def _snap(values):
    return alloc.allocation_snapshot(pd.Series(values), TG, NAMES).set_index("instrument_id")


def test_deviation_and_tolerance_bands():
    s = _snap({ISIN_A: 700.0, ISIN_B: 200.0, ISIN_C: 100.0})
    assert s.at[ISIN_A, "deviation"] == pytest.approx(0.10) and s.at[ISIN_A, "status"] == "Above band"
    assert s.at[ISIN_B, "deviation"] == pytest.approx(-0.10) and s.at[ISIN_B, "status"] == "Below band"
    assert s.at[ISIN_C, "status"] == "Within band"
    assert s.at[ISIN_A, "lower"] == pytest.approx(0.55) and s.at[ISIN_A, "upper"] == pytest.approx(0.65)
    assert s.at[ISIN_B, "value_gap"] == pytest.approx(100.0)


def test_untargeted_holding_and_missing_targets():
    s = alloc.allocation_snapshot(pd.Series({ISIN_A: 600.0, "XX0000000000": 50.0}), TG, NAMES).set_index("instrument_id")
    assert s.at["XX0000000000", "status"] == "Untargeted holding"
    assert s.at[ISIN_B, "weight"] == 0
    none = alloc.allocation_snapshot(pd.Series({ISIN_A: 1.0}), TG.iloc[0:0], NAMES)
    assert none.iloc[0]["status"] == "No targets"


def test_target_year_policy():
    multi = pd.concat([TG, TG.assign(year=2026, target_weight=[0.5, 0.4, 0.1])])
    assert alloc.applicable_year([2024, 2026], 2025, TargetPolicy.CARRY_FORWARD) == 2024
    assert alloc.applicable_year([2024, 2026], 2025, TargetPolicy.EXACT_YEAR) is None
    assert alloc.applicable_year([2024, 2026], 2023, TargetPolicy.CARRY_FORWARD) is None
    dates = pd.to_datetime(["2024-06-30", "2025-06-30", "2026-06-30"])
    w, t, applied = alloc.target_matrix(multi, dates, [ISIN_A, ISIN_B, ISIN_C], TargetPolicy.CARRY_FORWARD)
    assert list(applied) == [2024, 2024, 2026]
    assert w.loc["2026-06-30", ISIN_A] == pytest.approx(0.5)


def test_drift_history():
    dates = pd.to_datetime(["2024-01-31"])
    weights = pd.DataFrame({ISIN_A: [0.7], ISIN_B: [0.2], ISIN_C: [0.1]}, index=dates)
    w, t, _ = alloc.target_matrix(TG, dates, [ISIN_A, ISIN_B, ISIN_C], TargetPolicy.CARRY_FORWARD)
    d = alloc.drift_history(weights, w, t)
    assert d.iloc[0]["total_drift"] == pytest.approx(0.1)
    assert d.iloc[0]["breaches"] == 2


def test_water_fill_properties():
    x = water_fill(np.array([20.0, 160.0, 20.0]), 200.0)
    assert x.tolist() == pytest.approx([20, 160, 20])
    y = water_fill(np.array([-50.0, 150.0, 30.0]), 100.0)
    assert y.sum() == pytest.approx(100) and y[0] == 0 and y[1] > y[2]
    assert water_fill(np.array([0.6, 0.3, 0.1]) * 1000, 1000).tolist() == pytest.approx([600, 300, 100])


def test_invest_new_money_reaches_target_with_fractional_shares():
    snap = alloc.allocation_snapshot(pd.Series({ISIN_A: 700.0, ISIN_B: 200.0, ISIN_C: 100.0}), TG, NAMES)
    prices = pd.Series({ISIN_A: 10.0, ISIN_B: 20.0, ISIN_C: 5.0})
    orders, summary = invest_contribution(snap, prices, 200.0, TradeCosts(fractional=True))
    o = orders.set_index("instrument_id")
    assert o.at[ISIN_A, "order_value"] == pytest.approx(20)
    assert o.at[ISIN_B, "order_value"] == pytest.approx(160)
    assert o["weight_after"].to_dict() == pytest.approx({ISIN_A: 0.6, ISIN_B: 0.3, ISIN_C: 0.1})
    assert summary["residual"] == pytest.approx(0)


def test_invest_new_money_whole_shares_and_fees():
    snap = alloc.allocation_snapshot(pd.Series({ISIN_A: 700.0, ISIN_B: 200.0, ISIN_C: 100.0}), TG, NAMES)
    prices = pd.Series({ISIN_A: 33.0, ISIN_B: 47.0, ISIN_C: 12.0})
    costs = TradeCosts(fixed_fee=1.0, fee_bps=10)
    orders, summary = invest_contribution(snap, prices, 500.0, costs)
    assert (orders["shares"] == orders["shares"].round()).all()
    spent = (orders["order_value"] + orders["fee"]).sum()
    assert spent <= 500 + 1e-9
    assert summary["residual"] == pytest.approx(500 - spent)
    assert summary["residual"] < prices.max() * 1.001 + 1.0


def test_full_rebalance_balances_buys_and_sells():
    snap = alloc.allocation_snapshot(pd.Series({ISIN_A: 700.0, ISIN_B: 200.0, ISIN_C: 100.0}), TG, NAMES)
    prices = pd.Series({ISIN_A: 10.0, ISIN_B: 10.0, ISIN_C: 10.0})
    orders, summary = full_rebalance(snap, prices, TradeCosts(fractional=True))
    o = orders.set_index("instrument_id")
    assert o.at[ISIN_A, "shares"] == pytest.approx(-10) and o.at[ISIN_B, "shares"] == pytest.approx(10)
    assert summary["buys"] == pytest.approx(summary["sells"])
    assert summary["net_cash"] == pytest.approx(0)
    whole, s2 = full_rebalance(snap, pd.Series({ISIN_A: 30.0, ISIN_B: 70.0, ISIN_C: 10.0}), TradeCosts(fixed_fee=2.0))
    assert s2["net_cash"] >= -1e-9


def test_rebalancing_never_sells_more_than_held():
    snap = alloc.allocation_snapshot(pd.Series({ISIN_A: 100.0, ISIN_B: 0.0}), TG.iloc[:2].assign(target_weight=[0.0, 1.0]), NAMES)
    orders, _ = full_rebalance(snap, pd.Series({ISIN_A: 10.0, ISIN_B: 10.0}), TradeCosts(fractional=True))
    assert orders.set_index("instrument_id").at[ISIN_A, "shares"] >= -10 - 1e-9


def test_engine_allocation_uses_isin_targets():
    prices = px({ISIN_A: business_prices(ISIN_A, "2024-01-02", "2024-03-29", 100, 0.001), ISIN_B: business_prices(ISIN_B, "2024-01-02", "2024-03-29", 50, -0.001)})
    trades = tx(("X", ISIN_A, "2024-01-02", "Buy", 6, 100, 600, 0), ("X", ISIN_B, "2024-01-02", "Buy", 8, 50, 400, 0))
    comp = targets([(2023, "A", ISIN_A, 0.6, 0.05), (2023, "B", ISIN_B, 0.4, 0.05)])
    a = run(trades, prices, composition=comp, settings=AnalysisSettings(target_policy=TargetPolicy.CARRY_FORWARD))
    snap, year = a.allocation()
    assert year == 2023
    s = snap.set_index("instrument_id")
    assert s.at[ISIN_A, "weight"] > 0.6 and s["weight"].sum() == pytest.approx(1)
    hist = a.allocation_history
    assert hist["drift"]["total_drift"].iloc[0] == pytest.approx(0, abs=1e-9)
    assert hist["drift"]["total_drift"].iloc[-1] > 0
    strict = run(trades, prices, composition=comp, settings=AnalysisSettings(target_policy=TargetPolicy.EXACT_YEAR))
    assert strict.allocation()[1] is None
