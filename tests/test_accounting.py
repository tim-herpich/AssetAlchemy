import numpy as np
import pandas as pd
import pytest
from conftest import ISIN_A, ISIN_B, categories, px, run, tx

from assetalchemy.core.accounting import run_ledger
from assetalchemy.core.models import FindingLog
from assetalchemy.settings import AnalysisSettings, CostBasisMethod

PRICES = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 120, "2024-01-17": 130, "2024-01-18": 90, "2024-01-19": 95}})
TRADES = tx(
    ("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 1),
    ("X", ISIN_A, "2024-01-16", "Buy", 10, 120, 1200, 1),
    ("X", ISIN_A, "2024-01-17", "Sell", 5, 130, 650, 1),
    ("X", ISIN_A, "2024-01-18", "Sell", 15, 90, 1350, 1),
)


def _ledger(trades, method=CostBasisMethod.AVERAGE):
    a = run(trades, PRICES, settings=AnalysisSettings(cost_basis_method=method))
    return a, a.ledger.trades.set_index("date")


def test_average_cost_hand_computed():
    a, t = _ledger(TRADES)
    # Buy 10@100 + 1 fee, buy 10@120 + 1 fee -> basis 2202, avg 110.10
    assert t.loc["2024-01-16", "cost_basis_after"] == pytest.approx(2202.0)
    assert t.loc["2024-01-16", "avg_cost_after"] == pytest.approx(110.10)
    # Sell 5@130 net 649; released 2202 * 5/20 = 550.5 -> realized 98.5
    assert t.loc["2024-01-17", "realized_pnl"] == pytest.approx(98.5)
    assert t.loc["2024-01-17", "cost_basis_after"] == pytest.approx(1651.5)
    # Sell 15@90 net 1349; released 1651.5 -> realized -302.5; position closed
    assert t.loc["2024-01-18", "realized_pnl"] == pytest.approx(-302.5)
    assert t.loc["2024-01-18", "quantity_after"] == 0 and t.loc["2024-01-18", "cost_basis_after"] == 0
    assert a.holdings.iloc[0]["status"] == "Closed"
    assert a.frame["realized_pnl"].iloc[-1] == pytest.approx(-204.0)


def test_fifo_hand_computed():
    _, t = _ledger(TRADES, CostBasisMethod.FIFO)
    # First sale consumes the 100-lot: 649 - 1001 * 5/10 = 148.5
    assert t.loc["2024-01-17", "realized_pnl"] == pytest.approx(148.5)
    # Second sale: 5 remaining of lot 1 (500.5) + lot 2 (1201) against 1349 -> -352.5
    assert t.loc["2024-01-18", "realized_pnl"] == pytest.approx(-352.5)
    assert t["realized_pnl"].sum() == pytest.approx(-204.0)


def test_cumulative_purchases_are_not_remaining_cost_basis():
    trades = TRADES.iloc[:3]
    a = run(trades, PRICES)
    h = a.holdings.iloc[0]
    assert h["cost_basis"] == pytest.approx(1651.5)
    assert a.frame["net_invested"].iloc[-1] == pytest.approx(1001 + 1201 - 649)
    assert h["cost_basis"] != pytest.approx(2202.0)


def test_fractional_quantities_close_exactly():
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 0.1, 100, 10, 0), ("X", ISIN_A, "2024-01-16", "Buy", 0.2, 120, 24, 0), ("X", ISIN_A, "2024-01-17", "Sell", 0.3, 130, 39, 0))
    a = run(trades, PRICES)
    assert a.state.quantity.iloc[-1][ISIN_A] == 0.0
    assert a.ledger.trades.iloc[-1]["quantity_after"] == 0.0
    assert a.frame["realized_pnl"].iloc[-1] == pytest.approx(39 - 34)


def test_transfers_never_change_portfolio_quantity_or_returns():
    base = tx(("DEGIRO SUISSE", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 1), ("DEGIRO IRELAND", ISIN_A, "2024-01-19", "Sell", 4, 95, 380, 1))
    transfers = tx(("DEGIRO SUISSE", ISIN_A, "2024-01-17", "Transfer", -10, None, None, 0), ("DEGIRO IRELAND", ISIN_A, "2024-01-17", "Transfer", 10, None, None, 0))
    without = run(base, PRICES)
    with_t = run(pd.concat([base, transfers], ignore_index=True), PRICES)
    pd.testing.assert_series_equal(without.frame["total_value"], with_t.frame["total_value"])
    pd.testing.assert_series_equal(without.frame["return"], with_t.frame["return"])
    assert with_t.frame["inflow"].sum() == pytest.approx(without.frame["inflow"].sum())
    bh = with_t.broker_holdings.set_index("broker")
    assert bh.loc["DEGIRO IRELAND", "quantity"] == pytest.approx(6)
    assert "DEGIRO SUISSE" not in bh.index
    assert not {"Negative broker holdings", "Unreconciled broker transfer"} & categories(with_t.findings)
    assert "Negative broker holdings" in categories(without.findings)


def test_transfer_in_out_actions_and_unbalanced_transfer():
    trades = tx(("A", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0), ("A", ISIN_A, "2024-01-16", "Transfer Out", 10, None, None, 0), ("B", ISIN_A, "2024-01-16", "Transfer In", 10, None, None, 0))
    a = run(trades, PRICES)
    assert not {"Unreconciled broker transfer", "Negative broker holdings"} & categories(a.findings)
    one_leg = run(trades.iloc[[0, 2]], PRICES)
    assert "Unreconciled broker transfer" in categories(one_leg.findings)
    assert one_leg.state.quantity.iloc[-1][ISIN_A] == 10


def test_transfer_without_quantity_is_preserved_and_flagged():
    trades = tx(("A", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0), ("B", ISIN_A, "2024-01-16", "Transfer", None, None, None, 0))
    a = run(trades, PRICES)
    assert len(a.inputs.transactions) == 2
    assert "Transfer without quantity" in categories(a.findings)
    assert a.state.quantity.iloc[-1][ISIN_A] == 10


def test_oversell_is_an_error_not_silently_clamped():
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 5, 100, 500, 0), ("X", ISIN_A, "2024-01-16", "Sell", 8, 120, 960, 0))
    a = run(trades, PRICES)
    assert {"Sell exceeds holdings", "Negative holdings"} <= categories(a.findings)
    assert a.state.quantity.iloc[-1][ISIN_A] == -3


def test_same_day_buy_and_sell_in_any_file_order():
    trades = tx(("X", ISIN_A, "2024-01-15", "Sell", 4, 100, 400, 0), ("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0))
    a = run(trades, PRICES)
    assert "Sell exceeds holdings" not in categories(a.findings)
    assert a.state.quantity.iloc[-1][ISIN_A] == 6


def test_multiple_trades_same_day_aggregate():
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 3, 100, 300, 1), ("Y", ISIN_A, "2024-01-15", "Buy", 7, 100, 700, 1))
    a = run(trades, PRICES)
    assert a.frame["inflow"].iloc[0] == pytest.approx(1002)
    assert a.state.quantity.iloc[0][ISIN_A] == 10


def test_dividends_are_income_and_reconcile():
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 1), ("X", ISIN_A, "2024-01-17", "Dividend", None, None, 25, 5))
    a = run(trades, PRICES)
    last = a.frame.iloc[-1]
    assert last["income"] == pytest.approx(20)
    assert last["total_pnl"] == pytest.approx(10 * 95 - 1001 + 20)
    assert last["realized_pnl"] + last["unrealized_pnl"] + last["income"] == pytest.approx(last["total_pnl"])


def test_ledger_empty_input():
    log = FindingLog()
    from assetalchemy.core.models import TRANSACTION_COLUMNS, empty_frame

    ledger = run_ledger(empty_frame(TRANSACTION_COLUMNS), CostBasisMethod.AVERAGE, log)
    assert ledger.trades.empty and ledger.events.empty


def test_no_transactions_reports_insufficient_data():
    a = run(tx(), PRICES)
    assert not a.ok and "Insufficient data" in categories(a.findings)


def test_reconciliation_identity_on_demo(demo):
    f = demo.frame
    identity = f["realized_pnl"] + f["unrealized_pnl"] + f["income"] - f["expenses"]
    assert np.allclose(identity, f["total_pnl"], atol=1e-6)
    assert np.allclose(demo.state.market_value.sum(axis=1), f["securities_value"])
    weights = demo.state.weight.sum(axis=1)
    assert np.allclose(weights[f["securities_value"] > 0], 1.0)
