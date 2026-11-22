import io

import pandas as pd
import pytest
from openpyxl import load_workbook

from assetalchemy.core.engine import analyze
from assetalchemy.core.models import PORTFOLIO_ID, Severity
from assetalchemy.core.rebalancing import TradeCosts
from assetalchemy.data import exports
from assetalchemy.data.loader import load_workbook as load_wb
from assetalchemy.data.templates import demo_workbook
from assetalchemy.settings import AccountingMode, AnalysisSettings, CostBasisMethod, RiskFreeMode


def test_demo_pipeline_end_to_end(demo):
    assert demo.ok and demo.findings.count(Severity.ERROR) == 0
    assert demo.inputs.is_demo
    assert len(demo.holdings) == 5 and (demo.holdings["status"] == "Closed").sum() == 1
    s = demo.summary(demo.inception, demo.as_of)
    assert s["value"] > 0 and s["mwr"].status == "ok"
    assert s["volatility"] > 0 and s["max_drawdown"] < 0 and s["sharpe"] is not None
    assert {"securities", "Cost basis", "Valuation calendar"} & set(" ".join(demo.disclosures).split())
    periods = demo.periods([PORTFOLIO_ID] + demo.priced_ids)
    assert periods["entity_id"].nunique() == 6
    assert not demo.rolling(PORTFOLIO_ID, 3)["annualized_return"].dropna().empty
    profile = demo.risk_profile(pd.Timestamp("2024-01-01"), demo.as_of)
    assert profile["decomposition"]["diversification_ratio"] > 1
    assert profile["correlation"].shape[0] == len(demo.current_ids)
    snap, year = demo.allocation()
    assert year == 2026 and snap["weight"].sum() == pytest.approx(1)
    orders, summary = demo.rebalance(TradeCosts(fixed_fee=1.0), contribution=5000)
    assert not orders.empty and summary["residual"] >= 0
    assert not demo.daily_positions().empty


def test_settings_variants_run(demo_inputs):
    for settings in (
        AnalysisSettings(cost_basis_method=CostBasisMethod.FIFO),
        AnalysisSettings(accounting_mode=AccountingMode.INFERRED_CASH),
        AnalysisSettings(rf_mode=RiskFreeMode.FIXED_MATURITY, rf_maturity=10, rf_country="France"),
        AnalysisSettings(max_carry_forward_days=None, use_transaction_prices=False),
    ):
        a = analyze(demo_inputs, settings)
        assert a.ok and a.summary(a.inception, a.as_of)["value"] > 0


def test_fifo_and_average_agree_on_totals(demo_inputs):
    avg = analyze(demo_inputs, AnalysisSettings())
    fifo = analyze(demo_inputs, AnalysisSettings(cost_basis_method=CostBasisMethod.FIFO))
    assert avg.frame["total_pnl"].iloc[-1] == pytest.approx(fifo.frame["total_pnl"].iloc[-1])
    pd.testing.assert_series_equal(avg.frame["return"], fifo.frame["return"])


def test_france_missing_2026_is_disclosed(demo_inputs):
    a = analyze(demo_inputs, AnalysisSettings(rf_country="France"))
    msgs = [f.message for f in a.findings.items if f.category == "Missing risk-free observations"]
    assert msgs and "2026" in msgs[0]


def test_exports_are_valid(demo):
    data = exports.analysis_workbook(demo)
    wb = load_workbook(io.BytesIO(data), read_only=True)
    assert {"Summary", "Holdings", "Daily_Portfolio", "Annual_Returns", "Multiannual", "Risk_Statistics", "Allocation", "Validation_Findings"} <= set(wb.sheetnames)
    tables = exports.analysis_tables(demo)
    csv = exports.csv_bytes(tables["Holdings"])
    back = pd.read_csv(io.BytesIO(csv))
    assert len(back) == len(demo.holdings)
    inputs_xlsx = exports.inputs_workbook(demo.inputs)
    assert "Transactions" in load_workbook(io.BytesIO(inputs_xlsx), read_only=True).sheetnames


def test_round_trip_through_excel_is_lossless(demo):
    again = load_wb(demo_workbook(), "demo.xlsx")
    a2 = analyze(again, AnalysisSettings())
    assert a2.frame["total_value"].iloc[-1] == pytest.approx(demo.frame["total_value"].iloc[-1])
