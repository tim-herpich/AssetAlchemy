"""CSV and Excel exports of normalized inputs and analytical results."""

from __future__ import annotations

import io

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from assetalchemy.core.models import PORTFOLIO_ID, PortfolioInputs

EXCEL_MAX_ROWS = 1_048_575


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig")


def _excel_safe(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].dt.tz_localize(None)
        elif out[col].dtype == object:
            out[col] = out[col].map(lambda v: str(v) if isinstance(v, (list, dict, tuple, set)) else v)
    return out


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame = _excel_safe(frame.head(EXCEL_MAX_ROWS))
            sheet = name[:31]
            frame.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            for j, col in enumerate(frame.columns, start=1):
                cell = ws.cell(row=1, column=j)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F2A30")
                sample = frame[col].head(200).map(lambda v: len(str(v)))
                width = max(len(str(col)), int(sample.max()) if len(sample) else 8)
                ws.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 9), 48)
            ws.freeze_panes = "A2"
    return buffer.getvalue()


def input_tables(inputs: PortfolioInputs) -> dict[str, pd.DataFrame]:
    return {
        "Instruments": inputs.instruments,
        "Transactions": inputs.transactions,
        "Historical_Prices": inputs.prices,
        "Risk_Free_Rates": inputs.risk_free,
        "Portfolio_Composition": inputs.targets,
        "Cash_Movements": inputs.cash_movements,
        "Import_Summary": inputs.import_summary,
    }


def analysis_tables(a) -> dict[str, pd.DataFrame]:
    """All result tables for export (requires a successful analysis)."""
    start, end = a.inception, a.as_of
    summary = a.summary(start, end)
    mwr = summary["mwr"]
    kpis = pd.DataFrame([
        ("Portfolio", a.inputs.source_label), ("As of", f"{end:%Y-%m-%d}"), ("Inception", f"{start:%Y-%m-%d}"),
        ("Accounting mode", a.mode.value), ("Total value (EUR)", summary["value"]), ("Net invested capital (EUR)", summary["net_invested"]),
        ("Total gain/loss (EUR)", summary["total_pnl"]), ("Unrealized P&L (EUR)", summary["unrealized"]), ("Realized P&L (EUR)", summary["realized"]),
        ("Income (EUR)", summary["income"]), ("Fees (EUR)", summary["fees"]), ("Cumulative TWR", summary["twr"]),
        ("Annualized TWR", summary["twr_annualized"]), ("Money-weighted return (XIRR)", mwr.rate), ("XIRR status", mwr.status),
        ("Volatility (ann.)", summary["volatility"]), ("Max drawdown", summary["max_drawdown"]), ("Sharpe ratio", summary["sharpe"]),
        ("Sortino ratio", summary["sortino"]),
    ], columns=["metric", "value"])
    entities = [PORTFOLIO_ID] + a.priced_ids
    periods = a.periods(entities)
    annual = periods[(periods["window_type"] == "calendar") & (periods["period_years"] == 1)]
    monthly = a.monthly(PORTFOLIO_ID).reset_index()
    risk = a.custom_period(entities, start, end)
    alloc, year = a.allocation()
    hist = a.allocation_history
    weekly = hist["weights"].resample("W-FRI").last().dropna(how="all")
    weekly.columns = [a.name(c) for c in weekly.columns]
    drift = hist["drift"].resample("W-FRI").last().dropna(how="all")
    findings = a.findings.to_frame()
    methodology = pd.DataFrame({"disclosure": a.disclosures + a.rf.disclosures()})
    return {
        "Summary": kpis,
        "Holdings": a.holdings,
        "Broker_Holdings": a.broker_holdings,
        "Daily_Portfolio": a.frame.reset_index(),
        "Annual_Returns": annual,
        "Multiannual": periods,
        "Monthly_Returns": monthly,
        "Risk_Statistics": risk,
        "Contributions": a.contributions(start, end),
        "Allocation": alloc.assign(target_year=year),
        "Allocation_History": weekly.reset_index(),
        "Drift_History": drift.reset_index(),
        "Transactions": a.transactions,
        "Validation_Findings": findings,
        "Methodology": methodology,
    }


def analysis_workbook(a) -> bytes:
    return excel_bytes(analysis_tables(a))


def inputs_workbook(inputs: PortfolioInputs) -> bytes:
    return excel_bytes(input_tables(inputs))
