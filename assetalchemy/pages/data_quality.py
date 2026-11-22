from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from assetalchemy.ui import charts, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui import state
from assetalchemy.ui.charts import CONFIG

LABEL = {"error": "⛔ Error", "warning": "⚠️ Warning", "info": "ℹ️ Info"}


def _coverage(a) -> pd.DataFrame:
    """Share of trading sessions with an observed price, per instrument and month, while held."""
    obs = a.prices.observed
    sessions = pd.DatetimeIndex(a.inputs.prices["date"].unique()).sort_values()
    sessions = sessions[sessions.dayofweek < 5]
    held = a.state.quantity.reindex(sessions).ffill().fillna(0.0) != 0
    have = obs.reindex(sessions).notna()
    ids = [i for i in a.held_ids if i in have.columns]
    months = sessions.to_period("M")
    rows = {}
    for iid in ids:
        mask = held[iid]
        if not mask.any():
            continue
        cov = have[iid][mask].groupby(months[mask.to_numpy()]).mean()
        rows[a.name(iid)] = cov
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).T
    out.columns = [p.to_timestamp() for p in out.columns]
    return out


def render() -> None:
    a = state.current_any()
    if a is None:
        ui.require_analysis()
    ui.page_header("Data Quality", "Validation findings with the affected source rows and how to fix them.", a if a.ok else None)
    log = a.findings
    df = log.to_frame()
    summary = a.inputs.import_summary
    ui.kpi_row([
        dict(label="Errors", value=str(log.count("error")), help="Rows excluded or results that cannot be computed."),
        dict(label="Warnings", value=str(log.count("warning")), help="Data used, but results may be affected."),
        dict(label="Notices", value=str(log.count("info")), help="Informational: conventions applied, duplicates collapsed, etc."),
        dict(label="Rows imported", value=f"{int(summary['rows_imported'].sum()):,}" if not summary.empty else "0", help="Across all datasets."),
        dict(label="Excluded valuation dates", value=str(len(a.state.excluded_dates)) if a.state else "—", help="Dates on which a held position had no usable price; skipped in returns, never valued at zero."),
    ], columns=5)

    with ui.card():
        c1, c2, c3 = st.columns([1.6, 1.6, 2], vertical_alignment="bottom")
        sev = c1.pills("Severity", ["error", "warning", "info"], selection_mode="multi", default=["error", "warning", "info"], format_func=lambda s: LABEL[s], key="dq-sev")
        datasets = c2.multiselect("Dataset", sorted(df["dataset"].unique()) if not df.empty else [], key="dq-ds", placeholder="All datasets")
        query = c3.text_input("Search findings", key="dq-q", icon=":material/search:")
        view = df[df["severity"].isin(sev or [])] if not df.empty else df
        if datasets:
            view = view[view["dataset"].isin(datasets)]
        if query:
            view = view[(view["message"] + " " + view["category"]).str.lower().str.contains(query.lower(), regex=False)]
        if view.empty:
            st.success("No findings match the filters.", icon=":material/verified:")
        else:
            show = view.assign(severity=view["severity"].map(LABEL), instrument=view["instrument_id"].map(lambda i: a.name(i) if isinstance(i, str) else None))
            st.dataframe(show[["severity", "dataset", "category", "message", "instrument", "rows", "row_count", "recommendation"]], hide_index=True, height=min(520, 38 * len(show) + 40), column_config={
                "severity": tables.text("Severity", width="small"), "dataset": "Dataset", "category": "Category", "message": tables.text("Finding", width="large"),
                "instrument": "Instrument", "rows": tables.text("Sheet rows", "Spreadsheet row numbers (header in row 2, data from row 3)"),
                "row_count": tables.number("# rows", "%d"), "recommendation": tables.text("How to fix", width="medium")})
            ui.dataframe_download(view, "validation_findings.csv", "Export findings", key="dl-findings")

    left, right = st.columns([2, 3], gap="medium")
    with left, ui.card():
        ui.section("Findings by category")
        if not df.empty:
            counts = df.groupby(["category", "severity"], as_index=False).size().rename(columns={"size": "count"})
            st.plotly_chart(charts.stacked_bars(counts, "category", "count", "severity", colors={"error": "#C8603F", "warning": "#D08F2E", "info": "#4A78B5"}, y_format="d", hover="%{y}"), config=CONFIG, key="dq-cats")
        ui.section("Import summary")
        st.dataframe(summary, hide_index=True, column_config={"dataset": "Dataset", "source": "Source", "rows_read": tables.number("Read", "%d"), "rows_imported": tables.number("Imported", "%d"), "rows_excluded": tables.number("Excluded", "%d")})
    with right, ui.card():
        ui.section("Price coverage while held", "Monthly share of trading sessions with an observed price (other instruments priced). Gaps are carried forward within the limit.")
        if a.ok:
            cov = _coverage(a)
            if cov.empty:
                st.caption("No held positions.")
            else:
                st.plotly_chart(charts.coverage_heatmap(cov), config=CONFIG, key="dq-cov")
        pq = a.price_quality
        if not pq.empty:
            pq = pq.assign(age=(a.as_of - pq["last_price"]).dt.days if a.ok else np.nan)
            st.dataframe(pq[["name", "first_price", "last_price", "age", "observations", "missing_sessions", "longest_gap_days", "coverage"]], hide_index=True, column_config={
                "name": "Instrument", "first_price": tables.date("First price"), "last_price": tables.date("Last price"), "age": tables.number("Age (days)", "%d", "Days between last price and valuation date"),
                "observations": tables.number("Observations", "%d"), "missing_sessions": tables.number("Missing sessions", "%d"), "longest_gap_days": tables.number("Longest gap (days)", "%d"),
                "coverage": tables.pct("Coverage")})

    if a.ok and len(a.state.excluded_dates):
        with st.expander(f"{len(a.state.excluded_dates)} excluded valuation dates", icon=":material/event_busy:"):
            st.write(", ".join(fmt.date(d, "%Y-%m-%d") for d in a.state.excluded_dates[:200]))
    ui.disclosure(a.disclosures + a.rf.disclosures(), "Conventions applied in this analysis")
