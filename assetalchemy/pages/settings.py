from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.models import Dataset, Severity
from assetalchemy.data import exports, templates
from assetalchemy.data.schemas import ALL_SPECS, CASH, CORE_SPECS
from assetalchemy.settings import (
    RISK_FREE_MATURITIES,
    AccountingMode,
    AnalysisSettings,
    CalendarMode,
    CostBasisMethod,
    ImportSettings,
    PriceConflictPolicy,
    ReturnFrequency,
    RiskFreeFallback,
    RiskFreeMode,
    SlashDateOrder,
    TargetPolicy,
)
from assetalchemy.ui import nav, state, tables
from assetalchemy.ui import components as ui

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
DATASET_CHOICES = {"Detect from headers": None, **{s.sheet_name: s.dataset.value for s in ALL_SPECS}}

ACCOUNTING_HELP = {
    AccountingMode.AUTO: "Cash ledger when a Cash_Movements sheet with deposits/withdrawals exists, otherwise securities sleeve.",
    AccountingMode.SECURITIES: "Measures the securities held; purchases/sales are flows of the securities sleeve.",
    AccountingMode.INFERRED_CASH: "Estimate: proceeds stay as 0% cash; contributions inferred only when purchases exceed cash.",
    AccountingMode.CASH_LEDGER: "Exact: deposits/withdrawals from Cash_Movements are the external flows.",
}


@st.cache_data(show_spinner=False)
def _static_downloads() -> dict[str, bytes]:
    return {"blank": templates.blank_template(), "demo": templates.demo_workbook(), "zip": templates.csv_templates_zip(), "cash": templates.build_workbook(include_cash=True)}


@st.cache_data(show_spinner=False, max_entries=4)
def _export(kind: str, analysis_id: str, _a) -> bytes:
    if kind == "analysis":
        return exports.analysis_workbook(_a)
    if kind == "inputs":
        return exports.inputs_workbook(_a.inputs)
    if kind == "positions":
        return exports.csv_bytes(_a.daily_positions())
    tables_ = exports.analysis_tables(_a)
    return exports.csv_bytes(tables_[kind])


def _import_tab() -> None:
    imp = state.import_settings()
    mode = st.segmented_control("Source", ["Single workbook", "Individual files"], default="Single workbook", key="imp-mode", required=True)
    with st.form("import-form", border=True):
        if mode == "Single workbook":
            st.caption("Excel workbook with the sheets Transactions, Historical_Prices, Risk_Free_Rates and (optional) Portfolio_Composition / Cash_Movements. "
                       "Title in row 1 and headers in row 2, or headers in row 1.")
            workbook = st.file_uploader("Workbook", type=["xlsx", "xlsm"], key="imp-wb")
            files = []
        else:
            st.caption("One CSV or Excel file per dataset; the dataset is detected from the header row. Semicolon/comma delimiters and decimal commas are recognized.")
            workbook = None
            files = st.file_uploader("Files", type=["csv", "txt", "xlsx"], accept_multiple_files=True, key="imp-files")
        with st.expander("Import conventions", icon=":material/rule:"):
            c1, c2, c3 = st.columns(3)
            dotted = c1.toggle("Accept 31.01.2025 (day-first dotted)", value=imp.dotted_day_first)
            slash = c2.selectbox("Slash dates (03/04/2025)", list(SlashDateOrder), index=list(SlashDateOrder).index(imp.slash_date_order),
                                 format_func=lambda o: {"auto": "Infer per column, flag ambiguous", "dmy": "DD/MM/YYYY", "mdy": "MM/DD/YYYY"}[o.value])
            dec = c3.selectbox("Decimal separator in text cells", ["auto", ".", ","], index=["auto", ".", ","].index(imp.decimal_separator))
            c4, c5, c6 = st.columns(3)
            legacy = c4.toggle("Read legacy broker blocks (L:T, V:AD, AF:AN) when A:J is empty", value=imp.import_legacy_broker_blocks)
            conflict = c5.selectbox("Conflicting prices (same ISIN & date)", list(PriceConflictPolicy), index=list(PriceConflictPolicy).index(imp.price_conflict_policy),
                                    format_func=lambda p: {"last": "Last row wins (correction)", "first": "First row wins", "mean": "Average", "exclude": "Exclude date"}[p.value])
            tol = c6.number_input("Target-sum tolerance", min_value=0.0, max_value=0.1, value=float(imp.weight_sum_tolerance), step=0.001, format="%.3f")
        submitted = st.form_submit_button("Load & validate", type="primary", icon=":material/fact_check:")
    if submitted:
        new = ImportSettings(dotted_day_first=dotted, slash_date_order=slash, decimal_separator=dec, import_legacy_broker_blocks=legacy, price_conflict_policy=conflict, weight_sum_tolerance=tol)
        st.session_state[state.K_IMPORT] = new
        with st.spinner("Reading and validating…"):
            if workbook is not None:
                st.session_state[state.K_PENDING] = state.parse_workbook(workbook.getvalue(), workbook.name, new.model_dump_json())
            elif files:
                st.session_state[state.K_PENDING] = state.parse_files(tuple((f.name, f.getvalue(), None) for f in files), new.model_dump_json())
            else:
                st.warning("Choose a workbook or at least one file.")

    pending = st.session_state.get(state.K_PENDING)
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    with c1:
        if st.button("Load demo data instead", icon=":material/science:", key="imp-demo"):
            st.session_state[state.K_PENDING] = state.demo_inputs(state.import_settings().model_dump_json())
            st.rerun()
    if pending is None:
        return

    st.markdown(f"#### Preview · {pending.source_label}")
    ui.findings_badges(pending.findings)
    st.dataframe(pending.import_summary, hide_index=True, column_config={"dataset": "Dataset", "source": "Source", "rows_read": tables.number("Rows read", "%d"),
                                                                       "rows_imported": tables.number("Imported", "%d"), "rows_excluded": tables.number("Excluded", "%d")})
    errors = [f for f in pending.findings.items if f.severity == Severity.ERROR]
    if errors:
        with st.expander(f"{len(errors)} errors (rows excluded or data missing)", expanded=True, icon=":material/error:"):
            for f in errors[:12]:
                st.markdown(f"- **{f.category}** — {f.message}" + (f" _Rows: {', '.join(map(str, f.rows[:15]))}{'…' if len(f.rows) > 15 else ''}_" if f.rows else ""))
    previews = {"Instruments": pending.instruments, "Transactions": pending.transactions, "Historical prices": pending.prices, "Risk-free rates": pending.risk_free,
                "Targets": pending.targets, "Cash movements": pending.cash_movements}
    tabs = st.tabs([f"{k} ({len(v):,})" for k, v in previews.items()])
    for tab, frame in zip(tabs, previews.values()):
        with tab:
            st.dataframe(frame.head(1000), hide_index=True, height=260)
            if len(frame) > 1000:
                st.caption(f"Showing 1,000 of {len(frame):,} normalized rows.")
    blocking = pending.transactions.empty or pending.prices.empty
    c1, c2, _ = st.columns([1.4, 1, 3])
    with c1:
        if st.button("Analyze portfolio", type="primary", icon=":material/play_arrow:", disabled=blocking, key="imp-analyze", width="stretch"):
            result = state.run_analysis(pending)
            st.session_state.pop(state.K_PENDING, None)
            if result.ok:
                state.flash(f"Analysis complete: {pending.source_label}")
                nav.go("overview")
            else:
                state.flash("Analysis finished with blocking issues — see Data Quality.", ":material/error:")
                nav.go("data_quality")
    with c2:
        if st.button("Discard", key="imp-discard", width="stretch"):
            st.session_state.pop(state.K_PENDING, None)
            st.rerun()
    if blocking:
        st.caption("Transactions and historical prices are required before analysis.")


def _settings_tab() -> None:
    s = state.analysis_settings()
    a = state.current_any()
    countries = a.rf.countries if a is not None else []
    with st.form("settings-form", border=True):
        st.markdown("##### Accounting")
        c1, c2, c3 = st.columns(3)
        mode = c1.selectbox("Accounting mode", list(AccountingMode), index=list(AccountingMode).index(s.accounting_mode),
                            format_func=lambda m: {"auto": "Automatic", "securities": "Securities sleeve", "inferred_cash": "Inferred cash (estimate)", "cash_ledger": "Cash ledger (exact)"}[m.value],
                            help=" · ".join(f"{k.value}: {v}" for k, v in ACCOUNTING_HELP.items()))
        cost = c2.selectbox("Cost basis", list(CostBasisMethod), index=list(CostBasisMethod).index(s.cost_basis_method), format_func=lambda m: {"average": "Moving average cost", "fifo": "FIFO lots"}[m.value])
        target = c3.selectbox("Years without targets", list(TargetPolicy), index=list(TargetPolicy).index(s.target_policy),
                              format_func=lambda p: {"carry_forward": "Carry forward latest earlier year", "exact_year": "No targets"}[p.value])
        st.markdown("##### Valuation")
        c1, c2, c3, c4 = st.columns(4)
        cal = c1.selectbox("Valuation calendar", list(CalendarMode), index=list(CalendarMode).index(s.calendar_mode),
                           format_func=lambda c: {"observed": "Observed price & trade dates", "business": "All weekdays"}[c.value])
        unlimited = c2.toggle("Unlimited carry-forward", value=s.max_carry_forward_days is None, help="Otherwise prices older than the limit make a position unvaluable on that date (date excluded, never zero).")
        limit = c3.number_input("Carry-forward limit (calendar days)", min_value=0, max_value=3650, value=int(s.max_carry_forward_days or 10), disabled=False)
        stale = c4.number_input("Flag prices older than (days)", min_value=1, max_value=365, value=int(s.stale_after_days))
        c1, c2 = st.columns(2)
        use_tx = c1.toggle("Use same-day execution prices when no market price exists", value=s.use_transaction_prices)
        end = c2.date_input("Valuation end date (optional)", value=s.valuation_end, format="YYYY-MM-DD")
        st.markdown("##### Risk-free rate & statistics")
        c1, c2, c3, c4 = st.columns(4)
        country = c1.selectbox("Country", countries or ["(none imported)"], index=(countries.index(a.rf.country) if a is not None and a.rf.country in countries else 0))
        rf_mode = c2.selectbox("Maturity rule", list(RiskFreeMode), index=list(RiskFreeMode).index(s.rf_mode),
                               format_func=lambda m: {"match_horizon": "Match analysis horizon", "fixed_maturity": "Fixed maturity"}[m.value])
        maturity = c3.selectbox("Fixed maturity", list(RISK_FREE_MATURITIES), index=list(RISK_FREE_MATURITIES).index(s.rf_maturity), format_func=lambda m: f"{m}Y")
        fallback = c4.selectbox("Missing years", list(RiskFreeFallback), index=list(RiskFreeFallback).index(s.rf_fallback),
                                format_func=lambda f: {"carry_forward": "Carry forward (disclosed)", "unavailable": "Mark ratios unavailable", "zero": "Use 0% (disclosed)"}[f.value])
        c1, c2, c3 = st.columns(3)
        freq = c1.selectbox("Return frequency for risk", list(ReturnFrequency), index=list(ReturnFrequency).index(s.return_frequency), format_func=lambda f: f.value.title())
        conf = c2.select_slider("VaR / CVaR confidence", options=[0.9, 0.95, 0.975, 0.99], value=s.var_confidence, format_func=lambda v: f"{v:.1%}")
        min_obs = c3.number_input("Minimum observations", min_value=2, max_value=1000, value=int(s.min_observations))
        apply = st.form_submit_button("Apply & re-analyze", type="primary", icon=":material/refresh:")
    if apply:
        new = AnalysisSettings(
            accounting_mode=mode, cost_basis_method=cost, calendar_mode=cal, max_carry_forward_days=None if unlimited else int(limit), stale_after_days=int(stale),
            use_transaction_prices=use_tx, valuation_end=end, rf_country=country if countries else None, rf_mode=rf_mode, rf_maturity=maturity, rf_fallback=fallback,
            return_frequency=freq, var_confidence=conf, min_observations=int(min_obs), target_policy=target,
        )
        inputs = st.session_state.get(state.K_ACTIVE_INPUTS)
        if inputs is None:
            st.session_state[state.K_SETTINGS] = new
            st.success("Settings saved; they apply to the next analysis.")
        else:
            state.run_analysis(inputs, new)
            state.flash("Settings applied — analysis recalculated.")
            st.rerun()
    if a is not None:
        st.caption(f"Effective accounting mode of the current analysis: **{a.mode.value.replace('_', ' ')}**. {ACCOUNTING_HELP[a.mode]}")


def _templates_tab() -> None:
    files = _static_downloads()
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, ui.card():
        st.markdown("##### Blank template")
        st.caption("Four sheets, exact headers, formats, drop-downs and validation; append rows freely.")
        st.download_button("AssetAlchemy_template.xlsx", files["blank"], "AssetAlchemy_template.xlsx", XLSX, icon=":material/table_view:", on_click="ignore", width="stretch")
    with c2, ui.card():
        st.markdown("##### Demonstration workbook")
        st.caption("Populated with clearly labeled synthetic data (8 years, 5 ETFs, 3 brokers).")
        st.download_button("AssetAlchemy_demo.xlsx", files["demo"], "AssetAlchemy_demo.xlsx", XLSX, icon=":material/science:", on_click="ignore", width="stretch")
    with c3, ui.card():
        st.markdown("##### CSV templates")
        st.caption("One header-only CSV per dataset (incl. optional Cash_Movements).")
        st.download_button("AssetAlchemy_csv_templates.zip", files["zip"], "AssetAlchemy_csv_templates.zip", "application/zip", icon=":material/folder_zip:", on_click="ignore", width="stretch")
    st.download_button("Template incl. optional Cash_Movements sheet", files["cash"], "AssetAlchemy_template_with_cash.xlsx", XLSX, icon=":material/account_balance:", on_click="ignore")
    st.markdown("#### Schema reference")
    for spec in list(CORE_SPECS) + [CASH]:
        with st.expander(f"{spec.sheet_name}" + (" (optional)" if spec.optional_dataset else ""), icon=":material/view_column:"):
            st.caption(spec.title)
            st.dataframe(pd.DataFrame([{"Column": chr(65 + i), "Header": c.header, "Type": c.kind, "Required": "yes" if c.required else "", "Description": c.description}
                                       for i, c in enumerate(spec.columns)]), hide_index=True)


def _export_tab() -> None:
    a = state.current()
    if a is None:
        st.info("Run an analysis to enable exports.")
        return
    items = [
        ("analysis", "Complete analysis workbook", "AssetAlchemy_analysis.xlsx", XLSX, "Summary, holdings, daily portfolio, annual/multiannual returns, risk, allocation, transactions, findings, methodology."),
        ("inputs", "Normalized input data", "AssetAlchemy_normalized_inputs.xlsx", XLSX, "Instruments, transactions, prices, rates, targets and cash as imported and validated."),
        ("positions", "Daily position snapshots", "daily_positions.csv", "text/csv", "date | instrument | quantity | price | market value | weight | cost basis | flows | P&L | returns."),
        ("Daily_Portfolio", "Daily portfolio snapshots", "daily_portfolio.csv", "text/csv", "Value, cash, flows, invested capital, P&L, TWR index, drawdown."),
        ("Holdings", "Holdings", "holdings.csv", "text/csv", "Current and closed positions with cost basis and P&L."),
        ("Multiannual", "Annual & multiannual returns", "multiannual.csv", "text/csv", "Calendar and trailing 1/3/5-year windows for portfolio and instruments."),
        ("Risk_Statistics", "Risk statistics", "risk_statistics.csv", "text/csv", "Since-inception statistics per series."),
        ("Allocation", "Allocation vs targets", "allocation.csv", "text/csv", "Current weights, targets, bands and deviations."),
        ("Validation_Findings", "Validation findings", "validation_findings.csv", "text/csv", "All findings with affected rows."),
    ]
    for kind, label, name, mime, desc in items:
        c1, c2 = st.columns([1.3, 3], vertical_alignment="center")
        with c1:
            st.download_button(label, data=lambda k=kind: _export(k, a.analysis_id, a), file_name=name, mime=mime, icon=":material/download:", on_click="ignore", width="stretch", key=f"exp-{kind}")
        with c2:
            st.caption(desc)


def _methodology_tab() -> None:
    a = state.current_any()
    if a is None:
        st.info("Run an analysis to see the conventions applied to your data.")
        return
    st.markdown("#### Conventions applied to the current analysis")
    for line in a.disclosures:
        st.markdown(f"- {line}")
    rf_notes = a.rf.disclosures()
    if rf_notes:
        st.markdown("#### Risk-free fallbacks used")
        for line in rf_notes:
            st.markdown(f"- {line}")
    st.caption("Full methodology: see README.md › Calculation methodology.")


def render() -> None:
    ui.page_header("Data & Settings", "Import, validate and analyze; configure conventions; download templates and exports.", state.current())
    tabs = st.tabs(["Import", "Analysis settings", "Templates", "Export", "Methodology"])
    with tabs[0]:
        _import_tab()
    with tabs[1]:
        _settings_tab()
    with tabs[2]:
        _templates_tab()
    with tabs[3]:
        _export_tab()
    with tabs[4]:
        _methodology_tab()
