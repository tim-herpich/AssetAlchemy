from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.models import PORTFOLIO_ID
from assetalchemy.pages._common import PORTFOLIO_LABEL, colors_by_name, entity_options
from assetalchemy.ui import charts, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG

METRICS = {"Annualized return": ("annualized_return", ".0%", "%{y:.2%}"), "Volatility": ("volatility", ".0%", "%{y:.2%}"), "Sharpe ratio": ("sharpe", ".2f", "%{y:.2f}")}


def _name(a, eid: str) -> str:
    return PORTFOLIO_LABEL if eid == PORTFOLIO_ID else a.name(eid)


def render() -> None:
    a = ui.require_analysis()
    start, end, label = state.selected_range(a)
    ui.page_header("Rolling & Multiannual", "One period engine for 1-, 3-, 5-year and custom horizons — calendar, trailing and rolling.", a, label, start, end)
    span = (a.as_of - a.inception).days / 365.25
    horizons = [h for h in (1, 3, 5, 10) if h <= max(span, 1)]
    options = entity_options(a)
    with ui.card():
        c1, c2, c3 = st.columns([1.2, 2.3, 3], vertical_alignment="bottom")
        with c1:
            n = state.persistent_choice(st.segmented_control, "Horizon", horizons, "roll_h", 3 if 3 in horizons else horizons[-1], format_func=lambda y: f"{y}Y")
        with c2:
            metric = state.persistent_choice(st.segmented_control, "Metric", list(METRICS), "roll_metric", "Annualized return")
        with c3:
            names = state.persistent_multiselect("Series", list(options), "roll_entities", [PORTFOLIO_LABEL] + [a.name(i) for i in a.current_ids[:2]])
        ids = [options[x] for x in names]
        col, yfmt, hover = METRICS[metric]
        series = {}
        for x, eid in zip(names, ids):
            r = a.rolling(eid, n)[col].dropna()
            r = r[(r.index >= start) & (r.index <= end)]
            if not r.empty:
                series[x] = r
        if series:
            st.plotly_chart(charts.lines(series, colors_by_name(a), y_format=yfmt, hover=hover, height=360, widths={PORTFOLIO_LABEL: 2.6}), config=CONFIG, key="roll-chart")
            st.caption(f"Each point summarizes the trailing {n}-year window ending on that date; shown only where the full window is available. "
                       f"Risk-free rate for Sharpe: {'the ' + str(a.rf.maturity_for(n)) + 'Y yield of the window start year' if a.settings.rf_mode.value == 'match_horizon' else str(a.settings.rf_maturity) + 'Y yield per year'}.")
        else:
            st.info(f"No series has a full {n}-year window in the selected period.")

    table = a.periods(ids, horizons=tuple(horizons)) if ids else pd.DataFrame()
    left, right = st.columns([3, 2], gap="medium")
    with left, ui.card():
        ui.section(f"{n}-year calendar windows", "Consecutive calendar years; first and current windows are flagged when incomplete.")
        if table.empty:
            st.caption("No data.")
        else:
            cal = table[(table["window_type"] == "calendar") & (table["period_years"] == n)].copy()
            cal["series"] = cal["entity_id"].map(lambda i: _name(a, i))
            value = "annualized_return" if col == "annualized_return" and n > 1 else ("return" if col == "annualized_return" else col)
            pivot = cal.pivot_table(index="label", columns="series", values=value, aggfunc="first")
            status = cal.drop_duplicates("label").set_index("label")["status"]
            pivot.insert(0, "Status", status.reindex(pivot.index))
            pivot = pivot.rename_axis(index="Window", columns=None)
            fmt_col = tables.pct if col != "sharpe" else (lambda c: tables.number(c))
            st.dataframe(pivot.iloc[::-1], column_config={c: fmt_col(c) for c in pivot.columns if c != "Status"})
            st.caption("Values are annualized for multi-year windows." if n > 1 else "Calendar-year total returns.")
    with right, ui.card():
        ui.section("Trailing summary", f"Annualized, ending {fmt.date(a.as_of)}.")
        if not table.empty:
            tr = table[table["window_type"] == "trailing"].copy()
            tr["series"] = tr["entity_id"].map(lambda i: _name(a, i))
            out = tr.pivot_table(index="series", columns="label", values="annualized_return", aggfunc="first")
            out = out.reindex(columns=[f"Trailing {h}Y" for h in horizons if f"Trailing {h}Y" in out.columns])
            inception = {x: a.stats(i, a.inception if i == PORTFOLIO_ID else a.entity(i).inception, a.as_of) for x, i in zip(names, ids)}
            out["Since inception"] = [inception[x]["annualized_return"] if inception[x]["annualized_return"] is not None else inception[x]["return"] for x in out.index]
            out = out.rename_axis(index="Series", columns=None)
            st.dataframe(out, column_config={c: tables.pct(c) for c in out.columns})
            st.caption("“—”: the series does not cover the full window. Since inception is annualized when ≥ 1 year.")

    with ui.card():
        ui.section("Full period table", "Every window with return, risk and risk-adjusted metrics (exportable).")
        if not table.empty:
            show = table.assign(series=table["entity_id"].map(lambda i: _name(a, i)))
            cols = ["series", "window_type", "label", "period_years", "start_date", "end_date", "status", "return", "annualized_return", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "observations", "rf_label"]
            st.dataframe(show[cols], hide_index=True, height=320, column_config={
                "series": "Series", "window_type": "Type", "label": "Window", "period_years": tables.number("Years", "%g"), "start_date": tables.date("Base date"), "end_date": tables.date("End"),
                "status": "Status", "return": tables.pct("Return"), "annualized_return": tables.pct("Annualized"), "volatility": tables.pct("Volatility"),
                "sharpe": tables.number("Sharpe"), "sortino": tables.number("Sortino"), "max_drawdown": tables.pct("Max DD"), "calmar": tables.number("Calmar"),
                "observations": tables.number("Obs.", "%d"), "rf_label": "Risk-free"})
            ui.dataframe_download(show[cols], "multiannual.csv", key="dl-multi")

    with ui.card():
        ui.section("Custom period comparison", "Compare any two periods side by side for the selected series.")
        lo, hi = a.inception.date(), a.as_of.date()
        with st.form("roll-custom"):
            c1, c2 = st.columns(2)
            p1 = c1.date_input("Period A", value=(max(lo, (a.as_of - pd.DateOffset(years=2)).date()), (a.as_of - pd.DateOffset(years=1)).date()), min_value=lo, max_value=hi, format="YYYY-MM-DD")
            p2 = c2.date_input("Period B", value=((a.as_of - pd.DateOffset(years=1)).date(), hi), min_value=lo, max_value=hi, format="YYYY-MM-DD")
            go = st.form_submit_button("Compare periods", type="primary", icon=":material/compare_arrows:")
        if go and len(p1) == 2 and len(p2) == 2 and ids:
            frames = []
            for tag, (s, e) in (("A", p1), ("B", p2)):
                t = a.custom_period(ids, pd.Timestamp(s), pd.Timestamp(e))
                t.insert(0, "period", f"{tag}: {s:%Y-%m-%d} → {e:%Y-%m-%d}")
                frames.append(t)
            res = pd.concat(frames, ignore_index=True)
            res["name"] = res["entity_id"].map(lambda i: _name(a, i))
            st.dataframe(res[["period", "name", "return", "annualized_return", "volatility", "sharpe", "max_drawdown", "var", "observations", "complete"]], hide_index=True, column_config={
                "period": "Period", "name": "Series", "return": tables.pct("Return"), "annualized_return": tables.pct("Annualized"), "volatility": tables.pct("Volatility"),
                "sharpe": tables.number("Sharpe"), "max_drawdown": tables.pct("Max DD"), "var": tables.pct("VaR"), "observations": tables.number("Obs.", "%d"),
                "complete": st.column_config.CheckboxColumn("Full coverage")})
        elif go:
            st.warning("Choose a start and end date for both periods.")
