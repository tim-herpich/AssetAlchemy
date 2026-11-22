from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.models import PORTFOLIO_ID
from assetalchemy.pages._common import (
    PORTFOLIO_LABEL,
    colors_by_name,
    entity_options,
    rebased,
)
from assetalchemy.ui import charts, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG

BASIS = {"Price return": "instrument", "Position TWR": "position"}


def _kind(eid: str, basis: str) -> str:
    return "portfolio" if eid == PORTFOLIO_ID else basis


def render() -> None:
    a = ui.require_analysis()
    start, end, label = state.selected_range(a)
    ui.page_header(
        "Performance",
        "Time-weighted performance of the portfolio, positions and instruments.",
        a,
        label,
        start,
        end,
    )

    options = entity_options(a)
    default = [PORTFOLIO_LABEL] + [a.name(i) for i in a.current_ids[:3]]
    with ui.card():
        c1, c2, c3 = st.columns([3, 1.5, 1.5], vertical_alignment="bottom")
        with c1:
            names = state.persistent_multiselect(
                "Compare",
                list(options),
                "perf_entities",
                default,
                placeholder="Select portfolio or instruments",
            )
        with c2:
            basis_label = state.persistent_choice(
                st.segmented_control,
                "Instrument basis",
                list(BASIS),
                "perf_basis",
                "Price return",
                help="Price return: market performance of the instrument itself. Position TWR: your holding incl. trade prices, fees and distributions.",
            )
        with c3:
            view = state.persistent_choice(
                st.segmented_control,
                "View",
                ["Cumulative", "Rebased 100"],
                "perf_view",
                "Cumulative",
            )
        basis = BASIS[basis_label]
        pairs = [
            (n, options[n])
            for n in names
            if not (
                basis == "position"
                and options[n] != PORTFOLIO_ID
                and options[n] not in a.held_ids
            )
        ]
        names, ids = [p[0] for p in pairs], [p[1] for p in pairs]
        colors = colors_by_name(a)
        series = {}
        for n, eid in zip(names, ids):
            kind = _kind(eid, basis)
            if kind == "position" and eid not in a.held_ids:
                continue
            e = a.entity(eid, kind)
            if e.index.empty:
                continue
            r = rebased(e.index, start, end)
            series[n] = r if view == "Cumulative" else (1 + r) * 100
        if series:
            fig = charts.lines(
                series,
                colors,
                y_format=".0%" if view == "Cumulative" else ",.0f",
                hover="%{y:.2%}" if view == "Cumulative" else "%{y:,.1f}",
                baseline=0.0 if view == "Cumulative" else 100.0,
                height=380,
                widths={PORTFOLIO_LABEL: 2.6},
            )
            st.plotly_chart(fig, config=CONFIG, key="perf-main")
            st.caption(
                "Each series is rebased to the last valuation before the period start (or its own first observation if later). Gaps mark missing observations."
            )
        else:
            st.info("Select at least one series with data in this period.")

    tabs = st.tabs(
        [
            "Comparison",
            "Calendar years",
            "Monthly heatmap",
            "Rolling",
            "Contribution",
            "Daily returns",
        ]
    )
    with tabs[0]:
        rows = []
        for n, eid in zip(names, ids):
            kind = _kind(eid, basis)
            if kind == "position" and eid not in a.held_ids:
                continue
            s = a.stats(eid, start, end, None, kind)
            rows.append(
                {
                    "name": n,
                    "return": s["return"],
                    "annualized_return": s["annualized_return"],
                    "volatility": s["volatility"],
                    "sharpe": s["sharpe"],
                    "sortino": s["sortino"],
                    "max_drawdown": s["max_drawdown"],
                    "calmar": s["calmar"],
                    "best": s["best"],
                    "worst": s["worst"],
                    "observations": s["observations"],
                    "rf": s["rf_label"],
                }
            )
        table = pd.DataFrame(rows)
        ui.section(
            "Selected period",
            f"{label}: statistics for every selected series. Unavailable values (—) need more history or a defined denominator.",
        )
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "name": "Series",
                "return": tables.pct("Return"),
                "annualized_return": tables.pct("Annualized"),
                "volatility": tables.pct("Volatility"),
                "sharpe": tables.number("Sharpe"),
                "sortino": tables.number("Sortino"),
                "max_drawdown": tables.pct("Max DD"),
                "calmar": tables.number("Calmar"),
                "best": tables.pct("Best period"),
                "worst": tables.pct("Worst period"),
                "observations": tables.number("Obs.", "%d"),
                "rf": "Risk-free used",
            },
        )
        ui.section(
            "Trailing 1 / 3 / 5 years",
            "Ending on the last valuation date. Windows longer than the available history are marked.",
        )
        trailing = (
            a.periods(ids, horizons=(1, 3, 5), calendar=False, kind=basis)
            if ids
            else pd.DataFrame()
        )
        if not trailing.empty:
            t = trailing.copy()
            t["name"] = t["entity_id"].map(
                lambda i: PORTFOLIO_LABEL if i == PORTFOLIO_ID else a.name(i)
            )
            pivot = t.pivot_table(
                index="name",
                columns="label",
                values="annualized_return",
                aggfunc="first",
            ).reindex(columns=["Trailing 1Y", "Trailing 3Y", "Trailing 5Y"])
            st.dataframe(
                pivot, column_config={c: tables.pct(c + " p.a.") for c in pivot.columns}
            )

    with tabs[1]:
        cal = (
            a.periods(ids, horizons=(1,), trailing=False, kind=basis)
            if ids
            else pd.DataFrame()
        )
        if cal.empty:
            st.info("No calendar-year data for the selection.")
        else:
            cal = cal.assign(
                name=cal["entity_id"].map(
                    lambda i: PORTFOLIO_LABEL if i == PORTFOLIO_ID else a.name(i)
                )
            )
            st.plotly_chart(
                charts.grouped_bars(cal, "label", "return", "name", colors),
                config=CONFIG,
                key="perf-annual",
            )
            pivot = cal.pivot_table(
                index="label", columns="name", values="return", aggfunc="first"
            )
            status = cal[cal["entity_id"] == ids[0]].set_index("label")["status"]
            pivot.insert(0, "Status", status.reindex(pivot.index))
            st.dataframe(
                pivot,
                column_config={
                    c: tables.pct(c) for c in pivot.columns if c != "Status"
                },
            )
            st.caption(
                "First and current years are partial when the history starts or ends inside the year; their returns are not annualized."
            )

    with tabs[2]:
        choice = st.selectbox(
            "Series", names or [PORTFOLIO_LABEL], key="perf-heat-entity"
        )
        eid = options.get(choice, PORTFOLIO_ID)
        table = a.monthly(eid, _kind(eid, basis))
        if table.empty:
            st.info("No monthly returns available.")
        else:
            st.plotly_chart(
                charts.monthly_heatmap(table), config=CONFIG, key="perf-heatmap"
            )
            st.caption(
                "Monthly time-weighted returns in %. Teal = gain, rust = loss; the sign is printed in every cell."
            )

    with tabs[3]:
        years = st.segmented_control(
            "Window",
            [1, 3, 5],
            default=1,
            format_func=lambda y: f"{y}Y",
            key="perf-roll-window",
            required=True,
        )
        roll = {}
        for n, eid in zip(names, ids):
            kind = _kind(eid, basis)
            if kind == "position" and eid not in a.held_ids:
                continue
            r = a.rolling(eid, years, kind)["annualized_return"].dropna()
            if not r.empty:
                roll[n] = r
        if roll:
            st.plotly_chart(
                charts.lines(roll, colors, height=340),
                config=CONFIG,
                key="perf-rolling",
            )
            st.caption(
                f"Annualized return over trailing {years}-year windows; plotted only where a full window of history exists."
            )
        else:
            st.info(f"Not enough history for {years}-year rolling windows.")

    with tabs[4]:
        c = a.contributions(start, end)
        if c.empty:
            st.info("No contributions in this period.")
        else:
            l, r = st.columns([3, 2], gap="medium")
            with l:
                st.plotly_chart(
                    charts.contribution_bars(c), config=CONFIG, key="perf-contrib"
                )
            with r:
                total = a.summary(start, end)["twr"]
                st.metric(
                    "Portfolio TWR",
                    fmt.pct(total, 2, sign=True),
                    help="Sum of linked contributions.",
                )
                st.dataframe(
                    c[["name", "contribution", "pnl"]],
                    hide_index=True,
                    column_config={
                        "name": "Instrument",
                        "contribution": tables.pct("Contribution"),
                        "pnl": tables.eur("P&L (EUR)"),
                    },
                )
            st.caption(
                "Daily contribution = position P&L ÷ portfolio capital at the start of the day; linked across days with Carino factors so contributions sum to the geometric TWR."
            )

    with tabs[5]:
        r = a.frame["return"]
        r = r[(r.index >= start) & (r.index <= end)].dropna()
        if r.empty:
            st.info("No daily returns in this period.")
        else:
            st.plotly_chart(charts.daily_returns(r), config=CONFIG, key="perf-daily")
            s = a.stats(PORTFOLIO_ID, start, end)
            ui.kpi_row(
                [
                    dict(label="Best day", value=fmt.pct(s["best"], 2, sign=True)),
                    dict(label="Worst day", value=fmt.pct(s["worst"], 2, sign=True)),
                    dict(label="Positive days", value=fmt.pct(s["positive_share"], 0)),
                    dict(label="Observations", value=f"{s['observations']:,}"),
                ]
            )
