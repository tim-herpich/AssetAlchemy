from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.models import PORTFOLIO_ID, Severity
from assetalchemy.pages._common import PORTFOLIO_LABEL, colors_by_id, rebased
from assetalchemy.ui import charts, nav, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG
from assetalchemy.ui.theme import BRAND, LOSS


def _d(x, f) -> str | None:
    """Metric delta text with an ASCII minus (Streamlit colors deltas by their leading sign)."""
    return None if x is None or pd.isna(x) else f(x).replace("−", "-")


def _alerts(a) -> list[tuple[str, str, str]]:
    items = []
    for f in a.findings.items:
        if f.severity in (Severity.ERROR, Severity.WARNING):
            items.append((str(f.severity), f.category, f.message))
    snap, year = a.allocation()
    if year is not None and not snap.empty:
        for _, r in snap[snap["status"].isin(["Above band", "Below band"])].iterrows():
            items.append(("warning", f"Allocation: {r['name']}", f"{fmt.pct(r['weight'], 1)} vs target {fmt.pct(r['target_weight'], 1)} ({fmt.pp(r['deviation'])}) — {r['status'].lower()}."))
    stale = int(a.frame["stale_positions"].iloc[-1])
    if stale:
        items.append(("warning", "Stale valuation", f"{stale} position(s) are valued with prices older than {a.settings.stale_after_days} days."))
    order = {"error": 0, "warning": 1, "info": 2}
    return sorted(items, key=lambda x: order[x[0]])


def render() -> None:
    a = ui.require_analysis()
    start, end, label = state.selected_range(a)
    ui.page_header("Overview", "Value, returns and risk of the whole portfolio at a glance.", a, label, start, end)
    s = a.summary(start, end)
    if not s:
        st.info("No valuation dates fall into the selected period.")
        return
    mwr = s["mwr"]
    sleeve = a.mode.value == "securities"
    invested_help = (
        "Capital deployed into securities: purchases incl. fees minus net sale proceeds (securities-sleeve mode — not necessarily external deposits)."
        if sleeve else "External contributions minus withdrawals."
    )
    ui.kpi_row([
        dict(label="Portfolio value", value=fmt.eur(s["value"]), delta=_d(s["range_pnl"], lambda v: fmt.eur(v, sign=True)), chart=s["spark_value"],
             help="Market value of all positions (plus modeled cash) on the last valuation date. Delta: investment gain over the selected period (flows excluded)."),
        dict(label="Net invested capital", value=fmt.eur(s["net_invested"]), help=invested_help),
        dict(label="Total gain / loss", value=fmt.eur(s["total_pnl"], sign=True), delta=_d(s["total_pnl"] / s["net_invested"] if s["net_invested"] > 0 else None, lambda v: fmt.pct(v, 1, sign=True)),
             help="Realized + unrealized P&L + distributions − expenses since inception (value-based, reconciled). Delta relative to net invested capital."),
        dict(label=f"TWR · {label}", value=fmt.pct(s["twr"], 2, sign=True), delta=_d(s["twr_annualized"], lambda v: fmt.pct(v, 2, sign=True) + " p.a."), chart=s["spark_twr"],
             help="Time-weighted return, chain-linked daily; neutralizes the timing and size of flows. Annualized only for periods of at least one year."),
        dict(label="Money-weighted (XIRR)", value=fmt.pct(mwr.rate, 2, sign=True) + (" p.a." if mwr.rate is not None else ""),
             help=f"Internal rate of return of the dated flows with start value and end value (Actual/365, annualized). Status: {mwr.status}."),
        dict(label=f"Year to date {a.as_of.year}", value=fmt.pct(s["ytd"], 2, sign=True), help="Time-weighted return since the last valuation of the previous year."),
        dict(label="Volatility (ann.)", value=fmt.pct(s["volatility"], 1), help=f"Sample standard deviation of {a.prices.frequency.value} returns × √{a.ppy} over the selected period."),
        dict(label="Max drawdown", value=fmt.pct(s["max_drawdown"], 1), help="Largest peak-to-trough decline of the TWR index within the selected period."),
    ])

    st.space("small")
    left, right = st.columns([2, 1], gap="medium")
    frame = a.frame[(a.frame.index >= start) & (a.frame.index <= end)]
    with left, ui.card():
        ui.section("Portfolio value vs. capital", "Market value against cumulative net invested capital. Drag to zoom, double-click to reset.")
        st.plotly_chart(charts.value_vs_invested(frame, show_cash=not sleeve), config=CONFIG, key="ov-value")
    with right, ui.card():
        ui.section("Current allocation", f"By market value on {fmt.date(a.as_of)}")
        h = a.holdings[a.holdings["status"] == "Open"]
        cmap = colors_by_id(a)
        labels, values, colors = list(h["name"]), list(h["market_value"]), [cmap[i] for i in h["instrument_id"]]
        if not sleeve and s["cash"] > 0:
            labels.append("Cash"), values.append(s["cash"]), colors.append("#9AA3A7")
        st.plotly_chart(charts.donut(labels, values, colors, f"<b>{fmt.eur(sum(values), compact=True)}</b><br><span style='font-size:11px'>{len(h)} positions</span>"), config=CONFIG, key="ov-donut")

    left, right = st.columns(2, gap="medium")
    with left, ui.card():
        ui.section("Cumulative time-weighted return", "Within the selected period, with drawdown from the running peak.")
        twr = rebased(a.frame["twr_index"], start, end)
        st.plotly_chart(charts.lines({PORTFOLIO_LABEL: twr}, {PORTFOLIO_LABEL: BRAND}, height=250), config=CONFIG, key="ov-twr")
        dd, _ = a.drawdowns(PORTFOLIO_ID, start, end)
        st.plotly_chart(charts.drawdown({"Drawdown": dd}, {"Drawdown": LOSS}, height=150), config=CONFIG, key="ov-dd")
    with right, ui.card():
        ui.section("Contributors", "Carino-linked contribution to the period's TWR (sums exactly to the portfolio return).")
        c = a.contributions(start, end)
        if c.empty:
            st.caption("No contributions in this period.")
        else:
            show = pd.concat([c.head(5), c.tail(5)]).drop_duplicates("instrument_id")
            st.plotly_chart(charts.contribution_bars(show, height=380), config=CONFIG, key="ov-contrib")

    left, right = st.columns([3, 2], gap="medium")
    with left, ui.card():
        ui.section("Recent transactions")
        t = a.transactions.sort_values(["date", "txn_id"], ascending=False).head(8)
        st.dataframe(
            t[["date", "action", "name", "broker", "quantity", "amount", "fee"]], hide_index=True,
            column_config={"date": tables.date("Date"), "action": tables.text("Action", width="small"), "name": tables.text("Instrument", width="medium"), "broker": "Broker",
                           "quantity": tables.quantity(), "amount": tables.eur("Amount"), "fee": tables.eur("Fee")},
        )
        nav.link("transactions", "Open transaction explorer", icon=":material/arrow_forward:")
    with right, ui.card():
        ui.section("Alerts", "Data quality, stale prices and tolerance breaches.")
        ui.alerts(_alerts(a), limit=6)
        nav.link("data_quality", "Review all findings", icon=":material/arrow_forward:")

    ui.disclosure(a.disclosures)
