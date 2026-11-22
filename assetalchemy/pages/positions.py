from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.pages._common import clip, colors_by_id
from assetalchemy.ui import charts, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG
from assetalchemy.ui.theme import BRAND, TARGET

SOURCE = {2: "Market price", 1: "Execution price", 0: "Carried forward", -1: "Unavailable"}


def _sparklines(a, ids: list[str], days: int = 120) -> dict[str, list[float]]:
    out = {}
    for iid in ids:
        if iid in a.instrument_index.columns:
            s = a.instrument_index[iid].dropna().tail(days)
            out[iid] = s.iloc[:: max(1, len(s) // 40)].round(4).tolist()
    return out


def _detail(a, iid: str, start, end) -> None:
    name = a.name(iid)
    h = a.holdings.set_index("instrument_id").loc[iid]
    trades = a.transactions[a.transactions["instrument_id"] == iid].sort_values(["date", "txn_id"])
    color = colors_by_id(a).get(iid, BRAND)
    pos = a.stats(iid, start, end, None, "position")
    mkt = a.stats(iid, start, end, None, "instrument") if iid in a.priced_ids else {}
    st.markdown(f"### {name}")
    st.caption(f"ISIN {h['isin'] or '—'} · {h['status']} · brokers: {h['brokers']} · first trade {fmt.date(h['first_trade'])}")
    ui.kpi_row([
        dict(label="Quantity", value=fmt.qty(h["quantity"])),
        dict(label="Market value", value=fmt.eur(h["market_value"]), help=f"Price {fmt.eur(h['price'], 2)} ({SOURCE.get(h['price_source'], '—')}, last observation {fmt.date(h['price_date'])})."),
        dict(label="Average cost", value=fmt.eur(h["avg_cost"], 2), delta=None if pd.isna(h["avg_cost"]) else fmt.pct(h["price"] / h["avg_cost"] - 1, 1, sign=True).replace("−", "-"), delta_color="normal",
             help="Remaining cost basis ÷ quantity (fees capitalized). Delta: latest price vs average cost."),
        dict(label="Unrealized P&L", value=fmt.eur(h["unrealized_pnl"], sign=True)),
        dict(label="Realized P&L", value=fmt.eur(h["realized_pnl"], sign=True)),
        dict(label="Position TWR (period)", value=fmt.pct(pos["return"], 2, sign=True), help="Time-weighted return of your holding in the selected period."),
        dict(label="Price volatility", value=fmt.pct(mkt.get("volatility"), 1), help="Annualized volatility of the instrument's market price returns in the selected period."),
        dict(label="Price max drawdown", value=fmt.pct(mkt.get("max_drawdown"), 1)),
    ])
    tabs = st.tabs(["Price & trades", "Quantity", "Value vs. cost", "Transactions trace", "Risk"])
    with tabs[0]:
        price = clip(a.prices.observed[iid].dropna(), start, end) if iid in a.prices.observed else pd.Series(dtype=float)
        avg = trades.set_index("date")["avg_cost_after"].groupby(level=0).last()
        avg = avg.reindex(price.index.union(avg.index)).ffill() if not price.empty else avg
        st.plotly_chart(charts.price_with_trades(price, clip(trades.set_index("date"), start, end).reset_index(), clip(avg, start, end), color), config=CONFIG, key=f"pos-price-{iid}")
        st.caption("Observed market prices (gaps are not interpolated); triangles mark executions at their transaction prices; dotted: average cost after each trade.")
    with tabs[1]:
        q = clip(a.state.quantity[iid], start, end)
        st.plotly_chart(charts.step(q, "Quantity", color, y_format=",.4f"), config=CONFIG, key=f"pos-qty-{iid}")
    with tabs[2]:
        mv = clip(a.state.market_value[iid], start, end)
        cb = clip(a.state.cost_basis[iid], start, end)
        st.plotly_chart(charts.lines({"Market value": mv, "Cost basis": cb}, {"Market value": color, "Cost basis": TARGET}, y_format="~s", hover="€%{y:,.0f}", baseline=None, height=300), config=CONFIG, key=f"pos-mv-{iid}")
    with tabs[3]:
        trace = trades[["date", "txn_id", "source_row", "broker", "action", "quantity", "signed_quantity", "price", "amount", "fee", "quantity_after", "avg_cost_after", "cost_basis_after", "realized_pnl"]]
        st.dataframe(trace, hide_index=True, column_config={
            "date": tables.date("Date"), "txn_id": tables.number("#", "%d"), "source_row": tables.number("Sheet row", "%d", "Row in the Transactions sheet"),
            "broker": "Broker", "action": "Action", "quantity": tables.quantity("Quantity"), "signed_quantity": tables.quantity("Δ portfolio qty", "Transfers do not change portfolio quantity"),
            "price": tables.eur("Price"), "amount": tables.eur("Amount"), "fee": tables.eur("Fee"), "quantity_after": tables.quantity("Qty after"),
            "avg_cost_after": tables.eur("Avg cost after"), "cost_basis_after": tables.eur("Cost basis after"), "realized_pnl": tables.eur("Realized P&L")})
        final = trades["quantity_after"].iloc[-1] if not trades.empty else 0.0
        st.caption(f"Running quantity reconciles to the position: {fmt.qty(final)} = Σ buys − Σ sells; transfer rows (Δ = 0) only move holdings between brokers.")
        ui.dataframe_download(trace, f"trace_{iid}.csv", key=f"dl-trace-{iid}")
    with tabs[4]:
        rows = [{"Series": "Position (your TWR)", **{k: pos.get(k) for k in ("return", "annualized_return", "volatility", "sharpe", "max_drawdown", "var", "cvar", "observations")}}]
        if mkt:
            rows.append({"Series": "Instrument price", **{k: mkt.get(k) for k in ("return", "annualized_return", "volatility", "sharpe", "max_drawdown", "var", "cvar", "observations")}})
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "return": tables.pct("Return"), "annualized_return": tables.pct("Annualized"), "volatility": tables.pct("Volatility"), "sharpe": tables.number("Sharpe"),
            "max_drawdown": tables.pct("Max DD"), "var": tables.pct(f"VaR {a.settings.var_confidence:.0%}"), "cvar": tables.pct("CVaR"), "observations": tables.number("Obs.", "%d")})


def render() -> None:
    a = ui.require_analysis()
    start, end, label = state.selected_range(a)
    ui.page_header("Positions", "Holdings, cost basis and P&L — click a row for the instrument detail view.", a, label, start, end)
    h = a.holdings.copy()

    open_h = h[h["status"] == "Open"]
    ui.kpi_row([
        dict(label="Open positions", value=str(len(open_h)), help=f"{len(h) - len(open_h)} closed positions retained for history."),
        dict(label="Market value", value=fmt.eur(open_h["market_value"].sum())),
        dict(label="Unrealized P&L", value=fmt.eur(open_h["unrealized_pnl"].sum(), sign=True)),
        dict(label="Realized P&L + income", value=fmt.eur(h["realized_pnl"].sum() + h["income"].sum(), sign=True)),
    ])

    with ui.card():
        c1, c2, c3 = st.columns([2, 1.2, 2], vertical_alignment="bottom")
        with c1:
            query = st.text_input("Search", placeholder="Name or ISIN", key="pos-search", icon=":material/search:")
        with c2:
            status = st.segmented_control("Status", ["Open", "Closed", "All"], default="Open", key="pos-status", required=True)
        with c3:
            brokers = sorted({b for s in h["brokers"] for b in s.split(", ") if b})
            pick = st.multiselect("Broker", brokers, key="pos-brokers", placeholder="All brokers")
        view = h
        if status != "All":
            view = view[view["status"] == status]
        if query:
            q = query.lower()
            view = view[view["name"].str.lower().str.contains(q, regex=False) | view["instrument_id"].str.lower().str.contains(q, regex=False)]
        if pick:
            view = view[view["brokers"].map(lambda s: any(b in s.split(", ") for b in pick))]
        view = view.reset_index(drop=True)
        spark = _sparklines(a, list(view["instrument_id"]))
        view["trend"] = view["instrument_id"].map(lambda i: spark.get(i, []))
        view["source"] = view["price_source"].map(SOURCE)
        cols = ["name", "isin", "quantity", "price", "trend", "market_value", "weight", "avg_cost", "cost_basis", "unrealized_pnl", "unrealized_pct", "realized_pnl", "income", "total_pnl", "twr", "contribution", "price_date", "source", "brokers"]
        event = st.dataframe(
            view[cols], hide_index=True, on_select="rerun", selection_mode="single-row", key="holdings-table", height="auto",
            column_config={
                "name": tables.text("Instrument", width="medium"), "isin": "ISIN", "quantity": tables.quantity(), "price": tables.eur("Latest price"),
                "trend": st.column_config.LineChartColumn("Price · 120d", width="small"), "market_value": tables.eur("Market value"),
                "weight": tables.weight_bar("Weight"), "avg_cost": tables.eur("Avg cost", "Remaining cost basis per unit (fees capitalized)"),
                "cost_basis": tables.eur("Cost basis", "Remaining cost basis — not cumulative purchases"), "unrealized_pnl": tables.eur("Unrealized"),
                "unrealized_pct": tables.pct("Unrealized %"), "realized_pnl": tables.eur("Realized"), "income": tables.eur("Distributions"),
                "total_pnl": tables.eur("Total P&L", "Realized + unrealized + distributions − expenses since inception"),
                "twr": tables.pct("Position TWR", "Time-weighted return of the holding since its first trade"),
                "contribution": tables.pct("Contribution", "Carino-linked contribution to portfolio TWR since inception"),
                "price_date": tables.date("Price date"), "source": "Price source", "brokers": "Brokers",
            },
        )
        with st.container(horizontal=True):
            ui.dataframe_download(view[cols[:4] + cols[5:]], "holdings.csv", "Export holdings", key="dl-holdings")
            with st.popover("Holdings by broker", icon=":material/account_balance:"):
                bh = a.broker_holdings
                st.dataframe(bh[["broker", "name", "quantity", "market_value", "reconcilable"]], hide_index=True, column_config={
                    "broker": "Broker", "name": "Instrument", "quantity": tables.quantity(), "market_value": tables.eur("Value"),
                    "reconcilable": st.column_config.CheckboxColumn("Reconciled", help="False when transfer legs are missing quantities")})

    selected = event.selection.rows if event and hasattr(event, "selection") else []
    ids = list(h["instrument_id"])
    if selected:
        st.session_state[state.K_FOCUS] = view.iloc[selected[0]]["instrument_id"]
    focus = st.session_state.get(state.K_FOCUS)
    if focus not in ids:
        focus = ids[0]
    with ui.card():
        choice = st.selectbox("Instrument detail", ids, index=ids.index(focus), format_func=a.name, key=f"pos-focus-{focus}")
        st.session_state[state.K_FOCUS] = choice
        _detail(a, choice, start, end)
