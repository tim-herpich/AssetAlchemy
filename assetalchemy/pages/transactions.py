from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from assetalchemy.pages._common import colors_by_id
from assetalchemy.ui import charts, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG

ACTIONS = ["Buy", "Sell", "Transfer", "Dividend"]


def render() -> None:
    a = ui.require_analysis()
    g_start, g_end, label = state.selected_range(a)
    ui.page_header("Transactions", "Every trade, transfer and distribution — traceable to the source row.", a, label, g_start, g_end)
    t = a.transactions.copy()

    with ui.card():
        c1, c2, c3, c4 = st.columns([2, 1.4, 1.8, 1.4], vertical_alignment="bottom")
        query = c1.text_input("Search", placeholder="Instrument, ISIN, broker, exchange", key="tx-search", icon=":material/search:")
        brokers = c2.multiselect("Broker", sorted(t["broker"].unique()), key="tx-brokers", placeholder="All")
        instruments = c3.multiselect("Instrument", sorted(t["instrument_id"].unique(), key=a.name), format_func=a.name, key="tx-instr", placeholder="All")
        actions = c4.multiselect("Action", ACTIONS, key="tx-actions", placeholder="All")
        c5, c6 = st.columns([1.4, 3], vertical_alignment="bottom")
        use_global = c5.toggle("Use global period", value=True, key="tx-global", help=f"Global period: {label}")
        if use_global:
            start, end = g_start, g_end
        else:
            lo, hi = t["date"].min().date(), max(t["date"].max(), a.as_of).date()
            rng = c6.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi, key="tx-range", format="YYYY-MM-DD")
            start, end = (pd.Timestamp(rng[0]), pd.Timestamp(rng[1])) if len(rng) == 2 else (pd.Timestamp(lo), pd.Timestamp(hi))
    view = t[(t["date"] >= start) & (t["date"] <= end)]
    if brokers:
        view = view[view["broker"].isin(brokers)]
    if instruments:
        view = view[view["instrument_id"].isin(instruments)]
    if actions:
        view = view[view["action"].isin(actions)]
    if query:
        q = query.lower()
        hay = (view["name"].fillna("") + " " + view["instrument_id"] + " " + view["broker"] + " " + view["exchange"].fillna("")).str.lower()
        view = view[hay.str.contains(q, regex=False)]

    buys, sells = view[view["action"] == "Buy"], view[view["action"] == "Sell"]
    volume = buys["amount"].sum() + sells["amount"].sum()
    fees = view["fee"].sum()
    ui.kpi_row([
        dict(label="Transactions", value=f"{len(view):,}", help=f"{len(buys)} buys · {len(sells)} sells · {(view['action'] == 'Transfer').sum()} transfers · {(view['action'] == 'Dividend').sum()} distributions"),
        dict(label="Gross purchases", value=fmt.eur(buys["amount"].sum())),
        dict(label="Gross sales", value=fmt.eur(sells["amount"].sum())),
        dict(label="Fees", value=fmt.eur(fees, 2), help=f"{fees / volume * 10_000:.1f} bps of traded volume" if volume else None),
        dict(label="Distributions (net)", value=fmt.eur((view.loc[view["action"] == "Dividend", "amount"] - view.loc[view["action"] == "Dividend", "fee"]).sum(), 2)),
    ], columns=5)

    tabs = st.tabs(["Explorer", "Monthly activity", "Fees", "Brokers", "Timeline", "Quantity trace"])
    with tabs[0]:
        cols = ["date", "action", "name", "instrument_id", "broker", "exchange", "quantity", "price", "amount", "fee", "net_cash", "quantity_after", "realized_pnl", "source_row", "source_block"]
        st.dataframe(view.sort_values(["date", "txn_id"], ascending=False)[cols], hide_index=True, height=460, column_config={
            "date": tables.date("Date"), "action": "Action", "name": "Instrument", "instrument_id": "ISIN", "broker": "Broker", "exchange": "Exchange",
            "quantity": tables.quantity(), "price": tables.eur("Price"), "amount": tables.eur("Amount", "Gross trade value / distribution amount (positive)"),
            "fee": tables.eur("Fee"), "net_cash": tables.eur("Net cash", "Signed: purchases negative, sales and distributions positive"),
            "quantity_after": tables.quantity("Position after"), "realized_pnl": tables.eur("Realized P&L"),
            "source_row": tables.number("Sheet row", "%d"), "source_block": "Source"})
        ui.dataframe_download(view[cols], "transactions_filtered.csv", "Export filtered transactions", key="dl-tx")
    with tabs[1]:
        if view.empty:
            st.info("No transactions match the filters.")
        else:
            m = view.assign(month=view["date"].dt.to_period("M").dt.to_timestamp())
            monthly = pd.DataFrame({
                "buys": m[m["action"] == "Buy"].groupby("month")["amount"].sum(),
                "sells": m[m["action"] == "Sell"].groupby("month")["amount"].sum(),
                "income": m[m["action"] == "Dividend"].groupby("month")["amount"].sum(),
            }).fillna(0.0).sort_index()
            st.plotly_chart(charts.activity(monthly), config=CONFIG, key="tx-activity")
            yearly = monthly.groupby(monthly.index.year).sum()
            yearly["net"] = yearly["buys"] - yearly["sells"]
            st.dataframe(yearly.rename_axis("Year"), column_config={"buys": tables.eur("Purchases"), "sells": tables.eur("Sales"), "income": tables.eur("Distributions"), "net": tables.eur("Net deployed")})
    with tabs[2]:
        f = view.assign(year=view["date"].dt.year)
        by = f.groupby(["year", "broker"], as_index=False)["fee"].sum()
        if by["fee"].sum() == 0:
            st.info("No fees in the selection.")
        else:
            l, r = st.columns([3, 2], gap="medium")
            with l:
                st.plotly_chart(charts.stacked_bars(by, "year", "fee", "broker"), config=CONFIG, key="tx-fees")
            with r:
                vol = f[f["action"].isin(["Buy", "Sell"])].groupby("broker").agg(trades=("txn_id", "count"), volume=("amount", "sum"), fees=("fee", "sum"))
                vol["avg_fee"] = vol["fees"] / vol["trades"]
                vol["bps"] = vol["fees"] / vol["volume"] * 10_000
                st.dataframe(vol, column_config={"trades": tables.number("Trades", "%d"), "volume": tables.eur("Volume", decimals=0), "fees": tables.eur("Fees"), "avg_fee": tables.eur("Avg fee/trade"), "bps": tables.number("Fee (bps)", "%.1f")})
                st.caption("Fee ratio = fees ÷ gross traded volume.")
    with tabs[3]:
        f = view[view["action"].isin(["Buy", "Sell"])].assign(year=view["date"].dt.year)
        if f.empty:
            st.info("No trades in the selection.")
        else:
            st.plotly_chart(charts.stacked_bars(f.groupby(["year", "broker"], as_index=False)["amount"].sum(), "year", "amount", "broker", y_format="~s", hover="€%{y:,.0f}"), config=CONFIG, key="tx-broker-volume")
        st.markdown("##### Current holdings by broker")
        bh = a.broker_holdings
        st.dataframe(bh[["broker", "name", "quantity", "price", "market_value", "reconcilable"]], hide_index=True, column_config={
            "broker": "Broker", "name": "Instrument", "quantity": tables.quantity(), "price": tables.eur("Price"), "market_value": tables.eur("Value"), "reconcilable": st.column_config.CheckboxColumn("Reconciled")})
    with tabs[4]:
        if view.empty:
            st.info("No transactions match the filters.")
        else:
            st.plotly_chart(charts.timeline(view, colors_by_id(a)), config=CONFIG, key="tx-timeline")
            st.caption("▲ buy · ▼ sell · ◆ transfer · ● distribution; marker size scales with the amount.")
    with tabs[5]:
        ids = sorted(t["instrument_id"].unique(), key=a.name)
        iid = st.selectbox("Instrument", ids, format_func=a.name, key="tx-trace")
        tr = t[t["instrument_id"] == iid].sort_values(["date", "txn_id"]).copy()
        q = tr["quantity"].fillna(0.0)
        tr["broker_delta"] = np.select([tr["action"] == "Buy", tr["action"] == "Sell", tr["action"] == "Transfer"], [q, -q, q * tr["transfer_direction"]], 0.0)
        tr["broker_running"] = tr.groupby("broker")["broker_delta"].cumsum()
        st.dataframe(tr[["date", "source_row", "broker", "action", "quantity", "signed_quantity", "quantity_after", "broker_delta", "broker_running"]], hide_index=True, column_config={
            "date": tables.date("Date"), "source_row": tables.number("Sheet row", "%d"), "broker": "Broker", "action": "Action", "quantity": tables.quantity("Quantity"),
            "signed_quantity": tables.quantity("Δ portfolio"), "quantity_after": tables.quantity("Portfolio qty after"), "broker_delta": tables.quantity("Δ broker"),
            "broker_running": tables.quantity("Broker qty after")})
        final = a.state.quantity.iloc[-1].get(iid, 0.0)
        st.caption(f"Calculated portfolio quantity on {fmt.date(a.as_of)}: {fmt.qty(final)} — equal to the last “Portfolio qty after”. Transfers change only broker quantities.")
