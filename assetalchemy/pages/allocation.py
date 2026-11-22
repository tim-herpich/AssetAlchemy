from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.rebalancing import TradeCosts
from assetalchemy.pages._common import colors_by_id, colors_by_name
from assetalchemy.settings import TargetPolicy
from assetalchemy.ui import charts, nav, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG
from assetalchemy.ui.theme import BRAND, TARGET


def _orders_table(orders: pd.DataFrame) -> None:
    st.dataframe(orders[["name", "side", "shares", "price", "order_value", "fee", "weight_before", "target_weight", "weight_after"]], hide_index=True, column_config={
        "name": "Instrument", "side": "Side", "shares": tables.quantity("Shares"), "price": tables.eur("Price"), "order_value": tables.eur("Order value"),
        "fee": tables.eur("Est. fee"), "weight_before": tables.pct("Weight now"), "target_weight": tables.pct("Target"), "weight_after": tables.pct("Weight after")})


def _weights_after(snap: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    base = snap.set_index("instrument_id")
    trades = orders.set_index("instrument_id")["order_value"] if not orders.empty else pd.Series(dtype=float)
    after = base["market_value"].add(trades, fill_value=0.0)
    out = base[["name", "weight", "target_weight"]].assign(weight_after=after / after.sum())
    return out.reset_index().sort_values("target_weight")


def render() -> None:
    a = ui.require_analysis()
    start, end, label = state.selected_range(a)
    ui.page_header("Allocation", "Actual versus target weights by ISIN, drift over time, and rebalancing.", a, label, start, end)
    snap, year = a.allocation()
    hist = a.allocation_history
    policy = "carried forward from the latest earlier year" if a.settings.target_policy == TargetPolicy.CARRY_FORWARD else "exact year only"
    has_targets = year is not None

    if not has_targets:
        st.info("No target allocation applies to the current year. Add a Portfolio_Composition sheet (or adjust the missing-year policy) to enable drift and rebalancing.", icon=":material/info:")
    breaches = snap[snap["status"].isin(["Above band", "Below band"])] if has_targets else snap.iloc[0:0]
    drift_now = hist["drift"]["total_drift"].iloc[-1] if has_targets else None
    largest = snap.loc[snap["deviation"].abs().idxmax()] if has_targets and snap["deviation"].notna().any() else None
    ui.kpi_row([
        dict(label="Target year applied", value=str(year) if has_targets else "—", help=f"Targets for {a.as_of.year}: {policy}."),
        dict(label="Total drift", value=fmt.pct(drift_now, 1), help="½ Σ |actual − target|: the share of the portfolio that would have to be traded to reach the targets."),
        dict(label="Tolerance breaches", value=str(len(breaches)), help="Positions whose weight lies outside target ± tolerance."),
        dict(label="Largest deviation", value=fmt.pp(largest["deviation"]) if largest is not None else "—", help=largest["name"] if largest is not None else None),
    ])

    cmap = colors_by_id(a)
    left, right = st.columns([1, 2], gap="medium")
    with left, ui.card():
        ui.section("Current allocation")
        cur = snap[snap["market_value"] > 0]
        st.plotly_chart(charts.donut(list(cur["name"]), list(cur["market_value"]), [cmap.get(i, BRAND) for i in cur["instrument_id"]], f"<b>{fmt.eur(cur['market_value'].sum(), compact=True)}</b>"), config=CONFIG, key="al-donut")
    with right, ui.card():
        ui.section("Actual vs. target", "Grey bands: target ± tolerance. Diamonds: current weight (rust when outside the band).")
        if has_targets:
            st.plotly_chart(charts.target_bands(snap, cmap), config=CONFIG, key="al-bands")
        else:
            st.caption("No targets.")

    with ui.card():
        ui.section("Deviation by instrument")
        st.dataframe(snap[["name", "market_value", "weight", "target_weight", "tolerance", "lower", "upper", "deviation", "value_gap", "status"]], hide_index=True, column_config={
            "name": "Instrument", "market_value": tables.eur("Value"), "weight": tables.pct("Actual"), "target_weight": tables.pct("Target"), "tolerance": tables.pct("Tolerance ±"),
            "lower": tables.pct("Band low"), "upper": tables.pct("Band high"), "deviation": tables.pct("Deviation", "Actual − target (percentage points)"),
            "value_gap": tables.eur("Value to target", "Target value − current value (positive = buy)"), "status": "Status"})

    names = colors_by_name(a)
    left, right = st.columns(2, gap="medium")
    weights = hist["weights"]
    weights = weights[(weights.index >= start) & (weights.index <= end)]
    with left, ui.card():
        ui.section("Allocation history", "Weekly snapshots of actual weights.")
        weekly = weights.resample("W-FRI").last().dropna(how="all")
        weekly = weekly.loc[:, (weekly.abs().sum() > 0)]
        weekly.columns = [a.name(c) for c in weekly.columns]
        st.plotly_chart(charts.stacked_weights(weekly, names), config=CONFIG, key="al-hist")
    with right, ui.card():
        ui.section("Drift & breaches", "Drift against the target year applicable at each date.")
        d = hist["drift"]
        d = d[(d.index >= start) & (d.index <= end)].resample("W-FRI").last().dropna(how="all")
        if d["total_drift"].notna().any():
            st.plotly_chart(charts.drift(d), config=CONFIG, key="al-drift")
        else:
            st.caption("No targets apply in this period.")

    if not a.inputs.targets.empty:
        with st.expander("Historical target allocations", icon=":material/history:"):
            tg = a.inputs.targets.assign(name=a.inputs.targets["instrument_id"].map(a.name))
            pivot = tg.pivot_table(index="name", columns="year", values="target_weight", aggfunc="first")
            st.dataframe(pivot, column_config={c: tables.pct(str(c)) for c in pivot.columns})
            st.caption(f"Years without their own targets are {policy}.")

    st.markdown("#### Rebalancing")
    if not has_targets:
        st.caption("Rebalancing requires targets for the current year.")
        nav.link("data", "Add targets via import", icon=":material/upload_file:")
        return
    tab_new, tab_full = st.tabs(["Invest new money (buy-only)", "Full rebalance"])
    with tab_new:
        with st.form("al-contrib"):
            c1, c2, c3, c4, c5 = st.columns(5, vertical_alignment="bottom")
            amount = c1.number_input("Amount to invest (€)", min_value=0.0, value=5000.0, step=500.0)
            fixed = c2.number_input("Fee per order (€)", min_value=0.0, value=1.0, step=0.5)
            bps = c3.number_input("Fee (bps of order)", min_value=0.0, value=0.0, step=1.0)
            min_trade = c4.number_input("Minimum order (€)", min_value=0.0, value=50.0, step=10.0)
            fractional = c5.toggle("Fractional shares", value=False)
            submitted = st.form_submit_button("Calculate allocation", type="primary", icon=":material/calculate:")
        if submitted or f"al_contrib_{a.analysis_id}" in st.session_state:
            if submitted:
                st.session_state[f"al_contrib_{a.analysis_id}"] = a.rebalance(TradeCosts(fixed, bps, min_trade, fractional), amount, buy_only=True)
            orders, summary = st.session_state[f"al_contrib_{a.analysis_id}"]
            ui.kpi_row([
                dict(label="Invested", value=fmt.eur(summary["invested"], 2)),
                dict(label="Estimated fees", value=fmt.eur(summary["fees"], 2)),
                dict(label="Residual cash", value=fmt.eur(summary["residual"], 2)),
                dict(label="Orders", value=str(len(orders))),
            ])
            if orders.empty:
                st.info("No orders: the amount is too small for the minimum order size or prices.")
            else:
                _orders_table(orders)
                st.plotly_chart(charts.paired_bars(_weights_after(snap, orders), {"weight": ("Now", TARGET), "weight_after": ("After", BRAND), "target_weight": ("Target", "#D08F2E")}), config=CONFIG, key="al-contrib-chart")
            for n in summary["notes"]:
                st.caption(n)
            st.caption("Buy-only allocation minimizes the squared distance to target weights without selling (water-filling): underweight positions are filled first.")
    with tab_full:
        with st.form("al-full"):
            c1, c2, c3, c4, c5 = st.columns(5, vertical_alignment="bottom")
            extra = c1.number_input("Additional cash (€)", min_value=0.0, value=0.0, step=500.0)
            fixed = c2.number_input("Fee per order (€)", min_value=0.0, value=1.0, step=0.5, key="al-full-fixed")
            bps = c3.number_input("Fee (bps)", min_value=0.0, value=0.0, step=1.0, key="al-full-bps")
            min_trade = c4.number_input("Minimum order (€)", min_value=0.0, value=50.0, step=10.0, key="al-full-min")
            fractional = c5.toggle("Fractional shares", value=False, key="al-full-frac")
            submitted = st.form_submit_button("Calculate rebalance", type="primary", icon=":material/balance:")
        if submitted or f"al_full_{a.analysis_id}" in st.session_state:
            if submitted:
                st.session_state[f"al_full_{a.analysis_id}"] = a.rebalance(TradeCosts(fixed, bps, min_trade, fractional), extra, buy_only=False)
            orders, summary = st.session_state[f"al_full_{a.analysis_id}"]
            ui.kpi_row([
                dict(label="Purchases", value=fmt.eur(summary["buys"], 2)),
                dict(label="Sales", value=fmt.eur(summary["sells"], 2)),
                dict(label="Estimated fees", value=fmt.eur(summary["fees"], 2)),
                dict(label="Net cash after", value=fmt.eur(summary["net_cash"], 2), help="Additional cash + sales − purchases − fees."),
            ])
            if orders.empty:
                st.success("The portfolio is already at target within the minimum order size.")
            else:
                _orders_table(orders)
                st.plotly_chart(charts.paired_bars(_weights_after(snap, orders), {"weight": ("Now", TARGET), "weight_after": ("After", BRAND), "target_weight": ("Target", "#D08F2E")}), config=CONFIG, key="al-full-chart")
            for n in summary["notes"]:
                st.caption(n)
            st.caption("Sales can realize gains; taxes are not modeled.")
