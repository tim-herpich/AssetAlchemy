"""First-run experience: Upload Portfolio · Explore Demo · Download Excel Template."""

from __future__ import annotations

import streamlit as st

from assetalchemy.data.templates import blank_template
from assetalchemy.ui import components as ui
from assetalchemy.ui import nav, state

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@st.cache_data(show_spinner=False)
def _template() -> bytes:
    return blank_template()


def render() -> None:
    a = state.current()
    st.markdown(
        "<div class='aa-hero'><div class='aa-eyebrow'>AssetAlchemy · Portfolio intelligence</div>"
        "<h1>Institutional-grade analytics<br>from your own investment records.</h1>"
        "<p>Upload transactions, historical prices, risk-free rates and target weights. AssetAlchemy reconstructs every "
        "holding day by day and turns it into time- and money-weighted returns, risk, allocation drift and rebalancing — "
        "computed locally, with every assumption disclosed.</p></div>",
        unsafe_allow_html=True,
    )
    if a is not None:
        with st.container(horizontal=True):
            if st.button(f"Continue with {a.inputs.source_label}", type="primary", icon=":material/arrow_forward:"):
                nav.go("overview")
    st.space("small")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, ui.card():
        st.markdown("##### :material/upload_file: Upload portfolio")
        st.caption("A single workbook with the four sheets, or individual CSV/Excel files. Preview and validate before analyzing.")
        if st.button("Import data", icon=":material/upload:", width="stretch", key="home-upload"):
            nav.go("data")
    with c2, ui.card():
        st.markdown("##### :material/auto_awesome: Explore demo")
        st.caption("Eight years of clearly labeled synthetic data: five ETFs, three brokers, a broker migration, sales and distributions.")
        if st.button("Explore demo portfolio", type="primary", icon=":material/play_arrow:", width="stretch", key="home-demo"):
            state.load_demo()
            state.flash("Demo portfolio analyzed — all values are synthetic.", ":material/science:")
            nav.go("overview")
    with c3, ui.card():
        st.markdown("##### :material/download: Download Excel template")
        st.caption("Blank four-sheet workbook with exact headers, formats and validation. No formulas, no named ranges.")
        st.download_button("Download template (.xlsx)", data=_template, file_name="AssetAlchemy_template.xlsx", mime=XLSX, icon=":material/table_view:", width="stretch", on_click="ignore", key="home-template")

    st.space("medium")
    st.markdown("#### What AssetAlchemy calculates")
    features = [
        (":material/account_balance:", "Accounting", "Daily quantities, average-cost or FIFO cost basis, realized & unrealized P&L, fees, distributions, broker-level reconciliation."),
        (":material/show_chart:", "Performance", "Chain-linked TWR, XIRR money-weighted return, calendar, monthly, rolling and 1/3/5-year windows, Carino-linked contributions."),
        (":material/shield:", "Risk", "Volatility, downside deviation, Sharpe/Sortino/Calmar with horizon-matched risk-free rates, drawdowns, VaR/CVaR, correlations, risk contributions."),
        (":material/donut_large:", "Allocation", "Actual vs target by ISIN, tolerance bands, drift history, buy-only and full rebalancing with whole shares and costs."),
    ]
    cols = st.columns(4, gap="medium")
    for col, (icon, title, text) in zip(cols, features):
        with col:
            st.markdown(f"**{icon} {title}**")
            st.caption(text)

    st.space("small")
    with st.container(border=True):
        st.markdown(
            ":material/lock: **Local-first.** All files are processed in this Streamlit session on your machine. Nothing is sent to "
            "market-data services or third parties, and usage statistics are disabled."
        )
