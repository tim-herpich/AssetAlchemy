"""AssetAlchemy — run with:  streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from assetalchemy.pages import allocation, data_quality, overview, performance, positions, risk, rolling, settings, transactions, welcome
from assetalchemy.ui import nav, sidebar, state, theme

st.set_page_config(page_title="AssetAlchemy", page_icon="static/logo-mark.svg", layout="wide", initial_sidebar_state="expanded")
state.init()
theme.inject_css()
st.logo("static/logo.svg", icon_image="static/logo-mark.svg", size="large")

pages = {
    "welcome": st.Page(welcome.render, title="Home", icon=":material/home:", url_path="home", default=True),
    "overview": st.Page(overview.render, title="Overview", icon=":material/space_dashboard:", url_path="overview"),
    "performance": st.Page(performance.render, title="Performance", icon=":material/show_chart:", url_path="performance"),
    "positions": st.Page(positions.render, title="Positions", icon=":material/account_balance_wallet:", url_path="positions"),
    "allocation": st.Page(allocation.render, title="Allocation", icon=":material/donut_large:", url_path="allocation"),
    "risk": st.Page(risk.render, title="Risk", icon=":material/shield:", url_path="risk"),
    "rolling": st.Page(rolling.render, title="Rolling & Multiannual", icon=":material/timeline:", url_path="rolling"),
    "transactions": st.Page(transactions.render, title="Transactions", icon=":material/receipt_long:", url_path="transactions"),
    "data_quality": st.Page(data_quality.render, title="Data Quality", icon=":material/fact_check:", url_path="data-quality"),
    "data": st.Page(settings.render, title="Data & Settings", icon=":material/tune:", url_path="data"),
}
nav.register(pages)

page = st.navigation(
    {
        "": [pages["welcome"]],
        "Portfolio": [pages[k] for k in ("overview", "performance", "positions", "allocation", "risk", "rolling")],
        "Activity": [pages["transactions"]],
        "Data": [pages["data_quality"], pages["data"]],
    },
    position="sidebar",
)
sidebar.render()
state.show_flash()
page.run()
