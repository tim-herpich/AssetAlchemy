"""Persistent sidebar: portfolio context, freshness, data-quality status, global period, quick export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.models import Severity
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui import nav, state


@st.cache_data(show_spinner=False, max_entries=4)
def _analysis_workbook(analysis_id: str, _a) -> bytes:
    from assetalchemy.data.exports import analysis_workbook

    return analysis_workbook(_a)


def _freshness(a) -> tuple[str, str]:
    last_price = a.inputs.prices["date"].max()
    if a.inputs.is_demo:
        return "gray", f"Data through {fmt.date(last_price)}"
    age = (pd.Timestamp.today().normalize() - last_price).days
    if age <= 4:
        return "green", f"Prices current · {fmt.date(last_price)}"
    if age <= 14:
        return "orange", f"Prices {age} days old"
    return "red", f"Prices stale · last {fmt.date(last_price)}"


def render() -> None:
    a = state.current()
    with st.sidebar:
        if a is None:
            with st.container(border=True):
                st.markdown("**No portfolio loaded**")
                st.caption("Upload your workbook or explore the synthetic demo.")
                if st.button("Explore demo", type="primary", icon=":material/auto_awesome:", width="stretch", key="sb-demo"):
                    state.load_demo()
                    state.flash("Demo portfolio analyzed (synthetic data).")
                    nav.go("overview")
                nav.link("data", "Import data", icon=":material/upload_file:")
            return

        with st.container(border=True, gap="small"):
            st.markdown(f"<div class='aa-eyebrow'>Active portfolio</div>", unsafe_allow_html=True)
            st.markdown(f"**{a.inputs.source_label}**")
            value = a.frame["total_value"].iloc[-1]
            st.markdown(f"<div class='aa-big'>{fmt.eur(value)}</div><div class='aa-muted'>as of {fmt.date(a.as_of)}</div>", unsafe_allow_html=True)
            color, label = _freshness(a)
            with st.container(horizontal=True, gap="small"):
                st.badge(label, color=color, icon=":material/schedule:")
                if a.inputs.is_demo:
                    st.badge("Synthetic", color="violet", icon=":material/science:")
            e, w = a.findings.count(Severity.ERROR), a.findings.count(Severity.WARNING)
            quality = "Data checks clean" if not (e or w) else f"{e} errors · {w} warnings"
            nav.link("data_quality", quality, icon=":material/error:" if e else (":material/warning:" if w else ":material/verified:"))

        st.markdown("<div class='aa-eyebrow' style='margin-top:0.6rem'>Analysis period</div>", unsafe_allow_html=True)
        st.segmented_control("Analysis period", state.RANGE_PRESETS, key=state.K_RANGE, required=True, label_visibility="collapsed")
        if st.session_state.get(state.K_RANGE) == "Custom":
            kwargs = {} if state.K_CUSTOM in st.session_state else {"value": (a.inception.date(), a.as_of.date())}
            st.date_input("Custom period", key=state.K_CUSTOM, min_value=a.frame.index[0].date(), max_value=a.as_of.date(), format="YYYY-MM-DD", **kwargs)
        start, end, label = state.selected_range(a)
        st.caption(f"{label} · {fmt.date(max(start, a.inception))} → {fmt.date(end)}")

        with st.popover("Export", icon=":material/download:", width="stretch"):
            st.download_button(
                "Analysis workbook (.xlsx)", data=lambda: _analysis_workbook(a.analysis_id, a), file_name="AssetAlchemy_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", icon=":material/table_view:", on_click="ignore", width="stretch",
            )
            nav.link("data", "More exports & templates", icon=":material/folder_zip:")
