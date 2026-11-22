"""Reusable presentation components: page headers, KPI cards, cards, empty states, alerts."""

from __future__ import annotations

import itertools
from contextlib import contextmanager

import pandas as pd
import streamlit as st

from assetalchemy.core.models import Severity
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui import nav

_counter = itertools.count()

SEVERITY_BADGE = {"error": ("red", ":material/error:"), "warning": ("orange", ":material/warning:"), "info": ("blue", ":material/info:")}


def page_header(title: str, subtitle: str, analysis=None, range_label: str | None = None, start=None, end=None) -> None:
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    with left:
        st.markdown(f"<div class='aa-eyebrow'>AssetAlchemy</div>", unsafe_allow_html=True)
        st.markdown(f"## {title}")
        st.caption(subtitle)
    with right:
        if analysis is not None and analysis.ok:
            chips = [f"As of {fmt.date(analysis.as_of)}"]
            if range_label:
                period = f"{fmt.date(start)} → {fmt.date(end)}" if start is not None else ""
                chips.append(f"{range_label}" + (f" · {period}" if period and range_label not in ("Since inception",) else ""))
            if analysis.inputs.is_demo:
                chips.append("Synthetic demo data")
            html = "".join(f"<span class='aa-chip'>{c}</span>" for c in chips)
            st.markdown(f"<div style='text-align:right'>{html}</div>", unsafe_allow_html=True)


@contextmanager
def card(border: bool = True, height=None):
    with st.container(border=border, key=f"card-{next(_counter)}", height=height if height else "content"):
        yield


def section(title: str, caption: str | None = None, help: str | None = None) -> None:
    st.markdown(f"#### {title}", help=help)
    if caption:
        st.caption(caption)


def kpi(label: str, value: str, delta: str | None = None, help: str | None = None, chart=None, delta_color: str = "normal", chart_type: str = "area", height="content") -> None:
    st.metric(label, value, delta=delta, help=help, border=True, chart_data=chart if chart else None, chart_type=chart_type, delta_color=delta_color, height=height)


def kpi_row(items: list[dict], columns: int = 4) -> None:
    for start in range(0, len(items), columns):
        row = items[start : start + columns]
        # Equal card heights within a row: sparkline rows are taller.
        height = 168 if any(i.get("chart") for i in row) else (112 if any(i.get("delta") for i in row) else "content")
        cols = st.columns(columns)
        for col, item in zip(cols, row):
            with col:
                kpi(**{"height": height, **item})


def empty_state(title: str, message: str, show_actions: bool = True) -> None:
    with card():
        st.markdown(f"### {title}")
        st.write(message)
        if show_actions:
            c1, c2, _ = st.columns([1, 1, 2])
            with c1:
                if st.button("Explore demo portfolio", type="primary", icon=":material/auto_awesome:", key=f"empty-demo-{title}"):
                    from assetalchemy.ui import state

                    state.load_demo()
                    state.flash("Demo portfolio analyzed (synthetic data).")
                    nav.go("overview")
            with c2:
                nav.link("data", "Import your data", icon=":material/upload_file:")


def require_analysis():
    from assetalchemy.ui import state

    a = state.current()
    if a is None:
        attempted = state.current_any()
        if attempted is not None and not attempted.ok:
            empty_state("Analysis could not be completed", "The last import produced no valuable holdings. Review the Data Quality page for the reasons, then fix the input files.")
            nav.link("data_quality", "Open Data Quality", icon=":material/fact_check:")
        else:
            empty_state("No portfolio loaded", "Upload your workbook or explore the fully synthetic demonstration portfolio to see every analysis in action.")
        st.stop()
    return a


def findings_badges(findings) -> None:
    e, w, i = (findings.count(s) for s in (Severity.ERROR, Severity.WARNING, Severity.INFO))
    with st.container(horizontal=True, gap="small"):
        st.badge(f"{e} errors", icon=":material/error:", color="red" if e else "gray")
        st.badge(f"{w} warnings", icon=":material/warning:", color="orange" if w else "gray")
        st.badge(f"{i} notices", icon=":material/info:", color="blue" if i else "gray")


def alerts(items: list[tuple[str, str, str]], limit: int = 6) -> None:
    """items: (severity, title, message)."""
    if not items:
        st.success("No alerts — data quality and allocation checks are clean.", icon=":material/verified:")
        return
    for severity, title, message in items[:limit]:
        color, icon = SEVERITY_BADGE.get(severity, ("gray", ":material/info:"))
        with st.container(horizontal=True, gap="small", vertical_alignment="top"):
            st.badge(severity.title(), icon=icon, color=color)
            st.markdown(f"**{title}** <span class='aa-muted'>{message}</span>", unsafe_allow_html=True)
    if len(items) > limit:
        st.caption(f"+{len(items) - limit} more")


def disclosure(lines: list[str], title: str = "Methodology & assumptions", expanded: bool = False) -> None:
    with st.expander(title, icon=":material/menu_book:", expanded=expanded):
        for line in lines:
            st.markdown(f"- {line}")


def signed_html(value, text: str) -> str:
    return f"<span class='{fmt.signed_class(value)}'>{fmt.arrow(value)} {text}</span>"


def dataframe_download(frame: pd.DataFrame, filename: str, label: str = "Export CSV", key: str | None = None) -> None:
    from assetalchemy.data.exports import csv_bytes

    st.download_button(label, data=lambda: csv_bytes(frame), file_name=filename, mime="text/csv", icon=":material/download:", key=key or f"dl-{filename}", on_click="ignore")
