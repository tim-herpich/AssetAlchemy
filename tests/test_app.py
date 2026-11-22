"""Streamlit AppTest: the app starts, demo mode works, and every page renders computed results without exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGES = ["overview", "performance", "positions", "allocation", "risk", "rolling", "transactions", "data_quality", "settings"]


def _page_script(page: str) -> None:
    import importlib

    import streamlit as st

    from assetalchemy.ui import nav, state, theme

    state.init()
    theme.inject_css()
    if state.current() is None:
        a = state.load_demo()
        assert a.ok
    names = ["welcome", "overview", "performance", "positions", "allocation", "risk", "rolling", "transactions", "data_quality", "data"]
    pages = {n: st.Page(lambda: None, title=n, url_path=n) for n in names}
    nav.register(pages)
    st.navigation(list(pages.values()), position="hidden")
    importlib.import_module(f"assetalchemy.pages.{page}").render()


def test_app_starts_on_home_page():
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Institutional-grade analytics" in text
    labels = [b.label for b in at.button]
    assert "Explore demo portfolio" in labels and "Import data" in labels


def test_explore_demo_button_analyzes_portfolio():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    next(b for b in at.button if b.key == "home-demo").click().run()
    assert not at.exception, at.exception
    a = at.session_state["aa_analysis"]
    assert a.ok and a.inputs.is_demo


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_demo(page):
    at = AppTest.from_function(_page_script, args=(page,), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.metric) + len(at.dataframe) + len(at.get("plotly_chart")) > 0


def test_global_range_filter_changes_results():
    at = AppTest.from_function(_page_script, args=("overview",), default_timeout=120)
    at.run()
    first = {m.label: m.value for m in at.metric}
    at.session_state["aa_range_preset"] = "1Y"
    at.run()
    assert not at.exception
    second = {m.label: m.value for m in at.metric}
    assert any(k.startswith("TWR · 1Y") for k in second)
    assert first.get("Portfolio value") == second.get("Portfolio value")
    assert first != second
