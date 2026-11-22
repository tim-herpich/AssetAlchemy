"""Page registry so any page can link to or switch to another page."""

from __future__ import annotations

import streamlit as st

PAGES: dict[str, "st.navigation"] = {}


def register(pages: dict) -> None:
    PAGES.clear()
    PAGES.update(pages)


def go(name: str) -> None:
    st.switch_page(PAGES[name])


def link(name: str, label: str | None = None, icon: str | None = None, **kwargs) -> None:
    if name in PAGES:
        st.page_link(PAGES[name], label=label, icon=icon, **kwargs)
