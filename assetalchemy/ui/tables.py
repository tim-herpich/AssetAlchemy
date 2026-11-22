"""Shared ``st.dataframe`` column configurations for consistent numeric presentation."""

from __future__ import annotations

import streamlit as st

C = st.column_config


def eur(label: str, help: str | None = None, decimals: int = 2):
    return C.NumberColumn(label, help=help, format="euro")


def euro_local(label: str, help: str | None = None):
    return C.NumberColumn(label, help=help, format="euro")


def pct(label: str, help: str | None = None):
    return C.NumberColumn(label, help=help, format="percent")


def number(label: str, fmt: str = "%.2f", help: str | None = None):
    return C.NumberColumn(label, help=help, format=fmt)


def quantity(label: str = "Quantity", help: str | None = None):
    return C.NumberColumn(label, help=help, format="%.4f")


def date(label: str, help: str | None = None):
    return C.DateColumn(label, help=help, format="YYYY-MM-DD")


def text(label: str, help: str | None = None, width=None):
    return C.TextColumn(label, help=help, width=width)


def weight_bar(label: str = "Weight", max_value: float = 1.0, help: str | None = None):
    return C.ProgressColumn(label, help=help, min_value=0.0, max_value=max_value, format="percent")
