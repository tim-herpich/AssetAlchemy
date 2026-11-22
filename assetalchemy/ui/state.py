"""Session state, caching, and global filters.

Expensive work happens only on explicit actions (Analyze Portfolio / Explore Demo / Apply settings):
* parsing and analysis are ``st.cache_data`` functions keyed by content digests, so identical inputs are
  never re-parsed or re-analyzed, and changed inputs never hit stale results;
* the resulting ``PortfolioAnalysis`` lives in ``st.session_state`` and memoizes its own queries, so
  changing a chart filter never recomputes the portfolio.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core.engine import PortfolioAnalysis, analyze
from assetalchemy.core.models import Dataset, PortfolioInputs
from assetalchemy.data import loader
from assetalchemy.settings import AnalysisSettings, ImportSettings

K_ANALYSIS = "aa_analysis"
K_ACTIVE_INPUTS = "aa_active_inputs"
K_PENDING = "aa_pending_inputs"
K_IMPORT = "aa_import_settings"
K_SETTINGS = "aa_settings"
K_RANGE = "aa_range_preset"
K_CUSTOM = "aa_custom_range"
K_FOCUS = "aa_focus_instrument"
K_FLASH = "aa_flash"

RANGE_PRESETS = ["1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "Max", "Custom"]


def init() -> None:
    ss = st.session_state
    ss.setdefault(K_IMPORT, ImportSettings())
    ss.setdefault(K_SETTINGS, AnalysisSettings())
    ss.setdefault(K_RANGE, "Max")


# --------------------------------------------------------------------------- cached processing


@st.cache_data(show_spinner=False, max_entries=8)
def parse_workbook(data: bytes, name: str, settings_json: str) -> PortfolioInputs:
    return loader.load_workbook(data, name, ImportSettings.model_validate_json(settings_json), label=name)


@st.cache_data(show_spinner=False, max_entries=8)
def parse_files(files: tuple[tuple[str, bytes, str | None], ...], settings_json: str) -> PortfolioInputs:
    items = [(n, b, Dataset(d) if d else None) for n, b, d in files]
    label = ", ".join(n for n, _, _ in files)
    return loader.load_files(items, ImportSettings.model_validate_json(settings_json), label=label)


@st.cache_data(show_spinner=False, max_entries=2)
def demo_inputs(settings_json: str) -> PortfolioInputs:
    return loader.load_demo(ImportSettings.model_validate_json(settings_json))


@st.cache_data(show_spinner=False, max_entries=6)
def _analyze(key: str, _inputs: PortfolioInputs, settings_json: str) -> PortfolioAnalysis:
    return analyze(_inputs, AnalysisSettings.model_validate_json(settings_json))


def import_settings() -> ImportSettings:
    return st.session_state[K_IMPORT]


def analysis_settings() -> AnalysisSettings:
    return st.session_state[K_SETTINGS]


def run_analysis(inputs: PortfolioInputs, settings: AnalysisSettings | None = None) -> PortfolioAnalysis:
    settings = settings or analysis_settings()
    st.session_state[K_SETTINGS] = settings
    with st.spinner("Analyzing portfolio — reconstructing holdings, valuations, and statistics…"):
        result = _analyze(inputs.digest() + settings.cache_key(), inputs, settings.cache_key())
    st.session_state[K_ANALYSIS] = result
    st.session_state[K_ACTIVE_INPUTS] = inputs
    return result


def load_demo() -> PortfolioAnalysis:
    with st.spinner("Generating the synthetic demonstration portfolio…"):
        inputs = demo_inputs(import_settings().model_dump_json())
    return run_analysis(inputs)


def current() -> PortfolioAnalysis | None:
    a = st.session_state.get(K_ANALYSIS)
    return a if a is not None and a.ok else None


def current_any() -> PortfolioAnalysis | None:
    return st.session_state.get(K_ANALYSIS)


def flash(message: str, icon: str = ":material/check_circle:") -> None:
    st.session_state[K_FLASH] = (message, icon)


def show_flash() -> None:
    item = st.session_state.pop(K_FLASH, None)
    if item:
        st.toast(item[0], icon=item[1])


# --------------------------------------------------------------------------- date range


def range_bounds(a: PortfolioAnalysis, preset: str | None = None) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    preset = preset or st.session_state.get(K_RANGE, "Max")
    end = a.as_of
    offsets = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1), "3Y": pd.DateOffset(years=3), "5Y": pd.DateOffset(years=5)}
    if preset == "Custom":
        custom = st.session_state.get(K_CUSTOM)
        if custom and len(custom) == 2 and custom[0] and custom[1]:
            s, e = pd.Timestamp(custom[0]), min(pd.Timestamp(custom[1]), end)
            return s, e, f"{s:%d %b %Y} – {e:%d %b %Y}"
        preset = "Max"
    if preset == "YTD":
        return pd.Timestamp(end.year, 1, 1), end, f"YTD {end.year}"
    if preset in offsets:
        start = end - offsets[preset] + pd.Timedelta(days=1)
        return start, end, preset
    return a.inception, end, "Since inception"


def selected_range(a: PortfolioAnalysis) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    return range_bounds(a)


# --------------------------------------------------------------------------- persistent widgets


def persistent_multiselect(label: str, options: list, key: str, default: list, **kwargs) -> list:
    """Multiselect whose value survives page switches (widget state is cleared when a page is left)."""
    store = f"_store_{key}"
    ss = st.session_state
    if store not in ss:
        ss[store] = default
    current_value = [o for o in ss[store] if o in options] or [o for o in default if o in options]
    value = st.multiselect(label, options, default=current_value, key=f"w_{key}", **kwargs)
    ss[store] = value
    return value


def persistent_choice(widget, label: str, options: list, key: str, default, **kwargs):
    store = f"_store_{key}"
    ss = st.session_state
    if store not in ss or ss[store] not in options:
        ss[store] = default if default in options else options[0]
    if widget in (st.segmented_control, st.pills):
        kwargs.setdefault("required", True)
        value = widget(label, options, default=ss[store], key=f"w_{key}", **kwargs)
    else:
        value = widget(label, options, index=options.index(ss[store]), key=f"w_{key}", **kwargs)
    value = value if value is not None else ss[store]
    ss[store] = value
    return value
