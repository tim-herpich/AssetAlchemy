"""Design tokens, instrument color mapping, and the small CSS layer on top of Streamlit theming."""

from __future__ import annotations

import streamlit as st

BRAND = "#14917F"
GAIN = "#14917F"
LOSS = "#C8603F"
NEUTRAL = "#8A9499"
CASH = "#9AA3A7"
TARGET = "#6B7378"
INSTRUMENT_PALETTE = ["#4A78B5", "#D08F2E", "#9468B0", "#6E9F5E", "#3AA6B9", "#B5965C", "#5D8AA8", "#B0688E", "#7F8C3A", "#5B6FB5", "#A68A64", "#2F6F8F"]
DIVERGING = [[0.0, "#B5543C"], [0.5, "rgba(150,160,165,0.14)"], [1.0, "#14917F"]]
SEQUENTIAL = [[0.0, "rgba(20,145,127,0.06)"], [1.0, "#14917F"]]
FONT = "Inter, 'Segoe UI', system-ui, sans-serif"


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def color_map(ids: list[str]) -> dict[str, str]:
    """Stable color per instrument across every page (sorted identifier order)."""
    from assetalchemy.core.models import CASH_ID, PORTFOLIO_ID

    mapping = {PORTFOLIO_ID: BRAND, CASH_ID: CASH}
    for i, iid in enumerate(sorted(x for x in ids if x not in mapping)):
        mapping[iid] = INSTRUMENT_PALETTE[i % len(INSTRUMENT_PALETTE)]
    return mapping


CSS = """
<style>
[data-testid="stMetricValue"], [data-testid="stMetricDelta"], [data-testid="stDataFrame"], [data-testid="stTable"], .aa-big, .aa-chip, .aa-num { font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1; }
[data-testid="stMetricValue"] { letter-spacing: -0.01em; }
[data-testid="stMetricLabel"] p { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.07em; opacity: 0.7; }
[data-testid="stMetricDelta"] { font-size: 0.8rem; }
[class*="st-key-card"] { box-shadow: 0 1px 2px rgba(16, 24, 28, 0.04), 0 4px 14px rgba(16, 24, 28, 0.035); }
.aa-eyebrow { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase; opacity: 0.6; margin-bottom: 0.1rem; font-weight: 600; }
.aa-hero h1 { font-size: 2.7rem; letter-spacing: -0.035em; line-height: 1.05; margin: 0.2rem 0 0.7rem 0; font-weight: 700; }
.aa-hero p { font-size: 1.06rem; opacity: 0.78; max-width: 46rem; line-height: 1.55; }
.aa-chip { display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-size: 0.73rem; border: 1px solid rgba(128,128,128,0.3); margin: 0 0.3rem 0.2rem 0; white-space: nowrap; }
.aa-muted { opacity: 0.66; font-size: 0.82rem; }
.aa-gain { color: #14917F; font-weight: 600; } .aa-loss { color: #C8603F; font-weight: 600; }
.aa-big { font-size: 2.1rem; font-weight: 650; letter-spacing: -0.02em; line-height: 1.1; }
</style>
"""


def inject_css() -> None:
    st.html(CSS)
