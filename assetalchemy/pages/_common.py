"""Helpers shared by pages: entity selection and consistent colors."""

from __future__ import annotations

import pandas as pd

from assetalchemy.core.models import PORTFOLIO_ID
from assetalchemy.ui.theme import color_map

PORTFOLIO_LABEL = "Portfolio Total"


def entity_options(a, include_portfolio: bool = True, only_held: bool = False) -> dict[str, str]:
    ids = a.held_ids if only_held else sorted(set(a.priced_ids) | set(a.held_ids), key=a.name)
    ids = [i for i in ids if i in a.instrument_index.columns or i in a.held_ids]
    options = {PORTFOLIO_LABEL: PORTFOLIO_ID} if include_portfolio else {}
    options.update({a.name(i): i for i in sorted(ids, key=a.name)})
    return options


def colors_by_name(a) -> dict[str, str]:
    ids = sorted(set(a.priced_ids) | set(a.held_ids))
    cmap = color_map(ids)
    out = {a.name(i): c for i, c in cmap.items()}
    out[PORTFOLIO_LABEL] = cmap[PORTFOLIO_ID]
    return out


def colors_by_id(a) -> dict[str, str]:
    return color_map(sorted(set(a.priced_ids) | set(a.held_ids)))


def clip(series: pd.Series, start, end) -> pd.Series:
    return series[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]


def rebased(index: pd.Series, start, end) -> pd.Series:
    """Cumulative return within [start, end] relative to the last value before start (or 1.0 before inception)."""
    before = index[index.index < pd.Timestamp(start)]
    base = float(before.iloc[-1]) if not before.empty else 1.0
    seg = clip(index, start, end)
    if not before.empty:
        seg = pd.concat([pd.Series([base], index=[before.index[-1]]), seg])
    return seg / base - 1.0
