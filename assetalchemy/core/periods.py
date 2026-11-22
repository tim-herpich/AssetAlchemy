"""Unified period generation for annual, multi-year, trailing, and custom analyses.

One record structure for every horizon:
entity_id | window_type | period_years | start_year | end_year | start_date | end_date | status | metrics…
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from assetalchemy.core.performance import Window, resolve_window, year_offset


@dataclass(frozen=True)
class PeriodSpec:
    window_type: str  # calendar | trailing | custom | since_inception
    period_years: float | None
    start: pd.Timestamp
    end: pd.Timestamp
    label: str


def calendar_windows(first_year: int, last_year: int, horizons: tuple[int, ...]) -> list[PeriodSpec]:
    specs = []
    for n in horizons:
        for end_year in range(first_year + n - 1, last_year + 1):
            start_year = end_year - n + 1
            label = f"{end_year}" if n == 1 else f"{start_year}–{end_year}"
            specs.append(PeriodSpec("calendar", n, pd.Timestamp(start_year, 1, 1), pd.Timestamp(end_year, 12, 31), label))
    return specs


def trailing_windows(as_of: pd.Timestamp, horizons: tuple[float, ...]) -> list[PeriodSpec]:
    specs = []
    for n in horizons:
        start = as_of - year_offset(n) + pd.Timedelta(days=1)
        specs.append(PeriodSpec("trailing", n, start, as_of, f"Trailing {n:g}Y"))
    return specs


def window_status(w: Window, spec: PeriodSpec) -> str:
    if w.last is None:
        return "no data"
    if w.complete:
        return "complete"
    if not w.complete_start:
        return "partial (from inception)" if spec.window_type == "calendar" else "insufficient history"
    return "in progress" if spec.window_type == "calendar" else "partial"


def resolve(dates: pd.DatetimeIndex, inception: pd.Timestamp | None, spec: PeriodSpec) -> Window:
    nominal = spec.period_years if spec.window_type in ("calendar", "trailing") else None
    return resolve_window(dates, inception, spec.start, spec.end, nominal)
