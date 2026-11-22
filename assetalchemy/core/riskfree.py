"""Risk-free rate selection and frequency conversion.

* Each annual observation (year Y, country, maturity) is applied as the annual risk-free yield for every
  return observation dated in calendar year Y. Annual data is never presented as a daily curve.
* Per-observation rate: rf = (1 + y)^(1 / periods_per_year) − 1 (geometric de-annualization; negative y valid).
* Maturity: ``match_horizon`` uses the maturity closest to the analysis horizon (ties → shorter) observed in the
  window's start year (the yield an investor could lock in for that horizon); ``fixed_maturity`` uses the selected
  maturity for every year.
* Missing years: carried forward from the latest earlier year, reported as unavailable, or set to zero —
  according to the fallback policy — and always disclosed. Later years are never used (no look-ahead).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from assetalchemy.settings import RISK_FREE_MATURITIES, AnalysisSettings, RiskFreeFallback, RiskFreeMode


@dataclass(frozen=True)
class RateQuote:
    value: float | None
    year: int
    maturity: int
    source: str  # observed | carried | zero | unavailable
    source_year: int | None = None

    @property
    def label(self) -> str:
        if self.source == "observed":
            return f"{self.maturity}Y {self.year}"
        if self.source == "carried":
            return f"{self.maturity}Y {self.source_year} (carried forward to {self.year})"
        if self.source == "zero":
            return f"0% fallback ({self.maturity}Y {self.year} missing)"
        return f"unavailable ({self.maturity}Y {self.year} missing)"


class RiskFreeProvider:
    def __init__(self, table: pd.DataFrame, settings: AnalysisSettings) -> None:
        self.table = table
        self.countries = sorted(table["country"].unique()) if not table.empty else []
        preferred = settings.rf_country
        if preferred not in self.countries:
            preferred = "Germany" if "Germany" in self.countries else (self.countries[0] if self.countries else None)
        self.country = preferred
        self.mode = settings.rf_mode
        self.fixed_maturity = settings.rf_maturity
        self.fallback = settings.rf_fallback
        sub = table[table["country"] == self.country] if self.country else table.iloc[0:0]
        self._series = {m: sub[sub["maturity"] == m].set_index("year")["yield"].sort_index() for m in RISK_FREE_MATURITIES}
        self.maturities = [m for m in RISK_FREE_MATURITIES if not self._series[m].empty]
        self.used: dict[tuple[int, int], RateQuote] = {}

    @property
    def available(self) -> bool:
        return bool(self.maturities)

    def maturity_for(self, horizon_years: float | None) -> int:
        if self.mode == RiskFreeMode.FIXED_MATURITY or horizon_years is None:
            return self.fixed_maturity
        pool = self.maturities or list(RISK_FREE_MATURITIES)
        h = max(float(horizon_years), 1.0)
        return min(pool, key=lambda m: (abs(m - h), m))

    def quote(self, year: int, maturity: int) -> RateQuote:
        key = (int(year), int(maturity))
        if key in self.used:
            return self.used[key]
        s = self._series.get(maturity, pd.Series(dtype=float))
        if year in s.index:
            q = RateQuote(float(s.loc[year]), year, maturity, "observed", year)
        elif self.fallback == RiskFreeFallback.CARRY_FORWARD and not s[s.index < year].empty:
            prior = s[s.index < year]
            q = RateQuote(float(prior.iloc[-1]), year, maturity, "carried", int(prior.index[-1]))
        elif self.fallback == RiskFreeFallback.ZERO:
            q = RateQuote(0.0, year, maturity, "zero")
        else:
            q = RateQuote(None, year, maturity, "unavailable")
        self.used[key] = q
        return q

    def per_period(self, annual: float, periods_per_year: int) -> float:
        return (1.0 + annual) ** (1.0 / periods_per_year) - 1.0

    def series(self, dates: pd.DatetimeIndex, periods_per_year: int, horizon_years: float | None = None, window_start: pd.Timestamp | None = None) -> tuple[pd.Series | None, list[RateQuote]]:
        """Per-observation risk-free rates aligned to ``dates``; None if any required rate is unavailable."""
        if len(dates) == 0:
            return pd.Series(dtype=float), []
        maturity = self.maturity_for(horizon_years)
        if self.mode == RiskFreeMode.MATCH_HORIZON and horizon_years is not None and window_start is not None:
            q = self.quote(window_start.year, maturity)
            if q.value is None:
                return None, [q]
            return pd.Series(self.per_period(q.value, periods_per_year), index=dates), [q]
        years = np.unique(dates.year)
        quotes = [self.quote(int(y), maturity) for y in years]
        if any(q.value is None for q in quotes):
            return None, quotes
        rate = {q.year: self.per_period(q.value, periods_per_year) for q in quotes}
        return pd.Series(dates.year.map(rate).astype(float), index=dates), quotes

    def annual_for_window(self, start_year: int, horizon_years: float) -> RateQuote:
        return self.quote(start_year, self.maturity_for(horizon_years))

    def disclosures(self) -> list[str]:
        notes = []
        fallbacks = [q for q in self.used.values() if q.source != "observed"]
        if not self.available:
            notes.append("No risk-free observations available for the selected country; Sharpe, Sortino and excess returns are unavailable unless the 0% fallback is chosen.")
        for q in sorted(fallbacks, key=lambda q: (q.year, q.maturity)):
            notes.append(f"Risk-free {self.country or ''} {q.label}.")
        return notes
