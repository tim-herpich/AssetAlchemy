"""Return and risk-adjusted statistics on TWR index series.

Window convention: a window [start, end] measures growth from the close of the last valuation date
before ``start`` (the base date) to the close of ``end``. Before inception the index base is 1.0.
Statistics use sample standard deviation (ddof = 1) and arithmetic annualization by periods-per-year.
Undefined results are ``None`` — never zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

START_TOLERANCE_DAYS = 7


# --------------------------------------------------------------------------- XIRR


@dataclass(frozen=True)
class XirrResult:
    rate: float | None
    status: str  # ok | no_sign_change | no_solution | multiple_roots | insufficient
    roots: tuple[float, ...] = ()


def xnpv(rate: float, years: np.ndarray, amounts: np.ndarray) -> float:
    return float(np.sum(amounts * np.exp(-years * np.log1p(rate))))


def xirr(dates, amounts) -> XirrResult:
    """Money-weighted annual return on an Actual/365 basis, solved by bracketing + Brent's method."""
    d = pd.DatetimeIndex(dates)
    a = np.asarray(amounts, dtype=float)
    keep = np.abs(a) > 1e-12
    d, a = d[keep], a[keep]
    if len(a) < 2:
        return XirrResult(None, "insufficient")
    if not ((a > 0).any() and (a < 0).any()):
        return XirrResult(None, "no_sign_change")
    years = (d - d.min()).days.to_numpy(dtype=float) / 365.0
    if years.max() <= 0:
        return XirrResult(None, "insufficient")
    grid = np.concatenate([[-0.9999, -0.999, -0.99, -0.97], np.linspace(-0.95, -0.05, 19), np.linspace(-0.04, 0.5, 28), [0.75, 1, 1.5, 2, 3, 5, 10, 50, 100]])
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.array([xnpv(r, years, a) for r in grid])
    roots = []
    for lo, hi, flo, fhi in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if not (np.isfinite(flo) and np.isfinite(fhi)):
            continue
        if flo == 0:
            roots.append(float(lo))
        elif flo * fhi < 0:
            roots.append(float(optimize.brentq(xnpv, lo, hi, args=(years, a), xtol=1e-12, maxiter=200)))
    roots = sorted(set(round(r, 12) for r in roots))
    if not roots:
        return XirrResult(None, "no_solution")
    if len(roots) > 1:
        return XirrResult(min(roots, key=abs), "multiple_roots", tuple(roots))
    return XirrResult(roots[0], "ok", tuple(roots))


# --------------------------------------------------------------------------- windows


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    end: pd.Timestamp
    base: pd.Timestamp | None
    last: pd.Timestamp | None
    complete_start: bool
    complete_end: bool
    nominal_years: float | None = None

    @property
    def complete(self) -> bool:
        return self.complete_start and self.complete_end

    @property
    def years(self) -> float | None:
        if self.last is None:
            return None
        if self.complete and self.nominal_years:
            return self.nominal_years
        origin = self.base if self.base is not None else self.start
        return max((self.last - origin).days, 0) / 365.25


def resolve_window(dates: pd.DatetimeIndex, inception: pd.Timestamp | None, start, end, nominal_years: float | None = None) -> Window:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if len(dates) == 0 or inception is None:
        return Window(start, end, None, None, False, False, nominal_years)
    pos_base = dates.searchsorted(start, side="left") - 1
    base = dates[pos_base] if pos_base >= 0 and dates[pos_base] >= inception else None
    pos_last = dates.searchsorted(end, side="right") - 1
    last = dates[pos_last] if pos_last >= 0 else None
    if last is not None and last < start:
        last = None
    complete_start = base is not None or (inception - start).days <= START_TOLERANCE_DAYS
    complete_end = last is not None and (end - last).days <= START_TOLERANCE_DAYS
    return Window(start, end, base, last, complete_start, complete_end, nominal_years)


def index_from_returns(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def inception_of(returns: pd.Series) -> pd.Timestamp | None:
    valid = returns.dropna()
    return valid.index[0] if not valid.empty else None


def window_return(index: pd.Series, w: Window) -> float | None:
    if w.last is None:
        return None
    base_value = float(index.loc[w.base]) if w.base is not None else 1.0
    if base_value <= 0:
        return None
    return float(index.loc[w.last]) / base_value - 1.0


def annualize(total: float | None, years: float | None) -> float | None:
    if total is None or years is None or years < 1.0 - 1e-9 or total <= -1:
        return None
    return (1.0 + total) ** (1.0 / years) - 1.0


def max_drawdown(index: pd.Series, base_value: float = 1.0) -> tuple[float | None, pd.Timestamp | None, pd.Timestamp | None]:
    if index.empty:
        return None, None, None
    values = np.concatenate([[base_value], index.to_numpy(dtype=float)])
    peaks = np.maximum.accumulate(values)
    dd = values / peaks - 1.0
    k = int(np.argmin(dd))
    if dd[k] >= 0:
        return 0.0, None, None
    peak_pos = int(np.argmax(values[: k + 1]))
    trough = index.index[k - 1]
    peak = index.index[peak_pos - 1] if peak_pos > 0 else None
    return float(dd[k]), peak, trough


def window_stats(
    index: pd.Series,
    risk_returns: pd.Series,
    w: Window,
    *,
    periods_per_year: int,
    rf: pd.Series | None,
    min_obs: int,
    var_confidence: float = 0.95,
) -> dict:
    total = window_return(index, w)
    years = w.years
    ann = annualize(total, years) if w.complete_start else None
    lo = w.base if w.base is not None else w.start - pd.Timedelta(days=1)
    r = risk_returns[(risk_returns.index > lo) & (risk_returns.index <= w.end)].dropna() if w.last is not None else risk_returns.iloc[0:0]
    n = len(r)
    out = {
        "return": total, "annualized_return": ann, "years": years, "observations": n,
        "volatility": None, "downside_deviation": None, "sharpe": None, "sortino": None,
        "max_drawdown": None, "calmar": None, "var": None, "cvar": None,
        "best": None, "worst": None, "positive_share": None, "excess_return": None,
    }
    if w.last is not None:
        seg = index[(index.index > lo) & (index.index <= w.last)]
        base_value = float(index.loc[w.base]) if w.base is not None else 1.0
        mdd, _, _ = max_drawdown(seg, base_value)
        out["max_drawdown"] = mdd
    if n == 0:
        return out
    out["best"], out["worst"] = float(r.max()), float(r.min())
    out["positive_share"] = float((r > 0).mean())
    if n >= min_obs:
        std = float(r.std(ddof=1))
        out["volatility"] = std * np.sqrt(periods_per_year) if np.isfinite(std) else None
        alpha = 1.0 - var_confidence
        if n >= max(min_obs, int(np.ceil(5 / alpha))):
            qv = float(np.quantile(r, alpha))
            out["var"] = -qv
            out["cvar"] = -float(r[r <= qv].mean())
        if rf is not None:
            rf_aligned = rf.reindex(r.index)
            if rf_aligned.notna().all():
                excess = r - rf_aligned
                mean_ex = float(excess.mean()) * periods_per_year
                out["excess_return"] = mean_ex
                std_ex = float(excess.std(ddof=1))
                if std_ex > 1e-12:
                    out["sharpe"] = mean_ex / (std_ex * np.sqrt(periods_per_year))
                downside = float(np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2))) * np.sqrt(periods_per_year)
                out["downside_deviation"] = downside
                if downside > 1e-12:
                    out["sortino"] = mean_ex / downside
    if ann is not None and out["max_drawdown"] is not None and out["max_drawdown"] < -1e-12:
        out["calmar"] = ann / abs(out["max_drawdown"])
    return out


# --------------------------------------------------------------------------- periodic tables


def resample_returns(index: pd.Series, rule: str | None) -> pd.Series:
    """Returns at a coarser frequency from an index (None = keep native observations)."""
    if rule is None:
        return index.pct_change()
    sampled = index.resample(rule).last().dropna()
    return sampled.pct_change()


def monthly_table(returns: pd.Series) -> pd.DataFrame:
    r = returns.dropna()
    if r.empty:
        return pd.DataFrame()
    grouped = np.expm1(np.log1p(r).groupby([r.index.year, r.index.month]).sum())
    table = grouped.unstack()
    table.index.name, table.columns.name = "year", "month"
    return table.reindex(columns=range(1, 13))


def year_offset(years: float):
    return pd.DateOffset(years=int(years)) if float(years).is_integer() else pd.Timedelta(days=round(365.25 * years))


def rolling_window_return(index: pd.Series, inception: pd.Timestamp | None, years: float) -> pd.Series:
    """Total return over trailing windows of ``years`` ending on each date (NaN without full history)."""
    if index.empty or inception is None:
        return pd.Series(dtype=float)
    dates = index.index
    starts = dates - year_offset(years)
    pos = dates.searchsorted(starts, side="right") - 1
    valid = starts >= inception - pd.Timedelta(days=START_TOLERANCE_DAYS)
    values = index.to_numpy(dtype=float)
    base_vals = np.where(pos >= 0, values[np.clip(pos, 0, None)], 1.0)
    total = values / base_vals - 1.0
    return pd.Series(np.where(valid, total, np.nan), index=dates)


def rolling_window_stats(
    risk_returns: pd.Series,
    inception: pd.Timestamp | None,
    years: float,
    periods_per_year: int,
    min_obs: int,
    rf_obs: pd.Series | None = None,
    rf_window: pd.Series | None = None,
) -> pd.DataFrame:
    """Trailing volatility and Sharpe ratio; rf_obs is per observation, rf_window a constant per window end."""
    r = risk_returns.dropna()
    if r.empty or inception is None:
        return pd.DataFrame(columns=["volatility", "sharpe"])
    days = f"{int(round(365.25 * years))}D"
    roll = r.rolling(days, min_periods=min_obs)
    vol = roll.std(ddof=1) * np.sqrt(periods_per_year)
    mean = roll.mean()
    if rf_obs is not None:
        rf_mean = rf_obs.reindex(r.index).rolling(days, min_periods=min_obs).mean()
    elif rf_window is not None:
        rf_mean = rf_window.reindex(r.index)
    else:
        rf_mean = None
    sharpe = (mean - rf_mean) * periods_per_year / vol if rf_mean is not None else pd.Series(np.nan, index=r.index)
    full = np.asarray((r.index - year_offset(years)) >= inception - pd.Timedelta(days=START_TOLERANCE_DAYS))
    out = pd.DataFrame({"volatility": vol, "sharpe": sharpe.replace([np.inf, -np.inf], np.nan)})
    out.loc[~full] = np.nan
    return out


def rolling_volatility(risk_returns: pd.Series, window: int, periods_per_year: int) -> pd.Series:
    return risk_returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)


def linked_contributions(port_returns: pd.Series, contrib: pd.DataFrame, w: Window) -> pd.Series:
    """Carino-linked contributions: arithmetic daily contributions scaled so they sum to the geometric return."""
    if w.last is None or contrib.empty:
        return pd.Series(dtype=float)
    lo = w.base if w.base is not None else w.start - pd.Timedelta(days=1)
    mask = (port_returns.index > lo) & (port_returns.index <= w.last)
    r = port_returns[mask].fillna(0.0)
    c = contrib[mask].fillna(0.0)
    if r.empty:
        return pd.Series(0.0, index=contrib.columns)
    total = float(np.prod(1.0 + r) - 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(np.abs(r) > 1e-12, np.log1p(r) / r, 1.0)
    big_k = np.log1p(total) / total if abs(total) > 1e-12 else 1.0
    return c.mul(k / big_k, axis=0).sum()


def distribution_stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 8:
        return {"skew": None, "kurtosis": None, "jarque_bera_p": None, "mean": None, "std": None}
    jb = stats.jarque_bera(r)
    return {
        "skew": float(stats.skew(r, bias=False)),
        "kurtosis": float(stats.kurtosis(r, bias=False)),
        "jarque_bera_p": float(jb.pvalue),
        "mean": float(r.mean()),
        "std": float(r.std(ddof=1)),
    }
