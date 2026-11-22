"""Risk analytics: drawdowns, dependence, concentration, diversification, and risk contributions.

Covariance-based measures use listwise-complete observations (dates where every selected instrument has a
return) so the sample covariance matrix is positive semi-definite. Annualization multiplies covariance by
periods-per-year. Risk contributions use the Euler decomposition: RC_i = w_i (Σw)_i / σ_p, which sums to σ_p.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown_series(index: pd.Series) -> pd.Series:
    if index.empty:
        return index
    return index / index.cummax() - 1.0


def drawdown_episodes(index: pd.Series, top: int = 5) -> pd.DataFrame:
    """Peak-to-trough-to-recovery episodes sorted by depth."""
    cols = ["peak", "trough", "recovery", "depth", "days_to_trough", "days_to_recover", "duration_days", "recovered"]
    if index.empty:
        return pd.DataFrame(columns=cols)
    values = index.to_numpy(dtype=float)
    dates = index.index
    peaks = np.maximum.accumulate(values)
    under = values < peaks - 1e-12
    episodes = []
    i, n = 0, len(values)
    while i < n:
        if not under[i]:
            i += 1
            continue
        start = i
        while i < n and under[i]:
            i += 1
        end = i  # first index back at/above peak, or n
        peak_idx = start - 1 if start > 0 else 0
        seg = values[start:end]
        trough_idx = start + int(np.argmin(seg))
        recovered = end < n
        recovery_date = dates[end] if recovered else pd.NaT
        last = dates[end] if recovered else dates[-1]
        episodes.append({
            "peak": dates[peak_idx], "trough": dates[trough_idx], "recovery": recovery_date,
            "depth": float(values[trough_idx] / peaks[trough_idx] - 1.0),
            "days_to_trough": int((dates[trough_idx] - dates[peak_idx]).days),
            "days_to_recover": int((recovery_date - dates[trough_idx]).days) if recovered else np.nan,
            "duration_days": int((last - dates[peak_idx]).days),
            "recovered": recovered,
        })
    frame = pd.DataFrame(episodes, columns=cols)
    return frame.sort_values("depth").head(top).reset_index(drop=True)


def longest_drawdown_days(index: pd.Series) -> int | None:
    ep = drawdown_episodes(index, top=10_000)
    return int(ep["duration_days"].max()) if not ep.empty else 0


def dependence(returns: pd.DataFrame, min_obs: int, periods_per_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise correlation and annualized covariance (NaN where overlap < min_obs)."""
    if returns.empty:
        return pd.DataFrame(), pd.DataFrame()
    usable = returns.loc[:, returns.notna().sum() >= min_obs]
    corr = usable.corr(min_periods=min_obs)
    cov = usable.cov(min_periods=min_obs) * periods_per_year
    return corr, cov


def concentration(weights: pd.Series) -> dict:
    w = weights.dropna()
    w = w[w > 0]
    if w.empty or w.sum() <= 0:
        return {"hhi": None, "effective_n": None, "top1": None, "top3": None, "top5": None, "positions": 0}
    w = w / w.sum()
    hhi = float((w**2).sum())
    s = w.sort_values(ascending=False)
    return {
        "hhi": hhi,
        "effective_n": 1.0 / hhi,
        "top1": float(s.iloc[:1].sum()),
        "top3": float(s.iloc[:3].sum()),
        "top5": float(s.iloc[:5].sum()),
        "positions": int(len(w)),
    }


def risk_decomposition(weights: pd.Series, returns: pd.DataFrame, periods_per_year: int, min_obs: int) -> dict:
    """Diversification ratio and Euler risk contributions for long-only current weights."""
    w = weights.dropna()
    w = w[w.abs() > 1e-12]
    result = {"diversification_ratio": None, "portfolio_volatility": None, "contributions": pd.DataFrame(), "observations": 0, "reason": None}
    if w.empty:
        result["reason"] = "No current positions."
        return result
    cols = [c for c in w.index if c in returns.columns]
    missing = [c for c in w.index if c not in cols]
    if missing:
        result["reason"] = "No return history for: " + ", ".join(missing)
        return result
    data = returns[cols].dropna(how="any")
    result["observations"] = len(data)
    if len(data) < max(min_obs, len(cols) + 1):
        result["reason"] = f"Only {len(data)} complete overlapping observations (need {max(min_obs, len(cols) + 1)})."
        return result
    wv = (w[cols] / w[cols].sum()).to_numpy()
    cov = data.cov().to_numpy() * periods_per_year
    sigma = np.sqrt(np.clip(np.diag(cov), 0, None))
    port_var = float(wv @ cov @ wv)
    if port_var <= 1e-16:
        result["reason"] = "Portfolio volatility is zero over the window."
        return result
    port_vol = np.sqrt(port_var)
    marginal = cov @ wv / port_vol
    rc = wv * marginal
    result["portfolio_volatility"] = port_vol
    result["diversification_ratio"] = float(wv @ sigma / port_vol)
    result["contributions"] = pd.DataFrame({
        "instrument_id": cols, "weight": wv, "volatility": sigma, "marginal": marginal,
        "risk_contribution": rc, "risk_share": rc / port_vol,
    })
    return result


def histogram(r: pd.Series, bins: int = 60) -> pd.DataFrame:
    r = r.dropna()
    if r.empty:
        return pd.DataFrame(columns=["left", "right", "count"])
    counts, edges = np.histogram(r, bins=bins)
    return pd.DataFrame({"left": edges[:-1], "right": edges[1:], "count": counts})
