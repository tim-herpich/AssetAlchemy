"""Allocation versus targets, tolerance bands, and drift history.

Investment base: weights are measured against the total market value of securities (modeled cash is shown
separately). Targets are linked by ISIN. For a year without targets the policy either carries forward the
most recent earlier year (default) or leaves the year without targets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from assetalchemy.settings import TargetPolicy


def applicable_year(target_years: list[int], year: int, policy: TargetPolicy) -> int | None:
    if year in target_years:
        return year
    if policy == TargetPolicy.CARRY_FORWARD:
        earlier = [y for y in target_years if y < year]
        return max(earlier) if earlier else None
    return None


def targets_for(targets: pd.DataFrame, year: int, policy: TargetPolicy) -> tuple[pd.DataFrame, int | None]:
    if targets.empty:
        return targets, None
    y = applicable_year(sorted(targets["year"].unique().tolist()), year, policy)
    if y is None:
        return targets.iloc[0:0], None
    return targets[targets["year"] == y].copy(), y


def allocation_snapshot(market_values: pd.Series, targets_year: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    mv = market_values[market_values.abs() > 1e-9]
    total = float(mv.sum())
    tgt = targets_year.set_index("instrument_id") if not targets_year.empty else pd.DataFrame(columns=["target_weight", "tolerance"])
    ids = sorted(set(mv.index) | set(tgt.index))
    rows = []
    for iid in ids:
        value = float(mv.get(iid, 0.0))
        weight = value / total if total > 0 else np.nan
        target = float(tgt.at[iid, "target_weight"]) if iid in tgt.index else (0.0 if not tgt.empty else np.nan)
        tol = float(tgt.at[iid, "tolerance"]) if iid in tgt.index and pd.notna(tgt.at[iid, "tolerance"]) else np.nan
        dev = weight - target if not np.isnan(target) else np.nan
        if tgt.empty:
            status = "No targets"
        elif iid not in tgt.index:
            status = "Untargeted holding"
        elif np.isnan(tol):
            status = "No tolerance"
        elif dev > tol + 1e-12:
            status = "Above band"
        elif dev < -tol - 1e-12:
            status = "Below band"
        else:
            status = "Within band"
        rows.append({
            "instrument_id": iid, "name": names.get(iid, iid), "market_value": value, "weight": weight,
            "target_weight": target, "tolerance": tol,
            "lower": target - tol if not np.isnan(tol) else np.nan, "upper": target + tol if not np.isnan(tol) else np.nan,
            "deviation": dev, "value_gap": target * total - value if not np.isnan(target) else np.nan, "status": status,
        })
    return pd.DataFrame(rows)


def target_matrix(targets: pd.DataFrame, dates: pd.DatetimeIndex, ids: list[str], policy: TargetPolicy) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Applicable target weight and tolerance per date (NaN where no target year applies)."""
    weights = pd.DataFrame(np.nan, index=dates, columns=ids)
    tols = pd.DataFrame(np.nan, index=dates, columns=ids)
    applied = pd.Series(pd.NA, index=dates, dtype="Int64")
    if targets.empty or len(dates) == 0:
        return weights, tols, applied
    years = sorted(targets["year"].unique().tolist())
    for year in np.unique(dates.year):
        y = applicable_year(years, int(year), policy)
        if y is None:
            continue
        mask = dates.year == year
        sub = targets[targets["year"] == y].set_index("instrument_id")
        row_w = pd.Series(0.0, index=ids)
        row_w.update(sub["target_weight"].reindex(ids).dropna())
        weights.loc[mask] = row_w.to_numpy()
        tols.loc[mask] = sub["tolerance"].reindex(ids).to_numpy()
        applied[mask] = y
    return weights, tols, applied


def drift_history(weights: pd.DataFrame, target_w: pd.DataFrame, target_tol: pd.DataFrame) -> pd.DataFrame:
    w = weights.fillna(0.0)
    has_target = target_w.notna().any(axis=1)
    dev = w - target_w.fillna(0.0)
    breach = (dev.abs() > target_tol + 1e-12) & target_tol.notna()
    out = pd.DataFrame({
        "total_drift": (0.5 * dev.abs().sum(axis=1)).where(has_target),
        "max_abs_deviation": dev.abs().max(axis=1).where(has_target),
        "breaches": breach.sum(axis=1).where(has_target),
    })
    return out
