"""Rebalancing suggestions: full rebalance and buy-only allocation of new money.

Buy-only allocation solves  min Σ (MV_i + x_i − t_i·T)²  s.t.  x_i ≥ 0, Σ x_i = A  (T = current value + A),
whose solution is a water-filling rule x_i = max(0, d_i − μ) with deficits d_i = t_i·T − MV_i.
Whole-share rounding (default) floors each order, then greedily buys single shares of the instrument with the
largest remaining deficit while budget allows. Fees = fixed per order + basis points of order value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TradeCosts:
    fixed_fee: float = 0.0
    fee_bps: float = 0.0
    min_trade: float = 0.0
    fractional: bool = False

    def fee(self, value: float) -> float:
        return self.fixed_fee + abs(value) * self.fee_bps / 10_000 if abs(value) > 0 else 0.0


def _prepare(snapshot: pd.DataFrame, prices: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    df = snapshot[["instrument_id", "name", "market_value", "target_weight"]].copy()
    df["target_weight"] = df["target_weight"].fillna(0.0)
    df["price"] = df["instrument_id"].map(prices)
    total_target = df["target_weight"].sum()
    if total_target <= 0:
        return df.iloc[0:0], ["No target weights apply; rebalancing is not possible."]
    if abs(total_target - 1.0) > 1e-6:
        notes.append(f"Target weights sum to {total_target:.2%}; they are normalized to 100% for these suggestions.")
        df["target_weight"] = df["target_weight"] / total_target
    unpriced = df[(df["price"].isna() | (df["price"] <= 0)) & (df["target_weight"] > 0)]
    if not unpriced.empty:
        notes.append("No current price for " + ", ".join(unpriced["name"]) + "; excluded from orders.")
    return df, notes


def water_fill(deficits: np.ndarray, amount: float) -> np.ndarray:
    if len(deficits) == 0 or amount <= 0:
        return np.zeros_like(deficits)
    d = np.sort(deficits)[::-1]
    csum = np.cumsum(d)
    mu = (csum[-1] - amount) / len(d)
    for k in range(1, len(d) + 1):
        mu = (csum[k - 1] - amount) / k
        if k == len(d) or d[k] <= mu:
            break
    return np.maximum(deficits - mu, 0.0)


def _orders_frame(df: pd.DataFrame, shares: np.ndarray, costs: TradeCosts, total_after: float) -> pd.DataFrame:
    value = shares * df["price"].fillna(0.0).to_numpy()
    fees = np.array([costs.fee(v) for v in value])
    out = df.assign(shares=shares, order_value=value, fee=fees)
    out["side"] = np.where(value > 0, "Buy", np.where(value < 0, "Sell", "—"))
    out["value_after"] = out["market_value"] + out["order_value"]
    out["weight_after"] = out["value_after"] / total_after if total_after > 0 else np.nan
    out["weight_before"] = out["market_value"] / out["market_value"].sum() if out["market_value"].sum() > 0 else np.nan
    return out


def invest_contribution(snapshot: pd.DataFrame, prices: pd.Series, amount: float, costs: TradeCosts) -> tuple[pd.DataFrame, dict]:
    df, notes = _prepare(snapshot, prices)
    if df.empty or amount <= 0:
        return pd.DataFrame(), {"notes": notes or ["Enter a positive amount."], "invested": 0.0, "fees": 0.0, "residual": amount}
    eligible = (df["target_weight"] > 0) & df["price"].gt(0)
    total = float(df["market_value"].sum()) + amount
    deficits = (df["target_weight"] * total - df["market_value"]).to_numpy()
    ideal = np.zeros(len(df))
    ideal[eligible.to_numpy()] = water_fill(deficits[eligible.to_numpy()], amount)
    price = df["price"].fillna(0.0).to_numpy()
    shares = np.zeros(len(df))
    for i in np.where(ideal > 0)[0]:
        if ideal[i] < max(costs.min_trade, 1e-9) or ideal[i] <= costs.fixed_fee:
            continue
        net = (ideal[i] - costs.fixed_fee) / (1 + costs.fee_bps / 10_000)
        shares[i] = net / price[i] if costs.fractional else np.floor(net / price[i])
    spent = lambda s: float(np.sum(s * price) + sum(costs.fee(v) for v in s * price))  # noqa: E731
    if not costs.fractional:
        budget_left = amount - spent(shares)
        candidates = set(np.where(eligible.to_numpy())[0])
        for _ in range(10_000):
            if not candidates:
                break
            remaining = deficits - shares * price
            i = max(candidates, key=lambda j: remaining[j])
            marginal = price[i] * (1 + costs.fee_bps / 10_000) + (costs.fixed_fee if shares[i] == 0 else 0.0)
            new_value = (shares[i] + 1) * price[i]
            if marginal <= budget_left + 1e-9 and remaining[i] > 0 and new_value >= costs.min_trade:
                shares[i] += 1
                budget_left -= marginal
            else:
                candidates.discard(i)
    used = spent(shares)
    orders = _orders_frame(df, shares, costs, float(df["market_value"].sum()) + float(np.sum(shares * price)))
    if not costs.fractional:
        notes.append("Whole shares only (enable fractional shares if your broker supports them).")
    summary = {"notes": notes, "invested": float(np.sum(shares * price)), "fees": used - float(np.sum(shares * price)), "residual": amount - used}
    return orders[orders["shares"] != 0].reset_index(drop=True), summary


def full_rebalance(snapshot: pd.DataFrame, prices: pd.Series, costs: TradeCosts, extra_cash: float = 0.0) -> tuple[pd.DataFrame, dict]:
    df, notes = _prepare(snapshot, prices)
    if df.empty:
        return pd.DataFrame(), {"notes": notes, "buys": 0.0, "sells": 0.0, "fees": 0.0, "net_cash": extra_cash}
    price = df["price"].fillna(0.0).to_numpy()
    total = float(df["market_value"].sum()) + extra_cash
    gap = (df["target_weight"] * total - df["market_value"]).to_numpy()
    tradable = price > 0
    raw = np.where(tradable, gap / np.where(tradable, price, 1.0), 0.0)
    shares = raw if costs.fractional else np.trunc(raw)
    held_qty = np.where(tradable, df["market_value"].to_numpy() / np.where(tradable, price, 1.0), 0.0)
    shares = np.maximum(shares, -held_qty)
    small = np.abs(shares * price) < max(costs.min_trade, 1e-9)
    shares[small] = 0.0

    def net_cash(s):
        v = s * price
        return extra_cash - float(np.sum(v)) - sum(costs.fee(x) for x in v)

    if not costs.fractional:
        for _ in range(10_000):
            if net_cash(shares) >= -1e-9:
                break
            buys = np.where(shares > 0)[0]
            if len(buys) == 0:
                break
            after = df["market_value"].to_numpy() + shares * price - df["target_weight"].to_numpy() * total
            i = buys[np.argmax(after[buys])]
            shares[i] -= 1
    else:
        deficit = net_cash(shares)
        if deficit < 0:
            buys = shares > 0
            scale = max(0.0, 1 + deficit / float(np.sum(shares[buys] * price[buys]))) if buys.any() else 1.0
            shares[buys] *= scale
    orders = _orders_frame(df, shares, costs, total)
    value = shares * price
    summary = {
        "notes": notes + ([] if costs.fractional else ["Whole shares only."]),
        "buys": float(value[value > 0].sum()), "sells": float(-value[value < 0].sum()),
        "fees": float(sum(costs.fee(v) for v in value)), "net_cash": net_cash(shares),
        "turnover": float(np.abs(value).sum() / (2 * total)) if total > 0 else 0.0,
    }
    return orders[orders["shares"] != 0].reset_index(drop=True), summary
