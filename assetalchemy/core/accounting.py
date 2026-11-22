"""Transaction accounting: quantities, cost basis, realized P&L, flows, and broker-level reconciliation.

Conventions
-----------
* Buy: quantity +q; capital deployed = Cash Flow + Fee; fees are capitalized into cost basis.
* Sell: quantity −q; net proceeds = Cash Flow − Fee; realized P&L = net proceeds − cost basis released.
* Transfer: never changes portfolio quantity, cost basis, or cash; only broker-level holdings move.
  Transfer fees are recorded as expenses.
* Dividend: income of Cash Flow − Fee; no quantity change.
* Same-day ordering per instrument: Buy, Transfer, Dividend, Sell, then file order.
* Cost basis: moving average cost (default) or FIFO lots. Arithmetic uses ``Decimal``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from decimal import Decimal, getcontext

import numpy as np
import pandas as pd

from assetalchemy.core.models import Dataset, FindingLog, Severity
from assetalchemy.settings import CostBasisMethod

getcontext().prec = 34
ZERO = Decimal(0)
SNAP = Decimal("1e-9")
_ACTION_ORDER = {"Buy": 0, "Transfer": 1, "Dividend": 2, "Sell": 3}


def _dec(x) -> Decimal:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ZERO
    return Decimal(repr(float(x)))


def _sign(x: Decimal) -> int:
    return (x > 0) - (x < 0)


@dataclass
class Ledger:
    trades: pd.DataFrame  # transactions enriched with position state after each row
    events: pd.DataFrame  # instrument_id, date, quantity, cost_basis, realized (per-day sums)
    flows: pd.DataFrame  # instrument_id, date, buy_cost, sell_net, income, expense, fees, buy_amount, sell_amount
    broker_positions: pd.DataFrame  # broker, instrument_id, quantity, reconcilable


class _AveragePosition:
    __slots__ = ("qty", "basis")

    def __init__(self) -> None:
        self.qty, self.basis = ZERO, ZERO

    def apply(self, dq: Decimal, value: Decimal) -> Decimal:
        """Apply signed quantity dq with signed cash value (cost > 0, proceeds < 0); return realized P&L."""
        if self.qty == 0 or _sign(dq) == _sign(self.qty):
            self.qty += dq
            self.basis += value
            return ZERO
        closing = min(abs(dq), abs(self.qty))
        frac = closing / abs(dq)
        removed = self.basis * closing / abs(self.qty)
        realized = -value * frac - removed
        self.basis -= removed
        self.qty += _sign(dq) * closing
        remaining = abs(dq) - closing
        if remaining > 0:
            self.qty = _sign(dq) * remaining
            self.basis = value * (1 - frac)
        if abs(self.qty) < SNAP:
            realized -= self.basis
            self.qty, self.basis = ZERO, ZERO
        return realized


class _FifoPosition:
    __slots__ = ("lots", "qty", "basis")

    def __init__(self) -> None:
        self.lots: deque[list[Decimal]] = deque()
        self.qty, self.basis = ZERO, ZERO

    def apply(self, dq: Decimal, value: Decimal) -> Decimal:
        if not self.lots or _sign(dq) == _sign(self.lots[0][0]):
            self.lots.append([dq, value])
            self.qty += dq
            self.basis += value
            return ZERO
        remaining, realized = abs(dq), ZERO
        while remaining > 0 and self.lots:
            lot = self.lots[0]
            closing = min(remaining, abs(lot[0]))
            removed = lot[1] * closing / abs(lot[0])
            realized += -value * (closing / abs(dq)) - removed
            lot[0] += _sign(dq) * closing
            lot[1] -= removed
            self.qty += _sign(dq) * closing
            self.basis -= removed
            remaining -= closing
            if abs(lot[0]) < SNAP:
                realized -= lot[1]
                self.basis -= lot[1]
                self.qty -= lot[0]
                self.lots.popleft()
        if remaining > 0:
            new_value = value * remaining / abs(dq)
            self.lots.append([_sign(dq) * remaining, new_value])
            self.qty += _sign(dq) * remaining
            self.basis += new_value
        if not self.lots:
            self.qty, self.basis = ZERO, ZERO
        return realized


def build_flows(tx: pd.DataFrame) -> pd.DataFrame:
    """Vectorized per-instrument, per-day economic flows (EUR)."""
    if tx.empty:
        return pd.DataFrame(columns=["instrument_id", "date", "buy_cost", "sell_net", "income", "expense", "fees", "buy_amount", "sell_amount"])
    a, f = tx["amount"].astype(float), tx["fee"].astype(float)
    buy, sell, div, trf = (tx["action"] == x for x in ("Buy", "Sell", "Dividend", "Transfer"))
    frame = pd.DataFrame({
        "instrument_id": tx["instrument_id"],
        "date": tx["date"],
        "buy_cost": np.where(buy, a + f, 0.0),
        "sell_net": np.where(sell, a - f, 0.0),
        "income": np.where(div, a - f, 0.0),
        "expense": np.where(trf, f, 0.0),
        "fees": f,
        "buy_amount": np.where(buy, a, 0.0),
        "sell_amount": np.where(sell, a, 0.0),
    })
    return frame.groupby(["instrument_id", "date"], as_index=False).sum()


def run_ledger(tx: pd.DataFrame, method: CostBasisMethod, log: FindingLog) -> Ledger:
    D = Dataset.TRANSACTIONS
    columns = ["quantity_after", "cost_basis_after", "avg_cost_after", "realized_pnl", "signed_quantity"]
    if tx.empty:
        trades = tx.copy()
        for c in columns:
            trades[c] = pd.Series(dtype=float)
        return Ledger(trades, pd.DataFrame(columns=["instrument_id", "date", "quantity", "cost_basis", "realized"]), build_flows(tx), pd.DataFrame(columns=["broker", "instrument_id", "quantity", "reconcilable"]))

    order = tx.assign(_a=tx["action"].map(_ACTION_ORDER)).sort_values(["instrument_id", "date", "_a", "txn_id"], kind="stable")
    n = len(order)
    q_after = np.empty(n)
    b_after = np.empty(n)
    realized_arr = np.zeros(n)
    signed = np.zeros(n)
    oversold_rows: dict[str, list[int]] = {}
    position_cls = _FifoPosition if method == CostBasisMethod.FIFO else _AveragePosition

    ids = order["instrument_id"].to_numpy()
    actions = order["action"].to_numpy()
    qtys = order["quantity"].to_numpy(dtype=float)
    amounts = order["amount"].to_numpy(dtype=float)
    fees = order["fee"].to_numpy(dtype=float)
    rows = order["source_row"].to_numpy()

    current_id, pos = None, None
    for k in range(n):
        if ids[k] != current_id:
            current_id, pos = ids[k], position_cls()
        act = actions[k]
        if act == "Buy":
            dq = _dec(qtys[k])
            realized_arr[k] = float(pos.apply(dq, _dec(amounts[k]) + _dec(fees[k])))
            signed[k] = qtys[k]
        elif act == "Sell":
            dq = -_dec(qtys[k])
            if pos.qty + dq < -SNAP:
                oversold_rows.setdefault(current_id, []).append(int(rows[k]))
            realized_arr[k] = float(pos.apply(dq, -(_dec(amounts[k]) - _dec(fees[k]))))
            signed[k] = -qtys[k]
        q_after[k] = float(pos.qty)
        b_after[k] = float(pos.basis)

    for iid, bad in oversold_rows.items():
        log.add(
            Severity.ERROR, D, "Sell exceeds holdings",
            f"{len(bad)} sales of {iid} exceed the quantity held at that date; the position becomes negative.",
            rows=bad, instrument_id=iid, recommendation="Check for missing purchases or mistyped quantities.",
        )

    order = order.drop(columns="_a").assign(
        quantity_after=q_after, cost_basis_after=b_after, realized_pnl=realized_arr, signed_quantity=signed
    )
    order["avg_cost_after"] = np.where(np.abs(order["quantity_after"]) > 1e-12, order["cost_basis_after"] / order["quantity_after"], np.nan)
    trades = order.sort_values("txn_id").reset_index(drop=True)

    last = order.groupby(["instrument_id", "date"], sort=False).agg(quantity=("quantity_after", "last"), cost_basis=("cost_basis_after", "last"), realized=("realized_pnl", "sum")).reset_index()

    negative_end = last.groupby("instrument_id").tail(1)
    for _, row in negative_end[negative_end["quantity"] < -1e-9].iterrows():
        log.add(Severity.ERROR, D, "Negative holdings", f"{row['instrument_id']} ends with a negative quantity ({row['quantity']:.6g}).", instrument_id=row["instrument_id"])

    brokers = _broker_reconciliation(tx, log)
    return Ledger(trades, last, build_flows(tx), brokers)


def _broker_reconciliation(tx: pd.DataFrame, log: FindingLog) -> pd.DataFrame:
    D = Dataset.TRANSACTIONS
    q = tx["quantity"].fillna(0.0)
    delta = np.select(
        [tx["action"] == "Buy", tx["action"] == "Sell", tx["action"] == "Transfer"],
        [q, -q, q * tx["transfer_direction"]],
        0.0,
    )
    moves = tx.assign(delta=delta)
    unknown = tx[(tx["action"] == "Transfer") & ((tx["transfer_direction"] == 0) | (q == 0))]
    unreconcilable = set(unknown["instrument_id"])

    transfers = moves[(moves["action"] == "Transfer") & (moves["transfer_direction"] != 0)]
    if not transfers.empty:
        # Both legs may be booked on different days; they must net to zero per instrument overall.
        net = transfers.groupby("instrument_id")["delta"].sum()
        for iid, total in net.items():
            if abs(total) > 1e-6:
                rows = transfers.loc[transfers["instrument_id"] == iid, "source_row"]
                log.add(
                    Severity.WARNING, D, "Unreconciled broker transfer",
                    f"Transfers of {iid} do not net to zero across brokers (net {total:+.6g} units). Portfolio quantity is "
                    "unaffected (transfers are internal), but broker-level holdings may be wrong.",
                    rows=rows, instrument_id=iid, recommendation="Record both legs of each transfer (out of one broker, into the other).",
                )
                unreconcilable.add(iid)

    ordered = moves.sort_values(["broker", "instrument_id", "date", "txn_id"])
    ordered["running"] = ordered.groupby(["broker", "instrument_id"])["delta"].cumsum()
    neg = ordered[(ordered["running"] < -1e-6) & ~ordered["instrument_id"].isin(unreconcilable)]
    for (broker, iid), sub in neg.groupby(["broker", "instrument_id"]):
        log.add(
            Severity.WARNING, D, "Negative broker holdings",
            f"{iid} at {broker} falls below zero on {sub['date'].min():%Y-%m-%d}; a transfer into this broker is probably missing.",
            rows=sub["source_row"], instrument_id=iid,
        )
    positions = ordered.groupby(["broker", "instrument_id"], as_index=False)["delta"].sum().rename(columns={"delta": "quantity"})
    positions["reconcilable"] = ~positions["instrument_id"].isin(unreconcilable)
    return positions
