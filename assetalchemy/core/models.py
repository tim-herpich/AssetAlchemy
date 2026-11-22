"""Normalized domain entities shared by the data layer, engine, and UI."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class Dataset(StrEnum):
    TRANSACTIONS = "Transactions"
    PRICES = "Historical_Prices"
    RISK_FREE = "Risk_Free_Rates"
    COMPOSITION = "Portfolio_Composition"
    CASH = "Cash_Movements"
    ANALYSIS = "Analysis"


class Action(StrEnum):
    BUY = "Buy"
    SELL = "Sell"
    TRANSFER = "Transfer"
    DIVIDEND = "Dividend"


class CashType(StrEnum):
    DEPOSIT = "Deposit"
    WITHDRAWAL = "Withdrawal"
    DIVIDEND = "Dividend"
    INTEREST = "Interest"
    FEE = "Fee"


PORTFOLIO_ID = "__PORTFOLIO__"
CASH_ID = "__CASH__"


@dataclass(slots=True)
class Finding:
    severity: Severity
    dataset: str
    category: str
    message: str
    rows: tuple[int, ...] = ()
    instrument_id: str | None = None
    recommendation: str | None = None

    def as_dict(self) -> dict:
        rows = list(self.rows)
        preview = ", ".join(str(r) for r in rows[:12]) + (f" … (+{len(rows) - 12})" if len(rows) > 12 else "")
        return {
            "severity": str(self.severity),
            "dataset": str(self.dataset),
            "category": self.category,
            "message": self.message,
            "instrument_id": self.instrument_id,
            "rows": preview,
            "row_count": len(rows),
            "recommendation": self.recommendation,
        }


FINDING_COLUMNS = ["severity", "dataset", "category", "message", "instrument_id", "rows", "row_count", "recommendation"]


class FindingLog:
    """Append-only collection of validation findings."""

    def __init__(self, items: list[Finding] | None = None) -> None:
        self.items: list[Finding] = list(items or [])

    def add(
        self,
        severity: Severity,
        dataset: str,
        category: str,
        message: str,
        rows=(),
        instrument_id: str | None = None,
        recommendation: str | None = None,
    ) -> None:
        clean_rows = tuple(int(r) for r in rows if r is not None and not pd.isna(r))
        self.items.append(Finding(severity, str(dataset), category, message, clean_rows, instrument_id, recommendation))

    def extend(self, other: "FindingLog | list[Finding]") -> None:
        self.items.extend(other.items if isinstance(other, FindingLog) else other)

    def count(self, severity: Severity) -> int:
        return sum(1 for f in self.items if f.severity == severity)

    def to_frame(self) -> pd.DataFrame:
        if not self.items:
            return pd.DataFrame(columns=FINDING_COLUMNS)
        order = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
        frame = pd.DataFrame([f.as_dict() for f in sorted(self.items, key=lambda f: order[f.severity])])
        return frame[FINDING_COLUMNS]


TRANSACTION_COLUMNS = [
    "txn_id", "source_row", "source_block", "broker", "instrument_id", "isin", "product", "date",
    "exchange", "action", "raw_action", "quantity", "price", "amount", "fee", "transfer_direction",
]
PRICE_COLUMNS = ["instrument_id", "date", "price", "source_row"]
RISK_FREE_COLUMNS = ["year", "country", "maturity", "yield", "source_row"]
TARGET_COLUMNS = ["year", "instrument_id", "instrument", "target_weight", "tolerance", "source_row"]
CASH_COLUMNS = ["date", "broker", "type", "amount", "instrument_id", "note", "source_row"]
INSTRUMENT_COLUMNS = ["instrument_id", "isin", "name", "isin_valid", "id_source"]
IMPORT_SUMMARY_COLUMNS = ["dataset", "source", "rows_read", "rows_imported", "rows_excluded"]


def empty_frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})


@dataclass
class PortfolioInputs:
    """Normalized, validated input datasets ready for the analytics engine."""

    instruments: pd.DataFrame
    transactions: pd.DataFrame
    prices: pd.DataFrame
    risk_free: pd.DataFrame
    targets: pd.DataFrame
    cash_movements: pd.DataFrame
    findings: FindingLog = field(default_factory=FindingLog)
    import_summary: pd.DataFrame = field(default_factory=lambda: empty_frame(IMPORT_SUMMARY_COLUMNS))
    source_label: str = "Uploaded portfolio"
    is_demo: bool = False

    def digest(self) -> str:
        h = hashlib.sha256()
        for frame in (self.instruments, self.transactions, self.prices, self.risk_free, self.targets, self.cash_movements):
            h.update(pd.util.hash_pandas_object(frame.astype(str), index=False).values.tobytes())
            h.update(b"|")
        h.update(self.source_label.encode())
        return h.hexdigest()[:20]

    def instrument_names(self) -> dict[str, str]:
        return dict(zip(self.instruments["instrument_id"], self.instruments["name"]))

    @property
    def has_cash_ledger(self) -> bool:
        return not self.cash_movements.empty
