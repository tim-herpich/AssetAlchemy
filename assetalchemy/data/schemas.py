"""Input dataset schemas: worksheet names, headers, aliases, and template hints."""

from __future__ import annotations

import re
from dataclasses import dataclass

from assetalchemy.core.models import Dataset


def normalize_header(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("€", "eur")
    text = text.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return re.sub(r"[^a-z0-9]", "", text)


@dataclass(frozen=True)
class ColumnSpec:
    field: str
    header: str
    kind: str  # text | date | number | int | percent
    required: bool = False
    aliases: tuple[str, ...] = ()
    description: str = ""
    width: int = 16
    number_format: str | None = None

    def keys(self) -> set[str]:
        return {normalize_header(self.header), *(normalize_header(a) for a in self.aliases)}


@dataclass(frozen=True)
class DatasetSpec:
    dataset: Dataset
    sheet_name: str
    title: str
    columns: tuple[ColumnSpec, ...]
    sheet_aliases: tuple[str, ...] = ()
    optional_dataset: bool = False
    ignored_headers: tuple[str, ...] = ()

    @property
    def headers(self) -> list[str]:
        return [c.header for c in self.columns]

    def column(self, field: str) -> ColumnSpec:
        return next(c for c in self.columns if c.field == field)

    def sheet_keys(self) -> set[str]:
        return {normalize_header(self.sheet_name), *(normalize_header(a) for a in self.sheet_aliases)}


TRANSACTIONS = DatasetSpec(
    dataset=Dataset.TRANSACTIONS,
    sheet_name="Transactions",
    title=(
        "TRANSACTIONS — one row per trade. Buy/Sell amounts are positive EUR (direction comes from Action); "
        "fees are separate. Append rows in any order; no formulas required."
    ),
    columns=(
        ColumnSpec("broker", "Broker", "text", False, ("account", "platform", "depot"), "Broker or investment platform", 16),
        ColumnSpec("product", "Product", "text", False, ("instrument", "name", "security", "productname"), "Instrument name", 30),
        ColumnSpec("isin", "ISIN", "text", False, ("isincode", "identifier"), "12-character ISIN (preferred identifier)", 16),
        ColumnSpec("date", "Date", "date", True, ("tradedate", "executiondate", "transactiondate"), "Execution date", 12, "yyyy-mm-dd"),
        ColumnSpec("exchange", "Exchange", "text", False, ("venue", "market", "tradingvenue"), "Exchange or trading venue", 12),
        ColumnSpec("action", "Action", "text", True, ("type", "transactiontype", "side"), "Buy, Sell, Transfer, Transfer In, Transfer Out, Dividend", 12),
        ColumnSpec("quantity", "Quantity", "number", False, ("qty", "shares", "units"), "Units (fractional allowed). Transfers: + into / − out of this broker", 12, "#,##0.######"),
        ColumnSpec("price", "Price in €", "number", False, ("price", "priceeur", "executionprice"), "Execution price per unit in EUR", 13, "#,##0.00##"),
        ColumnSpec("cash_flow", "Cash Flow in €", "number", False, ("cashflow", "amount", "amountineur", "value", "cashfloweur"), "Gross trade value in EUR (positive)", 15, "#,##0.00"),
        ColumnSpec("fee", "Fee in €", "number", False, ("fee", "fees", "feeeur", "commission", "costs"), "Transaction fees in EUR", 11, "#,##0.00"),
    ),
    sheet_aliases=("All Transactions", "Trades", "Transaction"),
)

PRICES = DatasetSpec(
    dataset=Dataset.PRICES,
    sheet_name="Historical_Prices",
    title="HISTORICAL PRICES — one row per instrument and date (EUR). Any order; append new dates or instruments freely.",
    columns=(
        ColumnSpec("product", "Product", "text", False, ("instrument", "name", "security"), "Instrument name", 30),
        ColumnSpec("isin", "ISIN", "text", False, ("isincode", "identifier"), "Instrument identifier", 16),
        ColumnSpec("date", "Date", "date", True, ("pricedate", "valuedate"), "Observation date", 12, "yyyy-mm-dd"),
        ColumnSpec("price", "Price", "number", True, ("close", "priceineur", "closeprice", "priceeur"), "Market price in EUR", 12, "#,##0.00##"),
    ),
    sheet_aliases=("Historical Prices", "Prices", "Price History"),
    ignored_headers=("Lookup Key",),
)

RISK_FREE = DatasetSpec(
    dataset=Dataset.RISK_FREE,
    sheet_name="Risk_Free_Rates",
    title="RISK-FREE RATES — annual government bond yields as decimals (0.025 = 2.5%). Negative yields are valid.",
    columns=(
        ColumnSpec("year", "Year", "int", True, (), "Calendar year", 8, "0"),
        ColumnSpec("country", "Country", "text", True, ("issuer",), "Government bond issuer", 14),
        ColumnSpec("y1", "1Y-Yield", "percent", False, ("1y", "1yyield", "yield1y"), "1-year yield (decimal)", 11, "0.000%"),
        ColumnSpec("y3", "3Y-Yield", "percent", False, ("3y", "yield3y"), "3-year yield (decimal)", 11, "0.000%"),
        ColumnSpec("y5", "5Y-Yield", "percent", False, ("5y", "yield5y"), "5-year yield (decimal)", 11, "0.000%"),
        ColumnSpec("y10", "10Y-Yield", "percent", False, ("10y", "yield10y"), "10-year yield (decimal)", 11, "0.000%"),
        ColumnSpec("y20", "20Y-Yield", "percent", False, ("20y", "yield20y"), "20-year yield (decimal)", 11, "0.000%"),
        ColumnSpec("y30", "30Y-Yield", "percent", False, ("30y", "yield30y"), "30-year yield (decimal)", 11, "0.000%"),
    ),
    sheet_aliases=("Risk-Free Rates", "Risk Free Rates", "Riskfree", "Risk-Free Government Bonds", "Government Bonds"),
)

COMPOSITION = DatasetSpec(
    dataset=Dataset.COMPOSITION,
    sheet_name="Portfolio_Composition",
    title="PORTFOLIO COMPOSITION (optional) — target weights per year as decimals (0.60 = 60%); tolerance in absolute points (0.05 = 5 pp).",
    columns=(
        ColumnSpec("year", "Year", "int", True, (), "Year the targets apply to", 8, "0"),
        ColumnSpec("instrument", "Instrument", "text", False, ("product", "name"), "Instrument name", 30),
        ColumnSpec("isin", "ISIN", "text", False, ("isincode", "identifier"), "Instrument identifier", 16),
        ColumnSpec("target_weight", "Target Weight in Portfolio", "percent", True, ("targetweight", "weight", "target"), "Target weight (decimal)", 14, "0.00%"),
        ColumnSpec("tolerance", "Weight Deviation Tolerance", "percent", False, ("tolerance", "deviationtolerance", "band"), "Allowed absolute deviation (decimal)", 14, "0.00%"),
    ),
    sheet_aliases=("Portfolio Composition", "Target Allocation", "Targets", "Composition"),
    optional_dataset=True,
)

CASH = DatasetSpec(
    dataset=Dataset.CASH,
    sheet_name="Cash_Movements",
    title=(
        "CASH MOVEMENTS (optional) — external deposits/withdrawals and cash income/costs in EUR (positive amounts). "
        "Enables exact cash-aware portfolio accounting."
    ),
    columns=(
        ColumnSpec("date", "Date", "date", True, ("valuedate", "bookingdate"), "Booking date", 12, "yyyy-mm-dd"),
        ColumnSpec("broker", "Broker", "text", False, ("account", "platform"), "Account / broker", 16),
        ColumnSpec("type", "Type", "text", True, ("movement", "movementtype"), "Deposit, Withdrawal, Dividend, Interest, Fee", 12),
        ColumnSpec("amount", "Amount in €", "number", True, ("amount", "amounteur", "value"), "Positive amount in EUR", 14, "#,##0.00"),
        ColumnSpec("isin", "ISIN", "text", False, (), "Related instrument (optional, e.g. dividends)", 16),
        ColumnSpec("note", "Note", "text", False, ("description", "comment", "memo"), "Free text", 30),
    ),
    sheet_aliases=("Cash Movements", "Cash", "Cash Ledger", "Deposits"),
    optional_dataset=True,
)

CORE_SPECS: tuple[DatasetSpec, ...] = (TRANSACTIONS, PRICES, RISK_FREE, COMPOSITION)
ALL_SPECS: tuple[DatasetSpec, ...] = (*CORE_SPECS, CASH)
SPEC_BY_DATASET = {s.dataset: s for s in ALL_SPECS}

# Legacy workbook: broker-specific 9-column blocks to the right of the consolidated A:J table.
LEGACY_BLOCK_FIELDS = ("product", "isin", "date", "exchange", "action", "quantity", "price", "cash_flow", "fee")
LEGACY_BLOCK_BROKERS = {11: "DEGIRO SUISSE", 21: "DKB", 31: "DEGIRO IRELAND"}  # zero-based start columns L, V, AF

TRANSACTION_ACTIONS = {
    "buy": ("Buy", 0),
    "kauf": ("Buy", 0),
    "purchase": ("Buy", 0),
    "sell": ("Sell", 0),
    "verkauf": ("Sell", 0),
    "sale": ("Sell", 0),
    "transfer": ("Transfer", 0),
    "transferin": ("Transfer", 1),
    "transferout": ("Transfer", -1),
    "depotuebertrag": ("Transfer", 0),
    "dividend": ("Dividend", 0),
    "distribution": ("Dividend", 0),
    "dividende": ("Dividend", 0),
    "ausschuettung": ("Dividend", 0),
}

CASH_TYPES = {
    "deposit": "Deposit",
    "contribution": "Deposit",
    "einzahlung": "Deposit",
    "withdrawal": "Withdrawal",
    "auszahlung": "Withdrawal",
    "dividend": "Dividend",
    "distribution": "Dividend",
    "interest": "Interest",
    "zinsen": "Interest",
    "fee": "Fee",
    "custodyfee": "Fee",
    "tax": "Fee",
}
