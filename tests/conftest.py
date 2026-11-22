from __future__ import annotations

import pandas as pd
import pytest

from assetalchemy.core.engine import analyze
from assetalchemy.core.models import Dataset
from assetalchemy.data.loader import load_demo, load_frames
from assetalchemy.settings import AnalysisSettings, ImportSettings

ISIN_A = "IE00B4L5Y983"
ISIN_B = "IE00BKM4GZ66"
ISIN_C = "IE00BF4RFH31"

TX_COLUMNS = ["Broker", "Product", "ISIN", "Date", "Exchange", "Action", "Quantity", "Price in €", "Cash Flow in €", "Fee in €"]


def tx(*rows) -> pd.DataFrame:
    """rows: (broker, isin, date, action, quantity, price, cash_flow, fee)."""
    records = []
    for broker, isin, date, action, qty, price, cash, fee in rows:
        records.append({"Broker": broker, "Product": f"Fund {isin[-4:]}", "ISIN": isin, "Date": date, "Exchange": "XETRA",
                        "Action": action, "Quantity": qty, "Price in €": price, "Cash Flow in €": cash, "Fee in €": fee})
    return pd.DataFrame(records, columns=TX_COLUMNS)


def px(series: dict[str, dict[str, float]]) -> pd.DataFrame:
    records = [{"Product": f"Fund {isin[-4:]}", "ISIN": isin, "Date": d, "Price": p} for isin, obs in series.items() for d, p in obs.items()]
    return pd.DataFrame(records, columns=["Product", "ISIN", "Date", "Price"])


def rf_table(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Year", "Country", "1Y-Yield", "3Y-Yield", "5Y-Yield", "10Y-Yield", "20Y-Yield", "30Y-Yield"])


def targets(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Year", "Instrument", "ISIN", "Target Weight in Portfolio", "Weight Deviation Tolerance"])


def build_inputs(transactions=None, prices=None, rf=None, composition=None, cash=None, import_settings: ImportSettings | None = None):
    frames = {}
    if transactions is not None:
        frames[Dataset.TRANSACTIONS] = transactions
    if prices is not None:
        frames[Dataset.PRICES] = prices
    if rf is not None:
        frames[Dataset.RISK_FREE] = rf
    if composition is not None:
        frames[Dataset.COMPOSITION] = composition
    if cash is not None:
        frames[Dataset.CASH] = cash
    return load_frames(frames, import_settings)


def run(transactions=None, prices=None, rf=None, composition=None, cash=None, settings: AnalysisSettings | None = None, import_settings=None):
    return analyze(build_inputs(transactions, prices, rf, composition, cash, import_settings), settings or AnalysisSettings())


def categories(findings) -> set[str]:
    return {f.category for f in findings.items}


def business_prices(isin: str, start: str, end: str, start_price: float = 100.0, daily: float = 0.0004) -> dict[str, float]:
    days = pd.bdate_range(start, end)
    return {d.strftime("%Y-%m-%d"): round(start_price * (1 + daily) ** i, 6) for i, d in enumerate(days)}


@pytest.fixture(scope="session")
def demo_inputs():
    return load_demo()


@pytest.fixture(scope="session")
def demo(demo_inputs):
    return analyze(demo_inputs, AnalysisSettings())
