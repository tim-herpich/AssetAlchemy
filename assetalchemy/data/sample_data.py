"""Deterministic SYNTHETIC demonstration portfolio (not real market data).

Prices come from a seeded regime-switching factor model; ISINs are synthetic but checksum-valid.
The data deliberately exercises: multiple brokers, monthly fractional savings plans, whole-share buys,
partial and complete sales, a reconciled broker migration (transfer pair), distributions, exchange holidays,
a short price gap, a duplicate price row, unsorted appended prices, negative yields, a missing
risk-free year, and changing target allocations with a missing target year.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from assetalchemy.core.models import Dataset
from assetalchemy.data.isin import make_isin

DEMO_LABEL = "Demo portfolio · synthetic data"
DEMO_START = pd.Timestamp("2019-01-02")
DEMO_END = pd.Timestamp("2026-11-20")
SEED = 20190102

WORLD = ("Synthetic Global Equity ETF", make_isin("IE00SYNWLD0"))
EM = ("Synthetic Emerging Markets ETF", make_isin("IE00SYNEMK0"))
SMALL = ("Synthetic World Small Cap ETF", make_isin("IE00SYNSMC0"))
BOND = ("Synthetic Euro Government Bond ETF", make_isin("LU0SYNBOND0"))
GOLD = ("Synthetic Physical Gold ETC", make_isin("DE000SYNGLD"))

# (start, end, annual drift, annual vol) for the equity factor
EQUITY_REGIMES = [
    ("2019-01-01", "2020-02-19", 0.18, 0.11),
    ("2020-02-20", "2020-03-23", -4.2, 0.48),
    ("2020-03-24", "2020-12-31", 0.42, 0.24),
    ("2021-01-01", "2021-12-31", 0.19, 0.12),
    ("2022-01-01", "2022-10-12", -0.30, 0.22),
    ("2022-10-13", "2023-07-31", 0.20, 0.15),
    ("2023-08-01", "2023-10-27", -0.30, 0.14),
    ("2023-10-28", "2024-12-31", 0.21, 0.11),
    ("2025-01-01", "2025-04-08", -0.55, 0.26),
    ("2025-04-09", "2025-12-31", 0.24, 0.15),
    ("2026-01-01", "2026-12-31", 0.05, 0.14),
]
BOND_REGIMES = [
    ("2019-01-01", "2021-12-31", 0.012, 0.035),
    ("2022-01-01", "2022-12-31", -0.17, 0.075),
    ("2023-01-01", "2023-12-31", 0.065, 0.055),
    ("2024-01-01", "2026-12-31", 0.020, 0.045),
]
GOLD_REGIMES = [
    ("2019-01-01", "2022-12-31", 0.05, 0.14),
    ("2023-01-01", "2025-10-31", 0.24, 0.15),
    ("2025-11-01", "2026-12-31", 0.02, 0.18),
]

INSTRUMENT_MODEL = {
    # isin: (start price, equity beta, bond beta, gold beta, idiosyncratic daily vol, annual alpha, first price date)
    WORLD[1]: (58.40, 1.00, 0.0, 0.0, 0.0025, 0.000, "2019-01-02"),
    EM[1]: (24.10, 1.10, 0.0, 0.0, 0.0060, -0.035, "2019-01-02"),
    SMALL[1]: (39.80, 1.22, 0.0, 0.0, 0.0050, -0.015, "2019-01-02"),
    BOND[1]: (101.20, 0.04, 1.0, 0.0, 0.0010, 0.000, "2020-06-01"),
    GOLD[1]: (36.70, -0.05, 0.0, 1.0, 0.0030, 0.000, "2020-12-01"),
}


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def exchange_holidays(years) -> set[pd.Timestamp]:
    out = set()
    for y in years:
        easter = _easter(y)
        for d in (date(y, 1, 1), date(y, 5, 1), date(y, 12, 24), date(y, 12, 25), date(y, 12, 26), date(y, 12, 31),
                  easter - timedelta(days=2), easter + timedelta(days=1)):
            out.add(pd.Timestamp(d))
    return out


def trading_days() -> pd.DatetimeIndex:
    days = pd.bdate_range(DEMO_START, DEMO_END)
    holidays = exchange_holidays(range(DEMO_START.year, DEMO_END.year + 1))
    return days[~days.isin(list(holidays))]


def _factor(days: pd.DatetimeIndex, regimes, rng: np.random.Generator) -> np.ndarray:
    """Regime returns whose noise is demeaned per regime, so each regime realizes its designed drift."""
    out = np.zeros(len(days))
    for start, end, mu, vol in regimes:
        mask = (days >= start) & (days <= end)
        n = int(mask.sum())
        if n:
            noise = rng.standard_normal(n)
            noise = noise - noise.mean() if n > 1 else noise * 0
            out[mask] = (mu - 0.5 * vol**2) / 252 + vol / np.sqrt(252) * noise
    return out


def _demeaned_by_year(days: pd.DatetimeIndex, noise: np.ndarray) -> np.ndarray:
    out = noise.copy()
    for year in np.unique(days.year):
        m = days.year == year
        out[m] -= out[m].mean()
    return out


def synthetic_prices() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    days = trading_days()
    eq, bd, gd = _factor(days, EQUITY_REGIMES, rng), _factor(days, BOND_REGIMES, rng), _factor(days, GOLD_REGIMES, rng)
    names = {i: n for n, i in (WORLD, EM, SMALL, BOND, GOLD)}
    frames = []
    for isin, (p0, b_eq, b_bd, b_gd, idio, alpha, first) in INSTRUMENT_MODEL.items():
        noise = _demeaned_by_year(days, idio * rng.standard_normal(len(days)))
        logret = b_eq * eq + b_bd * bd + b_gd * gd + alpha / 252 + noise
        level = p0 * np.exp(np.cumsum(logret))
        frame = pd.DataFrame({"Product": names[isin], "ISIN": isin, "Date": days, "Price": np.round(level, 4)})
        frames.append(frame[frame["Date"] >= first])
    prices = pd.concat(frames, ignore_index=True)
    gap = (prices["ISIN"] == SMALL[1]) & prices["Date"].between("2023-06-12", "2023-06-14")
    prices = prices[~gap]
    return prices.reset_index(drop=True)


def _price_lookup(prices: pd.DataFrame):
    table = prices.pivot(index="Date", columns="ISIN", values="Price").sort_index().ffill()

    def at(isin: str, day: pd.Timestamp) -> tuple[pd.Timestamp, float]:
        pos = table.index.searchsorted(day)
        pos = min(pos, len(table.index) - 1)
        d = table.index[pos]
        return d, float(table.at[d, isin])

    return at


def synthetic_transactions(prices: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    at = _price_lookup(prices)
    rows: list[dict] = []

    def trade(broker, inst, day, action, *, amount=None, quantity=None, fee=1.0, whole=False, exchange="XETRA"):
        d, close = at(inst[1], pd.Timestamp(day))
        spread = 1 + (0.0006 if action == "Buy" else -0.0006) * rng.uniform(0.2, 1.0)
        px = round(close * spread, 4)
        if quantity is None:
            quantity = np.floor(amount / px) if whole else round(amount / px, 6)
        quantity = float(quantity)
        if quantity <= 0:
            return 0.0
        rows.append({"Broker": broker, "Product": inst[0], "ISIN": inst[1], "Date": d, "Exchange": exchange,
                     "Action": action, "Quantity": quantity, "Price in €": px,
                     "Cash Flow in €": round(quantity * px, 2), "Fee in €": fee})
        return quantity

    def held_at(isin: str, day, broker: str | None = None) -> float:
        d = pd.Timestamp(day)
        total = 0.0
        for r in rows:
            if r["ISIN"] != isin or r["Date"] > d or (broker and r["Broker"] != broker):
                continue
            if r["Action"] == "Buy":
                total += r["Quantity"]
            elif r["Action"] == "Sell":
                total -= r["Quantity"]
            elif r["Action"] == "Transfer" and broker:
                total += r["Quantity"]
        return round(total, 6)

    # DEGIRO SUISSE: quarterly whole-share buys of the global ETF until the broker migration.
    for day in pd.date_range("2019-01-01", "2021-12-31", freq="QS-JAN") + pd.Timedelta(days=9):
        trade("DEGIRO SUISSE", WORLD, day, "Buy", amount=2400, fee=2.00, whole=True)

    # Broker migration DEGIRO SUISSE -> DEGIRO IRELAND (reconciled transfer pair, no cash, no P&L).
    migration, _ = at(WORLD[1], pd.Timestamp("2022-03-15"))
    moved = held_at(WORLD[1], migration, "DEGIRO SUISSE")
    for broker, qty in (("DEGIRO SUISSE", -moved), ("DEGIRO IRELAND", moved)):
        rows.append({"Broker": broker, "Product": WORLD[0], "ISIN": WORLD[1], "Date": migration, "Exchange": "XETRA",
                     "Action": "Transfer", "Quantity": qty, "Price in €": None, "Cash Flow in €": None, "Fee in €": 0.0})

    # DEGIRO IRELAND: monthly whole-share global ETF buys after migration.
    for day in pd.date_range("2022-04-01", DEMO_END, freq="MS") + pd.Timedelta(days=4):
        if day <= DEMO_END:
            trade("DEGIRO IRELAND", WORLD, day, "Buy", amount=650, fee=1.00, whole=True)

    # DKB: monthly fractional savings plans.
    for day in pd.date_range("2019-02-01", DEMO_END, freq="MS") + pd.Timedelta(days=14):
        if day > DEMO_END:
            continue
        em_amount = 150 if day.year < 2023 else 100
        trade("DKB", EM, day, "Buy", amount=em_amount, fee=1.50, exchange="Tradegate")
        trade("DKB", SMALL, day, "Buy", amount=200, fee=1.50, exchange="Tradegate")

    # Rebalancing sale of emerging markets.
    trade("DKB", EM, "2021-02-16", "Sell", quantity=round(held_at(EM[1], "2021-02-15") * 0.30, 6), fee=1.50, exchange="Tradegate")

    # Bond ETF: semi-annual buys and distributions (distributing share class).
    for day in pd.date_range("2020-06-15", DEMO_END, freq="6MS"):
        trade("DEGIRO IRELAND", BOND, day, "Buy", amount=3000, fee=2.00, whole=True, exchange="Euronext")
    for day in pd.date_range("2020-12-10", DEMO_END, freq="6MS") + pd.Timedelta(days=9):
        d, close = at(BOND[1], day)
        qty_held = held_at(BOND[1], d - pd.Timedelta(days=1))
        if qty_held > 0:
            rows.append({"Broker": "DEGIRO IRELAND", "Product": BOND[0], "ISIN": BOND[1], "Date": d, "Exchange": "Euronext",
                         "Action": "Dividend", "Quantity": None, "Price in €": None,
                         "Cash Flow in €": round(qty_held * close * 0.006, 2), "Fee in €": 0.0})

    # Gold: build, trim, and fully exit (a completely sold position).
    trade("DKB", GOLD, "2021-01-05", "Buy", amount=2500, fee=1.50, exchange="Tradegate")
    trade("DKB", GOLD, "2022-06-14", "Buy", amount=1800, fee=1.50, exchange="Tradegate")
    trade("DKB", GOLD, "2024-05-21", "Sell", quantity=round(held_at(GOLD[1], "2024-05-20") * 0.4, 6), fee=1.50, exchange="Tradegate")
    trade("DKB", GOLD, "2025-09-16", "Sell", quantity=held_at(GOLD[1], "2025-09-15"), fee=1.50, exchange="Tradegate")

    # Same-day rebalancing: trim small caps, add to global equity.
    trade("DKB", SMALL, "2024-11-15", "Sell", quantity=round(held_at(SMALL[1], "2024-11-14") * 0.20, 6), fee=1.50, exchange="Tradegate")
    trade("DEGIRO IRELAND", WORLD, "2024-11-15", "Buy", amount=2500, fee=1.00, whole=True)

    tx = pd.DataFrame(rows)
    order = {"DEGIRO SUISSE": 0, "DKB": 1, "DEGIRO IRELAND": 2}
    tx = tx.assign(_o=tx["Broker"].map(order)).sort_values(["_o", "Date"], kind="stable").drop(columns="_o")
    return tx.reset_index(drop=True)


def synthetic_risk_free() -> pd.DataFrame:
    germany = {
        2019: (-0.0060, -0.0062, -0.0055, -0.0025, 0.0010, 0.0030),
        2020: (-0.0065, -0.0070, -0.0068, -0.0050, -0.0025, -0.0010),
        2021: (-0.0063, -0.0066, -0.0060, -0.0035, -0.0005, 0.0010),
        2022: (0.0090, 0.0110, 0.0120, 0.0130, 0.0150, 0.0145),
        2023: (0.02585, 0.02585, 0.02563, 0.02560, 0.02557, 0.02452),
        2024: (0.03194, 0.02324, 0.01949, 0.02031, 0.02031, 0.02279),
        2025: (0.02249, 0.02019, 0.02157, 0.02362, 0.02477, 0.02592),
        2026: (0.02050, 0.02150, 0.02300, 0.02650, 0.02900, 0.03050),
    }
    rows = []
    for year, ys in germany.items():
        rows.append((year, "Germany", *ys))
        if year <= 2025:  # France 2026 intentionally missing to demonstrate the fallback disclosure
            rows.append((year, "France", *(round(y + 0.0035 + 0.0004 * k, 5) for k, y in enumerate(ys))))
    return pd.DataFrame(rows, columns=["Year", "Country", "1Y-Yield", "3Y-Yield", "5Y-Yield", "10Y-Yield", "20Y-Yield", "30Y-Yield"])


def synthetic_targets() -> pd.DataFrame:
    plan = {
        2019: {WORLD: 0.60, EM: 0.25, SMALL: 0.15},
        # 2020 intentionally missing: the carry-forward policy applies the 2019 targets.
        2021: {WORLD: 0.50, EM: 0.20, SMALL: 0.12, BOND: 0.13, GOLD: 0.05},
        2023: {WORLD: 0.52, EM: 0.15, SMALL: 0.13, BOND: 0.15, GOLD: 0.05},
        2025: {WORLD: 0.58, EM: 0.12, SMALL: 0.12, BOND: 0.18},
        2026: {WORLD: 0.60, EM: 0.10, SMALL: 0.12, BOND: 0.18},
    }
    rows = []
    for year, weights in plan.items():
        for (name, isin), w in weights.items():
            rows.append({"Year": year, "Instrument": name, "ISIN": isin, "Target Weight in Portfolio": w, "Weight Deviation Tolerance": 0.05})
    return pd.DataFrame(rows)


def demo_frames() -> dict[Dataset, pd.DataFrame]:
    prices = synthetic_prices()
    tx = synthetic_transactions(prices)
    # Arbitrary input order: the latest year is "appended" at the end, interleaved across instruments,
    # and one identical observation is repeated.
    recent = prices["Date"] >= "2026-01-01"
    appended = prices[recent].sample(frac=1.0, random_state=7)
    dup = prices[(prices["ISIN"] == EM[1]) & (prices["Date"] == "2024-03-01")]
    ordered = pd.concat([prices[~recent], appended, dup], ignore_index=True)
    return {
        Dataset.TRANSACTIONS: tx,
        Dataset.PRICES: ordered,
        Dataset.RISK_FREE: synthetic_risk_free(),
        Dataset.COMPOSITION: synthetic_targets(),
    }
