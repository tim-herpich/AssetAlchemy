"""Workload benchmark: python scripts/benchmark.py [--years 20 --instruments 100 --transactions 50000]."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assetalchemy.core.engine import analyze
from assetalchemy.core.models import PORTFOLIO_ID, Dataset
from assetalchemy.data.exports import analysis_tables, csv_bytes
from assetalchemy.data.isin import make_isin
from assetalchemy.data.loader import load_files, load_frames
from assetalchemy.settings import AnalysisSettings


def synthetic(
    years: int, instruments: int, transactions: int, seed: int = 7
) -> dict[Dataset, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2026-10-30", periods=years * 261)
    isins = [make_isin(f"XS{i:09d}") for i in range(instruments)]
    rets = 0.0002 + 0.012 * rng.standard_normal((len(days), instruments))
    levels = 50 * np.exp(np.cumsum(rets, axis=0))
    prices = pd.DataFrame(
        {
            "Product": np.repeat(
                [f"Bench Fund {i}" for i in range(instruments)], len(days)
            ),
            "ISIN": np.repeat(isins, len(days)),
            "Date": np.tile(days, instruments),
            "Price": levels.T.ravel().round(4),
        }
    ).sample(frac=1.0, random_state=seed)

    pos = rng.integers(0, len(days), transactions)
    inst = rng.integers(0, instruments, transactions)
    buy = rng.random(transactions) < 0.8
    order = np.argsort(pos, kind="stable")
    pos, inst, buy = pos[order], inst[order], buy[order]
    qty = np.round(rng.uniform(0.5, 20, transactions), 4)
    held = np.zeros(instruments)
    for k in range(transactions):  # keep sales covered by holdings
        if not buy[k]:
            qty[k] = round(min(qty[k], held[inst[k]] * 0.5), 4)
            if qty[k] <= 0:
                buy[k], qty[k] = True, 1.0
        held[inst[k]] += qty[k] if buy[k] else -qty[k]
    price = levels[pos, inst].round(4)
    tx = pd.DataFrame(
        {
            "Broker": rng.choice(
                ["DEGIRO", "DKB", "Trade Republic", "Scalable"], transactions
            ),
            "Product": [f"Bench Fund {i}" for i in inst],
            "ISIN": [isins[i] for i in inst],
            "Date": days[pos],
            "Exchange": "XETRA",
            "Action": np.where(buy, "Buy", "Sell"),
            "Quantity": qty,
            "Price in €": price,
            "Cash Flow in €": (qty * price).round(2),
            "Fee in €": 1.0,
        }
    )
    rf_years = range(days[0].year, days[-1].year + 1)
    rf = pd.DataFrame(
        [(y, "Germany", 0.02, 0.021, 0.022, 0.025, 0.027, 0.028) for y in rf_years],
        columns=[
            "Year",
            "Country",
            "1Y-Yield",
            "3Y-Yield",
            "5Y-Yield",
            "10Y-Yield",
            "20Y-Yield",
            "30Y-Yield",
        ],
    )
    return {Dataset.TRANSACTIONS: tx, Dataset.PRICES: prices, Dataset.RISK_FREE: rf}


def timed(label: str, fn, results: list):
    t = time.perf_counter()
    out = fn()
    results.append((label, time.perf_counter() - t))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--years", type=int, default=20)
    p.add_argument("--instruments", type=int, default=100)
    p.add_argument("--transactions", type=int, default=50_000)
    p.add_argument(
        "--csv",
        action="store_true",
        help="also time CSV parsing of the generated files",
    )
    args = p.parse_args()

    results: list[tuple[str, float]] = []
    frames = timed(
        "generate synthetic data",
        lambda: synthetic(args.years, args.instruments, args.transactions),
        results,
    )
    print(
        f"prices: {len(frames[Dataset.PRICES]):,} rows · transactions: {len(frames[Dataset.TRANSACTIONS]):,} rows"
    )
    if args.csv:
        files = [
            (f"{ds.value}.csv", frames[ds].to_csv(index=False).encode(), ds)
            for ds in frames
        ]
        timed("CSV import + normalization", lambda: load_files(files), results)
    inputs = timed("normalization + validation", lambda: load_frames(frames), results)
    a = timed(
        "analyze (ledger, valuation, returns)",
        lambda: analyze(inputs, AnalysisSettings()),
        results,
    )
    timed(
        "summary KPIs (since inception)",
        lambda: a.summary(a.inception, a.as_of),
        results,
    )
    timed("holdings table", lambda: a.holdings, results)
    timed(
        "multiannual 1/3/5Y: portfolio + all instruments",
        lambda: a.periods([PORTFOLIO_ID] + a.priced_ids),
        results,
    )
    timed("rolling 3Y portfolio", lambda: a.rolling(PORTFOLIO_ID, 3), results)
    timed(
        "risk profile 1Y (corr/cov/contrib)",
        lambda: a.risk_profile(a.as_of - pd.DateOffset(years=1), a.as_of),
        results,
    )
    timed("allocation history", lambda: a.allocation_history, results)
    timed("cached summary (repeat)", lambda: a.summary(a.inception, a.as_of), results)
    timed(
        "export tables + holdings CSV",
        lambda: csv_bytes(analysis_tables(a)["Holdings"]),
        results,
    )

    width = max(len(r[0]) for r in results)
    for label, seconds in results:
        print(f"{label:<{width}}  {seconds:8.2f} s")
    print(
        f"valued dates: {len(a.frame):,} · instruments: {len(a.priced_ids)} · findings: {len(a.findings.items)}"
    )


if __name__ == "__main__":
    main()
