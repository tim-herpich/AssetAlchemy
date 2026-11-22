"""Valuation calendar, price alignment, and daily position / portfolio reconstruction.

Price alignment (no look-ahead): on every valuation date the price is the latest observation on or before
that date (optionally a same-day execution price as fallback), carried forward for at most
``max_carry_forward_days`` calendar days. Missing prices are never zero. Dates on which a held position cannot
be valued are excluded from the return series; flows on excluded dates roll into the next valued date.

Accounting modes (external flows define returns):
* securities     — the measured portfolio is the securities sleeve. Capital deployed into trades (cost + fees)
                   is an inflow, net sale proceeds and distributions are outflows. No cash is modeled.
* inferred_cash  — proceeds and distributions stay invested as 0% cash; a contribution is inferred only when
                   a purchase exceeds available cash. Withdrawals are never inferred. (Estimate.)
* cash_ledger    — exact: external flows are the Deposits/Withdrawals of the Cash_Movements dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from assetalchemy.core.accounting import Ledger
from assetalchemy.core.models import CASH_ID, Dataset, FindingLog, PortfolioInputs, Severity
from assetalchemy.settings import PERIODS_PER_YEAR, AccountingMode, AnalysisSettings, CalendarMode, ReturnFrequency

EPS = 1e-9


@dataclass
class PriceMatrix:
    calendar: pd.DatetimeIndex
    observed: pd.DataFrame
    valuation: pd.DataFrame
    source: pd.DataFrame  # 2 observed, 1 execution price, 0 carried forward, -1 unavailable
    age_days: pd.DataFrame
    frequency: ReturnFrequency
    periods_per_year: int


@dataclass
class PortfolioState:
    mode: AccountingMode
    frame: pd.DataFrame  # daily portfolio snapshot on valued dates
    quantity: pd.DataFrame
    price: pd.DataFrame
    market_value: pd.DataFrame
    cost_basis: pd.DataFrame
    realized: pd.DataFrame
    inflow: pd.DataFrame
    outflow: pd.DataFrame
    pnl: pd.DataFrame
    returns: pd.DataFrame
    contribution: pd.DataFrame
    weight: pd.DataFrame
    price_source: pd.DataFrame
    excluded_dates: pd.DatetimeIndex
    disclosures: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- calendar & prices


def infer_frequency(price_dates: pd.DatetimeIndex) -> ReturnFrequency:
    unique = pd.DatetimeIndex(price_dates).unique().sort_values()
    if len(unique) < 3:
        return ReturnFrequency.DAILY
    gap = float(np.median(np.diff(unique.asi8)) / 86_400e9)
    if gap <= 4:
        return ReturnFrequency.DAILY
    if gap <= 10:
        return ReturnFrequency.WEEKLY
    return ReturnFrequency.MONTHLY


def build_calendar(inputs: PortfolioInputs, settings: AnalysisSettings) -> pd.DatetimeIndex:
    stamps = [inputs.prices["date"], inputs.transactions["date"], inputs.cash_movements["date"]]
    all_dates = pd.DatetimeIndex(pd.concat([pd.Series(s, dtype="datetime64[ns]") for s in stamps]).dropna().unique())
    if all_dates.empty:
        return pd.DatetimeIndex([])
    start = all_dates.min()
    end = pd.Timestamp(settings.valuation_end) if settings.valuation_end else all_dates.max()
    if settings.calendar_mode == CalendarMode.BUSINESS:
        cal = pd.bdate_range(start, end).union(all_dates)
    else:
        cal = all_dates
    cal = cal[(cal >= start) & (cal <= end)]
    return pd.DatetimeIndex(cal.unique()).sort_values().astype("datetime64[ns]")


def build_price_matrix(inputs: PortfolioInputs, settings: AnalysisSettings, calendar: pd.DatetimeIndex) -> PriceMatrix:
    ids = sorted(set(inputs.prices["instrument_id"]) | set(inputs.transactions["instrument_id"]))
    prices = inputs.prices[inputs.prices["date"] <= calendar.max()] if len(calendar) else inputs.prices
    observed = prices.pivot(index="date", columns="instrument_id", values="price") if not prices.empty else pd.DataFrame()
    observed = observed.reindex(index=calendar, columns=ids).astype(float)

    merged = observed.copy()
    source = pd.DataFrame(np.where(observed.notna(), 2, -1), index=calendar, columns=ids, dtype="int8")
    if settings.use_transaction_prices and not inputs.transactions.empty:
        trades = inputs.transactions[inputs.transactions["action"].isin(["Buy", "Sell"]) & (inputs.transactions["quantity"] > 0)]
        if not trades.empty:
            sums = trades.groupby(["date", "instrument_id"])[["amount", "quantity"]].sum()
            exe = (sums["amount"] / sums["quantity"]).unstack().reindex(index=calendar, columns=ids)
            fill = merged.isna() & exe.notna()
            merged = merged.where(~fill, exe)
            source = source.mask(fill, 1)

    have = merged.notna().to_numpy()
    cal_days = (calendar.asi8 // 86_400_000_000_000).astype(float)
    last_seen = pd.DataFrame(np.where(have, cal_days[:, None], np.nan), index=calendar, columns=ids).ffill().to_numpy()
    age_days = pd.DataFrame(cal_days[:, None] - last_seen, index=calendar, columns=ids)

    valuation = merged.ffill()
    if settings.max_carry_forward_days is not None:
        valuation = valuation.where(age_days <= settings.max_carry_forward_days)
    source = source.mask((source == -1) & valuation.notna(), 0)

    freq = settings.return_frequency
    if freq == ReturnFrequency.AUTO:
        freq = infer_frequency(pd.DatetimeIndex(inputs.prices["date"])) if not inputs.prices.empty else ReturnFrequency.DAILY
    return PriceMatrix(calendar, observed, valuation, source, age_days, freq, PERIODS_PER_YEAR[freq])


# --------------------------------------------------------------------------- positions & portfolio


def _wide(frame: pd.DataFrame, value: str, calendar: pd.DatetimeIndex, ids: list[str], fill=0.0) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(fill, index=calendar, columns=ids)
    w = frame.pivot_table(index="date", columns="instrument_id", values=value, aggfunc="sum")
    return w.reindex(index=calendar, columns=ids).fillna(fill)


def resolve_mode(settings: AnalysisSettings, inputs: PortfolioInputs) -> AccountingMode:
    if settings.accounting_mode == AccountingMode.AUTO:
        has_deposits = inputs.has_cash_ledger and inputs.cash_movements["type"].isin(["Deposit", "Withdrawal"]).any()
        return AccountingMode.CASH_LEDGER if has_deposits else AccountingMode.SECURITIES
    if settings.accounting_mode == AccountingMode.CASH_LEDGER and not inputs.has_cash_ledger:
        return AccountingMode.SECURITIES
    return settings.accounting_mode


def _cash_flows(inputs: PortfolioInputs, tx_dividend_keys: set, calendar: pd.DatetimeIndex, log: FindingLog):
    """Split the cash ledger into instrument-attributed and account-level daily flows."""
    cm = inputs.cash_movements
    empty = pd.Series(0.0, index=calendar)
    if cm.empty:
        return empty, empty, empty, pd.DataFrame(columns=["instrument_id", "date", "income", "expense"])
    cm = cm.copy()
    dup = (cm["type"] == "Dividend") & np.array([(i, d) in tx_dividend_keys for i, d in zip(cm["instrument_id"], cm["date"])], dtype=bool)
    if dup.any():
        log.add(
            Severity.WARNING, Dataset.CASH, "Dividend recorded twice",
            f"{int(dup.sum())} cash-ledger dividends duplicate a Dividend transaction (same instrument and date); the cash-ledger copy is ignored.",
            rows=cm.loc[dup, "source_row"],
        )
        cm = cm[~dup]
    by_type = lambda t: cm[cm["type"] == t].groupby("date")["amount"].sum().reindex(calendar, fill_value=0.0)  # noqa: E731
    deposits, withdrawals = by_type("Deposit"), by_type("Withdrawal")
    attributed = cm[cm["instrument_id"].notna() & cm["type"].isin(["Dividend", "Fee"])]
    unattributed = cm[cm["instrument_id"].isna() & cm["type"].isin(["Dividend", "Interest", "Fee"])]
    account_net = (
        unattributed.assign(v=np.where(unattributed["type"] == "Fee", -unattributed["amount"], unattributed["amount"]))
        .groupby("date")["v"].sum().reindex(calendar, fill_value=0.0)
    )
    inst = attributed.assign(
        income=np.where(attributed["type"] == "Dividend", attributed["amount"], 0.0),
        expense=np.where(attributed["type"] == "Fee", attributed["amount"], 0.0),
    )[["instrument_id", "date", "income", "expense"]]
    return deposits, withdrawals, account_net, inst


def build_portfolio(inputs: PortfolioInputs, ledger: Ledger, pm: PriceMatrix, settings: AnalysisSettings, log: FindingLog) -> PortfolioState | None:
    tx = inputs.transactions
    if tx.empty:
        return None
    mode = resolve_mode(settings, inputs)
    ids = sorted(tx["instrument_id"].unique())
    first = tx["date"].min()
    if mode == AccountingMode.CASH_LEDGER and not inputs.cash_movements.empty:
        first = min(first, inputs.cash_movements["date"].min())
    cal = pm.calendar[pm.calendar >= first]
    if cal.empty:
        return None

    q = _wide(ledger.events, "quantity", cal, ids, np.nan).ffill().fillna(0.0)
    cb = _wide(ledger.events, "cost_basis", cal, ids, np.nan).ffill().fillna(0.0)
    realized = _wide(ledger.events, "realized", cal, ids).cumsum()
    q = q.where(q.abs() > EPS, 0.0)

    tx_div_keys = set(zip(tx.loc[tx["action"] == "Dividend", "instrument_id"], tx.loc[tx["action"] == "Dividend", "date"]))
    deposits, withdrawals, account_net, inst_cash = _cash_flows(inputs, tx_div_keys, cal, log)
    flows = ledger.flows
    extra = inst_cash[inst_cash["instrument_id"].isin(ids)]
    unknown_cash = inst_cash[~inst_cash["instrument_id"].isin(ids)]
    if not unknown_cash.empty:
        account_net = account_net.add(
            unknown_cash.assign(v=unknown_cash["income"] - unknown_cash["expense"]).groupby("date")["v"].sum().reindex(cal, fill_value=0.0),
            fill_value=0.0,
        )
    buy_cost = _wide(flows, "buy_cost", cal, ids)
    sell_net = _wide(flows, "sell_net", cal, ids)
    income = _wide(flows, "income", cal, ids) + _wide(extra, "income", cal, ids)
    expense = _wide(flows, "expense", cal, ids) + _wide(extra, "expense", cal, ids)
    inflow_i = buy_cost + expense
    outflow_i = sell_net + income

    price = pm.valuation.reindex(index=cal, columns=ids)
    mv = (q * price).where(q != 0, 0.0)
    unvalued = mv.isna()
    _flag_valuation(unvalued, q, pm, cal, ids, settings, inputs, log)

    securities = mv.sum(axis=1).where(~unvalued.any(axis=1))
    disclosures: list[str] = []
    internal_net = (outflow_i - inflow_i).sum(axis=1)
    if mode == AccountingMode.SECURITIES:
        cash = pd.Series(0.0, index=cal)
        ext_in, ext_out = inflow_i.sum(axis=1), outflow_i.sum(axis=1)
        net_invested = (buy_cost.sum(axis=1) + expense.sum(axis=1) - sell_net.sum(axis=1)).cumsum()
        income_out = income.sum(axis=1).cumsum()
        disclosures.append(
            "Accounting mode: securities sleeve. No cash ledger was supplied, so returns measure the securities you held. "
            "Capital deployed into purchases (amount + fees) is treated as flowing into the measured portfolio, net sale "
            "proceeds and distributions as flowing out. These are flows of the securities sleeve — not necessarily "
            "external deposits or withdrawals of your accounts."
        )
    elif mode == AccountingMode.INFERRED_CASH:
        x = (internal_net + account_net).cumsum()
        k = np.maximum(0.0, -np.minimum.accumulate(np.minimum(x.to_numpy(), 0.0)))
        contributions = pd.Series(np.diff(np.concatenate([[0.0], k])), index=cal)
        cash = x + k
        ext_in, ext_out = contributions, pd.Series(0.0, index=cal)
        net_invested = contributions.cumsum()
        income_out = pd.Series(0.0, index=cal)
        disclosures.append(
            "Accounting mode: inferred cash (estimate). Sale proceeds and distributions are assumed to stay in the "
            "portfolio as uninvested cash earning 0%; an external contribution is inferred only when a purchase "
            "exceeds the available cash. Withdrawals are never inferred. Supply a Cash_Movements sheet for exact results."
        )
    else:
        cash = (deposits - withdrawals + internal_net + account_net).cumsum()
        ext_in, ext_out = deposits, withdrawals
        net_invested = (deposits - withdrawals).cumsum()
        income_out = pd.Series(0.0, index=cal)
        disclosures.append(
            "Accounting mode: cash ledger (exact). External flows are the deposits and withdrawals of the Cash_Movements "
            "dataset; trades, fees, distributions and interest move value between cash and securities inside the portfolio."
        )
        negative = cash < -0.01
        if negative.any():
            log.add(
                Severity.WARNING, Dataset.CASH, "Negative cash balance",
                f"The modeled cash balance is negative on {int(negative.sum())} days (from {cash.index[negative][0]:%Y-%m-%d}); "
                "deposits are probably missing from the cash ledger.",
                recommendation="Add the missing deposits, or use the securities or inferred-cash accounting mode.",
            )

    value = securities + cash
    valid = value.notna()
    excluded = cal[~valid.to_numpy()]
    vd = cal[valid.to_numpy()]

    def roll(s: pd.Series | pd.DataFrame):
        """Aggregate flows so that flows on excluded dates count on the next valued date."""
        c = s.cumsum()
        c = c.loc[vd]
        return c.diff().fillna(c.iloc[0] if isinstance(c, pd.Series) else c.iloc[0])

    v = value.loc[vd]
    fin, fout = roll(ext_in), roll(ext_out)
    prev_v = v.shift(1).fillna(0.0)
    denom = prev_v + fin
    ret = ((v + fout) / denom - 1.0).where(denom > EPS)

    mv_v = mv.loc[vd]
    in_i, out_i = roll(inflow_i), roll(outflow_i)
    prev_mv = mv_v.shift(1).fillna(0.0)
    pnl_i = mv_v + out_i - prev_mv - in_i
    denom_i = prev_mv + in_i
    ret_i = ((mv_v + out_i) / denom_i - 1.0).where(denom_i > EPS)
    contrib = pnl_i.div(denom.where(denom > EPS), axis=0)
    cash_pnl = (v + fout - prev_v - fin) - pnl_i.sum(axis=1)
    if mode != AccountingMode.SECURITIES:
        contrib[CASH_ID] = cash_pnl / denom.where(denom > EPS)
        pnl_i = pnl_i.assign(**{CASH_ID: cash_pnl})

    twr_index = (1.0 + ret.fillna(0.0)).cumprod()
    drawdown = twr_index / twr_index.cummax() - 1.0
    sec_v = securities.loc[vd]
    weight = mv_v.div(sec_v.where(sec_v.abs() > EPS), axis=0)
    cb_v, rz_v = cb.loc[vd], realized.loc[vd]
    unrealized = (mv_v - cb_v).sum(axis=1)
    income_cum = income.sum(axis=1).cumsum().loc[vd]
    expense_cum = expense.sum(axis=1).cumsum().loc[vd]
    fees_cum = pd.Series(0.0, index=cal)
    if not tx.empty:
        fees_cum = tx.groupby("date")["fee"].sum().reindex(cal, fill_value=0.0).cumsum()
    total_pnl = v - net_invested.loc[vd] + income_out.loc[vd]

    stale = (pm.age_days.reindex(index=vd, columns=ids) > settings.stale_after_days) & (q.loc[vd] != 0)
    frame = pd.DataFrame({
        "securities_value": sec_v,
        "cash": cash.loc[vd],
        "total_value": v,
        "inflow": fin,
        "outflow": fout,
        "net_invested": net_invested.loc[vd],
        "cost_basis": cb_v.sum(axis=1),
        "unrealized_pnl": unrealized,
        "realized_pnl": rz_v.sum(axis=1),
        "income": income_cum,
        "expenses": expense_cum,
        "fees": fees_cum.loc[vd],
        "total_pnl": total_pnl,
        "return": ret,
        "twr_index": twr_index,
        "drawdown": drawdown,
        "positions": (q.loc[vd] != 0).sum(axis=1),
        "stale_positions": stale.sum(axis=1),
    })
    frame.index.name = "date"

    check = frame["realized_pnl"] + frame["unrealized_pnl"] + frame["income"] - frame["expenses"]
    if mode == AccountingMode.SECURITIES:
        gap = (check - frame["total_pnl"]).abs().max()
        if gap > 0.05:
            log.add(Severity.ERROR, Dataset.ANALYSIS, "Reconciliation difference", f"Realized + unrealized + income − expenses differs from value-based P&L by {gap:,.2f} €.")

    return PortfolioState(
        mode=mode, frame=frame, quantity=q.loc[vd], price=price.loc[vd], market_value=mv_v, cost_basis=cb_v,
        realized=rz_v, inflow=in_i, outflow=out_i, pnl=pnl_i, returns=ret_i, contribution=contrib, weight=weight,
        price_source=pm.source.reindex(index=vd, columns=ids), excluded_dates=excluded, disclosures=disclosures,
    )


def _runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    if not mask.any():
        return []
    m = mask.to_numpy()
    idx = mask.index
    change = np.diff(np.concatenate([[False], m, [False]]).astype(int))
    starts, ends = np.where(change == 1)[0], np.where(change == -1)[0] - 1
    return [(idx[s], idx[e], int(e - s + 1)) for s, e in zip(starts, ends)]


def _fmt_runs(runs, limit=4) -> str:
    parts = [f"{a:%Y-%m-%d}" + (f" → {b:%Y-%m-%d}" if b != a else "") for a, b, _ in runs[:limit]]
    return "; ".join(parts) + (f"; +{len(runs) - limit} more" if len(runs) > limit else "")


def _flag_valuation(unvalued, q, pm: PriceMatrix, cal, ids, settings: AnalysisSettings, inputs: PortfolioInputs, log: FindingLog) -> None:
    names = inputs.instrument_names()
    held = q != 0
    ages = pm.age_days.reindex(index=cal)
    sources = pm.source.reindex(index=cal)
    for iid in ids:
        name = names.get(iid, iid)
        runs = _runs(unvalued[iid])
        if runs:
            never = pm.observed[iid].dropna().empty if iid in pm.observed else True
            reason = "no price observations exist" if never else "no price within the carry-forward limit"
            log.add(
                Severity.ERROR, Dataset.PRICES, "Position cannot be valued",
                f"{name}: held on {sum(r[2] for r in runs)} valuation dates where {reason} ({_fmt_runs(runs)}). "
                "These dates are excluded from returns (never valued at zero).",
                instrument_id=iid, recommendation="Add price observations covering the holding period.",
            )
        if iid in ages:
            stale_runs = _runs((ages[iid] > settings.stale_after_days) & held[iid] & ~unvalued[iid])
            if stale_runs:
                log.add(
                    Severity.WARNING, Dataset.PRICES, "Stale valuation",
                    f"{name}: valued with a price older than {settings.stale_after_days} days on {sum(r[2] for r in stale_runs)} dates ({_fmt_runs(stale_runs)}).",
                    instrument_id=iid,
                )
        if iid in sources:
            exe = int(((sources[iid] == 1) & held[iid]).sum())
            if exe:
                log.add(Severity.INFO, Dataset.PRICES, "Execution price used", f"{name}: {exe} valuation dates use a same-day execution price because no market price was observed.", instrument_id=iid)


def price_quality(inputs: PortfolioInputs, pm: PriceMatrix, q: pd.DataFrame | None, log: FindingLog) -> pd.DataFrame:
    """Per-instrument coverage statistics and missing-session / jump findings."""
    names = inputs.instrument_names()
    sessions = pd.DatetimeIndex(inputs.prices["date"].unique()).sort_values()
    sessions = sessions[sessions.dayofweek < 5]
    rows = []
    for iid in pm.observed.columns:
        obs = pm.observed[iid].dropna()
        if obs.empty:
            rows.append({"instrument_id": iid, "name": names.get(iid, iid), "first_price": pd.NaT, "last_price": pd.NaT, "observations": 0, "missing_sessions": np.nan, "longest_gap_days": np.nan, "coverage": np.nan})
            continue
        if q is not None and iid in q:
            held = q.index[q[iid] != 0]
            window = sessions[(sessions >= max(obs.index.min(), held.min())) & (sessions <= held.max())] if len(held) else sessions[:0]
        else:
            window = sessions[(sessions >= obs.index.min()) & (sessions <= obs.index.max())]
        missing = window.difference(obs.index)
        gaps = np.diff(obs.index.asi8) / 86_400e9 if len(obs) > 1 else np.array([0.0])
        coverage = 1 - len(missing) / len(window) if len(window) else np.nan
        rows.append({
            "instrument_id": iid, "name": names.get(iid, iid), "first_price": obs.index.min(), "last_price": obs.index.max(),
            "observations": int(len(obs)), "missing_sessions": int(len(missing)), "longest_gap_days": float(gaps.max()), "coverage": coverage,
        })
        if len(missing):
            log.add(
                Severity.INFO if len(missing) <= 5 else Severity.WARNING, Dataset.PRICES, "Missing prices",
                f"{names.get(iid, iid)}: {len(missing)} trading sessions without a price while held (other instruments were priced). "
                "Last valid prices are carried forward.",
                instrument_id=iid,
            )
        rets = obs.pct_change().dropna()
        jumps = rets[rets.abs() > 0.35]
        if not jumps.empty:
            log.add(
                Severity.WARNING, Dataset.PRICES, "Suspicious price jump",
                f"{names.get(iid, iid)}: {len(jumps)} day-over-day moves above 35% (e.g. {jumps.index[0]:%Y-%m-%d}: {jumps.iloc[0]:+.1%}). Check for unit or typing errors.",
                instrument_id=iid,
            )
    return pd.DataFrame(rows)
