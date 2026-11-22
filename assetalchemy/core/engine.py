"""Engine orchestration: one ``analyze`` call builds every reusable intermediate; query methods are memoized."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from assetalchemy.core import allocation as alloc
from assetalchemy.core import performance as perf
from assetalchemy.core import risk as rsk
from assetalchemy.core.accounting import Ledger, run_ledger
from assetalchemy.core.models import CASH_ID, PORTFOLIO_ID, Dataset, FindingLog, PortfolioInputs, Severity
from assetalchemy.core.periods import PeriodSpec, calendar_windows, resolve, trailing_windows, window_status
from assetalchemy.core.rebalancing import TradeCosts, full_rebalance, invest_contribution
from assetalchemy.core.riskfree import RiskFreeProvider
from assetalchemy.core.valuation import PortfolioState, PriceMatrix, build_calendar, build_portfolio, build_price_matrix, price_quality
from assetalchemy.settings import AccountingMode, AnalysisSettings, CalendarMode, CostBasisMethod, ReturnFrequency, RiskFreeMode, TargetPolicy

RESAMPLE_RULE = {ReturnFrequency.DAILY: None, ReturnFrequency.WEEKLY: "W-FRI", ReturnFrequency.MONTHLY: "ME"}
DEFAULT_HORIZONS = (1, 3, 5)


@dataclass(frozen=True)
class EntitySeries:
    entity_id: str
    name: str
    kind: str  # portfolio | instrument | position
    index: pd.Series
    returns: pd.Series
    risk_returns: pd.Series
    inception: pd.Timestamp | None

    @property
    def last(self) -> pd.Timestamp | None:
        return self.index.index[-1] if not self.index.empty else None


class PortfolioAnalysis:
    def __init__(self, inputs: PortfolioInputs, settings: AnalysisSettings, log: FindingLog, ledger: Ledger, pm: PriceMatrix, state: PortfolioState | None, quality: pd.DataFrame, rf: RiskFreeProvider) -> None:
        self.inputs, self.settings, self.findings = inputs, settings, log
        self.ledger, self.prices, self.state, self.price_quality, self.rf = ledger, pm, state, quality, rf
        self.names = inputs.instrument_names()
        self.names[PORTFOLIO_ID] = "Portfolio Total"
        self.names[CASH_ID] = "Cash"
        self.rule = RESAMPLE_RULE[pm.frequency]
        self.ppy = pm.periods_per_year
        self.analysis_id = hashlib.sha256((inputs.digest() + settings.cache_key()).encode()).hexdigest()[:16]
        self._memo: dict = {}
        observed = pm.observed
        carried = observed.ffill()
        self.instrument_returns = carried.pct_change(fill_method=None).where(observed.notna())
        self.instrument_index = (1.0 + self.instrument_returns.fillna(0.0)).cumprod().where(carried.notna())
        self.disclosures: list[str] = []

    # ------------------------------------------------------------------ basics

    @property
    def ok(self) -> bool:
        return self.state is not None and not self.state.frame.empty

    @property
    def frame(self) -> pd.DataFrame:
        return self.state.frame

    @property
    def as_of(self) -> pd.Timestamp | None:
        return self.frame.index[-1] if self.ok else None

    @property
    def inception(self) -> pd.Timestamp | None:
        return perf.inception_of(self.frame["return"]) if self.ok else None

    @property
    def mode(self) -> AccountingMode:
        return self.state.mode if self.state else AccountingMode.SECURITIES

    @property
    def held_ids(self) -> list[str]:
        return list(self.state.quantity.columns) if self.ok else []

    @property
    def current_ids(self) -> list[str]:
        if not self.ok:
            return []
        q = self.state.quantity.iloc[-1]
        return [i for i in q.index if abs(q[i]) > 0]

    @property
    def priced_ids(self) -> list[str]:
        return [c for c in self.instrument_index.columns if self.instrument_index[c].notna().any()]

    def name(self, entity_id: str) -> str:
        return self.names.get(entity_id, entity_id)

    def _memoize(self, key, fn):
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    # ------------------------------------------------------------------ entity series

    def entity(self, entity_id: str, kind: str = "instrument") -> EntitySeries:
        if entity_id == PORTFOLIO_ID:
            kind = "portfolio"
        key = ("entity", entity_id, kind)

        def build():
            if kind == "portfolio":
                returns = self.frame["return"]
                index = self.frame["twr_index"]
            elif kind == "position":
                returns = self.state.returns[entity_id]
                index = perf.index_from_returns(returns)
            else:
                index = self.instrument_index[entity_id].dropna()
                returns = self.instrument_returns[entity_id].reindex(index.index)
            risk = returns.dropna() if self.rule is None else perf.resample_returns(index, self.rule).dropna()
            return EntitySeries(entity_id, self.name(entity_id), kind, index, returns, risk, perf.inception_of(returns))

        return self._memoize(key, build)

    def window(self, entity_id: str, start, end, nominal_years: float | None = None, kind: str = "instrument") -> perf.Window:
        e = self.entity(entity_id, kind)
        return perf.resolve_window(e.index.index, e.inception, start, end, nominal_years)

    def _rf_for(self, e: EntitySeries, w: perf.Window, horizon: float | None):
        lo = w.base if w.base is not None else w.start - pd.Timedelta(days=1)
        idx = e.risk_returns.index
        dates = idx[(idx > lo) & (idx <= w.end)]
        if self.settings.rf_mode == RiskFreeMode.MATCH_HORIZON:
            # The horizon-matched yield is the one available when the window (or the investment) began.
            start = w.start if w.base is not None or e.inception is None else max(w.start, e.inception)
            return self.rf.series(dates, self.ppy, horizon_years=horizon or 1.0, window_start=start)
        return self.rf.series(dates, self.ppy)

    def stats(self, entity_id: str, start, end, nominal_years: float | None = None, kind: str = "instrument") -> dict:
        key = ("stats", entity_id, kind, pd.Timestamp(start), pd.Timestamp(end), nominal_years)

        def build():
            e = self.entity(entity_id, kind)
            w = perf.resolve_window(e.index.index, e.inception, start, end, nominal_years)
            horizon = nominal_years if nominal_years else (w.years or 1.0)
            rf_series, quotes = self._rf_for(e, w, horizon)
            out = perf.window_stats(e.index, e.risk_returns, w, periods_per_year=self.ppy, rf=rf_series, min_obs=self.settings.min_observations, var_confidence=self.settings.var_confidence)
            out.update({
                "entity_id": entity_id, "name": e.name, "kind": e.kind,
                "base_date": w.base, "end_date": w.last, "complete": w.complete,
                "rf_label": "; ".join(sorted({q.label for q in quotes})) if quotes else "—",
                "rf_available": rf_series is not None,
            })
            return out

        return self._memoize(key, build)

    # ------------------------------------------------------------------ headline metrics

    def mwr(self, start, end) -> perf.XirrResult:
        w = self.window(PORTFOLIO_ID, start, end)
        if w.last is None:
            return perf.XirrResult(None, "insufficient")
        f = self.frame
        lo = w.base if w.base is not None else w.start - pd.Timedelta(days=1)
        seg = f[(f.index > lo) & (f.index <= w.last)]
        dates, amounts = [], []
        if w.base is not None and f.at[w.base, "total_value"] > 0:
            dates.append(w.base)
            amounts.append(-float(f.at[w.base, "total_value"]))
        dates += list(seg.index) * 2
        amounts += list(-seg["inflow"]) + list(seg["outflow"])
        dates.append(w.last)
        amounts.append(float(f.at[w.last, "total_value"]))
        return perf.xirr(dates, amounts)

    def summary(self, start, end) -> dict:
        key = ("summary", pd.Timestamp(start), pd.Timestamp(end))

        def build():
            f = self.frame
            w = self.window(PORTFOLIO_ID, start, end)
            if w.last is None:
                return {}
            s = self.stats(PORTFOLIO_ID, start, end)
            base_pnl = float(f.at[w.base, "total_pnl"]) if w.base is not None else 0.0
            base_value = float(f.at[w.base, "total_value"]) if w.base is not None else 0.0
            last = f.loc[w.last]
            ytd_start = pd.Timestamp(w.last.year, 1, 1)
            ytd = self.stats(PORTFOLIO_ID, ytd_start, w.last)
            spark = f.loc[(f.index > (w.base or w.start - pd.Timedelta(days=1))) & (f.index <= w.last)]
            step = max(1, len(spark) // 90)
            return {
                "as_of": w.last, "base_date": w.base, "window": w,
                "value": float(last["total_value"]), "securities_value": float(last["securities_value"]), "cash": float(last["cash"]),
                "value_change": float(last["total_value"]) - base_value,
                "net_invested": float(last["net_invested"]), "total_pnl": float(last["total_pnl"]),
                "range_pnl": float(last["total_pnl"]) - base_pnl,
                "unrealized": float(last["unrealized_pnl"]), "realized": float(last["realized_pnl"]),
                "income": float(last["income"]), "fees": float(last["fees"]),
                "twr": s["return"], "twr_annualized": s["annualized_return"], "mwr": self.mwr(start, end),
                "ytd": ytd["return"], "ytd_complete_start": ytd["complete"] or w.base is not None,
                "volatility": s["volatility"], "max_drawdown": s["max_drawdown"], "sharpe": s["sharpe"], "sortino": s["sortino"],
                "spark_value": spark["total_value"].iloc[::step].tolist(),
                "spark_twr": (spark["twr_index"].iloc[::step] - 1).tolist(),
                "stats": s,
            }

        return self._memoize(key, build)

    # ------------------------------------------------------------------ holdings

    @cached_property
    def holdings(self) -> pd.DataFrame:
        if not self.ok:
            return pd.DataFrame()
        st = self.state
        d = self.as_of
        tx = self.inputs.transactions
        q, p, mv, cb = st.quantity.loc[d], st.price.loc[d], st.market_value.loc[d], st.cost_basis.loc[d]
        rz = st.realized.loc[d]
        inc = self.ledger.flows.groupby("instrument_id")[["income", "expense", "fees", "buy_amount", "sell_amount"]].sum()
        whole = perf.Window(self.frame.index[0], d, None, d, True, True)
        contrib = perf.linked_contributions(self.frame["return"], st.contribution, whole)
        pnl_total = st.pnl.sum()
        last_obs = self.prices.observed.apply(lambda c: c.last_valid_index())
        brokers = tx.groupby("instrument_id")["broker"].agg(lambda s: ", ".join(sorted(set(s))))
        rows = []
        for iid in st.quantity.columns:
            e = self.entity(iid, "position")
            first_trade = tx.loc[tx["instrument_id"] == iid, "date"].min()
            unreal = float(mv[iid] - cb[iid]) if q[iid] != 0 else 0.0
            rows.append({
                "instrument_id": iid, "name": self.name(iid), "isin": iid if not iid.startswith("NAME:") else None,
                "status": "Open" if q[iid] != 0 else "Closed", "quantity": float(q[iid]),
                "price": float(p[iid]) if pd.notna(p[iid]) else np.nan,
                "price_date": last_obs.get(iid), "price_source": int(st.price_source.at[d, iid]) if iid in st.price_source else -1,
                "market_value": float(mv[iid]), "weight": float(st.weight.at[d, iid]) if pd.notna(st.weight.at[d, iid]) else np.nan,
                "avg_cost": float(cb[iid] / q[iid]) if q[iid] != 0 else np.nan, "cost_basis": float(cb[iid]),
                "unrealized_pnl": unreal, "unrealized_pct": unreal / float(cb[iid]) if q[iid] != 0 and cb[iid] > 0 else np.nan,
                "realized_pnl": float(rz[iid]), "income": float(inc.at[iid, "income"]) if iid in inc.index else 0.0,
                "fees": float(inc.at[iid, "fees"]) if iid in inc.index else 0.0,
                "total_pnl": float(pnl_total.get(iid, 0.0)),
                "twr": float(e.index.iloc[-1] - 1.0) if not e.index.empty else np.nan,
                "contribution": float(contrib.get(iid, np.nan)),
                "first_trade": first_trade, "brokers": brokers.get(iid, ""),
            })
        out = pd.DataFrame(rows)
        return out.sort_values(["status", "market_value"], ascending=[False, False]).reset_index(drop=True)

    @cached_property
    def broker_holdings(self) -> pd.DataFrame:
        bp = self.ledger.broker_positions.copy()
        if bp.empty or not self.ok:
            return bp
        price = self.state.price.iloc[-1]
        bp["name"] = bp["instrument_id"].map(self.name)
        bp["price"] = bp["instrument_id"].map(price)
        bp["market_value"] = bp["quantity"] * bp["price"]
        bp = bp[bp["quantity"].abs() > 1e-9]
        return bp.sort_values(["broker", "market_value"], ascending=[True, False]).reset_index(drop=True)

    @cached_property
    def transactions(self) -> pd.DataFrame:
        t = self.ledger.trades.copy()
        if t.empty:
            return t
        t["name"] = t["instrument_id"].map(self.name)
        sign = np.select([t["action"] == "Buy", t["action"] == "Sell"], [-1.0, 1.0], 0.0)
        t["net_cash"] = np.where(t["action"] == "Dividend", t["amount"] - t["fee"], sign * t["amount"] - np.where(t["action"].isin(["Buy", "Sell", "Transfer"]), t["fee"], 0.0))
        return t

    # ------------------------------------------------------------------ performance tables

    def contributions(self, start, end) -> pd.DataFrame:
        key = ("contrib", pd.Timestamp(start), pd.Timestamp(end))

        def build():
            w = self.window(PORTFOLIO_ID, start, end)
            if w.last is None:
                return pd.DataFrame(columns=["instrument_id", "name", "contribution", "pnl"])
            c = perf.linked_contributions(self.frame["return"], self.state.contribution, w)
            lo = w.base if w.base is not None else w.start - pd.Timedelta(days=1)
            pnl = self.state.pnl[(self.state.pnl.index > lo) & (self.state.pnl.index <= w.last)].sum()
            out = pd.DataFrame({"instrument_id": c.index, "contribution": c.values})
            out["pnl"] = out["instrument_id"].map(pnl).fillna(0.0)
            out["name"] = out["instrument_id"].map(self.name)
            out = out[(out["contribution"].abs() > 1e-12) | (out["pnl"].abs() > 0.005)]
            return out.sort_values("contribution", ascending=False).reset_index(drop=True)

        return self._memoize(key, build)

    def monthly(self, entity_id: str, kind: str = "instrument") -> pd.DataFrame:
        return self._memoize(("monthly", entity_id, kind), lambda: perf.monthly_table(self.entity(entity_id, kind).returns))

    def periods(self, entity_ids: list[str], horizons=DEFAULT_HORIZONS, trailing: bool = True, calendar: bool = True, kind: str = "instrument") -> pd.DataFrame:
        key = ("periods", tuple(entity_ids), tuple(horizons), trailing, calendar, kind)

        def build():
            records = []
            for eid in entity_ids:
                e = self.entity(eid, kind)
                if e.inception is None or e.last is None:
                    continue
                specs: list[PeriodSpec] = []
                if calendar:
                    specs += calendar_windows(e.inception.year, e.last.year, tuple(horizons))
                if trailing:
                    specs += trailing_windows(e.last, tuple(horizons))
                dates = e.index.index
                for spec in specs:
                    w = resolve(dates, e.inception, spec)
                    if w.last is None:
                        continue
                    s = self.stats(eid, spec.start, spec.end, spec.period_years, kind)
                    records.append({
                        "entity_id": eid, "name": e.name, "kind": e.kind, "window_type": spec.window_type,
                        "period_years": spec.period_years, "label": spec.label,
                        "start_year": spec.start.year, "end_year": spec.end.year,
                        "start_date": w.base or e.inception, "end_date": w.last, "status": window_status(w, spec),
                        **{k: s[k] for k in ("return", "annualized_return", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "observations", "rf_label")},
                    })
            return pd.DataFrame(records)

        return self._memoize(key, build)

    def custom_period(self, entity_ids: list[str], start, end, kind: str = "instrument") -> pd.DataFrame:
        rows = []
        for eid in entity_ids:
            s = self.stats(eid, start, end, None, kind)
            rows.append({k: s.get(k) for k in ("entity_id", "name", "return", "annualized_return", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "var", "cvar", "observations", "base_date", "end_date", "complete", "rf_label")})
        return pd.DataFrame(rows)

    def rolling(self, entity_id: str, years: float, kind: str = "instrument") -> pd.DataFrame:
        key = ("rolling", entity_id, years, kind)

        def build():
            e = self.entity(entity_id, kind)
            total = perf.rolling_window_return(e.index, e.inception, years)
            ann = (1.0 + total) ** (1.0 / years) - 1.0 if years >= 1 else total
            rf_obs = rf_window = None
            if self.settings.rf_mode == RiskFreeMode.MATCH_HORIZON:
                maturity = self.rf.maturity_for(years)
                starts = e.risk_returns.index - perf.year_offset(years)
                quotes = {y: self.rf.quote(int(y), maturity) for y in np.unique(starts.year)}
                if all(q.value is not None for q in quotes.values()):
                    rf_window = pd.Series([self.rf.per_period(quotes[y].value, self.ppy) for y in starts.year], index=e.risk_returns.index)
            else:
                rf_obs, _ = self.rf.series(e.risk_returns.index, self.ppy)
            rs = perf.rolling_window_stats(e.risk_returns, e.inception, years, self.ppy, self.settings.min_observations, rf_obs, rf_window)
            out = pd.DataFrame({"return": total, "annualized_return": ann})
            return out.join(rs, how="left")

        return self._memoize(key, build)

    # ------------------------------------------------------------------ risk

    def drawdowns(self, entity_id: str, start, end, kind: str = "instrument") -> tuple[pd.Series, pd.DataFrame]:
        e = self.entity(entity_id, kind)
        w = perf.resolve_window(e.index.index, e.inception, start, end)
        if w.last is None:
            return pd.Series(dtype=float), pd.DataFrame()
        lo = w.base if w.base is not None else w.start - pd.Timedelta(days=1)
        seg = e.index[(e.index.index >= lo) & (e.index.index <= w.last)]
        return rsk.drawdown_series(seg), rsk.drawdown_episodes(seg)

    def instrument_risk_returns(self, ids: list[str], start, end) -> pd.DataFrame:
        cols = {}
        for iid in ids:
            if iid in self.instrument_index.columns:
                r = self.entity(iid).risk_returns
                cols[iid] = r[(r.index >= pd.Timestamp(start)) & (r.index <= pd.Timestamp(end))]
        return pd.DataFrame(cols)

    def risk_profile(self, start, end) -> dict:
        key = ("risk", pd.Timestamp(start), pd.Timestamp(end))

        def build():
            ids = [i for i in self.current_ids if i in self.priced_ids]
            rets = self.instrument_risk_returns(ids, start, end)
            corr, cov = rsk.dependence(rets, self.settings.min_observations, self.ppy)
            weights = self.state.weight.iloc[-1].reindex(ids) if self.ok else pd.Series(dtype=float)
            return {
                "returns": rets, "correlation": corr, "covariance": cov,
                "concentration": rsk.concentration(weights),
                "decomposition": rsk.risk_decomposition(weights, rets, self.ppy, self.settings.min_observations),
            }

        return self._memoize(key, build)

    # ------------------------------------------------------------------ allocation

    def allocation(self, date: pd.Timestamp | None = None) -> tuple[pd.DataFrame, int | None]:
        if not self.ok:
            return pd.DataFrame(), None
        if date is None:
            date = self.as_of
        else:
            pos = max(self.frame.index.searchsorted(pd.Timestamp(date), side="right") - 1, 0)
            date = self.frame.index[pos]
        tg, year = alloc.targets_for(self.inputs.targets, date.year, self.settings.target_policy)
        return alloc.allocation_snapshot(self.state.market_value.loc[date], tg, self.names), year

    @cached_property
    def allocation_history(self) -> dict:
        ids = sorted(set(self.held_ids) | set(self.inputs.targets["instrument_id"]))
        weights = self.state.weight.reindex(columns=ids).fillna(0.0)
        tw, tt, applied = alloc.target_matrix(self.inputs.targets, weights.index, ids, self.settings.target_policy)
        drift = alloc.drift_history(weights, tw, tt)
        return {"weights": weights, "targets": tw, "tolerance": tt, "target_year": applied, "drift": drift}

    def rebalance(self, costs: TradeCosts, contribution: float = 0.0, buy_only: bool = True) -> tuple[pd.DataFrame, dict]:
        snapshot, _ = self.allocation()
        prices = self.state.price.iloc[-1]
        if buy_only:
            return invest_contribution(snapshot, prices, contribution, costs)
        return full_rebalance(snapshot, prices, costs, contribution)

    # ------------------------------------------------------------------ exports

    def daily_positions(self) -> pd.DataFrame:
        st = self.state
        parts = {
            "quantity": st.quantity, "price": st.price, "market_value": st.market_value, "weight": st.weight,
            "cost_basis": st.cost_basis, "inflow": st.inflow, "outflow": st.outflow,
            "pnl": st.pnl[st.quantity.columns], "daily_return": st.returns,
            "cumulative_return": st.returns.apply(lambda c: perf.index_from_returns(c) - 1.0),
            "price_age_days": self.prices.age_days.reindex(index=st.quantity.index, columns=st.quantity.columns),
        }
        stacked = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1)
        stacked.index.names = ["date", "instrument_id"]
        out = stacked.reset_index()
        active = (out["quantity"] != 0) | (out["inflow"] != 0) | (out["outflow"] != 0)
        out = out[active]
        out.insert(2, "instrument", out["instrument_id"].map(self.name))
        return out.reset_index(drop=True)


def _rf_checks(a: PortfolioAnalysis, log: FindingLog) -> None:
    if not a.ok:
        return
    if a.rf.country is None:
        log.add(Severity.WARNING, Dataset.RISK_FREE, "Missing risk-free observations", "No risk-free rates were imported; Sharpe and Sortino ratios are unavailable (or use the explicit 0% fallback).")
        return
    years = range(a.inception.year, a.as_of.year + 1)
    if a.settings.rf_mode == RiskFreeMode.MATCH_HORIZON:
        maturities = sorted({a.rf.maturity_for(h) for h in DEFAULT_HORIZONS})
    else:
        maturities = [a.settings.rf_maturity]
    for m in maturities:
        missing = [y for y in years if a.rf.quote(y, m).source != "observed"]
        if missing:
            q = a.rf.quote(missing[-1], m)
            how = {"carried": "carried forward from the latest earlier year", "zero": "replaced by an explicit 0% fallback", "unavailable": "treated as unavailable"}[q.source]
            log.add(
                Severity.WARNING, Dataset.RISK_FREE, "Missing risk-free observations",
                f"{a.rf.country} {m}Y yield missing for {', '.join(map(str, missing))}; {how} (see Settings → risk-free fallback).",
                recommendation=f"Add {a.rf.country} rows for these years to Risk_Free_Rates.",
            )


def _build_disclosures(a: PortfolioAnalysis) -> list[str]:
    s = a.settings
    notes = list(a.state.disclosures) if a.state else []
    notes.append(
        f"Cost basis: {'FIFO lots' if s.cost_basis_method == CostBasisMethod.FIFO else 'moving average cost'}. Purchase fees are capitalized into cost basis; "
        "sale fees reduce proceeds; realized P&L = net proceeds − cost basis released. Transfers move holdings between brokers without changing quantity, cost basis, cash, or P&L."
    )
    cal = "the union of all price-observation and transaction dates" if s.calendar_mode == CalendarMode.OBSERVED else "every weekday plus all observed dates"
    limit = f"at most {s.max_carry_forward_days} calendar days" if s.max_carry_forward_days is not None else "without a time limit"
    excluded = len(a.state.excluded_dates) if a.state else 0
    notes.append(
        f"Valuation calendar: {cal}. Each price is the latest observation on or before the date (no look-ahead), carried forward {limit}"
        + ("; same-day execution prices fill dates without a market price" if s.use_transaction_prices else "")
        + f". Missing prices are never treated as zero; {excluded} valuation date(s) without a complete valuation are excluded from returns."
    )
    notes.append(
        "Time-weighted return: daily chain-linked r = (Vₜ + Outₜ) / (Vₜ₋₁ + Inₜ) − 1, i.e. inflows are invested at the start of the day and outflows "
        "leave at the end of the day. Money-weighted return: XIRR (Actual/365) of dated flows with the period-start value as an initial outflow and "
        "the end value as a terminal inflow."
    )
    freq = {ReturnFrequency.DAILY: "daily", ReturnFrequency.WEEKLY: "weekly", ReturnFrequency.MONTHLY: "monthly"}[a.prices.frequency]
    notes.append(
        f"Risk statistics: {freq} returns annualized with {a.ppy} periods per year; sample standard deviation (n − 1); at least "
        f"{s.min_observations} observations required; historical 1-period VaR/CVaR at {s.var_confidence:.0%}. Undefined ratios are shown as unavailable."
    )
    rf_mode = (
        "maturity matched to the analysis horizon (1Y→1Y, 3Y→3Y, 5Y→5Y; nearest available otherwise), yield of the window's start year"
        if s.rf_mode == RiskFreeMode.MATCH_HORIZON else f"{s.rf_maturity}Y yield of each calendar year"
    )
    notes.append(
        f"Risk-free rate: {a.rf.country or 'none available'}, {rf_mode}; per-period rate (1 + y)^(1/{a.ppy}) − 1; missing years: {s.rf_fallback.value.replace('_', ' ')}."
    )
    notes.append(
        "Allocation: weights relative to the market value of securities; targets linked by ISIN; years without targets "
        + ("use the most recent earlier target year." if s.target_policy == TargetPolicy.CARRY_FORWARD else "have no targets.")
    )
    return notes


def analyze(inputs: PortfolioInputs, settings: AnalysisSettings) -> PortfolioAnalysis:
    log = FindingLog(list(inputs.findings.items))
    if inputs.transactions.empty:
        log.add(Severity.ERROR, Dataset.TRANSACTIONS, "Insufficient data", "No valid transactions were imported; holdings and performance cannot be calculated.", recommendation="Add at least one Buy transaction.")
    if inputs.prices.empty:
        log.add(Severity.ERROR, Dataset.PRICES, "Insufficient data", "No valid price observations were imported; positions cannot be valued.")
    ledger = run_ledger(inputs.transactions, settings.cost_basis_method, log)
    calendar = build_calendar(inputs, settings)
    pm = build_price_matrix(inputs, settings, calendar)
    state = build_portfolio(inputs, ledger, pm, settings, log) if not inputs.prices.empty else None
    quality = price_quality(inputs, pm, state.quantity if state is not None else None, log)
    rf = RiskFreeProvider(inputs.risk_free, settings)
    a = PortfolioAnalysis(inputs, settings, log, ledger, pm, state, quality, rf)

    traded = set(inputs.transactions["instrument_id"])
    comparison_only = [i for i in a.priced_ids if i not in traded]
    if comparison_only:
        log.add(Severity.INFO, Dataset.PRICES, "Prices without transactions", f"{len(comparison_only)} instruments have prices but no transactions; they are available for comparisons only: " + ", ".join(a.name(i) for i in comparison_only) + ".")
    if inputs.targets.empty:
        log.add(Severity.INFO, Dataset.COMPOSITION, "No target allocation", "No Portfolio_Composition targets were supplied; drift and rebalancing views are unavailable.")
    elif a.ok:
        untargeted = [i for i in a.current_ids if i not in set(inputs.targets["instrument_id"])]
        if untargeted:
            log.add(Severity.INFO, Dataset.COMPOSITION, "Untargeted holdings", "Current holdings without any target weight: " + ", ".join(a.name(i) for i in untargeted) + ".")
        targeted_unknown = [i for i in set(inputs.targets["instrument_id"]) if i not in a.priced_ids]
        if targeted_unknown:
            log.add(Severity.WARNING, Dataset.COMPOSITION, "Target without prices", "Targets reference instruments without price data: " + ", ".join(sorted(targeted_unknown)) + ".")
    if a.ok:
        n = len(a.entity(PORTFOLIO_ID).risk_returns)
        if n < settings.min_observations:
            log.add(Severity.WARNING, Dataset.ANALYSIS, "Insufficient data", f"Only {n} return observations; volatility and risk-adjusted ratios need at least {settings.min_observations}.")
        _rf_checks(a, log)
    a.disclosures = _build_disclosures(a)
    return a
