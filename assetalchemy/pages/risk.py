from __future__ import annotations

import pandas as pd
import streamlit as st

from assetalchemy.core import performance as perf
from assetalchemy.core.models import PORTFOLIO_ID
from assetalchemy.pages._common import PORTFOLIO_LABEL, colors_by_name, entity_options
from assetalchemy.ui import charts, state, tables
from assetalchemy.ui import components as ui
from assetalchemy.ui import formatting as fmt
from assetalchemy.ui.charts import CONFIG
from assetalchemy.ui.theme import BRAND, LOSS, TARGET

WINDOWS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}

DEFINITIONS = r"""
**Returns.** $r_t$ are periodic portfolio TWR returns (daily unless prices are weekly/monthly). Annualization uses $P$ periods per year.

| Measure | Definition |
|---|---|
| Volatility | $\sigma = \sqrt{P}\,\mathrm{sd}(r_t)$, sample standard deviation $(n-1)$ |
| Excess return | $e_t = r_t - r^f_t$, with $r^f_t = (1+y)^{1/P}-1$ from the selected government yield |
| Sharpe ratio | $\dfrac{P\,\bar e}{\sqrt{P}\,\mathrm{sd}(e_t)}$ |
| Downside deviation | $\sqrt{P}\,\sqrt{\tfrac{1}{n}\sum_t \min(e_t,0)^2}$ (target = risk-free) |
| Sortino ratio | $P\,\bar e \,/\,$ downside deviation |
| Max drawdown | $\min_t \left(I_t / \max_{s\le t} I_s - 1\right)$ on the TWR index $I$ |
| Calmar ratio | annualized return $/\,|\text{max drawdown}|$ (periods ≥ 1 year) |
| Historical VaR$_\alpha$ | $-\,q_{1-\alpha}(r_t)$, empirical quantile (linear interpolation) |
| CVaR$_\alpha$ | $-\,\mathrm{mean}(r_t \mid r_t \le q_{1-\alpha})$ |
| HHI / effective N | $\sum_i w_i^2$ and $1/\mathrm{HHI}$ |
| Diversification ratio | $\sum_i w_i\sigma_i \,/\, \sqrt{w^\top \Sigma w}$ |
| Risk contribution | $RC_i = w_i (\Sigma w)_i / \sigma_p$, with $\sum_i RC_i = \sigma_p$ |

Ratios are shown as **—** when undefined (zero volatility, no downside observations, too few observations, or no risk-free data) — never as zero.
"""


def render() -> None:
    a = ui.require_analysis()
    start, end, label = state.selected_range(a)
    ui.page_header("Risk", "Volatility, drawdowns, tail risk, dependence and concentration.", a, label, start, end)
    options = entity_options(a)
    c1, _ = st.columns([2, 3])
    with c1:
        choice = st.selectbox("Series", list(options), index=0, key="risk-entity", help="Portfolio TWR or an instrument's market price returns.")
    eid = options[choice]
    s = a.stats(eid, start, end)
    value = a.frame["total_value"].iloc[-1]
    conf = a.settings.var_confidence
    var_eur = f"≈ {fmt.eur(s['var'] * value)} on today's value" if s["var"] is not None and eid == PORTFOLIO_ID else None
    ui.kpi_row([
        dict(label="Volatility (ann.)", value=fmt.pct(s["volatility"], 1)),
        dict(label="Downside deviation", value=fmt.pct(s["downside_deviation"], 1)),
        dict(label="Sharpe ratio", value=fmt.ratio(s["sharpe"]), help=f"Risk-free: {s['rf_label']}"),
        dict(label="Sortino ratio", value=fmt.ratio(s["sortino"])),
        dict(label="Calmar ratio", value=fmt.ratio(s["calmar"]), help="Requires at least one year."),
        dict(label="Max drawdown", value=fmt.pct(s["max_drawdown"], 1)),
        dict(label=f"VaR {conf:.0%} (1 period)", value=fmt.pct(s["var"], 2), help=var_eur or "Historical, one return period."),
        dict(label=f"CVaR {conf:.0%}", value=fmt.pct(s["cvar"], 2), help="Average loss beyond VaR."),
    ])

    left, right = st.columns([3, 2], gap="medium")
    with left, ui.card():
        ui.section("Drawdown", "Decline from the running peak of the cumulative index.")
        dd, episodes = a.drawdowns(eid, start, end)
        st.plotly_chart(charts.drawdown({choice: dd}, {choice: LOSS}, height=280), config=CONFIG, key="risk-dd")
    with right, ui.card():
        ui.section("Largest drawdowns")
        if episodes.empty:
            st.caption("No drawdowns in this period.")
        else:
            st.dataframe(episodes[["peak", "trough", "recovery", "depth", "duration_days"]], hide_index=True, column_config={
                "peak": tables.date("Peak"), "trough": tables.date("Trough"), "recovery": tables.date("Recovered", "Empty: not yet recovered"), "depth": tables.pct("Depth"),
                "duration_days": tables.number("Days", "%d", "Peak to recovery (or to the last date if not recovered)")})
            longest = episodes.loc[episodes["duration_days"].idxmax()]
            st.caption(f"Longest of these: {int(longest['duration_days'])} days from {fmt.date(longest['peak'])}" + ("" if longest["recovered"] else " — not yet recovered") + ".")

    left, right = st.columns(2, gap="medium")
    e = a.entity(eid)
    rr = e.risk_returns[(e.risk_returns.index >= start) & (e.risk_returns.index <= end)]
    with left, ui.card():
        ui.section("Rolling volatility", "Annualized standard deviation over a trailing window of observations.")
        window = st.segmented_control("Window", list(WINDOWS), default="3M", key="risk-roll", required=True)
        rv = perf.rolling_volatility(e.risk_returns, WINDOWS[window], a.ppy)
        rv = rv[(rv.index >= start) & (rv.index <= end)].dropna()
        st.plotly_chart(charts.lines({choice: rv}, {choice: BRAND}, y_format=".0%", height=280, hover="%{y:.1%}", baseline=None), config=CONFIG, key="risk-rollvol")
    with right, ui.card():
        ui.section("Return distribution", f"{a.prices.frequency.value.title()} returns with normal fit and historical VaR/CVaR.")
        st.plotly_chart(charts.histogram(rr, s["var"], s["cvar"], conf, height=300, label=a.prices.frequency.value.title()), config=CONFIG, key="risk-hist")
        d = perf.distribution_stats(rr)
        st.caption(f"Skewness {fmt.ratio(d['skew'])} · excess kurtosis {fmt.ratio(d['kurtosis'])} · Jarque–Bera p-value {fmt.ratio(d['jarque_bera_p'], 3)} · n = {len(rr.dropna())}")

    profile = a.risk_profile(start, end)
    names = colors_by_name(a)
    left, right = st.columns(2, gap="medium")
    with left, ui.card():
        ui.section("Correlation of current holdings", "Pairwise correlation of instrument price returns in the period (min. observations enforced).")
        corr = profile["correlation"]
        if corr.empty or corr.shape[0] < 2:
            st.caption("At least two holdings with sufficient overlapping history are required.")
        else:
            st.plotly_chart(charts.heatmap_matrix(corr, [a.name(i) for i in corr.columns]), config=CONFIG, key="risk-corr")
    with right, ui.card():
        ui.section("Risk vs. return", "Annualized return and volatility in the selected period (≥ 1 year needed for annualized returns).")
        rows = []
        short = []
        for n, i in options.items():
            inception = a.entity(i).inception
            if inception is None:
                continue
            st_i = a.stats(i, max(pd.Timestamp(start), inception), end)
            ret = st_i["annualized_return"]
            if ret is None:
                short.append(n)
                continue
            if st_i["volatility"] is not None:
                rows.append({"name": n, "volatility": st_i["volatility"], "ret": ret, "kind": "portfolio" if i == PORTFOLIO_ID else "instrument"})
        if rows:
            st.plotly_chart(charts.risk_return(pd.DataFrame(rows), names), config=CONFIG, key="risk-scatter")
            st.caption("Series that start inside the period are annualized over their own available history."
                       + (f" Not shown (less than one year of data): {', '.join(short)}." if short else ""))
        else:
            st.caption("Annualized figures need at least one year of data in the selected period.")

    dec = profile["decomposition"]
    conc = profile["concentration"]
    with ui.card():
        ui.section("Concentration & diversification", "Current weights; covariance from complete overlapping returns in the selected period.")
        ui.kpi_row([
            dict(label="HHI", value=fmt.ratio(conc["hhi"], 3), help="Herfindahl–Hirschman index of weights (1 = single position)."),
            dict(label="Effective positions", value=fmt.ratio(conc["effective_n"], 1), help="1 / HHI"),
            dict(label="Largest / top-3 weight", value=f"{fmt.pct(conc['top1'], 0)} / {fmt.pct(conc['top3'], 0)}"),
            dict(label="Diversification ratio", value=fmt.ratio(dec["diversification_ratio"]), help=dec["reason"] or "Σ wᵢσᵢ / σₚ — above 1 means correlations below 1 reduce risk."),
        ], columns=4)
        contrib = dec["contributions"]
        if isinstance(contrib, pd.DataFrame) and not contrib.empty:
            contrib = contrib.assign(name=contrib["instrument_id"].map(a.name)).sort_values("risk_share")
            l, r = st.columns([3, 2], gap="medium")
            with l:
                st.plotly_chart(charts.paired_bars(contrib, {"weight": ("Weight", TARGET), "risk_share": ("Share of risk", BRAND)}), config=CONFIG, key="risk-contrib")
            with r:
                st.dataframe(contrib[["name", "weight", "risk_share", "volatility"]].sort_values("risk_share", ascending=False), hide_index=True, column_config={
                    "name": "Instrument", "weight": tables.pct("Weight"), "risk_share": tables.pct("Share of risk", "Euler risk contribution ÷ portfolio volatility"), "volatility": tables.pct("Volatility")})
                st.caption(f"Ex-ante volatility of current weights: {fmt.pct(dec['portfolio_volatility'], 1)} ({dec['observations']} observations).")
        elif dec["reason"]:
            st.caption(dec["reason"])

    with st.expander("Definitions", icon=":material/function:"):
        st.markdown(DEFINITIONS)
        for line in a.disclosures[3:6]:
            st.caption(line)
