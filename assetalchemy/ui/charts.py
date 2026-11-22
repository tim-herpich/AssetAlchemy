"""Centralized Plotly chart builders. Pure functions: data in, figure out (testable without Streamlit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from assetalchemy.ui.theme import BRAND, CASH, DIVERGING, FONT, GAIN, LOSS, NEUTRAL, SEQUENTIAL, TARGET

CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}
GRID = "rgba(128,128,128,0.14)"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def layout(fig: go.Figure, height: int = 340, legend: bool = True, y_format: str | None = None, y_title: str | None = None, hovermode: str = "x unified", dates: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=10, t=34 if legend else 12, b=4),
        hovermode=hovermode,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11), title=None),
        font=dict(family=FONT, size=12),
        hoverlabel=dict(font=dict(family=FONT, size=12), namelength=-1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.18,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, ticks="outside", ticklen=3, tickcolor=GRID, showline=False)
    if dates:
        fig.update_xaxes(hoverformat="%d %b %Y", tickformatstops=[dict(dtickrange=[None, 86_400_000 * 40], value="%d %b\n%Y"), dict(dtickrange=[86_400_000 * 40, None], value="%b\n%Y")])
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=y_format, title=dict(text=y_title, font=dict(size=11)) if y_title else None, ticks="")
    return fig


def _zero_line(fig: go.Figure, row=None, col=None) -> None:
    kwargs = dict(y=0, line_width=1, line_color="rgba(128,128,128,0.45)")
    if row:
        kwargs.update(row=row, col=col)
    fig.add_hline(**kwargs)


# --------------------------------------------------------------------------- portfolio


def value_vs_invested(frame: pd.DataFrame, show_cash: bool = False, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame.index, y=frame["total_value"], name="Portfolio value", mode="lines", line=dict(color=BRAND, width=2.2),
                             fill="tozeroy", fillcolor=_rgba(BRAND, 0.10), hovertemplate="€%{y:,.0f}<extra>Portfolio value</extra>"))
    fig.add_trace(go.Scatter(x=frame.index, y=frame["net_invested"], name="Net invested capital", mode="lines", line=dict(color=TARGET, width=1.6, dash="dot", shape="hv"),
                             hovertemplate="€%{y:,.0f}<extra>Net invested</extra>"))
    if show_cash and frame["cash"].abs().max() > 0:
        fig.add_trace(go.Scatter(x=frame.index, y=frame["cash"], name="Cash", mode="lines", line=dict(color=CASH, width=1.2), hovertemplate="€%{y:,.0f}<extra>Cash</extra>"))
    return layout(fig, height, y_format="~s", y_title="EUR")


def lines(series: dict[str, pd.Series], colors: dict[str, str], y_format: str = ".1%", height: int = 340, y_title: str | None = None, hover: str = "%{y:.2%}", baseline: float | None = 0.0, widths: dict[str, float] | None = None) -> go.Figure:
    fig = go.Figure()
    for name, s in series.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines", connectgaps=False,
                                 line=dict(color=colors.get(name, NEUTRAL), width=(widths or {}).get(name, 1.8)),
                                 hovertemplate=f"{hover}<extra>{name}</extra>"))
    if baseline is not None:
        fig.add_hline(y=baseline, line_width=1, line_color="rgba(128,128,128,0.45)")
    return layout(fig, height, y_format=y_format, y_title=y_title)


def drawdown(dd: dict[str, pd.Series], colors: dict[str, str], height: int = 260) -> go.Figure:
    fig = go.Figure()
    for name, s in dd.items():
        c = colors.get(name, LOSS)
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines", line=dict(color=c, width=1.4), fill="tozeroy", fillcolor=_rgba(c, 0.12) if c.startswith("#") else None,
                                 hovertemplate=f"%{{y:.2%}}<extra>{name}</extra>"))
    return layout(fig, height, y_format=".0%", legend=len(dd) > 1)


def donut(labels: list[str], values: list[float], colors: list[str], center: str, height: int = 340) -> go.Figure:
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.66, sort=False, direction="clockwise", marker=dict(colors=colors, line=dict(width=1, color="rgba(0,0,0,0)")),
                           textinfo="percent", textposition="outside", textfont=dict(size=11), automargin=True,
                           hovertemplate="%{label}<br>€%{value:,.0f} · %{percent}<extra></extra>"))
    fig.add_annotation(text=center, showarrow=False, font=dict(size=14, family=FONT))
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=True, font=dict(family=FONT, size=12),
                      legend=dict(orientation="h", yanchor="top", y=-0.04, x=0.5, xanchor="center", font=dict(size=11)), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def contribution_bars(df: pd.DataFrame, value_col: str = "contribution", fmt: str = ".2%", height: int | None = None) -> go.Figure:
    d = df.sort_values(value_col)
    colors = [GAIN if v >= 0 else LOSS for v in d[value_col]]
    text = [("+" if v > 0 else "") + format(v, fmt) for v in d[value_col]] if "%" in fmt else [f"€{v:+,.0f}" for v in d[value_col]]
    fig = go.Figure(go.Bar(x=d[value_col], y=d["name"], orientation="h", marker_color=colors, text=text, textposition="outside", cliponaxis=False,
                           customdata=d[["pnl"]].to_numpy() if "pnl" in d else None,
                           hovertemplate="%{y}<br>Contribution %{x:.2%}<br>P&L €%{customdata[0]:,.0f}<extra></extra>" if "pnl" in d and value_col == "contribution" else "%{y}: %{x}<extra></extra>"))
    fig.add_vline(x=0, line_width=1, line_color="rgba(128,128,128,0.5)")
    layout(fig, height or max(220, 34 * len(d) + 40), legend=False, hovermode="closest", dates=False)
    lo, hi = float(min(d[value_col].min(), 0)), float(max(d[value_col].max(), 0))
    pad = (hi - lo) * 0.22 or 0.01
    fig.update_xaxes(tickformat=fmt.replace("+", ""), showgrid=True, gridcolor=GRID, range=[lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else 0)])
    fig.update_yaxes(showgrid=False)
    return fig


def monthly_heatmap(table: pd.DataFrame, height: int | None = None) -> go.Figure:
    t = table.sort_index(ascending=False)
    z = t.to_numpy(dtype=float)
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v * 100:+.1f}")(np.nan_to_num(z)))
    bound = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 0.05
    fig = go.Figure(go.Heatmap(z=z, x=MONTHS[: t.shape[1]], y=[str(y) for y in t.index], text=text, texttemplate="%{text}", textfont=dict(size=11),
                               colorscale=DIVERGING, zmid=0, zmin=-bound, zmax=bound, xgap=2, ygap=2, showscale=False,
                               hovertemplate="%{x} %{y}: %{z:.2%}<extra></extra>"))
    layout(fig, height or 34 * len(t) + 60, legend=False, hovermode="closest", dates=False)
    fig.update_yaxes(showgrid=False, type="category")
    fig.update_xaxes(side="top", showgrid=False, ticks="")
    return fig


def grouped_bars(df: pd.DataFrame, x: str, y: str, group: str, colors: dict[str, str], y_format: str = ".0%", height: int = 320, hover: str = "%{y:.2%}") -> go.Figure:
    fig = go.Figure()
    for name, sub in df.groupby(group, sort=False):
        fig.add_trace(go.Bar(x=sub[x].astype(str), y=sub[y], name=name, marker_color=colors.get(name, NEUTRAL), hovertemplate=f"{name}<br>%{{x}}: {hover}<extra></extra>"))
    _zero_line(fig)
    layout(fig, height, y_format=y_format, hovermode="closest", dates=False)
    fig.update_xaxes(type="category")
    return fig


def daily_returns(r: pd.Series, height: int = 240) -> go.Figure:
    colors = np.where(r >= 0, GAIN, LOSS)
    fig = go.Figure(go.Bar(x=r.index, y=r.values, marker_color=colors, marker_line_width=0, hovertemplate="%{x|%d %b %Y}: %{y:.2%}<extra></extra>"))
    return layout(fig, height, legend=False, y_format=".1%", hovermode="closest")


def histogram(r: pd.Series, var: float | None, cvar: float | None, confidence: float, height: int = 320, label: str = "Daily") -> go.Figure:
    r = r.dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=r, nbinsx=70, marker_color=_rgba(BRAND, 0.55), marker_line=dict(width=0), name=f"{label} returns", histnorm="probability density",
                               hovertemplate="%{x:.2%}: density %{y:.1f}<extra></extra>"))
    if len(r) > 8 and r.std() > 0:
        xs = np.linspace(r.min(), r.max(), 200)
        fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, r.mean(), r.std()), mode="lines", line=dict(color=TARGET, width=1.4, dash="dot"), name="Normal fit", hoverinfo="skip"))
    peak = float(np.histogram(r, bins=70, density=True)[0].max()) if len(r) else 1.0
    for value, name, dash in ((var, f"VaR {confidence:.0%}", "dash"), (cvar, f"CVaR {confidence:.0%}", "dot")):
        if value is not None:
            fig.add_trace(go.Scatter(x=[-value, -value], y=[0, peak * 1.05], mode="lines", name=f"{name}: {-value:.2%}", line=dict(color=LOSS, dash=dash, width=1.8), hoverinfo="skip"))
    layout(fig, height, y_format=None, hovermode="closest", dates=False)
    fig.update_xaxes(tickformat=".1%", showgrid=False)
    fig.update_yaxes(title=dict(text="Density", font=dict(size=11)))
    return fig


def heatmap_matrix(m: pd.DataFrame, labels: list[str], height: int | None = None, fmt: str = ".2f", zmin=-1, zmax=1, colorscale=None) -> go.Figure:
    z = m.to_numpy(dtype=float)
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: format(v, fmt))(np.nan_to_num(z)))
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, text=text, texttemplate="%{text}" if len(labels) <= 14 else None, textfont=dict(size=11),
                               colorscale=colorscale or DIVERGING, zmin=zmin, zmax=zmax, zmid=0 if zmin < 0 else None, xgap=2, ygap=2,
                               colorbar=dict(thickness=10, outlinewidth=0, len=0.8), hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    layout(fig, height or max(320, 30 * len(labels) + 120), legend=False, hovermode="closest", dates=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickangle=-30, showgrid=False)
    return fig


def risk_return(df: pd.DataFrame, colors: dict[str, str], height: int = 360) -> go.Figure:
    fig = go.Figure()
    for _, row in df.iterrows():
        is_portfolio = row["kind"] == "portfolio"
        fig.add_trace(go.Scatter(x=[row["volatility"]], y=[row["ret"]], mode="markers", name=row["name"],
                                 marker=dict(size=16 if is_portfolio else 12, color=colors.get(row["name"], NEUTRAL), symbol="diamond" if is_portfolio else "circle", line=dict(width=1, color="rgba(255,255,255,0.6)")),
                                 hovertemplate=f"{row['name']}<br>Volatility %{{x:.2%}}<br>Return %{{y:.2%}}<extra></extra>"))
    _zero_line(fig)
    layout(fig, height, legend=True, y_format=".0%", hovermode="closest", dates=False, y_title="Annualized return")
    fig.update_xaxes(tickformat=".0%", title=dict(text="Annualized volatility", font=dict(size=11)), showgrid=True, gridcolor=GRID, rangemode="tozero")
    return fig


def stacked_weights(weights: pd.DataFrame, colors: dict[str, str], height: int = 340) -> go.Figure:
    fig = go.Figure()
    for col in weights.columns:
        fig.add_trace(go.Scatter(x=weights.index, y=weights[col], name=col, mode="lines", stackgroup="w", line=dict(width=0.6, color=colors.get(col, NEUTRAL)),
                                 hovertemplate=f"%{{y:.1%}}<extra>{col}</extra>"))
    layout(fig, height, y_format=".0%")
    fig.update_yaxes(range=[0, 1])
    return fig


def target_bands(snapshot: pd.DataFrame, colors: dict[str, str], height: int | None = None) -> go.Figure:
    d = snapshot.sort_values("target_weight")
    fig = go.Figure()
    has_band = d["lower"].notna()
    fig.add_trace(go.Bar(y=d.loc[has_band, "name"], x=(d["upper"] - d["lower"])[has_band], base=d.loc[has_band, "lower"].clip(lower=0), orientation="h",
                         marker_color="rgba(128,128,128,0.16)", name="Tolerance band", hovertemplate="%{y}<br>Band %{base:.1%} – %{customdata:.1%}<extra></extra>",
                         customdata=d.loc[has_band, "upper"]))
    fig.add_trace(go.Scatter(y=d["name"], x=d["target_weight"], mode="markers", name="Target", marker=dict(symbol="line-ns", size=22, line=dict(width=2.4, color=TARGET)),
                             hovertemplate="%{y}<br>Target %{x:.1%}<extra></extra>"))
    status_color = d["status"].map({"Above band": LOSS, "Below band": LOSS}).fillna(BRAND)
    fig.add_trace(go.Scatter(y=d["name"], x=d["weight"], mode="markers", name="Actual", marker=dict(symbol="diamond", size=12, color=status_color, line=dict(width=1, color="rgba(255,255,255,0.7)")),
                             customdata=np.stack([d["deviation"].fillna(0) * 100], axis=-1), hovertemplate="%{y}<br>Actual %{x:.1%} (%{customdata[0]:+.1f} pp)<extra></extra>"))
    layout(fig, height or max(240, 46 * len(d) + 60), hovermode="closest", dates=False)
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID, rangemode="tozero")
    fig.update_layout(barmode="overlay")
    return fig


def drift(drift_df: pd.DataFrame, height: int = 280) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=drift_df.index, y=drift_df["breaches"], name="Tolerance breaches", marker_color=_rgba(LOSS, 0.35), hovertemplate="%{y:.0f} breaches<extra></extra>"), secondary_y=True)
    fig.add_trace(go.Scatter(x=drift_df.index, y=drift_df["total_drift"], name="Total drift (½ Σ|w − target|)", mode="lines", line=dict(color=BRAND, width=1.8), hovertemplate="%{y:.1%}<extra>Drift</extra>"), secondary_y=False)
    layout(fig, height, y_format=".0%")
    fig.update_yaxes(secondary_y=True, showgrid=False, tickformat="d", rangemode="tozero")
    return fig


# --------------------------------------------------------------------------- instruments & transactions


def price_with_trades(price: pd.Series, trades: pd.DataFrame, avg_cost: pd.Series | None, color: str, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=price.index, y=price.values, name="Market price", mode="lines", line=dict(color=color, width=1.8), connectgaps=False, hovertemplate="€%{y:,.2f}<extra>Price</extra>"))
    if avg_cost is not None and avg_cost.notna().any():
        fig.add_trace(go.Scatter(x=avg_cost.index, y=avg_cost.values, name="Average cost", mode="lines", line=dict(color=TARGET, width=1.3, dash="dot", shape="hv"), hovertemplate="€%{y:,.2f}<extra>Avg cost</extra>"))
    for action, symbol, c in (("Buy", "triangle-up", GAIN), ("Sell", "triangle-down", LOSS)):
        sub = trades[trades["action"] == action]
        if not sub.empty:
            fig.add_trace(go.Scatter(x=sub["date"], y=sub["price"], mode="markers", name=action, marker=dict(symbol=symbol, size=10, color=c, line=dict(width=1, color="rgba(255,255,255,0.8)")),
                                     customdata=np.stack([sub["quantity"], sub["amount"], sub["broker"]], axis=-1),
                                     hovertemplate=f"{action} %{{customdata[0]:,.4f}} @ €%{{y:,.2f}}<br>€%{{customdata[1]:,.2f}} · %{{customdata[2]}}<extra></extra>"))
    return layout(fig, height, y_format=",.2f", y_title="EUR")


def step(series: pd.Series, name: str, color: str, height: int = 240, y_format: str = ",.2f", fill: bool = True) -> go.Figure:
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, name=name, mode="lines", line=dict(color=color, width=1.6, shape="hv"), fill="tozeroy" if fill else None,
                               fillcolor=_rgba(color, 0.10) if fill else None, hovertemplate=f"%{{y:{y_format}}}<extra>{name}</extra>"))
    return layout(fig, height, legend=False, y_format=y_format)


def activity(monthly: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=monthly.index, y=monthly["buys"], name="Purchases", marker_color=_rgba(GAIN, 0.75), hovertemplate="€%{y:,.0f}<extra>Purchases</extra>"))
    fig.add_trace(go.Bar(x=monthly.index, y=-monthly["sells"], name="Sales", marker_color=_rgba(LOSS, 0.75), hovertemplate="€%{y:,.0f}<extra>Sales</extra>"))
    if "income" in monthly and monthly["income"].abs().sum() > 0:
        fig.add_trace(go.Bar(x=monthly.index, y=monthly["income"], name="Distributions", marker_color=_rgba("#D08F2E", 0.8), hovertemplate="€%{y:,.0f}<extra>Distributions</extra>"))
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly["buys"] - monthly["sells"], name="Net capital deployed", mode="lines", line=dict(color=TARGET, width=1.4), hovertemplate="€%{y:,.0f}<extra>Net</extra>"))
    fig.update_layout(barmode="relative")
    return layout(fig, height, y_format="~s", y_title="EUR")


def stacked_bars(df: pd.DataFrame, x: str, y: str, color: str, colors: dict[str, str] | None = None, height: int = 300, y_format: str = ",.0f", hover: str = "€%{y:,.2f}") -> go.Figure:
    fig = go.Figure()
    for i, (name, sub) in enumerate(df.groupby(color, sort=True)):
        c = (colors or {}).get(name)
        fig.add_trace(go.Bar(x=sub[x].astype(str), y=sub[y], name=str(name), marker_color=c, hovertemplate=f"{name} · %{{x}}: {hover}<extra></extra>"))
    fig.update_layout(barmode="stack")
    layout(fig, height, y_format=y_format, hovermode="closest", dates=False)
    fig.update_xaxes(type="category")
    return fig


def timeline(trades: pd.DataFrame, colors: dict[str, str], height: int | None = None) -> go.Figure:
    fig = go.Figure()
    sizes = np.clip(np.sqrt(trades["amount"].fillna(0).abs()) / 2.5, 5, 26)
    symbols = trades["action"].map({"Buy": "triangle-up", "Sell": "triangle-down", "Transfer": "diamond-wide", "Dividend": "circle"}).fillna("circle")
    fig.add_trace(go.Scatter(x=trades["date"], y=trades["name"], mode="markers",
                             marker=dict(size=sizes, symbol=symbols, color=[colors.get(i, NEUTRAL) for i in trades["instrument_id"]], opacity=0.8, line=dict(width=0.6, color="rgba(255,255,255,0.7)")),
                             customdata=np.stack([trades["action"], trades["broker"], trades["quantity"].fillna(0), trades["amount"].fillna(0)], axis=-1),
                             hovertemplate="%{x|%d %b %Y} · %{customdata[0]} · %{customdata[1]}<br>%{y}<br>Qty %{customdata[2]:,.4f} · €%{customdata[3]:,.2f}<extra></extra>"))
    layout(fig, height or max(240, 44 * trades["name"].nunique() + 80), legend=False, hovermode="closest")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, type="category")
    return fig


def coverage_heatmap(cov: pd.DataFrame, height: int | None = None) -> go.Figure:
    z = cov.to_numpy(dtype=float)
    fig = go.Figure(go.Heatmap(z=z, x=[c.strftime("%b %Y") for c in cov.columns], y=list(cov.index), colorscale=SEQUENTIAL, zmin=0, zmax=1, xgap=1, ygap=2,
                               colorbar=dict(thickness=10, outlinewidth=0, tickformat=".0%", len=0.8), hovertemplate="%{y} · %{x}: %{z:.0%} of sessions priced<extra></extra>"))
    layout(fig, height or max(200, 34 * len(cov) + 90), legend=False, hovermode="closest", dates=False)
    fig.update_xaxes(showgrid=False, nticks=12)
    return fig


def paired_bars(df: pd.DataFrame, cols: dict[str, str], height: int | None = None, fmt: str = ".1%") -> go.Figure:
    fig = go.Figure()
    for col, (label, color) in cols.items():
        fig.add_trace(go.Bar(y=df["name"], x=df[col], name=label, orientation="h", marker_color=color, hovertemplate=f"%{{y}}<br>{label}: %{{x:{fmt}}}<extra></extra>"))
    fig.update_layout(barmode="group")
    layout(fig, height or max(240, 52 * len(df) + 60), hovermode="closest", dates=False)
    fig.update_xaxes(tickformat=fmt, showgrid=True, gridcolor=GRID)
    return fig
