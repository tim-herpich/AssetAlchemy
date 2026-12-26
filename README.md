# AssetAlchemy

Portfolio intelligence from your own investment records — a Python/Streamlit application that turns
transactions, historical prices, risk-free rates and target allocations into holdings, time- and
money-weighted performance, risk, allocation drift and rebalancing suggestions.

Everything runs locally. No market-data APIs, no cloud services, usage statistics disabled.

## Installation

Python 3.12+ and Streamlit 1.56+ (required for the app's selection controls).

```bash
python -m pip install -r requirements.txt
```

Rerun this command in an existing environment to update any dependencies below the required versions.

> `starlette<1.8` is pinned on purpose: Starlette 1.8+ breaks file downloads in Streamlit 1.58
> (its gzip middleware sends the response body before the headers → HTTP 500).

## Starting the app

```bash
streamlit run app.py
```

Open http://localhost:8501. The server binds to `localhost` only (see `.streamlit/config.toml`).
The first screen offers **Upload portfolio · Explore demo · Download Excel template**.

Light and dark themes are both configured; switch via the app menu (⋮ → Settings → Theme).

## Importing data

Download the template from the home page or **Data & Settings → Templates**. One workbook with these sheets
(title in row 1 and headers in row 2, or headers in row 1; any row order; append freely):

| Sheet | Columns |
|---|---|
| `Transactions` | Broker, Product, ISIN, Date, Exchange, Action, Quantity, Price in €, Cash Flow in €, Fee in € |
| `Historical_Prices` | Product, ISIN, Date, Price (an old `Lookup Key` column is ignored) |
| `Risk_Free_Rates` | Year, Country, 1Y-Yield, 3Y-Yield, 5Y-Yield, 10Y-Yield, 20Y-Yield, 30Y-Yield (decimals: 0.025 = 2.5%) |
| `Portfolio_Composition` *(optional)* | Year, Instrument, ISIN, Target Weight in Portfolio, Weight Deviation Tolerance |
| `Cash_Movements` *(optional)* | Date, Broker, Type (Deposit/Withdrawal/Dividend/Interest/Fee), Amount in €, ISIN, Note |

Individual CSV/XLSX files per dataset are also accepted (datasets are detected from the headers).

Workflow: **Data & Settings → Import** → upload → *Load & validate* (preview + findings) → **Analyze Portfolio**.
Expensive processing only runs on that explicit action; filters and page changes reuse cached results.

Conventions:

* **Actions**: `Buy`, `Sell`, `Transfer` (signed quantity: + into / − out of this broker), `Transfer In`,
  `Transfer Out`, `Dividend`. Cash Flow is the positive gross trade value; direction comes from Action.
* **Dates**: native Excel dates, Excel serials (1900/1904 epoch), ISO `2025-01-31`, dotted `31.01.2025`.
  Ambiguous slash dates (`03/04/2025`) are flagged unless a convention is chosen or other rows disambiguate.
* **Numbers**: `1.234,56` and `1,234.56` both work; percent strings (`2.5%`) only in rate/weight columns.
* **Legacy layout**: broker blocks in L:T / V:AD / AF:AN are read only if the consolidated A:J table is
  empty — never both, so trades are never double counted.

## Calculation methodology

The engine (`assetalchemy/core`) is independent of Streamlit. Every applied convention is also listed in
the app under **Data & Settings → Methodology** and exported with the analysis workbook.

**Identity.** ISIN-first: uppercased, whitespace removed, checksum validated but never rewritten. Rows
without ISIN match an instrument by product name only if that name maps to exactly one ISIN; otherwise a
`NAME:` identifier is created and flagged.

**Accounting.** Moving-average cost (default) or FIFO, computed with `Decimal`. Purchase fees are
capitalized; sale fees reduce proceeds; realized P&L = net proceeds − cost basis released. Transfers move
holdings between brokers without changing portfolio quantity, cost basis, cash or P&L; broker-level
holdings are reconciled and unbalanced or quantity-less transfers are flagged. Same-day order per
instrument: buys, transfers, dividends, sells. Overselling is reported as an error, never clamped.

**Accounting modes** (what counts as an external flow):

* *Securities sleeve* (default without cash data): returns measure the securities held; capital deployed
  into purchases is an inflow, net proceeds and distributions are outflows. These are **not** claimed to
  be account deposits/withdrawals.
* *Inferred cash* (estimate): proceeds stay as 0% cash; a contribution is inferred only when a purchase
  exceeds available cash; withdrawals are never inferred.
* *Cash ledger* (exact, automatic when `Cash_Movements` contains deposits/withdrawals): external flows are
  deposits and withdrawals; negative cash balances are flagged.

**Valuation.** Calendar = union of price and transaction dates (or all weekdays). Each price is the latest
observation on or before the date (no look-ahead), carried forward for at most N calendar days
(default 10); a same-day execution price may fill a date without a market price. Missing prices are never
zero: positions that cannot be valued exclude the date from returns, and its flows roll into the next
valued date. Stale prices (> 5 days by default), gaps and >35% jumps are flagged.

**Returns.** Daily TWR rₜ = (Vₜ + Outₜ) / (Vₜ₋₁ + Inₜ) − 1 (inflows at the start of the day, outflows at the
end), chain-linked. Window [s, e] runs from the close of the last valuation date before *s* to the close of
*e*. Annualization (1+R)^(1/years) only for windows ≥ 1 year. MWR = XIRR (Actual/365) with the start value
as initial outflow, bracketed root search + Brent; no or multiple roots are reported. Contributions are
Carino-linked so they sum exactly to the period TWR.

**Risk.** Daily returns (weekly/monthly if prices are sparser), annualized with 252/52/12 periods, sample
standard deviation (n − 1), minimum 20 observations. Sharpe = annualized mean excess return / annualized
std of excess returns; Sortino uses downside deviation vs the risk-free rate; Calmar = annualized return /
|max drawdown|. Historical VaR/CVaR at 95% (requires ≥ 5/(1−confidence) observations). Correlation and
covariance from instrument price returns; diversification ratio and Euler risk contributions use
listwise-complete observations. HHI and effective number of positions from current weights. Undefined
ratios are shown as unavailable, never as 0.

**Risk-free rate.** Annual yields apply to every return in that calendar year; per-period rate
(1 + y)^(1/ppy) − 1. Default *match horizon*: 1Y→1Y, 3Y→3Y, 5Y→5Y (nearest available otherwise) using the
yield of the window's start year; alternatively a fixed maturity per year. Missing years are carried
forward from an earlier year, set unavailable, or set to 0% — always disclosed, never back-filled.

**Multiannual.** One period engine for calendar N-year windows, trailing windows, rolling windows and custom
periods; windows are marked complete, partial (from inception), in progress, or insufficient history.

**Allocation.** Weights vs securities market value; targets linked by ISIN; years without targets carry the
latest earlier year forward (configurable). Tolerance is an absolute band (0.05 = ±5 pp). Buy-only
rebalancing solves the least-squares water-filling problem; whole shares by default, with fixed + bps fees
and a minimum order size.

## Data validation

Findings are classified as error / warning / notice with dataset, category, affected source rows and a
recommendation: invalid dates/numbers, unknown actions, invalid ISINs, inconsistent names, duplicate or
conflicting prices (policy: last row wins by default), missing/stale prices, negative holdings, unbalanced
transfers, percent-notation yields, target weights not summing to 100%, missing risk-free years, and
insufficient history. The **Data Quality** page shows them; the sidebar summarizes them on every page.

## Application structure

```text
app.py                      Streamlit entry point (st.navigation)
.streamlit/config.toml      Light/dark themes, self-hosted Inter font, local-only server
assetalchemy/
  settings.py               Pydantic import/analysis settings
  core/                     Engine (no Streamlit): models, accounting, valuation, performance,
                            riskfree, risk, periods, allocation, rebalancing, engine
  data/                     schemas, parsing, isin, importer, normalization, loader,
                            templates, sample_data (synthetic demo), exports
  ui/                       theme, charts (Plotly), components, tables, formatting, state, nav, sidebar
  pages/                    welcome, overview, performance, positions, allocation, risk,
                            rolling, transactions, data_quality, settings
scripts/benchmark.py        Workload benchmark
tests/                      Pytest suite (engine, import, app)
```

`src/portfolio_analytics`, `tests/unit` and `tests/e2e` are the superseded prototype and are excluded
from the test run.

## Running tests

```bash
python -m pytest       # Full suite, including Streamlit AppTest of every page; coverage gate 75%
```

To run just the app tests without applying the whole-package coverage gate:

```bash
python -m pytest tests/test_app.py -v --no-cov
```

Numerical tests use hand-computed values: average-cost and FIFO P&L, TWR with flows, Excel's documented
XIRR example, annual/rolling/multiannual windows, volatility, Sharpe/Sortino, drawdowns, VaR/CVaR,
correlation, diversification, HHI, drift and rebalancing.

## Performance

```bash
python scripts/benchmark.py --csv     # 20 years × 100 instruments × 50,000 transactions
```

Measured on the development machine (522,000 price rows):

| Stage | Time |
|---|---|
| CSV import + normalization | 9.0 s |
| Normalization + validation (in memory) | 4.6 s |
| Analysis (ledger, valuation, returns) | 4.1 s |
| Summary KPIs / holdings / risk profile | 0.02 s / 0.3 s / 0.8 s |
| 1/3/5-year tables for portfolio + all 100 instruments | 9.7 s |

Pages request multiannual tables only for the selected series, so interactive use stays fast; results are
memoized per analysis and shared across pages.

## Limitations

* Prices and cash flows are EUR only; no FX conversion is applied.
* Without a `Cash_Movements` sheet, portfolio-level returns describe the securities sleeve (or the labeled
  inferred-cash estimate), not exact account-level performance.
* Cash is modeled at portfolio level, not per broker.
* Annual risk-free observations are not a daily yield curve; Sharpe ratios use the stated annual rates.
* The return of new money on a purchase day is measured from execution price to close (start-of-day
  inflow convention); large same-day flows relative to the portfolio slightly shift daily TWR.
* Importing very large Excel workbooks is bounded by openpyxl's read speed (CSV is faster).

## License

© Tim Herpich. All rights reserved. This repository is public only so that the application can run in the
cloud. Any use of the source code and any commercial use of the application require prior written permission.

The bundled Inter font is covered by its own license, see `static/fonts/Inter-LICENSE.txt`.
