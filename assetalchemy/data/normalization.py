"""Typed normalization and validation of raw tables into ``PortfolioInputs``.

Instrument identity policy (ISIN-first):
1. A non-blank ISIN (uppercased, whitespace removed) is the identifier — even if its checksum fails
   (flagged, never rewritten).
2. A row without ISIN is matched by case/whitespace-insensitive product name to an instrument whose name maps
   to exactly one ISIN anywhere in the inputs.
3. Otherwise a name-based identifier ``NAME:<product>`` is created and flagged.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from assetalchemy.core.models import (
    CASH_COLUMNS,
    IMPORT_SUMMARY_COLUMNS,
    INSTRUMENT_COLUMNS,
    PRICE_COLUMNS,
    RISK_FREE_COLUMNS,
    TARGET_COLUMNS,
    TRANSACTION_COLUMNS,
    Dataset,
    FindingLog,
    PortfolioInputs,
    Severity,
    empty_frame,
)
from assetalchemy.data.importer import RawImport
from assetalchemy.data.isin import isin_problem, normalize_isin
from assetalchemy.data.parsing import (
    parse_dates,
    parse_numbers,
    parse_text,
    parse_years,
)
from assetalchemy.data.schemas import (
    CASH_TYPES,
    SPEC_BY_DATASET,
    TRANSACTION_ACTIONS,
    normalize_header,
)
from assetalchemy.settings import (
    RISK_FREE_MATURITIES,
    ImportSettings,
    PriceConflictPolicy,
)


def _concat(raw: RawImport, dataset: Dataset) -> list:
    return raw.tables.get(dataset, [])


def _report(
    log: FindingLog,
    severity,
    dataset,
    category,
    reasons: pd.Series,
    rows: pd.Series,
    prefix: str,
    recommendation=None,
) -> None:
    """Group per-row problem reasons into one finding per distinct reason."""
    reasons = reasons.dropna()
    for reason, idx in reasons.groupby(reasons).groups.items():
        affected = rows.loc[idx]
        log.add(
            severity,
            dataset,
            category,
            f"{prefix}: {reason} ({len(affected)} rows).",
            rows=affected.tolist(),
            recommendation=recommendation,
        )


def _parse_common_dates(
    frame: pd.DataFrame,
    epoch_1904: bool,
    settings: ImportSettings,
    dataset: Dataset,
    log: FindingLog,
    source: str,
):
    result = parse_dates(
        frame["date"],
        epoch_1904=epoch_1904,
        dotted_day_first=settings.dotted_day_first,
        slash_order=settings.slash_date_order,
    )
    for note in result.notes:
        log.add(Severity.INFO, dataset, "Date convention", f"{source}: {note}")
    return result


# --------------------------------------------------------------------------- transactions


def _typed_transactions(
    raw: RawImport, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    frames = []
    for table in _concat(raw, Dataset.TRANSACTIONS):
        f = table.frame
        if f.empty:
            continue
        out = pd.DataFrame(index=f.index)
        out["source_row"] = f["source_row"].astype(int)
        out["source_block"] = f["source_block"].astype(str)
        out["source"] = table.source
        for col in ("broker", "product", "exchange"):
            out[col] = parse_text(f[col])
        out["isin"] = f["isin"].map(normalize_isin)
        out["raw_action"] = parse_text(f["action"])
        dates = _parse_common_dates(
            f, table.epoch_1904, settings, Dataset.TRANSACTIONS, log, table.source
        )
        out["date"] = dates.dates
        out["date_error"] = dates.errors
        out.loc[out["date"].isna() & out["date_error"].isna(), "date_error"] = (
            "Missing date"
        )
        number_errors = pd.Series(None, index=f.index, dtype=object)
        for col, field in (
            ("quantity", "quantity"),
            ("price", "price"),
            ("cash_flow", "cash_flow"),
            ("fee", "fee"),
        ):
            values, invalid = parse_numbers(
                f[field], decimal=settings.decimal_separator
            )
            out[col] = values
            number_errors[invalid & number_errors.isna()] = (
                f"Non-numeric {field.replace('_', ' ')}"
            )
        out["number_error"] = number_errors
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _validate_transactions(tx: pd.DataFrame, log: FindingLog) -> pd.DataFrame:
    D = Dataset.TRANSACTIONS
    if tx.empty:
        return empty_frame(TRANSACTION_COLUMNS)
    tx = tx.copy()
    excluded = pd.Series(None, index=tx.index, dtype=object)

    excluded[tx["date_error"].notna()] = tx["date_error"]
    excluded[tx["number_error"].notna() & excluded.isna()] = tx["number_error"]

    action_key = tx["raw_action"].map(normalize_header)
    mapped = action_key.map(lambda k: TRANSACTION_ACTIONS.get(k))
    tx["action"] = mapped.map(lambda m: m[0] if m else None)
    tx["transfer_direction"] = mapped.map(lambda m: m[1] if m else 0).astype(int)
    excluded[tx["raw_action"].isna() & excluded.isna()] = "Missing action"
    excluded[tx["action"].isna() & tx["raw_action"].notna() & excluded.isna()] = (
        "Unknown action (use Buy, Sell, Transfer, Transfer In, Transfer Out, Dividend)"
    )
    excluded[tx["instrument_id"].isna() & excluded.isna()] = "Missing ISIN and product"

    is_trade = tx["action"].isin(["Buy", "Sell"])
    q, p, cf = tx["quantity"], tx["price"], tx["cash_flow"]

    neg_q = is_trade & (q < 0)
    if neg_q.any():
        log.add(
            Severity.INFO,
            D,
            "Sign convention",
            f"{int(neg_q.sum())} Buy/Sell rows have negative quantities; direction is taken from Action and the absolute quantity is used.",
            rows=tx.loc[neg_q, "source_row"],
        )
    neg_cf = tx["action"].isin(["Buy", "Sell", "Dividend"]) & (cf < 0)
    if neg_cf.any():
        log.add(
            Severity.INFO,
            D,
            "Sign convention",
            f"{int(neg_cf.sum())} rows have negative cash flows; amounts are interpreted by Action (absolute value used).",
            rows=tx.loc[neg_cf, "source_row"],
        )
    q_abs, cf_abs, p_abs = q.abs(), cf.abs(), p.abs()

    derive_q = is_trade & q_abs.isna() & cf_abs.notna() & (p_abs > 0)
    if derive_q.any():
        log.add(
            Severity.INFO,
            D,
            "Derived values",
            f"Quantity derived as Cash Flow ÷ Price for {int(derive_q.sum())} rows.",
            rows=tx.loc[derive_q, "source_row"],
        )
    q_abs = q_abs.where(~derive_q, cf_abs / p_abs)
    derive_cf = is_trade & cf_abs.isna() & q_abs.notna() & p_abs.notna()
    if derive_cf.any():
        log.add(
            Severity.INFO,
            D,
            "Derived values",
            f"Cash Flow derived as Quantity × Price for {int(derive_cf.sum())} rows.",
            rows=tx.loc[derive_cf, "source_row"],
        )
    cf_abs = cf_abs.where(~derive_cf, q_abs * p_abs)
    derive_p = is_trade & p_abs.isna() & cf_abs.notna() & (q_abs > 0)
    p_abs = p_abs.where(~derive_p, cf_abs / q_abs)

    excluded[is_trade & (q_abs.isna() | (q_abs == 0)) & excluded.isna()] = (
        "Buy/Sell without a usable quantity"
    )
    excluded[is_trade & cf_abs.isna() & excluded.isna()] = (
        "Buy/Sell without cash flow or price"
    )

    mismatch = (
        is_trade
        & q_abs.notna()
        & p_abs.notna()
        & cf_abs.notna()
        & ~derive_cf
        & ~derive_q
    )
    tol = np.maximum(0.02, 0.005 * cf_abs)
    mismatch &= (q_abs * p_abs - cf_abs).abs() > tol
    if mismatch.any():
        log.add(
            Severity.WARNING,
            D,
            "Cash flow inconsistent",
            f"{int(mismatch.sum())} trades where Quantity × Price differs from Cash Flow; the recorded Cash Flow is used as the trade value.",
            rows=tx.loc[mismatch, "source_row"],
            recommendation="Check prices/quantities or whether fees were included in Cash Flow.",
        )

    is_div = tx["action"] == "Dividend"
    excluded[is_div & cf_abs.isna() & excluded.isna()] = (
        "Dividend without cash flow amount"
    )

    is_transfer = tx["action"] == "Transfer"
    direction = tx["transfer_direction"].copy()
    signed = is_transfer & (direction == 0) & q.notna() & (q != 0)
    direction[signed] = np.sign(q[signed]).astype(int)
    tx["transfer_direction"] = direction
    no_qty = is_transfer & (q.isna() | (q == 0))
    if no_qty.any():
        log.add(
            Severity.WARNING,
            D,
            "Transfer without quantity",
            f"{int(no_qty.sum())} transfer rows have no quantity. They are preserved and never change portfolio quantity, "
            "but broker-level holdings cannot be reconciled for them.",
            rows=tx.loc[no_qty, "source_row"],
            recommendation="Enter the transferred quantity (+ into / − out of the broker, or use Transfer In/Transfer Out).",
        )
    transfer_cash = is_transfer & (cf_abs > 0)
    if transfer_cash.any():
        log.add(
            Severity.INFO,
            D,
            "Transfer cash flow ignored",
            f"{int(transfer_cash.sum())} transfer rows carry a cash flow; transfers never create portfolio cash flows or P&L, so it is ignored.",
            rows=tx.loc[transfer_cash, "source_row"],
        )

    fee = tx["fee"].fillna(0.0)
    neg_fee = fee < 0
    if neg_fee.any():
        log.add(
            Severity.WARNING,
            D,
            "Negative fee",
            f"{int(neg_fee.sum())} rows have negative fees; they are applied as recorded (rebates).",
            rows=tx.loc[neg_fee, "source_row"],
        )

    tx["quantity"] = np.where(is_trade, q_abs, np.where(is_transfer, q.abs(), np.nan))
    tx["price"] = np.where(is_trade, p_abs, np.nan)
    tx["amount"] = np.where(is_trade | is_div, cf_abs, 0.0)
    tx["fee"] = fee

    _report(
        log,
        Severity.ERROR,
        D,
        "Invalid transaction",
        excluded,
        tx["source_row"],
        "Excluded transaction rows",
        "Correct the rows in the Transactions sheet and re-import.",
    )
    tx = tx[excluded.isna()].copy()

    future = tx["date"] > pd.Timestamp(date.today())
    if future.any():
        log.add(
            Severity.WARNING,
            D,
            "Future-dated transaction",
            f"{int(future.sum())} transactions are dated in the future.",
            rows=tx.loc[future, "source_row"],
        )
    weekend = tx["date"].dt.dayofweek >= 5
    if weekend.any():
        log.add(
            Severity.INFO,
            D,
            "Weekend transaction date",
            f"{int(weekend.sum())} transactions fall on a weekend; they are valued with the latest available prices.",
            rows=tx.loc[weekend, "source_row"],
        )

    key_cols = [
        "broker",
        "instrument_id",
        "date",
        "action",
        "quantity",
        "price",
        "amount",
        "fee",
    ]
    dup = tx.duplicated(subset=key_cols, keep=False)
    if dup.any():
        log.add(
            Severity.WARNING,
            D,
            "Possible duplicate transaction",
            f"{int(dup.sum())} rows are exact duplicates of another row. They are kept (identical same-day trades are possible).",
            rows=tx.loc[dup, "source_row"],
            recommendation="Delete accidental duplicates in the source file.",
        )

    tx["broker"] = tx["broker"].fillna("Unspecified")
    tx = tx.sort_values(["date", "source_row"], kind="stable").reset_index(drop=True)
    tx["txn_id"] = np.arange(1, len(tx) + 1)
    return tx[TRANSACTION_COLUMNS]


# --------------------------------------------------------------------------- prices


def _typed_prices(
    raw: RawImport, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    frames = []
    for order, table in enumerate(_concat(raw, Dataset.PRICES)):
        f = table.frame
        if f.empty:
            continue
        out = pd.DataFrame(index=f.index)
        out["source_row"] = f["source_row"].astype(int)
        out["table_order"] = order
        out["product"] = parse_text(f["product"])
        out["isin"] = f["isin"].map(normalize_isin)
        dates = _parse_common_dates(
            f, table.epoch_1904, settings, Dataset.PRICES, log, table.source
        )
        out["date"] = dates.dates
        out["error"] = dates.errors
        out.loc[out["date"].isna() & out["error"].isna(), "error"] = "Missing date"
        price, invalid = parse_numbers(f["price"], decimal=settings.decimal_separator)
        out["price"] = price
        out.loc[invalid & out["error"].isna(), "error"] = "Non-numeric price"
        out.loc[price.isna() & out["error"].isna(), "error"] = (
            "Missing price (a blank is not treated as zero)"
        )
        out.loc[(price <= 0) & out["error"].isna(), "error"] = "Non-positive price"
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _validate_prices(
    px: pd.DataFrame, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    D = Dataset.PRICES
    if px.empty:
        return empty_frame(PRICE_COLUMNS)
    px = px.copy()
    px.loc[px["instrument_id"].isna() & px["error"].isna(), "error"] = (
        "Missing ISIN and product"
    )
    _report(
        log,
        Severity.ERROR,
        D,
        "Invalid price observation",
        px["error"],
        px["source_row"],
        "Excluded price rows",
        "Fix or remove these rows; missing prices are handled by carry-forward, never by zeros.",
    )
    px = px[px["error"].isna()].copy()
    if px.empty:
        return empty_frame(PRICE_COLUMNS)

    px = px.sort_values(["table_order", "source_row"], kind="stable")
    px["seq"] = np.arange(len(px))
    grp = px.groupby(["instrument_id", "date"], sort=False)["price"]
    counts = grp.transform("size")
    multi = px[counts > 1]
    if not multi.empty:
        spread = multi.groupby(["instrument_id", "date"])["price"].agg(
            lambda s: s.max() - s.min()
        )
        rel = spread / multi.groupby(["instrument_id", "date"])["price"].max()
        conflict_keys = set(rel[rel > 1e-9].index)
        is_conflict = pd.Series(
            [k in conflict_keys for k in zip(multi["instrument_id"], multi["date"])],
            index=multi.index,
        )
        dups = multi[~is_conflict]
        if not dups.empty:
            log.add(
                Severity.INFO,
                D,
                "Duplicate price observation",
                f"{len(dups)} rows repeat an identical ISIN/date/price observation; collapsed to one.",
                rows=dups["source_row"],
            )
        conflicts = multi[is_conflict]
        if not conflicts.empty:
            policy_text = {
                PriceConflictPolicy.LAST: "the last row in file order wins (treated as a correction)",
                PriceConflictPolicy.FIRST: "the first row in file order wins",
                PriceConflictPolicy.MEAN: "the average of the conflicting prices is used",
                PriceConflictPolicy.EXCLUDE: "all conflicting observations for that date are excluded",
            }[settings.price_conflict_policy]
            for iid, sub in conflicts.groupby("instrument_id"):
                log.add(
                    Severity.WARNING,
                    D,
                    "Conflicting price observation",
                    f"{sub[['instrument_id', 'date']].drop_duplicates().shape[0]} dates have different prices for the same instrument; {policy_text}.",
                    rows=sub["source_row"],
                    instrument_id=iid,
                    recommendation="Remove the incorrect observation(s).",
                )
            if settings.price_conflict_policy == PriceConflictPolicy.EXCLUDE:
                px = px.drop(index=conflicts.index)
    policy = settings.price_conflict_policy
    if policy == PriceConflictPolicy.MEAN:
        agg = px.groupby(["instrument_id", "date"], as_index=False).agg(
            price=("price", "mean"), source_row=("source_row", "last")
        )
    else:
        keep = "first" if policy == PriceConflictPolicy.FIRST else "last"
        agg = px.sort_values("seq").drop_duplicates(
            ["instrument_id", "date"], keep=keep
        )
    return agg.sort_values(["instrument_id", "date"]).reset_index(drop=True)[
        PRICE_COLUMNS
    ]


# --------------------------------------------------------------------------- risk-free


def _normalize_risk_free(
    raw: RawImport, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    D = Dataset.RISK_FREE
    frames = []
    for table in _concat(raw, D):
        f = table.frame
        if f.empty:
            continue
        years, bad_year = parse_years(f["year"])
        country = parse_text(f["country"])
        err = pd.Series(None, index=f.index, dtype=object)
        err[bad_year] = "Invalid year"
        err[years.isna() & err.isna()] = "Missing year"
        err[country.isna() & err.isna()] = "Missing country"
        _report(
            log,
            Severity.ERROR,
            D,
            "Invalid risk-free row",
            err,
            f["source_row"],
            "Excluded risk-free rows",
        )
        ok = err.isna()
        for m in RISK_FREE_MATURITIES:
            values, invalid = parse_numbers(
                f[f"y{m}"], decimal=settings.decimal_separator, allow_percent=True
            )
            part = pd.DataFrame(
                {
                    "year": years,
                    "country": country,
                    "maturity": m,
                    "yield": values,
                    "source_row": f["source_row"].astype(int),
                }
            )
            part["error"] = None
            part.loc[invalid, "error"] = f"Non-numeric {m}Y yield"
            part.loc[(values.abs() > 0.5) & part["error"].isna(), "error"] = (
                f"{m}Y yield above 50% — likely percent notation (enter 2.5% as 0.025)"
            )
            part.loc[(values <= -1) & part["error"].isna(), "error"] = (
                f"{m}Y yield ≤ −100%"
            )
            frames.append(part[ok])
    if not frames:
        return empty_frame(RISK_FREE_COLUMNS)
    rf = pd.concat(frames, ignore_index=True)
    _report(
        log,
        Severity.ERROR,
        D,
        "Invalid yield",
        rf["error"],
        rf["source_row"],
        "Excluded yields",
        "Yields must be decimal fractions: 0.02585 = 2.585%.",
    )
    rf = rf[rf["error"].isna() & rf["yield"].notna()].copy()
    if rf.empty:
        return empty_frame(RISK_FREE_COLUMNS)
    canonical = {}
    for c in rf["country"]:
        canonical.setdefault(c.strip().lower(), c.strip())
    rf["country"] = rf["country"].map(lambda c: canonical[c.strip().lower()])
    dup = rf.duplicated(["year", "country", "maturity"], keep=False)
    if dup.any():
        log.add(
            Severity.WARNING,
            D,
            "Duplicate risk-free observation",
            "Several rows define the same country/year/maturity; the last row wins.",
            rows=rf.loc[dup, "source_row"].unique(),
        )
    rf = rf.drop_duplicates(["year", "country", "maturity"], keep="last")
    rf["year"] = rf["year"].astype(int)
    negative = rf["yield"] < 0
    if negative.any():
        log.add(
            Severity.INFO,
            D,
            "Negative yields",
            f"{int(negative.sum())} negative yields imported (valid; used as-is).",
        )
    return rf.sort_values(["country", "maturity", "year"]).reset_index(drop=True)[
        RISK_FREE_COLUMNS
    ]


# --------------------------------------------------------------------------- targets


def _typed_targets(
    raw: RawImport, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    frames = []
    for table in _concat(raw, Dataset.COMPOSITION):
        f = table.frame
        if f.empty:
            continue
        out = pd.DataFrame(index=f.index)
        out["source_row"] = f["source_row"].astype(int)
        out["year"], bad_year = parse_years(f["year"])
        out["product"] = parse_text(f["instrument"])
        out["isin"] = f["isin"].map(normalize_isin)
        out["target_weight"], bad_w = parse_numbers(
            f["target_weight"], decimal=settings.decimal_separator, allow_percent=True
        )
        out["tolerance"], bad_t = parse_numbers(
            f["tolerance"], decimal=settings.decimal_separator, allow_percent=True
        )
        err = pd.Series(None, index=f.index, dtype=object)
        err[bad_year] = "Invalid year"
        err[out["year"].isna() & err.isna()] = "Missing year"
        err[bad_w & err.isna()] = "Non-numeric target weight"
        err[out["target_weight"].isna() & err.isna()] = "Missing target weight"
        err[(out["target_weight"] > 1) & err.isna()] = (
            "Target weight above 100% — enter 60% as 0.60"
        )
        err[(out["target_weight"] < 0) & err.isna()] = "Negative target weight"
        out["error"] = err
        out["tol_error"] = None
        out.loc[bad_t, "tol_error"] = "Non-numeric tolerance"
        out.loc[(out["tolerance"] < 0) | (out["tolerance"] > 1), "tol_error"] = (
            "Tolerance outside 0–100%"
        )
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _validate_targets(
    tg: pd.DataFrame, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    D = Dataset.COMPOSITION
    if tg.empty:
        return empty_frame(TARGET_COLUMNS)
    tg = tg.copy()
    tg.loc[tg["instrument_id"].isna() & tg["error"].isna(), "error"] = (
        "Missing ISIN and instrument"
    )
    _report(
        log,
        Severity.ERROR,
        D,
        "Invalid allocation target",
        tg["error"],
        tg["source_row"],
        "Excluded target rows",
    )
    tg = tg[tg["error"].isna()].copy()
    _report(
        log,
        Severity.ERROR,
        D,
        "Invalid tolerance",
        tg["tol_error"],
        tg["source_row"],
        "Tolerance ignored",
        "Tolerance is an absolute deviation: 0.05 = ±5 percentage points.",
    )
    tg.loc[tg["tol_error"].notna(), "tolerance"] = np.nan
    no_tol = tg["tolerance"].isna()
    if no_tol.any():
        log.add(
            Severity.INFO,
            D,
            "Missing tolerance",
            f"{int(no_tol.sum())} targets have no tolerance; tolerance breaches are not evaluated for them.",
            rows=tg.loc[no_tol, "source_row"],
        )
    dup = tg.duplicated(["year", "instrument_id"], keep=False)
    if dup.any():
        log.add(
            Severity.WARNING,
            D,
            "Duplicate target",
            "The same instrument appears more than once in a target year; the last row wins.",
            rows=tg.loc[dup, "source_row"],
        )
    tg = tg.drop_duplicates(["year", "instrument_id"], keep="last")
    tg["year"] = tg["year"].astype(int)
    sums = tg.groupby("year")["target_weight"].sum()
    for year, total in sums.items():
        if abs(total - 1.0) > settings.weight_sum_tolerance:
            log.add(
                Severity.ERROR,
                D,
                "Target weights do not sum to 100%",
                f"Targets for {year} sum to {total:.2%} (allowed rounding ±{settings.weight_sum_tolerance:.1%}).",
                rows=tg.loc[tg["year"] == year, "source_row"],
                recommendation="Adjust the weights for this year so they total 1.00.",
            )
    tg["instrument"] = tg["product"]
    return tg.sort_values(["year", "instrument_id"]).reset_index(drop=True)[
        TARGET_COLUMNS
    ]


# --------------------------------------------------------------------------- cash movements


def _typed_cash(
    raw: RawImport, settings: ImportSettings, log: FindingLog
) -> pd.DataFrame:
    frames = []
    for table in _concat(raw, Dataset.CASH):
        f = table.frame
        if f.empty:
            continue
        out = pd.DataFrame(index=f.index)
        out["source_row"] = f["source_row"].astype(int)
        dates = _parse_common_dates(
            f, table.epoch_1904, settings, Dataset.CASH, log, table.source
        )
        out["date"] = dates.dates
        out["broker"] = parse_text(f["broker"]).fillna("Unspecified")
        out["type"] = parse_text(f["type"]).map(
            lambda t: CASH_TYPES.get(normalize_header(t)) if t else None
        )
        out["amount"], bad_amt = parse_numbers(
            f["amount"], decimal=settings.decimal_separator
        )
        out["isin"] = f["isin"].map(normalize_isin)
        out["product"] = None
        out["note"] = parse_text(f["note"])
        err = dates.errors.copy()
        err[out["date"].isna() & err.isna()] = "Missing date"
        err[out["type"].isna() & err.isna()] = (
            "Unknown type (use Deposit, Withdrawal, Dividend, Interest, Fee)"
        )
        err[bad_amt & err.isna()] = "Non-numeric amount"
        err[out["amount"].isna() & err.isna()] = "Missing amount"
        out["error"] = err
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _validate_cash(cash: pd.DataFrame, log: FindingLog) -> pd.DataFrame:
    D = Dataset.CASH
    if cash.empty:
        return empty_frame(CASH_COLUMNS)
    _report(
        log,
        Severity.ERROR,
        D,
        "Invalid cash movement",
        cash["error"],
        cash["source_row"],
        "Excluded cash rows",
    )
    cash = cash[cash["error"].isna()].copy()
    neg = cash["amount"] < 0
    if neg.any():
        log.add(
            Severity.INFO,
            D,
            "Sign convention",
            f"{int(neg.sum())} cash rows have negative amounts; direction comes from Type (absolute value used).",
            rows=cash.loc[neg, "source_row"],
        )
    cash["amount"] = cash["amount"].abs()
    return cash.sort_values(["date", "source_row"]).reset_index(drop=True)[CASH_COLUMNS]


# --------------------------------------------------------------------------- instrument resolution


def _name_key(name: object) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    return " ".join(name.lower().split())


def _name_keys(products: pd.Series) -> pd.Series:
    """Vectorized name keys: computed once per distinct product name."""
    uniques = pd.unique(products.dropna())
    return products.map({u: _name_key(u) for u in uniques})


def _resolve_instruments(
    frames: dict[Dataset, pd.DataFrame], log: FindingLog
) -> pd.DataFrame:
    active = {ds: f for ds, f in frames.items() if not f.empty}
    if not active:
        return empty_frame(INSTRUMENT_COLUMNS)
    keys = {ds: _name_keys(f["product"]) for ds, f in active.items()}

    pairs = pd.concat(
        [
            pd.DataFrame({"isin": f["isin"], "name_key": keys[ds]})
            for ds, f in active.items()
        ],
        ignore_index=True,
    ).drop_duplicates()
    with_isin = pairs[pairs["isin"].notna() & pairs["name_key"].notna()]
    name_to_isins = with_isin.groupby("name_key")["isin"].agg(lambda s: sorted(set(s)))
    for key, isins in name_to_isins.items():
        if len(isins) > 1:
            log.add(
                Severity.WARNING,
                Dataset.ANALYSIS,
                "Inconsistent instrument names",
                f"Product name '{key}' is used with {len(isins)} different ISINs ({', '.join(isins)}); ISIN takes precedence.",
            )
    unique_name_map = {k: v[0] for k, v in name_to_isins.items() if len(v) == 1}

    def resolve(isin, name_key):
        isin = isin if isinstance(isin, str) and isin else None
        name_key = name_key if isinstance(name_key, str) and name_key else None
        if isin:
            return isin, "isin"
        if name_key and name_key in unique_name_map:
            return unique_name_map[name_key], "name_match"
        if name_key:
            return f"NAME:{name_key}", "name_only"
        return None, None

    for ds, f in active.items():
        lookup_index = pd.MultiIndex.from_arrays(
            [f["isin"].fillna(""), keys[ds].fillna("")]
        )
        distinct = lookup_index.unique()
        resolved = [resolve(i, k) for i, k in distinct]
        id_map = pd.Series([r[0] for r in resolved], index=distinct, dtype=object)
        src_map = pd.Series([r[1] for r in resolved], index=distinct, dtype=object)
        f["instrument_id"] = id_map.reindex(lookup_index).to_numpy()
        f["id_source"] = src_map.reindex(lookup_index).to_numpy()
        matched = f["id_source"] == "name_match"
        if matched.any():
            log.add(
                Severity.INFO,
                ds,
                "ISIN inferred from name",
                f"{int(matched.sum())} rows without ISIN were matched to an ISIN by product name.",
                rows=f.loc[matched, "source_row"],
            )
        name_only = f["id_source"] == "name_only"
        if name_only.any():
            log.add(
                Severity.WARNING,
                ds,
                "Missing ISIN",
                f"{int(name_only.sum())} rows have no ISIN and no unambiguous name match; a name-based identifier is used.",
                rows=f.loc[name_only, "source_row"],
                recommendation="Add the ISIN so the instrument can be matched reliably across sheets.",
            )

    priority = {
        str(Dataset.PRICES): 0,
        str(Dataset.TRANSACTIONS): 1,
        str(Dataset.COMPOSITION): 2,
        str(Dataset.CASH): 3,
    }
    counts = pd.concat(
        [
            f.groupby(["instrument_id", "product", "id_source"], dropna=False)
            .size()
            .rename("n")
            .reset_index()
            .assign(dataset=str(ds))
            for ds, f in active.items()
        ],
        ignore_index=True,
    ).dropna(subset=["instrument_id"])
    rows = []
    for iid, sub in counts.groupby("instrument_id", sort=True):
        names = sub.dropna(subset=["product"])
        if not names.empty:
            names = names.assign(p=names["dataset"].map(priority)).sort_values(
                ["p", "n"], ascending=[True, False]
            )
            name = names["product"].iloc[0]
            distinct = sorted({n.strip() for n in names["product"]})
            if len({_name_key(n) for n in distinct}) > 1:
                log.add(
                    Severity.INFO,
                    Dataset.ANALYSIS,
                    "Inconsistent instrument names",
                    f"{iid} appears under {len(distinct)} names: {'; '.join(distinct[:5])}. Display name: '{name}'.",
                    instrument_id=iid,
                )
        else:
            name = iid
        isin = iid if not str(iid).startswith("NAME:") else None
        problem = isin_problem(isin) if isin else "missing"
        if isin and problem:
            for ds, f in active.items():
                affected = f.loc[f["instrument_id"] == iid, "source_row"]
                if not affected.empty:
                    log.add(
                        Severity.WARNING,
                        ds,
                        "Invalid ISIN",
                        f"ISIN '{isin}' {problem}. It is kept as-is as the identifier (never rewritten).",
                        rows=affected,
                        instrument_id=iid,
                        recommendation="Correct the ISIN in all sheets.",
                    )
        id_source = sub.groupby("id_source")["n"].sum().idxmax()
        rows.append(
            {
                "instrument_id": iid,
                "isin": isin,
                "name": name,
                "isin_valid": problem is None,
                "id_source": id_source,
            }
        )
    return pd.DataFrame(rows, columns=INSTRUMENT_COLUMNS)


# --------------------------------------------------------------------------- orchestration


def normalize_inputs(
    raw: RawImport,
    settings: ImportSettings,
    source_label: str = "Uploaded portfolio",
    is_demo: bool = False,
) -> PortfolioInputs:
    log = FindingLog(list(raw.findings.items))
    tx = _typed_transactions(raw, settings, log)
    px = _typed_prices(raw, settings, log)
    tg = _typed_targets(raw, settings, log)
    cash = _typed_cash(raw, settings, log)
    instruments = _resolve_instruments(
        {
            Dataset.TRANSACTIONS: tx,
            Dataset.PRICES: px,
            Dataset.COMPOSITION: tg,
            Dataset.CASH: cash,
        },
        log,
    )

    transactions = _validate_transactions(tx, log)
    prices = _validate_prices(px, settings, log)
    risk_free = _normalize_risk_free(raw, settings, log)
    targets = _validate_targets(tg, settings, log)
    cash_movements = _validate_cash(cash, log)

    used = (
        set(transactions["instrument_id"])
        | set(prices["instrument_id"])
        | set(targets["instrument_id"])
        | set(cash_movements["instrument_id"].dropna())
    )
    instruments = instruments[instruments["instrument_id"].isin(used)].reset_index(
        drop=True
    )

    imported = {
        Dataset.TRANSACTIONS: len(transactions),
        Dataset.PRICES: len(prices),
        Dataset.RISK_FREE: (
            int(risk_free[["year", "country"]].drop_duplicates().shape[0])
            if not risk_free.empty
            else 0
        ),
        Dataset.COMPOSITION: len(targets),
        Dataset.CASH: len(cash_movements),
    }
    summary = []
    for ds, spec in SPEC_BY_DATASET.items():
        read = raw.rows_read.get(ds, 0)
        if read == 0 and spec.optional_dataset:
            continue
        summary.append(
            {
                "dataset": str(ds),
                "source": raw.sources(ds) or "—",
                "rows_read": read,
                "rows_imported": imported[ds],
                "rows_excluded": (
                    max(read - imported[ds], 0)
                    if ds != Dataset.PRICES
                    else int(px["error"].notna().sum()) if not px.empty else 0
                ),
            }
        )
    return PortfolioInputs(
        instruments=instruments,
        transactions=transactions,
        prices=prices,
        risk_free=risk_free,
        targets=targets,
        cash_movements=cash_movements,
        findings=log,
        import_summary=pd.DataFrame(summary, columns=IMPORT_SUMMARY_COLUMNS),
        source_label=source_label,
        is_demo=is_demo,
    )
