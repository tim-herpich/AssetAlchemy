"""Consistent display formatting for financial values. Unavailable values render as an em dash."""

from __future__ import annotations

import math

import pandas as pd

NA = "—"
MINUS = "−"


def _missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x)) or (isinstance(x, float) and math.isinf(x))
    except (TypeError, ValueError):
        return False


def eur(x, decimals: int = 0, sign: bool = False, compact: bool = False) -> str:
    if _missing(x):
        return NA
    x = float(x)
    if compact and abs(x) >= 1_000_000:
        body = f"{abs(x) / 1_000_000:,.2f}M"
    elif compact and abs(x) >= 10_000:
        body = f"{abs(x) / 1_000:,.1f}k"
    else:
        body = f"{abs(x):,.{decimals}f}"
    prefix = (MINUS if x < 0 else ("+" if sign and x > 0 else ""))
    return f"{prefix}€{body}"


def pct(x, decimals: int = 2, sign: bool = False) -> str:
    if _missing(x):
        return NA
    x = float(x) * 100
    prefix = MINUS if x < 0 else ("+" if sign and x > 0 else "")
    return f"{prefix}{abs(x):.{decimals}f}%"


def pp(x, decimals: int = 1) -> str:
    """Percentage points (for weight deviations)."""
    if _missing(x):
        return NA
    v = float(x) * 100
    prefix = MINUS if v < 0 else ("+" if v > 0 else "")
    return f"{prefix}{abs(v):.{decimals}f} pp"


def ratio(x, decimals: int = 2) -> str:
    if _missing(x):
        return NA
    v = float(x)
    return f"{MINUS if v < 0 else ''}{abs(v):.{decimals}f}"


def num(x, decimals: int = 2) -> str:
    if _missing(x):
        return NA
    v = float(x)
    return f"{MINUS if v < 0 else ''}{abs(v):,.{decimals}f}"


def qty(x) -> str:
    if _missing(x):
        return NA
    v = float(x)
    text = f"{abs(v):,.6f}".rstrip("0").rstrip(".")
    return f"{MINUS if v < 0 else ''}{text}"


def date(x, fmt: str = "%d %b %Y") -> str:
    if _missing(x):
        return NA
    return pd.Timestamp(x).strftime(fmt)


def arrow(x) -> str:
    if _missing(x) or float(x) == 0:
        return ""
    return "▲" if float(x) > 0 else "▼"


def signed_class(x) -> str:
    if _missing(x):
        return ""
    return "aa-gain" if float(x) > 0 else ("aa-loss" if float(x) < 0 else "")


def days(n) -> str:
    if _missing(n):
        return NA
    n = int(n)
    if n >= 365:
        return f"{n / 365.25:.1f} y"
    return f"{n} d"
