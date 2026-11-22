"""ISIN normalization and ISO 6166 checksum validation."""

from __future__ import annotations

import math
import re

ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def normalize_isin(value: object) -> str | None:
    """Uppercase and strip whitespace only; never rewrites characters."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = re.sub(r"\s+", "", str(value)).upper()
    return text or None


def isin_check_digit(payload: str) -> int:
    """Luhn check digit over the letter-expanded 11-character payload."""
    digits = "".join(str(int(ch, 36)) for ch in payload)
    total = 0
    for position, ch in enumerate(reversed(digits)):
        d = int(ch)
        if position % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (10 - total % 10) % 10


def isin_problem(isin: str | None) -> str | None:
    """Return a human-readable problem description, or None when the ISIN is valid."""
    if not isin:
        return "missing"
    if len(isin) != 12:
        return f"must have 12 characters (has {len(isin)})"
    if not ISIN_PATTERN.match(isin):
        return "must be 2 letters, 9 alphanumerics, and a check digit"
    if isin_check_digit(isin[:11]) != int(isin[11]):
        return f"checksum mismatch (expected check digit {isin_check_digit(isin[:11])})"
    return None


def is_valid_isin(isin: str | None) -> bool:
    return isin_problem(isin) is None


def make_isin(payload: str) -> str:
    """Append the correct check digit to an 11-character payload (used for synthetic data)."""
    payload = payload.upper()
    if len(payload) != 11:
        raise ValueError("ISIN payload must have 11 characters")
    return payload + str(isin_check_digit(payload))
