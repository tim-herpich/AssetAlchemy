"""Vectorized, explicit parsing of dates, numbers, and text from spreadsheet cells."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from assetalchemy.settings import SlashDateOrder

_KIND_BLANK, _KIND_DATETIME, _KIND_NUMBER, _KIND_TEXT, _KIND_OTHER = 0, 1, 2, 3, 9

_ISO = r"^\d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"
_YMD_SLASH = r"^\d{4}/\d{1,2}/\d{1,2}$"
_DOTTED = r"^\d{1,2}\.\d{1,2}\.\d{4}(?: \d{1,2}:\d{2}(?::\d{2})?)?$"
_SLASH = r"^\d{1,2}/\d{1,2}/\d{4}$"
_SERIAL_TEXT = r"^\d{4,6}(?:\.\d+)?$"
_EXCEL_MAX_SERIAL = 2958465


def _kind(value: object) -> int:
    if value is None:
        return _KIND_BLANK
    if isinstance(value, str):
        return _KIND_TEXT if value.strip() else _KIND_BLANK
    if isinstance(value, bool):
        return _KIND_OTHER
    if isinstance(value, (datetime, date, np.datetime64)):
        return _KIND_BLANK if pd.isna(value) else _KIND_DATETIME
    if isinstance(value, (int, float, np.integer, np.floating)):
        return (
            _KIND_BLANK
            if isinstance(value, (float, np.floating)) and math.isnan(value)
            else _KIND_NUMBER
        )
    return _KIND_OTHER


_TYPE_KIND = {
    int: _KIND_NUMBER,
    float: _KIND_NUMBER,
    np.int64: _KIND_NUMBER,
    np.float64: _KIND_NUMBER,
    np.int32: _KIND_NUMBER,
    datetime: _KIND_DATETIME,
    date: _KIND_DATETIME,
    pd.Timestamp: _KIND_DATETIME,
}


def classify(values: pd.Series) -> pd.Series:
    obj = values.astype(object)
    types = obj.map(type)
    kinds = types.map(_TYPE_KIND)
    is_str = types == str
    if is_str.any():
        stripped = obj[is_str].astype(str).str.strip()
        kinds[is_str] = np.where(stripped.str.len() > 0, _KIND_TEXT, _KIND_BLANK)
    kinds[obj.isna()] = _KIND_BLANK
    rest = kinds.isna()
    if rest.any():
        kinds[rest] = obj[rest].map(_kind)
    return kinds.astype("int8")


def blank_mask(values: pd.Series) -> pd.Series:
    return classify(values) == _KIND_BLANK


@dataclass
class DateParseResult:
    dates: pd.Series
    errors: pd.Series  # reason per row; None when parsed or blank
    notes: list[str] = field(default_factory=list)


def excel_serial_to_datetime(
    serial: pd.Series, epoch_1904: bool = False
) -> tuple[pd.Series, pd.Series]:
    """Convert Excel serial day numbers using the workbook's date system."""
    s = pd.to_numeric(serial, errors="coerce").astype(float)
    whole = np.floor(s)
    invalid = s.isna() | (whole < 1) | (whole > _EXCEL_MAX_SERIAL)
    if epoch_1904:
        base = pd.Timestamp("1904-01-01")
        days = whole
    else:
        invalid |= whole == 60  # 1900-02-29 does not exist (Lotus 1-2-3 leap-year bug)
        base = pd.Timestamp("1899-12-30")
        days = whole.where(whole > 60, whole + 1)
    out = base + pd.to_timedelta(days.where(~invalid), unit="D")
    return out.where(~invalid), invalid


def parse_dates(
    values: pd.Series,
    *,
    epoch_1904: bool = False,
    dotted_day_first: bool = True,
    slash_order: SlashDateOrder = SlashDateOrder.AUTO,
    allow_text_serials: bool = True,
) -> DateParseResult:
    index = values.index
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = (
            pd.to_datetime(values).dt.tz_localize(None)
            if getattr(values.dt, "tz", None)
            else pd.to_datetime(values)
        )
        return DateParseResult(
            dates.dt.normalize(), pd.Series(None, index=index, dtype=object)
        )

    obj = values.astype(object)
    kinds = classify(obj)
    out = pd.Series(pd.NaT, index=index, dtype="datetime64[ns]")
    errors = pd.Series(None, index=index, dtype=object)
    notes: list[str] = []

    m = kinds == _KIND_DATETIME
    if m.any():
        out[m] = pd.to_datetime(
            obj[m].map(
                lambda v: (
                    pd.Timestamp(v).tz_localize(None)
                    if getattr(v, "tzinfo", None)
                    else pd.Timestamp(v)
                )
            )
        )

    m = kinds == _KIND_NUMBER
    if m.any():
        converted, invalid = excel_serial_to_datetime(obj[m], epoch_1904)
        out[m] = converted
        errors[m & invalid.reindex(index, fill_value=False)] = (
            "Excel serial date out of range"
        )

    errors[kinds == _KIND_OTHER] = "Unsupported cell type for a date"

    m = kinds == _KIND_TEXT
    if m.any():
        text = obj[m].astype(str).str.strip()
        handled = pd.Series(False, index=text.index)

        iso = text.str.match(_ISO)
        if iso.any():
            out[iso[iso].index] = pd.to_datetime(
                text[iso].str.split(r"[ T]", n=1, regex=True).str[0],
                format="%Y-%m-%d",
                errors="coerce",
            )
            handled |= iso

        ymd = text.str.match(_YMD_SLASH)
        if ymd.any():
            out[ymd[ymd].index] = pd.to_datetime(
                text[ymd], format="%Y/%m/%d", errors="coerce"
            )
            handled |= ymd

        dotted = text.str.match(_DOTTED)
        if dotted.any():
            idx = dotted[dotted].index
            if dotted_day_first:
                out[idx] = pd.to_datetime(
                    text[dotted].str.split(" ", n=1).str[0],
                    format="%d.%m.%Y",
                    errors="coerce",
                )
            else:
                errors[idx] = (
                    "Dotted day-first dates (31.01.2025) are disabled in import settings"
                )
            handled |= dotted

        slash = text.str.match(_SLASH)
        if slash.any():
            parts = text[slash].str.split("/", expand=True).astype(int)
            first, second = parts[0], parts[1]
            order = slash_order
            if order == SlashDateOrder.AUTO:
                dmy_evidence, mdy_evidence = bool((first > 12).any()), bool(
                    (second > 12).any()
                )
                if dmy_evidence and not mdy_evidence:
                    order = SlashDateOrder.DMY
                    notes.append(
                        "Slash dates interpreted as DD/MM/YYYY (inferred: some day values exceed 12)."
                    )
                elif mdy_evidence and not dmy_evidence:
                    order = SlashDateOrder.MDY
                    notes.append(
                        "Slash dates interpreted as MM/DD/YYYY (inferred: some day values exceed 12)."
                    )
                elif dmy_evidence and mdy_evidence:
                    errors[slash[slash].index] = (
                        "Slash dates mix DD/MM and MM/DD conventions"
                    )
            if order in (SlashDateOrder.DMY, SlashDateOrder.MDY):
                fmt = "%d/%m/%Y" if order == SlashDateOrder.DMY else "%m/%d/%Y"
                out[slash[slash].index] = pd.to_datetime(
                    text[slash], format=fmt, errors="coerce"
                )
            elif not errors[slash[slash].index].notna().any():
                same = first == second
                out[same[same].index] = pd.to_datetime(
                    text[slash][same], format="%d/%m/%Y", errors="coerce"
                )
                ambiguous = same[~same].index
                errors[ambiguous] = (
                    "Ambiguous date (DD/MM vs MM/DD); choose a slash-date convention in import settings"
                )
            handled |= slash

        if allow_text_serials:
            serial = ~handled & text.str.match(_SERIAL_TEXT)
            if serial.any():
                converted, invalid = excel_serial_to_datetime(
                    text[serial].astype(float), epoch_1904
                )
                out[serial[serial].index] = converted
                errors[serial[serial].index[invalid.values]] = (
                    "Excel serial date out of range"
                )
                notes.append("Numeric text interpreted as Excel serial dates.")
                handled |= serial

        unknown = text.index[~handled]
        errors[unknown] = "Unrecognized date format (use YYYY-MM-DD)"
        failed = text.index[
            handled.values
            & out[text.index].isna().values
            & errors[text.index].isna().values
        ]
        errors[failed] = "Invalid calendar date"

    return DateParseResult(out.dt.normalize(), errors, notes)


_CURRENCY = "(?i)(€|eur|\\s|\u00a0|')"
_THOUSANDS_DOT = r"^-?\d{1,3}(?:\.\d{3})+$"
_THOUSANDS_COMMA = r"^-?\d{1,3}(?:,\d{3})+$"


def parse_numbers(
    values: pd.Series, *, decimal: str = "auto", allow_percent: bool = False
) -> tuple[pd.Series, pd.Series]:
    """Return (float values, invalid mask). Blanks become NaN and are not invalid."""
    index = values.index
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return values.astype(float), pd.Series(False, index=index)

    obj = values.astype(object)
    kinds = classify(obj)
    out = pd.Series(np.nan, index=index, dtype=float)
    invalid = kinds == _KIND_OTHER

    m = kinds == _KIND_NUMBER
    if m.any():
        out[m] = obj[m].astype(float)

    m = kinds == _KIND_TEXT
    if m.any():
        raw = obj[m].astype(str).str.strip()
        percent = raw.str.endswith("%")
        text = raw.str.rstrip("%").str.replace(_CURRENCY, "", regex=True)
        text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True).str.replace(
            "−", "-", regex=False
        )
        has_dot, has_comma = text.str.contains(".", regex=False), text.str.contains(
            ",", regex=False
        )
        if decimal == "auto":
            dot_evidence = bool(
                (has_dot & ~has_comma & ~text.str.match(_THOUSANDS_DOT)).any()
            )
            comma_evidence = bool(
                (has_comma & ~has_dot & ~text.str.match(_THOUSANDS_COMMA)).any()
            )
            col_decimal = "," if comma_evidence and not dot_evidence else "."
        else:
            col_decimal = decimal

        both = has_dot & has_comma
        last_comma = text.str.rfind(",") > text.str.rfind(".")
        cleaned = text.copy()
        comma_decimal_rows = (both & last_comma) | (
            ~both & has_comma & (col_decimal == ",")
        )
        dot_decimal_rows = (both & ~last_comma) | (
            ~both & has_dot & (col_decimal == ".")
        )
        cleaned[comma_decimal_rows] = (
            text[comma_decimal_rows]
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False)
        )
        cleaned[dot_decimal_rows] = text[dot_decimal_rows].str.replace(
            ",", "", regex=False
        )
        comma_thousands = ~both & has_comma & (col_decimal == ".")
        ok_thousands = text[comma_thousands].str.match(_THOUSANDS_COMMA)
        cleaned[comma_thousands] = text[comma_thousands].str.replace(
            ",", "", regex=False
        )
        dot_thousands = ~both & has_dot & (col_decimal == ",")
        ok_dot_thousands = text[dot_thousands].str.match(_THOUSANDS_DOT)
        cleaned[dot_thousands] = text[dot_thousands].str.replace(".", "", regex=False)

        parsed = pd.to_numeric(cleaned, errors="coerce")
        bad = parsed.isna() & cleaned.str.len().gt(0)
        bad[comma_thousands[comma_thousands].index[~ok_thousands.values]] = True
        bad[dot_thousands[dot_thousands].index[~ok_dot_thousands.values]] = True
        if allow_percent:
            parsed[percent] = parsed[percent] / 100.0
        else:
            bad |= percent
        out[m] = parsed.where(~bad)
        invalid[m] = bad.values

    infinite = np.isinf(out)
    out[infinite] = np.nan
    return out, invalid | infinite


def parse_text(values: pd.Series) -> pd.Series:
    def clean(v: object) -> str | None:
        if v is None:
            return None
        if isinstance(v, float):
            if math.isnan(v):
                return None
            return str(int(v)) if v.is_integer() else str(v)
        if isinstance(v, (datetime, date)):
            return v.strftime("%Y-%m-%d")
        text = str(v).strip()
        return text or None

    return values.astype(object).map(clean)


def parse_years(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    numbers, invalid = parse_numbers(values, decimal=".")
    not_integer = numbers.notna() & ((numbers % 1) != 0)
    out_of_range = numbers.notna() & ((numbers < 1900) | (numbers > 2200))
    bad = invalid | not_integer | out_of_range
    return numbers.where(~bad).astype("Int64"), bad
