import pandas as pd
import pytest

from assetalchemy.data.isin import is_valid_isin, isin_check_digit, isin_problem, make_isin, normalize_isin
from assetalchemy.data.parsing import excel_serial_to_datetime, parse_dates, parse_numbers, parse_years
from assetalchemy.settings import SlashDateOrder


@pytest.mark.parametrize("isin", ["IE00B4L5Y983", "IE00BKM4GZ66", "IE00BF4RFH31", "US0378331005", "DE0005140008"])
def test_valid_isins(isin):
    assert is_valid_isin(isin)


@pytest.mark.parametrize("isin, fragment", [("IE00B4L5Y984", "checksum"), ("IE00B4L5Y98", "12 characters"), ("1E00B4L5Y983", "2 letters")])
def test_invalid_isins_are_explained(isin, fragment):
    assert fragment in isin_problem(isin)


def test_isin_normalization_never_rewrites_characters():
    assert normalize_isin("  ie00 b4l5 y983 ") == "IE00B4L5Y983"
    assert normalize_isin("IE00B4L5Y984") == "IE00B4L5Y984"
    assert normalize_isin(None) is None and normalize_isin(float("nan")) is None


def test_make_isin_round_trip():
    assert make_isin("US037833100") == "US0378331005"
    assert isin_check_digit("IE00B4L5Y98") == 3


def test_excel_serials_respect_workbook_epoch():
    s1900, _ = excel_serial_to_datetime(pd.Series([45306, 59, 61]))
    assert list(s1900.dt.strftime("%Y-%m-%d")) == ["2024-01-15", "1900-02-28", "1900-03-01"]
    s1904, _ = excel_serial_to_datetime(pd.Series([43844]), epoch_1904=True)
    assert s1904.iloc[0] == pd.Timestamp("2024-01-15")
    _, invalid = excel_serial_to_datetime(pd.Series([60]))
    assert invalid.iloc[0]  # 1900-02-29 does not exist


def test_iso_dotted_native_and_serial_dates():
    from datetime import date, datetime

    values = pd.Series(["2025-01-31", "2025-01-31 14:30:00", "31.01.2025", datetime(2025, 1, 31, 9), date(2025, 1, 31), 45688, None, "  "])
    result = parse_dates(values)
    assert (result.dates.dropna() == pd.Timestamp("2025-01-31")).all()
    assert result.dates.isna().sum() == 2 and result.errors.isna().all()


def test_dotted_dates_can_be_disabled():
    result = parse_dates(pd.Series(["31.01.2025"]), dotted_day_first=False)
    assert pd.isna(result.dates.iloc[0]) and "disabled" in result.errors.iloc[0]


def test_ambiguous_slash_dates_are_flagged_not_guessed():
    result = parse_dates(pd.Series(["03/04/2025", "05/05/2025"]))
    assert pd.isna(result.dates.iloc[0]) and "Ambiguous" in result.errors.iloc[0]
    assert result.dates.iloc[1] == pd.Timestamp("2025-05-05")
    assert parse_dates(pd.Series(["03/04/2025"]), slash_order=SlashDateOrder.DMY).dates.iloc[0] == pd.Timestamp("2025-04-03")
    assert parse_dates(pd.Series(["03/04/2025"]), slash_order=SlashDateOrder.MDY).dates.iloc[0] == pd.Timestamp("2025-03-04")


def test_slash_convention_inferred_from_unambiguous_rows():
    result = parse_dates(pd.Series(["31/01/2025", "03/04/2025"]))
    assert list(result.dates) == [pd.Timestamp("2025-01-31"), pd.Timestamp("2025-04-03")]
    assert any("DD/MM/YYYY" in n for n in result.notes)
    mixed = parse_dates(pd.Series(["31/01/2025", "01/31/2025"]))
    assert mixed.dates.isna().all() and mixed.errors.str.contains("mix").all()


def test_invalid_dates_are_reported():
    result = parse_dates(pd.Series(["2025-02-30", "hello", True]))
    assert result.dates.isna().all()
    assert list(result.errors) == ["Invalid calendar date", "Unrecognized date format (use YYYY-MM-DD)", "Unsupported cell type for a date"]


def test_number_parsing_decimal_conventions():
    values, invalid = parse_numbers(pd.Series(["1.234,56", "1,234.56", "€ 1.710,00", "(12.5)", 3, None]))
    assert list(values.round(2).fillna(-999)) == [1234.56, 1234.56, 1710.0, -12.5, 3.0, -999]
    assert not invalid.any()
    european, _ = parse_numbers(pd.Series(["85,50", "12,3"]))
    assert list(european) == [85.5, 12.3]
    mixed, _ = parse_numbers(pd.Series(["1,234", "2.5"]))
    assert list(mixed) == [1234.0, 2.5]


def test_percent_strings_only_where_allowed():
    allowed, inv = parse_numbers(pd.Series(["2.5%", "0.025"]), allow_percent=True)
    assert allowed.round(6).tolist() == [0.025, 0.025] and not inv.any()
    _, inv2 = parse_numbers(pd.Series(["2.5%"]))
    assert inv2.iloc[0]
    _, bad = parse_numbers(pd.Series(["abc"]))
    assert bad.iloc[0]


def test_year_parsing():
    years, bad = parse_years(pd.Series([2024, "2025", 2024.5, 1800, None]))
    assert years.iloc[0] == 2024 and years.iloc[1] == 2025
    assert list(bad) == [False, False, True, True, False]
