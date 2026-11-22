import io

import numpy as np
import pandas as pd
from conftest import ISIN_A, ISIN_B, ISIN_C, build_inputs, categories, px, rf_table, run, targets, tx
from openpyxl import Workbook, load_workbook

from assetalchemy.core.models import PORTFOLIO_ID, Dataset, Severity
from assetalchemy.data.importer import import_file, import_workbook
from assetalchemy.data.loader import load_files, load_workbook as load_wb
from assetalchemy.data.normalization import normalize_inputs
from assetalchemy.data.schemas import CORE_SPECS, LEGACY_BLOCK_FIELDS, TRANSACTIONS
from assetalchemy.data.templates import blank_template, csv_template, csv_templates_zip, demo_workbook
from assetalchemy.settings import ImportSettings, PriceConflictPolicy


def _xlsx(builder) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)
    builder(wb)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_blank_template_has_exact_schemas_and_imports_cleanly():
    data = blank_template()
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Transactions", "Historical_Prices", "Risk_Free_Rates", "Portfolio_Composition"]
    for spec in CORE_SPECS:
        ws = wb[spec.sheet_name]
        assert [c.value for c in ws[2]][: len(spec.headers)] == spec.headers
        assert ws.freeze_panes == "A3"
    assert not wb.defined_names
    inputs = load_wb(data, "blank.xlsx")
    assert inputs.findings.count(Severity.ERROR) == 0 and inputs.transactions.empty


def test_template_headers_match_specification_exactly():
    assert TRANSACTIONS.headers == ["Broker", "Product", "ISIN", "Date", "Exchange", "Action", "Quantity", "Price in €", "Cash Flow in €", "Fee in €"]
    names = {s.sheet_name: s.headers for s in CORE_SPECS}
    assert names["Historical_Prices"] == ["Product", "ISIN", "Date", "Price"]
    assert names["Risk_Free_Rates"] == ["Year", "Country", "1Y-Yield", "3Y-Yield", "5Y-Yield", "10Y-Yield", "20Y-Yield", "30Y-Yield"]
    assert names["Portfolio_Composition"] == ["Year", "Instrument", "ISIN", "Target Weight in Portfolio", "Weight Deviation Tolerance"]


def test_csv_templates():
    assert csv_template(TRANSACTIONS).decode("utf-8-sig").strip().split(",")[0] == "Broker"
    import zipfile

    names = zipfile.ZipFile(io.BytesIO(csv_templates_zip())).namelist()
    assert {"Transactions.csv", "Historical_Prices.csv", "Risk_Free_Rates.csv", "Portfolio_Composition.csv"} <= set(names)


def test_demo_workbook_is_labeled_synthetic_and_imports(demo_inputs):
    wb = load_workbook(io.BytesIO(demo_workbook()))
    assert "SYNTHETIC" in wb["Historical_Prices"]["A1"].value
    assert demo_inputs.is_demo and demo_inputs.findings.count(Severity.ERROR) == 0
    assert len(demo_inputs.instruments) == 5 and demo_inputs.transactions["broker"].nunique() == 3
    assert {"Buy", "Sell", "Transfer", "Dividend"} <= set(demo_inputs.transactions["action"])
    assert demo_inputs.transactions["source_row"].min() == 3


def test_header_first_csv_with_semicolons_and_decimal_commas():
    text = "Product;ISIN;Date;Price\nFund A;IE00B4L5Y983;16.01.2024;85,90\nFund A;IE00B4L5Y983;15.01.2024;85,50\n"
    raw = import_file(text.encode("utf-8"), "prices.csv", ImportSettings())
    inputs = normalize_inputs(raw, ImportSettings())
    assert inputs.prices["price"].tolist() == [85.5, 85.9]
    assert inputs.prices["date"].is_monotonic_increasing


def test_individual_files_are_detected_by_headers():
    t = "Broker,Product,ISIN,Date,Exchange,Action,Quantity,Price in €,Cash Flow in €,Fee in €\nDEGIRO,A,IE00B4L5Y983,2024-01-15,XETRA,Buy,20,85.5,1710,1\n"
    p = "Product,ISIN,Date,Price\nA,IE00B4L5Y983,2024-01-15,85.5\nA,IE00B4L5Y983,2024-01-16,85.9\n"
    inputs = load_files([("t.csv", t.encode(), None), ("p.csv", p.encode(), None)])
    assert len(inputs.transactions) == 1 and len(inputs.prices) == 2
    assert inputs.findings.count(Severity.ERROR) == 0


def test_lookup_key_column_is_optional_and_ignored():
    def build(wb):
        ws = wb.create_sheet("Historical_Prices")
        ws.append(["Historical prices"])
        ws.append(["Product", "ISIN", "Date", "Price", "Lookup Key"])
        ws.append(["A", ISIN_A, "2024-01-15", 85.5, "WRONG-KEY"])
    inputs = load_wb(_xlsx(build), "p.xlsx")
    assert inputs.prices["price"].tolist() == [85.5]
    assert "Helper columns ignored" in categories(inputs.findings)


def test_nonstandard_sheet_name_detected_by_headers():
    def build(wb):
        ws = wb.create_sheet("My Trades")
        ws.append(TRANSACTIONS.headers)
        ws.append(["DKB", "A", ISIN_A, "2024-01-15", "XETRA", "Buy", 1, 10, 10, 0])
    inputs = load_wb(_xlsx(build), "x.xlsx")
    assert len(inputs.transactions) == 1
    assert "Sheet detected by headers" in categories(inputs.findings)


def _legacy_workbook(consolidated: bool) -> bytes:
    def build(wb):
        ws = wb.create_sheet("Transactions")
        title = [None] * 40
        title[0] = "All Transactions"
        title[11], title[21] = "DEGIRO SUISSE", "DKB"
        ws.append(title)
        headers = TRANSACTIONS.headers + [None]
        block = [TRANSACTIONS.column(f).header for f in LEGACY_BLOCK_FIELDS]
        ws.append(headers + block + [None] + block)
        rows = [("DEGIRO SUISSE", "A", ISIN_A, "2024-01-15", "XETRA", "Buy", 10, 85.5, 855, 1), ("DKB", "B", ISIN_B, "2024-01-20", "XETRA", "Buy", 5, 30, 150, 1.5)]
        for i in range(2):
            r = rows[i]
            left = list(r) if consolidated else [None] * 10
            first = list(r[1:]) if i == 0 else [None] * 9
            second = list(r[1:]) if i == 1 else [None] * 9
            ws.append(left + [None] + first + [None] + second)
    return _xlsx(build)


def test_legacy_blocks_are_never_double_counted():
    inputs = load_wb(_legacy_workbook(consolidated=True), "legacy.xlsx")
    assert len(inputs.transactions) == 2
    assert (inputs.transactions["source_block"] == "Consolidated").all()
    assert "Legacy broker blocks ignored" in categories(inputs.findings)


def test_legacy_blocks_used_only_when_consolidated_table_is_empty():
    inputs = load_wb(_legacy_workbook(consolidated=False), "legacy.xlsx")
    assert len(inputs.transactions) == 2
    assert set(inputs.transactions["broker"]) == {"DEGIRO SUISSE", "DKB"}
    disabled = load_wb(_legacy_workbook(consolidated=False), "legacy.xlsx", ImportSettings(import_legacy_broker_blocks=False))
    assert disabled.transactions.empty


def test_unsorted_prices_and_instrument_order_do_not_matter():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 101, "2024-01-17": 102, "2024-01-18": 99}, ISIN_B: {"2024-01-15": 30, "2024-01-16": 30.5, "2024-01-17": 30.2, "2024-01-18": 31}})
    trades = tx(("X", ISIN_A, "2024-01-15", "Buy", 10, 100, 1000, 0), ("Y", ISIN_B, "2024-01-16", "Buy", 20, 30.5, 610, 0))
    a = run(trades, prices)
    b = run(trades.iloc[::-1], prices.sample(frac=1, random_state=3))
    pd.testing.assert_series_equal(a.frame["total_value"], b.frame["total_value"])
    pd.testing.assert_series_equal(a.frame["return"], b.frame["return"])


def test_duplicate_and_conflicting_prices():
    prices = px({ISIN_A: {"2024-01-15": 100, "2024-01-16": 101}})
    prices = pd.concat([prices, prices.iloc[[0]], pd.DataFrame([{"Product": "A", "ISIN": ISIN_A, "Date": "2024-01-16", "Price": 105}])], ignore_index=True)
    last = build_inputs(prices=prices)
    assert {"Duplicate price observation", "Conflicting price observation"} <= categories(last.findings)
    assert last.prices.set_index("date").loc["2024-01-16", "price"] == 105
    first = build_inputs(prices=prices, import_settings=ImportSettings(price_conflict_policy=PriceConflictPolicy.FIRST))
    assert first.prices.set_index("date").loc["2024-01-16", "price"] == 101
    excluded = build_inputs(prices=prices, import_settings=ImportSettings(price_conflict_policy=PriceConflictPolicy.EXCLUDE))
    assert pd.Timestamp("2024-01-16") not in set(excluded.prices["date"])


def test_invalid_prices_are_excluded_with_row_numbers_never_zero():
    prices = pd.DataFrame([
        {"Product": "A", "ISIN": ISIN_A, "Date": "2024-01-15", "Price": 100},
        {"Product": "A", "ISIN": ISIN_A, "Date": "2024-01-16", "Price": 0},
        {"Product": "A", "ISIN": ISIN_A, "Date": "2024-01-17", "Price": None},
        {"Product": "A", "ISIN": ISIN_A, "Date": "not a date", "Price": 99},
    ])
    inputs = build_inputs(prices=prices)
    assert inputs.prices["price"].tolist() == [100]
    rows = sorted(r for f in inputs.findings.items if f.category == "Invalid price observation" for r in f.rows)
    assert rows == [4, 5, 6]


def test_invalid_isin_kept_and_flagged_and_name_fallback():
    bad = "IE00B4L5Y984"
    prices = px({bad: {"2024-01-15": 100}, ISIN_B: {"2024-01-15": 30}})
    trades = tx(("X", bad, "2024-01-15", "Buy", 1, 100, 100, 0))
    trades = pd.concat([trades, pd.DataFrame([{"Broker": "X", "Product": f"Fund {ISIN_B[-4:]}", "ISIN": None, "Date": "2024-01-15", "Action": "Buy", "Quantity": 2, "Price in €": 30, "Cash Flow in €": 60, "Fee in €": 0}])], ignore_index=True)
    inputs = build_inputs(trades, prices)
    assert bad in set(inputs.instruments["instrument_id"])
    assert not inputs.instruments.set_index("instrument_id").at[bad, "isin_valid"]
    assert "Invalid ISIN" in categories(inputs.findings)
    assert ISIN_B in set(inputs.transactions["instrument_id"])
    assert "ISIN inferred from name" in categories(inputs.findings)


def test_risk_free_rates_are_decimals_and_percent_notation_is_rejected():
    rf = rf_table([(2023, "Germany", 0.02585, 0.02585, 0.02563, 0.0256, 0.02557, 0.02452), (2024, "Germany", 2.5, "2.324%", -0.004, None, 0.02, 0.02), (2024, "France", 0.03, 0.03, 0.03, 0.03, 0.03, 0.03)])
    inputs = build_inputs(rf=rf)
    table = inputs.risk_free.set_index(["year", "country", "maturity"])["yield"]
    assert table[(2023, "Germany", 1)] == 0.02585
    assert round(table[(2024, "Germany", 3)], 6) == 0.02324
    assert table[(2024, "Germany", 5)] == -0.004
    assert (2024, "Germany", 1) not in table.index
    assert (2024, "Germany", 10) not in table.index
    assert "Invalid yield" in categories(inputs.findings)
    assert set(inputs.risk_free["country"]) == {"Germany", "France"}


def test_target_weights_validated_per_year():
    comp = targets([(2024, "A", ISIN_A, 0.6, 0.05), (2024, "B", ISIN_B, 0.3, 0.05), (2025, "A", ISIN_A, 0.6, 0.05), (2025, "B", ISIN_B, 0.3, 0.05), (2025, "C", ISIN_C, 0.1, 0.05), (2026, "A", ISIN_A, 60, 0.05)])
    inputs = build_inputs(composition=comp)
    msgs = [f.message for f in inputs.findings.items if f.category == "Target weights do not sum to 100%"]
    assert any("2024" in m and "90.00%" in m for m in msgs)
    assert not any("2025" in m for m in msgs)
    assert 2026 not in set(inputs.targets["year"])


def test_transaction_validation_and_derivation():
    trades = pd.concat([
        tx(("X", ISIN_A, "2024-01-15", "Buy", None, 100, 1000, 1)),  # quantity derived
        tx(("X", ISIN_A, "2024-01-16", "Hold", 1, 100, 100, 0)),  # unknown action
        tx(("X", ISIN_A, "2024-01-17", "Buy", 2, 100, 250, 0)),  # cash flow mismatch
        tx(("X", ISIN_A, "2024-01-18", "Transfer", None, None, None, 0)),  # transfer without quantity
        tx(("X", ISIN_A, "2024-01-19", "Sell", -1, 100, -100, 0)),  # sign conventions
    ], ignore_index=True)
    inputs = build_inputs(trades, px({ISIN_A: {"2024-01-15": 100}}))
    t = inputs.transactions
    assert len(t) == 4 and t.iloc[0]["quantity"] == 10
    cats = categories(inputs.findings)
    assert {"Derived values", "Invalid transaction", "Cash flow inconsistent", "Transfer without quantity", "Sign convention"} <= cats
    invalid = next(f for f in inputs.findings.items if f.category == "Invalid transaction")
    assert invalid.rows == (4,)


def test_appending_dates_and_instruments_needs_no_code_change(demo_inputs):
    from assetalchemy.core.engine import analyze
    from assetalchemy.data.loader import load_frames
    from assetalchemy.data.sample_data import demo_frames
    from assetalchemy.settings import AnalysisSettings

    frames = demo_frames()
    prices = frames[Dataset.PRICES]
    extra_days = pd.bdate_range("2026-11-23", "2026-12-31")
    latest = prices.sort_values("Date").groupby("ISIN").tail(1)
    appended = [pd.DataFrame({"Product": r.Product, "ISIN": r.ISIN, "Date": extra_days, "Price": r.Price * (1 + 0.001 * np.arange(1, len(extra_days) + 1))}) for r in latest.itertuples()]
    new_isin = "US0378331005"
    appended.append(pd.DataFrame({"Product": "New Instrument", "ISIN": new_isin, "Date": extra_days, "Price": 50.0}))
    frames[Dataset.PRICES] = pd.concat([prices, *appended], ignore_index=True)
    frames[Dataset.TRANSACTIONS] = pd.concat([frames[Dataset.TRANSACTIONS], tx(("DKB", new_isin, "2026-12-01", "Buy", 10, 50, 500, 1))], ignore_index=True)
    a = analyze(load_frames(frames), AnalysisSettings())
    assert a.as_of == pd.Timestamp("2026-12-31")
    assert new_isin in a.current_ids
    assert a.periods([PORTFOLIO_ID], horizons=(1,))["label"].eq("2026").any()
