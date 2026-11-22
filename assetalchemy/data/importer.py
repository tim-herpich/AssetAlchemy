"""Read Excel workbooks and CSV files into raw, schema-mapped tables.

Header rows are located by content (supports a title in row 1 with headers in row 2, or headers in row 1).
Values are kept as raw cell objects here; typing and validation happen in ``normalization``.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.datetime import CALENDAR_MAC_1904

from assetalchemy.core.models import Dataset, FindingLog, Severity
from assetalchemy.data.schemas import (
    ALL_SPECS,
    LEGACY_BLOCK_BROKERS,
    LEGACY_BLOCK_FIELDS,
    PRICES,
    SPEC_BY_DATASET,
    TRANSACTIONS,
    DatasetSpec,
    normalize_header,
)
from assetalchemy.settings import ImportSettings

HEADER_SCAN_ROWS = 15


@dataclass
class RawSheet:
    name: str
    rows: list[tuple]
    epoch_1904: bool = False


@dataclass
class RawTable:
    dataset: Dataset
    source: str
    frame: pd.DataFrame  # spec fields + source_row (1-based spreadsheet row) + source_block
    epoch_1904: bool = False
    missing_columns: list[str] = field(default_factory=list)


@dataclass
class RawImport:
    tables: dict[Dataset, list[RawTable]] = field(default_factory=dict)
    findings: FindingLog = field(default_factory=FindingLog)
    rows_read: dict[Dataset, int] = field(default_factory=dict)

    def add(self, table: RawTable) -> None:
        self.tables.setdefault(table.dataset, []).append(table)
        self.rows_read[table.dataset] = self.rows_read.get(table.dataset, 0) + len(table.frame)

    def sources(self, dataset: Dataset) -> str:
        return "; ".join(t.source for t in self.tables.get(dataset, []))


# --------------------------------------------------------------------------- reading


def read_workbook(data: bytes) -> list[RawSheet]:
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        epoch_1904 = wb.epoch == CALENDAR_MAC_1904
        sheets = []
        for ws in wb.worksheets:
            rows = [tuple(r) for r in ws.iter_rows(values_only=True)]
            sheets.append(RawSheet(ws.title, rows, epoch_1904))
        return sheets
    finally:
        wb.close()


def read_csv(data: bytes, name: str = "file.csv") -> RawSheet:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    sample = text[:20000]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
    rows = [tuple(cell if cell != "" else None for cell in row) for row in csv.reader(io.StringIO(text), delimiter=delimiter)]
    return RawSheet(name, rows)


# --------------------------------------------------------------------------- header location


def _normalized_row(row: tuple) -> list[str]:
    return [normalize_header(v) if isinstance(v, str) else "" for v in row]


def _match_columns(norm: list[str], spec: DatasetSpec, start: int = 0, stop: int | None = None) -> dict[str, int]:
    stop = len(norm) if stop is None else min(stop, len(norm))
    mapping: dict[str, int] = {}
    for col in spec.columns:
        keys = col.keys()
        for j in range(start, stop):
            if norm[j] in keys and j not in mapping.values():
                mapping[col.field] = j
                break
    return mapping


def locate_header(rows: list[tuple], spec: DatasetSpec) -> tuple[int, dict[str, int]] | None:
    best: tuple[int, int, dict[str, int]] | None = None
    required = {c.field for c in spec.columns if c.required}
    for i, row in enumerate(rows[:HEADER_SCAN_ROWS]):
        mapping = _match_columns(_normalized_row(row), spec)
        if not required.issubset(mapping):
            continue
        if spec.dataset in (Dataset.TRANSACTIONS, Dataset.PRICES) and not {"isin", "product"} & set(mapping):
            continue
        score = len(mapping)
        if best is None or score > best[0]:
            best = (score, i, mapping)
    if best is None:
        return None
    return best[1], best[2]


def detect_dataset(rows: list[tuple]) -> Dataset | None:
    """Identify a dataset from its header row (used for files/sheets with non-standard names)."""
    scores = []
    for spec in ALL_SPECS:
        found = locate_header(rows, spec)
        if found:
            _, mapping = found
            distinctive = {
                Dataset.TRANSACTIONS: "action",
                Dataset.RISK_FREE: "country",
                Dataset.COMPOSITION: "target_weight",
                Dataset.CASH: "type",
                Dataset.PRICES: "price",
            }[spec.dataset]
            if distinctive in mapping:
                scores.append((len(mapping), spec.dataset))
    if not scores:
        return None
    # Transactions headers also contain Product/ISIN/Date/Price; the most complete match wins.
    return max(scores, key=lambda s: s[0])[1]


def _extract_block(rows: list[tuple], header_idx: int, mapping: dict[str, int], spec: DatasetSpec) -> pd.DataFrame:
    fields = [c.field for c in spec.columns if c.field in mapping]
    cols = [mapping[f] for f in fields]
    records = []
    row_numbers = []
    for offset, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
        values = [row[c] if c < len(row) else None for c in cols]
        if all(v is None or (isinstance(v, str) and not v.strip()) for v in values):
            continue
        records.append(values)
        row_numbers.append(offset)
    frame = pd.DataFrame(records, columns=fields, dtype=object)
    for col in spec.columns:
        if col.field not in frame:
            frame[col.field] = pd.Series([None] * len(frame), dtype=object)
    frame["source_row"] = row_numbers
    return frame


# --------------------------------------------------------------------------- dataset-specific extraction


def _block_title(rows: list[tuple], header_idx: int, start: int, width: int) -> str | None:
    for r in range(header_idx - 1, -1, -1):
        row = rows[r]
        for c in range(start, min(start + width, len(row))):
            v = row[c]
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def _legacy_block_starts(norm: list[str], exclude: range) -> list[int]:
    keys = [TRANSACTIONS.column(f).keys() for f in LEGACY_BLOCK_FIELDS]
    starts = []
    for j in range(len(norm) - len(keys) + 1):
        if j in exclude:
            continue
        if all(norm[j + k] in keys[k] for k in range(len(keys))):
            starts.append(j)
    return starts


def extract_transactions(sheet: RawSheet, source: str, settings: ImportSettings, result: RawImport) -> None:
    located = locate_header(sheet.rows, TRANSACTIONS)
    if located is None:
        result.findings.add(
            Severity.ERROR, Dataset.TRANSACTIONS, "Missing columns",
            f"{source}: could not find a header row with at least Date, Action and ISIN/Product.",
            recommendation="Use the template headers: " + ", ".join(TRANSACTIONS.headers),
        )
        return
    header_idx, located_mapping = located
    norm = _normalized_row(sheet.rows[header_idx])
    broker_col = next((j for j, v in enumerate(norm) if v in TRANSACTIONS.column("broker").keys()), None)
    # Without a Broker header, a table starting left of column L is the consolidated table (broker unspecified).
    table_start = broker_col if broker_col is not None else min(located_mapping.values())
    has_consolidated = broker_col is not None or table_start < min(LEGACY_BLOCK_BROKERS)

    consolidated = None
    span = range(0)
    if has_consolidated:
        span = range(table_start, table_start + len(TRANSACTIONS.columns))
        mapping = _match_columns(norm, TRANSACTIONS, table_start, table_start + len(TRANSACTIONS.columns) + 2)
        consolidated = _extract_block(sheet.rows, header_idx, mapping, TRANSACTIONS)
        consolidated["source_block"] = "Consolidated"
        missing = [c.header for c in TRANSACTIONS.columns if c.field not in mapping]
        if missing:
            result.findings.add(
                Severity.WARNING, Dataset.TRANSACTIONS, "Missing columns",
                f"{source}: optional columns not found: {', '.join(missing)}.",
            )

    legacy_frames = []
    for start in _legacy_block_starts(norm, span):
        mapping = {f: start + k for k, f in enumerate(LEGACY_BLOCK_FIELDS)}
        block = _extract_block(sheet.rows, header_idx, mapping, TRANSACTIONS)
        if block.empty:
            continue
        broker = _block_title(sheet.rows, header_idx, start, len(LEGACY_BLOCK_FIELDS)) or LEGACY_BLOCK_BROKERS.get(
            start, f"Legacy block {get_column_letter(start + 1)}"
        )
        block["broker"] = broker
        block["source_block"] = f"Legacy {get_column_letter(start + 1)}:{get_column_letter(start + 9)} ({broker})"
        legacy_frames.append(block)

    legacy_rows = sum(len(f) for f in legacy_frames)
    if consolidated is not None and not consolidated.empty:
        result.add(RawTable(Dataset.TRANSACTIONS, source, consolidated, sheet.epoch_1904))
        if legacy_rows:
            result.findings.add(
                Severity.INFO, Dataset.TRANSACTIONS, "Legacy broker blocks ignored",
                f"{source}: {legacy_rows} rows in legacy broker-specific blocks were detected and NOT imported because the "
                "consolidated A:J table is authoritative (prevents double counting).",
            )
            _compare_legacy(consolidated, legacy_frames, source, result)
    elif legacy_rows and settings.import_legacy_broker_blocks:
        for frame in legacy_frames:
            result.add(RawTable(Dataset.TRANSACTIONS, source, frame, sheet.epoch_1904))
        result.findings.add(
            Severity.INFO, Dataset.TRANSACTIONS, "Legacy broker blocks imported",
            f"{source}: consolidated table is empty; imported {legacy_rows} rows from {len(legacy_frames)} legacy broker blocks.",
        )
    elif legacy_rows:
        result.findings.add(
            Severity.WARNING, Dataset.TRANSACTIONS, "Legacy broker blocks ignored",
            f"{source}: {legacy_rows} legacy broker-block rows found but legacy import is disabled and the consolidated table is empty.",
            recommendation="Enable legacy block import or move records into the consolidated A:J table.",
        )
    elif consolidated is not None:
        result.add(RawTable(Dataset.TRANSACTIONS, source, consolidated, sheet.epoch_1904))


def _compare_legacy(consolidated: pd.DataFrame, legacy: list[pd.DataFrame], source: str, result: RawImport) -> None:
    def keys(frame: pd.DataFrame) -> pd.Series:
        return frame["isin"].astype(str).str.upper().str.strip() + "|" + frame["date"].astype(str).str[:10] + "|" + frame["action"].astype(str).str.lower()

    known = set(keys(consolidated))
    missing_rows: list[int] = []
    for frame in legacy:
        k = keys(frame)
        missing_rows.extend(frame.loc[~k.isin(known), "source_row"].tolist())
    if missing_rows:
        result.findings.add(
            Severity.WARNING, Dataset.TRANSACTIONS, "Legacy rows without consolidated match",
            f"{source}: {len(missing_rows)} legacy broker-block rows have no consolidated row with the same ISIN, date and action.",
            rows=missing_rows,
            recommendation="Check whether these trades are missing from the consolidated table.",
        )


def extract_generic(sheet: RawSheet, spec: DatasetSpec, source: str, result: RawImport) -> None:
    located = locate_header(sheet.rows, spec)
    if located is None:
        result.findings.add(
            Severity.ERROR, spec.dataset, "Missing columns",
            f"{source}: could not find the required headers ({', '.join(c.header for c in spec.columns if c.required)}).",
            recommendation="Use the template headers: " + ", ".join(spec.headers),
        )
        return
    header_idx, mapping = located
    norm = _normalized_row(sheet.rows[header_idx])

    if spec is PRICES:
        frames = _extract_price_blocks(sheet, header_idx, norm, source, result)
    else:
        frames = [_extract_block(sheet.rows, header_idx, mapping, spec)]
    for frame in frames:
        frame["source_block"] = "Table"
        result.add(RawTable(spec.dataset, source, frame, sheet.epoch_1904, [c.header for c in spec.columns if c.field not in mapping]))

    ignored = [h for h in spec.ignored_headers if normalize_header(h) in norm]
    if ignored:
        result.findings.add(
            Severity.INFO, spec.dataset, "Helper columns ignored",
            f"{source}: helper column(s) {', '.join(ignored)} found and ignored; AssetAlchemy builds its own ISIN/date index.",
        )
    missing_optional = [c.header for c in spec.columns if c.field not in mapping and not c.required]
    if missing_optional and spec is not PRICES:
        result.findings.add(
            Severity.INFO, spec.dataset, "Missing columns",
            f"{source}: optional columns not found: {', '.join(missing_optional)}.",
        )


def _extract_price_blocks(sheet: RawSheet, header_idx: int, norm: list[str], source: str, result: RawImport) -> list[pd.DataFrame]:
    keys = [PRICES.column(f).keys() for f in ("product", "isin", "date", "price")]
    starts = [j for j in range(len(norm) - 3) if all(norm[j + k] in keys[k] for k in range(4))]
    if len(starts) <= 1:
        mapping = _match_columns(norm, PRICES)
        return [_extract_block(sheet.rows, header_idx, mapping, PRICES)]
    frames = []
    for start in starts:
        mapping = {f: start + k for k, f in enumerate(("product", "isin", "date", "price"))}
        frames.append(_extract_block(sheet.rows, header_idx, mapping, PRICES))
    result.findings.add(
        Severity.INFO, Dataset.PRICES, "Sideways price blocks stacked",
        f"{source}: {len(starts)} side-by-side Product/ISIN/Date/Price blocks were detected and stacked into one table.",
    )
    return frames


def _extract(sheet: RawSheet, dataset: Dataset, source: str, settings: ImportSettings, result: RawImport) -> None:
    if dataset == Dataset.TRANSACTIONS:
        extract_transactions(sheet, source, settings, result)
    else:
        extract_generic(sheet, SPEC_BY_DATASET[dataset], source, result)


# --------------------------------------------------------------------------- public API


def import_workbook(data: bytes, filename: str, settings: ImportSettings, result: RawImport | None = None) -> RawImport:
    result = result or RawImport()
    try:
        sheets = read_workbook(data)
    except Exception as exc:  # corrupt or non-xlsx upload
        result.findings.add(Severity.ERROR, Dataset.ANALYSIS, "Unreadable workbook", f"{filename}: {exc}")
        return result
    claimed: set[Dataset] = set()
    unmatched: list[RawSheet] = []
    for sheet in sheets:
        key = normalize_header(sheet.name)
        spec = next((s for s in ALL_SPECS if key in s.sheet_keys()), None)
        if spec and spec.dataset not in claimed:
            claimed.add(spec.dataset)
            _extract(sheet, spec.dataset, f"{filename} › {sheet.name}", settings, result)
        else:
            unmatched.append(sheet)
    for sheet in unmatched:
        detected = detect_dataset(sheet.rows)
        if detected and detected not in claimed:
            claimed.add(detected)
            result.findings.add(
                Severity.INFO, detected, "Sheet detected by headers",
                f"{filename}: sheet '{sheet.name}' recognized as {detected} by its column headers.",
            )
            _extract(sheet, detected, f"{filename} › {sheet.name}", settings, result)
    for spec in ALL_SPECS:
        if spec.dataset not in claimed and not spec.optional_dataset:
            result.findings.add(
                Severity.ERROR if spec.dataset in (Dataset.TRANSACTIONS, Dataset.PRICES) else Severity.WARNING,
                spec.dataset, "Missing dataset",
                f"{filename}: no '{spec.sheet_name}' worksheet found.",
                recommendation=f"Add a worksheet named '{spec.sheet_name}' (see the template).",
            )
    return result


def import_file(
    data: bytes, filename: str, settings: ImportSettings, dataset: Dataset | None = None, result: RawImport | None = None
) -> RawImport:
    """Import one CSV or single-dataset Excel file; dataset is detected from headers when not given."""
    result = result or RawImport()
    lower = filename.lower()
    try:
        sheets = read_workbook(data) if lower.endswith((".xlsx", ".xlsm")) else [read_csv(data, filename)]
    except Exception as exc:
        result.findings.add(Severity.ERROR, Dataset.ANALYSIS, "Unreadable file", f"{filename}: {exc}")
        return result
    if lower.endswith((".xlsx", ".xlsm")) and dataset is None and len(sheets) > 1:
        return import_workbook(data, filename, settings, result)
    sheet = sheets[0]
    target = dataset or detect_dataset(sheet.rows)
    if target is None:
        result.findings.add(
            Severity.ERROR, Dataset.ANALYSIS, "Unrecognized file",
            f"{filename}: column headers do not match any AssetAlchemy dataset.",
            recommendation="Download the CSV templates and keep their header row.",
        )
        return result
    _extract(sheet, target, filename, settings, result)
    return result
