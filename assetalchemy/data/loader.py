"""Single entry point for turning uploads, in-memory tables, or the demo into ``PortfolioInputs``."""

from __future__ import annotations

import pandas as pd

from assetalchemy.core.models import Dataset, PortfolioInputs, Severity
from assetalchemy.data.importer import RawImport, RawTable, import_file, import_workbook
from assetalchemy.data.normalization import normalize_inputs
from assetalchemy.data.schemas import SPEC_BY_DATASET, normalize_header
from assetalchemy.settings import ImportSettings


def load_workbook(data: bytes, filename: str, settings: ImportSettings | None = None, label: str | None = None) -> PortfolioInputs:
    settings = settings or ImportSettings()
    raw = import_workbook(data, filename, settings)
    return normalize_inputs(raw, settings, label or filename)


def load_files(files: list[tuple[str, bytes, Dataset | None]], settings: ImportSettings | None = None, label: str = "Uploaded files") -> PortfolioInputs:
    settings = settings or ImportSettings()
    raw = RawImport()
    for name, data, dataset in files:
        import_file(data, name, settings, dataset, raw)
    for ds in (Dataset.TRANSACTIONS, Dataset.PRICES):
        if ds not in raw.tables:
            raw.findings.add(Severity.ERROR, ds, "Missing dataset", f"No {ds} file was provided.", recommendation=f"Upload a {ds} CSV or Excel file.")
    return normalize_inputs(raw, settings, label)


def frames_to_raw(frames: dict[Dataset, pd.DataFrame], source: str = "memory") -> RawImport:
    """Build a RawImport from DataFrames whose columns use the template headers (rows start at sheet row 3)."""
    raw = RawImport()
    for dataset, frame in frames.items():
        spec = SPEC_BY_DATASET[dataset]
        lookup = {}
        for col in spec.columns:
            for c in frame.columns:
                if normalize_header(c) in col.keys():
                    lookup[col.field] = c
                    break
        data = pd.DataFrame({col.field: frame[lookup[col.field]].astype(object) if col.field in lookup else pd.Series([None] * len(frame), dtype=object) for col in spec.columns})
        data = data.where(pd.notna(data), None)
        data["source_row"] = range(3, len(frame) + 3)
        data["source_block"] = "Consolidated" if dataset == Dataset.TRANSACTIONS else "Table"
        raw.add(RawTable(dataset, f"{source} › {spec.sheet_name}", data.reset_index(drop=True)))
    return raw


def load_frames(frames: dict[Dataset, pd.DataFrame], settings: ImportSettings | None = None, label: str = "In-memory portfolio", is_demo: bool = False) -> PortfolioInputs:
    settings = settings or ImportSettings()
    return normalize_inputs(frames_to_raw(frames, label), settings, label, is_demo)


def load_demo(settings: ImportSettings | None = None) -> PortfolioInputs:
    """The demo goes through the same Excel import path as user files."""
    from assetalchemy.data.sample_data import DEMO_LABEL
    from assetalchemy.data.templates import demo_workbook

    settings = settings or ImportSettings()
    raw = import_workbook(demo_workbook(), "AssetAlchemy_demo.xlsx", settings)
    return normalize_inputs(raw, settings, DEMO_LABEL, is_demo=True)
