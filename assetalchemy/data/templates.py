"""Excel and CSV template generation (single vertical table per sheet, no formulas, no named ranges)."""

from __future__ import annotations

import io
import zipfile

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from assetalchemy.core.models import Dataset
from assetalchemy.data.schemas import CASH, CORE_SPECS, DatasetSpec

INK = "1F2A30"
ACCENT = "0F766E"
MUTED = "5B6770"
SURFACE = "F3F5F4"
LAST_ROW = 1_048_576

_ACTIONS = '"Buy,Sell,Transfer,Transfer In,Transfer Out,Dividend"'
_CASH_TYPES = '"Deposit,Withdrawal,Dividend,Interest,Fee"'


def _write_sheet(wb: Workbook, spec: DatasetSpec, frame: pd.DataFrame | None, demo: bool) -> None:
    ws = wb.create_sheet(spec.sheet_name)
    title = spec.title
    if demo:
        title = "SYNTHETIC DEMONSTRATION DATA — simulated values, not real market prices or yields. " + title
    ws.cell(row=1, column=1, value=title).font = Font(name="Calibri", size=11, bold=True, color=ACCENT)
    ws.row_dimensions[1].height = 22
    ws.row_dimensions[2].height = 30

    thin = Side(style="thin", color="C9D1D3")
    for j, col in enumerate(spec.columns, start=1):
        cell = ws.cell(row=2, column=j, value=col.header)
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=INK)
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = Border(bottom=thin)
        hint = col.description + (" (required)" if col.required else "")
        cell.comment = Comment(hint, "AssetAlchemy")
        ws.column_dimensions[cell.column_letter].width = col.width

    if frame is not None and not frame.empty:
        data = frame.reindex(columns=spec.headers)
        for i, values in enumerate(data.itertuples(index=False, name=None), start=3):
            for j, (col, value) in enumerate(zip(spec.columns, values), start=1):
                if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NaT:
                    continue
                if isinstance(value, pd.Timestamp):
                    value = value.to_pydatetime().date()
                cell = ws.cell(row=i, column=j, value=value)
                if col.number_format:
                    cell.number_format = col.number_format

    for j, col in enumerate(spec.columns, start=1):
        if col.number_format:
            letter = ws.cell(row=2, column=j).column_letter
            ws.column_dimensions[letter].number_format = col.number_format

    ws.freeze_panes = "A3"
    ws.sheet_view.zoomScale = 110

    def validate(letter: str, dv: DataValidation) -> None:
        dv.add(f"{letter}3:{letter}{LAST_ROW}")
        ws.add_data_validation(dv)

    letters = {c.field: ws.cell(row=2, column=j).column_letter for j, c in enumerate(spec.columns, start=1)}
    if spec.dataset == Dataset.TRANSACTIONS:
        validate(letters["action"], DataValidation(type="list", formula1=_ACTIONS, allow_blank=True, showErrorMessage=True, errorTitle="Action", error="Choose Buy, Sell, Transfer, Transfer In, Transfer Out or Dividend."))
        validate(letters["date"], DataValidation(type="date", operator="greaterThan", formula1="1", allow_blank=True))
        for f in ("price", "cash_flow"):
            validate(letters[f], DataValidation(type="decimal", operator="greaterThanOrEqual", formula1="0", allow_blank=True))
    elif spec.dataset == Dataset.PRICES:
        validate(letters["date"], DataValidation(type="date", operator="greaterThan", formula1="1", allow_blank=True))
        validate(letters["price"], DataValidation(type="decimal", operator="greaterThan", formula1="0", allow_blank=True, showErrorMessage=True, error="Prices must be positive. Leave missing prices out instead of entering 0."))
    elif spec.dataset == Dataset.RISK_FREE:
        validate(letters["year"], DataValidation(type="whole", operator="between", formula1="1900", formula2="2200", allow_blank=True))
        for m in ("y1", "y3", "y5", "y10", "y20", "y30"):
            validate(letters[m], DataValidation(type="decimal", operator="between", formula1="-0.5", formula2="0.5", allow_blank=True, showErrorMessage=True, error="Enter yields as decimals: 2.5% = 0.025."))
    elif spec.dataset == Dataset.COMPOSITION:
        validate(letters["year"], DataValidation(type="whole", operator="between", formula1="1900", formula2="2200", allow_blank=True))
        for f in ("target_weight", "tolerance"):
            validate(letters[f], DataValidation(type="decimal", operator="between", formula1="0", formula2="1", allow_blank=True, showErrorMessage=True, error="Enter weights as decimals: 60% = 0.60."))
    elif spec.dataset == Dataset.CASH:
        validate(letters["type"], DataValidation(type="list", formula1=_CASH_TYPES, allow_blank=True))
        validate(letters["date"], DataValidation(type="date", operator="greaterThan", formula1="1", allow_blank=True))


def build_workbook(frames: dict[Dataset, pd.DataFrame] | None = None, *, demo: bool = False, include_cash: bool = False) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)
    specs = list(CORE_SPECS) + ([CASH] if include_cash else [])
    for spec in specs:
        _write_sheet(wb, spec, (frames or {}).get(spec.dataset), demo)
    wb.properties.title = "AssetAlchemy input workbook" + (" (synthetic demo)" if demo else "")
    wb.properties.creator = "AssetAlchemy"
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def blank_template() -> bytes:
    return build_workbook()


def demo_workbook() -> bytes:
    from assetalchemy.data.sample_data import demo_frames

    return build_workbook(demo_frames(), demo=True)


def csv_template(spec: DatasetSpec) -> bytes:
    return (",".join(f'"{h}"' if "," in h else h for h in spec.headers) + "\n").encode("utf-8-sig")


def csv_templates_zip(include_cash: bool = True) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for spec in list(CORE_SPECS) + ([CASH] if include_cash else []):
            zf.writestr(f"{spec.sheet_name}.csv", csv_template(spec))
    return buffer.getvalue()
