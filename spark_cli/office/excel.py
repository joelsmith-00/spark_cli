"""Local Excel (.xlsx / .csv) read, create, formulas, formatting, cleaning, charts, and conversion.

IMPORTANT: Existing workbooks are always loaded with openpyxl default ``data_only=False``
when editing/saving so all formulas (e.g. ``=SUM(A2:A10)``) are preserved verbatim.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import openpyxl
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path


def _is_formula(val: Any) -> bool:
    return isinstance(val, str) and val.startswith("=")


def _apply_sheet_formatting(ws: Any, *, has_header: bool = True) -> None:
    """Apply clean header styling, column widths, freeze header, and basic number formats."""
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=11)

    max_row = ws.max_row or 0
    max_col = ws.max_column or 0
    if max_row == 0 or max_col == 0:
        return

    if has_header:
        ws.freeze_panes = "A2"
        for c in range(1, max_col + 1):
            cell = ws.cell(row=1, column=c)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for c in range(1, max_col + 1):
        max_len = 8
        for r in range(1, max_row + 1):
            cell = ws.cell(row=r, column=c)
            if r > 1 or not has_header:
                if not cell.font or not cell.font.bold:
                    cell.font = body_font
                if isinstance(cell.value, float):
                    cell.number_format = "#,##0.00"
                elif isinstance(cell.value, int) and not isinstance(cell.value, bool):
                    cell.number_format = "#,##0"
            disp = str(cell.value or "")
            if _is_formula(disp):
                disp = "123456.78"
            max_len = max(max_len, min(42, len(disp) + 3))
        ws.column_dimensions[get_column_letter(c)].width = max_len


def read_workbook(path: str | Path, *, max_rows: int = 200) -> dict[str, Any]:
    """Read sheet names, rows, and formula count from an .xlsx workbook."""
    safe_in = resolve_office_input(path, action="excel_read")
    wb = openpyxl.load_workbook(str(safe_in), data_only=False)
    try:
        sheets_out: dict[str, Any] = {}
        formula_count = 0
        for name in wb.sheetnames:
            ws = wb[name]
            rows: list[list[Any]] = []
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx >= max_rows:
                    break
                for v in row:
                    if _is_formula(v):
                        formula_count += 1
                rows.append(list(row))
            sheets_out[name] = {
                "rows": rows,
                "max_row": ws.max_row,
                "max_column": ws.max_column,
            }
        log_audit_event("office", f"excel_read({safe_in})", "SAFE", "allowed", f"sheets={len(sheets_out)}")
        return {
            "path": str(safe_in),
            "sheetnames": list(wb.sheetnames),
            "formula_count": formula_count,
            "sheets": sheets_out,
        }
    finally:
        wb.close()


def _coerce_cell(val: Any) -> Any:
    """Convert CSV string cells to int/float when clean, keeping formulas and text intact."""
    if not isinstance(val, str):
        return val
    stripped = val.strip()
    if not stripped or stripped.startswith("="):
        return stripped
    if stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit()):
        try:
            return int(stripped)
        except ValueError:
            return stripped
    try:
        if "." in stripped:
            return float(stripped)
    except ValueError:
        pass
    return stripped


def from_rows(
    rows: Sequence[Sequence[Any]],
    *,
    out: str | Path,
    sheet_name: str = "Sheet1",
    format_header: bool = True,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a formatted .xlsx workbook from rows (list of lists/tuples)."""
    out_path = check_path(out, mode="write")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Destination '{out_path}' already exists.")
    if dry_run:
        return {
            "dry_run": True,
            "action": "excel_from_rows",
            "output": str(out_path),
            "rows": len(rows),
            "sheet": sheet_name,
        }

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name[:31] or "Sheet1"
    for row in rows:
        ws.append([_coerce_cell(v) for v in row])
    _apply_sheet_formatting(ws, has_header=format_header and len(rows) > 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_path))
    wb.close()
    log_audit_event("office", f"excel_from_rows({out_path})", "CAUTION", "allowed", f"rows={len(rows)}")
    return {
        "dry_run": False,
        "output": str(out_path),
        "rows": len(rows),
        "sheet": ws.title,
    }


def csv_to_xlsx(
    csv_path: str | Path,
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a CSV (or JSON list) file into a formatted .xlsx workbook."""
    safe_in = resolve_office_input(csv_path, action="excel_from_csv")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="",
        new_ext=".xlsx",
        overwrite=overwrite,
        action="excel_from_csv",
    )

    rows: list[list[Any]] = []
    if safe_in.suffix.lower() == ".json":
        loaded = json.loads(safe_in.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded:
            if isinstance(loaded[0], dict):
                headers = list(loaded[0].keys())
                rows.append(headers)
                for item in loaded:
                    rows.append([item.get(h) for h in headers])
            elif isinstance(loaded[0], list):
                rows = [list(r) for r in loaded]
    else:
        with open(safe_in, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for r in reader:
                rows.append(list(r))

    if dry_run:
        return {
            "dry_run": True,
            "action": "excel_from_csv",
            "input": str(safe_in),
            "output": str(out_path),
            "rows": len(rows),
        }

    res = from_rows(rows, out=out_path, format_header=True, dry_run=False, overwrite=overwrite)
    res["input"] = str(safe_in)
    return res


def xlsx_to_csv(
    xlsx_path: str | Path,
    *,
    sheet: Optional[str] = None,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export an .xlsx sheet to a new .csv file."""
    safe_in = resolve_office_input(xlsx_path, action="excel_to_csv")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="",
        new_ext=".csv",
        overwrite=overwrite,
        action="excel_to_csv",
    )
    wb = openpyxl.load_workbook(str(safe_in), data_only=False)
    try:
        ws = wb[sheet] if (sheet and sheet in wb.sheetnames) else wb.active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    if dry_run:
        return {
            "dry_run": True,
            "action": "excel_to_csv",
            "input": str(safe_in),
            "output": str(out_path),
            "rows": len(rows),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for r in rows:
            writer.writerow(["" if v is None else v for v in r])
    log_audit_event("office", f"excel_to_csv({safe_in} -> {out_path})", "CAUTION", "allowed", f"rows={len(rows)}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "rows": len(rows),
    }


def add_formulas(
    path: str | Path,
    *,
    formulas: Optional[dict[str, str]] = None,
    sheet: Optional[str] = None,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Add explicit cell formulas (or auto SUM/AVERAGE/COUNT rows) into a NEW .xlsx copy, preserving existing formulas."""
    safe_in = resolve_office_input(path, action="excel_add_formulas")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-formulas",
        overwrite=overwrite,
        action="excel_add_formulas",
    )
    wb = openpyxl.load_workbook(str(safe_in), data_only=False)
    try:
        ws = wb[sheet] if (sheet and sheet in wb.sheetnames) else wb.active
        added: dict[str, str] = {}
        if formulas:
            for coord, expr in formulas.items():
                expr_clean = expr if str(expr).startswith("=") else f"={expr}"
                ws[coord] = expr_clean
                added[coord] = expr_clean
        else:
            max_r = ws.max_row or 0
            max_c = ws.max_column or 0
            if max_r >= 2:
                numeric_cols: list[int] = []
                for c in range(1, max_c + 1):
                    vals = [ws.cell(row=r, column=c).value for r in range(2, max_r + 1)]
                    if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                        numeric_cols.append(c)
                if numeric_cols:
                    sum_row = max_r + 1
                    avg_row = max_r + 2
                    cnt_row = max_r + 3
                    ws.cell(row=sum_row, column=1, value="SUM").font = Font(bold=True)
                    ws.cell(row=avg_row, column=1, value="AVERAGE").font = Font(bold=True)
                    ws.cell(row=cnt_row, column=1, value="COUNT").font = Font(bold=True)
                    for c in numeric_cols:
                        col_let = get_column_letter(c)
                        rng = f"{col_let}2:{col_let}{max_r}"
                        ws.cell(row=sum_row, column=c, value=f"=SUM({rng})")
                        ws.cell(row=avg_row, column=c, value=f"=AVERAGE({rng})")
                        ws.cell(row=cnt_row, column=c, value=f"=COUNT({rng})")
                        added[f"{col_let}{sum_row}"] = f"=SUM({rng})"
                        added[f"{col_let}{avg_row}"] = f"=AVERAGE({rng})"
                        added[f"{col_let}{cnt_row}"] = f"=COUNT({rng})"

        if dry_run:
            return {
                "dry_run": True,
                "action": "excel_add_formulas",
                "input": str(safe_in),
                "output": str(out_path),
                "formulas": added,
            }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(str(out_path))
        log_audit_event("office", f"excel_add_formulas({safe_in} -> {out_path})", "CAUTION", "allowed", f"added={len(added)}")
        return {
            "dry_run": False,
            "input": str(safe_in),
            "output": str(out_path),
            "formulas": added,
        }
    finally:
        wb.close()


def summarize_workbook(
    path: str | Path,
    *,
    out: Optional[str | Path] = None,
    write_formulas: bool = True,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Summarize sheets, numeric column stats, and optionally write a NEW workbook with SUM/AVERAGE/COUNT rows."""
    safe_in = resolve_office_input(path, action="excel_summarize")
    wb = openpyxl.load_workbook(str(safe_in), data_only=False)
    try:
        sheet_summaries: list[dict[str, Any]] = []
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows = list(ws.iter_rows(values_only=True))
            headers = [str(h or f"Col{i+1}") for i, h in enumerate(rows[0])] if rows else []
            numeric_stats: list[dict[str, Any]] = []
            for c_idx, hdr in enumerate(headers):
                nums = [
                    float(r[c_idx])
                    for r in rows[1:]
                    if c_idx < len(r)
                    and isinstance(r[c_idx], (int, float))
                    and not isinstance(r[c_idx], bool)
                ]
                if nums:
                    numeric_stats.append(
                        {
                            "column": hdr,
                            "count": len(nums),
                            "sum": round(sum(nums), 4),
                            "average": round(sum(nums) / len(nums), 4),
                            "min": min(nums),
                            "max": max(nums),
                        }
                    )
            sheet_summaries.append(
                {
                    "sheet": sname,
                    "rows": len(rows),
                    "columns": len(headers),
                    "numeric_columns": numeric_stats,
                }
            )
    finally:
        wb.close()

    out_info: dict[str, Any] = {}
    if write_formulas:
        out_target = out if out is not None else resolve_office_output(
            safe_in,
            None,
            default_suffix="-summarized",
            overwrite=overwrite,
            action="excel_summarize",
        )
        out_info = add_formulas(safe_in, out=out_target, dry_run=dry_run, overwrite=overwrite)

    return {
        "dry_run": dry_run,
        "input": str(safe_in),
        "output": out_info.get("output"),
        "sheets": sheet_summaries,
        "formulas": out_info.get("formulas", {}),
    }


def clean_workbook(
    path: str | Path,
    *,
    trim_spaces: bool = True,
    drop_empty_rows: bool = True,
    dedupe: bool = True,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Clean spreadsheet rows (trim whitespace, drop empty rows, dedupe) while preserving formulas."""
    safe_in = resolve_office_input(path, action="excel_clean")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-cleaned",
        overwrite=overwrite,
        action="excel_clean",
    )

    wb = openpyxl.load_workbook(str(safe_in), data_only=False)
    try:
        rows_before = 0
        rows_after = 0
        empty_dropped = 0
        dupes_dropped = 0

        for sname in wb.sheetnames:
            ws = wb[sname]
            orig_rows = [list(r) for r in ws.iter_rows(values_only=True)]
            rows_before += len(orig_rows)
            if not orig_rows:
                continue

            cleaned_rows: list[list[Any]] = []
            seen_keys: set[tuple[Any, ...]] = set()
            for r_idx, row in enumerate(orig_rows):
                new_row: list[Any] = []
                for val in row:
                    if isinstance(val, str) and not _is_formula(val) and trim_spaces:
                        # Collapse internal repeated spaces too
                        val = " ".join(val.strip().split()) if val.strip() else ""
                    new_row.append(val)

                is_empty = all(v is None or (isinstance(v, str) and v.strip() == "") for v in new_row)
                if drop_empty_rows and is_empty:
                    empty_dropped += 1
                    continue

                if dedupe and r_idx > 0:
                    key = tuple(str(v).strip() if v is not None else "" for v in new_row)
                    if key in seen_keys:
                        dupes_dropped += 1
                        continue
                    seen_keys.add(key)

                cleaned_rows.append(new_row)

            rows_after += len(cleaned_rows)
            if not dry_run:
                ws.delete_rows(1, ws.max_row or 1)
                for row in cleaned_rows:
                    ws.append(row)
                _apply_sheet_formatting(ws, has_header=len(cleaned_rows) > 0)

        if dry_run:
            return {
                "dry_run": True,
                "action": "excel_clean",
                "input": str(safe_in),
                "output": str(out_path),
                "rows_before": rows_before,
                "rows_after": rows_after,
                "empty_dropped": empty_dropped,
                "dupes_dropped": dupes_dropped,
            }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(str(out_path))
        log_audit_event(
            "office",
            f"excel_clean({safe_in} -> {out_path})",
            "CAUTION",
            "allowed",
            f"dropped={empty_dropped + dupes_dropped}",
        )
        return {
            "dry_run": False,
            "input": str(safe_in),
            "output": str(out_path),
            "rows_before": rows_before,
            "rows_after": rows_after,
            "empty_dropped": empty_dropped,
            "dupes_dropped": dupes_dropped,
        }
    finally:
        wb.close()


def add_chart(
    path: str | Path,
    *,
    sheet: Optional[str] = None,
    chart_type: str = "bar",
    title: str = "Summary Chart",
    min_col: int = 1,
    max_col: int = 2,
    min_row: int = 1,
    max_row: Optional[int] = None,
    anchor: str = "E2",
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Add a bar or line chart to a workbook copy while preserving formulas."""
    safe_in = resolve_office_input(path, action="excel_add_chart")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-chart",
        overwrite=overwrite,
        action="excel_add_chart",
    )
    wb = openpyxl.load_workbook(str(safe_in), data_only=False)
    try:
        ws = wb[sheet] if (sheet and sheet in wb.sheetnames) else wb.active
        end_row = max_row or (ws.max_row or 1)
        if dry_run:
            return {
                "dry_run": True,
                "action": "excel_add_chart",
                "input": str(safe_in),
                "output": str(out_path),
                "chart_type": chart_type,
                "anchor": anchor,
            }

        chart = LineChart() if chart_type.strip().lower() == "line" else BarChart()
        chart.title = title
        data_ref = Reference(ws, min_col=max(min_col + 1, max_col), max_col=max_col, min_row=min_row, max_row=end_row)
        if max_col > min_col + 1:
            data_ref = Reference(ws, min_col=min_col + 1, max_col=max_col, min_row=min_row, max_row=end_row)
        cats_ref = Reference(ws, min_col=min_col, min_row=min_row + 1, max_row=end_row)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        ws.add_chart(chart, anchor)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(str(out_path))
        log_audit_event("office", f"excel_add_chart({safe_in} -> {out_path})", "CAUTION", "allowed", chart_type)
        return {
            "dry_run": False,
            "input": str(safe_in),
            "output": str(out_path),
            "chart_type": chart_type,
            "anchor": anchor,
        }
    finally:
        wb.close()
