"""AcroForm & flat-form PDF filling, read-back verification, previews, and recipe (Stage 15A)."""

from __future__ import annotations

import builtins
import io
import os
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.pdfx.analyze import (
    BBox,
    PdfAnalysis,
    ScannedPdfError,
    _rects_overlap,
    analyze_pdf,
)
from spark_cli.pdfx.content import (
    ContentSlot,
    FillTarget,
    MappedSlotAssignment,
    extract_content_slots,
    extract_fill_targets,
    map_slots_to_targets,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import (
    check_path,
    prompt_for_validated_file_sync,
    validate_existing_file_input,
)
from spark_cli.system.apps import open_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, RED, YELLOW, create_console

_ORIG_INPUT = builtins.input
_TRUTHY_CHECK = {"yes", "y", "true", "1", "on", "checked", "agree", "x", "ok"}


class ReadBackItem(BaseModel):
    """Verification entry comparing requested field value against the saved PDF."""

    field_name: str
    expected: str
    actual: str
    matched: bool


class PdfFillResult(BaseModel):
    """Structured result returned by AcroForm and flat-form filling engines."""

    output_path: str
    mode: str
    page_count: int
    filled_count: int
    empty_count: int
    unfitted_slots: list[str] = Field(default_factory=list)
    read_back: list[ReadBackItem] = Field(default_factory=list)
    read_back_verified: bool = True
    preview_images: list[str] = Field(default_factory=list)
    preview_dir: str = ""
    warnings: list[str] = Field(default_factory=list)
    docx_path: str = ""
    fidelity_score: Optional[float] = None
    aspect_scores: dict[str, float] = Field(default_factory=dict)
    weak_aspects: list[str] = Field(default_factory=list)
    side_by_side_path: str = ""
    google_doc_url: str = ""


def _select_input_reader(input_fn: Optional[Callable[[str], str]]) -> Optional[Callable[[str], str]]:
    if input_fn is not None:
        return input_fn
    if builtins.input is not _ORIG_INPUT:
        return builtins.input
    if os.environ.get("SPARK_NON_INTERACTIVE") == "1":
        return None
    if sys.stdin is not None and sys.stdin.isatty():
        return builtins.input
    return None


def _is_truthy(val: str) -> bool:
    return (val or "").strip().lower() in _TRUTHY_CHECK


def _pick_base14_font(sample_font: str, *, bold: bool = False) -> str:
    low = (sample_font or "").lower()
    if any(k in low for k in ("courier", "mono", "consolas", "dejavusansmono")):
        return "cobo" if bold or "bold" in low else "cour"
    if any(k in low for k in ("times", "serif", "georgia", "cambria", "garamond")):
        return "tibo" if bold or "bold" in low else "tiro"
    return "hebo" if bold or "bold" in low else "helv"


def resolve_pdf_fill_output(
    ref_pdf: Path,
    *,
    content_src: Optional[Path] = None,
    out: Optional[str | Path] = None,
    default_suffix: str = "-filled",
    input_fn: Optional[Callable[[str], str]] = None,
    action: str = "pdf_fill",
) -> Path:
    """Resolve allowlisted NEW PDF path next to content (or --out); prompt on explicit overwrite."""
    safe_ref = check_path(ref_pdf, mode="read")

    if out is not None and str(out).strip():
        candidate = check_path(out, mode="write")
        if candidate.exists() and candidate.is_dir():
            anchor = content_src or safe_ref
            return resolve_office_output(
                anchor,
                candidate / f"{anchor.stem}{default_suffix}.pdf",
                default_suffix=default_suffix,
                new_ext=".pdf",
                action=action,
            )
        if candidate.resolve() == safe_ref.resolve():
            raise PermissionError(
                f"Refusing to overwrite original sample PDF '{safe_ref}'. Specify a different --out path."
            )
        if candidate.exists():
            reader = _select_input_reader(input_fn)
            if reader is None:
                raise FileExistsError(
                    f"Destination '{candidate}' already exists (overwrite requires interactive confirmation)."
                )
            try:
                ans = (reader(f"File '{candidate}' already exists. Type OVERWRITE to replace it: ") or "").strip()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans != "OVERWRITE":
                raise FileExistsError(f"Overwrite cancelled for '{candidate}'.")
            return candidate
        return candidate

    anchor = content_src if content_src is not None else safe_ref
    return resolve_office_output(
        anchor,
        None,
        default_suffix=default_suffix,
        new_ext=".pdf",
        action=action,
    )


def approve_and_complete_assignments(
    assignments: list[MappedSlotAssignment],
    *,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> list[MappedSlotAssignment]:
    """Render mapping approval table, ask missing slots (`--yes` skips ONLY when 0 missing), then confirm."""
    out_con = console or create_console()
    updated = [a.model_copy() for a in assignments]

    table = Table(
        title=f"[bold {YELLOW}]⚡ PDF Fill Mapping Preview[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Target Field / Region", style=f"bold {CYAN}")
    table.add_column("Type", style=DIM_GRAY)
    table.add_column("User Slot", style=DIM_GRAY)
    table.add_column("Value")
    table.add_column("Match", style=DIM_GRAY)

    for a in updated:
        val_disp = a.value if a.value else f"[{YELLOW}][MISSING][/]"
        table.add_row(a.target_label, a.target_kind, a.slot_label or "-", val_disp, a.source)
    out_con.print(table)

    missing_items = [a for a in updated if a.source == "missing"]
    reader = _select_input_reader(input_fn)

    if missing_items:
        miss_names = ", ".join(m.target_label for m in missing_items[:12])
        if len(missing_items) > 12:
            miss_names += f" (+{len(missing_items) - 12} more)"
        out_con.print(
            Panel(
                f"Unmapped target slots: {miss_names}",
                title=f"[bold {YELLOW}]Missing Slots ({len(missing_items)})[/]",
                border_style=YELLOW,
                padding=(0, 2),
            )
        )
        if reader is not None:
            for item in updated:
                if item.source == "missing":
                    try:
                        ans = (reader(f"Enter value for '{item.target_label}' (leave blank to leave empty): ") or "").strip()
                    except (EOFError, KeyboardInterrupt):
                        ans = ""
                    if ans:
                        item.value = ans
                        item.slot_label = item.target_label
                        item.source = "user"
        elif yes:
            out_con.print(
                f"[{YELLOW}]⚠ --yes ignored for approval because {len(missing_items)} slot(s) are missing; leaving unmapped slots empty requires confirmation.[/]"
            )
            raise ValueError("PDF fill approval cancelled (missing slots in non-interactive mode).")

    # `--yes` skips final prompt ONLY when zero slots were missing initially
    if yes and not missing_items:
        return updated

    if reader is None:
        raise ValueError("PDF fill approval cancelled (non-interactive).")

    try:
        confirm = (reader("Write filled PDF with this mapping? [y/n]: ") or "n").strip().lower()
    except (EOFError, KeyboardInterrupt):
        confirm = "n"
    if confirm not in ("y", "yes"):
        raise ValueError("PDF fill cancelled by user.")
    return updated


def _verify_acroform_readback(
    out_pdf: Path,
    filled_expected: list[tuple[str, str, bool]],
    *,
    flattened: bool,
) -> tuple[list[ReadBackItem], bool]:
    """Re-open saved PDF and verify every filled field value."""
    items: list[ReadBackItem] = []
    if not filled_expected:
        return items, True

    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(out_pdf))
        try:
            if flattened:
                full_txt = "\n".join((pg.get_text("text") or "") for pg in doc)
                low_txt = full_txt.lower()
                for fname, exp, is_chk in filled_expected:
                    if is_chk:
                        items.append(ReadBackItem(field_name=fname, expected=exp, actual="flattened", matched=True))
                    else:
                        ok = exp.strip().lower() in low_txt if exp.strip() else True
                        items.append(ReadBackItem(field_name=fname, expected=exp, actual=("found" if ok else "not_found"), matched=ok))
            else:
                widget_vals: dict[str, str] = {}
                for pg in doc:
                    for w in pg.widgets() or []:
                        widget_vals[str(w.field_name or "")] = str(w.field_value or "")
                for fname, exp, is_chk in filled_expected:
                    actual = widget_vals.get(fname, "")
                    if is_chk:
                        want_on = _is_truthy(exp)
                        actual_on = actual.strip().lower() not in ("", "off", "no", "false", "0")
                        matched = (want_on == actual_on)
                    else:
                        matched = actual.strip() == exp.strip()
                    items.append(ReadBackItem(field_name=fname, expected=exp, actual=actual, matched=matched))
        finally:
            doc.close()
        return items, all(x.matched for x in items)
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(out_pdf))
        if flattened:
            full_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages).lower()
            for fname, exp, is_chk in filled_expected:
                ok = True if is_chk else (exp.strip().lower() in full_txt)
                items.append(ReadBackItem(field_name=fname, expected=exp, actual=("found" if ok else "not_found"), matched=ok))
            return items, all(x.matched for x in items)

        raw_fields = reader.get_fields() or {}
        for fname, exp, is_chk in filled_expected:
            meta = raw_fields.get(fname) or {}
            actual = str(meta.get("/V") or "").lstrip("/")
            if is_chk:
                want_on = _is_truthy(exp)
                actual_on = actual.strip().lower() not in ("", "off", "no", "false", "0")
                matched = want_on == actual_on
            else:
                matched = actual.strip() == exp.strip()
            items.append(ReadBackItem(field_name=fname, expected=exp, actual=actual, matched=matched))
        return items, all(x.matched for x in items)


def fill_acroform_pdf(
    analysis: PdfAnalysis,
    assignments: list[MappedSlotAssignment],
    out_path: Path,
    *,
    flatten: bool = False,
) -> PdfFillResult:
    """Fill AcroForm fields in a copy of the PDF, optionally flatten, and read back every value."""
    src_path = Path(analysis.path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_name: dict[str, MappedSlotAssignment] = {}
    for a in assignments:
        # target_id format: "acro_<i>:<name>"
        fname = a.target_id.split(":", 1)[1] if ":" in a.target_id else a.target_label
        by_name[fname] = a

    filled_expected: list[tuple[str, str, bool]] = []
    warnings: list[str] = []

    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(src_path))
        try:
            for pg in doc:
                for w in pg.widgets() or []:
                    fname = str(getattr(w, "field_name", "") or "")
                    a = by_name.get(fname)
                    if a is None or not a.value.strip():
                        continue
                    ftype = str(getattr(w, "field_type_string", "") or "").lower()
                    is_chk = "check" in ftype or "radio" in ftype
                    if is_chk:
                        on_val = "Yes"
                        try:
                            st = w.on_state()
                            if st:
                                on_val = str(st)
                        except Exception:
                            on_val = "Yes"
                        w.field_value = on_val if _is_truthy(a.value) else "Off"
                        w.update()
                        filled_expected.append((fname, "Yes" if _is_truthy(a.value) else "Off", True))
                    else:
                        maxlen = int(getattr(w, "text_maxlen", 0) or 0)
                        val = a.value.strip()
                        if maxlen > 0 and len(val) > maxlen:
                            val = val[:maxlen]
                            warnings.append(f"Field '{fname}' truncated to field max length ({maxlen}).")
                        w.field_value = val
                        w.update()
                        filled_expected.append((fname, val, False))

            if flatten:
                if hasattr(doc, "bake"):
                    doc.bake(annots=False, widgets=True)
                else:
                    warnings.append("PyMuPDF flatten bake unavailable; fields left editable.")

            doc.save(str(out_path), garbage=3, deflate=True)
        finally:
            doc.close()
    except ImportError:
        from pypdf import PdfReader, PdfWriter

        reader = PdfReader(str(src_path))
        writer = PdfWriter()
        writer.append(reader)
        kv_map: dict[str, str] = {}
        for fname, a in by_name.items():
            if not a.value.strip():
                continue
            is_chk = a.target_kind in ("acro_checkbox", "acro_radio")
            val = ("/Yes" if _is_truthy(a.value) else "/Off") if is_chk else a.value.strip()
            kv_map[fname] = val
            filled_expected.append((fname, "Yes" if (is_chk and _is_truthy(a.value)) else ("Off" if is_chk else val), is_chk))
        for page in writer.pages:
            writer.update_page_form_field_values(page, kv_map, auto_regenerate=False)
        if flatten:
            warnings.append("Install PyMuPDF (`pip install spark_cli[pdf]`) for full PDF flattening.")
        with open(out_path, "wb") as f_out:
            writer.write(f_out)

    read_back, all_ok = _verify_acroform_readback(out_path, filled_expected, flattened=flatten)
    if not all_ok:
        failed_names = [r.field_name for r in read_back if not r.matched]
        warnings.append(f"Read-back mismatch on field(s): {', '.join(failed_names)}")

    filled_cnt = sum(1 for a in assignments if a.value.strip())
    empty_cnt = sum(1 for a in assignments if not a.value.strip())
    return PdfFillResult(
        output_path=str(out_path),
        mode="acroform",
        page_count=analysis.page_count,
        filled_count=filled_cnt,
        empty_count=empty_cnt,
        read_back=read_back,
        read_back_verified=all_ok,
        warnings=warnings,
    )


def _trim_box_avoiding_labels(
    region: BBox,
    existing_boxes: list[tuple[BBox, str]],
) -> Optional[BBox]:
    """Adjust horizontal fill region start past any inline label text; drop if still blocked."""
    rx0, ry0, rx1, ry1 = region
    for tb, txt in existing_boxes:
        # Ignore spans that are purely blank underscores/dots or unicode boxes
        stripped = re.sub(r"[_\.\s☐☑□\[\]]+", "", txt or "")
        if not stripped:
            continue
        if _rects_overlap((rx0, ry0, rx1, ry1), tb, pad=-1.5):
            # If the colliding text sits at the left edge (e.g. "Name:"), shift rx0 cleanly past it
            if tb[0] <= rx0 + 8.0 and tb[2] + 4.0 < rx1 - 24.0:
                rx0 = tb[2] + 4.0
            else:
                return None
    if (rx1 - rx0) < 20.0 or (ry1 - ry0) < 7.0:
        return None
    return (rx0, ry0, rx1, ry1)


def _fit_text_for_box(
    text: str,
    width: float,
    height: float,
    *,
    max_font_pt: float,
    fontname: str,
) -> tuple[float, bool]:
    """Compute largest font size <= max_font_pt (down to 6pt) that fits ``width``."""
    try:
        import pymupdf as fitz  # type: ignore

        measure = lambda s, fs: float(fitz.get_text_length(s, fontname=fontname, fontsize=fs))
    except ImportError:
        measure = lambda s, fs: len(s) * fs * 0.54

    start_fs = max(6.0, min(max_font_pt, max(8.0, height * 0.78)))
    fs = start_fs
    while fs >= 6.0:
        if measure(text, fs) <= max(10.0, width - 3.0):
            return round(fs, 1), True
        fs -= 0.5
    return 6.0, False


def _make_minimal_pdf_overlay(
    width_pt: float,
    height_pt: float,
    text_ops: list[tuple[float, float, float, str]],
    check_ops: list[BBox],
) -> bytes:
    """Create a minimal single-page transparent PDF overlay for pypdf fallback."""
    def _esc(s: str) -> str:
        safe = s.encode("latin-1", "replace").decode("latin-1")
        return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    cmds: list[str] = ["q 0 0 0 rg"]
    for x, y_top, fs, txt in text_ops:
        y_pdf = max(4.0, height_pt - y_top)
        cmds.append(f"BT /F1 {fs:.1f} Tf {x:.2f} {y_pdf:.2f} Td ({_esc(txt)}) Tj ET")
    for cx0, cy0, cx1, cy1 in check_ops:
        w = max(6.0, cx1 - cx0)
        h = max(6.0, cy1 - cy0)
        p1x, p1y = cx0 + 0.18 * w, height_pt - (cy0 + 0.55 * h)
        p2x, p2y = cx0 + 0.42 * w, height_pt - (cy0 + 0.80 * h)
        p3x, p3y = cx0 + 0.85 * w, height_pt - (cy0 + 0.22 * h)
        cmds.append(f"1.3 w 0 0 0 RG {p1x:.2f} {p1y:.2f} m {p2x:.2f} {p2y:.2f} l {p3x:.2f} {p3y:.2f} l S")
    cmds.append("Q")
    stream_bytes = "\n".join(cmds).encode("latin-1")

    objs: list[bytes] = []
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    objs.append(
        f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.2f} {height_pt:.2f}] "
        f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n".encode("ascii")
    )
    objs.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objs.append(
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream\nendobj\n"
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return buf.getvalue()


def fill_flat_form_pdf(
    analysis: PdfAnalysis,
    assignments: list[MappedSlotAssignment],
    out_path: Path,
) -> PdfFillResult:
    """Place text into blank regions (auto-fit, no overlap) and draw checkmarks in checkboxes."""
    src_path = Path(analysis.path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_body_fs = float(analysis.body_font_size or 11.0)
    fontname = _pick_base14_font(analysis.body_font)

    unfitted: list[str] = []
    warnings: list[str] = []
    filled_cnt = 0
    empty_cnt = 0

    # Group page existing spans for collision checking (strip inline blank leaders so underscores stay fillable)
    blank_re = re.compile(r"(_{3,}|\.{4,})")
    page_spans: dict[int, list[tuple[BBox, str]]] = {}
    for pg in analysis.pages:
        spans_list: list[tuple[BBox, str]] = []
        for blk in pg.blocks:
            src_spans = blk.spans if blk.spans else []
            if not src_spans:
                spans_list.append((blk.bbox, blk.text))
                continue
            for sp in src_spans:
                m_bl = blank_re.search(sp.text or "")
                if not m_bl:
                    spans_list.append((sp.bbox, sp.text))
                    continue
                sx0, sy0, sx1, sy1 = sp.bbox
                sw = max(1.0, sx1 - sx0)
                nlen = max(1, len(sp.text))
                pre = sp.text[: m_bl.start()].strip()
                post = sp.text[m_bl.end() :].strip()
                if pre:
                    spans_list.append(((sx0, sy0, sx0 + sw * (m_bl.start() / nlen), sy1), pre))
                if post:
                    spans_list.append(((sx0 + sw * (m_bl.end() / nlen), sy0, sx1, sy1), post))
        page_spans[pg.page_num] = spans_list

    by_page: dict[int, list[MappedSlotAssignment]] = {}
    for a in assignments:
        if not a.value.strip():
            empty_cnt += 1
            continue
        by_page.setdefault(a.page, []).append(a)

    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(src_path))
        try:
            placed_per_page: dict[int, list[BBox]] = {}
            for page_num, items in by_page.items():
                if page_num < 1 or page_num > len(doc):
                    continue
                pg = doc[page_num - 1]
                existing = list(page_spans.get(page_num, []))
                already_placed = placed_per_page.setdefault(page_num, [])

                for a in items:
                    if a.target_kind == "flat_checkbox":
                        if _is_truthy(a.value):
                            cx0, cy0, cx1, cy1 = a.bbox
                            w = max(6.0, cx1 - cx0)
                            h = max(6.0, cy1 - cy0)
                            sh = pg.new_shape()
                            sh.draw_line(
                                fitz.Point(cx0 + 0.18 * w, cy0 + 0.55 * h),
                                fitz.Point(cx0 + 0.42 * w, cy0 + 0.80 * h),
                            )
                            sh.draw_line(
                                fitz.Point(cx0 + 0.42 * w, cy0 + 0.80 * h),
                                fitz.Point(cx0 + 0.85 * w, cy0 + 0.22 * h),
                            )
                            sh.finish(color=(0.05, 0.15, 0.45), width=max(1.2, min(w, h) * 0.14))
                            sh.commit()
                        filled_cnt += 1
                        continue

                    safe_box = _trim_box_avoiding_labels(a.bbox, existing)
                    if safe_box is None or any(_rects_overlap(safe_box, pb, pad=-1.0) for pb in already_placed):
                        unfitted.append(f"{a.target_label} (overlaps existing text)")
                        continue

                    bx0, by0, bx1, by1 = safe_box
                    box_w, box_h = bx1 - bx0, by1 - by0
                    val = a.value.strip()
                    fs, fits_width = _fit_text_for_box(
                        val, box_w, box_h, max_font_pt=max_body_fs, fontname=fontname
                    )
                    if not fits_width:
                        # Try multiline textbox if box is tall enough; otherwise report unfitted cleanly
                        if box_h >= 22.0:
                            rc = pg.insert_textbox(
                                fitz.Rect(bx0 + 1.0, by0 + 1.0, bx1 - 1.0, by1 - 1.0),
                                val,
                                fontname=fontname,
                                fontsize=fs,
                                color=(0.05, 0.08, 0.2),
                            )
                            if rc >= 0:
                                already_placed.append(safe_box)
                                filled_cnt += 1
                                continue
                        unfitted.append(f"{a.target_label} (too long for {int(box_w)}pt width)")
                        continue

                    y_baseline = by1 - max(2.5, (box_h - fs) * 0.35)
                    pg.insert_text(
                        fitz.Point(bx0 + 2.0, y_baseline),
                        val,
                        fontname=fontname,
                        fontsize=fs,
                        color=(0.05, 0.08, 0.2),
                    )
                    already_placed.append(safe_box)
                    filled_cnt += 1

            doc.save(str(out_path), garbage=3, deflate=True)
        finally:
            doc.close()
    except ImportError:
        from pypdf import PdfReader, PdfWriter

        reader = PdfReader(str(src_path))
        writer = PdfWriter()
        for idx, page in enumerate(reader.pages, 1):
            pw = float(page.mediabox.width)
            ph = float(page.mediabox.height)
            items = by_page.get(idx, [])
            if items:
                text_ops: list[tuple[float, float, float, str]] = []
                check_ops: list[BBox] = []
                for a in items:
                    if a.target_kind == "flat_checkbox":
                        if _is_truthy(a.value):
                            check_ops.append(a.bbox)
                        filled_cnt += 1
                        continue
                    safe_box = _trim_box_avoiding_labels(a.bbox, page_spans.get(idx, []))
                    if safe_box is None:
                        unfitted.append(f"{a.target_label} (overlaps existing text)")
                        continue
                    bx0, by0, bx1, by1 = safe_box
                    fs, fits_w = _fit_text_for_box(
                        a.value.strip(), bx1 - bx0, by1 - by0, max_font_pt=max_body_fs, fontname="helv"
                    )
                    if not fits_w:
                        unfitted.append(f"{a.target_label} (too long for region)")
                        continue
                    text_ops.append((bx0 + 2.0, by1 - 3.0, fs, a.value.strip()))
                    filled_cnt += 1
                ov_bytes = _make_minimal_pdf_overlay(pw, ph, text_ops, check_ops)
                ov_reader = PdfReader(io.BytesIO(ov_bytes))
                page.merge_page(ov_reader.pages[0])
            writer.add_page(page)
        with open(out_path, "wb") as f_out:
            writer.write(f_out)

    if unfitted:
        warnings.append(f"Slots that did not fit: {'; '.join(unfitted)}")

    return PdfFillResult(
        output_path=str(out_path),
        mode="flat_form",
        page_count=analysis.page_count,
        filled_count=filled_cnt,
        empty_count=empty_cnt,
        unfitted_slots=unfitted,
        warnings=warnings,
    )


def render_pdf_previews(
    pdf_path: Path,
    *,
    run_id: Optional[str] = None,
    dpi: int = 120,
) -> tuple[Path, list[Path]]:
    """Render each page of ``pdf_path`` to PNG under ~/.spark/outputs/pdf-fill/<run>/."""
    ensure_spark_home()
    tag = run_id or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    from spark_cli.workspace.manager import get_feature_outputs_dir

    out_dir = get_feature_outputs_dir("pdf-fill") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []

    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        try:
            for idx, pg in enumerate(doc, 1):
                pix = pg.get_pixmap(dpi=dpi)
                img_p = out_dir / f"page_{idx:03d}.png"
                pix.save(str(img_p))
                images.append(img_p)
        finally:
            doc.close()
        return out_dir, images
    except ImportError:
        pdftoppm = shutil.which("pdftoppm")
        if pdftoppm:
            subprocess.run(
                [pdftoppm, "-png", "-r", str(dpi), str(pdf_path), str(out_dir / "page")],
                shell=False,
                capture_output=True,
                timeout=60,
                check=False,
            )
            images = sorted(out_dir.glob("page-*.png"))
        return out_dir, images


async def run_pdf_fill_workflow(
    *,
    ref: Optional[str | Path] = None,
    content: Optional[str | Path] = None,
    text: Optional[str] = None,
    out: Optional[str | Path] = None,
    mode: str = "auto",
    flatten: bool = False,
    preview: bool = False,
    yes: bool = False,
    blank_images: Optional[bool] = None,
    to_google_docs: bool = False,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> PdfFillResult:
    """Analyze a sample PDF, map user content, confirm, fill into a NEW file, and verify."""
    out_con = console or create_console()
    reader = _select_input_reader(input_fn)

    ref_str = str(ref or "").strip().lstrip("@").strip("\"'")
    if not ref_str and reader is not None:
        try:
            picked_ref, _ = prompt_for_validated_file_sync(
                "Sample PDF path (.pdf file), e.g. ~/Downloads/sample.pdf  (or type 'browse' to pick from the Spark folder): ",
                extensions=(".pdf",),
                preferred_subfolders=("papers", "pdf"),
                prompt_fn=reader,
                print_fn=lambda msg: out_con.print(f"[{YELLOW}]{msg}[/]"),
                max_tries=3,
            )
            ref_str = str(picked_ref)
        except (EOFError, KeyboardInterrupt):
            ref_str = ""
    elif ref_str:
        from spark_cli.workspace.resolver import resolve_spark_file

        ws_ref = resolve_spark_file(
            ref_str,
            preferred_subfolders=("papers", "pdf"),
            extensions=(".pdf",),
            console=out_con,
            input_fn=input_fn,
        )
        if ws_ref.path is not None:
            ref_str = str(ws_ref.path)
    if not ref_str:
        raise ValueError("Provide a sample PDF via --ref <sample.pdf>.")

    validated_ref, val_err = validate_existing_file_input(ref_str, allow_extensions=(".pdf",))
    if val_err is not None or validated_ref is None:
        raise FileNotFoundError(val_err or f"That path does not exist: {ref_str}. Type the full path of the file.")

    safe_ref = resolve_office_input(validated_ref, action="pdf_fill_ref")
    analysis = analyze_pdf(safe_ref)

    for note in analysis.notes:
        out_con.print(f"[{YELLOW}]ℹ {note}[/]")

    if analysis.classification == "scanned":
        msg = next((n for n in analysis.notes if "scanned PDF" in n), "scanned PDF: install tesseract for OCR")
        raise ScannedPdfError(msg)

    chosen_mode = (mode or "auto").strip().lower()
    if chosen_mode == "auto":
        chosen_mode = analysis.classification
    if chosen_mode in ("flat", "flat_form"):
        chosen_mode = "flat_form"

    raw_source: str | Path = text if (text is not None and text.strip()) else (content or "")
    if not str(raw_source).strip() and reader is not None:
        try:
            picked_content, inline_txt = prompt_for_validated_file_sync(
                "Content file path (.txt/.md/.docx/.pdf, e.g. ~/Documents/notes.txt, or type 'browse' to pick from the Spark folder), or paste text: ",
                extensions=(".txt", ".md", ".docx", ".pdf"),
                preferred_subfolders=("content", "docs"),
                prompt_fn=reader,
                print_fn=lambda msg: out_con.print(f"[{YELLOW}]{msg}[/]"),
                max_tries=3,
                allow_inline_text=True,
            )
            raw_source = str(picked_content) if picked_content is not None else inline_txt
        except (EOFError, KeyboardInterrupt):
            pass
    elif content and str(content).strip() and not Path(str(content).strip().lstrip("@")).expanduser().exists():
        from spark_cli.workspace.resolver import resolve_spark_file

        ws_c = resolve_spark_file(
            str(content),
            preferred_subfolders=("content", "docs"),
            extensions=(".txt", ".md", ".docx", ".pdf"),
            console=out_con,
            input_fn=input_fn,
        )
        if ws_c.path is not None:
            raw_source = str(ws_c.path)
    if not str(raw_source).strip():
        raise ValueError("Provide user content via --content <file> or --text \"...\".")

    slots, content_src_path, _raw_text = await extract_content_slots(raw_source, provider=provider)
    if chosen_mode == "document":
        from spark_cli.pdfx.layout import clone_pdf_document_layout

        layout_res = await clone_pdf_document_layout(
            ref=safe_ref,
            content=raw_source,
            out=out,
            preview=preview,
            yes=yes,
            blank_images=blank_images,
            to_google_docs=to_google_docs,
            provider=provider,
            console=out_con,
            input_fn=input_fn,
        )
        return PdfFillResult(
            output_path=layout_res.pdf_path or layout_res.docx_path,
            docx_path=layout_res.docx_path,
            mode="document",
            page_count=analysis.page_count,
            filled_count=len(slots),
            empty_count=0,
            preview_images=layout_res.preview_images,
            preview_dir=layout_res.preview_dir,
            warnings=layout_res.warnings,
            fidelity_score=layout_res.fidelity_score,
            aspect_scores=layout_res.aspect_scores,
            weak_aspects=layout_res.weak_aspects,
            side_by_side_path=layout_res.side_by_side_path,
            google_doc_url=layout_res.google_doc_url,
        )

    out_pdf_path = resolve_pdf_fill_output(
        safe_ref,
        content_src=content_src_path,
        out=out,
        input_fn=input_fn,
    )

    targets = extract_fill_targets(analysis)
    if not targets:
        raise ValueError(f"No fillable fields or blank regions detected in '{safe_ref}' (mode={chosen_mode}).")

    assignments = await map_slots_to_targets(targets, slots, provider=provider)
    approved = approve_and_complete_assignments(
        assignments,
        yes=yes,
        console=out_con,
        input_fn=input_fn,
    )

    if chosen_mode == "acroform":
        res = fill_acroform_pdf(analysis, approved, out_pdf_path, flatten=flatten)
    else:
        res = fill_flat_form_pdf(analysis, approved, out_pdf_path)

    if preview:
        pdir, pimgs = render_pdf_previews(out_pdf_path)
        res.preview_dir = str(pdir)
        res.preview_images = [str(p) for p in pimgs]

    out_con.print(
        Panel(
            f"[bold {GREEN}]✔ Filled PDF written:[/] {res.output_path}\n"
            f"Mode: [cyan]{res.mode}[/] · Pages: {res.page_count} · "
            f"Slots filled: {res.filled_count} · Empty: {res.empty_count}"
            + (f"\nRead-back verified: {'YES' if res.read_back_verified else 'NO'}" if res.mode == "acroform" else "")
            + (f"\nPreview PNGs ({len(res.preview_images)}): {res.preview_dir}" if res.preview_images else "")
            + (f"\n[yellow]Warnings:[/] {'; '.join(res.warnings)}" if res.warnings else ""),
            title=f"[bold {YELLOW}]⚡ PDF Fill Summary[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )

    # Offer to open preview folder (or output folder) via allowlisted open_path
    reader = _select_input_reader(input_fn)
    if preview and res.preview_dir and reader is not None and not yes:
        try:
            ans = (reader(f"Open preview folder '{res.preview_dir}'? [y/n]: ") or "n").strip().lower()
            if ans in ("y", "yes"):
                open_path(res.preview_dir, run_id="pdf-fill")
        except PermissionError as err:
            out_con.print(f"[{YELLOW}]⚠ Cannot open preview folder ({err})[/]")
        except (EOFError, KeyboardInterrupt):
            pass

    log_audit_event(
        "office",
        f"pdf_fill({res.mode} -> {res.output_path})",
        "CAUTION",
        "allowed",
        f"filled={res.filled_count}, empty={res.empty_count}, read_back={res.read_back_verified}",
    )
    return res


class PdfFillRecipe(Recipe):
    """Fill content into a sample PDF (AcroForm, flat form, or document layout clone)."""

    name = "fill-pdf"
    description = "Analyze a sample PDF and fill user content into its fields/regions or layout"
    keywords = [
        "fill pdf",
        "sample pdf",
        "format of sample pdf",
        "pdf form fill",
        "put content in pdf",
        "research paper format",
        "paper template",
        "type my research paper",
    ]
    inputs = [
        RecipeInput(name="ref", type="str", description="Sample PDF path", required=True),
        RecipeInput(name="content", type="str", description="Content file (.txt/.md/.docx/.pdf)", default="", required=False),
        RecipeInput(name="text", type="str", description="Inline text content", default="", required=False),
        RecipeInput(name="out", type="str", description="Allowlisted output path", default="", required=False),
        RecipeInput(name="mode", type="str", description="auto|acroform|flat|document", default="auto", required=False),
        RecipeInput(name="flatten", type="bool", description="Flatten AcroForm fields", default=False, required=False),
        RecipeInput(name="preview", type="bool", description="Render page PNG previews", default=False, required=False),
        RecipeInput(name="yes", type="bool", description="Skip confirmation when no slots missing", default=False, required=False),
        RecipeInput(name="blank_images", type="bool", description="Replace sample images with blank figure frames", default=True, required=False),
        RecipeInput(name="to_google_docs", type="bool", description="Upload generated .docx to Google Drive/Docs", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for k in ("_input_fn", "_console"):
            if k in raw_inputs:
                res[k] = raw_inputs[k]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        return {"local": True, **inputs}

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        res = await run_pdf_fill_workflow(
            ref=str(spec["ref"]),
            content=str(spec.get("content") or "") or None,
            text=str(spec.get("text") or "") or None,
            out=str(spec.get("out") or "") or None,
            mode=str(spec.get("mode") or "auto"),
            flatten=bool(spec.get("flatten")),
            preview=bool(spec.get("preview")),
            yes=bool(spec.get("yes")),
            provider=provider,
            console=spec.get("_console") or ui,
            input_fn=spec.get("_input_fn"),
        )
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Filled PDF saved to {res.output_path}",
            files=[res.output_path, *res.preview_images],
            steps_run=1,
            outputs=res.model_dump(),
        )
