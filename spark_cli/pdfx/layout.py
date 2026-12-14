"""PDF document layout cloning (.docx + .pdf), font matching, and fidelity auto-tuning (Stage 15B)."""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.docs.local_builder import save_output_mirror
from spark_cli.office.common import (
    convert_with_libreoffice,
    resolve_office_input,
    resolve_office_output,
)
from spark_cli.pdfx.analyze import BBox, PdfAnalysis, TextBlockInfo, _rects_overlap, analyze_pdf
from spark_cli.pdfx.content import _read_raw_content
from spark_cli.pdfx.fidelity import FidelityReport, score_pdf_layout_fidelity
from spark_cli.pdfx.fill import render_pdf_previews, resolve_pdf_fill_output
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.injection import detect_and_strip_injection
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

HONEST_PDF_DOC_NOTICE = (
    "A PDF can be approximated, not copied exactly; the original .docx gives an exact match."
)

RoleName = Literal[
    "title",
    "subtitle",
    "heading",
    "paragraph",
    "bullet",
    "table_cell",
    "caption",
    "signature",
    "date_line",
    "footer",
    "header",
]

_ORIG_INPUT = builtins.input
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    re.I,
)
_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?|table|chart|exhibit)\s*\.?\s*\d+", re.I)
_SIGNATURE_RE = re.compile(
    r"^(?:yours\s+(?:sincerely|faithfully|truly|respectfully)|sincerely|regards|signed|authorized\s+signature)\b",
    re.I,
)
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+[A-Z]")


class FontSubstitution(BaseModel):
    """Font mapping from sample PDF font to local installed font."""

    sample_font: str
    installed_font: str
    substituted: bool


class ExtractedImageAsset(BaseModel):
    """Extracted raster image/logo bytes metadata from sample PDF."""

    page: int
    bbox: BBox
    width_pt: float
    height_pt: float
    alignment: Literal["left", "center", "right"] = "left"
    image_path: str = ""
    xref: int = 0


class ExtractedTableCell(BaseModel):
    """Single cell within a reconstructed PDF table."""

    row: int
    col: int
    text: str = ""
    rowspan: int = 1
    colspan: int = 1
    bg_hex: Optional[str] = None
    bold: bool = False


class ExtractedTableSpec(BaseModel):
    """Reconstructed table grid from sample PDF."""

    page: int
    bbox: BBox
    rows: int
    cols: int
    cells: list[ExtractedTableCell] = Field(default_factory=list)
    has_borders: bool = True


class LayoutRoleBlock(BaseModel):
    """Single sample text/table/image slot assigned a semantic role."""

    block_id: str
    page: int
    role: RoleName
    bbox: BBox
    sample_text: str = ""
    font: str = "Helvetica"
    installed_font: str = "Liberation Sans"
    size: float = 11.0
    bold: bool = False
    italic: bool = False
    underline: bool = False
    color: str = "#000000"
    alignment: Literal["left", "center", "right", "justify"] = "left"
    space_before_pt: float = 0.0
    space_after_pt: float = 6.0
    line_spacing: float = 1.15
    col_group: int = 0  # 0 = full width, 1 = left col, 2 = right col
    table_spec: Optional[ExtractedTableSpec] = None
    image_asset: Optional[ExtractedImageAsset] = None


class LayoutTemplate(BaseModel):
    """Full extracted visual layout representation of a sample document PDF."""

    source_path: str
    page_count: int
    width_pt: float
    height_pt: float
    orientation: Literal["portrait", "landscape"] = "portrait"
    margins_pt: dict[str, float]
    columns: int = 1
    body_font: str = "Helvetica"
    body_size: float = 11.0
    font_substitutions: list[FontSubstitution] = Field(default_factory=list)
    slots: list[LayoutRoleBlock] = Field(default_factory=list)
    headers: list[str] = Field(default_factory=list)
    footers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sample_sentences: list[str] = Field(default_factory=list)


class MappedRoleBlock(BaseModel):
    """User-supplied content bound onto a sample layout slot."""

    slot: LayoutRoleBlock
    user_text: str = ""
    user_table: Optional[list[list[str]]] = None
    action: Literal["fill", "repeat", "drop", "placeholder"] = "fill"


class LayoutCloneResult(BaseModel):
    """Final output summary for Stage 15B document layout cloning."""

    docx_path: str
    pdf_path: str = ""
    fidelity_score: float
    ssim: float
    bbox_iou: float
    rounds_run: int
    best_round: int
    side_by_side_path: str = ""
    preview_images: list[str] = Field(default_factory=list)
    preview_dir: str = ""
    font_substitutions: list[FontSubstitution] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    below_threshold: bool = False


@lru_cache(maxsize=64)
def resolve_font_fc_match(pdf_font: str) -> tuple[str, str, bool]:
    """Map a PDF font name cleanly to an installed local font via `fc-match`."""
    raw = str(pdf_font or "Helvetica").split("+")[-1].strip() or "Helvetica"
    base = re.sub(r"[-,](?:Bold|Italic|Oblique|Regular|Medium|SemiBold|Light).*$", "", raw, flags=re.I).strip() or raw

    fallback_map = {
        "helvetica": "Liberation Sans",
        "arial": "Liberation Sans",
        "times": "Liberation Serif",
        "times-roman": "Liberation Serif",
        "times new roman": "Liberation Serif",
        "courier": "Liberation Mono",
        "courier new": "Liberation Mono",
    }
    fc_bin = shutil.which("fc-match")
    if fc_bin:
        try:
            out = subprocess.check_output(
                [fc_bin, "-f", "%{family}", base],
                shell=False,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            fam = out.split(",")[0].strip() if out else ""
            if fam:
                substituted = fam.lower() != base.lower()
                return raw, fam, substituted
        except Exception:
            pass
    installed = fallback_map.get(base.lower(), base)
    return raw, installed, (installed.lower() != base.lower())


def _extract_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    out: list[str] = []
    for p in parts:
        s = p.strip()
        if len(s) < 28 or len(s.split()) < 5:
            continue
        if _SIGNATURE_RE.match(s) or (_DATE_RE.search(s) and len(s) <= 45):
            continue
        out.append(s)
    return out


def _filter_sample_leakage(text: str, sample_sentences: list[str]) -> str:
    """Strip any sentence copied verbatim from the reference PDF."""
    if not text or not sample_sentences:
        return text
    sample_norms = {re.sub(r"\s+", " ", s.lower()).strip() for s in sample_sentences if len(s.strip()) >= 14}
    out_parts: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        norm = re.sub(r"\s+", " ", sent.lower()).strip()
        if norm and norm in sample_norms:
            continue
        out_parts.append(sent)
    return " ".join(out_parts).strip()


def _assign_block_role(
    blk: TextBlockInfo,
    *,
    body_size: float,
    page_height: float,
    seen_title: bool,
) -> RoleName:
    txt = blk.text.strip()
    if blk.is_header:
        return "header"
    if blk.is_footer:
        return "footer"
    if _CAPTION_RE.match(txt):
        return "caption"
    if _DATE_RE.search(txt) and len(txt) <= 45:
        return "date_line"
    if _SIGNATURE_RE.match(txt) and len(txt) <= 80:
        return "signature"
    if not seen_title and blk.page == 1 and blk.bbox[1] <= page_height * 0.35 and (
        blk.size >= body_size + 2.5 or (blk.bold and blk.alignment == "center")
    ):
        return "title"
    if seen_title and blk.page == 1 and blk.bbox[1] <= page_height * 0.42 and blk.size >= body_size + 1.0 and blk.alignment == "center" and len(txt) <= 95:
        return "subtitle"
    is_sym_bullet = bool(re.match(r"^[•\-*]\s+", txt))
    if not is_sym_bullet and (
        blk.size >= body_size + 1.2
        or (blk.bold and len(txt) <= 85 and not blk.text.strip().endswith("."))
        or (_NUMBERED_HEADING_RE.match(txt) and (blk.bold or blk.size >= body_size + 0.5 or len(txt) <= 60))
    ) and "\n" not in txt:
        return "heading"
    if blk.is_bullet:
        return "bullet"
    if blk.bbox[1] >= page_height * 0.72 and len(txt.splitlines()) <= 2 and len(txt) <= 45 and blk.bold:
        return "signature"
    return "paragraph"


def extract_layout_template(
    pdf_path: str | Path,
    *,
    assets_dir: Optional[Path] = None,
    analysis: Optional[PdfAnalysis] = None,
) -> LayoutTemplate:
    """Analyze sample PDF into styled roles, extracted tables, and image assets."""
    safe_pdf = resolve_office_input(pdf_path, action="pdf_layout_extract")
    an = analysis or analyze_pdf(safe_pdf)
    p0 = an.pages[0]
    warnings = list(an.warnings)

    if an.fields:
        warnings.append("Interactive form fields detected in document PDF; fields are approximated as static text slots.")

    asset_root = assets_dir or Path(tempfile.mkdtemp(prefix="spark_pdfx_assets_"))
    asset_root.mkdir(parents=True, exist_ok=True)

    # Extract actual image bytes + tables using PyMuPDF if available
    extracted_imgs_by_page: dict[int, list[ExtractedImageAsset]] = {}
    extracted_tables_by_page: dict[int, list[ExtractedTableSpec]] = {}
    table_bboxes_by_page: dict[int, list[BBox]] = {}
    underline_boxes_by_page: dict[int, list[BBox]] = {}

    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(safe_pdf))
        try:
            for pg_idx, pg in enumerate(doc, 1):
                pw = float(pg.rect.width)
                # Detect horizontal thin lines right beneath text blocks -> underline hint
                for dr in pg.get_drawings() or []:
                    items = dr.get("items", [])
                    if len(items) == 1 and items[0][0] == "l":
                        p1, p2 = items[0][1], items[0][2]
                        if abs(float(p1.y) - float(p2.y)) <= 1.5 and abs(float(p2.x) - float(p1.x)) >= 20.0:
                            underline_boxes_by_page.setdefault(pg_idx, []).append(
                                (min(float(p1.x), float(p2.x)), float(p1.y) - 4.0, max(float(p1.x), float(p2.x)), float(p1.y) + 2.0)
                            )

                # Extract images
                seen_xref: set[tuple[int, tuple[int, int]]] = set()
                for im_info in an.pages[pg_idx - 1].images:
                    key = (im_info.xref, (int(im_info.bbox[0]), int(im_info.bbox[1])))
                    if im_info.xref <= 0 or key in seen_xref:
                        continue
                    seen_xref.add(key)
                    try:
                        img_dict = doc.extract_image(im_info.xref)
                        img_bytes = img_dict.get("image")
                        ext = str(img_dict.get("ext") or "png")
                        if not img_bytes:
                            raise ValueError("empty image stream")
                        out_img = asset_root / f"p{pg_idx}_img_{im_info.xref}.{ext}"
                        out_img.write_bytes(img_bytes)
                        x0, y0, x1, y1 = im_info.bbox
                        cx = (x0 + x1) / 2.0
                        align: Literal["left", "center", "right"] = "left"
                        if abs(cx - pw / 2.0) <= pw * 0.12:
                            align = "center"
                        elif x0 > pw * 0.55:
                            align = "right"
                        extracted_imgs_by_page.setdefault(pg_idx, []).append(
                            ExtractedImageAsset(
                                page=pg_idx,
                                bbox=im_info.bbox,
                                width_pt=max(16.0, x1 - x0),
                                height_pt=max(16.0, y1 - y0),
                                alignment=align,
                                image_path=str(out_img),
                                xref=im_info.xref,
                            )
                        )
                    except Exception:
                        warnings.append(f"Image xref={im_info.xref} on page {pg_idx} could not be extracted.")

                # Extract tables with PyMuPDF find_tables()
                if hasattr(pg, "find_tables"):
                    try:
                        tfinder = pg.find_tables()
                        for t in getattr(tfinder, "tables", []) or []:
                            tb_raw = tuple(float(v) for v in t.bbox)
                            rows_data = t.extract() or []
                            if not rows_data:
                                continue
                            nrows = len(rows_data)
                            ncols = max((len(r) for r in rows_data), default=0)
                            if nrows < 1 or ncols < 2:
                                continue
                            cells_spec: list[ExtractedTableCell] = []
                            for r_i, row in enumerate(rows_data):
                                for c_i in range(ncols):
                                    cell_val = str(row[c_i] or "").strip() if c_i < len(row) else ""
                                    cells_spec.append(
                                        ExtractedTableCell(
                                            row=r_i,
                                            col=c_i,
                                            text=cell_val,
                                            bold=(r_i == 0),
                                            bg_hex="#eef2f7" if r_i == 0 else None,
                                        )
                                    )
                            extracted_tables_by_page.setdefault(pg_idx, []).append(
                                ExtractedTableSpec(
                                    page=pg_idx,
                                    bbox=tb_raw,  # type: ignore[arg-type]
                                    rows=nrows,
                                    cols=ncols,
                                    cells=cells_spec,
                                    has_borders=True,
                                )
                            )
                            table_bboxes_by_page.setdefault(pg_idx, []).append(tb_raw)  # type: ignore[arg-type]
                    except Exception:
                        pass
        finally:
            doc.close()
    except ImportError:
        if an.images:
            warnings.append("PyMuPDF is not installed; raster images/logos cannot be extracted in fallback mode.")

    subs_map: dict[str, FontSubstitution] = {}
    def _font_sub(raw_f: str) -> str:
        orig, inst, changed = resolve_font_fc_match(raw_f)
        if orig not in subs_map:
            subs_map[orig] = FontSubstitution(sample_font=orig, installed_font=inst, substituted=changed)
        return inst

    slots: list[LayoutRoleBlock] = []
    sample_sentences: list[str] = []
    seen_title = False
    max_cols = max((pg.columns for pg in an.pages), default=1)

    for pg in an.pages:
        t_boxes = table_bboxes_by_page.get(pg.page_num, [])
        items_on_page: list[tuple[float, float, LayoutRoleBlock]] = []

        # 1. Image assets positioned in page vertical flow
        for idx_im, im in enumerate(extracted_imgs_by_page.get(pg.page_num, [])):
            blk = LayoutRoleBlock(
                block_id=f"p{pg.page_num}_img_{idx_im}",
                page=pg.page_num,
                role="caption",  # placeholder role tag; handled via image_asset branch
                bbox=im.bbox,
                alignment=im.alignment,
                image_asset=im,
                space_after_pt=6.0,
            )
            items_on_page.append((im.bbox[1], im.bbox[0], blk))

        # 2. Tables positioned in page vertical flow
        for idx_tb, tbl in enumerate(extracted_tables_by_page.get(pg.page_num, [])):
            for cell in tbl.cells:
                sample_sentences.extend(_extract_sentences(cell.text))
            blk = LayoutRoleBlock(
                block_id=f"p{pg.page_num}_tbl_{idx_tb}",
                page=pg.page_num,
                role="table_cell",
                bbox=tbl.bbox,
                font=an.body_font,
                installed_font=_font_sub(an.body_font),
                size=max(9.0, an.body_font_size - 0.5),
                table_spec=tbl,
                space_after_pt=8.0,
            )
            items_on_page.append((tbl.bbox[1], tbl.bbox[0], blk))

        # 3. Text blocks (skipping ones inside detected table bboxes & standalone headers/footers stored separately)
        non_table_blocks: list[TextBlockInfo] = []
        for tb in pg.blocks:
            if any(_rects_overlap(tb.bbox, tbx, pad=-2.0) for tbx in t_boxes):
                continue
            sample_sentences.extend(_extract_sentences(tb.text))
            if tb.is_header or tb.is_footer:
                continue
            non_table_blocks.append(tb)

        non_table_blocks.sort(key=lambda b: (round(b.bbox[1], 1), b.bbox[0]))
        for bi, tb in enumerate(non_table_blocks):
            role = _assign_block_role(tb, body_size=an.body_font_size, page_height=pg.height_pt, seen_title=seen_title)
            if role == "title":
                seen_title = True
            has_ul = any(
                _rects_overlap((tb.bbox[0], tb.bbox[3] - 2.0, tb.bbox[2], tb.bbox[3] + 5.0), ulb)
                for ulb in underline_boxes_by_page.get(pg.page_num, [])
            )
            space_after = 6.0
            if bi + 1 < len(non_table_blocks):
                gap = max(0.0, non_table_blocks[bi + 1].bbox[1] - tb.bbox[3])
                if gap < 36.0:
                    space_after = round(min(20.0, max(2.0, gap)), 1)
            col_grp = 0
            if pg.columns >= 2 and (tb.bbox[2] - tb.bbox[0]) < pg.width_pt * 0.48:
                col_grp = 1 if ((tb.bbox[0] + tb.bbox[2]) / 2.0) < pg.width_pt * 0.50 else 2
            blk = LayoutRoleBlock(
                block_id=f"p{pg.page_num}_b_{bi}",
                page=pg.page_num,
                role=role,
                bbox=tb.bbox,
                sample_text=tb.text,
                font=tb.font,
                installed_font=_font_sub(tb.font),
                size=tb.size,
                bold=tb.bold,
                italic=tb.italic,
                underline=has_ul,
                color=tb.color,
                alignment=tb.alignment,
                space_after_pt=space_after,
                col_group=col_grp,
            )
            items_on_page.append((tb.bbox[1], tb.bbox[0], blk))

        items_on_page.sort(key=lambda it: (round(it[0], 1), it[1]))
        slots.extend(it[2] for it in items_on_page)

    _font_sub(an.body_font)
    return LayoutTemplate(
        source_path=str(safe_pdf),
        page_count=an.page_count,
        width_pt=p0.width_pt,
        height_pt=p0.height_pt,
        orientation=p0.orientation,
        margins_pt=dict(p0.margins_pt),
        columns=max_cols,
        body_font=an.body_font,
        body_size=an.body_font_size,
        font_substitutions=list(subs_map.values()),
        slots=slots,
        headers=list(an.headers),
        footers=list(an.footers),
        warnings=list(dict.fromkeys(warnings)),
        sample_sentences=list(dict.fromkeys(sample_sentences)),
    )


def _parse_user_document_items(raw_text: str, *, docx_path: Optional[Path] = None) -> tuple[list[dict[str, str]], list[list[list[str]]]]:
    """Parse user content into ordered typed items (`role_hint`, `text`) and user tables."""
    user_tables: list[list[list[str]]] = []
    if docx_path is not None and docx_path.suffix.lower() == ".docx":
        doc = Document(str(docx_path))
        for tbl in doc.tables:
            rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
            if any(any(cell for cell in r) for r in rows):
                user_tables.append(rows)

    # Also detect Markdown tables
    lines = raw_text.splitlines()
    md_tbl: list[list[str]] = []
    body_lines: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            if not re.fullmatch(r"[|\s:\-]+", s):
                md_tbl.append([c.strip() for c in s.strip("|").split("|")])
        else:
            if md_tbl:
                user_tables.append(md_tbl)
                md_tbl = []
            body_lines.append(ln)
    if md_tbl:
        user_tables.append(md_tbl)

    items: list[dict[str, str]] = []
    para_buf: list[str] = []

    def _flush_para() -> None:
        if para_buf:
            txt = " ".join(para_buf).strip()
            para_buf.clear()
            if txt:
                role = "paragraph"
                if _DATE_RE.search(txt) and len(txt) <= 45:
                    role = "date_line"
                elif _SIGNATURE_RE.match(txt) and len(txt) <= 80:
                    role = "signature"
                elif _CAPTION_RE.match(txt):
                    role = "caption"
                items.append({"role_hint": role, "text": txt})

    for ln in body_lines:
        s = ln.strip()
        if not s:
            _flush_para()
            continue
        m_role = re.match(r"^(Title|Subtitle|Heading|Date|Signature|Closing|Caption|Footer|Header)\s*:\s*(.+)$", s, re.I)
        if m_role:
            _flush_para()
            rk = m_role.group(1).lower()
            r_map = {"date": "date_line", "closing": "signature"}
            items.append({"role_hint": r_map.get(rk, rk), "text": m_role.group(2).strip()})
            continue
        if s.startswith("# "):
            _flush_para()
            items.append({"role_hint": "title", "text": s[2:].strip()})
            continue
        if s.startswith("## ") or s.startswith("### "):
            _flush_para()
            items.append({"role_hint": "heading", "text": s.lstrip("#").strip()})
            continue
        if re.match(r"^[-*•]\s+", s) or re.match(r"^\d+\.\s+", s):
            _flush_para()
            items.append({"role_hint": "bullet", "text": re.sub(r"^(?:[-*•]|\d+\.)\s+", "", s)})
            continue
        para_buf.append(s)
    _flush_para()
    return items, user_tables


def _role_mapping_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "assignments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "block_id": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["block_id", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["assignments"],
        "additionalProperties": False,
    }


async def map_user_content_to_roles(
    template: LayoutTemplate,
    content_or_text: str | Path,
    *,
    provider: Optional[BaseProvider] = None,
) -> tuple[list[MappedRoleBlock], list[str], Optional[Path]]:
    """Map user content onto extracted layout role slots without inventing text or leaking sample text."""
    raw_text, _kv_slots, content_src = _read_raw_content(content_or_text)
    user_items, user_tables = _parse_user_document_items(raw_text, docx_path=content_src)
    adjustment_warnings: list[str] = []

    text_slots = [sl for sl in template.slots if sl.image_asset is None and sl.table_spec is None]
    mapped_text_by_id: dict[str, str] = {}
    remaining_items = list(user_items)

    # Pass 1: Bind explicit structural roles deterministically first (title, subtitle, date_line, signature, heading, caption)
    for sl in text_slots:
        if sl.role in ("title", "subtitle", "date_line", "signature", "heading", "caption"):
            for idx, it in enumerate(remaining_items):
                if it["role_hint"] == sl.role:
                    mapped_text_by_id[sl.block_id] = _filter_sample_leakage(it["text"], template.sample_sentences)
                    remaining_items.pop(idx)
                    break

    # Pass 2: Try forced-JSON mapping ONLY for remaining unmatched slots and non-table user items
    unmapped_slots = [sl for sl in text_slots if sl.block_id not in mapped_text_by_id]
    if provider is not None and unmapped_slots and remaining_items:
        non_tbl_raw = "\n".join(ln for ln in raw_text.splitlines() if not ln.strip().startswith("|"))
        _fl, _hits, clean_user = detect_and_strip_injection(non_tbl_raw[:6000])
        slot_desc = [
            {"block_id": sl.block_id, "role": sl.role, "page": sl.page}
            for sl in unmapped_slots
        ]
        user_desc = [
            {"index": i, "hint": it["role_hint"], "text": it["text"]}
            for i, it in enumerate(remaining_items)
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "Assign the remaining user text blocks onto matching target block_ids by role. "
                    "Use ONLY exact text from user_blocks. Do NOT invent new facts, numbers, dates, or sample text. "
                    "Leave slots omitted if no remaining user block matches."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "target_slots": slot_desc,
                        "user_blocks": user_desc,
                        "raw_excerpt": clean_user[:1200],
                    },
                    indent=2,
                ),
            },
        ]
        try:
            raw_json = await asyncio.to_thread(provider.chat_json, messages, _role_mapping_schema(), 0.0)
            parsed = _parse_dict_tolerantly(raw_json)
            valid_ids = {sl.block_id for sl in unmapped_slots}
            rem_pool_low = "\n".join(it["text"] for it in remaining_items).lower()
            for item in (parsed or {}).get("assignments", []) if isinstance(parsed, dict) else []:
                if not isinstance(item, dict):
                    continue
                bid = str(item.get("block_id") or "")
                txt = _filter_sample_leakage(str(item.get("text") or "").strip(), template.sample_sentences)
                if bid not in valid_ids or not txt:
                    continue
                toks = re.findall(r"[a-z0-9]{4,}", txt.lower())[:5]
                if txt.lower() in rem_pool_low or (toks and all(t in rem_pool_low for t in toks)):
                    mapped_text_by_id[bid] = txt
        except Exception:
            pass

    # Filter consumed items & assign any still-remaining items positionally
    used_texts = {v.strip() for v in mapped_text_by_id.values() if v.strip()}
    remaining_items = [it for it in remaining_items if it["text"].strip() not in used_texts]

    # First pass by exact role_hint match
    for sl in text_slots:
        if sl.block_id in mapped_text_by_id:
            continue
        for idx, it in enumerate(remaining_items):
            if it["role_hint"] == sl.role:
                mapped_text_by_id[sl.block_id] = _filter_sample_leakage(it["text"], template.sample_sentences)
                remaining_items.pop(idx)
                break

    # Second pass positional for remaining paragraph/heading/bullet slots
    for sl in text_slots:
        if sl.block_id in mapped_text_by_id:
            continue
        if not remaining_items:
            break
        if sl.role in ("paragraph", "bullet", "heading", "title", "subtitle", "caption"):
            it = remaining_items.pop(0)
            mapped_text_by_id[sl.block_id] = _filter_sample_leakage(it["text"], template.sample_sentences)

    result_blocks: list[MappedRoleBlock] = []
    tbl_idx = 0
    dropped_cnt = 0
    last_body_slot: Optional[LayoutRoleBlock] = None

    for sl in template.slots:
        if sl.image_asset is not None:
            result_blocks.append(MappedRoleBlock(slot=sl, action="fill"))
            continue
        if sl.table_spec is not None:
            if tbl_idx < len(user_tables):
                utbl = user_tables[tbl_idx]
                tbl_idx += 1
                # Scrub any leaked sample sentences from cells
                clean_rows = [
                    [_filter_sample_leakage(c, template.sample_sentences) for c in row]
                    for row in utbl
                ]
                result_blocks.append(MappedRoleBlock(slot=sl, user_table=clean_rows, action="fill"))
            else:
                result_blocks.append(MappedRoleBlock(slot=sl, action="placeholder"))
            continue

        if sl.role in ("paragraph", "bullet"):
            last_body_slot = sl
        txt_val = mapped_text_by_id.get(sl.block_id, "")
        if txt_val:
            result_blocks.append(MappedRoleBlock(slot=sl, user_text=txt_val, action="fill"))
        else:
            if sl.role in ("title", "signature", "date_line"):
                result_blocks.append(
                    MappedRoleBlock(slot=sl, user_text=f"[MISSING: {sl.role}]", action="placeholder")
                )
            else:
                dropped_cnt += 1
                result_blocks.append(MappedRoleBlock(slot=sl, user_text="", action="drop"))

    if remaining_items:
        base_slot = last_body_slot or next((s for s in text_slots if s.role == "paragraph"), text_slots[-1] if text_slots else None)
        if base_slot is not None:
            for extra_i, rem in enumerate(remaining_items):
                cloned_slot = base_slot.model_copy(update={"block_id": f"extra_{extra_i}", "role": rem["role_hint"] if rem["role_hint"] in ("bullet", "heading", "paragraph") else base_slot.role})  # type: ignore[arg-type]
                result_blocks.append(
                    MappedRoleBlock(
                        slot=cloned_slot,
                        user_text=_filter_sample_leakage(rem["text"], template.sample_sentences),
                        action="repeat",
                    )
                )
            adjustment_warnings.append(f"Repeated {len(remaining_items)} role block(s) to fit extra user content.")

    if dropped_cnt:
        adjustment_warnings.append(f"Dropped {dropped_cnt} unmatched sample body slot(s) due to shorter user content.")

    return result_blocks, adjustment_warnings, content_src


def approve_layout_clone(
    template: LayoutTemplate,
    mapped: list[MappedRoleBlock],
    extra_warnings: list[str],
    *,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    """Display structure, font substitutions, role mapping, warnings, and prompt approval."""
    out_con = console or create_console()
    out_con.print(f"[bold {YELLOW}]ℹ {HONEST_PDF_DOC_NOTICE}[/]")

    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Document Layout Clone Plan ({template.page_count} page(s), {template.columns} col)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("Pg", justify="right", width=3)
    tbl.add_column("Role", style=f"bold {CYAN}")
    tbl.add_column("Style", style=DIM_GRAY)
    tbl.add_column("Action", style=DIM_GRAY, width=10)
    tbl.add_column("Mapped User Content")

    for mb in mapped:
        sl = mb.slot
        if sl.image_asset is not None:
            tbl.add_row(str(sl.page), "image/logo", f"{sl.image_asset.width_pt:.0f}x{sl.image_asset.height_pt:.0f}pt", mb.action, Path(sl.image_asset.image_path).name)
        elif sl.table_spec is not None:
            r_cnt = len(mb.user_table) if mb.user_table else sl.table_spec.rows
            c_cnt = len(mb.user_table[0]) if (mb.user_table and mb.user_table[0]) else sl.table_spec.cols
            tbl.add_row(str(sl.page), "table", f"{r_cnt}x{c_cnt}", mb.action, mb.user_table[0][0] if mb.user_table else "[Table placeholder]")
        else:
            prev = (mb.user_text[:72] + "...") if len(mb.user_text) > 72 else (mb.user_text or "(dropped)")
            tbl.add_row(str(sl.page), sl.role, f"{sl.installed_font} {sl.size:.0f}pt {sl.alignment}", mb.action, prev)
    out_con.print(tbl)

    subs = [f"{s.sample_font} -> {s.installed_font}" for s in template.font_substitutions if s.substituted]
    if subs:
        out_con.print(f"[{CYAN}]Font substitutions:[/] {', '.join(subs)}")

    all_warns = list(dict.fromkeys([*template.warnings, *extra_warnings]))
    if all_warns:
        out_con.print(
            Panel(
                "\n".join(f"• {w}" for w in all_warns),
                title=f"[bold {YELLOW}]⚠ Layout Warnings & Adjustments[/]",
                border_style=YELLOW,
                padding=(0, 2),
            )
        )

    if yes:
        return True

    reader = input_fn or (
        builtins.input
        if (builtins.input is not _ORIG_INPUT or (sys.stdin is not None and sys.stdin.isatty()))
        else None
    )
    if os.environ.get("SPARK_NON_INTERACTIVE") == "1" and input_fn is None and builtins.input is _ORIG_INPUT:
        reader = None
    if reader is None:
        raise ValueError("Document layout approval cancelled (non-interactive).")

    try:
        ans = (reader("Build layout-cloned document with this plan? [y/n]: ") or "n").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = "n"
    if ans not in ("y", "yes"):
        raise ValueError("Document layout clone cancelled by user.")
    return True


def _hex_to_rgb(hex_color: str) -> RGBColor:
    s = (hex_color or "#000000").lstrip("#")
    if len(s) != 6:
        return RGBColor(0, 0, 0)
    try:
        return RGBColor(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except Exception:
        return RGBColor(0, 0, 0)


def _docx_align(align: str) -> WD_ALIGN_PARAGRAPH:
    return {
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    }.get(align, WD_ALIGN_PARAGRAPH.LEFT)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    hex_clean = fill_hex.lstrip("#")
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_clean}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def _set_table_borders(table: Any, *, borderless: bool = False) -> None:
    val = "none" if borderless else "single"
    sz = "0" if borderless else "4"
    col = "auto" if borderless else "666666"
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{col}"/>'
        f'<w:left w:val="{val}" w:sz="{sz}" w:space="0" w:color="{col}"/>'
        f'<w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{col}"/>'
        f'<w:right w:val="{val}" w:sz="{sz}" w:space="0" w:color="{col}"/>'
        f'<w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{col}"/>'
        f'<w:insideV w:val="{val}" w:sz="{sz}" w:space="0" w:color="{col}"/>'
        f"</w:tblBorders>"
    )
    table._tbl.tblPr.append(borders)


def _render_block_into_container(
    container: Any,
    mb: MappedRoleBlock,
    *,
    font_delta_pt: float = 0.0,
    spacing_scale: float = 1.0,
) -> None:
    sl = mb.slot
    if sl.image_asset is not None:
        img_p = Path(sl.image_asset.image_path)
        if img_p.exists():
            par = container.add_paragraph()
            par.alignment = _docx_align(sl.alignment)
            par.paragraph_format.space_before = Pt(0)
            par.paragraph_format.space_after = Pt(round(sl.space_after_pt * spacing_scale, 1))
            par.add_run().add_picture(str(img_p), width=Inches(min(6.5, sl.image_asset.width_pt / 72.0)))
        return

    if sl.table_spec is not None:
        tspec = sl.table_spec
        rows_txt = mb.user_table if mb.user_table else [
            [
                (
                    f"[COL {c + 1}]"
                    if r == 0
                    else f"[CELL {r},{c + 1}]"
                )
                for c in range(tspec.cols)
            ]
            for r in range(tspec.rows)
        ]
        nrows = max(1, len(rows_txt))
        ncols = max(1, max((len(r) for r in rows_txt), default=tspec.cols))
        tbl = container.add_table(rows=nrows, cols=ncols)
        _set_table_borders(tbl, borderless=not tspec.has_borders)
        for r_i, row in enumerate(rows_txt):
            for c_i in range(ncols):
                cell = tbl.cell(r_i, c_i)
                cell.text = ""
                par = cell.paragraphs[0]
                par.paragraph_format.space_before = Pt(2)
                par.paragraph_format.space_after = Pt(2)
                val = row[c_i] if c_i < len(row) else ""
                run = par.add_run(val)
                run.font.name = sl.installed_font
                run.font.size = Pt(max(7.5, sl.size + font_delta_pt))
                run.bold = (r_i == 0)
                if r_i == 0:
                    _set_cell_shading(cell, "#eef2f7")
        return

    if mb.action == "drop" or not mb.user_text.strip():
        return

    par = container.add_paragraph()
    if sl.role == "bullet":
        try:
            par.style = "List Bullet"
        except Exception:
            pass
    par.alignment = _docx_align(sl.alignment)
    par.paragraph_format.space_before = Pt(round(sl.space_before_pt * spacing_scale, 1))
    par.paragraph_format.space_after = Pt(round(sl.space_after_pt * spacing_scale, 1))
    par.paragraph_format.line_spacing = sl.line_spacing
    run = par.add_run(mb.user_text.strip())
    run.font.name = sl.installed_font
    run.font.size = Pt(max(7.5, sl.size + font_delta_pt))
    run.bold = sl.bold or sl.role in ("title", "heading")
    run.italic = sl.italic
    run.underline = sl.underline
    run.font.color.rgb = _hex_to_rgb(sl.color)


def build_docx_from_layout(
    template: LayoutTemplate,
    mapped: list[MappedRoleBlock],
    out_docx: Path,
    *,
    margin_scale: float = 1.0,
    spacing_scale: float = 1.0,
    font_delta_pt: float = 0.0,
) -> Path:
    """Build a NEW .docx approximating the sample PDF's geometry, styling, tables, and images."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(template.width_pt / 72.0)
    sec.page_height = Inches(template.height_pt / 72.0)
    sec.top_margin = Inches(max(0.3, (template.margins_pt.get("top", 54.0) * margin_scale) / 72.0))
    sec.bottom_margin = Inches(max(0.3, (template.margins_pt.get("bottom", 54.0) * margin_scale) / 72.0))
    sec.left_margin = Inches(max(0.35, (template.margins_pt.get("left", 54.0) * margin_scale) / 72.0))
    sec.right_margin = Inches(max(0.35, (template.margins_pt.get("right", 54.0) * margin_scale) / 72.0))

    if template.headers:
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        hr = hp.add_run(" | ".join(template.headers[:2]))
        hr.font.size = Pt(9)
        hr.font.name = resolve_font_fc_match(template.body_font)[1]
    if template.footers:
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run(" | ".join(template.footers[:2]))
        fr.font.size = Pt(9)
        fr.font.name = resolve_font_fc_match(template.body_font)[1]

    # Group adjacent side-by-side 2-column blocks (col_group 1 + 2) cleanly into a borderless 2-col table
    i = 0
    active_items = [mb for mb in mapped if mb.action != "drop"]
    while i < len(active_items):
        mb = active_items[i]
        if mb.slot.col_group in (1, 2):
            col1_blocks: list[MappedRoleBlock] = []
            col2_blocks: list[MappedRoleBlock] = []
            while i < len(active_items) and active_items[i].slot.col_group in (1, 2):
                if active_items[i].slot.col_group == 1:
                    col1_blocks.append(active_items[i])
                else:
                    col2_blocks.append(active_items[i])
                i += 1
            col_tbl = doc.add_table(rows=1, cols=2)
            _set_table_borders(col_tbl, borderless=True)
            for idx_col, bucket in enumerate((col1_blocks, col2_blocks)):
                cell = col_tbl.cell(0, idx_col)
                # Remove default empty first paragraph cleanly after populating if possible
                for b_item in bucket:
                    _render_block_into_container(
                        cell,
                        b_item,
                        font_delta_pt=font_delta_pt,
                        spacing_scale=spacing_scale,
                    )
                if len(cell.paragraphs) > 1 and not cell.paragraphs[0].text.strip():
                    p0 = cell.paragraphs[0]._element
                    p0.getparent().remove(p0)
            continue

        _render_block_into_container(
            doc,
            mb,
            font_delta_pt=font_delta_pt,
            spacing_scale=spacing_scale,
        )
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return out_docx


async def clone_pdf_document_layout(
    *,
    ref: str | Path,
    content: str | Path,
    out: Optional[str | Path] = None,
    preview: bool = False,
    yes: bool = False,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> LayoutCloneResult:
    """Clone a sample document PDF into a NEW .docx/.pdf and auto-tune visual fidelity up to 3 rounds."""
    out_con = console or create_console()
    cfg = config or load_config()
    safe_ref = resolve_office_input(ref, action="pdf_layout_ref")
    an = analyze_pdf(safe_ref)
    assets_dir = Path(tempfile.mkdtemp(prefix="spark_pdfx_layout_"))

    try:
        template = extract_layout_template(safe_ref, assets_dir=assets_dir, analysis=an)
        mapped, adj_warns, content_src = await map_user_content_to_roles(template, content, provider=provider)
        approve_layout_clone(
            template,
            mapped,
            adj_warns,
            yes=yes,
            console=out_con,
            input_fn=input_fn,
        )

        # Output targets
        if out is not None and str(out).strip():
            out_docx = resolve_office_output(
                content_src or safe_ref,
                out,
                default_suffix="-layout",
                new_ext=".docx",
                action="pdf_layout_docx",
            )
        else:
            anchor = content_src if content_src is not None else safe_ref
            out_docx = resolve_office_output(
                anchor,
                None,
                default_suffix="-layout",
                new_ext=".docx",
                action="pdf_layout_docx",
            )

        out_pdf_final = out_docx.with_suffix(".pdf")
        if out_pdf_final.exists():
            out_pdf_final = resolve_pdf_fill_output(
                safe_ref,
                content_src=content_src,
                out=None,
                default_suffix="-layout",
                input_fn=input_fn,
            )

        lo_available = bool(shutil.which("libreoffice") or shutil.which("soffice"))
        tuning_schedule = [
            (1.0, 1.0, 0.0),    # Round 0: exact extracted geometry
            (1.0, 0.90, 0.0),   # Round 1: tighter vertical rhythm
            (0.92, 0.85, -0.5), # Round 2: slightly wider body + smaller font if dense
            (1.06, 1.12, 0.5),  # Round 3: airier spacing if sparse
        ]

        best_score = -1.0
        best_rep: Optional[FidelityReport] = None
        best_docx_bytes: Optional[bytes] = None
        best_pdf_bytes: Optional[bytes] = None
        best_round = 0
        rounds_run = 0

        if lo_available:
            td = out_docx.parent / f".spark_tune_{uuid.uuid4().hex[:6]}"
            td.mkdir(parents=True, exist_ok=True)
            try:
                for r_idx, (m_sc, s_sc, f_d) in enumerate(tuning_schedule):
                    cand_docx = td / f"round_{r_idx}.docx"
                    cand_pdf = td / f"round_{r_idx}.pdf"
                    build_docx_from_layout(
                        template,
                        mapped,
                        cand_docx,
                        margin_scale=m_sc,
                        spacing_scale=s_sc,
                        font_delta_pt=f_d,
                    )
                    try:
                        convert_with_libreoffice(cand_docx, "pdf", cand_pdf)
                    except Exception:
                        break
                    rounds_run += 1
                    rep = score_pdf_layout_fidelity(safe_ref, cand_pdf, sample_analysis=an)
                    if rep.combined_score > best_score:
                        best_score = rep.combined_score
                        best_rep = rep
                        best_round = r_idx
                        best_docx_bytes = cand_docx.read_bytes()
                        best_pdf_bytes = cand_pdf.read_bytes()
                    # Stop early if score is already very strong after round 0/1
                    if rep.combined_score >= 0.92:
                        break
            finally:
                shutil.rmtree(td, ignore_errors=True)

            if best_docx_bytes is not None:
                out_docx.parent.mkdir(parents=True, exist_ok=True)
                out_docx.write_bytes(best_docx_bytes)
            else:
                build_docx_from_layout(template, mapped, out_docx)

            if best_pdf_bytes is not None:
                out_pdf_final.parent.mkdir(parents=True, exist_ok=True)
                out_pdf_final.write_bytes(best_pdf_bytes)
        else:
            build_docx_from_layout(template, mapped, out_docx)
            best_rep = FidelityReport(
                ssim=0.0,
                bbox_iou=0.0,
                combined_score=0.0,
                sample_pages=template.page_count,
                result_pages=template.page_count,
                warnings=["LibreOffice is unavailable; skipped rendered PDF fidelity loop."],
            )
            best_score = 0.0

        assert best_rep is not None
        save_output_mirror(out_docx, category="documents")
        if out_pdf_final.exists():
            save_output_mirror(out_pdf_final, category="documents")

        ensure_spark_home()
        run_tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        out_vis_dir = get_spark_home() / "outputs" / "pdf-fill" / run_tag
        out_vis_dir.mkdir(parents=True, exist_ok=True)

        side_by_side_str = ""
        preview_imgs: list[str] = []
        if out_pdf_final.exists():
            rep_final = score_pdf_layout_fidelity(
                safe_ref,
                out_pdf_final,
                sample_analysis=an,
                side_by_side_out=out_vis_dir / "side_by_side.png",
            )
            best_rep = rep_final
            side_by_side_str = rep_final.side_by_side_path
            if preview:
                _, pimgs = render_pdf_previews(out_pdf_final, run_id=run_tag, dpi=100)
                preview_imgs = [str(p) for p in pimgs]

        all_warnings = list(dict.fromkeys([*template.warnings, *adj_warns, *best_rep.warnings]))
        below_thresh = bool(out_pdf_final.exists() and best_rep.combined_score < cfg.pdf_fidelity_warn)
        if below_thresh:
            all_warnings.append(
                f"Layout fidelity {best_rep.combined_score:.2f} is below threshold {cfg.pdf_fidelity_warn:.2f}."
            )

        out_con.print(
            Panel(
                f"[bold {GREEN}]✔ Layout-cloned document built:[/] {out_docx}\n"
                + (f"[bold {CYAN}]Rendered PDF:[/] {out_pdf_final}\n" if out_pdf_final.exists() else "")
                + f"[bold {CYAN}]Visual Fidelity Score:[/] {best_rep.combined_score:.3f} "
                f"(SSIM={best_rep.ssim:.3f}, BBox IoU={best_rep.bbox_iou:.3f}, best round={best_round}/{max(1, rounds_run)})\n"
                + (f"[bold {CYAN}]Side-by-side PNG:[/] {side_by_side_str}\n" if side_by_side_str else "")
                + (f"[yellow]⚠ Warnings:[/] {'; '.join(all_warnings)}" if all_warnings else ""),
                title=f"[bold {YELLOW}]⚡ Document Layout Clone Complete[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )

        log_audit_event(
            "office",
            f"pdf_layout_clone({safe_ref} -> {out_docx})",
            "CAUTION",
            "allowed",
            f"score={best_rep.combined_score}, rounds={rounds_run}",
        )
        return LayoutCloneResult(
            docx_path=str(out_docx),
            pdf_path=str(out_pdf_final) if out_pdf_final.exists() else "",
            fidelity_score=best_rep.combined_score,
            ssim=best_rep.ssim,
            bbox_iou=best_rep.bbox_iou,
            rounds_run=rounds_run,
            best_round=best_round,
            side_by_side_path=side_by_side_str,
            preview_images=preview_imgs,
            preview_dir=str(out_vis_dir) if (side_by_side_str or preview_imgs) else "",
            font_substitutions=template.font_substitutions,
            warnings=all_warnings,
            below_threshold=below_thresh,
        )
    finally:
        shutil.rmtree(assets_dir, ignore_errors=True)
