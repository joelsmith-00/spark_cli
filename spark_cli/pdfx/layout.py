"""PDF document & two-column research paper layout cloning (.docx + .pdf) with fidelity tuning (Stage 15B/15C)."""

from __future__ import annotations

import asyncio
import builtins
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
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.cleanup import record_created_item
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
    "authors",
    "affiliations",
    "abstract",
    "keywords",
    "heading",
    "subheading",
    "paragraph",
    "bullet",
    "table_cell",
    "caption",
    "figure_frame",
    "signature",
    "date_line",
    "reference",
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
_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?\.?\s*\d+|table\s+[ivx\d]+|chart\s+\d+|exhibit\s+\d+)\b", re.I)
_SIGNATURE_RE = re.compile(
    r"^(?:yours\s+(?:sincerely|faithfully|truly|respectfully)|sincerely|regards|signed|authorized\s+signature)\b",
    re.I,
)
_ROMAN_HEADING_RE = re.compile(r"^(?:[IVX]+)\.\s+[A-Za-z]")
_SUB_HEADING_RE = re.compile(r"^[A-Z]\.\s+[A-Za-z]")
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+[A-Z]")
_ABSTRACT_RE = re.compile(r"^abstract\s*[—:\-\.]?", re.I)
_KEYWORDS_RE = re.compile(r"^(?:index\s+terms|keywords?)\s*[—:\-\.]?", re.I)
_REF_ENTRY_RE = re.compile(r"^\[\d+\]\s+")
_HIGHLIGHT_PLACEHOLDER_RE = re.compile(r"(\[(?:Add|INSERT|MISSING|TODO)[^\]]*\])", re.I)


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
    full_width: bool = False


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
    caption: str = ""
    full_width: bool = False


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
    small_caps: bool = False
    color: str = "#000000"
    alignment: Literal["left", "center", "right", "justify"] = "left"
    space_before_pt: float = 0.0
    space_after_pt: float = 6.0
    line_spacing: float = 1.15
    first_line_indent_pt: float = 0.0
    col_group: int = 0  # 0 = full width, 1 = left col, 2 = right col
    in_title_block: bool = False
    fig_num: int = 0
    caption_text: str = ""
    table_spec: Optional[ExtractedTableSpec] = None
    image_asset: Optional[ExtractedImageAsset] = None


class LayoutTemplate(BaseModel):
    """Full extracted visual layout representation of a sample document or research paper PDF."""

    source_path: str
    page_count: int
    width_pt: float
    height_pt: float
    orientation: Literal["portrait", "landscape"] = "portrait"
    margins_pt: dict[str, float]
    columns: int = 1
    col_width_pt: float = 0.0
    col_gap_pt: float = 18.0
    title_block_bottom_pt: float = 0.0
    columns_balanced: bool = False
    is_two_column_paper: bool = False
    body_font: str = "Helvetica"
    body_size: float = 11.0
    title_size: float = 24.0
    heading_size: float = 11.0
    heading_centered: bool = True
    subheading_size: float = 10.5
    subheading_italic: bool = True
    abstract_bold_italic: bool = True
    ref_size: float = 8.5
    line_spacing: float = 1.12
    para_indent_pt: float = 10.0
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
    user_caption: str = ""
    user_table: Optional[list[list[str]]] = None
    action: Literal["fill", "blank_frame", "repeat", "drop", "placeholder"] = "fill"


class LayoutCloneResult(BaseModel):
    """Final output summary for Stage 15B/15C document layout cloning."""

    docx_path: str
    pdf_path: str = ""
    fidelity_score: float
    ssim: float
    bbox_iou: float
    aspect_scores: dict[str, float] = Field(default_factory=dict)
    weak_aspects: list[str] = Field(default_factory=list)
    rounds_run: int
    best_round: int
    side_by_side_path: str = ""
    preview_images: list[str] = Field(default_factory=list)
    preview_dir: str = ""
    font_substitutions: list[FontSubstitution] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    below_threshold: bool = False
    is_two_column_paper: bool = False
    google_doc_url: str = ""


@lru_cache(maxsize=64)
def resolve_font_fc_match(pdf_font: str) -> tuple[str, str, bool]:
    """Map a PDF font name cleanly to an installed local font via `fc-match` (preferring Liberation Serif / Nimbus Roman for Times)."""
    raw = str(pdf_font or "Helvetica").split("+")[-1].strip() or "Helvetica"
    base = re.sub(r"[-,](?:Bold|Italic|Oblique|Regular|Medium|SemiBold|Light|PSMT|MT).*$", "", raw, flags=re.I).strip() or raw
    low_b = base.lower()

    # Times variants explicitly check Times New Roman -> Liberation Serif / Nimbus Roman
    if "times" in low_b:
        fc_bin = shutil.which("fc-match")
        if fc_bin:
            for query in ("Times New Roman", "Times"):
                try:
                    out = subprocess.check_output(
                        [fc_bin, "-f", "%{family}", query],
                        shell=False,
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=3,
                    ).strip()
                    fam = out.split(",")[0].strip() if out else ""
                    if fam in ("Liberation Serif", "Nimbus Roman"):
                        return raw, fam, (fam.lower() != low_b)
                except Exception:
                    pass
        return raw, "Liberation Serif", True

    fallback_map = {
        "helvetica": "Nimbus Sans",
        "arial": "Liberation Sans",
        "courier": "Nimbus Mono PS",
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
                return raw, fam, (fam.lower() != low_b)
        except Exception:
            pass
    installed = fallback_map.get(low_b, base)
    return raw, installed, (installed.lower() != low_b)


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
    sample_norms = {re.sub(r"\s+", " ", s.lower()).strip() for s in sample_sentences if len(s.strip()) >= 20}
    out_parts: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        norm = re.sub(r"\s+", " ", sent.lower()).strip()
        if norm and norm in sample_norms:
            continue
        out_parts.append(sent)
    return " ".join(out_parts).strip()


def _detect_two_col_geometry(an: PdfAnalysis) -> tuple[bool, float, float, float, bool]:
    """Detect IEEE-style 2-column paper geometry: (is_paper, col_w_pt, col_gap_pt, title_bottom_y, balanced)."""
    if not an.pages:
        return False, 0.0, 18.0, 0.0, False

    pg0 = an.pages[0]
    pw, ph = pg0.width_pt, pg0.height_pt

    # Gather body blocks split into left/right vs full-width across pages
    def _split_lr_cols(pg_obj: Any) -> tuple[list[TextBlockInfo], list[TextBlockInfo]]:
        lb: list[TextBlockInfo] = []
        rb: list[TextBlockInfo] = []
        p_w = pg_obj.width_pt
        for blk in pg_obj.blocks:
            bw = blk.bbox[2] - blk.bbox[0]
            if bw >= p_w * 0.46:
                continue
            # Require column blocks to stay cleanly inside their half of the page (ignores centered title/author lines)
            if blk.bbox[2] <= p_w * 0.51:
                lb.append(blk)
            elif blk.bbox[0] >= p_w * 0.49:
                rb.append(blk)
        return lb, rb

    left_blocks, right_blocks = _split_lr_cols(pg0)
    full_top_blocks: list[TextBlockInfo] = []

    has_two_col = len(left_blocks) >= 2 and len(right_blocks) >= 2
    # Check across page 2+ as well if page 1 had full-width intro
    if not has_two_col and len(an.pages) > 1:
        for pg in an.pages[1:]:
            lb, rb = _split_lr_cols(pg)
            if len(lb) >= 2 and len(rb) >= 2:
                has_two_col = True
                left_blocks, right_blocks = lb, rb
                break

    if not has_two_col:
        return False, 0.0, 18.0, 0.0, False

    l_x0 = min(b.bbox[0] for b in left_blocks)
    l_x1 = max(b.bbox[2] for b in left_blocks)
    r_x0 = min(b.bbox[0] for b in right_blocks)
    r_x1 = max(b.bbox[2] for b in right_blocks)
    col_gap = max(10.0, min(42.0, round(r_x0 - l_x1, 1)))
    col_w = round(((l_x1 - l_x0) + (r_x1 - r_x0)) / 2.0, 1)

    first_col_y = min(min(b.bbox[1] for b in left_blocks), min(b.bbox[1] for b in right_blocks))
    for blk in pg0.blocks:
        if blk.bbox[3] <= first_col_y + 4.0 and not blk.is_header:
            full_top_blocks.append(blk)
    title_bottom_y = max((b.bbox[3] for b in full_top_blocks), default=min(ph * 0.25, first_col_y))

    # Last page column balance check
    last_pg = an.pages[-1]
    l_last = [b.bbox[3] for b in last_pg.blocks if (b.bbox[2] - b.bbox[0]) < last_pg.width_pt * 0.47 and (b.bbox[0] + b.bbox[2]) / 2.0 < last_pg.width_pt * 0.49]
    r_last = [b.bbox[3] for b in last_pg.blocks if (b.bbox[2] - b.bbox[0]) < last_pg.width_pt * 0.47 and (b.bbox[0] + b.bbox[2]) / 2.0 > last_pg.width_pt * 0.51]
    balanced = bool(l_last and r_last and abs(max(l_last) - max(r_last)) <= 40.0)

    # Academic/paper cues: Roman headings, Abstract, Index Terms, [1] Refs, or full-width title block above 2 cols
    all_raw = "\n".join(p.raw_text for p in an.pages)
    paper_cues = (
        len(full_top_blocks) >= 1
        or bool(re.search(r"\b(?:abstract|references|introduction)\b", all_raw, re.I))
        or bool(re.search(r"^\s*(?:I\.|II\.|\[\d+\])\s+", all_raw, re.M))
    )
    return paper_cues, col_w, col_gap, round(title_bottom_y, 1), balanced


def _assign_block_role(
    blk: TextBlockInfo,
    *,
    body_size: float,
    page_height: float,
    seen_title: bool,
    is_paper: bool = False,
    title_block_bottom_y: float = 0.0,
    in_references: bool = False,
) -> RoleName:
    txt = blk.text.strip()
    if blk.is_header:
        return "header"
    if blk.is_footer:
        return "footer"
    if _CAPTION_RE.match(txt):
        return "caption"
    if _ABSTRACT_RE.match(txt):
        return "abstract"
    if _KEYWORDS_RE.match(txt):
        return "keywords"
    if in_references or _REF_ENTRY_RE.match(txt):
        return "reference"
    if re.match(r"^references$", txt, re.I):
        return "heading"

    if is_paper and blk.page == 1 and title_block_bottom_y > 0 and blk.bbox[3] <= title_block_bottom_y + 4.0:
        if not seen_title and (blk.size >= body_size + 3.0 or blk.bold or blk.alignment == "center"):
            return "title"
        if seen_title:
            # Authors vs affiliations heuristic
            if any(w in txt.lower() for w in ("university", "institute", "dept", "department", "college", "@", "school", "engineering")):
                return "affiliations"
            return "authors"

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

    if _ROMAN_HEADING_RE.match(txt) and "\n" not in txt and (blk.bold or blk.size >= body_size + 0.5 or txt.isupper()):
        return "heading"

    if _SUB_HEADING_RE.match(txt) and len(txt) <= 90 and "\n" not in txt and (blk.italic or not txt.isupper()) and (blk.italic or blk.bold or blk.size >= body_size):
        return "subheading"

    is_sym_bullet = bool(re.match(r"^[•\-*]\s+", txt))
    if not is_sym_bullet and (
        _ROMAN_HEADING_RE.match(txt)
        or blk.size >= body_size + 1.2
        or (blk.bold and len(txt) <= 85 and not txt.endswith("."))
        or (_NUMBERED_HEADING_RE.match(txt) and (blk.bold or blk.size >= body_size + 0.5 or len(txt) <= 60))
        or (txt.isupper() and 4 <= len(txt) <= 60)
    ) and "\n" not in txt:
        return "heading"

    if blk.is_bullet:
        return "bullet"
    if not is_paper and blk.bbox[1] >= page_height * 0.72 and len(txt.splitlines()) <= 2 and len(txt) <= 45 and blk.bold:
        return "signature"
    return "paragraph"


def extract_layout_template(
    pdf_path: str | Path,
    *,
    assets_dir: Optional[Path] = None,
    analysis: Optional[PdfAnalysis] = None,
) -> LayoutTemplate:
    """Analyze sample PDF (including IEEE two-column papers) into styled roles, tables, and figure slots."""
    safe_pdf = resolve_office_input(pdf_path, action="pdf_layout_extract")
    an = analysis or analyze_pdf(safe_pdf)
    p0 = an.pages[0]
    warnings = list(an.warnings)

    if an.fields:
        warnings.append("Interactive form fields detected in document PDF; fields are approximated as static text slots.")

    is_paper, col_w_pt, col_gap_pt, title_bottom_y, cols_balanced = _detect_two_col_geometry(an)

    asset_root = assets_dir or Path(tempfile.mkdtemp(prefix="spark_pdfx_assets_"))
    asset_root.mkdir(parents=True, exist_ok=True)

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
                for dr in pg.get_drawings() or []:
                    items = dr.get("items", [])
                    if len(items) == 1 and items[0][0] == "l":
                        p1, p2 = items[0][1], items[0][2]
                        if abs(float(p1.y) - float(p2.y)) <= 1.5 and abs(float(p2.x) - float(p1.x)) >= 20.0:
                            underline_boxes_by_page.setdefault(pg_idx, []).append(
                                (min(float(p1.x), float(p2.x)), float(p1.y) - 4.0, max(float(p1.x), float(p2.x)), float(p1.y) + 2.0)
                            )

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
                        w_im = max(16.0, x1 - x0)
                        cx = (x0 + x1) / 2.0
                        align: Literal["left", "center", "right"] = "left"
                        if abs(cx - pw / 2.0) <= pw * 0.12:
                            align = "center"
                        elif x0 > pw * 0.55:
                            align = "right"
                        is_full = bool(is_paper and col_w_pt > 0 and w_im > col_w_pt * 1.28)
                        extracted_imgs_by_page.setdefault(pg_idx, []).append(
                            ExtractedImageAsset(
                                page=pg_idx,
                                bbox=im_info.bbox,
                                width_pt=w_im,
                                height_pt=max(16.0, y1 - y0),
                                alignment=align,
                                image_path=str(out_img),
                                xref=im_info.xref,
                                full_width=is_full,
                            )
                        )
                    except Exception:
                        warnings.append(f"Image xref={im_info.xref} on page {pg_idx} could not be extracted.")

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
                            is_full_t = bool(is_paper and col_w_pt > 0 and (tb_raw[2] - tb_raw[0]) > col_w_pt * 1.28)
                            extracted_tables_by_page.setdefault(pg_idx, []).append(
                                ExtractedTableSpec(
                                    page=pg_idx,
                                    bbox=tb_raw,  # type: ignore[arg-type]
                                    rows=nrows,
                                    cols=ncols,
                                    cells=cells_spec,
                                    has_borders=True,
                                    full_width=is_full_t,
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
    in_references = False
    fig_counter = 0
    max_cols = 2 if is_paper else max((pg.columns for pg in an.pages), default=1)
    title_sz = 24.0 if is_paper else an.body_font_size + 4.0
    heading_sz = an.body_font_size + 1.0
    heading_centered = True if is_paper else False
    subhead_sz = an.body_font_size
    subhead_italic = True
    abstract_bi = True
    ref_sz = max(8.0, an.body_font_size - 1.5)
    body_indent = 10.0 if is_paper else 0.0
    body_line_sp = 1.12 if is_paper else 1.15

    # Estimate line spacing & paragraph indent from body spans/lines when available
    line_ratios: list[float] = []
    indents: list[float] = []
    for pg in an.pages:
        for blk in pg.blocks:
            if blk.spans and len(blk.spans) >= 2 and not blk.is_header and not blk.is_footer:
                ys = sorted({round(sp.bbox[1], 1) for sp in blk.spans})
                if len(ys) >= 2:
                    dy = ys[1] - ys[0]
                    if 6.0 <= dy <= blk.size * 2.2:
                        line_ratios.append(dy / max(6.0, blk.size))
                # Estimate first-line indent vs second-line x0
                line0_x = min((sp.bbox[0] for sp in blk.spans if abs(sp.bbox[1] - ys[0]) < 2.0), default=0.0)
                if len(ys) >= 2:
                    line1_x = min((sp.bbox[0] for sp in blk.spans if abs(sp.bbox[1] - ys[1]) < 2.0), default=0.0)
                    if 4.0 <= (line0_x - line1_x) <= 28.0:
                        indents.append(line0_x - line1_x)
    if line_ratios:
        body_line_sp = round(max(1.0, min(1.5, sum(line_ratios) / len(line_ratios))), 2)
    if indents:
        body_indent = round(sum(indents) / len(indents), 1)

    for pg in an.pages:
        t_boxes = table_bboxes_by_page.get(pg.page_num, [])
        items_on_page: list[tuple[int, float, float, LayoutRoleBlock]] = []

        # Reading order for 2-column pages: column 0 (title block on p1) first, then left column top-to-bottom, then right column top-to-bottom
        def _col_order_bucket(bbox: BBox) -> int:
            if not is_paper:
                return 0
            if pg.page_num == 1 and bbox[3] <= title_bottom_y + 4.0:
                return 0
            cx = (bbox[0] + bbox[2]) / 2.0
            bw = bbox[2] - bbox[0]
            if bw > col_w_pt * 1.28:
                return 1
            return 1 if cx < pg.width_pt * 0.50 else 2

        for idx_im, im in enumerate(extracted_imgs_by_page.get(pg.page_num, [])):
            fig_counter += 1
            col_b = _col_order_bucket(im.bbox)
            blk = LayoutRoleBlock(
                block_id=f"p{pg.page_num}_img_{idx_im}",
                page=pg.page_num,
                role="figure_frame",
                bbox=im.bbox,
                font=an.body_font,
                installed_font=_font_sub(an.body_font),
                size=max(8.5, an.body_font_size - 1.0),
                alignment="center" if im.full_width else im.alignment,
                fig_num=fig_counter,
                col_group=0 if im.full_width else col_b,
                in_title_block=bool(pg.page_num == 1 and title_bottom_y > 0 and im.bbox[3] <= title_bottom_y + 4.0),
                image_asset=im,
                space_after_pt=4.0,
            )
            items_on_page.append((col_b, im.bbox[1], im.bbox[0], blk))

        for idx_tb, tbl in enumerate(extracted_tables_by_page.get(pg.page_num, [])):
            for cell in tbl.cells:
                sample_sentences.extend(_extract_sentences(cell.text))
            col_b = _col_order_bucket(tbl.bbox)
            blk = LayoutRoleBlock(
                block_id=f"p{pg.page_num}_tbl_{idx_tb}",
                page=pg.page_num,
                role="table_cell",
                bbox=tbl.bbox,
                font=an.body_font,
                installed_font=_font_sub(an.body_font),
                size=max(8.5, an.body_font_size - 1.0),
                col_group=0 if tbl.full_width else col_b,
                in_title_block=bool(pg.page_num == 1 and title_bottom_y > 0 and tbl.bbox[3] <= title_bottom_y + 4.0),
                table_spec=tbl,
                space_after_pt=8.0,
            )
            items_on_page.append((col_b, tbl.bbox[1], tbl.bbox[0], blk))

        non_table_blocks: list[TextBlockInfo] = []
        for tb in pg.blocks:
            if any(_rects_overlap(tb.bbox, tbx, pad=-2.0) for tbx in t_boxes):
                continue
            sample_sentences.extend(_extract_sentences(tb.text))
            if tb.is_header or tb.is_footer:
                continue
            # Split merged title-block spans when font size/style shifts cleanly across lines
            if (
                is_paper
                and pg.page_num == 1
                and tb.bbox[3] <= title_bottom_y + 4.0
                and len(tb.spans) >= 2
            ):
                groups: list[list[Any]] = []
                for sp in tb.spans:
                    if not sp.text.strip():
                        continue
                    if groups and abs(sp.size - groups[-1][-1].size) < 1.2 and sp.bold == groups[-1][-1].bold and sp.italic == groups[-1][-1].italic:
                        groups[-1].append(sp)
                    else:
                        groups.append([sp])
                if len(groups) > 1:
                    for grp in groups:
                        g_txt = " ".join(s.text.strip() for s in grp if s.text.strip()).strip()
                        if not g_txt:
                            continue
                        non_table_blocks.append(
                            TextBlockInfo(
                                page=tb.page,
                                text=g_txt,
                                bbox=(
                                    min(s.bbox[0] for s in grp),
                                    min(s.bbox[1] for s in grp),
                                    max(s.bbox[2] for s in grp),
                                    max(s.bbox[3] for s in grp),
                                ),
                                font=grp[0].font,
                                size=grp[0].size,
                                bold=grp[0].bold,
                                italic=grp[0].italic,
                                color=grp[0].color,
                                alignment="center",
                                spans=grp,
                            )
                        )
                    continue
            non_table_blocks.append(tb)

        non_table_blocks.sort(key=lambda b: (_col_order_bucket(b.bbox), round(b.bbox[1], 1), b.bbox[0]))
        for bi, tb in enumerate(non_table_blocks):
            role = _assign_block_role(
                tb,
                body_size=an.body_font_size,
                page_height=pg.height_pt,
                seen_title=seen_title,
                is_paper=is_paper,
                title_block_bottom_y=title_bottom_y,
                in_references=in_references,
            )
            if role == "title":
                seen_title = True
                title_sz = tb.size
            elif role == "heading":
                heading_sz = tb.size
                heading_centered = (tb.alignment == "center" or is_paper)
                if "reference" in tb.text.lower():
                    in_references = True
            elif role == "subheading":
                subhead_sz = tb.size
                subhead_italic = tb.italic
            elif role == "abstract":
                abstract_bi = tb.bold or tb.italic
            elif role == "reference":
                ref_sz = tb.size

            has_ul = any(
                _rects_overlap((tb.bbox[0], tb.bbox[3] - 2.0, tb.bbox[2], tb.bbox[3] + 5.0), ulb)
                for ulb in underline_boxes_by_page.get(pg.page_num, [])
            )
            space_after = 5.0
            if bi + 1 < len(non_table_blocks) and _col_order_bucket(non_table_blocks[bi + 1].bbox) == _col_order_bucket(tb.bbox):
                gap = max(0.0, non_table_blocks[bi + 1].bbox[1] - tb.bbox[3])
                if gap < 36.0:
                    space_after = round(min(18.0, max(2.0, gap)), 1)

            in_tb = bool(is_paper and pg.page_num == 1 and title_bottom_y > 0 and tb.bbox[3] <= title_bottom_y + 4.0)
            col_b = _col_order_bucket(tb.bbox)
            col_grp = 0
            if not is_paper and pg.columns >= 2 and (tb.bbox[2] - tb.bbox[0]) < pg.width_pt * 0.48:
                col_grp = 1 if ((tb.bbox[0] + tb.bbox[2]) / 2.0) < pg.width_pt * 0.50 else 2
            elif is_paper:
                col_grp = 0 if in_tb else col_b

            # Attach figure caption onto the immediately preceding figure frame in the same column if detected
            if role == "caption" and items_on_page and re.match(r"^fig", tb.text.strip(), re.I):
                prev_figs = [it[3] for it in items_on_page if it[3].role == "figure_frame" and not it[3].caption_text]
                if prev_figs:
                    prev_figs[-1].caption_text = tb.text.strip()
                    continue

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
                alignment="justify"
                if (is_paper and role in ("paragraph", "abstract", "keywords"))
                else (
                    "center"
                    if (is_paper and role in ("title", "authors", "affiliations", "heading"))
                    else (
                        "left"
                        if (is_paper and role in ("reference", "subheading", "bullet"))
                        else tb.alignment
                    )
                ),
                space_after_pt=space_after,
                line_spacing=body_line_sp if role == "paragraph" else 1.12,
                first_line_indent_pt=body_indent if role == "paragraph" else 0.0,
                col_group=col_grp,
                in_title_block=in_tb,
            )
            items_on_page.append((col_b, tb.bbox[1], tb.bbox[0], blk))

        items_on_page.sort(key=lambda it: (it[0], round(it[1], 1), it[2]))
        slots.extend(it[3] for it in items_on_page)

    _font_sub(an.body_font)
    return LayoutTemplate(
        source_path=str(safe_pdf),
        page_count=an.page_count,
        width_pt=p0.width_pt,
        height_pt=p0.height_pt,
        orientation=p0.orientation,
        margins_pt=dict(p0.margins_pt),
        columns=max_cols,
        col_width_pt=col_w_pt,
        col_gap_pt=col_gap_pt,
        title_block_bottom_pt=title_bottom_y,
        columns_balanced=cols_balanced,
        is_two_column_paper=is_paper,
        body_font=an.body_font,
        body_size=an.body_font_size,
        title_size=title_sz,
        heading_size=heading_sz,
        heading_centered=heading_centered,
        subheading_size=subhead_sz,
        subheading_italic=subhead_italic,
        abstract_bold_italic=abstract_bi,
        ref_size=ref_sz,
        line_spacing=body_line_sp,
        para_indent_pt=body_indent,
        font_substitutions=list(subs_map.values()),
        slots=slots,
        headers=list(an.headers),
        footers=list(an.footers),
        warnings=list(dict.fromkeys(warnings)),
        sample_sentences=list(dict.fromkeys(sample_sentences)),
    )


def _parse_user_document_items(raw_text: str, *, docx_path: Optional[Path] = None) -> tuple[list[dict[str, Any]], list[list[list[str]]]]:
    """Parse user content (reports & `my_paper.txt` markers) into ordered typed items + user tables."""
    user_tables: list[list[list[str]]] = []
    if docx_path is not None and docx_path.suffix.lower() == ".docx":
        doc = Document(str(docx_path))
        for tbl in doc.tables:
            rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
            if any(any(cell for cell in r) for r in rows):
                user_tables.append(rows)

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

    items: list[dict[str, Any]] = []
    para_buf: list[str] = []
    active_section_role: Optional[str] = None

    def _flush_para() -> None:
        nonlocal active_section_role
        if para_buf:
            txt = " ".join(para_buf).strip()
            para_buf.clear()
            if txt:
                role = active_section_role or "paragraph"
                if role in ("title", "authors", "affiliations"):
                    active_section_role = None
                elif role == "paragraph":
                    if _REF_ENTRY_RE.match(txt):
                        role = "reference"
                    elif _DATE_RE.search(txt) and len(txt) <= 45:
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

        # [FIGURE n: caption] marker
        m_fig = re.match(r"^\[FIGURE\s+(\d+)\s*(?::\s*([^\]]*))?\]$", s, re.I)
        if m_fig:
            _flush_para()
            fnum = int(m_fig.group(1))
            fcap = (m_fig.group(2) or "").strip()
            items.append({"role_hint": "figure_frame", "text": fcap, "fig_num": fnum})
            continue

        # [TABLE n: caption] marker
        m_tbl = re.match(r"^\[TABLE\s+([IVX\d]+)\s*(?::\s*([^\]]*))?\]$", s, re.I)
        if m_tbl:
            _flush_para()
            tnum = m_tbl.group(1)
            tcap = (m_tbl.group(2) or "").strip()
            items.append({"role_hint": "table_caption", "text": f"TABLE {tnum}. {tcap}".strip(". "), "tbl_caption": tcap})
            continue

        # "# Title", "# Authors", "# Affiliations", "# Abstract", "# Keywords", "# References"
        m_hash_role = re.match(r"^#\s+(Title|Authors?|Affiliations?|Abstract|Keywords?|Index\s+Terms|References)\s*(?::\s*(.*))?$", s, re.I)
        if m_hash_role:
            _flush_para()
            rk = m_hash_role.group(1).lower()
            inline_v = (m_hash_role.group(2) or "").strip()
            r_map = {
                "title": "title",
                "author": "authors",
                "authors": "authors",
                "affiliation": "affiliations",
                "affiliations": "affiliations",
                "abstract": "abstract",
                "keyword": "keywords",
                "keywords": "keywords",
                "index terms": "keywords",
                "references": "references_header",
            }
            mapped_r = r_map.get(rk, "heading")
            if mapped_r == "references_header":
                items.append({"role_hint": "heading", "text": "REFERENCES"})
                active_section_role = "reference"
            elif inline_v:
                items.append({"role_hint": mapped_r, "text": inline_v})
                active_section_role = None
            else:
                active_section_role = mapped_r
            continue

        m_role = re.match(
            r"^(Title|Subtitle|Authors?|Affiliations?|Abstract|Keywords?|Heading|Date|Signature|Closing|Caption|Footer|Header)\s*:\s*(.+)$",
            s,
            re.I,
        )
        if m_role:
            _flush_para()
            rk = m_role.group(1).lower()
            r_map = {
                "date": "date_line",
                "closing": "signature",
                "author": "authors",
                "affiliation": "affiliations",
                "keyword": "keywords",
            }
            items.append({"role_hint": r_map.get(rk, rk), "text": m_role.group(2).strip()})
            active_section_role = None
            continue

        if s.startswith("### "):
            _flush_para()
            active_section_role = None
            items.append({"role_hint": "subheading", "text": s[4:].strip()})
            continue
        if s.startswith("## "):
            _flush_para()
            active_section_role = None
            htxt = s[3:].strip()
            items.append({"role_hint": "subheading" if _SUB_HEADING_RE.match(htxt) else "heading", "text": htxt})
            continue
        if s.startswith("# "):
            _flush_para()
            active_section_role = None
            htxt = s[2:].strip()
            items.append({"role_hint": "heading" if (_ROMAN_HEADING_RE.match(htxt) or _NUMBERED_HEADING_RE.match(htxt)) else "title", "text": htxt})
            continue

        if active_section_role == "reference" or _REF_ENTRY_RE.match(s):
            _flush_para()
            items.append({"role_hint": "reference", "text": s})
            continue

        if re.match(r"^[-*•]\s+", s) or (re.match(r"^\d+\.\s+", s) and active_section_role != "reference"):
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
    blank_images: bool = True,
) -> tuple[list[MappedRoleBlock], list[str], Optional[Path]]:
    """Map user content onto extracted layout role slots without inventing text or leaking sample text."""
    raw_text, _kv_slots, content_src = _read_raw_content(content_or_text)
    user_items, user_tables = _parse_user_document_items(raw_text, docx_path=content_src)
    adjustment_warnings: list[str] = []

    user_figs = [it for it in user_items if it["role_hint"] == "figure_frame"]
    user_tbl_caps = [it for it in user_items if it["role_hint"] == "table_caption"]
    non_media_items = [it for it in user_items if it["role_hint"] not in ("figure_frame", "table_caption")]

    text_slots = [sl for sl in template.slots if sl.image_asset is None and sl.table_spec is None]
    mapped_text_by_id: dict[str, str] = {}
    remaining_items = list(non_media_items)

    # Pass 1: Bind explicit structural roles deterministically first
    explicit_roles = (
        "title",
        "subtitle",
        "authors",
        "affiliations",
        "abstract",
        "keywords",
        "date_line",
        "signature",
        "heading",
        "subheading",
        "caption",
        "reference",
    )
    for sl in text_slots:
        if sl.role in explicit_roles:
            for idx, it in enumerate(remaining_items):
                if it["role_hint"] == sl.role:
                    mapped_text_by_id[sl.block_id] = _filter_sample_leakage(it["text"], template.sample_sentences)
                    remaining_items.pop(idx)
                    break

    # Pass 2: Try forced-JSON mapping ONLY for remaining unmatched slots & non-table user items
    unmapped_slots = [sl for sl in text_slots if sl.block_id not in mapped_text_by_id]
    if provider is not None and unmapped_slots and remaining_items:
        non_tbl_raw = "\n".join(ln for ln in raw_text.splitlines() if not ln.strip().startswith("|"))
        _fl, _hits, clean_user = detect_and_strip_injection(non_tbl_raw[:6000])
        slot_desc = [{"block_id": sl.block_id, "role": sl.role, "page": sl.page} for sl in unmapped_slots]
        user_desc = [{"index": i, "hint": it["role_hint"], "text": it["text"]} for i, it in enumerate(remaining_items)]
        messages = [
            {
                "role": "system",
                "content": (
                    "Assign the remaining user text blocks onto matching target block_ids by role. "
                    "Use ONLY exact text from user_blocks. Do NOT invent new facts, numbers, dates, citations, or sample text. "
                    "Leave slots omitted if no remaining user block matches."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"target_slots": slot_desc, "user_blocks": user_desc, "raw_excerpt": clean_user[:1200]}, indent=2),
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

    used_texts = {v.strip() for v in mapped_text_by_id.values() if v.strip()}
    remaining_items = [it for it in remaining_items if it["text"].strip() not in used_texts]

    # Pass 3: Positional fill for remaining paragraph/heading/bullet/reference/abstract slots
    for sl in text_slots:
        if sl.block_id in mapped_text_by_id:
            continue
        if not remaining_items:
            break
        if sl.role in ("paragraph", "bullet", "heading", "subheading", "title", "subtitle", "caption", "abstract", "keywords", "reference"):
            # Do not spill body paragraphs into trailing reference slots unless item is a reference
            if sl.role == "reference" and remaining_items[0]["role_hint"] != "reference":
                continue
            it = remaining_items.pop(0)
            mapped_text_by_id[sl.block_id] = _filter_sample_leakage(it["text"], template.sample_sentences)

    result_blocks: list[MappedRoleBlock] = []
    tbl_idx = 0
    fig_idx = 0
    tcap_idx = 0
    dropped_cnt = 0
    last_body_slot: Optional[LayoutRoleBlock] = None

    for sl in template.slots:
        if sl.image_asset is not None:
            fnum = sl.fig_num or (fig_idx + 1)
            ucap = ""
            if fig_idx < len(user_figs):
                raw_c = _filter_sample_leakage(str(user_figs[fig_idx].get("text") or ""), template.sample_sentences)
                fnum = int(user_figs[fig_idx].get("fig_num") or fnum)
                ucap = f"Fig. {fnum}. {raw_c}" if raw_c and not raw_c.lower().startswith("fig") else (raw_c or f"Fig. {fnum}. [Add caption]")
                fig_idx += 1
            elif sl.caption_text:
                ucap = f"Fig. {fnum}. [Add caption]"
            slot_updated = sl.model_copy(update={"fig_num": fnum})
            result_blocks.append(
                MappedRoleBlock(
                    slot=slot_updated,
                    user_caption=ucap,
                    action="blank_frame" if blank_images else "fill",
                )
            )
            continue

        if sl.table_spec is not None:
            ucap_tbl = ""
            if tcap_idx < len(user_tbl_caps):
                ucap_tbl = _filter_sample_leakage(str(user_tbl_caps[tcap_idx]["text"]), template.sample_sentences)
                tcap_idx += 1
            if tbl_idx < len(user_tables):
                utbl = user_tables[tbl_idx]
                tbl_idx += 1
                clean_rows = [[_filter_sample_leakage(c, template.sample_sentences) for c in row] for row in utbl]
                result_blocks.append(MappedRoleBlock(slot=sl, user_caption=ucap_tbl, user_table=clean_rows, action="fill"))
            else:
                result_blocks.append(MappedRoleBlock(slot=sl, user_caption=ucap_tbl, action="placeholder"))
            continue

        if sl.role in ("paragraph", "bullet"):
            last_body_slot = sl
        txt_val = mapped_text_by_id.get(sl.block_id, "")
        if txt_val:
            result_blocks.append(MappedRoleBlock(slot=sl, user_text=txt_val, action="fill"))
        else:
            if sl.role in ("title", "signature", "date_line"):
                result_blocks.append(MappedRoleBlock(slot=sl, user_text=f"[Add {sl.role}]", action="placeholder"))
            else:
                dropped_cnt += 1
                result_blocks.append(MappedRoleBlock(slot=sl, user_text="", action="drop"))

    # Extra user figures not paired with sample image slots
    while fig_idx < len(user_figs):
        uf = user_figs[fig_idx]
        fig_idx += 1
        fnum = int(uf.get("fig_num") or fig_idx)
        raw_c = _filter_sample_leakage(str(uf.get("text") or ""), template.sample_sentences)
        ucap = f"Fig. {fnum}. {raw_c}" if raw_c and not raw_c.lower().startswith("fig") else (raw_c or f"Fig. {fnum}. [Add caption]")
        base_col = last_body_slot.col_group if last_body_slot else (1 if template.is_two_column_paper else 0)
        fig_w = template.col_width_pt if (template.is_two_column_paper and template.col_width_pt > 0) else 220.0
        extra_slot = LayoutRoleBlock(
            block_id=f"extra_fig_{fnum}",
            page=template.page_count,
            role="figure_frame",
            bbox=(0.0, 0.0, fig_w, 120.0),
            font=template.body_font,
            installed_font=resolve_font_fc_match(template.body_font)[1],
            size=max(8.5, template.body_size - 1.0),
            alignment="center",
            fig_num=fnum,
            col_group=base_col,
            image_asset=ExtractedImageAsset(page=template.page_count, bbox=(0.0, 0.0, fig_w, 120.0), width_pt=fig_w, height_pt=120.0),
        )
        result_blocks.append(MappedRoleBlock(slot=extra_slot, user_caption=ucap, action="blank_frame"))

    if remaining_items:
        base_slot = last_body_slot or next((s for s in text_slots if s.role == "paragraph"), text_slots[-1] if text_slots else None)
        if base_slot is not None:
            for extra_i, rem in enumerate(remaining_items):
                rh = rem["role_hint"]
                valid_role: RoleName = rh if rh in ("bullet", "heading", "subheading", "abstract", "keywords", "reference", "paragraph") else base_slot.role  # type: ignore[assignment]
                cloned_slot = base_slot.model_copy(
                    update={
                        "block_id": f"extra_{extra_i}",
                        "role": valid_role,
                        "size": template.heading_size if valid_role == "heading" else (template.subheading_size if valid_role == "subheading" else (template.ref_size if valid_role == "reference" else template.body_size)),
                        "bold": valid_role in ("heading", "title") or (valid_role == "abstract" and template.abstract_bold_italic),
                        "italic": valid_role == "subheading" and template.subheading_italic,
                        "alignment": "center" if (valid_role == "heading" and template.heading_centered) else ("left" if valid_role in ("subheading", "reference") else base_slot.alignment),
                        "in_title_block": valid_role in ("title", "authors", "affiliations"),
                    }
                )
                result_blocks.append(
                    MappedRoleBlock(
                        slot=cloned_slot,
                        user_text=_filter_sample_leakage(rem["text"], template.sample_sentences),
                        action="repeat",
                    )
                )
            adjustment_warnings.append(f"Added/repeated {len(remaining_items)} role block(s) to fit extra user content.")

    if dropped_cnt:
        adjustment_warnings.append(f"Dropped {dropped_cnt} unmatched sample slot(s) due to shorter user content.")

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

    mode_tag = "2-Col Research Paper" if template.is_two_column_paper else f"{template.columns} col"
    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Document Layout Clone Plan ({template.page_count} page(s), {mode_tag})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("Pg", justify="right", width=3)
    tbl.add_column("Role", style=f"bold {CYAN}")
    tbl.add_column("Style", style=DIM_GRAY)
    tbl.add_column("Action", style=DIM_GRAY, width=11)
    tbl.add_column("Mapped User Content")

    for mb in mapped:
        sl = mb.slot
        if sl.image_asset is not None:
            label = f"Blank Fig {sl.fig_num} frame ({sl.image_asset.width_pt:.0f}x{sl.image_asset.height_pt:.0f}pt)" if mb.action == "blank_frame" else Path(sl.image_asset.image_path).name
            cap_note = f" | {mb.user_caption[:40]}" if mb.user_caption else ""
            tbl.add_row(str(sl.page), "figure", "full-width" if sl.image_asset.full_width else "in-column", mb.action, f"{label}{cap_note}")
        elif sl.table_spec is not None:
            r_cnt = len(mb.user_table) if mb.user_table else sl.table_spec.rows
            c_cnt = len(mb.user_table[0]) if (mb.user_table and mb.user_table[0]) else sl.table_spec.cols
            tbl.add_row(str(sl.page), "table", f"{r_cnt}x{c_cnt}", mb.action, mb.user_caption or (mb.user_table[0][0] if mb.user_table else "[Table placeholder]"))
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


def _set_table_borders(table: Any, *, borderless: bool = False, color: str = "666666", sz: str = "4") -> None:
    val = "none" if borderless else "single"
    s_val = "0" if borderless else sz
    c_val = "auto" if borderless else color
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{s_val}" w:space="0" w:color="{c_val}"/>'
        f'<w:left w:val="{val}" w:sz="{s_val}" w:space="0" w:color="{c_val}"/>'
        f'<w:bottom w:val="{val}" w:sz="{s_val}" w:space="0" w:color="{c_val}"/>'
        f'<w:right w:val="{val}" w:sz="{s_val}" w:space="0" w:color="{c_val}"/>'
        f'<w:insideH w:val="{val}" w:sz="{s_val}" w:space="0" w:color="{c_val}"/>'
        f'<w:insideV w:val="{val}" w:sz="{s_val}" w:space="0" w:color="{c_val}"/>'
        f"</w:tblBorders>"
    )
    table._tbl.tblPr.append(borders)


def _set_section_columns(section: Any, num_cols: int, *, gap_pt: float = 18.0, col_widths_pt: Optional[list[float]] = None) -> None:
    """Configure real OOXML `<w:cols>` element on ``section._sectPr``."""
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:cols")):
        sect_pr.remove(old)
    gap_twips = max(120, int(round(gap_pt * 20)))
    cols_el = OxmlElement("w:cols")
    cols_el.set(qn("w:num"), str(max(1, num_cols)))
    cols_el.set(qn("w:space"), str(gap_twips))
    if num_cols > 1 and col_widths_pt and len(col_widths_pt) == num_cols:
        cols_el.set(qn("w:equalWidth"), "0")
        for idx_c, cw in enumerate(col_widths_pt):
            col_child = OxmlElement("w:col")
            col_child.set(qn("w:w"), str(max(720, int(round(cw * 20)))))
            if idx_c < num_cols - 1:
                col_child.set(qn("w:space"), str(gap_twips))
            cols_el.append(col_child)
    else:
        cols_el.set(qn("w:equalWidth"), "1")
    sect_pr.append(cols_el)


def _suppress_hyphenation(par_or_style: Any) -> None:
    ppr = par_or_style._element.get_or_add_pPr()
    if ppr.find(qn("w:suppressAutoHyphens")) is None:
        ppr.append(OxmlElement("w:suppressAutoHyphens"))


def _add_runs_with_highlighted_placeholders(
    par: Any,
    text: str,
    *,
    font_name: str,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    underline: bool = False,
    color_hex: str = "#000000",
) -> None:
    """Emit text runs while highlighting any `[Add ...]` / `[MISSING: ...]` placeholders cleanly."""
    parts = _HIGHLIGHT_PLACEHOLDER_RE.split(text)
    for part in parts:
        if not part:
            continue
        run = par.add_run(part)
        run.font.name = font_name
        run.font.size = Pt(max(7.0, size_pt))
        run.bold = bold
        run.italic = italic
        run.underline = underline
        run.font.color.rgb = _hex_to_rgb(color_hex)
        if _HIGHLIGHT_PLACEHOLDER_RE.fullmatch(part):
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def _ensure_named_paper_styles(
    doc: Document,
    template: LayoutTemplate,
    *,
    font_delta_pt: float = 0.0,
) -> dict[str, str]:
    """Create/configure named styles (Title, Authors, Abstract, Keywords, Heading 1, Heading 2, Body, Caption, Reference)."""
    body_font = resolve_font_fc_match(template.body_font)[1]
    body_sz = max(7.5, template.body_size + font_delta_pt)
    role_to_style: dict[str, str] = {}

    def _get_or_create(name: str) -> Any:
        try:
            return doc.styles[name]
        except KeyError:
            st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            return st

    # Title
    st_title = _get_or_create("Title")
    st_title.font.name = body_font
    st_title.font.size = Pt(max(14.0, template.title_size + font_delta_pt))
    st_title.font.bold = True
    st_title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st_title.paragraph_format.space_after = Pt(6)
    role_to_style["title"] = "Title"

    # Authors
    st_auth = _get_or_create("Authors")
    st_auth.font.name = body_font
    st_auth.font.size = Pt(max(9.0, body_sz + 0.5))
    st_auth.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st_auth.paragraph_format.space_after = Pt(3)
    role_to_style["authors"] = "Authors"

    # Affiliations -> Authors
    role_to_style["affiliations"] = "Authors"

    # Abstract
    st_abs = _get_or_create("Abstract")
    st_abs.font.name = body_font
    st_abs.font.size = Pt(max(8.0, body_sz - 0.5))
    st_abs.font.bold = template.abstract_bold_italic
    st_abs.font.italic = template.abstract_bold_italic
    st_abs.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st_abs.paragraph_format.space_after = Pt(4)
    _suppress_hyphenation(st_abs)
    role_to_style["abstract"] = "Abstract"

    # Keywords
    st_kw = _get_or_create("Keywords")
    st_kw.font.name = body_font
    st_kw.font.size = Pt(max(8.0, body_sz - 0.5))
    st_kw.font.italic = True
    st_kw.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st_kw.paragraph_format.space_after = Pt(8)
    role_to_style["keywords"] = "Keywords"

    # Heading 1 (IEEE Section Headings)
    st_h1 = _get_or_create("Heading 1")
    st_h1.font.name = body_font
    st_h1.font.size = Pt(max(9.0, template.heading_size + font_delta_pt))
    st_h1.font.bold = True
    st_h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if template.heading_centered else WD_ALIGN_PARAGRAPH.LEFT
    st_h1.paragraph_format.keep_with_next = True
    st_h1.paragraph_format.space_before = Pt(8)
    st_h1.paragraph_format.space_after = Pt(4)
    role_to_style["heading"] = "Heading 1"

    # Heading 2 (IEEE Subheadings A., B.)
    st_h2 = _get_or_create("Heading 2")
    st_h2.font.name = body_font
    st_h2.font.size = Pt(max(8.5, template.subheading_size + font_delta_pt))
    st_h2.font.italic = template.subheading_italic
    st_h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    st_h2.paragraph_format.keep_with_next = True
    st_h2.paragraph_format.space_before = Pt(6)
    st_h2.paragraph_format.space_after = Pt(3)
    role_to_style["subheading"] = "Heading 2"

    # Body
    st_body = _get_or_create("Body")
    st_body.font.name = body_font
    st_body.font.size = Pt(body_sz)
    st_body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st_body.paragraph_format.line_spacing = template.line_spacing
    st_body.paragraph_format.first_line_indent = Pt(template.para_indent_pt)
    st_body.paragraph_format.space_after = Pt(4)
    _suppress_hyphenation(st_body)
    role_to_style["paragraph"] = "Body"

    # Caption
    st_cap = _get_or_create("Caption")
    st_cap.font.name = body_font
    st_cap.font.size = Pt(max(7.5, body_sz - 1.0))
    st_cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st_cap.paragraph_format.space_before = Pt(3)
    st_cap.paragraph_format.space_after = Pt(6)
    role_to_style["caption"] = "Caption"

    # Reference
    st_ref = _get_or_create("Reference")
    st_ref.font.name = body_font
    st_ref.font.size = Pt(max(7.5, template.ref_size + font_delta_pt))
    st_ref.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    st_ref.paragraph_format.left_indent = Inches(0.22)
    st_ref.paragraph_format.first_line_indent = Inches(-0.22)
    st_ref.paragraph_format.space_after = Pt(2)
    role_to_style["reference"] = "Reference"

    return role_to_style


def _render_blank_figure_frame(
    container: Any,
    mb: MappedRoleBlock,
    *,
    max_width_pt: float,
    frame_height_scale: float = 1.0,
    spacing_scale: float = 1.0,
) -> None:
    """Create an EMPTY 1-cell light-gray bordered figure box with fixed height + caption below."""
    sl = mb.slot
    im = sl.image_asset
    fnum = sl.fig_num or 1
    safe_cap_w = max(80.0, max_width_pt - 4.0)
    w_pt = min(safe_cap_w, im.width_pt if im else safe_cap_w)
    h_pt = max(54.0, (im.height_pt if im else 110.0) * frame_height_scale)

    tbl = container.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl, borderless=False, color="B0B0B0", sz="6")
    tbl.autofit = False
    w_twips = int(round(w_pt * 20))
    tbl_pr = tbl._tbl.tblPr
    for old_w in tbl_pr.findall(qn("w:tblW")):
        tbl_pr.remove(old_w)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(w_twips))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)

    cell = tbl.cell(0, 0)
    cell.width = Inches(w_pt / 72.0)
    tbl.columns[0].width = Inches(w_pt / 72.0)

    # Fixed row height & border padding cleanly via OOXML trHeight
    tr = tbl.rows[0]._tr
    tr_pr = tr.get_or_add_trPr()
    tr_h = OxmlElement("w:trHeight")
    tr_h.set(qn("w:val"), str(int(round(h_pt * 20))))
    tr_h.set(qn("w:hRule"), "exact")
    tr_pr.append(tr_h)

    tc_pr = cell._tc.get_or_add_tcPr()
    for old_tcw in tc_pr.findall(qn("w:tcW")):
        tc_pr.remove(old_tcw)
    tc_w = OxmlElement("w:tcW")
    tc_w.set(qn("w:w"), str(w_twips))
    tc_w.set(qn("w:type"), "dxa")
    tc_pr.append(tc_w)
    v_align = OxmlElement("w:vAlign")
    v_align.set(qn("w:val"), "center")
    tc_pr.append(v_align)

    par = cell.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.space_before = Pt(2)
    par.paragraph_format.space_after = Pt(2)
    run = par.add_run(f"Insert Figure {fnum} here")
    run.font.name = sl.installed_font
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(110, 110, 110)

    # Caption right below the blank frame
    cap_txt = (mb.user_caption or f"Fig. {fnum}. [Add caption]").strip()
    cpar = container.add_paragraph()
    try:
        cpar.style = "Caption"
    except Exception:
        pass
    cpar.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cpar.paragraph_format.space_before = Pt(3)
    cpar.paragraph_format.space_after = Pt(round(6.0 * spacing_scale, 1))
    _add_runs_with_highlighted_placeholders(
        cpar,
        cap_txt,
        font_name=sl.installed_font,
        size_pt=max(7.5, sl.size - 0.5),
    )


def _render_block_into_container(
    container: Any,
    mb: MappedRoleBlock,
    *,
    role_styles: Optional[dict[str, str]] = None,
    max_width_pt: float = 468.0,
    font_delta_pt: float = 0.0,
    spacing_scale: float = 1.0,
    frame_height_scale: float = 1.0,
) -> None:
    sl = mb.slot
    if sl.role == "figure_frame" or sl.image_asset is not None:
        if mb.action == "blank_frame" or sl.image_asset is None:
            _render_blank_figure_frame(
                container,
                mb,
                max_width_pt=max_width_pt,
                frame_height_scale=frame_height_scale,
                spacing_scale=spacing_scale,
            )
            return
        img_p = Path(sl.image_asset.image_path)
        if img_p.exists():
            par = container.add_paragraph()
            par.alignment = _docx_align(sl.alignment)
            par.paragraph_format.space_before = Pt(0)
            par.paragraph_format.space_after = Pt(round(sl.space_after_pt * spacing_scale, 1))
            par.add_run().add_picture(str(img_p), width=Inches(min(max_width_pt / 72.0, sl.image_asset.width_pt / 72.0)))
        if mb.user_caption:
            cpar = container.add_paragraph()
            cpar.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_runs_with_highlighted_placeholders(cpar, mb.user_caption, font_name=sl.installed_font, size_pt=max(7.5, sl.size - 0.5))
        return

    if sl.table_spec is not None:
        tspec = sl.table_spec
        if mb.user_caption:
            tcap = container.add_paragraph()
            tcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            tcap.paragraph_format.keep_with_next = True
            _add_runs_with_highlighted_placeholders(tcap, mb.user_caption, font_name=sl.installed_font, size_pt=max(8.0, sl.size - 0.5), bold=True)
        rows_txt = mb.user_table if mb.user_table else [
            [(f"[COL {c + 1}]" if r == 0 else f"[Add row {r}]") for c in range(tspec.cols)]
            for r in range(tspec.rows)
        ]
        nrows = max(1, len(rows_txt))
        ncols = max(1, max((len(r) for r in rows_txt), default=tspec.cols))
        tbl = container.add_table(rows=nrows, cols=ncols)
        tbl.autofit = False
        safe_tbl_w = max(100.0, max_width_pt - 4.0)
        tbl_w_twips = int(round(safe_tbl_w * 20))
        tbl_pr = tbl._tbl.tblPr
        for old_w in tbl_pr.findall(qn("w:tblW")):
            tbl_pr.remove(old_w)
        tw_el = OxmlElement("w:tblW")
        tw_el.set(qn("w:w"), str(tbl_w_twips))
        tw_el.set(qn("w:type"), "dxa")
        tbl_pr.append(tw_el)
        col_each_in = Inches((safe_tbl_w / ncols) / 72.0)
        for c_i in range(ncols):
            tbl.columns[c_i].width = col_each_in
        _set_table_borders(tbl, borderless=not tspec.has_borders)
        for r_i, row in enumerate(rows_txt):
            for c_i in range(ncols):
                cell = tbl.cell(r_i, c_i)
                cell.width = col_each_in
                cell.text = ""
                par = cell.paragraphs[0]
                par.paragraph_format.space_before = Pt(2)
                par.paragraph_format.space_after = Pt(2)
                val = row[c_i] if c_i < len(row) else ""
                _add_runs_with_highlighted_placeholders(
                    par,
                    val,
                    font_name=sl.installed_font,
                    size_pt=max(7.5, sl.size + font_delta_pt),
                    bold=(r_i == 0),
                )
                if r_i == 0:
                    _set_cell_shading(cell, "#eef2f7")
        return

    if mb.action == "drop" or not mb.user_text.strip():
        return

    par = container.add_paragraph()
    style_name = (role_styles or {}).get(sl.role)
    if sl.role == "bullet":
        style_name = "List Bullet"
    if style_name:
        try:
            par.style = style_name
        except Exception:
            pass

    if sl.role in ("heading", "subheading"):
        par.paragraph_format.keep_with_next = True
    if sl.role in ("paragraph", "abstract", "keywords"):
        _suppress_hyphenation(par)

    par.alignment = _docx_align(sl.alignment)
    par.paragraph_format.space_before = Pt(round(sl.space_before_pt * spacing_scale, 1))
    par.paragraph_format.space_after = Pt(round(sl.space_after_pt * spacing_scale, 1))
    par.paragraph_format.line_spacing = sl.line_spacing
    if sl.first_line_indent_pt > 0 and sl.role == "paragraph":
        par.paragraph_format.first_line_indent = Pt(sl.first_line_indent_pt)

    txt_out = mb.user_text.strip()
    _add_runs_with_highlighted_placeholders(
        par,
        txt_out,
        font_name=sl.installed_font,
        size_pt=max(7.5, sl.size + font_delta_pt),
        bold=sl.bold or sl.role in ("title", "heading") or (sl.role == "abstract"),
        italic=sl.italic or (sl.role == "subheading") or (sl.role == "keywords"),
        underline=sl.underline,
        color_hex=sl.color,
    )


def build_docx_from_layout(
    template: LayoutTemplate,
    mapped: list[MappedRoleBlock],
    out_docx: Path,
    *,
    margin_scale: float = 1.0,
    spacing_scale: float = 1.0,
    font_delta_pt: float = 0.0,
    col_gap_delta_pt: float = 0.0,
    frame_height_scale: float = 1.0,
) -> Path:
    """Build a NEW .docx using real OOXML continuous sections (`w:cols num=2`) for papers or layout cloning."""
    doc = Document()
    role_styles = _ensure_named_paper_styles(doc, template, font_delta_pt=font_delta_pt)

    def _apply_page_geom(sec_obj: Any) -> None:
        sec_obj.page_width = Inches(template.width_pt / 72.0)
        sec_obj.page_height = Inches(template.height_pt / 72.0)
        sec_obj.top_margin = Inches(max(0.3, (template.margins_pt.get("top", 54.0) * margin_scale) / 72.0))
        sec_obj.bottom_margin = Inches(max(0.3, (template.margins_pt.get("bottom", 54.0) * margin_scale) / 72.0))
        sec_obj.left_margin = Inches(max(0.35, (template.margins_pt.get("left", 54.0) * margin_scale) / 72.0))
        sec_obj.right_margin = Inches(max(0.35, (template.margins_pt.get("right", 54.0) * margin_scale) / 72.0))

    sec0 = doc.sections[0]
    _apply_page_geom(sec0)
    _set_section_columns(sec0, 1)

    active_items = [mb for mb in mapped if mb.action != "drop"]
    content_w_pt = max(200.0, template.width_pt - (template.margins_pt.get("left", 54.0) + template.margins_pt.get("right", 54.0)) * margin_scale)

    if template.is_two_column_paper:
        gap_pt = max(8.0, template.col_gap_pt + col_gap_delta_pt)
        col_w_pt = template.col_width_pt if template.col_width_pt > 60.0 else (content_w_pt - gap_pt) / 2.0

        # Separate full-width title block vs two-column body blocks
        title_items = [mb for mb in active_items if mb.slot.in_title_block or mb.slot.role in ("title", "authors", "affiliations")]
        body_items = [mb for mb in active_items if mb not in title_items]

        for mb in title_items:
            _render_block_into_container(
                doc,
                mb,
                role_styles=role_styles,
                max_width_pt=content_w_pt,
                font_delta_pt=font_delta_pt,
                spacing_scale=spacing_scale,
                frame_height_scale=frame_height_scale,
            )

        if body_items:
            sec_cols = doc.add_section(WD_SECTION.CONTINUOUS)
            _apply_page_geom(sec_cols)
            _set_section_columns(sec_cols, 2, gap_pt=gap_pt, col_widths_pt=[col_w_pt, col_w_pt])
            in_two_col = True

            for mb in body_items:
                wants_full = bool(
                    (mb.slot.image_asset is not None and mb.slot.image_asset.full_width)
                    or (mb.slot.table_spec is not None and mb.slot.table_spec.full_width)
                )
                if wants_full and in_two_col:
                    sec_full = doc.add_section(WD_SECTION.CONTINUOUS)
                    _apply_page_geom(sec_full)
                    _set_section_columns(sec_full, 1)
                    in_two_col = False
                elif not wants_full and not in_two_col:
                    sec_back = doc.add_section(WD_SECTION.CONTINUOUS)
                    _apply_page_geom(sec_back)
                    _set_section_columns(sec_back, 2, gap_pt=gap_pt, col_widths_pt=[col_w_pt, col_w_pt])
                    in_two_col = True

                _render_block_into_container(
                    doc,
                    mb,
                    role_styles=role_styles,
                    max_width_pt=content_w_pt if wants_full else col_w_pt,
                    font_delta_pt=font_delta_pt,
                    spacing_scale=spacing_scale,
                    frame_height_scale=frame_height_scale,
                )

            if in_two_col:
                # Trailing continuous section tells Word/LibreOffice Writer to balance last-page columns
                sec_end = doc.add_section(WD_SECTION.CONTINUOUS)
                _apply_page_geom(sec_end)
                _set_section_columns(sec_end, 1)
    else:
        i = 0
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
                    for b_item in bucket:
                        _render_block_into_container(
                            cell,
                            b_item,
                            role_styles=role_styles,
                            max_width_pt=content_w_pt / 2.1,
                            font_delta_pt=font_delta_pt,
                            spacing_scale=spacing_scale,
                            frame_height_scale=frame_height_scale,
                        )
                    if len(cell.paragraphs) > 1 and not cell.paragraphs[0].text.strip():
                        p0 = cell.paragraphs[0]._element
                        p0.getparent().remove(p0)
                continue

            _render_block_into_container(
                doc,
                mb,
                role_styles=role_styles,
                max_width_pt=content_w_pt,
                font_delta_pt=font_delta_pt,
                spacing_scale=spacing_scale,
                frame_height_scale=frame_height_scale,
            )
            i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return out_docx


async def _upload_docx_to_google_docs_experimental(
    out_docx: Path,
    *,
    config: SparkConfig,
    console: Console,
    input_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """EXPERIMENTAL: after typed UPLOAD confirmation, upload .docx to Drive and open in Google Docs."""
    reader = input_fn or (
        builtins.input
        if (builtins.input is not _ORIG_INPUT or (sys.stdin is not None and sys.stdin.isatty()))
        else None
    )
    if reader is None:
        raise ValueError("Google Docs upload requires typed interactive confirmation ('UPLOAD').")
    ans = (reader("EXPERIMENTAL: Upload .docx to Google Drive and open in Google Docs? Type UPLOAD to proceed: ") or "").strip()
    if ans != "UPLOAD":
        console.print(f"[{YELLOW}]Skipped experimental Google Docs upload.[/]")
        return ""

    from spark_cli.browser.handoff import wait_for_human
    from spark_cli.browser.session import BrowserSession

    doc_url = ""
    async with BrowserSession(
        profile=config.profile,
        headless=False,
        downloads_dir=config.downloads_dir,
        config=config,
    ) as session:
        await session.goto("https://drive.google.com/drive/u/0/my-drive?hl=en")
        page = session.current_page()
        if "accounts.google.com" in page.url:
            await wait_for_human(page, reason="Sign in to Google Drive, then press Enter to continue.")
        # Trigger New -> File upload
        new_btn = page.get_by_role("button", name=re.compile(r"^New$", re.I)).first
        await new_btn.click(timeout=10000)
        up_item = page.get_by_role("menuitem", name=re.compile(r"File upload", re.I)).first
        async with page.expect_file_chooser(timeout=10000) as fc_info:
            await up_item.click(timeout=8000)
        chooser = await fc_info.value
        await chooser.set_files(str(out_docx))
        await asyncio.sleep(5.0)
        row_loc = page.get_by_text(out_docx.name, exact=False).first
        await row_loc.dblclick(timeout=15000)
        await asyncio.sleep(3.0)
        doc_url = session.current_page().url

    if doc_url:
        record_created_item(
            title=out_docx.stem,
            item_type="google-doc",
            edit_url=doc_url,
            run_id="pdfx-export",
        )
        console.print(
            f"[bold {GREEN}]✔ Uploaded to Google Drive/Docs:[/] {doc_url}\n"
            f"[{YELLOW}]⚠ Note: Google Docs may shift two-column paper layouts compared to Word/LibreOffice.[/]"
        )
    return doc_url


async def clone_pdf_document_layout(
    *,
    ref: str | Path,
    content: str | Path,
    out: Optional[str | Path] = None,
    preview: bool = False,
    yes: bool = False,
    blank_images: Optional[bool] = None,
    to_google_docs: bool = False,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> LayoutCloneResult:
    """Clone a sample PDF or two-column paper into a NEW .docx/.pdf and auto-tune visual fidelity."""
    out_con = console or create_console()
    cfg = config or load_config()
    safe_ref = resolve_office_input(ref, action="pdf_layout_ref")
    an = analyze_pdf(safe_ref)
    assets_dir = Path(tempfile.mkdtemp(prefix="spark_pdfx_layout_"))

    try:
        template = extract_layout_template(safe_ref, assets_dir=assets_dir, analysis=an)
        use_blank = blank_images if blank_images is not None else template.is_two_column_paper
        mapped, adj_warns, content_src = await map_user_content_to_roles(
            template,
            content,
            provider=provider,
            blank_images=use_blank,
        )
        approve_layout_clone(
            template,
            mapped,
            adj_warns,
            yes=yes,
            console=out_con,
            input_fn=input_fn,
        )

        def_suffix = "-paper" if template.is_two_column_paper else "-layout"
        if out is not None and str(out).strip():
            out_docx = resolve_office_output(
                content_src or safe_ref,
                out,
                default_suffix=def_suffix,
                new_ext=".docx",
                action="pdf_layout_docx",
            )
        else:
            anchor = content_src if content_src is not None else safe_ref
            out_docx = resolve_office_output(
                anchor,
                None,
                default_suffix=def_suffix,
                new_ext=".docx",
                action="pdf_layout_docx",
            )

        out_pdf_final = out_docx.with_suffix(".pdf")
        if out_pdf_final.exists():
            out_pdf_final = resolve_pdf_fill_output(
                safe_ref,
                content_src=content_src,
                out=None,
                default_suffix=def_suffix,
                input_fn=input_fn,
            )

        lo_available = bool(shutil.which("libreoffice") or shutil.which("soffice"))
        # 4 tuning rounds: (margin_scale, spacing_scale, font_delta_pt, col_gap_delta_pt, frame_height_scale)
        tuning_schedule = [
            (1.0, 1.0, 0.0, 0.0, 1.0),
            (1.0, 0.90, 0.0, -2.0, 0.95),
            (0.94, 0.85, -0.5, 2.0, 0.90),
            (1.04, 1.08, 0.5, 0.0, 1.08),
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
                for r_idx, (m_sc, s_sc, f_d, g_d, fh_sc) in enumerate(tuning_schedule):
                    cand_docx = td / f"round_{r_idx}.docx"
                    cand_pdf = td / f"round_{r_idx}.pdf"
                    build_docx_from_layout(
                        template,
                        mapped,
                        cand_docx,
                        margin_scale=m_sc,
                        spacing_scale=s_sc,
                        font_delta_pt=f_d,
                        col_gap_delta_pt=g_d,
                        frame_height_scale=fh_sc,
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
                warnings=["LibreOffice is not installed; saved .docx only without rendered PDF preview or fidelity check."],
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
            detail_aspects = f" (weak aspects: {', '.join(best_rep.weak_aspects)})" if best_rep.weak_aspects else ""
            all_warnings.append(
                f"Layout fidelity {best_rep.combined_score:.2f} is below threshold {cfg.pdf_fidelity_warn:.2f}{detail_aspects}."
            )

        aspect_txt = ", ".join(f"{k}={v:.2f}" for k, v in best_rep.aspect_scores.items())
        subs_txt = ", ".join(f"{s.sample_font}->{s.installed_font}" for s in template.font_substitutions if s.substituted)
        out_con.print(
            Panel(
                f"[bold {GREEN}]✔ Layout-cloned document built:[/] {out_docx}\n"
                + (f"[bold {CYAN}]Rendered PDF:[/] {out_pdf_final}\n" if out_pdf_final.exists() else "")
                + f"[bold {CYAN}]Visual Fidelity Score:[/] {best_rep.combined_score:.3f} "
                f"(SSIM={best_rep.ssim:.3f}, BBox IoU={best_rep.bbox_iou:.3f}, best round={best_round}/{max(1, rounds_run)})\n"
                + (f"[bold {CYAN}]Aspect Scores:[/] {aspect_txt}\n" if aspect_txt else "")
                + (f"[bold {CYAN}]Font Substitutions:[/] {subs_txt}\n" if subs_txt else "")
                + (f"[bold {CYAN}]Side-by-side PNG:[/] {side_by_side_str}\n" if side_by_side_str else "")
                + (f"[yellow]⚠ Warnings:[/] {'; '.join(all_warnings)}" if all_warnings else ""),
                title=f"[bold {YELLOW}]⚡ Document Layout Clone Complete[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )

        gdoc_url = ""
        if to_google_docs:
            gdoc_url = await _upload_docx_to_google_docs_experimental(
                out_docx, config=cfg, console=out_con, input_fn=input_fn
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
            aspect_scores=best_rep.aspect_scores,
            weak_aspects=best_rep.weak_aspects,
            rounds_run=rounds_run,
            best_round=best_round,
            side_by_side_path=side_by_side_str,
            preview_images=preview_imgs,
            preview_dir=str(out_vis_dir) if (side_by_side_str or preview_imgs) else "",
            font_substitutions=template.font_substitutions,
            warnings=all_warnings,
            below_threshold=below_thresh,
            is_two_column_paper=template.is_two_column_paper,
            google_doc_url=gdoc_url,
        )
    finally:
        shutil.rmtree(assets_dir, ignore_errors=True)
