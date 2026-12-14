"""Sample PDF structure & form analyzer (PyMuPDF primary, pdfplumber/pypdf fallbacks)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from spark_cli.office.common import resolve_office_input

BBox = tuple[float, float, float, float]

_BLANK_LEADER_RE = re.compile(r"(_{3,}|\.{4,})")
_UNICODE_CHECKBOX_RE = re.compile(r"(\[\s*[xX✓✔]?\s*\]|[☐☑☒□■])")


class ScannedPdfError(RuntimeError):
    """Raised when a PDF has no extractable text and tesseract OCR is unavailable."""


class TextSpanInfo(BaseModel):
    """Single styled text span within a PDF line/block."""

    text: str
    bbox: BBox
    font: str = "Helvetica"
    size: float = 11.0
    bold: bool = False
    italic: bool = False
    color: str = "#000000"


class TextBlockInfo(BaseModel):
    """Text block extracted with styling, geometry, and structural hints."""

    page: int = 1
    text: str
    bbox: BBox
    font: str = "Helvetica"
    size: float = 11.0
    bold: bool = False
    italic: bool = False
    color: str = "#000000"
    alignment: Literal["left", "center", "right", "justify"] = "left"
    is_header: bool = False
    is_footer: bool = False
    is_bullet: bool = False
    rotated: bool = False
    spans: list[TextSpanInfo] = Field(default_factory=list)


class FormFieldInfo(BaseModel):
    """AcroForm interactive widget field."""

    page: int = 1
    name: str
    field_type: Literal["text", "checkbox", "radio", "choice", "signature", "button"] = "text"
    tooltip: str = ""
    label: str = ""
    value: str = ""
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    options: list[str] = Field(default_factory=list)
    read_only: bool = False
    max_len: int = 0


class RectRegionInfo(BaseModel):
    """Detected blank fill region (underline, dotted line, empty box) or table/line geometry."""

    page: int = 1
    kind: Literal["blank_line", "dotted_line", "blank_rect", "trailing_colon", "table_rect", "table_line"]
    bbox: BBox
    label: str = ""
    label_bbox: Optional[BBox] = None


class CheckboxInfo(BaseModel):
    """Detected flat checkbox region (vector square or unicode box)."""

    page: int = 1
    bbox: BBox
    label: str = ""
    label_bbox: Optional[BBox] = None
    checked: bool = False
    field_name: Optional[str] = None


class ImageInfo(BaseModel):
    """Detected raster image or logo inside a PDF page."""

    page: int = 1
    bbox: BBox
    width: int = 0
    height: int = 0
    xref: int = 0
    ext: str = "png"


class PageAnalysis(BaseModel):
    """Extracted geometry, text, fields, regions, checkboxes, and images for one PDF page."""

    page_num: int
    width_pt: float
    height_pt: float
    orientation: Literal["portrait", "landscape"] = "portrait"
    margins_pt: dict[str, float] = Field(
        default_factory=lambda: {"top": 72.0, "bottom": 72.0, "left": 72.0, "right": 72.0}
    )
    columns: int = 1
    blocks: list[TextBlockInfo] = Field(default_factory=list)
    regions: list[RectRegionInfo] = Field(default_factory=list)
    checkboxes: list[CheckboxInfo] = Field(default_factory=list)
    fields: list[FormFieldInfo] = Field(default_factory=list)
    images: list[ImageInfo] = Field(default_factory=list)
    table_lines: list[BBox] = Field(default_factory=list)
    table_rects: list[BBox] = Field(default_factory=list)
    raw_text: str = ""
    has_rotated_text: bool = False


class PdfAnalysis(BaseModel):
    """Full classification and structural analysis of a sample PDF."""

    path: str
    engine: Literal["pymupdf", "pdfplumber", "pypdf"]
    classification: Literal["acroform", "flat_form", "document", "scanned"]
    page_count: int
    pages: list[PageAnalysis] = Field(default_factory=list)
    fields: list[FormFieldInfo] = Field(default_factory=list)
    regions: list[RectRegionInfo] = Field(default_factory=list)
    checkboxes: list[CheckboxInfo] = Field(default_factory=list)
    images: list[ImageInfo] = Field(default_factory=list)
    body_font: str = "Helvetica"
    body_font_size: float = 11.0
    headers: list[str] = Field(default_factory=list)
    footers: list[str] = Field(default_factory=list)
    ocr_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _rgb_int_to_hex(color_int: Any) -> str:
    try:
        val = int(color_int)
    except Exception:
        return "#000000"
    r = (val >> 16) & 0xFF
    g = (val >> 8) & 0xFF
    b = val & 0xFF
    return f"#{r:02x}{g:02x}{b:02x}"


def _infer_alignment(bbox: BBox, left_margin: float, page_width: float, right_margin: float) -> Literal["left", "center", "right", "justify"]:
    x0, _, x1, _ = bbox
    content_w = max(10.0, page_width - left_margin - right_margin)
    box_w = max(1.0, x1 - x0)
    left_gap = max(0.0, x0 - left_margin)
    right_gap = max(0.0, (page_width - right_margin) - x1)
    if box_w >= content_w * 0.85 and left_gap < 18.0 and right_gap < 18.0:
        return "left"
    if left_gap > 18.0 and right_gap > 18.0 and abs(left_gap - right_gap) <= max(18.0, page_width * 0.06):
        return "center"
    if left_gap > page_width * 0.35 and right_gap < 28.0:
        return "right"
    return "left"


def _clean_label_text(text: str) -> str:
    cleaned = _BLANK_LEADER_RE.sub("", text or "")
    cleaned = _UNICODE_CHECKBOX_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :.-_\t\n")
    return cleaned


def _nearest_label_for_bbox(
    target_bbox: BBox,
    text_items: list[tuple[BBox, str]],
    *,
    prefer_right_for_checkbox: bool = False,
) -> tuple[str, Optional[BBox]]:
    """Find the closest non-blank label left/above (or right for checkboxes) of ``target_bbox``."""
    tx0, ty0, tx1, ty1 = target_bbox
    ty_mid = (ty0 + ty1) / 2.0
    best_score = 1e9
    best_lbl = ""
    best_box: Optional[BBox] = None

    for box, txt in text_items:
        lbl = _clean_label_text(txt)
        if not lbl or len(lbl) > 80:
            continue
        bx0, by0, bx1, by1 = box
        by_mid = (by0 + by1) / 2.0
        # Skip if strictly overlapping target interior
        if bx0 >= tx0 - 1 and bx1 <= tx1 + 1 and by0 >= ty0 - 1 and by1 <= ty1 + 1:
            continue

        # Same baseline / row band
        same_row = abs(by_mid - ty_mid) <= max(12.0, (ty1 - ty0) * 0.9)
        if same_row and bx1 <= tx0 + 8.0:
            gap = max(0.0, tx0 - bx1)
            if gap <= 260.0:
                score = gap + abs(by_mid - ty_mid) * 2.0
                if score < best_score:
                    best_score = score
                    best_lbl = lbl
                    best_box = box
        elif prefer_right_for_checkbox and same_row and bx0 >= tx1 - 4.0:
            gap = max(0.0, bx0 - tx1)
            if gap <= 220.0:
                score = gap * 0.8 + abs(by_mid - ty_mid) * 2.0
                if score < best_score:
                    best_score = score
                    best_lbl = lbl
                    best_box = box
        elif by1 <= ty0 + 4.0 and ty0 - by1 <= 28.0:
            # Label directly above
            x_overlap = min(bx1, tx1) - max(bx0, tx0)
            if x_overlap > -25.0:
                score = 80.0 + (ty0 - by1) * 2.5 + abs(bx0 - tx0) * 0.4
                if score < best_score:
                    best_score = score
                    best_lbl = lbl
                    best_box = box

    return best_lbl, best_box


def _map_widget_type(w: Any) -> Literal["text", "checkbox", "radio", "choice", "signature", "button"]:
    raw_t = str(getattr(w, "field_type_string", "") or "").lower()
    if "check" in raw_t:
        return "checkbox"
    if "radio" in raw_t:
        return "radio"
    if "combo" in raw_t or "list" in raw_t or "choice" in raw_t:
        return "choice"
    if "sign" in raw_t:
        return "signature"
    if "button" in raw_t or "push" in raw_t:
        return "button"
    return "text"


def _estimate_columns(line_boxes: list[BBox], page_width: float) -> int:
    narrow = [b for b in line_boxes if 20.0 < (b[2] - b[0]) < page_width * 0.46]
    if len(narrow) < 6:
        return 1
    left = sum(1 for b in narrow if ((b[0] + b[2]) / 2.0) < page_width * 0.45)
    right = sum(1 for b in narrow if ((b[0] + b[2]) / 2.0) > page_width * 0.55)
    if left >= 4 and right >= 4:
        return 2
    return 1


def _rects_overlap(a: BBox, b: BBox, pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _ocr_with_tesseract_if_available(pdf_path: Path) -> tuple[bool, list[str], str]:
    """Attempt OCR via pytesseract + PyMuPDF/pdftoppm when both tesseract and pytesseract exist."""
    tess_bin = shutil.which("tesseract")
    if not tess_bin:
        return False, [], "scanned PDF: install tesseract for OCR"
    try:
        import pytesseract  # type: ignore
        from PIL import Image
    except ImportError:
        return False, [], "scanned PDF: install tesseract for OCR"

    texts: list[str] = []
    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        try:
            for pg in doc:
                pix = pg.get_pixmap(dpi=150)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                texts.append((pytesseract.image_to_string(img) or "").strip())
        finally:
            doc.close()
        return True, texts, ""
    except ImportError:
        pdftoppm = shutil.which("pdftoppm")
        if not pdftoppm:
            return False, [], "scanned PDF: install tesseract for OCR"
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory(prefix="spark_ocr_") as td:
            subprocess.run(
                [pdftoppm, "-png", "-r", "150", str(pdf_path), str(Path(td) / "pg")],
                shell=False,
                capture_output=True,
                timeout=60,
                check=False,
            )
            for p_img in sorted(Path(td).glob("pg-*.png")):
                with Image.open(p_img) as im:
                    texts.append((pytesseract.image_to_string(im) or "").strip())
        return bool(any(texts)), texts, "" if any(texts) else "OCR produced no text"
    except Exception as exc:
        return False, [], f"scanned PDF OCR error: {exc}"


def _analyze_with_pymupdf(path: Path) -> PdfAnalysis:
    import pymupdf as fitz  # type: ignore

    doc = fitz.open(str(path))
    pages_out: list[PageAnalysis] = []
    all_fields: list[FormFieldInfo] = []
    all_regions: list[RectRegionInfo] = []
    all_checkboxes: list[CheckboxInfo] = []
    all_images: list[ImageInfo] = []
    font_weights: dict[str, int] = {}
    size_weights: dict[float, int] = {}
    warnings: list[str] = []
    notes: list[str] = []

    try:
        page_count = len(doc)
        if page_count == 0:
            raise ValueError(f"PDF '{path}' has 0 pages.")

        # Track repeating top/bottom lines across pages
        top_texts: dict[str, int] = {}
        bottom_texts: dict[str, int] = {}
        raw_page_items: list[dict[str, Any]] = []

        for idx, pg in enumerate(doc, 1):
            rect = pg.rect
            pw, ph = float(rect.width), float(rect.height)
            orient: Literal["portrait", "landscape"] = "landscape" if pw > ph else "portrait"
            tdict = pg.get_text("dict")
            line_items: list[tuple[BBox, str]] = []
            blocks: list[TextBlockInfo] = []
            has_rot = False
            min_x, max_x, min_y, max_y = pw, 0.0, ph, 0.0
            line_boxes: list[BBox] = []

            for blk in tdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                blk_lines = blk.get("lines", [])
                if not blk_lines:
                    continue
                spans_out: list[TextSpanInfo] = []
                text_parts: list[str] = []
                b_font = "Helvetica"
                b_size = 11.0
                b_bold = False
                b_italic = False
                b_color = "#000000"
                b_x0, b_y0, b_x1, b_y1 = pw, ph, 0.0, 0.0

                for ln in blk_lines:
                    dir_vec = ln.get("dir", (1.0, 0.0))
                    if abs(float(dir_vec[1])) > 0.2:
                        has_rot = True
                    lbox_raw = ln.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    lbox: BBox = (float(lbox_raw[0]), float(lbox_raw[1]), float(lbox_raw[2]), float(lbox_raw[3]))
                    if lbox[2] > lbox[0]:
                        line_boxes.append(lbox)
                        min_x = min(min_x, lbox[0])
                        max_x = max(max_x, lbox[2])
                        min_y = min(min_y, lbox[1])
                        max_y = max(max_y, lbox[3])
                    ln_txt_parts: list[str] = []
                    for sp in ln.get("spans", []):
                        stxt = str(sp.get("text") or "")
                        if not stxt:
                            continue
                        sbox_r = sp.get("bbox", lbox)
                        sbox: BBox = (float(sbox_r[0]), float(sbox_r[1]), float(sbox_r[2]), float(sbox_r[3]))
                        sfont = str(sp.get("font") or "Helvetica").split("+")[-1]
                        ssize = round(float(sp.get("size") or 11.0), 1)
                        flags = int(sp.get("flags") or 0)
                        sbold = bool(flags & 16) or ("bold" in sfont.lower())
                        sitalic = bool(flags & 2) or ("italic" in sfont.lower() or "oblique" in sfont.lower())
                        scol = _rgb_int_to_hex(sp.get("color", 0))
                        spans_out.append(
                            TextSpanInfo(
                                text=stxt,
                                bbox=sbox,
                                font=sfont,
                                size=ssize,
                                bold=sbold,
                                italic=sitalic,
                                color=scol,
                            )
                        )
                        ln_txt_parts.append(stxt)
                        b_x0 = min(b_x0, sbox[0])
                        b_y0 = min(b_y0, sbox[1])
                        b_x1 = max(b_x1, sbox[2])
                        b_y1 = max(b_y1, sbox[3])
                        if stxt.strip():
                            font_weights[sfont] = font_weights.get(sfont, 0) + len(stxt.strip())
                            size_weights[ssize] = size_weights.get(ssize, 0) + len(stxt.strip())
                    ln_txt = "".join(ln_txt_parts).strip()
                    if ln_txt:
                        line_items.append((lbox, ln_txt))
                        text_parts.append(ln_txt)

                full_txt = "\n".join(text_parts).strip()
                if not full_txt or b_x1 <= b_x0:
                    continue
                # Pick dominant span style in block
                if spans_out:
                    dom = max(spans_out, key=lambda s: len(s.text.strip()))
                    b_font, b_size, b_bold, b_italic, b_color = dom.font, dom.size, dom.bold, dom.italic, dom.color

                if b_y1 <= ph * 0.08 and b_size <= 12.0:
                    top_texts[full_txt] = top_texts.get(full_txt, 0) + 1
                if b_y0 >= ph * 0.88:
                    bottom_texts[full_txt] = bottom_texts.get(full_txt, 0) + 1

                is_bul = bool(re.match(r"^(?:[•\-*]|\d+\.)\s+", full_txt))
                blocks.append(
                    TextBlockInfo(
                        page=idx,
                        text=full_txt,
                        bbox=(round(b_x0, 2), round(b_y0, 2), round(b_x1, 2), round(b_y1, 2)),
                        font=b_font,
                        size=b_size,
                        bold=b_bold,
                        italic=b_italic,
                        color=b_color,
                        is_header=(b_y1 <= ph * 0.06 and b_size <= 12.0),
                        is_footer=(b_y0 >= ph * 0.90),
                        is_bullet=is_bul,
                        rotated=has_rot,
                        spans=spans_out,
                    )
                )

            # Images / logos (capture before margin calculation so top/side logos anchor margins accurately)
            p_images: list[ImageInfo] = []
            try:
                for img_meta in pg.get_images(full=True) or []:
                    xref = int(img_meta[0])
                    rects = pg.get_image_rects(xref) or []
                    for ir in rects:
                        min_x = min(min_x, float(ir.x0))
                        max_x = max(max_x, float(ir.x1))
                        min_y = min(min_y, float(ir.y0))
                        max_y = max(max_y, float(ir.y1))
                        p_images.append(
                            ImageInfo(
                                page=idx,
                                bbox=(round(float(ir.x0), 2), round(float(ir.y0), 2), round(float(ir.x1), 2), round(float(ir.y1), 2)),
                                width=int(img_meta[2] or 0),
                                height=int(img_meta[3] or 0),
                                xref=xref,
                            )
                        )
            except Exception:
                pass

            m_left = round(min_x, 1) if min_x < pw else 54.0
            m_right = round(pw - max_x, 1) if max_x > 0 else 54.0
            m_top = round(min_y, 1) if min_y < ph else 54.0
            m_bot = round(ph - max_y, 1) if max_y > 0 else 54.0
            margins = {
                "top": max(18.0, min(144.0, m_top)),
                "bottom": max(18.0, min(144.0, m_bot)),
                "left": max(18.0, min(144.0, m_left)),
                "right": max(18.0, min(144.0, m_right)),
            }
            for blk in blocks:
                blk.alignment = _infer_alignment(blk.bbox, margins["left"], pw, margins["right"])

            cols = _estimate_columns(line_boxes, pw)
            if has_rot:
                warnings.append(f"Page {idx} contains rotated text.")
            if cols > 1:
                warnings.append(f"Page {idx} uses a {cols}-column layout.")

            # Extract AcroForm widgets
            p_fields: list[FormFieldInfo] = []
            try:
                for w in pg.widgets() or []:
                    wr = w.rect
                    wb: BBox = (round(float(wr.x0), 2), round(float(wr.y0), 2), round(float(wr.x1), 2), round(float(wr.y1), 2))
                    ftype = _map_widget_type(w)
                    fname = str(getattr(w, "field_name", "") or f"field_{len(p_fields)+1}")
                    tooltip = str(getattr(w, "field_label", "") or "")
                    near_lbl, _ = _nearest_label_for_bbox(
                        wb,
                        line_items,
                        prefer_right_for_checkbox=(ftype == "checkbox"),
                    )
                    lbl = near_lbl or tooltip or fname
                    raw_val = getattr(w, "field_value", "")
                    val_str = "" if raw_val is None else str(raw_val)
                    opts = [str(x) for x in (getattr(w, "choice_values", None) or [])]
                    ff_flags = int(getattr(w, "field_flags", 0) or 0)
                    p_fields.append(
                        FormFieldInfo(
                            page=idx,
                            name=fname,
                            field_type=ftype,
                            tooltip=tooltip,
                            label=lbl,
                            value=val_str,
                            bbox=wb,
                            options=opts,
                            read_only=bool(ff_flags & 1),
                            max_len=int(getattr(w, "text_maxlen", 0) or 0),
                        )
                    )
            except Exception:
                pass

            # Drawings: lines, blank rects, checkboxes, table borders
            p_regions: list[RectRegionInfo] = []
            p_boxes: list[CheckboxInfo] = []
            table_lines: list[BBox] = []
            table_rects: list[BBox] = []
            try:
                for dr in pg.get_drawings() or []:
                    drect = dr.get("rect")
                    items = dr.get("items", [])
                    if drect is None:
                        continue
                    x0, y0, x1, y1 = float(drect.x0), float(drect.y0), float(drect.x1), float(drect.y1)
                    w_pt, h_pt = x1 - x0, y1 - y0
                    # Single line segment (horizontal underline or table border)
                    if len(items) == 1 and items[0][0] == "l":
                        p1, p2 = items[0][1], items[0][2]
                        lx0, ly0 = min(float(p1.x), float(p2.x)), min(float(p1.y), float(p2.y))
                        lx1, ly1 = max(float(p1.x), float(p2.x)), max(float(p1.y), float(p2.y))
                        if abs(ly1 - ly0) <= 2.5 and (lx1 - lx0) >= 35.0:
                            # Likely fill underline if above region is mostly empty text
                            fill_box: BBox = (round(lx0, 2), round(max(0.0, ly0 - 16.0), 2), round(lx1, 2), round(ly0 + 1.0, 2))
                            has_text_above = any(
                                _rects_overlap(fill_box, tb, pad=-2.0) and not _BLANK_LEADER_RE.search(tt)
                                for tb, tt in line_items
                            )
                            if not has_text_above and (lx1 - lx0) <= pw * 0.85:
                                lbl, lbox = _nearest_label_for_bbox(fill_box, line_items)
                                if lbl:
                                    p_regions.append(
                                        RectRegionInfo(
                                            page=idx,
                                            kind="blank_line",
                                            bbox=fill_box,
                                            label=lbl,
                                            label_bbox=lbox,
                                        )
                                    )
                                    continue
                            table_lines.append((round(lx0, 2), round(ly0, 2), round(lx1, 2), round(ly1, 2)))
                    elif 6.0 <= w_pt <= 22.0 and 6.0 <= h_pt <= 22.0 and abs(w_pt - h_pt) <= 5.0:
                        # Small square -> checkbox
                        cbox: BBox = (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))
                        if not any(_rects_overlap(cbox, f.bbox, pad=4.0) for f in p_fields):
                            lbl, lbox = _nearest_label_for_bbox(cbox, line_items, prefer_right_for_checkbox=True)
                            p_boxes.append(CheckboxInfo(page=idx, bbox=cbox, label=lbl or f"checkbox_{len(p_boxes)+1}", label_bbox=lbox))
                    elif w_pt >= 35.0 and h_pt <= 3.0:
                        table_lines.append((round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)))
                    elif w_pt >= 24.0 and 10.0 <= h_pt <= ph * 0.85:
                        rbox: BBox = (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))
                        has_inside = any(_rects_overlap(rbox, tb, pad=-2.0) for tb, _ in line_items)
                        if h_pt <= 80.0 and not has_inside and not any(_rects_overlap(rbox, f.bbox, pad=4.0) for f in p_fields):
                            lbl, lbox = _nearest_label_for_bbox(rbox, line_items)
                            if lbl:
                                p_regions.append(
                                    RectRegionInfo(
                                        page=idx,
                                        kind="blank_rect",
                                        bbox=rbox,
                                        label=lbl,
                                        label_bbox=lbox,
                                    )
                                )
                            else:
                                table_rects.append(rbox)
                        else:
                            table_rects.append(rbox)
            except Exception:
                pass

            # Also inspect text spans for inline underscores/dotted leaders, checkboxes, trailing colons
            for blk in blocks:
                for sp in blk.spans:
                    m_blank = _BLANK_LEADER_RE.search(sp.text)
                    if m_blank and len(sp.text) > 0:
                        sb = sp.bbox
                        ratio_start = m_blank.start() / max(1, len(sp.text))
                        ratio_end = m_blank.end() / max(1, len(sp.text))
                        span_w = max(10.0, sb[2] - sb[0])
                        bx0 = sb[0] + ratio_start * span_w
                        bx1 = max(bx0 + 30.0, sb[0] + ratio_end * span_w)
                        reg_box: BBox = (round(bx0, 2), round(sb[1], 2), round(bx1, 2), round(sb[3], 2))
                        kind: Literal["dotted_line", "blank_line"] = "dotted_line" if "." in m_blank.group(1) else "blank_line"
                        prefix = _clean_label_text(sp.text[: m_blank.start()])
                        if not prefix:
                            prefix, _ = _nearest_label_for_bbox(reg_box, line_items)
                        if prefix and not any(_rects_overlap(reg_box, r.bbox, pad=-1.0) for r in p_regions):
                            p_regions.append(
                                RectRegionInfo(page=idx, kind=kind, bbox=reg_box, label=prefix, label_bbox=sb)
                            )

                    m_ucb = _UNICODE_CHECKBOX_RE.search(sp.text)
                    if m_ucb:
                        sb = sp.bbox
                        ratio_s = m_ucb.start() / max(1, len(sp.text))
                        span_w = max(8.0, sb[2] - sb[0])
                        cx0 = sb[0] + ratio_s * span_w
                        cbox = (round(cx0, 2), round(sb[1], 2), round(cx0 + 12.0, 2), round(sb[3], 2))
                        after = _clean_label_text(sp.text[m_ucb.end() :])
                        before = _clean_label_text(sp.text[: m_ucb.start()])
                        lbl = after or before or _nearest_label_for_bbox(cbox, line_items, prefer_right_for_checkbox=True)[0]
                        if not any(_rects_overlap(cbox, cb.bbox, pad=3.0) for cb in p_boxes):
                            p_boxes.append(
                                CheckboxInfo(
                                    page=idx,
                                    bbox=cbox,
                                    label=lbl or f"checkbox_{len(p_boxes)+1}",
                                    label_bbox=sb,
                                    checked=any(ch in m_ucb.group(1).lower() for ch in ("x", "✓", "✔", "☑", "■")),
                                )
                            )

            raw_txt = (pg.get_text("text") or "").strip()
            pages_out.append(
                PageAnalysis(
                    page_num=idx,
                    width_pt=round(pw, 2),
                    height_pt=round(ph, 2),
                    orientation=orient,
                    margins_pt=margins,
                    columns=cols,
                    blocks=blocks,
                    regions=p_regions,
                    checkboxes=p_boxes,
                    fields=p_fields,
                    images=p_images,
                    table_lines=table_lines,
                    table_rects=table_rects,
                    raw_text=raw_txt,
                    has_rotated_text=has_rot,
                )
            )
            all_fields.extend(p_fields)
            all_regions.extend(p_regions)
            all_checkboxes.extend(p_boxes)
            all_images.extend(p_images)
            raw_page_items.append({"raw": raw_txt})

        # Mark repeating headers/footers cleanly
        headers_set = [t for t, c in top_texts.items() if (c >= 2 or (page_count == 1 and any(b.is_header and b.text == t for b in pages_out[0].blocks)))]
        footers_set = [t for t, c in bottom_texts.items() if (c >= 2 or (page_count == 1 and any(b.is_footer and b.text == t for b in pages_out[0].blocks)))]

        body_font = max(font_weights.items(), key=lambda kv: kv[1])[0] if font_weights else "Helvetica"
        body_size = max(size_weights.items(), key=lambda kv: kv[1])[0] if size_weights else 11.0

        total_chars = sum(len(p.raw_text.strip()) for p in pages_out)
        ocr_used = False

        if all_fields:
            classification: Literal["acroform", "flat_form", "document", "scanned"] = "acroform"
        elif total_chars == 0:
            ok_ocr, ocr_texts, ocr_msg = _ocr_with_tesseract_if_available(path)
            if not ok_ocr:
                classification = "scanned"
                notes.append(ocr_msg or "scanned PDF: install tesseract for OCR")
            else:
                ocr_used = True
                for i_pg, otxt in enumerate(ocr_texts):
                    if i_pg < len(pages_out):
                        pages_out[i_pg].raw_text = otxt
                        if otxt:
                            pages_out[i_pg].blocks.append(
                                TextBlockInfo(
                                    page=i_pg + 1,
                                    text=otxt,
                                    bbox=(54.0, 54.0, pages_out[i_pg].width_pt - 54.0, pages_out[i_pg].height_pt - 54.0),
                                )
                            )
                classification = "document"
                notes.append("OCR text extracted with tesseract.")
        elif (len(all_regions) + len(all_checkboxes)) >= 2:
            classification = "flat_form"
        else:
            classification = "document"

        if classification == "document" and all_fields:
            warnings.append("Document contains interactive form fields.")

        return PdfAnalysis(
            path=str(path),
            engine="pymupdf",
            classification=classification,
            page_count=page_count,
            pages=pages_out,
            fields=all_fields,
            regions=all_regions,
            checkboxes=all_checkboxes,
            images=all_images,
            body_font=body_font,
            body_font_size=body_size,
            headers=headers_set,
            footers=footers_set,
            ocr_used=ocr_used,
            warnings=list(dict.fromkeys(warnings)),
            notes=list(dict.fromkeys(notes)),
        )
    finally:
        doc.close()


def _analyze_with_fallback(path: Path) -> PdfAnalysis:
    """Fallback analyzer using pdfplumber (if installed) else pypdf with reduced layout features."""
    from pypdf import PdfReader

    engine: Literal["pdfplumber", "pypdf"] = "pypdf"
    notes: list[str] = []
    pages_out: list[PageAnalysis] = []
    all_fields: list[FormFieldInfo] = []
    all_regions: list[RectRegionInfo] = []
    all_checkboxes: list[CheckboxInfo] = []

    reader = PdfReader(str(path))
    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError(f"PDF '{path}' has 0 pages.")

    # Extract AcroForm fields from pypdf
    try:
        raw_fields = reader.get_fields() or {}
        for fname, meta in raw_fields.items():
            ft_code = str(meta.get("/FT") or "/Tx")
            ftype: Literal["text", "checkbox", "radio", "choice", "signature", "button"] = "text"
            if ft_code == "/Btn":
                ftype = "checkbox"
            elif ft_code == "/Ch":
                ftype = "choice"
            elif ft_code == "/Sig":
                ftype = "signature"
            val = str(meta.get("/V") or "")
            tooltip = str(meta.get("/TU") or "")
            all_fields.append(
                FormFieldInfo(
                    page=1,
                    name=str(fname),
                    field_type=ftype,
                    tooltip=tooltip,
                    label=tooltip or str(fname),
                    value=val.lstrip("/"),
                )
            )
    except Exception:
        pass

    plumber_doc = None
    try:
        import pdfplumber  # type: ignore

        plumber_doc = pdfplumber.open(str(path))
        engine = "pdfplumber"
        notes.append("Using pdfplumber fallback; install PyMuPDF (`pip install spark_cli[pdf]`) for full styling & rendering.")
    except ImportError:
        notes.append("Using pypdf fallback with reduced layout detection; install PyMuPDF (`pip install spark_cli[pdf]`) for full features.")

    try:
        for idx, page in enumerate(reader.pages, 1):
            mb = page.mediabox
            pw, ph = float(mb.width), float(mb.height)
            orient: Literal["portrait", "landscape"] = "landscape" if pw > ph else "portrait"
            if plumber_doc is not None:
                p_pg = plumber_doc.pages[idx - 1]
                raw_txt = (p_pg.extract_text() or "").strip()
            else:
                raw_txt = (page.extract_text() or "").strip()

            p_blocks: list[TextBlockInfo] = []
            p_regions: list[RectRegionInfo] = []
            p_boxes: list[CheckboxInfo] = []
            y_cursor = 64.0
            for ln in raw_txt.splitlines():
                s = ln.strip()
                if not s:
                    y_cursor += 10.0
                    continue
                b_box: BBox = (54.0, y_cursor, max(120.0, pw - 54.0), y_cursor + 14.0)
                p_blocks.append(TextBlockInfo(page=idx, text=s, bbox=b_box))
                m_b = _BLANK_LEADER_RE.search(s)
                if m_b:
                    lbl = _clean_label_text(s[: m_b.start()]) or "Field"
                    kind: Literal["dotted_line", "blank_line"] = "dotted_line" if "." in m_b.group(1) else "blank_line"
                    p_regions.append(
                        RectRegionInfo(
                            page=idx,
                            kind=kind,
                            bbox=(220.0, y_cursor, pw - 60.0, y_cursor + 14.0),
                            label=lbl,
                            label_bbox=b_box,
                        )
                    )
                m_c = _UNICODE_CHECKBOX_RE.search(s)
                if m_c:
                    lbl = _clean_label_text(s) or f"checkbox_{len(p_boxes)+1}"
                    p_boxes.append(
                        CheckboxInfo(
                            page=idx,
                            bbox=(54.0, y_cursor, 66.0, y_cursor + 12.0),
                            label=lbl,
                            label_bbox=b_box,
                        )
                    )
                y_cursor += 16.0

            p_fields = [f for f in all_fields if f.page == idx]
            pages_out.append(
                PageAnalysis(
                    page_num=idx,
                    width_pt=round(pw, 2),
                    height_pt=round(ph, 2),
                    orientation=orient,
                    blocks=p_blocks,
                    regions=p_regions,
                    checkboxes=p_boxes,
                    fields=p_fields,
                    raw_text=raw_txt,
                )
            )
            all_regions.extend(p_regions)
            all_checkboxes.extend(p_boxes)
    finally:
        if plumber_doc is not None:
            plumber_doc.close()

    total_chars = sum(len(p.raw_text.strip()) for p in pages_out)
    ocr_used = False
    if all_fields:
        classification: Literal["acroform", "flat_form", "document", "scanned"] = "acroform"
    elif total_chars == 0:
        ok_ocr, ocr_texts, ocr_msg = _ocr_with_tesseract_if_available(path)
        if not ok_ocr:
            classification = "scanned"
            notes.append(ocr_msg or "scanned PDF: install tesseract for OCR")
        else:
            ocr_used = True
            for i_pg, otxt in enumerate(ocr_texts):
                if i_pg < len(pages_out):
                    pages_out[i_pg].raw_text = otxt
            classification = "document"
            notes.append("OCR text extracted with tesseract.")
    elif (len(all_regions) + len(all_checkboxes)) >= 2:
        classification = "flat_form"
    else:
        classification = "document"

    return PdfAnalysis(
        path=str(path),
        engine=engine,
        classification=classification,
        page_count=page_count,
        pages=pages_out,
        fields=all_fields,
        regions=all_regions,
        checkboxes=all_checkboxes,
        ocr_used=ocr_used,
        notes=notes,
    )


def analyze_pdf(path: str | Path) -> PdfAnalysis:
    """Inspect a PDF file through the allowlist and classify its structure."""
    safe_path = resolve_office_input(path, action="pdf_analyze")
    try:
        import pymupdf  # noqa: F401

        return _analyze_with_pymupdf(safe_path)
    except ImportError:
        return _analyze_with_fallback(safe_path)
