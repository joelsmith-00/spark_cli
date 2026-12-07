"""Local PowerPoint (.pptx) deck builder, slide reader, and speaker-notes extractor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path

_NAVY = RGBColor(15, 23, 42)
_ACCENT = RGBColor(14, 165, 233)
_SLATE = RGBColor(51, 65, 85)
_MUTED = RGBColor(100, 116, 139)
_WHITE = RGBColor(255, 255, 255)


def _add_accent_bar(slide: Any, *, height_in: float = 0.14) -> None:
    """Add a clean top accent strip across a 16:9 slide."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0),
        Inches(0),
        Inches(13.333),
        Inches(height_in),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = _ACCENT
    bar.line.fill.background()


def build_deck(
    outline: dict[str, Any] | str | Path,
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build a themed 16:9 .pptx deck from a JSON outline file or dictionary."""
    src_path: Optional[Path] = None
    if isinstance(outline, (str, Path)):
        src_path = resolve_office_input(outline, action="pptx_build")
        data = json.loads(src_path.read_text(encoding="utf-8"))
        out_path = resolve_office_output(
            src_path,
            out,
            default_suffix="",
            new_ext=".pptx",
            overwrite=overwrite,
            action="pptx_build",
        )
    else:
        data = dict(outline)
        if out is None:
            raise ValueError("Provide an explicit allowlisted --out path when building a deck from a dict.")
        out_path = check_path(out, mode="write")
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Destination '{out_path}' already exists.")

    title = str(data.get("title") or "Presentation").strip()
    subtitle = str(data.get("subtitle") or "").strip()
    slides_spec = list(data.get("slides") or [])
    total_slides = 1 + len(slides_spec)

    if dry_run:
        return {
            "dry_run": True,
            "action": "pptx_build",
            "input": str(src_path) if src_path else None,
            "output": str(out_path),
            "title": title,
            "slide_count": total_slides,
        }

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Title slide
    title_slide = prs.slides.add_slide(blank_layout)
    bg_band = title_slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0),
        Inches(0),
        Inches(0.45),
        Inches(7.5),
    )
    bg_band.fill.solid()
    bg_band.fill.fore_color.rgb = _NAVY
    bg_band.line.fill.background()
    _add_accent_bar(title_slide, height_in=0.16)

    t_box = title_slide.shapes.add_textbox(Inches(1.1), Inches(2.2), Inches(11.2), Inches(1.8))
    tf = t_box.text_frame
    tf.word_wrap = True
    p_title = tf.paragraphs[0]
    p_title.text = title
    p_title.font.name = "Calibri"
    p_title.font.size = Pt(38)
    p_title.font.bold = True
    p_title.font.color.rgb = _NAVY

    if subtitle:
        p_sub = tf.add_paragraph()
        p_sub.text = subtitle
        p_sub.font.name = "Calibri"
        p_sub.font.size = Pt(20)
        p_sub.font.color.rgb = _MUTED
        p_sub.space_before = Pt(14)

    # Content slides
    for item in slides_spec:
        slide = prs.slides.add_slide(blank_layout)
        _add_accent_bar(slide, height_in=0.12)

        hdr = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(0),
            Inches(0.12),
            Inches(13.333),
            Inches(1.05),
        )
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = _NAVY
        hdr.line.fill.background()

        s_title = str(item.get("title") or "").strip()
        title_box = slide.shapes.add_textbox(Inches(0.75), Inches(0.26), Inches(11.8), Inches(0.8))
        ttf = title_box.text_frame
        ttf.word_wrap = True
        tp = ttf.paragraphs[0]
        tp.text = s_title
        tp.font.name = "Calibri"
        tp.font.size = Pt(26)
        tp.font.bold = True
        tp.font.color.rgb = _WHITE

        bullets = [str(b).strip() for b in (item.get("bullets") or []) if str(b).strip()]
        body_box = slide.shapes.add_textbox(Inches(0.9), Inches(1.55), Inches(11.5), Inches(5.3))
        btf = body_box.text_frame
        btf.word_wrap = True
        for b_idx, b_text in enumerate(bullets):
            bp = btf.paragraphs[0] if b_idx == 0 else btf.add_paragraph()
            bp.text = f"• {b_text}"
            bp.font.name = "Calibri"
            bp.font.size = Pt(19)
            bp.font.color.rgb = _SLATE
            bp.space_after = Pt(12)

        notes = str(item.get("notes") or "").strip()
        if notes:
            slide.notes_slide.notes_text_frame.text = notes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    log_audit_event("office", f"pptx_build({out_path})", "CAUTION", "allowed", f"slides={total_slides}")
    return {
        "dry_run": False,
        "input": str(src_path) if src_path else None,
        "output": str(out_path),
        "title": title,
        "slide_count": total_slides,
    }


def read_pptx(path: str | Path) -> dict[str, Any]:
    """Read slide titles, text, tables, and speaker notes from a .pptx deck."""
    safe_in = resolve_office_input(path, action="pptx_read")
    prs = Presentation(str(safe_in))
    slides_out: list[dict[str, Any]] = []

    for idx, slide in enumerate(prs.slides, 1):
        title_txt = ""
        if slide.shapes.title is not None:
            title_txt = (slide.shapes.title.text or "").strip()

        texts: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                txt = (shape.text_frame.text or "").strip()
                if txt:
                    texts.append(txt)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    row_txt = " | ".join((c.text or "").strip() for c in row.cells if (c.text or "").strip())
                    if row_txt:
                        texts.append(row_txt)

        if not title_txt and texts:
            title_txt = texts[0].splitlines()[0].strip()

        notes_txt = ""
        if getattr(slide, "has_notes_slide", False):
            try:
                notes_txt = (slide.notes_slide.notes_text_frame.text or "").strip()
            except Exception:
                notes_txt = ""

        slides_out.append(
            {
                "slide_no": idx,
                "title": title_txt,
                "texts": texts,
                "notes": notes_txt,
            }
        )

    log_audit_event("office", f"pptx_read({safe_in})", "SAFE", "allowed", f"slides={len(slides_out)}")
    return {
        "path": str(safe_in),
        "slide_count": len(slides_out),
        "slides": slides_out,
    }


def extract_notes(path: str | Path) -> list[dict[str, Any]]:
    """Extract speaker notes per slide from a .pptx presentation."""
    info = read_pptx(path)
    return [
        {"slide_no": s["slide_no"], "title": s["title"], "notes": s["notes"]}
        for s in info["slides"]
    ]
