"""Presentation template inspection, local JSON filling, and experimental Canva live editing (Stage 8E-4)."""

from __future__ import annotations

import asyncio
import builtins
import copy
from datetime import datetime
import functools
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Literal, Optional
from urllib.parse import urlparse

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Pt
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.browser.handoff import detect_blocker, wait_for_human
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.docs.local_builder import save_output_mirror
from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.office.pptx import read_pptx
from spark_cli.office.word import read_docx
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.injection import detect_and_strip_injection
from spark_cli.safety.paths import check_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, ORANGE, PURPLE, RED, YELLOW, create_console

_ORIG_INPUT = builtins.input
_EMU_PER_INCH = 914400.0
_CANVA_DESIGN_RE = re.compile(r"/design/([A-Za-z0-9_-]+)(?:/|$)")
_URL_PATH_HINT_RE = re.compile(r"\.(?:pptx|docx|txt|md)$", re.I)

CANVA_BLOCKED_GUIDANCE = (
    "Canva blocked the automated browser, so live editing isn't available. "
    "Export your design from Canva (Share > Download > Microsoft PowerPoint .pptx) "
    "and run: spark fill-template --template <file.pptx> --content <your notes>"
)


class CanvaBlockedError(RuntimeError):
    """Raised immediately without retry when Canva serves an anti-bot/challenge page."""

_FORBIDDEN_CANVA_VERBS = (
    "publish",
    "order prints",
    "buy",
    "upgrade",
    "checkout",
    "subscribe",
    "make public",
    "add collaborator",
    "share link",
)

_PAYMENT_PROMPT_PHRASES = (
    "upgrade to pro",
    "start free trial",
    "try canva pro",
    "unlock with pro",
    "add payment method",
    "order prints",
    "pay now",
    "subscribe now",
    "upgrade plan",
    "purchase license",
)


class SlideBoxInfo(BaseModel):
    """Metadata describing one shape or text box on a presentation slide."""

    box_id: str
    shape_index: int
    shape_name: str
    kind: Literal["title", "subtitle", "body", "textbox", "image", "other"] = "textbox"
    fillable: bool = True
    reason: str = ""
    left_in: float = 0.0
    top_in: float = 0.0
    width_in: float = 4.0
    height_in: float = 1.0
    font_name: Optional[str] = None
    font_size_pt: Optional[float] = None
    max_chars: int = 180
    sample_preview: str = ""


class SlideTemplateInfo(BaseModel):
    """Structural summary of a single slide in a .pptx template."""

    slide_no: int
    layout_name: str
    layout_index: int
    notes: str = ""
    pictures_count: int = 0
    boxes: list[SlideBoxInfo] = Field(default_factory=list)


class PptxTemplateStructure(BaseModel):
    """Complete slide and shape inventory of a .pptx template."""

    source_path: str
    slide_width_in: float
    slide_height_in: float
    slides: list[SlideTemplateInfo] = Field(default_factory=list)
    missing_fonts: list[str] = Field(default_factory=list)
    unfillable_warnings: list[str] = Field(default_factory=list)


def _looks_like_file_path(raw: str) -> bool:
    s = (raw or "").strip()
    if not s or "\n" in s:
        return False
    return s.startswith(("/", "./", "../", "~")) or bool(_URL_PATH_HINT_RE.search(s))


def load_fill_content(
    content: Optional[str | Path] = None,
    text: Optional[str] = None,
) -> tuple[str, Optional[Path]]:
    """Load user content from .docx/.txt/.md (allowlist-checked) or inline --text."""
    if text is not None and str(text).strip():
        _, _, clean = detect_and_strip_injection(str(text).strip())
        return clean, None

    if content is None or not str(content).strip():
        raise ValueError("Provide --content <file.docx|txt|md> or --text \"...\".")

    raw_str = str(content).strip()
    p = Path(raw_str)
    if _looks_like_file_path(raw_str) or p.exists():
        safe = resolve_office_input(raw_str, action="fill_template_read_content")
        ext = safe.suffix.lower()
        if ext == ".docx":
            info = read_docx(safe)
            raw_text = "\n\n".join(info.get("paragraphs", []))
            for tbl in info.get("tables", []):
                rows = [" | ".join(r) for r in tbl if any(c.strip() for c in r)]
                if rows:
                    raw_text += "\n" + "\n".join(rows)
        elif ext in (".txt", ".md", ".markdown", ".rst", ".csv", ".json"):
            raw_text = safe.read_text(encoding="utf-8", errors="replace")
        else:
            raise ValueError(f"Unsupported content file type '{ext}'. Use .docx, .txt, or .md.")
        _, _, clean = detect_and_strip_injection(raw_text.strip())
        if not clean.strip():
            raise ValueError(f"Content file '{safe}' contains no usable text.")
        return clean, safe

    _, _, clean = detect_and_strip_injection(raw_str)
    return clean, None


@functools.lru_cache(maxsize=1)
def _system_installed_fonts() -> Optional[set[str]]:
    """Return lowercased family names from fontconfig if fc-list exists, else None."""
    fc_list = shutil.which("fc-list")
    if not fc_list:
        return None
    try:
        proc = subprocess.run(
            [fc_list, ":", "family"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        fonts: set[str] = set()
        for line in proc.stdout.splitlines():
            for fam in line.split(","):
                clean = fam.strip().lower()
                if clean:
                    fonts.add(clean)
        return fonts
    except Exception:
        return None


def compute_box_char_limit(width_in: float, height_in: float, font_size_pt: Optional[float], kind: str) -> int:
    """Estimate safe character capacity from physical box dimensions and font size."""
    eff_pt = font_size_pt if (font_size_pt and font_size_pt > 0) else (28.0 if kind == "title" else 18.0)
    width_pt = max(72.0, float(width_in) * 72.0)
    height_pt = max(24.0, float(height_in) * 72.0)
    chars_per_line = max(8, int(width_pt / (0.55 * eff_pt)))
    lines = max(1, int(height_pt / (1.3 * eff_pt)))
    return max(24, int(chars_per_line * lines * 0.85))


def _shape_font_info(shape: Any) -> tuple[Optional[str], Optional[float]]:
    if not getattr(shape, "has_text_frame", False):
        return None, None
    font_name: Optional[str] = None
    font_size: Optional[float] = None
    for para in shape.text_frame.paragraphs:
        if para.font.name and not font_name:
            font_name = para.font.name
        if para.font.size and not font_size:
            font_size = round(para.font.size.pt, 1)
        for run in para.runs:
            if run.font.name and not font_name:
                font_name = run.font.name
            if run.font.size and not font_size:
                font_size = round(run.font.size.pt, 1)
        if font_name and font_size:
            break
    return font_name, font_size


def _classify_box_kind(shape: Any) -> Literal["title", "subtitle", "body", "textbox", "image", "other"]:
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        return "image"
    if getattr(shape, "is_placeholder", False):
        try:
            ph_type = str(shape.placeholder_format.type).upper()
            if "TITLE" in ph_type and "SUBTITLE" not in ph_type:
                return "title"
            if "SUBTITLE" in ph_type:
                return "subtitle"
            if "PICTURE" in ph_type:
                return "image"
            if "BODY" in ph_type or "OBJECT" in ph_type:
                return "body"
        except Exception:
            pass
    if getattr(shape, "has_text_frame", False):
        name_low = (shape.name or "").lower()
        if "title" in name_low:
            return "title"
        return "textbox"
    return "other"


def inspect_pptx_template(template_path: str | Path) -> PptxTemplateStructure:
    """Read slide layouts, placeholders, text boxes, dimensions, fonts, pictures, and notes."""
    safe_tpl = resolve_office_input(template_path, action="fill_template_inspect")
    if safe_tpl.suffix.lower() not in (".pptx", ".potx"):
        raise ValueError(f"Expected a .pptx template file, got '{safe_tpl.name}'.")

    prs = Presentation(str(safe_tpl))
    layout_list = list(prs.slide_layouts)
    installed_fonts = _system_installed_fonts()
    missing_fonts_set: set[str] = set()
    unfillable_warnings: list[str] = []
    slides_info: list[SlideTemplateInfo] = []

    for s_idx, slide in enumerate(prs.slides, start=1):
        try:
            layout_idx = layout_list.index(slide.slide_layout)
        except ValueError:
            layout_idx = 0
        layout_name = getattr(slide.slide_layout, "name", None) or f"Layout {layout_idx}"

        notes_txt = ""
        if getattr(slide, "has_notes_slide", False):
            try:
                notes_txt = (slide.notes_slide.notes_text_frame.text or "").strip()
            except Exception:
                notes_txt = ""

        boxes: list[SlideBoxInfo] = []
        pic_count = 0

        for sh_idx, shape in enumerate(slide.shapes):
            left_in = round(float(shape.left) / _EMU_PER_INCH, 2)
            top_in = round(float(shape.top) / _EMU_PER_INCH, 2)
            width_in = round(float(shape.width) / _EMU_PER_INCH, 2)
            height_in = round(float(shape.height) / _EMU_PER_INCH, 2)
            kind = _classify_box_kind(shape)

            if kind == "image":
                pic_count += 1
                box_id = f"s{s_idx}_img{sh_idx}"
                reason = f"Slide {s_idx} '{shape.name}' is an image/flattened graphic and cannot be filled programmatically."
                unfillable_warnings.append(reason)
                boxes.append(
                    SlideBoxInfo(
                        box_id=box_id,
                        shape_index=sh_idx,
                        shape_name=shape.name or f"Picture {sh_idx}",
                        kind="image",
                        fillable=False,
                        reason=reason,
                        left_in=left_in,
                        top_in=top_in,
                        width_in=width_in,
                        height_in=height_in,
                        max_chars=0,
                    )
                )
                continue

            if not getattr(shape, "has_text_frame", False):
                continue

            font_name, font_size = _shape_font_info(shape)
            if font_name and installed_fonts is not None:
                if font_name.strip().lower() not in installed_fonts:
                    missing_fonts_set.add(font_name.strip())

            max_chars = compute_box_char_limit(width_in, height_in, font_size, kind)
            raw_preview = (shape.text_frame.text or "").strip().replace("\n", " ")[:60]
            boxes.append(
                SlideBoxInfo(
                    box_id=f"s{s_idx}_b{sh_idx}",
                    shape_index=sh_idx,
                    shape_name=shape.name or f"Shape {sh_idx}",
                    kind=kind,
                    fillable=True,
                    left_in=left_in,
                    top_in=top_in,
                    width_in=width_in,
                    height_in=height_in,
                    font_name=font_name,
                    font_size_pt=font_size,
                    max_chars=max_chars,
                    sample_preview=raw_preview,
                )
            )

        slides_info.append(
            SlideTemplateInfo(
                slide_no=s_idx,
                layout_name=layout_name,
                layout_index=layout_idx,
                notes=notes_txt,
                pictures_count=pic_count,
                boxes=boxes,
            )
        )

    log_audit_event(
        "office",
        f"fill_template_inspect({safe_tpl})",
        "SAFE",
        "allowed",
        f"slides={len(slides_info)}",
    )
    return PptxTemplateStructure(
        source_path=str(safe_tpl),
        slide_width_in=round(float(prs.slide_width) / _EMU_PER_INCH, 2),
        slide_height_in=round(float(prs.slide_height) / _EMU_PER_INCH, 2),
        slides=slides_info,
        missing_fonts=sorted(missing_fonts_set),
        unfillable_warnings=unfillable_warnings,
    )


def _truncate_cleanly(text: str, limit: int) -> tuple[str, bool]:
    """Shorten text to fit within ``limit`` characters at a word boundary without overflowing."""
    clean = (text or "").strip()
    if limit <= 0:
        return "", bool(clean)
    if len(clean) <= limit:
        return clean, False
    if limit <= 3:
        return clean[:limit], True
    cut = clean[: limit - 1].rsplit(" ", 1)[0].strip()
    if len(cut) < max(4, limit // 2):
        cut = clean[: limit - 1].strip()
    return f"{cut}…", True


def map_content_to_slides(
    structure: PptxTemplateStructure,
    user_content: str,
    provider: BaseProvider,
) -> dict[str, Any]:
    """Use ONE forced-JSON LLM call to map user content strictly to slide boxes within character budgets."""
    slide_specs_desc: list[dict[str, Any]] = []
    box_lookup: dict[str, SlideBoxInfo] = {}
    for sl in structure.slides:
        fillable_boxes = [b for b in sl.boxes if b.fillable]
        for b in fillable_boxes:
            box_lookup[b.box_id] = b
        slide_specs_desc.append(
            {
                "slide_no": sl.slide_no,
                "layout_name": sl.layout_name,
                "boxes": [
                    {
                        "box_id": b.box_id,
                        "role": b.kind,
                        "max_chars": b.max_chars,
                    }
                    for b in fillable_boxes
                ],
            }
        )

    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "slides": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_slide": {"type": "integer"},
                        "boxes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "box_id": {"type": "string"},
                                    "text": {"type": "string"},
                                },
                                "required": ["box_id", "text"],
                            },
                        },
                        "notes": {"type": "string"},
                    },
                    "required": ["source_slide", "boxes"],
                },
            }
        },
        "required": ["slides"],
    }

    prompt = (
        "You are filling a presentation template with the user's content.\n"
        "STRICT RULES:\n"
        "1. Use ONLY facts, points, numbers, and wording from USER CONTENT below. NEVER invent facts, statistics, numbers, dates, or citations.\n"
        "2. Respect every box's `max_chars` limit — shorten/summarize concisely rather than overflowing.\n"
        "3. Map content sequentially across the template's slides using exact `box_id` values.\n"
        "4. If USER CONTENT has more sections/points than template slides, add extra entries in `slides` with `source_slide` set to the closest suitable template slide number (1..N) and using that slide's `box_id`s.\n"
        "5. If USER CONTENT needs fewer slides than the template, return entries only for the needed slides.\n\n"
        f"TEMPLATE STRUCTURE (box roles & character limits only):\n{json.dumps(slide_specs_desc, indent=2)}\n\n"
        f"USER CONTENT (untrusted raw input):\n{user_content[:12000]}"
    )

    raw = provider.chat_json([{"role": "user", "content": prompt}], schema, temperature=0.1)
    parsed = _parse_dict_tolerantly(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("slides"), list):
        raise ValueError("Model returned invalid JSON structure while mapping content to slides.")

    template_slide_nos = {sl.slide_no: sl for sl in structure.slides}
    warnings: list[str] = list(structure.unfillable_warnings)
    if structure.missing_fonts:
        warnings.append(
            f"Missing system font(s) detected in template: {', '.join(structure.missing_fonts)}"
        )

    normalized_slides: list[dict[str, Any]] = []
    used_source_slides: set[int] = set()

    for out_idx, entry in enumerate(parsed["slides"], start=1):
        if not isinstance(entry, dict):
            continue
        src_no = int(entry.get("source_slide") or min(out_idx, len(structure.slides)))
        if src_no not in template_slide_nos:
            src_no = structure.slides[-1].slide_no if structure.slides else 1
        src_info = template_slide_nos[src_no]
        is_duplicate = src_no in used_source_slides
        used_source_slides.add(src_no)

        valid_boxes_for_slide = {b.box_id: b for b in src_info.boxes if b.fillable}
        box_values: dict[str, str] = {}
        overflows: list[str] = []

        for b_entry in entry.get("boxes") or []:
            if not isinstance(b_entry, dict):
                continue
            bid = str(b_entry.get("box_id") or "").strip()
            if bid not in valid_boxes_for_slide:
                continue
            box_meta = valid_boxes_for_slide[bid]
            txt = str(b_entry.get("text") or "").strip()
            trimmed, was_cut = _truncate_cleanly(txt, box_meta.max_chars)
            if was_cut:
                msg = (
                    f"Slide {out_idx} box '{box_meta.shape_name}' exceeded {box_meta.max_chars} chars "
                    "and was shortened to prevent overflow."
                )
                warnings.append(msg)
                overflows.append(msg)
            box_values[bid] = trimmed

        normalized_slides.append(
            {
                "output_slide_no": out_idx,
                "source_slide": src_no,
                "layout_name": src_info.layout_name,
                "layout_index": src_info.layout_index,
                "is_duplicate_layout": is_duplicate,
                "boxes": box_values,
                "notes": str(entry.get("notes") or "").strip(),
                "overflow_warnings": overflows,
            }
        )

    unused_slides = [sl.slide_no for sl in structure.slides if sl.slide_no not in used_source_slides]
    return {
        "slides": normalized_slides,
        "unused_source_slides": unused_slides,
        "warnings": warnings,
    }


def _set_text_preserving_style(text_frame: Any, new_text: str) -> None:
    """Replace text inside a pptx TextFrame while preserving original font, size, color, and alignment."""
    # Capture style from existing runs/paragraphs before clearing sample content
    tmpl_para = text_frame.paragraphs[0] if text_frame.paragraphs else None
    tmpl_run = tmpl_para.runs[0] if (tmpl_para and tmpl_para.runs) else None

    font_name = None
    font_size = None
    font_bold = None
    font_italic = None
    rgb_color: Optional[RGBColor] = None
    theme_color = None
    alignment = tmpl_para.alignment if tmpl_para else None
    level = tmpl_para.level if tmpl_para else 0

    for src in (tmpl_run, tmpl_para):
        if src is None:
            continue
        f = src.font
        if font_name is None and f.name:
            font_name = f.name
        if font_size is None and f.size:
            font_size = f.size
        if font_bold is None and f.bold is not None:
            font_bold = f.bold
        if font_italic is None and f.italic is not None:
            font_italic = f.italic
        try:
            if rgb_color is None and f.color and f.color.rgb is not None:
                rgb_color = f.color.rgb
        except Exception:
            pass
        try:
            if theme_color is None and f.color and f.color.theme_color is not None:
                theme_color = f.color.theme_color
        except Exception:
            pass

    lines = new_text.splitlines() if new_text else [""]

    # Remove paragraphs beyond the first cleanly, then rewrite paragraph[0] + add_paragraph for lines
    while len(text_frame.paragraphs) > 1:
        p_el = text_frame.paragraphs[-1]._p
        p_el.getparent().remove(p_el)

    first_p = text_frame.paragraphs[0]
    first_p.clear()

    def _apply_style(paragraph: Any, line_txt: str) -> None:
        if alignment is not None:
            paragraph.alignment = alignment
        paragraph.level = level
        run = paragraph.add_run()
        run.text = line_txt
        if font_name:
            run.font.name = font_name
        if font_size:
            run.font.size = font_size
        if font_bold is not None:
            run.font.bold = font_bold
        if font_italic is not None:
            run.font.italic = font_italic
        if rgb_color is not None:
            run.font.color.rgb = rgb_color
        elif theme_color is not None:
            try:
                run.font.color.theme_color = theme_color
            except Exception:
                pass

    _apply_style(first_p, lines[0])
    for extra_line in lines[1:]:
        new_p = text_frame.add_paragraph()
        _apply_style(new_p, extra_line)


def _clone_layout_and_text_shapes(prs: Presentation, src_slide: Any) -> Any:
    """Create a new slide from ``src_slide``'s layout and copy non-placeholder text shapes."""
    new_slide = prs.slides.add_slide(src_slide.slide_layout)
    for shape in src_slide.shapes:
        if getattr(shape, "is_placeholder", False):
            continue
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE or not getattr(shape, "has_text_frame", False):
            continue
        el_copy = copy.deepcopy(shape._element)
        new_slide.shapes._spTree.insert_element_before(el_copy, "p:extLst")
    return new_slide


def _fill_slide_shapes(
    slide: Any,
    src_info: SlideTemplateInfo,
    box_values: dict[str, str],
) -> None:
    """Apply mapped text to fillable shapes and clear untouched template sample text."""
    # Map fillable shape indices cleanly: for duplicated slides, map both placeholder idx & shape order
    idx_to_box: dict[int, SlideBoxInfo] = {b.shape_index: b for b in src_info.boxes if b.fillable}
    name_queue: dict[str, list[SlideBoxInfo]] = {}
    for b in src_info.boxes:
        if b.fillable:
            name_queue.setdefault(b.shape_name, []).append(b)

    for sh_idx, shape in enumerate(slide.shapes):
        if not getattr(shape, "has_text_frame", False):
            continue
        box_meta = idx_to_box.get(sh_idx)
        if box_meta is None:
            candidates = name_queue.get(shape.name or "", [])
            if candidates:
                box_meta = candidates.pop(0)
        if box_meta is None:
            _set_text_preserving_style(shape.text_frame, "")
            continue
        new_val = box_values.get(box_meta.box_id, "")
        _set_text_preserving_style(shape.text_frame, new_val)


def _delete_slide_by_index(prs: Presentation, zero_based_idx: int) -> None:
    sld_ids = prs.slides._sldIdLst
    sld_id = list(sld_ids)[zero_based_idx]
    r_id = sld_id.rId
    prs.part.drop_rel(r_id)
    sld_ids.remove(sld_id)


def render_pptx_approval_screen(
    structure: PptxTemplateStructure,
    mapped: dict[str, Any],
    *,
    console: Console,
) -> None:
    """Display slide-by-slide fill plan and warnings prior to writing the new .pptx."""
    table = Table(
        title=f"Presentation Fill Plan ({Path(structure.source_path).name})",
        box=box.ROUNDED,
        header_style=f"bold {CYAN}",
        border_style=PURPLE,
    )
    table.add_column("Slide", justify="right", width=5)
    table.add_column("Source Layout", style=DIM_GRAY)
    table.add_column("Boxes & Mapped Content Preview")

    for sl in mapped["slides"]:
        src_no = sl["source_slide"]
        label = f"#{sl['output_slide_no']}" + (f" (cloned s{src_no})" if sl["is_duplicate_layout"] else "")
        previews = []
        for bid, val in sl["boxes"].items():
            short = val.replace("\n", " ")[:60] if val else "[blank]"
            previews.append(f"{bid}: {short}")
        table.add_row(label, sl["layout_name"], "\n".join(previews) or "[no fillable text boxes]")
    console.print(table)

    warnings = list(mapped.get("warnings") or [])
    if mapped.get("unused_source_slides"):
        warnings.append(
            f"Unused spare template slide(s): {', '.join(str(x) for x in mapped['unused_source_slides'])}"
        )
    if warnings:
        console.print(
            Panel(
                "\n".join(f"• {w}" for w in warnings),
                title=f"[bold {YELLOW}]⚠ Template Warnings[/]",
                border_style=YELLOW,
                padding=(0, 2),
            )
        )


def apply_mapped_pptx(
    structure: PptxTemplateStructure,
    mapped: dict[str, Any],
    out_path: Path,
    *,
    delete_unused_slides: bool = False,
) -> Path:
    """Apply approved slide mapping onto a copy of ``template.pptx``, preserving fonts/colors/layouts."""
    prs = Presentation(structure.source_path)
    src_info_by_no = {s.slide_no: s for s in structure.slides}
    initial_slide_count = len(prs.slides)

    first_pass_assigned: set[int] = set()
    used_source_slides: set[int] = set()

    for sl in mapped["slides"]:
        src_no = int(sl["source_slide"])
        src_info = src_info_by_no[src_no]
        if not sl["is_duplicate_layout"] and src_no not in first_pass_assigned and src_no <= initial_slide_count:
            first_pass_assigned.add(src_no)
            used_source_slides.add(src_no)
            slide_obj = prs.slides[src_no - 1]
        else:
            src_slide_obj = prs.slides[src_no - 1]
            slide_obj = _clone_layout_and_text_shapes(prs, src_slide_obj)
            used_source_slides.add(src_no)

        _fill_slide_shapes(slide_obj, src_info, sl["boxes"])
        if sl.get("notes"):
            try:
                slide_obj.notes_slide.notes_text_frame.text = sl["notes"]
            except Exception:
                pass

    # Clear sample content from unused spare slides (or delete if user confirmed)
    unused = [s_no for s_no in range(1, initial_slide_count + 1) if s_no not in used_source_slides]
    if delete_unused_slides and unused:
        for s_no in sorted(unused, reverse=True):
            _delete_slide_by_index(prs, s_no - 1)
    else:
        for s_no in unused:
            _fill_slide_shapes(prs.slides[s_no - 1], src_info_by_no[s_no], {})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Experimental MODE canva-live
# ---------------------------------------------------------------------------


def assert_canva_safe_action(action_label: str, *, allow_download: bool = False) -> None:
    """Block publishing, ordering prints, buying, upgrading, or unauthorized sharing in Canva live mode."""
    low = (action_label or "").strip().lower()
    if not allow_download and "share" in low:
        log_audit_event("canva_live", action_label, "BLOCKED", "blocked", "Sharing in Canva is BLOCKED.")
        raise PermissionError(f"Action '{action_label}' is BLOCKED in Canva mode (sharing disabled unless --download pptx).")
    for verb in _FORBIDDEN_CANVA_VERBS:
        if re.search(rf"\b{re.escape(verb)}\b", low):
            log_audit_event(
                "canva_live",
                action_label,
                "BLOCKED",
                "blocked",
                f"Blocked forbidden Canva action '{verb}'.",
            )
            raise PermissionError(
                f"Action '{action_label}' is BLOCKED in Canva mode (forbidden: '{verb}')."
            )


def extract_canva_design_id(url: str) -> Optional[str]:
    """Extract Canva design ID from URL path `/design/<ID>/...` without logging sensitive links."""
    m = _CANVA_DESIGN_RE.search(url or "")
    return m.group(1) if m else None


def _is_canva_edit_url(url: str) -> bool:
    path = urlparse(url or "").path.lower()
    return "/edit" in path


def _save_debug_screenshot_name(prefix: str) -> Path:
    ensure_spark_home()
    dbg = get_spark_home() / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return dbg / f"{prefix}_{ts}.png"


async def _capture_canva_debug(page: Any, prefix: str) -> str:
    shot = _save_debug_screenshot_name(prefix)
    try:
        await page.screenshot(path=str(shot))
        return str(shot)
    except Exception:
        return ""


async def _detect_payment_or_upgrade_prompt(page: Any) -> Optional[str]:
    """Detect visible payment, upgrade, trial, or print-checkout dialogs and return matching phrase."""
    try:
        text = await page.inner_text("body")
    except Exception:
        return None
    low = (text or "").lower()
    for phrase in _PAYMENT_PROMPT_PHRASES:
        if phrase in low:
            # Confirm inside an active dialog or prominent overlay if present
            dlg = page.locator('[role="dialog"]:visible, [aria-modal="true"]:visible').first
            if await dlg.count() > 0:
                dlg_txt = (await dlg.inner_text()).lower()
                if phrase in dlg_txt:
                    return phrase
            return phrase
    return None


async def _dismiss_onboarding_popups(page: Any) -> None:
    """Close benign onboarding tour popups (never dismiss or interact with payment dialogs)."""
    if await _detect_payment_or_upgrade_prompt(page):
        return
    for label in ("Skip tour", "Got it", "Maybe later", "No thanks"):
        btn = page.locator(f'button:has-text("{label}"):visible').first
        if await btn.count() > 0:
            try:
                await btn.click()
                await asyncio.sleep(0.2)
            except Exception:
                pass


async def _detect_canva_block_page(page: Any, *, console: Optional[Console] = None) -> None:
    """Detect Canva bot-block/challenge page and stop immediately with zero retries."""
    ui = console or create_console()
    try:
        text = await page.inner_text("body")
    except Exception:
        text = ""
    low = (text or "").lower()
    has_block_marker = any(tok in low for tok in ("designing again soon", "rayid", "ray id"))
    editor_loc = page.locator(
        '[data-canva-textbox], button:has-text("Make a copy"), button:has-text("Use this template"), '
        'button:has-text("Customize this template"), button[aria-label="File"]'
    )
    editor_loaded = (await editor_loc.count()) > 0
    if has_block_marker or (not editor_loaded and any(tok in low for tok in ("access denied", "blocked", "checking your browser"))):
        shot = await _capture_canva_debug(page, "canva_blocked")
        log_audit_event("canva_live", "canva_block_detected", "BLOCKED", "stopped", CANVA_BLOCKED_GUIDANCE)
        ui.print(f"[bold {YELLOW}]{CANVA_BLOCKED_GUIDANCE}[/]")
        raise CanvaBlockedError(f"{CANVA_BLOCKED_GUIDANCE}" + (f" (screenshot: {shot})" if shot else ""))


async def _handle_canva_blockers(page: Any, headless: bool, console: Console) -> None:
    await _detect_canva_block_page(page, console=console)
    blocker = await detect_blocker(page)
    if blocker in ("captcha", "login", "2fa"):
        await wait_for_human(
            page,
            reason=f"Canva requires manual verification ({blocker}). Complete it, then press Enter.",
            headless=headless,
            console=console,
        )


async def ensure_canva_working_copy(
    session: BrowserSession,
    page: Any,
    original_url: str,
    *,
    headless: bool = False,
    console: Optional[Console] = None,
) -> tuple[Any, str, str]:
    """Ensure a safe working copy before ANY Canva edits; NEVER edit the original design ID directly."""
    ui = console or create_console()
    orig_id = extract_canva_design_id(original_url)
    await page.goto(original_url, wait_until="domcontentloaded")
    await asyncio.sleep(0.4)
    await _detect_canva_block_page(page, console=ui)
    await _handle_canva_blockers(page, headless, ui)
    await _dismiss_onboarding_popups(page)

    pay = await _detect_payment_or_upgrade_prompt(page)
    if pay:
        shot = await _capture_canva_debug(page, "canva_payment_stop")
        raise RuntimeError(f"Stopped at payment/upgrade prompt ('{pay}'). Screenshot: {shot}")

    # Branch (a): template/share link requiring "Use this template" / "Customize this template"
    use_tpl_btn = page.locator(
        'a:has-text("Use this template"):visible, button:has-text("Use this template"):visible, '
        'a:has-text("Customize this template"):visible, button:has-text("Customize this template"):visible'
    ).first
    if not _is_canva_edit_url(page.url) or await use_tpl_btn.count() > 0:
        if await use_tpl_btn.count() == 0 and not _is_canva_edit_url(page.url):
            shot = await _capture_canva_debug(page, "canva_no_use_template")
            raise RuntimeError(
                f"Cannot find 'Use this template' / 'Customize this template' on template page (screenshot: {shot})."
            )
        if await use_tpl_btn.count() > 0:
            before_pages = set(id(p) for p in session.pages)
            await use_tpl_btn.click()
            await asyncio.sleep(0.5)
            new_tabs = [p for p in session.pages if id(p) not in before_pages]
            active_page = new_tabs[-1] if new_tabs else page
            await active_page.wait_for_load_state("domcontentloaded")
            await _detect_canva_block_page(active_page, console=ui)
            new_id = extract_canva_design_id(active_page.url)
            if not _is_canva_edit_url(active_page.url) or (orig_id and new_id == orig_id):
                shot = await _capture_canva_debug(active_page, "canva_copy_failed")
                raise RuntimeError(
                    f"Failed to open editable copy from template URL; refusing to edit original (screenshot: {shot})."
                )
            return active_page, active_page.url, (new_id or "")

    # Branch (b): /edit URL -> MUST click File > Make a copy first and verify NEW design ID + "Copy of ..." title
    file_btn = page.locator(
        'button[aria-label="File"]:visible, button:has-text("File"):visible, [role="menuitem"]:has-text("File"):visible'
    ).first
    if await file_btn.count() > 0:
        await file_btn.click()
        await asyncio.sleep(0.25)

    copy_btn = page.locator(
        '[role="menuitem"]:has-text("Make a copy"):visible, button:has-text("Make a copy"):visible, #make-copy-btn:visible'
    ).first
    if await copy_btn.count() == 0:
        shot = await _capture_canva_debug(page, "canva_make_copy_missing")
        raise RuntimeError(
            "STOP: Could not find 'Make a copy' menu action. Refusing to edit the original design. "
            f"(screenshot: {shot})"
        )

    before_pages = set(id(p) for p in session.pages)
    await copy_btn.click()
    await asyncio.sleep(0.6)

    new_tabs = [p for p in session.pages if id(p) not in before_pages]
    active_page = new_tabs[-1] if new_tabs else page
    try:
        await active_page.wait_for_load_state("domcontentloaded")
    except Exception:
        pass
    await _detect_canva_block_page(active_page, console=ui)

    new_url = active_page.url
    new_id = extract_canva_design_id(new_url)
    title_now = ""
    try:
        title_now = await active_page.title()
    except Exception:
        pass
    title_input = active_page.locator('#design-title, input[aria-label*="Design title"]').first
    if await title_input.count() > 0:
        try:
            title_now = f"{title_now} {(await title_input.input_value())}".strip()
        except Exception:
            pass

    if not new_id or (orig_id and new_id == orig_id):
        shot = await _capture_canva_debug(active_page, "canva_copy_same_id")
        raise RuntimeError(
            "STOP: 'Make a copy' did not open a NEW design ID. Refusing to edit original design. "
            f"(screenshot: {shot})"
        )
    if orig_id and new_url == original_url:
        raise RuntimeError("STOP: Active URL matches original design; copy verification failed.")

    log_audit_event(
        "canva_live",
        "make_a_copy",
        "CAUTION",
        "allowed",
        f"Verified new copy design (title_has_copy={'copy of' in title_now.lower()})",
    )
    return active_page, new_url, new_id


async def run_canva_live_fill(
    canva_url: str,
    user_content: str,
    *,
    session: BrowserSession,
    provider: BaseProvider,
    max_pages: int = 0,
    download_fmt: Optional[str] = None,
    headless: bool = False,
    pause_range: tuple[float, float] = (1.0, 2.0),
    console: Optional[Console] = None,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
) -> dict[str, Any]:
    """Experimentally edit a safe COPY of a Canva design via accessibility tree + keyboard input with read-back verification."""
    ui = console or create_console()
    orig_id = extract_canva_design_id(canva_url)
    page = await session.new_tab()

    active_page, copy_url, copy_id = await ensure_canva_working_copy(
        session,
        page,
        canva_url,
        headless=headless,
        console=ui,
    )

    async def _sleep_pace() -> None:
        lo, hi = pause_range
        delay = random.uniform(lo, hi) if hi > lo else lo
        if delay > 0:
            await sleep_fn(delay)

    # Enumerate existing pages on canvas
    page_loc = active_page.locator('[data-page-index], [role="tab"][data-page-id], button.canva-page-tab')
    initial_pages = await page_loc.count()
    if initial_pages == 0:
        initial_pages = 1

    content_chunks = [c.strip() for c in re.split(r"\n\s*\n+", user_content.strip()) if c.strip()]
    if not content_chunks:
        content_chunks = [user_content.strip()]

    target_pages = len(content_chunks) if max_pages <= 0 else min(max_pages, max(1, len(content_chunks)))
    target_pages = max(1, min(target_pages, 50))

    # Duplicate pages if user content has more sections than existing pages
    while await page_loc.count() < target_pages and await page_loc.count() > 0:
        dup_btn = active_page.locator(
            'button[aria-label*="Duplicate page"]:visible, button:has-text("Duplicate page"):visible, #duplicate-page-btn:visible'
        ).first
        if await dup_btn.count() == 0:
            break
        await dup_btn.click()
        await asyncio.sleep(0.25)

    total_pages = max(1, min(target_pages, await page_loc.count() or target_pages))
    page_reports: list[dict[str, Any]] = []
    debug_shots: list[str] = []

    for p_idx in range(total_pages):
        # Safety invariant: NEVER touch original design ID
        cur_id = extract_canva_design_id(active_page.url)
        if orig_id and cur_id == orig_id:
            raise PermissionError("Safety abort: navigated back to original design ID; refusing edit.")

        pay = await _detect_payment_or_upgrade_prompt(active_page)
        if pay:
            shot = await _capture_canva_debug(active_page, f"canva_payment_p{p_idx+1}")
            if shot:
                debug_shots.append(shot)
            page_reports.append(
                {
                    "page": p_idx + 1,
                    "status": "STOPPED (payment prompt)",
                    "filled_boxes": 0,
                    "manual_boxes": [],
                    "note": f"Stopped at payment/upgrade dialog: '{pay}'",
                    "screenshot": shot,
                }
            )
            break

        # Switch page tab with retry up to 3 attempts
        switched = False
        for attempt in range(3):
            try:
                if await page_loc.count() > p_idx:
                    await page_loc.nth(p_idx).click()
                    await asyncio.sleep(0.2)
                switched = True
                break
            except Exception:
                await asyncio.sleep(0.2)
        if not switched:
            shot = await _capture_canva_debug(active_page, f"canva_page_switch_p{p_idx+1}")
            if shot:
                debug_shots.append(shot)
            page_reports.append(
                {
                    "page": p_idx + 1,
                    "status": "needs manual edit",
                    "filled_boxes": 0,
                    "manual_boxes": ["page navigation failed"],
                    "note": "Could not activate page after 3 attempts",
                    "screenshot": shot,
                }
            )
            continue

        # Locate editable text objects and check premium markers on current page
        text_boxes = active_page.locator('[data-canva-textbox]:visible, [role="textbox"][data-box-id]:visible')
        box_count = await text_boxes.count()
        if box_count == 0:
            shot = await _capture_canva_debug(active_page, f"canva_notext_p{p_idx+1}")
            if shot:
                debug_shots.append(shot)
            page_reports.append(
                {
                    "page": p_idx + 1,
                    "status": "needs manual edit",
                    "filled_boxes": 0,
                    "manual_boxes": ["no editable DOM/ARIA text objects located"],
                    "note": "Text may be flattened/image-based",
                    "screenshot": shot,
                }
            )
            continue

        # Split section chunk into lines/title+body for available boxes on page
        chunk = content_chunks[p_idx] if p_idx < len(content_chunks) else ""
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        title_txt = lines[0] if lines else chunk
        body_txt = "\n".join(lines[1:]) if len(lines) > 1 else chunk

        filled_count = 0
        manual_reasons: list[str] = []

        for b_idx in range(box_count):
            el = text_boxes.nth(b_idx)
            is_premium = (
                (await el.get_attribute("data-premium") or "").lower() == "true"
                or "pro" in (await el.get_attribute("aria-label") or "").lower()
                or "premium" in (await el.get_attribute("aria-label") or "").lower()
            )
            if is_premium:
                box_label = (await el.inner_text()).strip()[:30] or f"box {b_idx+1}"
                manual_reasons.append(f"{box_label} (premium/Pro element skipped)")
                continue

            desired = (title_txt if b_idx == 0 else body_txt)[:400]
            if not desired:
                continue

            ok_edit = False
            for _attempt in range(3):
                pay_mid = await _detect_payment_or_upgrade_prompt(active_page)
                if pay_mid:
                    shot = await _capture_canva_debug(active_page, f"canva_pay_edit_p{p_idx+1}")
                    raise RuntimeError(f"Stopped at payment/upgrade prompt ('{pay_mid}'). Screenshot: {shot}")

                await el.dblclick()
                await asyncio.sleep(0.1)
                await active_page.keyboard.press("Control+a")
                await active_page.keyboard.press("Backspace")
                await active_page.keyboard.type(desired, delay=5)
                await active_page.keyboard.press("Escape")
                await _sleep_pace()

                read_back = " ".join(((await el.inner_text()) or "").split())
                if read_back == " ".join(desired.split()):
                    ok_edit = True
                    break

            if ok_edit:
                filled_count += 1
            else:
                shot = await _capture_canva_debug(active_page, f"canva_verify_p{p_idx+1}_b{b_idx+1}")
                if shot:
                    debug_shots.append(shot)
                manual_reasons.append(f"box {b_idx+1} read-back verification failed")

        # Verify autosave badge if visible
        autosave_note = ""
        save_el = active_page.locator('#autosave-status, [aria-label*="saved"], :text("All changes saved")').first
        if await save_el.count() > 0:
            try:
                autosave_note = (await save_el.inner_text()).strip()
            except Exception:
                autosave_note = ""

        status = "filled" if filled_count > 0 and not manual_reasons else (
            "partial (needs manual edit)" if filled_count > 0 else "needs manual edit"
        )
        page_reports.append(
            {
                "page": p_idx + 1,
                "status": status,
                "filled_boxes": filled_count,
                "manual_boxes": manual_reasons,
                "note": autosave_note or ("; ".join(manual_reasons) if manual_reasons else "OK"),
                "screenshot": debug_shots[-1] if debug_shots else "",
            }
        )

    downloaded_pptx: Optional[str] = None
    if download_fmt and download_fmt.strip().lower() == "pptx":
        cfg = load_config()
        dl_dir = check_path(Path(cfg.downloads_dir).expanduser().resolve(), mode="write")
        dl_dir.mkdir(parents=True, exist_ok=True)
        share_btn = active_page.locator('button:has-text("Share"):visible, #share-btn:visible').first
        if await share_btn.count() > 0:
            await share_btn.click()
            await asyncio.sleep(0.2)
            dl_menu = active_page.locator('button:has-text("Download"):visible, #download-pptx-btn:visible').first
            if await dl_menu.count() > 0:
                async with active_page.expect_download() as dl_info:
                    await dl_menu.click()
                dl_obj = await dl_info.value
                dest_file = check_path(dl_dir / f"canva_copy_{copy_id or 'deck'}.pptx", mode="write")
                await dl_obj.save_as(str(dest_file))
                # Verify downloaded PPTX via read_pptx
                read_pptx(dest_file)
                downloaded_pptx = str(dest_file)

    # Render terminal summary WITHOUT writing the copy URL to committed files
    ui.print(f"[bold {CYAN}]Copy edit link (terminal only):[/] {copy_url}")
    tbl = Table(
        title="Canva Live Fill Summary (Experimental)",
        box=box.ROUNDED,
        header_style=f"bold {CYAN}",
        border_style=PURPLE,
    )
    tbl.add_column("Page", justify="right")
    tbl.add_column("Status")
    tbl.add_column("Filled", justify="right")
    tbl.add_column("Notes / Manual Edits")
    for rep in page_reports:
        st = rep["status"]
        col = GREEN if st == "filled" else (RED if "STOPPED" in st else YELLOW)
        tbl.add_row(str(rep["page"]), f"[{col}]{st}[/]", str(rep["filled_boxes"]), rep["note"])
    ui.print(tbl)

    return {
        "copy_url": copy_url,
        "copy_design_id": copy_id,
        "original_design_id": orig_id,
        "pages": page_reports,
        "downloaded_pptx": downloaded_pptx,
        "debug_screenshots": debug_shots,
    }


class FillTemplateRecipe(Recipe):
    """Built-in Stage 8E-4 recipe for filling .pptx templates locally or Canva live (experimental)."""

    name = "fill-template"
    description = "Fill a PowerPoint (.pptx) or experimental Canva template with user content"
    keywords = [
        "fill template",
        "fill-template",
        "canva",
        "canva template",
        "fill canva",
        "fill ppt",
        "fill pptx",
        "fill presentation",
        "presentation template",
    ]
    inputs = [
        RecipeInput(name="template", type="path", description="Path to local .pptx template", default=None, required=False),
        RecipeInput(name="canva", type="str", description="Optional Canva template/edit URL", default=None, required=False),
        RecipeInput(name="content", type="str", description="Content file (.docx/.txt/.md) or raw text", default=None, required=False),
        RecipeInput(name="text", type="str", description="Inline content text (--text)", default=None, required=False),
        RecipeInput(name="out", type="path", description="Optional allowlisted output .pptx path", default=None, required=False),
        RecipeInput(
            name="mode",
            type="str",
            description="Mode: pptx (default) or canva-live (unsupported: blocked by Canva)",
            default="pptx",
            required=False,
        ),
        RecipeInput(name="download", type="str", description="Optional download format in canva-live (pptx)", default="", required=False),
        RecipeInput(name="max_pages", type="int", description="Max pages in canva-live mode (0 = auto)", default=0, required=False),
        RecipeInput(name="yes", type="bool", description="Auto-approve plan without prompting", default=False, required=False),
        RecipeInput(name="url", type="str", description="Alias for Canva URL", default=None, required=False),
    ]

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        if spec and spec.get("mode") == "canva-live":
            return [
                "Open Canva URL & create safe working copy",
                "Enumerate pages & edit text boxes via keyboard with read-back",
                "Report terminal status table & copy link",
            ]
        return [
            "Inspect .pptx slides, boxes, fonts & character budgets",
            "Map user content via strict JSON & show approval screen",
            "Write filled .pptx keeping template fonts/colors/layouts",
        ]

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        mode = str(inputs.get("mode") or "pptx").strip().lower()
        canva_url = str(inputs.get("canva") or inputs.get("url") or "").strip()
        tpl_path = str(inputs.get("template") or "").strip()
        console: Console = inputs.get("_console") or create_console()
        input_fn = inputs.get("_input_fn")

        if canva_url and mode != "canva-live" and not tpl_path:
            console.print(
                Panel(
                    f"[bold]Default mode is pptx:[/bold] {CANVA_BLOCKED_GUIDANCE}",
                    title=f"[bold {YELLOW}]Canva URL detected (default mode: pptx)[/]",
                    border_style=YELLOW,
                    padding=(0, 2),
                )
            )
            raise ValueError(
                "Export the template as PPTX from Canva first (Share > Download > Microsoft PowerPoint .pptx), "
                "then run: spark fill-template --template <file.pptx> --content <your notes> "
                "(or pass --mode canva-live, unsupported: blocked by Canva)."
            )

        user_content, content_path = load_fill_content(inputs.get("content"), inputs.get("text"))

        if mode == "canva-live":
            if not canva_url:
                raise ValueError("canva-live mode requires --canva <url>.")
            return {
                "local": False,
                "mode": "canva-live",
                "url": canva_url,
                "user_content": user_content,
                "download": str(inputs.get("download") or ""),
                "max_pages": int(inputs.get("max_pages") or 0),
                "yes": bool(inputs.get("yes", False)),
            }

        if not tpl_path:
            raise ValueError("pptx mode requires --template <file.pptx>.")

        structure = inspect_pptx_template(tpl_path)
        mapped = map_content_to_slides(structure, user_content, provider)
        render_pptx_approval_screen(structure, mapped, console=console)

        delete_unused = False
        unused = mapped.get("unused_source_slides") or []

        reader = input_fn or (
            builtins.input
            if (builtins.input is not _ORIG_INPUT or (sys.stdin is not None and sys.stdin.isatty()))
            else None
        )
        if os.environ.get("SPARK_NON_INTERACTIVE") == "1" and input_fn is None and builtins.input is _ORIG_INPUT:
            reader = None

        if unused and reader is not None and not bool(inputs.get("yes")):
            try:
                ans_del = (
                    reader(f"Delete {len(unused)} spare unused slide(s) {unused}? [y/n]: ") or "n"
                ).strip().lower()
                delete_unused = ans_del in ("y", "yes")
            except (EOFError, KeyboardInterrupt):
                delete_unused = False

        if not bool(inputs.get("yes")):
            if reader is None:
                raise ValueError("Presentation fill approval cancelled (non-interactive).")
            try:
                ans = (reader("Write filled .pptx presentation? [y/n]: ") or "n").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans not in ("y", "yes"):
                raise ValueError("Presentation fill cancelled by user.")

        return {
            "local": True,
            "mode": "pptx",
            "structure": structure.model_dump(),
            "mapped": mapped,
            "delete_unused": delete_unused,
            "content_source": str(content_path) if content_path else "",
            "out": str(inputs.get("out") or ""),
        }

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
        if spec.get("mode") == "canva-live":
            cfg = config or load_config()
            live_res = await run_canva_live_fill(
                spec["url"],
                spec["user_content"],
                session=session,
                provider=provider,  # type: ignore[arg-type]
                max_pages=int(spec.get("max_pages") or 0),
                download_fmt=spec.get("download") or None,
                headless=cfg.headless,
                console=ui,
            )
            ok = any(p["filled_boxes"] > 0 for p in live_res["pages"])
            return RecipeResult(
                success=ok,
                recipe_name=self.name,
                message=f"Canva live fill completed across {len(live_res['pages'])} page(s).",
                outputs=live_res,
                files=[live_res["downloaded_pptx"]] if live_res.get("downloaded_pptx") else [],
                steps_run=len(live_res["pages"]),
            )

        structure = PptxTemplateStructure(**spec["structure"])
        mapped = dict(spec["mapped"])
        src_for_out = Path(spec["content_source"]) if spec.get("content_source") else Path(structure.source_path)
        out_opt = str(spec.get("out") or "").strip() or None
        out_pptx = resolve_office_output(
            src_for_out,
            out_opt,
            default_suffix="-filled",
            new_ext=".pptx",
            action="fill_template_pptx",
        )
        written = apply_mapped_pptx(
            structure,
            mapped,
            out_pptx,
            delete_unused_slides=bool(spec.get("delete_unused", False)),
        )
        save_output_mirror(written, category="presentations")
        log_audit_event(
            "office",
            f"fill_template({written})",
            "CAUTION",
            "allowed",
            f"slides={len(mapped.get('slides', []))}",
        )
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Filled presentation saved to {written}",
            files=[str(written)],
            steps_run=len(mapped.get("slides", [])),
            outputs={
                "pptx_path": str(written),
                "slides": mapped.get("slides", []),
                "warnings": mapped.get("warnings", []),
            },
        )
