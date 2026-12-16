"""Template structure extraction and `doc-from-reference` recipe (Stage 8E-3)."""

from __future__ import annotations

import asyncio
import builtins
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Optional
import zipfile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt
from pydantic import BaseModel, Field
from pypdf import PdfReader
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, load_config
from spark_cli.docs.local_builder import convert_docx_to_pdf, save_output_mirror
from spark_cli.index.extract import extract_file_text
from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.office.word import read_docx
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.injection import detect_and_strip_injection
from spark_cli.safety.paths import check_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

_ORIG_INPUT = builtins.input

_PLACEHOLDER_PATTERNS = (
    re.compile(r"\{\{[^}]+\}\}"),
    re.compile(r"\[(?:insert|placeholder|todo|title|author|abstract|keywords|section)[^\]]*\]", re.I),
    re.compile(r"<(?:title|author|name|date|text)[^>]*>", re.I),
    re.compile(r"\blorem ipsum\b", re.I),
)

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)*)[.)]?\s+|([IVXLCDM]+)[.)]\s+)([A-Z][^\n]{1,90})$"
)
_KNOWN_HEADING_TITLES = frozenset(
    {
        "abstract",
        "keywords",
        "index terms",
        "introduction",
        "background",
        "related work",
        "literature review",
        "methodology",
        "methods",
        "proposed system",
        "architecture",
        "implementation",
        "experiments",
        "evaluation",
        "results",
        "discussion",
        "conclusion",
        "conclusions",
        "future work",
        "acknowledgments",
        "acknowledgements",
        "references",
        "bibliography",
        "appendix",
    }
)


class TemplateSection(BaseModel):
    """Detected section in a reference template (.docx/.dotx or .pdf)."""

    heading: str
    level: int = 1
    style_name: str = "Heading 1"
    numbering_prefix: str = ""
    has_placeholder: bool = False


class TemplateStructure(BaseModel):
    """Extracted layout and stylistic structure from a reference document."""

    source_path: str
    source_kind: str  # "docx" | "dotx" | "pdf"
    is_approximation: bool = False
    approximation_notice: str = ""
    page_width_mm: float = 210.0
    page_height_mm: float = 297.0
    margin_top_in: float = 1.0
    margin_bottom_in: float = 1.0
    margin_left_in: float = 1.0
    margin_right_in: float = 1.0
    column_count: int = 1
    estimated_font: str = "Times New Roman"
    estimated_body_size_pt: float = 11.0
    caption_style: str = "Figure {n}:"
    style_roles: dict[str, str] = Field(default_factory=dict)
    placeholders: list[str] = Field(default_factory=list)
    sections: list[TemplateSection] = Field(default_factory=list)
    reference_sentences: list[str] = Field(default_factory=list)
    estimated_ref_pages: int = 1


class UserContentBundle(BaseModel):
    """Parsed user content ready for section mapping."""

    raw_text: str
    source_path: Optional[str] = None
    tables: list[list[list[str]]] = Field(default_factory=list)
    image_paths: list[str] = Field(default_factory=list)
    has_equations: bool = False
    has_complex_figures: bool = False


def _is_placeholder_text(text: str) -> bool:
    return any(pat.search(text or "") for pat in _PLACEHOLDER_PATTERNS)


def _extract_sentences(text: str) -> list[str]:
    out: list[str] = []
    for raw in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        cleaned = " ".join(raw.split()).strip()
        if len(cleaned) >= 24 and not _is_placeholder_text(cleaned):
            out.append(cleaned)
    return out


def _open_docx_or_dotx(path: Path) -> Document:
    """Open a .docx or .dotx template in python-docx (rewriting .dotx content-type in memory if needed)."""
    try:
        return Document(str(path))
    except ValueError as err:
        if "template.main+xml" not in str(err) and path.suffix.lower() != ".dotx":
            raise
        buf = io.BytesIO()
        with zipfile.ZipFile(str(path), "r") as zin, zipfile.ZipFile(buf, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "[Content_Types].xml":
                    data = data.replace(
                        b"application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
                        b"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
                    )
                zout.writestr(item, data)
        buf.seek(0)
        return Document(buf)


def extract_docx_template_structure(path: Path) -> TemplateStructure:
    """Inspect a .docx or .dotx template to capture its own styles, placeholders, and sections."""
    safe_path = resolve_office_input(path, action="template_inspect")
    doc = _open_docx_or_dotx(safe_path)

    sec0 = doc.sections[0] if doc.sections else None
    pw_mm = round(float(sec0.page_width.mm), 1) if sec0 and sec0.page_width else 210.0
    ph_mm = round(float(sec0.page_height.mm), 1) if sec0 and sec0.page_height else 297.0
    m_top = round(float(sec0.top_margin.inches), 2) if sec0 and sec0.top_margin else 1.0
    m_bot = round(float(sec0.bottom_margin.inches), 2) if sec0 and sec0.bottom_margin else 1.0
    m_left = round(float(sec0.left_margin.inches), 2) if sec0 and sec0.left_margin else 1.0
    m_right = round(float(sec0.right_margin.inches), 2) if sec0 and sec0.right_margin else 1.0

    col_count = 1
    if sec0 is not None:
        cols_el = sec0._sectPr.find(qn("w:cols"))
        if cols_el is not None:
            num_attr = cols_el.get(qn("w:num"))
            if num_attr and str(num_attr).isdigit():
                col_count = max(1, int(num_attr))

    style_roles: dict[str, str] = {}
    available_styles = {s.name.lower(): s.name for s in doc.styles if getattr(s, "name", None)}
    for role, candidates in (
        ("title", ("Title", "Paper Title", "Document Title")),
        ("subtitle", ("Subtitle",)),
        ("authors", ("Author", "Authors", "Subtitle")),
        ("abstract", ("Abstract", "Normal")),
        ("keywords", ("Keywords", "Normal")),
        ("heading1", ("Heading 1", "Heading1", "Section")),
        ("heading2", ("Heading 2", "Heading2", "Subsection")),
        ("body", ("Normal", "Body Text", "BodyText")),
        ("caption", ("Caption", "Normal")),
        ("references", ("Bibliography", "Reference", "References", "Normal")),
    ):
        for cand in candidates:
            if cand.lower() in available_styles:
                style_roles[role] = available_styles[cand.lower()]
                break

    placeholders: list[str] = []
    sections: list[TemplateSection] = []
    ref_sentences: list[str] = []
    caption_style = "Figure {n}:"

    for para in doc.paragraphs:
        txt = (para.text or "").strip()
        if not txt:
            continue
        st_name = str(getattr(para.style, "name", "") or "Normal")
        st_low = st_name.lower()

        if _is_placeholder_text(txt):
            placeholders.append(txt)

        if "title" in st_low and "subtitle" not in st_low and "title" not in style_roles:
            style_roles["title"] = st_name
        if "author" in st_low:
            style_roles["authors"] = st_name
        if "abstract" in st_low or txt.lower().startswith("abstract"):
            style_roles.setdefault("abstract", st_name)
        if "keyword" in st_low or txt.lower().startswith("keywords"):
            style_roles.setdefault("keywords", st_name)
        if "caption" in st_low or re.match(r"^(?:fig\.?|figure|table)\s+\d+", txt, re.I):
            style_roles["caption"] = st_name
            if txt.lower().startswith("fig."):
                caption_style = "Fig. {n}."
            elif txt.lower().startswith("figure"):
                caption_style = "Figure {n}:"
        if "bibliograph" in st_low or "reference" in st_low:
            style_roles["references"] = st_name

        is_heading = st_low.startswith("heading") or st_low in ("section", "subsection")
        if is_heading or txt.rstrip(":").strip().lower() in _KNOWN_HEADING_TITLES:
            lvl = 1
            m_lvl = re.search(r"(\d+)", st_name)
            if m_lvl:
                lvl = max(1, min(3, int(m_lvl.group(1))))
            m_num = _NUMBERED_HEADING_RE.match(txt)
            prefix = (m_num.group(1) or m_num.group(2) or "") if m_num else ""
            if prefix and "." in prefix:
                lvl = max(lvl, prefix.count(".") + 1)
            sections.append(
                TemplateSection(
                    heading=txt,
                    level=lvl,
                    style_name=st_name,
                    numbering_prefix=prefix,
                    has_placeholder=_is_placeholder_text(txt),
                )
            )
        else:
            ref_sentences.extend(_extract_sentences(txt))

    if not sections:
        sections = [
            TemplateSection(heading="Introduction", level=1, style_name=style_roles.get("heading1", "Heading 1")),
            TemplateSection(heading="Methodology", level=1, style_name=style_roles.get("heading1", "Heading 1")),
            TemplateSection(heading="Results", level=1, style_name=style_roles.get("heading1", "Heading 1")),
            TemplateSection(heading="Conclusion", level=1, style_name=style_roles.get("heading1", "Heading 1")),
            TemplateSection(heading="References", level=1, style_name=style_roles.get("heading1", "Heading 1")),
        ]

    word_count = sum(len((p.text or "").split()) for p in doc.paragraphs)
    est_pages = max(1, (word_count // 450) + 1)
    norm_style = doc.styles[style_roles.get("body", "Normal")]
    est_font = str(getattr(norm_style.font, "name", None) or "Times New Roman")
    est_size = float(norm_style.font.size.pt) if getattr(norm_style.font, "size", None) else 11.0

    return TemplateStructure(
        source_path=str(safe_path),
        source_kind="dotx" if safe_path.suffix.lower() == ".dotx" else "docx",
        is_approximation=False,
        page_width_mm=pw_mm,
        page_height_mm=ph_mm,
        margin_top_in=m_top,
        margin_bottom_in=m_bot,
        margin_left_in=m_left,
        margin_right_in=m_right,
        column_count=col_count,
        estimated_font=est_font,
        estimated_body_size_pt=est_size,
        caption_style=caption_style,
        style_roles=style_roles,
        placeholders=placeholders,
        sections=sections,
        reference_sentences=ref_sentences,
        estimated_ref_pages=est_pages,
    )


def extract_pdf_template_structure(path: Path) -> TemplateStructure:
    """Extract structural metadata from a reference PDF using pdfplumber/PyMuPDF if present, else pypdf."""
    safe_path = resolve_office_input(path, action="template_pdf_inspect")
    reader = PdfReader(str(safe_path))
    num_pages = len(reader.pages)
    if num_pages == 0:
        raise ValueError(f"Reference PDF '{safe_path}' has 0 pages.")

    box0 = reader.pages[0].mediabox
    pw_mm = round(float(box0.width) * 25.4 / 72.0, 1)
    ph_mm = round(float(box0.height) * 25.4 / 72.0, 1)

    est_font = "Times New Roman"
    est_body_pt = 11.0
    col_count = 1
    m_top, m_bot, m_left, m_right = 1.0, 1.0, 1.0, 1.0
    raw_pages_text: list[str] = []

    # Optional PyMuPDF (fitz) or pdfplumber inspection for fonts, margins, and multi-column detection
    used_rich_pdf = False
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(safe_path))
        try:
            font_counts: dict[str, int] = {}
            size_counts: dict[float, int] = {}
            x_centers: list[float] = []
            min_x, max_x, min_y, max_y = float(box0.width), 0.0, float(box0.height), 0.0
            for pg in doc[:10]:
                raw_pages_text.append(pg.get_text("text") or "")
                d = pg.get_text("dict")
                for b in d.get("blocks", []):
                    for ln in b.get("lines", []):
                        bbox = ln.get("bbox", (0, 0, 0, 0))
                        if bbox[2] > bbox[0]:
                            min_x = min(min_x, bbox[0])
                            max_x = max(max_x, bbox[2])
                            min_y = min(min_y, bbox[1])
                            max_y = max(max_y, bbox[3])
                            if (bbox[2] - bbox[0]) < float(box0.width) * 0.48:
                                x_centers.append((bbox[0] + bbox[2]) / 2.0)
                        for sp in ln.get("spans", []):
                            fn = str(sp.get("font") or "").split("+")[-1]
                            sz = round(float(sp.get("size") or 11.0), 1)
                            if fn:
                                font_counts[fn] = font_counts.get(fn, 0) + len(sp.get("text", ""))
                            size_counts[sz] = size_counts.get(sz, 0) + len(sp.get("text", ""))
            if font_counts:
                est_font = max(font_counts.items(), key=lambda kv: kv[1])[0]
            if size_counts:
                est_body_pt = max(size_counts.items(), key=lambda kv: kv[1])[0]
            if min_x < float(box0.width):
                m_left = max(0.4, min(2.0, round(min_x / 72.0, 2)))
                m_right = max(0.4, min(2.0, round((float(box0.width) - max_x) / 72.0, 2)))
                m_top = max(0.4, min(2.0, round(min_y / 72.0, 2)))
                m_bot = max(0.4, min(2.0, round((float(box0.height) - max_y) / 72.0, 2)))
            left_cnt = sum(1 for x in x_centers if x < float(box0.width) * 0.45)
            right_cnt = sum(1 for x in x_centers if x > float(box0.width) * 0.55)
            if left_cnt >= 6 and right_cnt >= 6:
                col_count = 2
            used_rich_pdf = True
        finally:
            doc.close()
    except ImportError:
        pass

    if not used_rich_pdf:
        try:
            import pdfplumber  # type: ignore

            with pdfplumber.open(str(safe_path)) as pdf:
                x0s: list[float] = []
                for pg in pdf.pages[:10]:
                    raw_pages_text.append(pg.extract_text() or "")
                    words = pg.extract_words() or []
                    for w in words:
                        x0s.append(float(w.get("x0", 0.0)))
                left_cnt = sum(1 for x in x0s if x < float(box0.width) * 0.42)
                right_cnt = sum(1 for x in x0s if x > float(box0.width) * 0.52)
                if left_cnt >= 12 and right_cnt >= 12:
                    col_count = 2
            used_rich_pdf = True
        except ImportError:
            pass

    if not used_rich_pdf:
        for pg in reader.pages[:20]:
            raw_pages_text.append(pg.extract_text() or "")
        # Inspect PDF font dictionary names via pypdf
        try:
            res = reader.pages[0].get("/Resources") or {}
            fonts = res.get("/Font") or {}
            for _k, f_ref in fonts.items():
                f_obj = f_ref.get_object() if hasattr(f_ref, "get_object") else f_ref
                base_f = str(f_obj.get("/BaseFont") or "").lstrip("/")
                if base_f:
                    est_font = base_f.split("+")[-1]
                    break
        except Exception:
            pass

    joined_raw = "\n".join(raw_pages_text)
    _, _, sanitized_pdf_text = detect_and_strip_injection(joined_raw)

    sections: list[TemplateSection] = []
    seen_headings: set[str] = set()
    caption_style = "Figure {n}:"
    ref_sentences: list[str] = []

    for line in sanitized_pdf_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.match(r"^fig\.\s*\d+", s, re.I):
            caption_style = "Fig. {n}."
        elif re.match(r"^figure\s+\d+", s, re.I):
            caption_style = "Figure {n}:"

        m_num = _NUMBERED_HEADING_RE.match(s)
        is_known = s.rstrip(":").strip().lower() in _KNOWN_HEADING_TITLES
        is_all_caps = s.isupper() and 4 <= len(s) <= 60 and len(s.split()) <= 8
        if m_num or is_known or is_all_caps:
            key = s.lower()
            if key not in seen_headings:
                seen_headings.add(key)
                prefix = (m_num.group(1) or m_num.group(2) or "") if m_num else ""
                lvl = 2 if (prefix and "." in prefix) else 1
                sections.append(
                    TemplateSection(
                        heading=s,
                        level=lvl,
                        style_name=f"Heading {lvl}",
                        numbering_prefix=prefix,
                    )
                )
        else:
            ref_sentences.extend(_extract_sentences(s))

    if not sections:
        sections = [
            TemplateSection(heading="1. Introduction", level=1, style_name="Heading 1", numbering_prefix="1"),
            TemplateSection(heading="2. Methodology", level=1, style_name="Heading 1", numbering_prefix="2"),
            TemplateSection(heading="3. Results", level=1, style_name="Heading 1", numbering_prefix="3"),
            TemplateSection(heading="4. Conclusion", level=1, style_name="Heading 1", numbering_prefix="4"),
            TemplateSection(heading="References", level=1, style_name="Heading 1"),
        ]

    notice = (
        "Reference is a PDF, so its layout can only be approximated (fonts, margins, column count, and headings). "
        "Using the official .docx/.dotx template gives an exact style match."
    )
    return TemplateStructure(
        source_path=str(safe_path),
        source_kind="pdf",
        is_approximation=True,
        approximation_notice=notice,
        page_width_mm=pw_mm,
        page_height_mm=ph_mm,
        margin_top_in=m_top,
        margin_bottom_in=m_bot,
        margin_left_in=m_left,
        margin_right_in=m_right,
        column_count=col_count,
        estimated_font=est_font,
        estimated_body_size_pt=est_body_pt,
        caption_style=caption_style,
        style_roles={
            "title": "Title",
            "heading1": "Heading 1",
            "heading2": "Heading 2",
            "body": "Normal",
        },
        sections=sections,
        reference_sentences=ref_sentences,
        estimated_ref_pages=max(1, num_pages),
    )


def extract_template_structure(path: str | Path) -> TemplateStructure:
    """Extract template structure from a .docx, .dotx, or .pdf file."""
    safe_path = resolve_office_input(path, action="template_extract")
    ext = safe_path.suffix.lower()
    if ext in (".docx", ".dotx"):
        return extract_docx_template_structure(safe_path)
    if ext == ".pdf":
        return extract_pdf_template_structure(safe_path)
    raise ValueError(f"Unsupported template format '{ext}'. Use .docx, .dotx, or .pdf.")


def load_user_content(content: str | Path) -> UserContentBundle:
    """Load user content from an allowlisted file (.docx/.md/.txt) or pasted text."""
    raw_str = str(content or "").strip()
    if not raw_str:
        raise ValueError("Content cannot be empty.")

    looks_file = (
        raw_str.startswith(("/", "~/", "./", "../"))
        or (len(raw_str) < 260 and "\n" not in raw_str and Path(raw_str).expanduser().exists())
    )
    tables: list[list[list[str]]] = []
    image_paths: list[str] = []
    source_path: Optional[Path] = None

    if looks_file:
        source_path = resolve_office_input(raw_str, action="template_content_read")
        ext = source_path.suffix.lower()
        if ext == ".docx":
            info = read_docx(source_path)
            text = info["text"]
            tables = info.get("tables", [])
        else:
            res = extract_file_text(source_path)
            text = res.text or source_path.read_text(encoding="utf-8", errors="replace")
    else:
        text = raw_str

    # Detect equations and referenced simple images
    has_eq = bool(re.search(r"\$\$[^$]+\$\$|\\begin\{equation\}|\\frac\{", text))
    has_complex_fig = bool(re.search(r"\\begin\{tikzpicture\}|\[complex\s+figure\]", text, re.I))
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
        img_cand = m.group(1).strip()
        cand_p = (source_path.parent / img_cand) if source_path and not Path(img_cand).is_absolute() else Path(img_cand)
        try:
            safe_img = check_path(cand_p, mode="read")
            if safe_img.exists() and safe_img.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                image_paths.append(str(safe_img))
        except PermissionError:
            pass

    return UserContentBundle(
        raw_text=text,
        source_path=str(source_path) if source_path else None,
        tables=tables,
        image_paths=image_paths,
        has_equations=has_eq,
        has_complex_figures=has_complex_fig,
    )


def _filter_reference_leakage(
    paragraphs: list[str],
    reference_sentences: list[str],
    user_raw_text: str,
) -> list[str]:
    """Ensure sentences copied solely from the reference template are never placed into output."""
    if not reference_sentences:
        return paragraphs
    user_low = " ".join(user_raw_text.lower().split())
    ref_set = {s.lower() for s in reference_sentences if s.lower() not in user_low}
    cleaned: list[str] = []
    for p in paragraphs:
        p_norm = " ".join(p.lower().split())
        if p_norm in ref_set:
            continue
        cleaned.append(p)
    return cleaned


def _check_incomplete_references(refs: list[str]) -> list[str]:
    warnings: list[str] = []
    if not refs:
        warnings.append("No references provided; References section left as a placeholder.")
        return warnings
    for idx, r in enumerate(refs, 1):
        if len(r.strip()) < 15 or "todo" in r.lower() or "tbd" in r.lower() or "[?" in r:
            warnings.append(f"Reference #{idx} appears incomplete: '{r[:50]}'")
    return warnings


async def map_content_to_template(
    structure: TemplateStructure,
    content_bundle: UserContentBundle,
    provider: BaseProvider,
    *,
    polish: bool = False,
    max_pages: Optional[int] = None,
) -> dict[str, Any]:
    """Map user content onto template sections via forced JSON without inventing facts."""
    section_names = [s.heading for s in structure.sections]
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "authors": {"type": "array", "items": {"type": "string"}},
            "abstract": {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}},
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "heading": {"type": "string"},
                        "paragraphs": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["heading", "paragraphs"],
                },
            },
            "references": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "sections"],
    }

    polish_rule = (
        "You may lightly tidy grammar while strictly preserving every technical fact, number, and meaning."
        if polish
        else "Preserve the user's wording closely without rewriting technical content."
    )
    raw = await asyncio.to_thread(
        provider.chat_json,
        [
            {
                "role": "system",
                "content": (
                    "Map the user's provided content onto the target template sections in JSON. "
                    f"{polish_rule} "
                    "NEVER invent text, results, numbers, experiments, or citations. "
                    "If a target section has no matching user content, return an empty paragraphs list for that section."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Target sections: {json.dumps(section_names)}\n\n"
                    f"User content:\n{content_bundle.raw_text[:20000]}"
                ),
            },
        ],
        schema,
        0.0,
    )
    data = _parse_dict_tolerantly(raw) or {}

    mapped_by_heading: dict[str, list[str]] = {}
    for item in (data.get("sections") or []):
        if not isinstance(item, dict):
            continue
        hd = str(item.get("heading") or "").strip()
        paras = [str(p).strip() for p in (item.get("paragraphs") or []) if str(p).strip()]
        paras = _filter_reference_leakage(paras, structure.reference_sentences, content_bundle.raw_text)
        if hd:
            mapped_by_heading[hd.lower()] = paras

    final_sections: list[dict[str, Any]] = []
    missing_sections: list[str] = []
    for sec in structure.sections:
        hd_low = sec.heading.lower()
        paras = mapped_by_heading.get(hd_low)
        if paras is None:
            # Also try matching without numbering prefix
            bare = re.sub(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.)]?\s*", "", hd_low).strip()
            for mk, mv in mapped_by_heading.items():
                mk_bare = re.sub(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.)]?\s*", "", mk).strip()
                if mk_bare == bare:
                    paras = mv
                    break
        paras = paras or []
        is_missing = len(paras) == 0 and "reference" not in hd_low and "abstract" not in hd_low
        if is_missing:
            missing_sections.append(sec.heading)
        final_sections.append(
            {
                "heading": sec.heading,
                "level": sec.level,
                "style_name": sec.style_name,
                "paragraphs": paras,
                "placeholder": f"[PLACEHOLDER: Add content for '{sec.heading}']" if len(paras) == 0 else "",
            }
        )

    title = str(data.get("title") or "").strip() or "[PLACEHOLDER: Document Title]"
    authors = [str(a).strip() for a in (data.get("authors") or []) if str(a).strip()]
    abstract = str(data.get("abstract") or "").strip()
    keywords = [str(k).strip() for k in (data.get("keywords") or []) if str(k).strip()]
    references = [str(r).strip() for r in (data.get("references") or []) if str(r).strip()]
    references = _filter_reference_leakage(references, structure.reference_sentences, content_bundle.raw_text)

    # Warnings assembly
    warnings: list[str] = []
    if structure.is_approximation:
        warnings.append(structure.approximation_notice)
    if missing_sections:
        warnings.append(f"Missing content for sections (kept as placeholders): {', '.join(missing_sections)}")
    warnings.extend(_check_incomplete_references(references))
    if content_bundle.has_equations:
        warnings.append("Equations detected: left as marked placeholders for manual equation formatting.")
    if content_bundle.has_complex_figures:
        warnings.append("Complex figures detected: left as marked placeholders.")

    total_words = len(abstract.split()) + sum(
        len(p.split()) for s in final_sections for p in s["paragraphs"]
    )
    words_per_page = 650 if structure.column_count >= 2 else 450
    est_pages = max(1, (total_words // words_per_page) + 1)
    page_limit = max_pages or (structure.estimated_ref_pages if structure.source_kind == "pdf" else None)
    if page_limit and est_pages > page_limit:
        warnings.append(f"Estimated length (~{est_pages} pages) exceeds target page limit ({page_limit}).")

    return {
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "keywords": keywords,
        "sections": final_sections,
        "references": references,
        "tables": content_bundle.tables,
        "image_paths": content_bundle.image_paths,
        "has_equations": content_bundle.has_equations,
        "has_complex_figures": content_bundle.has_complex_figures,
        "estimated_pages": est_pages,
        "warnings": warnings,
    }


def _apply_style_safe(para: Any, style_name: str, fallback: str = "Normal") -> None:
    try:
        para.style = style_name
    except Exception:
        try:
            para.style = fallback
        except Exception:
            pass


def build_doc_from_mapped_spec(
    structure: TemplateStructure,
    mapped: dict[str, Any],
    out_path: Path,
) -> Path:
    """Build a NEW .docx using either the .docx/.dotx template's own styles or a PDF approximation."""
    safe_out = check_path(out_path, mode="write")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    if structure.source_kind in ("docx", "dotx"):
        # Copy template cleanly, preserve its styles/theme/page setup, clear sample body paragraphs
        doc = _open_docx_or_dotx(Path(structure.source_path))
        body = doc.element.body
        for child in list(body):
            if not child.tag.endswith("sectPr"):
                body.remove(child)
    else:
        doc = Document()
        for sec in doc.sections:
            sec.page_width = Mm(structure.page_width_mm)
            sec.page_height = Mm(structure.page_height_mm)
            sec.top_margin = Inches(structure.margin_top_in)
            sec.bottom_margin = Inches(structure.margin_bottom_in)
            sec.left_margin = Inches(structure.margin_left_in)
            sec.right_margin = Inches(structure.margin_right_in)
            if structure.column_count > 1:
                cols = sec._sectPr.find(qn("w:cols"))
                if cols is None:
                    cols = OxmlElement("w:cols")
                    sec._sectPr.append(cols)
                cols.set(qn("w:num"), str(structure.column_count))
        normal = doc.styles["Normal"]
        normal.font.name = structure.estimated_font
        normal.font.size = Pt(structure.estimated_body_size_pt)

    roles = structure.style_roles
    p_title = doc.add_paragraph(str(mapped.get("title") or "[PLACEHOLDER: Title]"))
    _apply_style_safe(p_title, roles.get("title", "Title"))

    authors = mapped.get("authors") or []
    p_auth = doc.add_paragraph(", ".join(authors) if authors else "[PLACEHOLDER: Authors]")
    _apply_style_safe(p_auth, roles.get("authors", "Normal"))

    abstract = str(mapped.get("abstract") or "").strip()
    p_abs_hdr = doc.add_paragraph("Abstract")
    _apply_style_safe(p_abs_hdr, roles.get("heading1", "Heading 1"))
    p_abs = doc.add_paragraph(abstract if abstract else "[PLACEHOLDER: Abstract]")
    _apply_style_safe(p_abs, roles.get("abstract", "Normal"))

    keywords = mapped.get("keywords") or []
    if keywords:
        p_kw = doc.add_paragraph(f"Keywords: {', '.join(keywords)}")
        _apply_style_safe(p_kw, roles.get("keywords", "Normal"))

    for sec in mapped.get("sections", []):
        hd = str(sec["heading"])
        if "reference" in hd.lower():
            continue
        p_h = doc.add_paragraph(hd)
        _apply_style_safe(p_h, sec.get("style_name") or roles.get("heading1", "Heading 1"))
        paras = sec.get("paragraphs") or []
        if paras:
            for pt in paras:
                # Preserve equations as marked placeholders instead of garbling
                if re.search(r"\$\$[^$]+\$\$|\\begin\{equation\}", pt):
                    p_eq = doc.add_paragraph("[PLACEHOLDER: Equation — insert native equation]")
                    _apply_style_safe(p_eq, roles.get("body", "Normal"))
                else:
                    p_b = doc.add_paragraph(pt)
                    _apply_style_safe(p_b, roles.get("body", "Normal"))
        else:
            p_ph = doc.add_paragraph(sec.get("placeholder") or f"[PLACEHOLDER: Missing section '{hd}']")
            _apply_style_safe(p_ph, roles.get("body", "Normal"))

    # Place simple tables
    for t_idx, tbl in enumerate(mapped.get("tables") or [], 1):
        if not tbl:
            continue
        rows_n = len(tbl)
        cols_n = max(len(r) for r in tbl)
        if rows_n > 0 and cols_n > 0:
            cap = doc.add_paragraph(f"Table {t_idx}: Inserted from source content")
            _apply_style_safe(cap, roles.get("caption", "Normal"))
            w_tbl = doc.add_table(rows=rows_n, cols=cols_n)
            for ri, row in enumerate(tbl):
                for ci, val in enumerate(row):
                    w_tbl.cell(ri, ci).text = str(val)

    # Place simple images or complex figure placeholder
    for img_idx, img_p in enumerate(mapped.get("image_paths") or [], 1):
        try:
            doc.add_picture(img_p, width=Inches(4.5))
            cap_txt = structure.caption_style.replace("{n}", str(img_idx)) + f" {Path(img_p).name}"
            p_cap = doc.add_paragraph(cap_txt)
            _apply_style_safe(p_cap, roles.get("caption", "Normal"))
        except Exception:
            doc.add_paragraph(f"[PLACEHOLDER: Image '{Path(img_p).name}']")

    if mapped.get("has_complex_figures"):
        doc.add_paragraph("[PLACEHOLDER: Complex figure — insert high-resolution figure]")

    # References section
    p_ref_h = doc.add_paragraph("References")
    _apply_style_safe(p_ref_h, roles.get("heading1", "Heading 1"))
    refs = mapped.get("references") or []
    if refs:
        for r in refs:
            p_r = doc.add_paragraph(r)
            _apply_style_safe(p_r, roles.get("references", "Normal"))
    else:
        p_r_ph = doc.add_paragraph("[PLACEHOLDER: Incomplete or missing references]")
        _apply_style_safe(p_r_ph, roles.get("references", "Normal"))

    doc.save(str(safe_out))
    return safe_out


class DocFromReferenceRecipe(Recipe):
    """Build a paper or report matching a reference .docx/.dotx or .pdf template without inventing text."""

    name = "doc-from-reference"
    description = "Format user content (.docx/.md/.txt) to match a reference .docx/.dotx or .pdf template"
    keywords = [
        "doc from reference",
        "paper from template",
        "from reference template",
        "format paper using template",
        "match template",
    ]
    inputs = [
        RecipeInput(name="template", type="str", description="Reference template (.docx/.dotx or .pdf)", required=True),
        RecipeInput(name="content", type="str", description="User content (.docx/.md/.txt path or pasted text)", required=True),
        RecipeInput(name="out", type="str", description="Optional output .docx path", default="", required=False),
        RecipeInput(name="polish", type="bool", description="Lightly tidy grammar without altering technical meaning", default=False, required=False),
        RecipeInput(name="max_pages", type="int", description="Optional page limit for warning check", default=0, required=False),
        RecipeInput(name="yes", type="bool", description="Skip approval prompt", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for hidden_key in ("_input_fn", "_console"):
            if hidden_key in raw_inputs:
                res[hidden_key] = raw_inputs[hidden_key]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        out_console = inputs.get("_console") or create_console()
        input_fn = inputs.get("_input_fn")

        from spark_cli.workspace.resolver import resolve_spark_file

        tpl_res = resolve_spark_file(
            str(inputs["template"]),
            preferred_subfolders=("papers", "pdf", "docs"),
            extensions=(".docx", ".dotx", ".pdf"),
            console=out_console,
            input_fn=input_fn,
        )
        resolved_template = str(tpl_res.path) if tpl_res.path is not None else str(inputs["template"])
        inputs["template"] = resolved_template

        if Path(str(inputs["content"])).expanduser().suffix.lower() in (".txt", ".md", ".docx"):
            c_res = resolve_spark_file(
                str(inputs["content"]),
                preferred_subfolders=("content", "docs"),
                extensions=(".txt", ".md", ".docx"),
                console=out_console,
                input_fn=input_fn,
            )
            if c_res.path is not None:
                inputs["content"] = str(c_res.path)

        if Path(str(inputs["template"])).expanduser().suffix.lower() == ".pdf":
            from spark_cli.pdfx.layout import (
                HONEST_PDF_DOC_NOTICE,
                approve_layout_clone,
                extract_layout_template,
                map_user_content_to_roles,
            )

            out_console.print(f"[bold {YELLOW}]⚠ Note:[/] {HONEST_PDF_DOC_NOTICE}")
            pdf_tpl = extract_layout_template(str(inputs["template"]))
            pdf_mapped, adj_warns, content_src = await map_user_content_to_roles(
                pdf_tpl,
                str(inputs["content"]),
                provider=provider,
            )
            approve_layout_clone(
                pdf_tpl,
                pdf_mapped,
                adj_warns,
                yes=bool(inputs.get("yes")),
                console=out_console,
                input_fn=input_fn,
            )
            return {
                "local": True,
                "pdf_layout_mode": True,
                "pdf_template": str(pdf_tpl.source_path),
                "content_raw": str(inputs["content"]),
                "content_source": str(content_src) if content_src else "",
                "out": str(inputs.get("out") or ""),
                "yes": True,
                "_console": out_console,
                "_input_fn": input_fn,
            }

        structure = extract_template_structure(str(inputs["template"]))
        bundle = load_user_content(str(inputs["content"]))
        max_p = int(inputs.get("max_pages") or 0) or None

        mapped = await map_content_to_template(
            structure,
            bundle,
            provider,
            polish=bool(inputs.get("polish")),
            max_pages=max_p,
        )

        # Render approval preview: outline + content mapping + warnings
        if structure.is_approximation:
            out_console.print(f"[bold {YELLOW}]⚠ Note:[/] {structure.approximation_notice}")

        table = Table(
            title=f"[bold {YELLOW}]⚡ Template Outline & Content Mapping ({structure.source_kind.upper()})[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Section", style=f"bold {CYAN}")
        table.add_column("Style", style=DIM_GRAY)
        table.add_column("Mapped Content Preview")
        for sec in mapped["sections"]:
            preview = " ".join(sec["paragraphs"])[:90] if sec["paragraphs"] else sec["placeholder"]
            table.add_row(sec["heading"], sec["style_name"], preview)
        out_console.print(table)

        if mapped["warnings"]:
            warn_lines = "\n".join(f"• {w}" for w in mapped["warnings"])
            out_console.print(
                Panel(
                    warn_lines,
                    title=f"[bold {YELLOW}]⚠ Template Warnings (Est. ~{mapped['estimated_pages']} page(s))[/]",
                    border_style=YELLOW,
                    padding=(0, 2),
                )
            )

        if not bool(inputs.get("yes")):
            reader = input_fn or (
                builtins.input
                if (builtins.input is not _ORIG_INPUT or (sys.stdin is not None and sys.stdin.isatty()))
                else None
            )
            if os.environ.get("SPARK_NON_INTERACTIVE") == "1" and input_fn is None and builtins.input is _ORIG_INPUT:
                reader = None
            if reader is None:
                raise ValueError("Document approval cancelled (non-interactive).")
            try:
                ans = (reader("Build document from this mapping? [y/n]: ") or "n").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans not in ("y", "yes"):
                raise ValueError("Document creation cancelled.")

        return {
            "local": True,
            "structure": structure.model_dump(),
            "mapped": mapped,
            "content_source": bundle.source_path or "",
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
        if spec.get("pdf_layout_mode"):
            from spark_cli.pdfx.layout import clone_pdf_document_layout

            layout_res = await clone_pdf_document_layout(
                ref=str(spec["pdf_template"]),
                content=str(spec["content_raw"]),
                out=str(spec.get("out") or "") or None,
                yes=True,
                provider=provider,
                config=config,
                console=spec.get("_console") or ui,
                input_fn=spec.get("_input_fn"),
            )
            files_out = [layout_res.docx_path]
            if layout_res.pdf_path:
                files_out.append(layout_res.pdf_path)
            return RecipeResult(
                success=True,
                recipe_name=self.name,
                message=f"Built layout-cloned document from PDF reference: {layout_res.docx_path}",
                files=files_out,
                steps_run=len(files_out),
                outputs={
                    "docx_path": layout_res.docx_path,
                    "pdf_path": layout_res.pdf_path,
                    "files": files_out,
                    "warnings": layout_res.warnings,
                    "is_approximation": True,
                    "fidelity_score": layout_res.fidelity_score,
                    "side_by_side_path": layout_res.side_by_side_path,
                },
            )

        structure = TemplateStructure(**spec["structure"])
        mapped = dict(spec["mapped"])
        content_src = str(spec.get("content_source") or "").strip()
        out_opt = str(spec.get("out") or "").strip() or None

        if out_opt:
            out_docx = resolve_office_output(
                Path(content_src) if content_src else Path(structure.source_path),
                out_opt,
                default_suffix="-formatted",
                new_ext=".docx",
                action="doc_from_reference",
            )
        elif content_src:
            out_docx = resolve_office_output(
                Path(content_src),
                None,
                default_suffix="-formatted",
                new_ext=".docx",
                action="doc_from_reference",
            )
        else:
            cfg = config or load_config()
            dl_dir = check_path(Path(cfg.downloads_dir).expanduser().resolve(), mode="write")
            dl_dir.mkdir(parents=True, exist_ok=True)
            out_docx = resolve_office_output(
                dl_dir / "paper.docx",
                None,
                default_suffix="-formatted",
                new_ext=".docx",
                action="doc_from_reference",
            )

        written_docx = build_doc_from_mapped_spec(structure, mapped, out_docx)
        files_out = [str(written_docx)]
        save_output_mirror(written_docx, category="documents")

        if shutil.which("libreoffice") or shutil.which("soffice"):
            pdf_p, _ = convert_docx_to_pdf(written_docx, written_docx.parent)
            if pdf_p is not None and pdf_p.exists():
                files_out.append(str(pdf_p))
                save_output_mirror(pdf_p, category="documents")

        log_audit_event(
            "office",
            f"doc_from_reference({structure.source_kind} -> {written_docx})",
            "CAUTION",
            "allowed",
            f"sections={len(mapped.get('sections', []))}",
        )
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Built document from reference template: {written_docx}",
            files=files_out,
            steps_run=len(files_out),
            outputs={
                "docx_path": str(written_docx),
                "files": files_out,
                "warnings": mapped.get("warnings", []),
                "is_approximation": structure.is_approximation,
            },
        )
