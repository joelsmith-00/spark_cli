"""Analyze PDF or DOCX/DOTX reference papers into structured PaperReferenceSpec for guided writing."""

from __future__ import annotations

from pathlib import Path
import hashlib
import re
import shutil
import tempfile
from typing import Any, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.office.template_builder import (
    _extract_sentences,
    _open_docx_or_dotx,
    extract_docx_template_structure,
)
from spark_cli.paper.models import (
    CaptionStyleSpec,
    DetectedPaperSection,
    HeadingStyleSpec,
    PaperReferenceSpec,
    ReferenceStyleSpec,
    TitleBlockSpec,
)
from spark_cli.pdfx.analyze import analyze_pdf
from spark_cli.pdfx.layout import (
    LayoutRoleBlock,
    extract_layout_template,
    resolve_font_fc_match,
)
from spark_cli.safety.paths import check_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

_ROMAN_PREFIX_RE = re.compile(r"^(?:section\s+)?([IVXLC]+)\s*[.)\-:]\s*(.+)$", re.I)
_NUMERIC_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)\s*[.)\-:]?\s+(.+)$")
_FIG_CAPTION_RE = re.compile(r"^(fig\.?|figure)\s*(\d+)[.:]?\s*(.*)$", re.I)
_TBL_CAPTION_RE = re.compile(r"^table\s*([IVXLC]+|\d+)[.:]?\s*(.*)$", re.I)


def _hash_reference_sentences(sentences: list[str]) -> list[str]:
    hashes: list[str] = []
    seen: set[str] = set()
    for s in sentences:
        norm = re.sub(r"\s+", " ", (s or "").strip().lower())
        if len(norm) < 18:
            continue
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            hashes.append(h)
    return hashes


def _classify_page_size(width_pt: float, height_pt: float) -> str:
    w_min, h_max = min(width_pt, height_pt), max(width_pt, height_pt)
    if abs(w_min - 612.0) <= 12.0 and abs(h_max - 792.0) <= 12.0:
        return "Letter"
    if abs(w_min - 595.3) <= 12.0 and abs(h_max - 841.9) <= 12.0:
        return "A4"
    return f"{round(width_pt)}x{round(height_pt)}pt"


def _col_label(col_group: int) -> str:
    if col_group == 1:
        return "left column"
    if col_group == 2:
        return "right column"
    return "full width"


def _detect_heading_numbering(headings: list[str]) -> tuple[str, bool]:
    roman_hits = 0
    num_hits = 0
    alpha_hits = 0
    caps_hits = 0
    for h in headings:
        s = h.strip()
        if not s:
            continue
        if _ROMAN_PREFIX_RE.match(s):
            roman_hits += 1
        elif _NUMERIC_PREFIX_RE.match(s):
            num_hits += 1
        elif re.match(r"^[A-Z]\.\s+\S+", s):
            alpha_hits += 1
        alpha_chars = [ch for ch in s if ch.isalpha()]
        if alpha_chars and sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars) >= 0.75:
            caps_hits += 1
    kind = "none"
    if roman_hits >= max(1, num_hits, alpha_hits):
        kind = "roman"
    elif num_hits >= max(1, roman_hits, alpha_hits):
        kind = "numeric"
    elif alpha_hits >= 1:
        kind = "alpha"
    all_caps = bool(headings and caps_hits >= max(1, len(headings) // 2))
    return kind, all_caps


def _analyze_pdf_reference(safe_path: Path) -> PaperReferenceSpec:
    an = analyze_pdf(safe_path)
    tmp_assets = Path(tempfile.mkdtemp(prefix="spark_paper_ref_assets_"))
    try:
        tmpl = extract_layout_template(safe_path, assets_dir=tmp_assets, analysis=an)
    finally:
        shutil.rmtree(tmp_assets, ignore_errors=True)

    margins_in = {
        k: round(float(tmpl.margins_pt.get(k, 54.0)) / 72.0, 2)
        for k in ("top", "bottom", "left", "right")
    }

    title_slots = [s for s in tmpl.slots if s.role == "title"]
    author_slots = [s for s in tmpl.slots if s.role == "authors"]
    affil_slots = [s for s in tmpl.slots if s.role == "affiliations"]
    abstract_slots = [s for s in tmpl.slots if s.role == "abstract"]
    kw_slots = [s for s in tmpl.slots if s.role == "keywords"]
    head_slots = [
        s for s in tmpl.slots
        if s.role == "heading" and not re.match(r"^references?$", s.sample_text.strip(), re.I)
    ]
    subhead_slots = [s for s in tmpl.slots if s.role == "subheading"]
    ref_heading_slots = [
        s for s in tmpl.slots
        if s.role == "heading" and re.match(r"^references?$", s.sample_text.strip(), re.I)
    ]
    ref_entry_slots = [s for s in tmpl.slots if s.role == "reference"]
    fig_slots = [s for s in tmpl.slots if s.role == "figure_frame"]
    tbl_slots = [s for s in tmpl.slots if s.role == "table_cell"]
    cap_slots = [s for s in tmpl.slots if s.role == "caption"]

    t0 = title_slots[0] if title_slots else None
    a0 = author_slots[0] if author_slots else None
    af0 = affil_slots[0] if affil_slots else None
    ab0 = abstract_slots[0] if abstract_slots else None
    kw0 = kw_slots[0] if kw_slots else None

    kw_label = "Keywords—"
    if kw0 and kw0.sample_text:
        m_kw = re.match(r"^(index\s+terms|keywords?)\s*[—:\-]?", kw0.sample_text.strip(), re.I)
        if m_kw:
            kw_label = m_kw.group(0)

    abs_label = "Abstract—"
    if ab0 and ab0.sample_text:
        m_ab = re.match(r"^(abstract)\s*[—:\-]?", ab0.sample_text.strip(), re.I)
        if m_ab:
            abs_label = m_ab.group(0)

    title_block = TitleBlockSpec(
        has_title=bool(title_slots) or True,
        has_authors=bool(author_slots or affil_slots or tmpl.is_two_column_paper),
        has_affiliations=bool(affil_slots),
        has_abstract=bool(abstract_slots),
        has_keywords=bool(kw_slots),
        title_font=t0.font if t0 else tmpl.body_font,
        title_installed_font=t0.installed_font if t0 else resolve_font_fc_match(tmpl.body_font)[0],
        title_size_pt=round(t0.size, 1) if t0 else round(tmpl.title_size, 1),
        title_bold=t0.bold if t0 else True,
        title_align=t0.alignment if t0 else "center",
        authors_size_pt=round(a0.size, 1) if a0 else 11.0,
        authors_align=a0.alignment if a0 else "center",
        affiliations_size_pt=round(af0.size, 1) if af0 else 10.0,
        abstract_bold_italic=bool(tmpl.abstract_bold_italic),
        abstract_label=abs_label,
        keywords_label=kw_label,
    )

    heading_texts = [s.sample_text.strip() for s in head_slots if s.sample_text.strip()]
    num_kind, all_caps = _detect_heading_numbering(heading_texts)
    h0 = head_slots[0] if head_slots else None
    sh0 = subhead_slots[0] if subhead_slots else None

    sub_num_kind = "none"
    if subhead_slots:
        stxt = subhead_slots[0].sample_text.strip()
        if re.match(r"^[A-Z]\.", stxt):
            sub_num_kind = "alpha"
        elif re.match(r"^\d+\.\d+", stxt):
            sub_num_kind = "decimal"

    heading_style = HeadingStyleSpec(
        numbering_kind=num_kind,  # type: ignore[arg-type]
        all_caps=all_caps,
        centered=bool(tmpl.heading_centered),
        font=h0.font if h0 else tmpl.body_font,
        installed_font=h0.installed_font if h0 else resolve_font_fc_match(tmpl.body_font)[0],
        size_pt=round(tmpl.heading_size, 1),
        bold=h0.bold if h0 else True,
        sub_numbering_kind=sub_num_kind,  # type: ignore[arg-type]
        sub_size_pt=round(tmpl.subheading_size, 1),
        sub_italic=bool(tmpl.subheading_italic),
        sub_bold=sh0.bold if sh0 else False,
    )

    fig_prefix = "Fig. {n}."
    tbl_prefix = "TABLE {R}."
    cap_font = tmpl.body_font
    cap_size = max(8.0, round(tmpl.body_size - 1.5, 1))
    all_cap_texts = [f.caption_text for f in fig_slots if f.caption_text] + [
        c.sample_text for c in cap_slots if c.sample_text
    ]
    for ct in all_cap_texts:
        s_ct = ct.strip()
        if re.match(r"^fig\.", s_ct, re.I):
            fig_prefix = "Fig. {n}."
        elif re.match(r"^figure\s+\d+\s*:", s_ct, re.I):
            fig_prefix = "Figure {n}:"
        elif re.match(r"^figure\s+\d+\.", s_ct, re.I):
            fig_prefix = "Figure {n}."
        if re.match(r"^TABLE\s+[IVXLC]+", s_ct):
            tbl_prefix = "TABLE {R}."
        elif re.match(r"^table\s+\d+", s_ct, re.I):
            tbl_prefix = "Table {n}:"
    if cap_slots:
        cap_font = cap_slots[0].font
        cap_size = round(cap_slots[0].size, 1)

    caption_style = CaptionStyleSpec(
        figure_prefix=fig_prefix,
        table_prefix=tbl_prefix,
        font=cap_font,
        installed_font=resolve_font_fc_match(cap_font)[0],
        size_pt=cap_size,
    )

    ref_kind = "numeric_bracket"
    if ref_entry_slots:
        rt0 = ref_entry_slots[0].sample_text.strip()
        if re.match(r"^\[\d+\]", rt0):
            ref_kind = "numeric_bracket"
        elif re.match(r"^\d+\.", rt0):
            ref_kind = "numbered"
        else:
            ref_kind = "author_year"
    ref_heading = ref_heading_slots[0].sample_text.strip() if ref_heading_slots else "REFERENCES"
    reference_style = ReferenceStyleSpec(
        kind=ref_kind,  # type: ignore[arg-type]
        heading_text=ref_heading,
        font=ref_entry_slots[0].font if ref_entry_slots else tmpl.body_font,
        installed_font=ref_entry_slots[0].installed_font
        if ref_entry_slots
        else resolve_font_fc_match(tmpl.body_font)[0],
        size_pt=round(tmpl.ref_size, 1),
        hanging_indent_pt=18.0,
    )

    # Build ordered dynamic section prompts directly from detected layout slots
    sections: list[DetectedPaperSection] = []
    sections.append(
        DetectedPaperSection(
            key="title",
            prompt_label="Title",
            kind="title",
            level=0,
            style_hint=f"{title_block.title_installed_font} {title_block.title_size_pt}pt {'bold ' if title_block.title_bold else ''}{title_block.title_align}".strip(),
        )
    )
    if title_block.has_authors:
        sections.append(
            DetectedPaperSection(
                key="authors",
                prompt_label="Authors & Affiliations",
                kind="authors",
                level=0,
                style_hint=f"{title_block.authors_size_pt}pt {title_block.authors_align}",
            )
        )
    if title_block.has_abstract:
        sections.append(
            DetectedPaperSection(
                key="abstract",
                prompt_label="Abstract",
                kind="abstract",
                level=0,
                style_hint="bold italic lead-in" if title_block.abstract_bold_italic else "regular",
            )
        )
    if title_block.has_keywords:
        sections.append(
            DetectedPaperSection(
                key="keywords",
                prompt_label="Keywords / Index Terms",
                kind="keywords",
                level=0,
                style_hint=f"prefix '{title_block.keywords_label}'",
            )
        )

    last_sec_key = sections[-1].key if sections else "title"
    fig_positions: list[str] = []
    tbl_positions: list[str] = []
    sec_counter = 0
    fig_counter = 0
    tbl_counter = 0

    for sl in tmpl.slots:
        if sl.role == "heading":
            htxt = sl.sample_text.strip()
            if not htxt or re.match(r"^references?$", htxt, re.I):
                continue
            sec_counter += 1
            m_rom = _ROMAN_PREFIX_RE.match(htxt)
            m_num = _NUMERIC_PREFIX_RE.match(htxt)
            pref = m_rom.group(1).upper() + "." if m_rom else (m_num.group(1) if m_num else "")
            sec_key = f"sec_{sec_counter}"
            sections.append(
                DetectedPaperSection(
                    key=sec_key,
                    prompt_label=htxt,
                    kind="heading",
                    level=1,
                    numbering_prefix=pref,
                    style_hint=f"{heading_style.installed_font} {heading_style.size_pt}pt {'centered' if heading_style.centered else 'left'}",
                    page=sl.page,
                    column_group=sl.col_group,
                    bbox=sl.bbox,
                )
            )
            last_sec_key = sec_key
        elif sl.role == "figure_frame":
            fig_counter += 1
            fnum = sl.fig_num or fig_counter
            w_pt = round(max(60.0, sl.bbox[2] - sl.bbox[0]), 1)
            h_pt = round(max(40.0, sl.bbox[3] - sl.bbox[1]), 1)
            pos_desc = f"Fig. {fnum} on p.{sl.page} ({_col_label(sl.col_group)}, {w_pt}x{h_pt}pt) after {last_sec_key}"
            fig_positions.append(pos_desc)
            sections.append(
                DetectedPaperSection(
                    key=f"fig_{fnum}",
                    prompt_label=f"Figure {fnum} Caption",
                    kind="figure_caption",
                    level=2,
                    style_hint=f"Empty figure frame ({_col_label(sl.col_group)}, {w_pt}x{h_pt}pt)",
                    page=sl.page,
                    column_group=sl.col_group,
                    after_section_key=last_sec_key,
                    fig_or_tbl_num=fnum,
                    width_pt=w_pt,
                    height_pt=h_pt,
                    bbox=sl.bbox,
                )
            )
        elif sl.role == "table_cell":
            tbl_counter += 1
            w_pt = round(max(80.0, sl.bbox[2] - sl.bbox[0]), 1)
            h_pt = round(max(40.0, sl.bbox[3] - sl.bbox[1]), 1)
            pos_desc = f"Table {tbl_counter} on p.{sl.page} ({_col_label(sl.col_group)}, {w_pt}x{h_pt}pt) after {last_sec_key}"
            tbl_positions.append(pos_desc)
            sections.append(
                DetectedPaperSection(
                    key=f"tbl_{tbl_counter}",
                    prompt_label=f"Table {tbl_counter} Caption & Rows",
                    kind="table_caption",
                    level=2,
                    style_hint=f"Table slot ({_col_label(sl.col_group)})",
                    page=sl.page,
                    column_group=sl.col_group,
                    after_section_key=last_sec_key,
                    fig_or_tbl_num=tbl_counter,
                    width_pt=w_pt,
                    height_pt=h_pt,
                    bbox=sl.bbox,
                )
            )
        elif sl.role == "caption":
            txt_c = sl.sample_text.strip()
            if _FIG_CAPTION_RE.match(txt_c) and fig_counter == 0:
                fig_counter += 1
                pos_desc = f"Fig. {fig_counter} on p.{sl.page} ({_col_label(sl.col_group)}) after {last_sec_key}"
                fig_positions.append(pos_desc)
                sections.append(
                    DetectedPaperSection(
                        key=f"fig_{fig_counter}",
                        prompt_label=f"Figure {fig_counter} Caption",
                        kind="figure_caption",
                        level=2,
                        style_hint=f"Empty figure frame ({_col_label(sl.col_group)})",
                        page=sl.page,
                        column_group=sl.col_group,
                        after_section_key=last_sec_key,
                        fig_or_tbl_num=fig_counter,
                        width_pt=tmpl.col_width_pt or 230.0,
                        height_pt=96.0,
                        bbox=sl.bbox,
                    )
                )
            elif _TBL_CAPTION_RE.match(txt_c) and tbl_counter == 0:
                tbl_counter += 1
                pos_desc = f"Table {tbl_counter} on p.{sl.page} ({_col_label(sl.col_group)}) after {last_sec_key}"
                tbl_positions.append(pos_desc)
                sections.append(
                    DetectedPaperSection(
                        key=f"tbl_{tbl_counter}",
                        prompt_label=f"Table {tbl_counter} Caption & Rows",
                        kind="table_caption",
                        level=2,
                        style_hint=f"Table slot ({_col_label(sl.col_group)})",
                        page=sl.page,
                        column_group=sl.col_group,
                        after_section_key=last_sec_key,
                        fig_or_tbl_num=tbl_counter,
                        width_pt=tmpl.col_width_pt or 230.0,
                        height_pt=72.0,
                        bbox=sl.bbox,
                    )
                )

    if ref_heading_slots or ref_entry_slots:
        sections.append(
            DetectedPaperSection(
                key="references",
                prompt_label="References",
                kind="references",
                level=1,
                style_hint=f"{reference_style.kind}, {reference_style.size_pt}pt, hanging indent {reference_style.hanging_indent_pt}pt",
            )
        )

    body_inst, _, _ = resolve_font_fc_match(tmpl.body_font)
    return PaperReferenceSpec(
        source_path=str(safe_path),
        source_kind="pdf",
        is_approximation=True,
        page_size_name=_classify_page_size(tmpl.width_pt, tmpl.height_pt),
        width_pt=round(tmpl.width_pt, 1),
        height_pt=round(tmpl.height_pt, 1),
        orientation=tmpl.orientation,
        margins_in=margins_in,
        columns=tmpl.columns,
        col_width_pt=round(tmpl.col_width_pt, 1),
        col_gap_pt=round(tmpl.col_gap_pt, 1),
        columns_balanced=bool(tmpl.columns_balanced),
        is_two_column_paper=bool(tmpl.is_two_column_paper or tmpl.columns >= 2),
        title_block=title_block,
        heading_style=heading_style,
        caption_style=caption_style,
        reference_style=reference_style,
        body_font=tmpl.body_font,
        body_installed_font=body_inst,
        body_size_pt=round(tmpl.body_size, 1),
        line_spacing=round(tmpl.line_spacing, 2),
        para_indent_pt=round(tmpl.para_indent_pt, 1),
        body_align="justify" if tmpl.is_two_column_paper else "left",
        font_substitutions=[fs.model_dump() for fs in tmpl.font_substitutions],
        sections=sections,
        figure_positions=fig_positions,
        table_positions=tbl_positions,
        reference_sentences=list(tmpl.sample_sentences),
        reference_sentence_hashes=_hash_reference_sentences(list(tmpl.sample_sentences)),
        warnings=list(tmpl.warnings),
    )


def _analyze_docx_reference(safe_path: Path) -> PaperReferenceSpec:
    st = extract_docx_template_structure(safe_path)
    doc = _open_docx_or_dotx(safe_path)
    width_pt = round(st.page_width_mm * 72.0 / 25.4, 1)
    height_pt = round(st.page_height_mm * 72.0 / 25.4, 1)
    col_gap_pt = 18.0
    if doc.sections:
        from docx.oxml.ns import qn

        for sec in doc.sections:
            cols_el = sec._sectPr.find(qn("w:cols"))
            if cols_el is not None:
                sp = cols_el.get(qn("w:space"))
                if sp and str(sp).isdigit():
                    col_gap_pt = round(int(sp) / 20.0, 1)
                num_attr = cols_el.get(qn("w:num"))
                if num_attr and str(num_attr).isdigit():
                    st.column_count = max(st.column_count, int(num_attr))

    paras = [(p.text or "").strip() for p in doc.paragraphs if (p.text or "").strip()]
    has_abstract = any(re.match(r"^abstract\b", p, re.I) for p in paras) or "abstract" in st.style_roles
    has_keywords = any(re.match(r"^(?:keywords?|index\s+terms)\b", p, re.I) for p in paras) or "keywords" in st.style_roles
    has_authors = "authors" in st.style_roles or any("@" in p or "university" in p.lower() for p in paras[:6])
    has_refs = any(re.match(r"^references?$", p, re.I) or re.match(r"^\[\d+\]\s+", p) for p in paras)

    inst_font, method_fc, exact_fc = resolve_font_fc_match(st.estimated_font)
    subs = [
        {
            "sample_font": st.estimated_font,
            "installed_font": inst_font,
            "substituted": not exact_fc,
            "method": method_fc,
        }
    ]

    heading_texts = [
        sec.heading for sec in st.sections
        if not re.match(r"^references?$", sec.heading.strip(), re.I)
    ]
    num_kind, all_caps = _detect_heading_numbering(heading_texts)

    sections: list[DetectedPaperSection] = [
        DetectedPaperSection(key="title", prompt_label="Title", kind="title", level=0, style_hint=f"{inst_font} 24pt bold center")
    ]
    if has_authors:
        sections.append(
            DetectedPaperSection(key="authors", prompt_label="Authors & Affiliations", kind="authors", level=0)
        )
    if has_abstract:
        sections.append(
            DetectedPaperSection(key="abstract", prompt_label="Abstract", kind="abstract", level=0)
        )
    if has_keywords:
        sections.append(
            DetectedPaperSection(key="keywords", prompt_label="Keywords / Index Terms", kind="keywords", level=0)
        )

    last_sec = sections[-1].key
    for idx, htxt in enumerate(heading_texts, 1):
        sec_key = f"sec_{idx}"
        sections.append(
            DetectedPaperSection(
                key=sec_key,
                prompt_label=htxt,
                kind="heading",
                level=1,
                style_hint=f"{inst_font} {st.estimated_body_size_pt}pt",
            )
        )
        last_sec = sec_key

    fig_positions: list[str] = []
    tbl_positions: list[str] = []
    fig_cnt = len(getattr(doc, "inline_shapes", []))
    for f_i in range(1, fig_cnt + 1):
        fig_positions.append(f"Fig. {f_i} (inline shape) after {last_sec}")
        sections.append(
            DetectedPaperSection(
                key=f"fig_{f_i}",
                prompt_label=f"Figure {f_i} Caption",
                kind="figure_caption",
                level=2,
                after_section_key=last_sec,
                fig_or_tbl_num=f_i,
            )
        )
    for t_i in range(1, len(doc.tables) + 1):
        tbl_positions.append(f"Table {t_i} after {last_sec}")
        sections.append(
            DetectedPaperSection(
                key=f"tbl_{t_i}",
                prompt_label=f"Table {t_i} Caption & Rows",
                kind="table_caption",
                level=2,
                after_section_key=last_sec,
                fig_or_tbl_num=t_i,
            )
        )

    if has_refs or any(re.match(r"^references?$", s.heading.strip(), re.I) for s in st.sections):
        sections.append(
            DetectedPaperSection(key="references", prompt_label="References", kind="references", level=1)
        )

    usable_w = max(120.0, width_pt - (st.margin_left_in + st.margin_right_in) * 72.0)
    col_w = round((usable_w - max(0, st.column_count - 1) * col_gap_pt) / max(1, st.column_count), 1)
    return PaperReferenceSpec(
        source_path=str(safe_path),
        source_kind="dotx" if safe_path.suffix.lower() == ".dotx" else "docx",
        is_approximation=False,
        page_size_name=_classify_page_size(width_pt, height_pt),
        width_pt=width_pt,
        height_pt=height_pt,
        orientation="landscape" if width_pt > height_pt else "portrait",
        margins_in={
            "top": st.margin_top_in,
            "bottom": st.margin_bottom_in,
            "left": st.margin_left_in,
            "right": st.margin_right_in,
        },
        columns=st.column_count,
        col_width_pt=col_w,
        col_gap_pt=col_gap_pt,
        is_two_column_paper=st.column_count >= 2,
        title_block=TitleBlockSpec(
            has_title=True,
            has_authors=has_authors,
            has_abstract=has_abstract,
            has_keywords=has_keywords,
            title_font=st.estimated_font,
            title_installed_font=inst_font,
        ),
        heading_style=HeadingStyleSpec(
            numbering_kind=num_kind,  # type: ignore[arg-type]
            all_caps=all_caps,
            font=st.estimated_font,
            installed_font=inst_font,
            size_pt=st.estimated_body_size_pt,
        ),
        caption_style=CaptionStyleSpec(
            figure_prefix=st.caption_style,
            font=st.estimated_font,
            installed_font=inst_font,
        ),
        reference_style=ReferenceStyleSpec(
            font=st.estimated_font,
            installed_font=inst_font,
        ),
        body_font=st.estimated_font,
        body_installed_font=inst_font,
        body_size_pt=st.estimated_body_size_pt,
        font_substitutions=subs,
        sections=sections,
        figure_positions=fig_positions,
        table_positions=tbl_positions,
        reference_sentences=list(dict.fromkeys(st.reference_sentences)),
        reference_sentence_hashes=_hash_reference_sentences(list(st.reference_sentences)),
    )


def analyze_paper_reference(path: str | Path) -> PaperReferenceSpec:
    """Inspect a PDF, DOCX, or DOTX reference paper (read-only) and return its structural spec."""
    safe_path = check_path(path, mode="read")
    if not safe_path.exists():
        raise FileNotFoundError(f"Reference paper not found: '{safe_path}'")
    if safe_path.is_dir():
        raise IsADirectoryError(f"Expected a file, got directory: '{safe_path}'")
    ext = safe_path.suffix.lower()
    if ext == ".pdf":
        return _analyze_pdf_reference(safe_path)
    if ext in (".docx", ".dotx"):
        return _analyze_docx_reference(safe_path)
    raise ValueError(f"Unsupported reference format '{ext}'. Use .pdf, .docx, or .dotx.")


def render_format_summary(spec: PaperReferenceSpec, console: Optional[Console] = None) -> None:
    """Display a concise Format Summary panel and section list extracted from the reference."""
    out = console or create_console()
    m = spec.margins_in
    def _fmt_sub(s: dict[str, Any]) -> str:
        orig = str(s.get("sample_font") or s.get("original") or spec.body_font)
        inst = str(s.get("installed_font") or s.get("installed") or spec.body_installed_font)
        is_sub = bool(s.get("substituted")) if "substituted" in s else (not bool(s.get("exact", False)))
        return f"{orig} -> {inst}" if is_sub or orig != inst else orig

    font_subs_str = ", ".join(_fmt_sub(s) for s in spec.font_substitutions) or (
        f"{spec.body_font} -> {spec.body_installed_font}"
    )

    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Format Summary ({Path(spec.source_path).name})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        show_header=True,
        padding=(0, 1),
    )
    tbl.add_column("Aspect", style=f"bold {CYAN}", width=22)
    tbl.add_column("Detected Format", overflow="fold")

    tbl.add_row(
        "Page & Margins",
        f"{spec.page_size_name} ({spec.orientation}, {spec.width_pt}x{spec.height_pt}pt) · "
        f"margins T={m['top']}\" B={m['bottom']}\" L={m['left']}\" R={m['right']}\"",
    )
    tbl.add_row(
        "Columns",
        f"{spec.columns} column(s)"
        + (f" · width {spec.col_width_pt}pt · gap {spec.col_gap_pt}pt" if spec.columns >= 2 else ""),
    )
    tb = spec.title_block
    tb_parts = [f"Title ({tb.title_size_pt}pt, {tb.title_align})"]
    if tb.has_authors:
        tb_parts.append(f"Authors ({tb.authors_size_pt}pt)")
    if tb.has_affiliations:
        tb_parts.append(f"Affiliations ({tb.affiliations_size_pt}pt)")
    if tb.has_abstract:
        tb_parts.append(f"Abstract ({'bold italic' if tb.abstract_bold_italic else 'regular'})")
    if tb.has_keywords:
        tb_parts.append(f"{tb.keywords_label}")
    tbl.add_row("Title Block", ", ".join(tb_parts))

    hs = spec.heading_style
    tbl.add_row(
        "Headings",
        f"{hs.numbering_kind} numbering · {'ALL CAPS' if hs.all_caps else 'Mixed case'} · "
        f"{'centered' if hs.centered else 'left'} · {hs.size_pt}pt"
        + (f" · subheadings {hs.sub_numbering_kind}" if hs.sub_numbering_kind != "none" else ""),
    )
    cs = spec.caption_style
    tbl.add_row("Captions", f"Figures: '{cs.figure_prefix}' · Tables: '{cs.table_prefix}' · {cs.size_pt}pt")
    fig_str = "; ".join(spec.figure_positions) if spec.figure_positions else "None detected"
    tbl_str = "; ".join(spec.table_positions) if spec.table_positions else "None detected"
    tbl.add_row("Figures / Tables", f"Figures: {fig_str}\nTables: {tbl_str}")
    rs = spec.reference_style
    tbl.add_row(
        "References Style",
        f"{rs.kind} · heading '{rs.heading_text}' · {rs.size_pt}pt · hanging {rs.hanging_indent_pt}pt",
    )
    tbl.add_row("Fonts & Substitutions", f"Body {spec.body_font} {spec.body_size_pt}pt · {font_subs_str}")

    sec_labels = [s.prompt_label for s in spec.sections]
    tbl.add_row("Detected Sections", " | ".join(f"{i + 1}. {lbl}" for i, lbl in enumerate(sec_labels)))
    out.print(tbl)
    if spec.is_approximation:
        out.print(
            f"[{DIM_GRAY}]Note: A PDF can only be approximated; official conference .docx/.dotx gives an exact match. "
            "No text, figures, or references will be copied from the reference.[/]"
        )
    else:
        out.print(f"[{GREEN}]✔ Native .docx/.dotx template styles detected.[/]")
