"""Pydantic data models for Stage 16 guided paper analysis, content collection, and Docs export."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class TitleBlockSpec(BaseModel):
    """Formatting metadata detected for the reference paper's single-column title block."""

    has_title: bool = True
    has_authors: bool = True
    has_affiliations: bool = True
    has_abstract: bool = True
    has_keywords: bool = False
    title_font: str = "Times-Bold"
    title_installed_font: str = "Liberation Serif"
    title_size_pt: float = 24.0
    title_bold: bool = True
    title_align: Literal["left", "center", "right", "justify"] = "center"
    authors_size_pt: float = 11.0
    authors_align: Literal["left", "center", "right", "justify"] = "center"
    affiliations_size_pt: float = 10.0
    abstract_bold_italic: bool = True
    abstract_label: str = "Abstract—"
    keywords_label: str = "Keywords—"


class HeadingStyleSpec(BaseModel):
    """Detected styling and numbering scheme for body headings and subheadings."""

    numbering_kind: Literal["roman", "numeric", "alpha", "none"] = "roman"
    all_caps: bool = True
    centered: bool = True
    font: str = "Times-Roman"
    installed_font: str = "Liberation Serif"
    size_pt: float = 10.0
    bold: bool = True
    sub_numbering_kind: Literal["alpha", "decimal", "none"] = "alpha"
    sub_size_pt: float = 10.0
    sub_italic: bool = True
    sub_bold: bool = False


class CaptionStyleSpec(BaseModel):
    """Detected figure and table caption conventions."""

    figure_prefix: str = "Fig. {n}."
    table_prefix: str = "TABLE {R}."
    font: str = "Times-Roman"
    installed_font: str = "Liberation Serif"
    size_pt: float = 8.5
    figure_align: Literal["left", "center", "right", "justify"] = "left"
    table_align: Literal["left", "center", "right", "justify"] = "center"


class ReferenceStyleSpec(BaseModel):
    """Detected bibliography / reference list style."""

    kind: Literal["numeric_bracket", "numbered", "author_year"] = "numeric_bracket"
    heading_text: str = "REFERENCES"
    font: str = "Times-Roman"
    installed_font: str = "Liberation Serif"
    size_pt: float = 8.5
    hanging_indent_pt: float = 18.0


class DetectedPaperSection(BaseModel):
    """Single promptable slot discovered from the reference paper structure."""

    key: str
    prompt_label: str
    kind: Literal[
        "title",
        "authors",
        "abstract",
        "keywords",
        "heading",
        "figure_caption",
        "table_caption",
        "references",
    ]
    level: int = 1
    numbering_prefix: str = ""
    style_hint: str = ""
    page: int = 1
    column_group: int = 0  # 0=full width, 1=left col, 2=right col
    after_section_key: str = ""
    fig_or_tbl_num: int = 0
    width_pt: float = 0.0
    height_pt: float = 0.0
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


class PaperReferenceSpec(BaseModel):
    """Complete structure & style specification extracted from a PDF or DOCX/DOTX reference."""

    source_path: str
    source_kind: Literal["pdf", "docx", "dotx"]
    is_approximation: bool = True
    page_size_name: str = "Letter"
    width_pt: float = 612.0
    height_pt: float = 792.0
    orientation: Literal["portrait", "landscape"] = "portrait"
    margins_in: dict[str, float] = Field(
        default_factory=lambda: {"top": 0.75, "bottom": 1.0, "left": 0.625, "right": 0.625}
    )
    columns: int = 1
    col_width_pt: float = 0.0
    col_gap_pt: float = 18.0
    columns_balanced: bool = False
    is_two_column_paper: bool = False
    title_block: TitleBlockSpec = Field(default_factory=TitleBlockSpec)
    heading_style: HeadingStyleSpec = Field(default_factory=HeadingStyleSpec)
    caption_style: CaptionStyleSpec = Field(default_factory=CaptionStyleSpec)
    reference_style: ReferenceStyleSpec = Field(default_factory=ReferenceStyleSpec)
    body_font: str = "Times-Roman"
    body_installed_font: str = "Liberation Serif"
    body_size_pt: float = 10.0
    line_spacing: float = 1.12
    para_indent_pt: float = 10.0
    body_align: Literal["left", "center", "right", "justify"] = "justify"
    font_substitutions: list[dict[str, Any]] = Field(default_factory=list)
    sections: list[DetectedPaperSection] = Field(default_factory=list)
    figure_positions: list[str] = Field(default_factory=list)
    table_positions: list[str] = Field(default_factory=list)
    reference_sentences: list[str] = Field(default_factory=list, exclude=True)
    reference_sentence_hashes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CollectedSectionEntry(BaseModel):
    """User-provided, drafted, skipped/placeholder, or pasted content for one section."""

    key: str
    label: str
    kind: str
    status: Literal["filled", "draft", "placeholder", "skipped"] = "placeholder"
    content: str = ""
    source_notes: str = ""
    after_section_key: str = ""
    fig_or_tbl_num: int = 0
    column_group: int = 0
    width_pt: float = 0.0
    height_pt: float = 0.0
    table_rows: list[list[str]] = Field(default_factory=list)


class PaperProject(BaseModel):
    """Persistent guided paper collection state stored in ~/.spark/papers/<id>/content.json."""

    paper_id: str
    created_at: str
    updated_at: str
    reference_path: str
    reference_kind: str
    spec: PaperReferenceSpec
    entries: list[CollectedSectionEntry] = Field(default_factory=list)
    extra_sections: list[CollectedSectionEntry] = Field(default_factory=list)
    current_index: int = 0
    status: Literal["in_progress", "approved", "completed"] = "in_progress"
    estimated_pages: int = 1
    docs_id: str = ""
    docs_url: str = ""
    last_completed_step: str = ""
    local_docx_path: str = ""
    local_pdf_path: str = ""
