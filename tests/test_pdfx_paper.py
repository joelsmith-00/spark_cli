"""Tests for Stage 15C: two-column IEEE-style paper layout clone, blank figure frames, and fidelity."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz  # type: ignore
import pytest
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from PIL import Image, ImageDraw
from rich.console import Console

from spark_cli.files.router import classify_local_route
from spark_cli.pdfx.analyze import analyze_pdf
from spark_cli.pdfx.fidelity import score_pdf_layout_fidelity
from spark_cli.pdfx.fill import run_pdf_fill_workflow
from spark_cli.pdfx.layout import clone_pdf_document_layout, extract_layout_template
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.paths import add_allowed_root


class FakePaperMapperProvider(BaseProvider):
    """Deterministic FAKE provider returning empty LLM override so deterministic paper role mapper runs."""

    @property
    def name(self) -> str:
        return "fake-paper-mapper"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(self, messages, json_schema=None) -> str:
        return "{}"

    def chat_json(self, messages, schema, temperature: float = 0.0) -> str:
        return json.dumps({"assignments": []})

    def embed(self, text: str) -> list[float]:
        return [0.1] * 8


def _make_ieee_paper_pdf(path: Path) -> tuple[Path, bytes]:
    """Generate a synthetic IEEE-style two-column research paper PDF with title block, figure, table, and refs."""
    # Unique sample diagram image whose bytes must NOT appear in blank-frame output
    fig_img = Image.new("RGB", (210, 96), (25, 65, 130))
    dr = ImageDraw.Draw(fig_img)
    dr.rectangle((6, 6, 203, 89), outline=(255, 220, 40), width=4)
    dr.line((20, 48, 190, 48), fill=(255, 255, 255), width=3)
    img_buf = io.BytesIO()
    fig_img.save(img_buf, format="PNG")
    raw_fig_bytes = img_buf.getvalue()

    doc = fitz.open()
    pg = doc.new_page(width=595, height=842)

    # Full-width centered title block above columns
    pg.insert_text(fitz.Point(95, 62), "Sample Research Paper Architecture", fontsize=22, fontname="tibo")
    pg.insert_text(fitz.Point(215, 88), "Sample Author A, Sample Author B", fontsize=11, fontname="tiro")
    pg.insert_text(fitz.Point(165, 105), "Department of Computer Science, Sample Institute", fontsize=10, fontname="tiit")

    # Left column x=[54, 286], Right column x=[309, 541] (gap = 23pt)
    # Left column content
    pg.insert_textbox(
        fitz.Rect(54, 132, 286, 178),
        "Abstract—Forbidden sample abstract prose must never leak into the cloned IEEE paper output document.",
        fontsize=9.5,
        fontname="tibi",
    )
    pg.insert_textbox(
        fitz.Rect(54, 182, 286, 214),
        "Index Terms—sample indexing, forbidden phrase, benchmarking.",
        fontsize=9.5,
        fontname="tibi",
    )
    pg.insert_text(fitz.Point(118, 226), "I. INTRODUCTION", fontsize=11, fontname="tibo")
    pg.insert_textbox(
        fitz.Rect(54, 236, 286, 305),
        "Forbidden introductory sample paragraph discusses baseline legacy workflows. Legacy assumptions should stay excluded.",
        fontsize=10,
        fontname="tiro",
    )
    pg.insert_text(fitz.Point(54, 322), "A. System Overview", fontsize=10, fontname="tiit")
    pg.insert_textbox(
        fitz.Rect(54, 334, 286, 396),
        "Forbidden subsection prose describes hypothetical sample pipelines in detail across multiple lines.",
        fontsize=10,
        fontname="tiro",
    )
    # Embedded raster figure in left column + caption
    pg.insert_image(fitz.Rect(58, 412, 280, 508), stream=raw_fig_bytes)
    pg.insert_text(fitz.Point(80, 524), "Fig. 1. Sample architecture block diagram.", fontsize=9, fontname="tiro")
    pg.insert_textbox(
        fitz.Rect(54, 542, 286, 620),
        "Forbidden evaluation commentary explains chart lines inside the sample document template cleanly.",
        fontsize=10,
        fontname="tiro",
    )

    # Right column content
    pg.insert_text(fitz.Point(365, 144), "II. METHODOLOGY", fontsize=11, fontname="tibo")
    pg.insert_textbox(
        fitz.Rect(309, 156, 541, 224),
        "Forbidden methodology sample section explains theoretical bounds in detail for formatting extraction.",
        fontsize=10,
        fontname="tiro",
    )
    # Bordered table in right column
    x_cols = [309, 425, 541]
    y_rows = [242, 266, 290, 314]
    for x in x_cols:
        pg.draw_line(fitz.Point(x, y_rows[0]), fitz.Point(x, y_rows[-1]), color=(0, 0, 0), width=0.9)
    for y in y_rows:
        pg.draw_line(fitz.Point(x_cols[0], y), fitz.Point(x_cols[-1], y), color=(0, 0, 0), width=0.9)
    tbl_vals = [["Metric", "Sample"], ["Speed", "Sample 1x"], ["Memory", "Sample 2GB"]]
    for ri, row in enumerate(tbl_vals):
        for ci, val in enumerate(row):
            pg.insert_text(fitz.Point(x_cols[ci] + 6, y_rows[ri] + 16), val, fontsize=9, fontname="tiro")

    pg.insert_text(fitz.Point(378, 354), "REFERENCES", fontsize=11, fontname="tibo")
    pg.insert_textbox(
        fitz.Rect(309, 368, 541, 412),
        "[1] S. Author, \"Forbidden sample paper reference title alpha,\" Journal of Samples, 2025.",
        fontsize=8.5,
        fontname="tiro",
    )
    pg.insert_textbox(
        fitz.Rect(309, 418, 541, 462),
        "[2] T. Researcher, \"Forbidden sample conference study beta,\" Proceedings, 2024.",
        fontsize=8.5,
        fontname="tiro",
    )

    doc.save(str(path))
    doc.close()
    return path, raw_fig_bytes


def test_two_column_ieee_paper_clone_blank_figures_styles_and_fidelity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-column IEEE paper produces real w:cols num=2, single-col title, blank figure frame, highlights, and fidelity >= 0.80."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ws = tmp_path / "paper_ws"
    ws.mkdir()
    add_allowed_root(str(ws))

    ref_pdf, sample_fig_bytes = _make_ieee_paper_pdf(ws / "sample_paper.pdf")
    orig_hash = hashlib.sha256(ref_pdf.read_bytes()).hexdigest()

    an = analyze_pdf(ref_pdf)
    tpl = extract_layout_template(ref_pdf, analysis=an)
    assert tpl.is_two_column_paper is True
    assert tpl.columns == 2
    assert tpl.col_gap_pt >= 12.0
    assert any("Liberation Serif" in s.installed_font or "Nimbus Roman" in s.installed_font for s in tpl.font_substitutions)

    my_paper = ws / "my_paper.txt"
    my_paper.write_text(
        "\n".join(
            [
                "# Title",
                "Local Privacy-Preserving Document Automation",
                "# Authors",
                "Test Person, Coauthor Example",
                "# Affiliations",
                "Department of Informatics, Example Company",
                "# Abstract",
                "We present an offline pipeline for formatting structured user manuscripts on CPU hardware.",
                "# Keywords",
                "local AI, layout cloning, document automation",
                "# I. INTRODUCTION",
                "Privacy-sensitive documents should remain strictly local on personal workstations.",
                "## A. Design Goals",
                "The architecture runs deterministically without external API calls or leakage.",
                "[FIGURE 1: Modular offline workflow]",
                "Experimental evaluations run cleanly across generated benchmark fixtures.",
                "# II. METHODOLOGY",
                "Each text segment maps strictly to its detected structural layout role with [Add metric note].",
                "[TABLE I: Evaluation Summary]",
                "| System | Latency |",
                "| --- | --- |",
                "| Local CPU | 14 ms |",
                "| Baseline | 42 ms |",
                "# References",
                "[1] Test Person, \"Offline PDF Analysis,\" Example Symposium, 2026.",
                "[2] Example Team, \"Visual Fidelity Metrics,\" Open Proceedings, 2026.",
            ]
        ),
        encoding="utf-8",
    )

    buf = io.StringIO()
    res = asyncio.run(
        clone_pdf_document_layout(
            ref=ref_pdf,
            content=my_paper,
            preview=True,
            yes=True,
            provider=FakePaperMapperProvider(),
            console=Console(file=buf, no_color=True, width=160),
        )
    )
    assert hashlib.sha256(ref_pdf.read_bytes()).hexdigest() == orig_hash
    assert res.is_two_column_paper is True

    out_docx = Path(res.docx_path)
    assert out_docx.exists()
    assert out_docx.name == "my_paper-paper.docx"

    doc = Document(str(out_docx))
    xml_bytes = out_docx.read_bytes()

    # 1. Verify section 1 is single-col (title block) & section 2 uses real OOXML w:cols w:num="2"
    with zipfile.ZipFile(out_docx, "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        names = zf.namelist()
    assert 'w:num="1"' in doc_xml
    assert 'w:num="2"' in doc_xml
    assert "continuous" in doc_xml

    # 2. Verify NO sample figure bytes embedded in word/media (blank_images default ON for paper)
    media_files = [n for n in names if n.startswith("word/media/")]
    assert len(media_files) == 0
    assert len(doc.inline_shapes) == 0
    assert sample_fig_bytes not in xml_bytes

    # 3. Verify named styles & blank figure placeholder text + user caption + highlighted [Add ...]
    style_names_used = {p.style.name for p in doc.paragraphs if p.text.strip()}
    assert "Title" in style_names_used
    assert "Heading 1" in style_names_used

    all_para_text = "\n".join(p.text for p in doc.paragraphs)
    all_tbl_text = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    combined_txt = all_para_text + "\n" + all_tbl_text

    assert "Local Privacy-Preserving Document Automation" in combined_txt
    assert "Insert Figure 1 here" in all_tbl_text
    assert "Fig. 1. Modular offline workflow" in combined_txt
    assert "Forbidden sample abstract prose" not in combined_txt
    assert "Forbidden introductory sample paragraph" not in combined_txt
    assert "Forbidden sample paper reference" not in combined_txt

    # Placeholder [Add metric note] must be yellow-highlighted
    highlighted_runs = [
        r.text
        for p in doc.paragraphs
        for r in p.runs
        if r.font.highlight_color == WD_COLOR_INDEX.YELLOW
    ]
    assert any("Add metric note" in txt for txt in highlighted_runs)

    # 4. Visual fidelity & aspect scores when LibreOffice is present
    if shutil.which("libreoffice") or shutil.which("soffice"):
        assert Path(res.pdf_path).exists()
        assert Path(res.side_by_side_path).exists()
        assert set(res.aspect_scores.keys()) >= {"title_block", "columns", "headings", "figures", "margins"}
        assert res.fidelity_score >= 0.80
        # Compare explicitly against a deliberately single-column mismatched PDF
        wrong_pdf = ws / "wrong_1col.pdf"
        wdoc = fitz.open()
        wpg = wdoc.new_page(width=595, height=842)
        wpg.insert_text(fitz.Point(54, 400), "Single tiny left-margin paragraph only.", fontsize=10, fontname="helv")
        wdoc.save(str(wrong_pdf))
        wdoc.close()
        rep_bad = score_pdf_layout_fidelity(ref_pdf, wrong_pdf, sample_analysis=an)
        assert rep_bad.combined_score < res.fidelity_score

    # 5. Verify --keep-images explicitly preserves sample image when requested
    keep_out = ws / "kept_images.docx"
    res_keep = asyncio.run(
        clone_pdf_document_layout(
            ref=ref_pdf,
            content=my_paper,
            out=keep_out,
            blank_images=False,
            yes=True,
            provider=FakePaperMapperProvider(),
            console=Console(file=io.StringIO(), no_color=True, width=160),
        )
    )
    doc_keep = Document(str(res_keep.docx_path))
    assert len(doc_keep.inline_shapes) >= 1


def test_paper_nl_routing_and_missing_content_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Research paper NL routes (including typos & @paths) route cleanly and ask if content is missing."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ws = tmp_path / "nl"
    ws.mkdir()
    add_allowed_root(str(ws))

    ref_pdf, _ = _make_ieee_paper_pdf(ws / "sample_paper.pdf")
    cnt = ws / "paper.txt"
    cnt.write_text("# Title\nTest Person Paper\n# I. INTRO\nClean content body.", encoding="utf-8")

    r1 = classify_local_route(f"use the smpl pdf at {ref_pdf} and put my contnt in the same frmat")
    assert r1 is not None and r1["route"] == "pdf_fill" and r1["ref"] == str(ref_pdf)

    r2 = classify_local_route("type my reasearch papr in this frmat")
    assert r2 is not None and r2["route"] == "pdf_fill" and r2["mode"] == "document"

    r3 = classify_local_route("fill this paper templat with my contnt")
    assert r3 is not None and r3["route"] == "pdf_fill" and r3["mode"] == "document"

    # Missing content prompts user cleanly via input_fn
    asked: list[str] = []

    def _ask(prompt: str) -> str:
        asked.append(prompt)
        if "content file" in prompt.lower():
            return str(cnt)
        return "y"

    res = asyncio.run(
        run_pdf_fill_workflow(
            ref=ref_pdf,
            content=None,
            text=None,
            mode="document",
            yes=True,
            provider=FakePaperMapperProvider(),
            console=Console(file=io.StringIO(), no_color=True),
            input_fn=_ask,
        )
    )
    assert any("content file" in p.lower() for p in asked)
    assert Path(res.docx_path).exists()
