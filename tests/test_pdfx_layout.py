"""Tests for Stage 15B: PDF document layout clone, tables/logos, font substitution, and fidelity scoring."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz  # type: ignore
import pytest
from docx import Document
from PIL import Image, ImageDraw
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.main import app
from spark_cli.office.template_builder import DocFromReferenceRecipe
from spark_cli.pdfx.analyze import analyze_pdf
from spark_cli.pdfx.fidelity import score_pdf_layout_fidelity
from spark_cli.pdfx.fill import run_pdf_fill_workflow
from spark_cli.pdfx.layout import (
    HONEST_PDF_DOC_NOTICE,
    clone_pdf_document_layout,
    extract_layout_template,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.runner import run_recipe
from spark_cli.safety.paths import add_allowed_root
from spark_cli.status import collect_offline_status

cli_runner = CliRunner()


class FakeLayoutMapperProvider(BaseProvider):
    """Deterministic FAKE provider mapping user blocks onto layout block IDs cleanly."""

    def __init__(self, json_replies: Optional[list[str]] = None) -> None:
        self._replies = list(json_replies or [])
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-layout-mapper"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(self, messages, json_schema=None) -> str:
        return "{}"

    def chat_json(self, messages, schema, temperature: float = 0.0) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        if self._replies:
            return self._replies.pop(0)
        return json.dumps({"assignments": []})

    def embed(self, text: str) -> list[float]:
        return [0.1] * 8


def _make_sample_report_pdf(path: Path) -> Path:
    """Create a synthetic document PDF with logo image, centered title, 2-col block, bordered table, and footer."""
    logo = Image.new("RGB", (120, 48), (30, 80, 150))
    dr = ImageDraw.Draw(logo)
    dr.rectangle((4, 4, 115, 43), outline=(255, 210, 0), width=3)
    logo_buf = io.BytesIO()
    logo.save(logo_buf, format="PNG")

    doc = fitz.open()
    pg = doc.new_page(width=595, height=842)

    # Logo centered top
    pg.insert_image(fitz.Rect(237, 36, 357, 84), stream=logo_buf.getvalue())

    # Title & Date
    pg.insert_text(fitz.Point(165, 118), "Example Company Annual Report", fontsize=18, fontname="hebo")
    pg.insert_text(fitz.Point(54, 146), "14 December 2026", fontsize=11, fontname="helv")

    # Heading + flowing paragraph (sample text that must NEVER leak into cloned doc)
    pg.insert_text(fitz.Point(54, 178), "1. Executive Summary", fontsize=14, fontname="hebo")
    pg.insert_text(
        fitz.Point(54, 200),
        "Forbidden sample sentence alpha should never leak into the cloned document output.",
        fontsize=11,
        fontname="helv",
    )

    # Two-column block (4 narrow lines on left and 4 narrow lines on right)
    for i in range(4):
        y = 240 + i * 16
        pg.insert_text(fitz.Point(54, y), f"Left sample col line {i+1}", fontsize=10, fontname="helv")
        pg.insert_text(fitz.Point(320, y), f"Right sample col line {i+1}", fontsize=10, fontname="helv")

    # Bordered 3x2 table
    x_cols = [54, 290, 520]
    y_rows = [330, 355, 380, 405]
    for x in x_cols:
        pg.draw_line(fitz.Point(x, y_rows[0]), fitz.Point(x, y_rows[-1]), color=(0, 0, 0), width=1.0)
    for y in y_rows:
        pg.draw_line(fitz.Point(x_cols[0], y), fitz.Point(x_cols[-1], y), color=(0, 0, 0), width=1.0)
    tbl_sample = [
        ["Metric", "Sample Target"],
        ["Latency", "Sample placeholder zero"],
        ["Coverage", "Sample baseline one"],
    ]
    for r_i, row in enumerate(tbl_sample):
        for c_i, val in enumerate(row):
            pg.insert_text(fitz.Point(x_cols[c_i] + 6, y_rows[r_i] + 17), val, fontsize=10, fontname="helv")

    # Closing / Signature & Footer
    pg.insert_text(fitz.Point(54, 460), "Yours sincerely,", fontsize=11, fontname="helv")
    pg.insert_text(fitz.Point(54, 795), "Confidential - Example Company Sample Footer", fontsize=9, fontname="helv")

    doc.save(str(path))
    doc.close()
    return path


def _make_simple_wrong_layout_pdf(path: Path) -> Path:
    """Create a tiny deliberately mismatched layout PDF (tiny left corner blob, no table/logo)."""
    doc = fitz.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(fitz.Point(420, 720), "Tiny bottom-right corner text only.", fontsize=8, fontname="cour")
    doc.save(str(path))
    doc.close()
    return path


def test_document_layout_extraction_roles_tables_logos_and_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extracts roles, font substitutions, tables, and logos; builds DOCX/PDF without leaking sample text."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "layout_ws"
    work.mkdir()
    add_allowed_root(str(work))

    ref_pdf = _make_sample_report_pdf(work / "sample_report.pdf")
    orig_hash = hashlib.sha256(ref_pdf.read_bytes()).hexdigest()

    an = analyze_pdf(ref_pdf)
    assert an.classification == "document"
    assert len(an.images) >= 1

    tpl = extract_layout_template(ref_pdf, analysis=an)
    roles = {s.role for s in tpl.slots}
    assert "title" in roles
    assert "heading" in roles
    assert "date_line" in roles
    assert "signature" in roles
    assert "table_cell" in roles
    assert any(s.image_asset is not None for s in tpl.slots)
    assert tpl.columns >= 2
    assert len(tpl.font_substitutions) >= 1

    content_md = work / "user_report.md"
    content_md.write_text(
        "\n".join(
            [
                "Title: Test Person Quarterly Summary",
                "Date: 14 December 2026",
                "## Overview",
                "This document describes Test Person work at Example Company cleanly.",
                "- Left bullet point one",
                "- Right bullet point two",
                "| Indicator | Value |",
                "| --- | --- |",
                "| Throughput | 420 req/s |",
                "| Reliability | 99.9% |",
                "Closing: Yours sincerely,",
            ]
        ),
        encoding="utf-8",
    )

    # Decline approval -> nothing created
    buf_cancel = io.StringIO()
    with pytest.raises(ValueError, match="cancelled"):
        asyncio.run(
            clone_pdf_document_layout(
                ref=ref_pdf,
                content=content_md,
                yes=False,
                provider=FakeLayoutMapperProvider(),
                console=Console(file=buf_cancel, no_color=True, width=160),
                input_fn=lambda _p: "n",
            )
        )
    assert HONEST_PDF_DOC_NOTICE in buf_cancel.getvalue()
    assert not (work / "user_report-layout.docx").exists()

    # Approve and clone with auto-tuning
    buf_ok = io.StringIO()
    res = asyncio.run(
        clone_pdf_document_layout(
            ref=ref_pdf,
            content=content_md,
            preview=True,
            yes=True,
            provider=FakeLayoutMapperProvider(),
            console=Console(file=buf_ok, no_color=True, width=160),
        )
    )
    assert HONEST_PDF_DOC_NOTICE in buf_ok.getvalue()
    assert hashlib.sha256(ref_pdf.read_bytes()).hexdigest() == orig_hash

    out_docx = Path(res.docx_path)
    assert out_docx.exists()
    doc = Document(str(out_docx))
    assert len(doc.tables) >= 1
    assert len(doc.inline_shapes) >= 1  # re-placed logo image

    # Extract full text (paragraphs + tables) to confirm zero sample leakage
    all_txt = "\n".join(
        [p.text for p in doc.paragraphs]
        + [c.text for t in doc.tables for r in t.rows for c in r.cells]
    )
    assert "Test Person Quarterly Summary" in all_txt
    assert "Forbidden sample sentence alpha" not in all_txt
    assert "Sample placeholder zero" not in all_txt

    if shutil.which("libreoffice") or shutil.which("soffice"):
        assert Path(res.pdf_path).exists()
        assert Path(res.side_by_side_path).exists()
        assert res.rounds_run >= 1
        assert res.fidelity_score > 0.0


def test_fidelity_score_high_for_matching_layout_and_low_for_wrong_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Visual fidelity scores high (>0.80) for matching layout with different wording, and much lower for wrong layout."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "fid"
    work.mkdir()
    add_allowed_root(str(work))

    ref_pdf = _make_sample_report_pdf(work / "ref.pdf")

    # Build a second PDF with identical block/table/logo layout positions but DIFFERENT text
    same_layout_diff_words = work / "clone_words.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=595, height=842)
    logo = Image.new("RGB", (120, 48), (40, 120, 80))
    buf = io.BytesIO()
    logo.save(buf, format="PNG")
    pg.insert_image(fitz.Rect(237, 36, 357, 84), stream=buf.getvalue())
    pg.insert_text(fitz.Point(165, 118), "Completely Different Heading Here", fontsize=18, fontname="hebo")
    pg.insert_text(fitz.Point(54, 146), "20 January 2027", fontsize=11, fontname="helv")
    pg.insert_text(fitz.Point(54, 178), "1. Project Notes", fontsize=14, fontname="hebo")
    pg.insert_text(fitz.Point(54, 200), "Brand new text written inside matching layout boundaries.", fontsize=11, fontname="helv")
    for i in range(4):
        y = 240 + i * 16
        pg.insert_text(fitz.Point(54, y), f"Different left item {i+1}", fontsize=10, fontname="helv")
        pg.insert_text(fitz.Point(320, y), f"Different right item {i+1}", fontsize=10, fontname="helv")
    x_cols = [54, 290, 520]
    y_rows = [330, 355, 380, 405]
    for x in x_cols:
        pg.draw_line(fitz.Point(x, y_rows[0]), fitz.Point(x, y_rows[-1]), color=(0, 0, 0), width=1.0)
    for y in y_rows:
        pg.draw_line(fitz.Point(x_cols[0], y), fitz.Point(x_cols[-1], y), color=(0, 0, 0), width=1.0)
    for r_i in range(3):
        for c_i in range(2):
            pg.insert_text(fitz.Point(x_cols[c_i] + 6, y_rows[r_i] + 17), f"Val_{r_i}_{c_i}", fontsize=10, fontname="helv")
    pg.insert_text(fitz.Point(54, 460), "Best regards,", fontsize=11, fontname="helv")
    pg.insert_text(fitz.Point(54, 795), "Public Footer Note - Test Person", fontsize=9, fontname="helv")
    doc.save(str(same_layout_diff_words))
    doc.close()

    wrong_pdf = _make_simple_wrong_layout_pdf(work / "wrong.pdf")

    rep_good = score_pdf_layout_fidelity(
        ref_pdf, same_layout_diff_words, side_by_side_out=work / "sbs.png"
    )
    rep_bad = score_pdf_layout_fidelity(ref_pdf, wrong_pdf)

    assert rep_good.combined_score > 0.80
    assert rep_bad.combined_score < rep_good.combined_score - 0.15
    assert Path(rep_good.side_by_side_path).exists()


def test_doc_from_reference_uses_pdf_layout_path_and_status_doctor_report_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """doc-from-reference PDF path delegates to layout clone; fill-pdf --mode document, doctor & /status report PDF/OCR."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "ext"
    work.mkdir()
    add_allowed_root(str(work))

    ref_pdf = _make_sample_report_pdf(work / "sample_doc.pdf")
    notes = work / "draft.txt"
    notes.write_text("Title: Test Person Draft\nOur new clean paragraph for testing.\n", encoding="utf-8")

    con = Console(file=io.StringIO(), no_color=True)
    res_recipe = asyncio.run(
        run_recipe(
            DocFromReferenceRecipe(),
            {
                "template": str(ref_pdf),
                "content": str(notes),
                "yes": True,
                "_console": con,
            },
            provider=FakeLayoutMapperProvider(),
            ui=con,
            no_dashboard=True,
        )
    )
    assert res_recipe.success is True
    assert res_recipe.outputs["is_approximation"] is True
    assert Path(res_recipe.outputs["docx_path"]).exists()

    # fill-pdf --mode document auto/forced
    res_fill = asyncio.run(
        run_pdf_fill_workflow(
            ref=ref_pdf,
            content=notes,
            mode="document",
            yes=True,
            provider=FakeLayoutMapperProvider(),
            console=Console(file=io.StringIO(), no_color=True),
        )
    )
    assert res_fill.mode == "document"
    assert Path(res_fill.docx_path).exists()

    # /status reports Office / PDF engine + OCR availability
    st_rep = collect_offline_status()
    office_feat = [f for f in st_rep.features if f.id == "office-tools"][0]
    assert "PyMuPDF" in office_feat.summary or "fallback" in office_feat.summary
    assert "OCR:" in office_feat.summary
