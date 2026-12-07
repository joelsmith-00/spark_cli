"""Tests for Stage 8E-2: AI-assisted Office recipes, routing, name resolution, and approval flows."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional

from docx import Document
import openpyxl
from pptx import Presentation
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import SparkConfig, ensure_spark_home, load_config
from spark_cli.files.router import classify_local_route, execute_local_route
from spark_cli.index.scanner import build_index
from spark_cli.main import app
from spark_cli.office.recipes import (
    ExcelFromTextRecipe,
    FixDocumentRecipe,
    MakeSlidesRecipe,
    SummarizeDocumentRecipe,
    resolve_file_or_name,
)
from spark_cli.office.word import read_docx
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe
from spark_cli.recipes.runner import run_recipe, try_route_and_run_recipe
from spark_cli.safety.paths import add_allowed_root

cli_runner = CliRunner()


class FakeOfficeRecipeProvider(BaseProvider):
    """Deterministic fake forced-JSON provider for the 4 AI Office recipes."""

    def __init__(self, *, slide_count: int = 4) -> None:
        self._slide_count = slide_count
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-office-recipe"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return "{}"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}

        if "key_points" in props and "overview" in props:
            return json.dumps(
                {
                    "title": "Executive Summary",
                    "overview": "Concise overview of the indexed document.",
                    "key_points": ["First main point", "Second main point"],
                    "takeaways": ["Key takeaway action"],
                }
            )

        if "slides" in props:
            slides = [
                {
                    "title": f"Slide Topic {i}",
                    "bullets": [f"Bullet A for {i}", f"Bullet B for {i}"],
                    "notes": f"Speaker note {i}",
                }
                for i in range(1, self._slide_count + 1)
            ]
            return json.dumps(
                {
                    "title": "Local AI Architecture",
                    "subtitle": "Offline Presentation",
                    "slides": slides,
                }
            )

        if "headers" in props and "rows" in props:
            return json.dumps(
                {
                    "sheet_name": "Expenses",
                    "headers": ["Item", "Qty", "Cost"],
                    "rows": [["Notebook", 2, 120], ["Pen", 5, 25]],
                }
            )

        if "changes" in props:
            return json.dumps(
                {
                    "changes": [
                        {
                            "before": "teh project plan",
                            "after": "the project plan",
                            "reason": "spelling typo",
                        },
                        {
                            "before": "was finalize",
                            "after": "was finalized",
                            "reason": "verb tense",
                        },
                    ]
                }
            )

        return "{}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 4 for _ in texts]


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    ws = tmp_path / "docs"
    ws.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(ws))
    return ws


def test_office_routing_table_and_name_resolution_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Routing matches convert/ppt/merge/summarize accurately and confirms index-resolved names."""
    ws = _setup_workspace(tmp_path, monkeypatch)
    cfg = load_config()

    # Create sample files & index them
    word_file = ws / "my_resume.docx"
    d = Document()
    d.add_paragraph("Resume experience and skills.")
    d.save(str(word_file))

    pdf1 = ws / "part1.pdf"
    pdf2 = ws / "part2.pdf"
    from tests.test_office import _make_text_pdf_bytes

    pdf1.write_bytes(_make_text_pdf_bytes("PDF_PART_1"))
    pdf2.write_bytes(_make_text_pdf_bytes("PDF_PART_2"))

    build_index([ws], show_progress=False)

    # 1. Routing checks
    assert classify_local_route("convert this word file to pdf")["route"] == "office_convert"
    assert classify_local_route("merge these pdfs")["route"] == "office_pdf_merge"

    r_ppt, s_ppt = match_recipe("make a ppt on local AI", config=cfg)
    assert r_ppt is not None and r_ppt.name == "make-slides" and s_ppt >= 0.35

    r_sum_doc, s_sum = match_recipe(f"summarize {word_file}", config=cfg)
    assert r_sum_doc is not None and r_sum_doc.name == "summarize-document" and s_sum >= 0.35

    r_sum_web, _ = match_recipe("summarize https://example.com", config=cfg)
    assert r_sum_web is not None and r_sum_web.name == "page-summarizer"

    r_excel, _ = match_recipe("excel from text Item: Pen Qty: 2", config=cfg)
    assert r_excel is not None and r_excel.name == "excel-from-text"

    r_fix, _ = match_recipe(f"fix document {word_file}", config=cfg)
    assert r_fix is not None and r_fix.name == "fix-document"

    # 2. Name-to-path resolution confirms full path before acting
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    with pytest.raises(ValueError, match="Cancelled"):
        resolve_file_or_name("my resume", console=con, input_fn=lambda _p: "n")
    assert str(word_file.resolve()) in buf.getvalue()

    resolved = resolve_file_or_name("my resume", console=con, input_fn=lambda _p: "y")
    assert resolved == word_file.resolve()

    with pytest.raises(FileNotFoundError):
        resolve_file_or_name("nonexistent_blueprint_xyz", console=con, input_fn=lambda _p: "y")

    # 3. Execute local routes for convert & merge with confirmation
    conv_ok = asyncio.run(
        execute_local_route(
            classify_local_route("convert this word file to pdf"),
            console=con,
            input_fn=lambda _p: "y",
        )
    )
    assert conv_ok is True
    assert (ws / "my_resume.pdf").exists()

    merge_ok = asyncio.run(
        execute_local_route(
            classify_local_route("merge these pdfs"),
            console=con,
            input_fn=lambda _p: "y",
        )
    )
    assert merge_ok is True
    merged_pdfs = list(ws.glob("*-merged*.pdf"))
    assert len(merged_pdfs) == 1


def test_summarize_document_recipe_and_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """summarize-document creates a 1-page .docx or .md summary after approval without touching original."""
    ws = _setup_workspace(tmp_path, monkeypatch)
    cfg = load_config()
    src = ws / "notes.txt"
    src.write_text("Project architecture uses SQLite FTS5 and local inference.", encoding="utf-8")
    provider = FakeOfficeRecipeProvider()
    con = Console(file=StringIO(), force_terminal=False, no_color=True)

    # Decline approval -> cancelled, no file written
    res_cancel = asyncio.run(
        try_route_and_run_recipe(
            f"summarize {src}",
            None,
            provider=provider,
            config=cfg,
            console=con,
            input_fn=lambda _p: "n",
        )
    )
    assert res_cancel is not None
    assert res_cancel.outputs.get("cancelled") is True
    assert not (ws / "notes-summary.docx").exists()

    # Approve -> creates 1-page .docx summary
    res_ok = asyncio.run(
        run_recipe(
            SummarizeDocumentRecipe(),
            {"file": str(src), "format": "docx", "yes": False, "_input_fn": lambda _p: "y", "_console": con},
            provider=provider,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res_ok.success is True
    out_docx = Path(res_ok.files[0])
    assert out_docx.exists()
    assert "Concise overview" in read_docx(out_docx)["text"]


def test_make_slides_recipe_caps_at_12_and_requires_outline_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """make-slides caps decks at max 12 slides and builds .pptx only after outline approval."""
    ws = _setup_workspace(tmp_path, monkeypatch)
    cfg = load_config().model_copy(update={"downloads_dir": str(ws)})
    provider = FakeOfficeRecipeProvider(slide_count=15)
    con = Console(file=StringIO(), force_terminal=False, no_color=True)

    # Cancel on outline approval
    res_cancel = asyncio.run(
        try_route_and_run_recipe(
            "make a ppt on Local AI",
            None,
            provider=provider,
            config=cfg,
            console=con,
            input_fn=lambda _p: "n",
        )
    )
    assert res_cancel is not None and res_cancel.outputs.get("cancelled") is True
    assert list(ws.glob("*.pptx")) == []

    # Approve outline -> creates .pptx capped at <= 12 slides
    out_pptx = ws / "local-ai.pptx"
    res_ok = asyncio.run(
        run_recipe(
            MakeSlidesRecipe(),
            {
                "topic": "Local AI Architecture",
                "slides": 12,
                "out": str(out_pptx),
                "_input_fn": lambda _p: "y",
                "_console": con,
            },
            provider=provider,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res_ok.success is True
    assert out_pptx.exists()
    prs = Presentation(str(out_pptx))
    assert len(prs.slides) <= 12


def test_excel_from_text_and_fix_document_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """excel-from-text builds clean .xlsx; fix-document shows before/after table and writes NEW copy."""
    ws = _setup_workspace(tmp_path, monkeypatch)
    cfg = load_config().model_copy(update={"downloads_dir": str(ws)})
    provider = FakeOfficeRecipeProvider()
    con = Console(file=StringIO(), force_terminal=False, no_color=True)

    # excel-from-text
    out_xlsx = ws / "expenses.xlsx"
    res_xl = asyncio.run(
        run_recipe(
            ExcelFromTextRecipe(),
            {
                "text": "bought 2 notebooks 120 and 5 pens 25",
                "out": str(out_xlsx),
                "_input_fn": lambda _p: "y",
                "_console": con,
            },
            provider=provider,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res_xl.success is True
    assert out_xlsx.exists()
    wb = openpyxl.load_workbook(str(out_xlsx))
    assert wb.active["A2"].value == "Notebook"
    wb.close()

    # fix-document
    draft = ws / "draft.docx"
    doc = Document()
    doc.add_paragraph("Review teh project plan which was finalize yesterday.")
    doc.save(str(draft))
    orig_bytes = draft.read_bytes()

    fix_buf = StringIO()
    fix_con = Console(file=fix_buf, force_terminal=False, no_color=True, width=140)
    res_fix = asyncio.run(
        run_recipe(
            FixDocumentRecipe(),
            {"file": str(draft), "_input_fn": lambda _p: "y", "_console": fix_con},
            provider=provider,
            config=cfg,
            ui=fix_con,
            no_dashboard=True,
        )
    )
    assert res_fix.success is True
    assert draft.read_bytes() == orig_bytes  # Original untouched
    edited_path = Path(res_fix.files[0])
    assert edited_path.exists()
    assert edited_path != draft
    edited_text = read_docx(edited_path)["text"]
    assert "the project plan" in edited_text
    assert "was finalized" in edited_text
    assert "teh project plan" in fix_buf.getvalue()  # Before/after shown to user


def test_spark_recipes_lists_office_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark recipes` displays all 4 new Office recipes."""
    _setup_workspace(tmp_path, monkeypatch)
    res = cli_runner.invoke(app, ["recipes"])
    assert res.exit_code == 0
    for name in ("summarize-document", "make-slides", "excel-from-text", "fix-document"):
        assert name in res.output
