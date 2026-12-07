"""Tests for Stage 8D-3 local A4 .docx/PDF fallback, extra document recipes, routing, and CLI aliases."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional

from docx import Document
from docx.shared import Inches, Mm
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig
from spark_cli.docs.documents import (
    MeetingMinutesRecipe,
    NoticeRecipe,
    ReportOutlineRecipe,
)
from spark_cli.docs.letters.generator import LetterSpec
from spark_cli.docs.local_builder import (
    build_letter_locally,
    convert_docx_to_pdf,
    record_docs_failure,
    reset_docs_failures,
    should_suggest_local_fallback,
)
from spark_cli.docs.profile import UserProfile, save_user_profile
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.registry import match_recipe
from spark_cli.recipes.runner import run_recipe
from spark_cli.ui.session import InteractiveSession

cli_runner = CliRunner()


class FakeDocExtrasProvider(BaseProvider):
    """Deterministic fake JSON provider for extra document recipes and routing."""

    def __init__(self, responses: Optional[list[str]] = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-docs-extra"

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
        if self._responses:
            return self._responses.pop(0)
        return "{}"

    def embed(self, text: str) -> list[float]:
        return [0.0] * 8


def test_local_a4_layout_pdf_fallback_and_failure_suggestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local builder enforces A4, 1-inch margins, single spacing, PDF conversion, and failure suggestion."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    dl_dir = tmp_path / "SparkLetters"
    spec = LetterSpec(
        letter_type="leave",
        sender_name="Test Person",
        sender_designation="Coordinator",
        sender_organization="Example Company",
        recipient_title="Manager",
        date="07 December 2026",
        subject="Leave Request",
        salutation="Dear Manager,",
        paragraphs=["I am requesting leave on 12 December 2026 for a family event."],
        closing="Yours sincerely,",
        signature="Test Person\nCoordinator\nExample Company",
    )

    out = build_letter_locally(spec, fmt="both", download_dir=dl_dir, yes=True)
    docx_p = Path(out["docx_path"])
    assert docx_p.exists()

    # Check A4 dimensions (210mm x 297mm), 1-inch margins, 11.5pt font, single line spacing
    doc = Document(str(docx_p))
    sec = doc.sections[0]
    assert abs(sec.page_width - Mm(210)) < Mm(2)
    assert abs(sec.page_height - Mm(297)) < Mm(2)
    assert abs(sec.top_margin - Inches(1.0)) < Mm(1)
    assert abs(sec.left_margin - Inches(1.0)) < Mm(1)
    assert doc.styles["Normal"].paragraph_format.line_spacing == 1.0
    assert "Subject: Leave Request" in "\n".join(p.text for p in doc.paragraphs)

    # If LibreOffice is installed on host, PDF must exist too; also verify graceful no-tool fallback
    if out.get("pdf_path"):
        assert Path(out["pdf_path"]).exists()
        assert Path(out["pdf_path"]).read_bytes().startswith(b"%PDF")

    monkeypatch.setattr("spark_cli.docs.local_builder.shutil.which", lambda _: None)
    monkeypatch.setitem(__import__("sys").modules, "reportlab", None)
    pdf_missing, note = convert_docx_to_pdf(docx_p, dl_dir)
    assert pdf_missing is None
    assert "unavailable" in note.lower() or "saved .docx only" in note.lower()

    # Consecutive Docs failures trigger --local suggestion after 2 failures
    reset_docs_failures()
    assert should_suggest_local_fallback() is False
    record_docs_failure()
    assert should_suggest_local_fallback() is False
    record_docs_failure()
    assert should_suggest_local_fallback() is True
    reset_docs_failures()
    assert should_suggest_local_fallback() is False


def test_document_routing_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Natural-language routing picks google-doc-letter, notice, meeting-minutes, and report-outline accurately."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    r_letter, s1 = match_recipe(
        "write a permission letter to my MD that I will be taking leave on 12 December"
    )
    assert r_letter is not None and r_letter.name == "google-doc-letter" and s1 >= 0.35

    r_notice, s2 = match_recipe("write a notice about the sports day")
    assert r_notice is not None and r_notice.name == "notice" and s2 >= 0.35

    r_minutes, s3 = match_recipe("meeting minutes for sprint planning")
    assert r_minutes is not None and r_minutes.name == "meeting-minutes" and s3 >= 0.35

    r_outline, s4 = match_recipe("write a report outline for our Q4 systems review")
    assert r_outline is not None and r_outline.name == "report-outline" and s4 >= 0.35


def test_extra_document_recipes_local_and_mock_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All three extra recipes (meeting-minutes, notice, report-outline) build locally & in mock Google Docs."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    save_user_profile(
        UserProfile(
            full_name="Test Person",
            designation="Coordinator",
            organization="Example Company",
            city="Sample City",
        )
    )
    dl_dir = tmp_path / "SparkLetters"
    con = Console(file=StringIO(), no_color=True)
    cfg = SparkConfig(headless=True)

    # 1. MeetingMinutesRecipe (--local)
    prov_min = FakeDocExtrasProvider(
        responses=[
            json.dumps(
                {
                    "summary_note": "Reviewed Q4 milestones.",
                    "agenda_items": ["Release schedule", "QA coverage"],
                    "decisions": ["Ship milestone 1 on Friday"],
                    "action_items": [
                        {"owner": "Test Person", "task": "Publish checklist", "due": "10 Dec 2026"}
                    ],
                }
            )
        ]
    )
    res_min = asyncio.run(
        run_recipe(
            MeetingMinutesRecipe(),
            {
                "title": "Q4 Review",
                "date": "07 December 2026",
                "attendees": "Test Person, Alex QA",
                "notes": "Discussed release and QA checklist.",
                "local": True,
                "download_dir": str(dl_dir),
                "format": "both",
                "yes": True,
            },
            provider=prov_min,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res_min.success is True
    assert res_min.outputs["docx_path"]
    assert "Action Items" in "\n".join(p.text for p in Document(res_min.outputs["docx_path"]).paragraphs)

    # 2. NoticeRecipe against LocalTestServer mock Google Docs!
    prov_notice = FakeDocExtrasProvider(
        responses=[
            json.dumps(
                {
                    "heading": "Annual Sports Day Notice",
                    "paragraphs": [
                        "All participants are informed that Annual Sports Day will be held on 15 December 2026."
                    ],
                }
            )
        ]
    )
    with LocalTestServer() as srv:
        res_not = asyncio.run(
            run_recipe(
                NoticeRecipe(),
                {
                    "title": "Annual Sports Day",
                    "date": "07 December 2026",
                    "details": "Held on 15 December 2026 at Main Ground.",
                    "url": f"{srv.base_url}/docs/new",
                    "download_dir": str(dl_dir),
                    "format": "docx",
                    "yes": True,
                },
                provider=prov_notice,
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )
        assert res_not.success is True
        assert res_not.outputs["docx_path"]

    # 3. ReportOutlineRecipe (--local)
    prov_rep = FakeDocExtrasProvider(
        responses=[
            json.dumps(
                {
                    "subtitle": "Executive Overview",
                    "sections": [
                        {"heading": "Introduction", "description": "Context and goals of the audit."},
                        {"heading": "Architecture", "description": "Core pipeline layout and data flows."},
                        {"heading": "Recommendations", "description": "Prioritized reliability improvements."},
                    ],
                }
            )
        ]
    )
    res_rep = asyncio.run(
        run_recipe(
            ReportOutlineRecipe(),
            {
                "title": "Platform Reliability Report",
                "brief": "Summarize system health and next actions.",
                "local": True,
                "download_dir": str(dl_dir),
                "format": "docx",
                "yes": True,
            },
            provider=prov_rep,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res_rep.success is True
    assert res_rep.outputs["docx_path"]
    outline_txt = "\n".join(p.text for p in Document(res_rep.outputs["docx_path"]).paragraphs)
    assert "1. Introduction" in outline_txt
    assert "3. Recommendations" in outline_txt


def test_spark_letter_alias_slash_command_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark letter ... --local --yes`, `/letter`, and `spark outputs` all work end-to-end."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    save_user_profile(
        UserProfile(
            full_name="Test Person",
            designation="Analyst",
            organization="Example Company",
            city="Sample City",
        )
    )
    dl_dir = tmp_path / "SparkLetters"

    prov = FakeDocExtrasProvider(
        responses=[
            json.dumps(
                {
                    "letter_type": "leave",
                    "recipient_title": "Manager",
                    "reason": "family event",
                    "raw_dates": "12 December 2026",
                }
            ),
            json.dumps(
                {
                    "subject": "Leave Request for 12 December 2026",
                    "paragraphs": ["I respectfully request leave on 12 December 2026 for a family event."],
                }
            ),
            json.dumps(
                {
                    "letter_type": "permission",
                    "recipient_title": "Director",
                    "purpose": "conference attendance",
                    "raw_dates": "14 December 2026",
                }
            ),
            json.dumps(
                {
                    "subject": "Permission Request for Conference",
                    "paragraphs": ["I request permission to attend the conference on 14 December 2026."],
                }
            ),
        ]
    )
    monkeypatch.setattr("spark_cli.providers.factory.get_provider", lambda cfg: prov)

    res_cli = cli_runner.invoke(
        app,
        [
            "letter",
            "write a leave letter to my Manager for 12 December 2026 because of a family event",
            "--local",
            "--format",
            "docx",
            "--download-dir",
            str(dl_dir),
            "--yes",
        ],
    )
    assert res_cli.exit_code == 0
    assert (dl_dir / "Leave Letter - 07 December 2026.docx").exists() or any(dl_dir.glob("Leave Letter*.docx"))

    # InteractiveSession `/letter` slash command
    sess_buf = StringIO()
    interactive = InteractiveSession(console=Console(file=sess_buf, no_color=True))
    keep = interactive.handle_slash_command(
        f'/letter "permission letter to Director for conference on 14 December 2026" --local --format docx --download-dir {dl_dir} --yes'
    )
    assert keep is True
    assert any(dl_dir.glob("Permission Letter*.docx"))

    # `spark outputs` shows generated letters
    out_res = cli_runner.invoke(app, ["outputs"], env={"COLUMNS": "140"})
    assert out_res.exit_code == 0
    assert "Leave Letter" in out_res.output
