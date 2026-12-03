"""Tests for Stage 7E: attendance-form, quiz-from-pdf, and data-scraper recipes."""

from __future__ import annotations

import asyncio
import csv
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional

import pytest
from rich.console import Console

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, get_outputs_dir, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes import (
    AttendanceFormRecipe,
    DataScraperRecipe,
    QuizFromPdfRecipe,
    get_recipe_by_name,
    run_recipe,
)
from spark_cli.recipes.attendance_form import build_attendance_spec
from spark_cli.recipes.quiz_from_pdf import prepare_quiz_source_chunks
from spark_cli.safety.paths import add_allowed_root


class FakeExtraProvider(BaseProvider):
    """Fake provider returning grounded quiz JSON and recording prompts sent."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-extra-provider"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return self.chat_json(messages, json_schema or {})

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.2,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        return json.dumps(
            {
                "title": "Binary Search Trees Quiz",
                "description": "Generated solely from provided notes",
                "questions": [
                    {
                        "type": "multiple_choice",
                        "text": "What is the average search time in a balanced BST?",
                        "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
                        "required": True,
                        "correct_answers": ["O(log n)"],
                        "points": 2,
                        "explanation": "Balanced BST halves search space per step.",
                    },
                    {
                        "type": "multiple_choice",
                        "text": "Which traversal of a BST yields sorted keys?",
                        "options": ["Preorder", "Inorder", "Postorder", "Level-order"],
                        "required": True,
                        "correct_answers": ["Inorder"],
                        "points": 2,
                        "explanation": "Inorder visits left, root, right.",
                    },
                ],
            }
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v = [0.1, 0.0, 0.0, 0.0]
            if "bst" in low or "tree" in low or "inorder" in low:
                v = [0.95, 0.2, 0.0, 0.0]
            vecs.append(v)
        return vecs


@pytest.fixture(scope="module")
def extra_server() -> LocalTestServer:
    """Start local HTTP test server hosting mock Google Forms + scraping routes."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_attendance_form_field_mapping_and_builder(
    extra_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify attendance-form maps Name, Register Number, Department, Date, Present/Absent cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    extra_server.reset_mock_form()

    assert get_recipe_by_name("attendance-form") is not None

    spec = build_attendance_spec("CSE Year 2", date="2026-12-03")
    assert spec.title == "CSE Year 2 Attendance (2026-12-03)"
    assert [(q.text, q.type) for q in spec.questions] == [
        ("Name", "short_answer"),
        ("Register Number", "short_answer"),
        ("Department", "short_answer"),
        ("Date (2026-12-03)", "date"),
        ("Present/Absent", "multiple_choice"),
    ]
    assert spec.questions[4].options == ["Present", "Absent"]

    custom_spec = build_attendance_spec("Lab B", fields="Name, Register Number, Remarks, Status")
    assert [(q.text, q.type) for q in custom_spec.questions] == [
        ("Name", "short_answer"),
        ("Register Number", "short_answer"),
        ("Remarks", "paragraph"),
        ("Present/Absent", "multiple_choice"),
    ]

    res = asyncio.run(
        run_recipe(
            AttendanceFormRecipe(),
            {
                "class_name": "CSE Year 2",
                "date": "2026-12-03",
                "forms_url": f"{extra_server.base_url}/forms/u/0/?hl=en",
                "yes": True,
            },
            provider=FakeExtraProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res.success is True, res.message
    assert res.recipe_name == "attendance-form"
    assert res.outputs["questions"] == 5
    assert (res.outputs.get("verification") or {}).get("ok") is True

    srv_state = extra_server._server._mock_form_state  # type: ignore[union-attr]
    assert [q["text"] for q in srv_state["questions"]] == [
        "Name",
        "Register Number",
        "Department",
        "Date (2026-12-03)",
        "Present/Absent",
    ]
    assert srv_state["questions"][4]["options"] == ["Present", "Absent"]


def test_quiz_from_pdf_allowlist_and_source_grounding(
    extra_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Stage 6 path allowlist blocks unapproved paths and quiz prompts stay grounded in file text."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    extra_server.reset_mock_form()

    assert get_recipe_by_name("quiz-from-pdf") is not None

    notes_dir = tmp_path / "study_notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    notes_file = notes_dir / "bst_notes.txt"
    notes_file.write_text(
        "Binary Search Trees (BST): Average search time in a balanced BST is O(log n). "
        "An Inorder traversal of a BST yields keys in sorted ascending order.",
        encoding="utf-8",
    )

    provider = FakeExtraProvider()

    # 1. Before adding folder to Stage 6 allowlist -> MUST reject with `spark access add` hint
    with pytest.raises(PermissionError, match="spark access add"):
        prepare_quiz_source_chunks(notes_file, topic="BST", provider=provider)

    # 2. Allow the folder cleanly and run QuizFromPdfRecipe end-to-end
    add_allowed_root(str(notes_dir))

    res = asyncio.run(
        run_recipe(
            QuizFromPdfRecipe(),
            {
                "file": str(notes_file),
                "topic": "Binary Search Trees",
                "questions": 2,
                "type": "mcq",
                "forms_url": f"{extra_server.base_url}/forms/u/0/?hl=en",
                "yes": True,
            },
            provider=provider,
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res.success is True, res.message
    assert res.recipe_name == "quiz-from-pdf"
    assert res.outputs.get("source_file") == str(notes_file.resolve())

    # Confirm the LLM prompt instructed strict grounding in the source chunks
    user_prompts = [
        m["content"]
        for call in provider.calls
        for m in call["messages"]
        if m.get("role") == "user"
    ]
    assert any("Base EVERY question strictly on the SOURCE TEXT" in p for p in user_prompts)
    assert any("Inorder traversal" in p for p in user_prompts)

    srv_state = extra_server._server._mock_form_state  # type: ignore[union-attr]
    assert srv_state["quiz_mode"] is True
    assert len(srv_state["questions"]) == 2
    assert srv_state["questions"][0]["correct_answers"] == ["O(log n)"]


def test_data_scraper_table_and_list_to_csv_json(
    extra_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify data-scraper extracts table and repeated list, renders preview, and saves CSV+JSON."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    assert get_recipe_by_name("data-scraper") is not None

    buf = StringIO()
    test_console = Console(file=buf, force_terminal=False)

    # 1. HTML <table> scrape
    res_tbl = asyncio.run(
        run_recipe(
            DataScraperRecipe(),
            {"url": f"{extra_server.base_url}/scrape-table", "output_name": "courses"},
            provider=FakeExtraProvider(),
            config=cfg,
            ui=test_console,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res_tbl.success is True, res_tbl.message
    assert res_tbl.outputs["kind"] == "table"
    assert res_tbl.outputs["columns"] == ["Code", "Course", "Credits"]
    assert res_tbl.outputs["row_count"] == 3
    assert len(res_tbl.files) == 2

    csv_path = Path([f for f in res_tbl.files if f.endswith(".csv")][0])
    json_path = Path([f for f in res_tbl.files if f.endswith(".json")][0])
    assert csv_path.exists() and json_path.exists()
    assert csv_path.parent == get_outputs_dir() / "data"

    with open(csv_path, encoding="utf-8") as cf:
        csv_rows = list(csv.DictReader(cf))
    assert len(csv_rows) == 3
    assert csv_rows[0]["Code"] == "CS101"
    assert csv_rows[1]["Course"] == "Data Structures"

    json_obj = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_obj["row_count"] == 3
    assert "Intro to Python" in buf.getvalue()

    # 2. Repeated list scrape
    res_lst = asyncio.run(
        run_recipe(
            DataScraperRecipe(),
            {"url": f"{extra_server.base_url}/scrape-list", "output_name": "workshops"},
            provider=FakeExtraProvider(),
            config=cfg,
            ui=test_console,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res_lst.success is True, res_lst.message
    assert res_lst.outputs["kind"] == "list"
    assert res_lst.outputs["row_count"] == 3
    assert res_lst.outputs["rows"][0]["name"] == "Git Essentials"
    assert res_lst.outputs["rows"][2]["room"] == "Lab C"
