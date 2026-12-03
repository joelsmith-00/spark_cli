"""Tests for Stage 7D: Google Forms Quiz Mode, Email Collection, Verification, and Resume."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes import GoogleFormRecipe, load_progress, run_recipe
from spark_cli.recipes.forms import FormSpec, Question, verify_responder_preview
from spark_cli.recipes.steps import NonRetryableStepError

runner = CliRunner()


class FakeQuizProvider(BaseProvider):
    """Minimal fake provider for Stage 7D quiz/resume tests."""

    @property
    def name(self) -> str:
        return "fake-quiz-provider"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return "{}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


@pytest.fixture(scope="module")
def quiz_server() -> LocalTestServer:
    """Start local HTTP test server with extended quiz/email/stateful Google Forms routes."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_quiz_mode_answer_key_email_and_preview_verification(
    quiz_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Settings->Quiz & Collect email, Answer key per question, and preview verification."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    quiz_server.reset_mock_form()

    spec = FormSpec(
        title="Python Quiz 7D",
        description="Quiz with email collection",
        quiz_mode=True,
        collect_email=True,
        questions=[
            Question(
                type="multiple_choice",
                text="What does len([1, 2, 3]) return?",
                options=["2", "3", "4", "Error"],
                correct_answers=["3"],
                points=2,
                explanation="List has 3 items.",
            ),
            Question(
                type="multiple_choice",
                text="Which keyword starts a loop in Python?",
                options=["repeat", "for", "loop", "iterate"],
                correct_answers=["for"],
                points=3,
                explanation="'for' iterates over sequences.",
            ),
            Question(
                type="checkboxes",
                text="Select immutable Python types",
                options=["tuple", "list", "str", "dict"],
                correct_answers=["tuple", "str"],
                points=5,
                explanation="Tuples and strings cannot be mutated in place.",
            ),
        ],
    )

    res = asyncio.run(
        run_recipe(
            GoogleFormRecipe(),
            {
                "topic": spec.title,
                "form_spec": spec,
                "forms_url": f"{quiz_server.base_url}/forms/u/0/?hl=en",
                "yes": True,
            },
            provider=FakeQuizProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )

    assert res.success is True, res.message
    ver = res.outputs.get("verification") or {}
    assert ver.get("ok") is True
    assert ver.get("expected_count") == 3
    assert ver.get("actual_count") == 3

    srv_state = quiz_server._server._mock_form_state  # type: ignore[union-attr]
    assert srv_state["quiz_mode"] is True
    assert srv_state["collect_email"] is True
    assert len(srv_state["questions"]) == 3
    assert srv_state["questions"][0]["points"] == 2
    assert srv_state["questions"][0]["correct_answers"] == ["3"]
    assert srv_state["questions"][0]["feedback"] == "List has 3 items."
    assert srv_state["questions"][2]["correct_answers"] == ["tuple", "str"]


def test_verification_mismatch_detection(
    quiz_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify verify_responder_preview reports missing count and title mismatches clearly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    quiz_server.reset_mock_form()

    quiz_server._server._mock_form_state = {  # type: ignore[union-attr]
        "title": "Mismatch Form",
        "description": "",
        "collect_email": False,
        "quiz_mode": False,
        "questions": [
            {"text": "Completely Different Title", "options": ["A", "B"]},
        ],
    }
    expected_spec = FormSpec(
        title="Mismatch Form",
        questions=[
            Question(type="short_answer", text="Expected Question One"),
            Question(type="short_answer", text="Expected Question Two"),
        ],
    )

    async def _run() -> dict[str, Any]:
        async with BrowserSession(headless=True, config=cfg) as session:
            return await verify_responder_preview(
                expected_spec,
                f"{quiz_server.base_url}/forms/d/e/mock-view-123/viewform",
                session,
                forms_home_url=f"{quiz_server.base_url}/forms/u/0/?hl=en",
            )

    ver = asyncio.run(_run())
    assert ver["ok"] is False
    assert ver["expected_count"] == 2
    assert ver["actual_count"] == 1
    assert any("count mismatch" in m.lower() for m in ver["mismatches"])
    assert any("Question #1 mismatch" in m for m in ver["mismatches"])


def test_crash_at_question_4_and_resume_without_duplicates(
    quiz_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inject crash at question 4, inspect progress.json, and `spark recipe resume` without duplicates."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    quiz_server.reset_mock_form()

    questions = [
        Question(
            type="multiple_choice",
            text=f"Unique Quiz Question {i}",
            options=[f"A{i}", f"B{i}", f"C{i}"],
            correct_answers=[f"A{i}"],
            points=1,
            explanation=f"Exp {i}",
        )
        for i in range(1, 6)
    ]
    spec = FormSpec(
        title="Resumable 5Q Quiz",
        quiz_mode=True,
        collect_email=True,
        questions=questions,
    )

    # Inject crash when filling Question 4 text
    import spark_cli.recipes.forms.builder as builder_mod

    orig_fill = builder_mod._fill_textbox

    async def _crash_on_q4(loc: Any, value: str) -> None:
        if value == "Unique Quiz Question 4":
            raise NonRetryableStepError("Injected simulated crash at Question 4")
        await orig_fill(loc, value)

    with patch("spark_cli.recipes.forms.builder._fill_textbox", side_effect=_crash_on_q4):
        crashed_res = asyncio.run(
            run_recipe(
                GoogleFormRecipe(),
                {
                    "topic": spec.title,
                    "form_spec": spec,
                    "forms_url": f"{quiz_server.base_url}/forms/u/0/?hl=en",
                    "yes": True,
                },
                provider=FakeQuizProvider(),
                config=cfg,
                headless=True,
                no_dashboard=True,
                yolo=True,
            )
        )

    assert crashed_res.success is False
    run_id = crashed_res.run_id
    run_dir = Path(crashed_res.run_dir or "")
    prog = load_progress(run_dir)
    assert prog is not None
    assert prog.status == "failed"
    assert prog.outputs["completed_questions"] == 3
    assert "/forms/d/mock-form-123/edit" in str(prog.outputs["edit_url"])

    # Server currently has questions 1..3 saved cleanly (plus optional trailing blank card before crash)
    srv_before = quiz_server._server._mock_form_state  # type: ignore[union-attr]
    assert [q["text"] for q in srv_before["questions"] if q["text"]] == [
        "Unique Quiz Question 1",
        "Unique Quiz Question 2",
        "Unique Quiz Question 3",
    ]

    # Now resume via CLI `spark recipe resume <run_id>` without patch!
    with patch("spark_cli.recipes.forms.google_form.get_provider", return_value=FakeQuizProvider()):
        cli_res = runner.invoke(
            app,
            ["recipe", "resume", run_id, "--headless", "--no-dashboard", "--yolo"],
        )

    assert cli_res.exit_code == 0, cli_res.stdout
    assert "Resumed" in cli_res.stdout or "VERIFIED" in cli_res.stdout

    # Final form on server must contain exact 5 unique questions in order, zero duplicates!
    srv_after = quiz_server._server._mock_form_state  # type: ignore[union-attr]
    assert [q["text"] for q in srv_after["questions"]] == [
        "Unique Quiz Question 1",
        "Unique Quiz Question 2",
        "Unique Quiz Question 3",
        "Unique Quiz Question 4",
        "Unique Quiz Question 5",
    ]

    prog_after = load_progress(run_dir)
    assert prog_after is not None
    assert prog_after.status == "completed"
    assert prog_after.outputs["completed_questions"] == 5
