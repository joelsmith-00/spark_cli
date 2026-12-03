"""Tests for Stage 7B: Google Forms Content Generator, Validator, Approval UI, and CLI."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.forms import (
    FormSpec,
    Question,
    approve_form_spec,
    generate_form_spec,
    save_form_spec_json,
    validate_and_filter_questions,
)

runner = CliRunner()


class SequenceFormProvider(BaseProvider):
    """Fake LLM provider returning scripted JSON strings per call and recording schemas."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-form-provider"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return self.chat_json(messages, json_schema or {}, temperature=0.2)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.2,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
        if not self._responses:
            return json.dumps({"questions": []})
        return self._responses.pop(0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


def _make_mcq(idx: int, *, correct: Optional[list[str]] = None) -> dict[str, Any]:
    opts = [f"Option A{idx}", f"Option B{idx}", f"Option C{idx}", f"Option D{idx}"]
    return {
        "type": "multiple_choice",
        "text": f"Python question number {idx}?",
        "options": opts,
        "required": True,
        "correct_answers": correct if correct is not None else [opts[0]],
        "points": 1,
        "explanation": f"Explanation {idx}.",
    }


def test_form_spec_and_question_pydantic_constraints() -> None:
    """Verify FormSpec max 30 questions, Question type variants, and choice 2-8 option bounds."""
    valid_q = Question(
        type="multiple_choice",
        text="What is 2 + 2?",
        options=["3", "4", "5", "6"],
        correct_answers=["4"],
        points=2,
    )
    assert valid_q.points == 2

    # 8 supported types all construct cleanly
    for qtype in ("short_answer", "paragraph", "linear_scale", "date", "time"):
        Question(type=qtype, text=f"Sample {qtype}")  # type: ignore[arg-type]

    # Choice type with < 2 options fails
    with pytest.raises(Exception):
        Question(type="dropdown", text="Pick one", options=["OnlyOne"])

    # Choice type with > 8 options fails
    with pytest.raises(Exception):
        Question(
            type="checkboxes",
            text="Too many",
            options=[f"O{i}" for i in range(9)],
        )

    # FormSpec enforces <= 30 questions
    qs_31 = [Question(type="short_answer", text=f"Q{i}") for i in range(31)]
    with pytest.raises(Exception):
        FormSpec(title="Too Big", questions=qs_31)


def test_validator_drops_malformed_dedupes_and_blocks_pii() -> None:
    """Verify validator drops bad MCQs, normalizes case, dedupes stems, and blocks invented PII."""
    raw = [
        # Valid MCQ
        _make_mcq(1),
        # Duplicate stem (different punctuation/case) -> must be dropped
        {
            "type": "multiple_choice",
            "text": "python question number 1!",
            "options": ["Option A1", "Option B1"],
            "correct_answers": ["Option A1"],
        },
        # Quiz MCQ with ZERO correct answers -> dropped
        _make_mcq(2, correct=[]),
        # Quiz MCQ with TWO correct answers -> dropped
        _make_mcq(3, correct=["Option A3", "Option B3"]),
        # Quiz MCQ whose correct answer is NOT in options -> dropped
        _make_mcq(4, correct=["Not In Options"]),
        # Quiz MCQ with case mismatch that resolves cleanly -> accepted & normalized
        {
            "type": "multiple_choice",
            "text": "Case normalization MCQ?",
            "options": ["True", "False"],
            "correct_answers": ["true"],
            "points": 1,
        },
        # Too few options -> dropped
        {
            "type": "multiple_choice",
            "text": "Bad options?",
            "options": ["Only one"],
            "correct_answers": ["Only one"],
        },
        # Invented PII (email) -> dropped
        {
            "type": "short_answer",
            "text": "Contact john.doe99@example.com for details?",
        },
        # More than 8 options -> truncated cleanly to 8
        {
            "type": "checkboxes",
            "text": "Pick languages",
            "options": [f"Lang {i}" for i in range(10)],
            "correct_answers": ["Lang 0", "Lang 2"],
        },
    ]

    valid = validate_and_filter_questions(raw, quiz_mode=True)
    stems = [q.text for q in valid]
    assert stems == [
        "Python question number 1?",
        "Case normalization MCQ?",
        "Pick languages",
    ]
    assert valid[1].correct_answers == ["True"]
    assert len(valid[2].options) == 8


def test_batched_generation_and_topup() -> None:
    """Verify 12 questions split into batches of 5/5/2 and top-up fills dropped items."""
    # Batch 1 asks for 5: give 3 valid + 1 duplicate + 1 missing correct answer => keeps 3
    batch1 = json.dumps(
        {
            "title": "Python 101 Quiz",
            "description": "Introductory test",
            "questions": [
                _make_mcq(1),
                _make_mcq(2),
                _make_mcq(2),  # duplicate -> dropped
                _make_mcq(3, correct=["WrongOpt"]),  # invalid answer -> dropped
                _make_mcq(4),
            ],
        }
    )
    # Batch 2 asks for 5 => 5 valid (total 8)
    batch2 = json.dumps({"questions": [_make_mcq(i) for i in range(5, 10)]})
    # Batch 3 asks for remaining (min(5, 12-8)=4) => 2 valid (total 10)
    batch3 = json.dumps({"questions": [_make_mcq(10), _make_mcq(11)]})
    # Top-up asks for 2 => 2 valid (total 12)
    topup = json.dumps({"questions": [_make_mcq(12), _make_mcq(13)]})

    provider = SequenceFormProvider([batch1, batch2, batch3, topup])
    spec = asyncio.run(
        generate_form_spec(
            "Python 101",
            provider=provider,
            num_questions=12,
            question_type="mcq",
            quiz_mode=True,
            collect_email=True,
        )
    )

    assert spec.title == "Python 101 Quiz"
    assert spec.quiz_mode is True
    assert spec.collect_email is True
    assert len(spec.questions) == 12
    assert len(provider.calls) == 4
    # First batch schema asks max 5 and includes title/description
    first_schema = provider.calls[0]["schema"]
    assert first_schema["properties"]["questions"]["maxItems"] == 5
    assert "title" in first_schema["properties"]
    # Second batch asks max 5 without meta
    second_schema = provider.calls[1]["schema"]
    assert second_schema["properties"]["questions"]["maxItems"] == 5
    assert "title" not in second_schema["properties"]


def test_malformed_json_recovery_and_topup() -> None:
    """Verify markdown fences, trailing commas, prose wrappers, and totally invalid JSON recover."""
    # Call 1: markdown fence + prose + trailing comma, returns 2 valid questions out of 5 requested
    noisy_json = (
        "Sure! Here is the quiz:\n```json\n"
        '{\n  "title": "Recovered Form",\n  "description": "Clean",\n  "questions": [\n'
        + json.dumps(_make_mcq(1))
        + ",\n"
        + json.dumps(_make_mcq(2))
        + ",\n  ],\n}\n```\nHope this helps!"
    )
    # Call 2 (topup 1): completely unparseable junk
    junk = "Sorry, I cannot comply with that request as JSON."
    # Call 3 (topup 2): remaining 3 valid questions
    good_rest = json.dumps({"questions": [_make_mcq(3), _make_mcq(4), _make_mcq(5)]})

    provider = SequenceFormProvider([noisy_json, junk, good_rest])
    spec = asyncio.run(
        generate_form_spec(
            "Recovered Python Quiz",
            provider=provider,
            num_questions=5,
            question_type="multiple_choice",
            quiz_mode=True,
        )
    )
    assert spec.title == "Recovered Form"
    assert len(spec.questions) == 5


def test_approval_screen_edit_and_yes_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify approval [y/n/edit] launches $EDITOR JSON edit and --yes skips prompt."""
    spec = FormSpec(
        title="Draft Title",
        description="Desc",
        quiz_mode=False,
        questions=[
            Question(type="short_answer", text="What is your favorite module?"),
        ],
    )
    buf = StringIO()
    test_console = Console(file=buf, force_terminal=False)

    # --yes skips interactive prompt
    ok_yes, out_yes = approve_form_spec(spec, console=test_console, yes=True)
    assert ok_yes is True
    assert out_yes.title == "Draft Title"

    # Real $EDITOR shell script modifying title inside temp JSON
    editor_script = tmp_path / "fake_editor.py"
    editor_script.write_text(
        "import json, sys; p = sys.argv[1]; "
        "d = json.load(open(p)); d['title'] = 'Edited By User'; "
        "json.dump(d, open(p, 'w'))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EDITOR", f"python3 {editor_script}")

    answers = iter(["edit", "y"])
    ok_edit, out_edit = approve_form_spec(
        spec,
        console=test_console,
        yes=False,
        input_fn=lambda _: next(answers),
    )
    assert ok_edit is True
    assert out_edit.title == "Edited By User"

    # Declining with 'n' returns False
    ok_no, _ = approve_form_spec(
        spec,
        console=test_console,
        yes=False,
        input_fn=lambda _: "n",
    )
    assert ok_no is False


def test_form_draft_cli_saves_without_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `spark form-draft` writes ~/.spark/outputs/forms/form_spec.json with no browser."""
    monkeypatch.setenv("HOME", str(tmp_path))

    provider = SequenceFormProvider(
        [
            json.dumps(
                {
                    "title": "CLI Draft Quiz",
                    "description": "Generated offline",
                    "questions": [_make_mcq(1), _make_mcq(2), _make_mcq(3)],
                }
            )
        ]
    )

    with patch("spark_cli.providers.factory.get_provider", return_value=provider):
        with patch("spark_cli.browser.session.BrowserSession") as mock_browser:
            res = runner.invoke(
                app,
                [
                    "form-draft",
                    "Python basics",
                    "--questions",
                    "3",
                    "--type",
                    "mcq",
                    "--quiz",
                    "--email",
                    "--yes",
                ],
            )

    assert res.exit_code == 0, res.stdout
    mock_browser.assert_not_called()

    saved_file = tmp_path / ".spark" / "outputs" / "forms" / "form_spec.json"
    assert saved_file.exists()
    data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert data["title"] == "CLI Draft Quiz"
    assert data["quiz_mode"] is True
    assert data["collect_email"] is True
    assert len(data["questions"]) == 3
