"""Tests for Stage 8D-1 local user profile, letter templates, content generator, and approval UI."""

from __future__ import annotations

import asyncio
from datetime import date
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.memory import record_successful_run_memory
from spark_cli.agent.runlog import RunLogger
from spark_cli.docs.letters.generator import (
    approve_letter_spec,
    generate_letter_spec,
    parse_natural_dates,
    render_letter_text,
    save_letter_draft,
)
from spark_cli.docs.letters.templates import LETTER_TEMPLATES
from spark_cli.docs.profile import (
    UserProfile,
    load_user_profile,
    run_profile_edit,
    run_profile_setup,
    save_user_profile,
)
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.secrets import redact_secrets

cli_runner = CliRunner()


class FakeLetterProvider(BaseProvider):
    """Deterministic fake provider returning controlled extraction/body JSON."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-letter"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        self.calls.append({"messages": messages, "schema": json_schema})
        return self._responses.pop(0) if self._responses else "{}"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        if self._responses:
            return self._responses.pop(0)
        if "paragraphs" in str(schema):
            return json.dumps(
                {
                    "subject": "Formal Request",
                    "paragraphs": ["I am writing regarding the matter stated above."],
                }
            )
        return json.dumps({"letter_type": "custom"})

    def embed(self, text: str) -> list[float]:
        return [0.1] * 8


def test_profile_setup_edit_show_and_privacy_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User profile saves only locally and is redacted from run logs and RAG memory."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    buf = StringIO()
    con = Console(file=buf, no_color=True)

    setup_answers = iter(
        [
            "Test Person",
            "Senior Analyst",
            "Example Company",
            "555-010-9999",
            "Metropolis",
        ]
    )
    prof = run_profile_setup(console=con, input_fn=lambda _: next(setup_answers))
    assert prof.full_name == "Test Person"
    assert (tmp_path / "user_profile.yaml").exists()

    # Edit phone only (keep rest via Enter)
    edit_answers = iter(["", "", "", "555-019-1234", ""])
    updated = run_profile_edit(console=con, input_fn=lambda _: next(edit_answers))
    assert updated.full_name == "Test Person"
    assert updated.phone == "555-019-1234"
    assert load_user_profile().organization == "Example Company"

    res_show = cli_runner.invoke(app, ["profile", "show"])
    assert res_show.exit_code == 0
    assert "Test Person" in res_show.output

    # Profile fields MUST be redacted from RunLogger & RAG memory helpers
    logger = RunLogger("letter for Test Person at Example Company", None, "fake", "fake-3b")
    logger.save_result(True, "Created for Test Person", 1, None, [], 0.2)
    task_json = (logger.run_dir / "task.json").read_text(encoding="utf-8")
    res_json = (logger.run_dir / "result.json").read_text(encoding="utf-8")
    assert "Test Person" not in task_json
    assert "Test Person" not in res_json
    assert "Example Company" not in task_json

    captured_docs: list[list[str]] = []

    class FakeRAG:
        def add_chunks(self, **kwargs: Any) -> None:
            captured_docs.append(kwargs["documents"])

    class FakeEmb(FakeLetterProvider):
        def embed(self, text: str) -> list[float]:
            return [0.2] * 8

    record_successful_run_memory(
        task="Leave letter for Test Person at Example Company",
        final_url=None,
        action_summaries=["typed Test Person"],
        result_text="Done for Test Person",
        provider=FakeEmb([]),
        store=FakeRAG(),  # type: ignore[arg-type]
    )
    assert captured_docs
    assert "Test Person" not in captured_docs[0][0]
    assert "Example Company" not in captured_docs[0][0]
    assert "Test Person" not in redact_secrets("Signed by Test Person")


def test_natural_date_parsing_and_ambiguity() -> None:
    """Natural date parser handles explicit spans cleanly and flags ambiguous phrases."""
    ref = date(2026, 12, 7)  # Monday

    d_tom, amb1 = parse_natural_dates("tomorrow", today=ref)
    assert not amb1 and d_tom == ["08 December 2026"]

    d_mon, amb2 = parse_natural_dates("next Monday", today=ref)
    assert not amb2 and d_mon == ["14 December 2026"]

    d_span, amb3 = parse_natural_dates("12 and 13 December", today=ref)
    assert not amb3 and d_span == ["12 December 2026", "13 December 2026"]

    d_amb, amb4 = parse_natural_dates("sometime next week", today=ref)
    assert amb4 and d_amb == []

    d_amb2, amb5 = parse_natural_dates("Monday or Tuesday", today=ref)
    assert amb5 and d_amb2 == []


def test_missing_field_detection_no_invented_facts_and_lengths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only truly missing required fields are asked; model hallucinations are stripped."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    assert len(LETTER_TEMPLATES) == 8

    # User profile intentionally empty -> sender_name must be asked!
    # LLM pretends recipient_name="John Doe" (unmentioned) and start_date="12 and 13 December",
    # leaves recipient_title & reason missing -> Spark asks ONLY sender_name, recipient_title, reason!
    provider = FakeLetterProvider(
        responses=[
            json.dumps(
                {
                    "letter_type": "leave",
                    "sender_name": "Jane Doe",
                    "recipient_name": "John Doe",
                    "recipient_title": None,
                    "raw_dates": "12 and 13 December",
                    "reason": "",
                }
            ),
            json.dumps(
                {
                    "subject": "Request for Leave on 12 December 2026 and 13 December 2026",
                    "paragraphs": [
                        "I am writing to formally request leave on 12 December 2026 and 13 December 2026 due to a family function.",
                        "All urgent tasks have been documented cleanly before my absence.",
                    ],
                }
            ),
        ]
    )

    asked_prompts: list[str] = []
    answers = iter(["Test Person", "Manager", "family function"])

    def _ask(prompt_txt: str) -> str:
        asked_prompts.append(prompt_txt)
        return next(answers)

    gen = asyncio.run(
        generate_letter_spec(
            "write a leave letter for 12 and 13 December",
            provider=provider,
            length="short",
            tone="respectful",
            ask_missing=True,
            input_fn=_ask,
            console=Console(file=StringIO(), no_color=True),
            today=date(2026, 12, 7),
        )
    )

    assert gen.had_missing_fields is True
    assert set(gen.missing_fields) == {"sender_name", "recipient_title", "reason"}
    # Did NOT re-ask start_date since "12 and 13 December" parsed cleanly!
    assert len(asked_prompts) == 3
    assert gen.spec.sender_name == "Test Person"
    assert gen.spec.recipient_name == ""  # Hallucinated "John Doe" stripped!
    assert gen.spec.fields["start_date"] == "12 December 2026"
    assert gen.spec.fields["end_date"] == "13 December 2026"

    # Non-interactive without missing answers preserves explicit [MISSING: ...] placeholders
    provider2 = FakeLetterProvider(
        responses=[
            json.dumps({"letter_type": "resignation", "recipient_title": "Engineering Manager"}),
            json.dumps({"subject": "Resignation", "paragraphs": ["Please accept my resignation."]}),
        ]
    )
    gen2 = asyncio.run(
        generate_letter_spec(
            "write a resignation letter to my Engineering Manager",
            provider=provider2,
            ask_missing=False,
            console=Console(file=StringIO(), no_color=True),
            today=date(2026, 12, 7),
        )
    )
    assert gen2.had_missing_fields is True
    rendered = render_letter_text(gen2.spec)
    assert "[MISSING: sender_name]" in rendered
    assert "[MISSING: last_working_day]" in rendered


def test_approval_edit_rewrite_yes_guard_and_letter_draft_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Approval supports edit/rewrite, --yes cannot skip when missing fields existed, and letter-draft saves cleanly."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    save_user_profile(
        UserProfile(
            full_name="Test Person",
            designation="Coordinator",
            organization="Example Company",
            city="Sample City",
        )
    )

    provider = FakeLetterProvider(
        responses=[
            json.dumps(
                {
                    "letter_type": "permission",
                    "recipient_title": "Director",
                    "purpose": "attending workshop",
                    "raw_dates": "tomorrow",
                }
            ),
            json.dumps(
                {
                    "subject": "Permission Request",
                    "paragraphs": ["Initial body paragraph requesting permission."],
                }
            ),
            json.dumps(
                {
                    "subject": "Permission Request (Concise)",
                    "paragraphs": ["Shorter rewritten body paragraph."],
                }
            ),
        ]
    )

    buf = StringIO()
    con = Console(file=buf, no_color=True)
    gen = asyncio.run(
        generate_letter_spec(
            "write a permission letter to my Director for attending workshop tomorrow",
            provider=provider,
            ask_missing=True,
            console=con,
            today=date(2026, 12, 7),
        )
    )
    assert gen.had_missing_fields is False

    # Even if yes=True, when had_missing_fields=True it MUST prompt!
    prompted = {"count": 0}

    def _deny_prompt(msg: str) -> str:
        prompted["count"] += 1
        return "n"

    ok_blocked, _ = asyncio.run(
        approve_letter_spec(
            gen.spec,
            provider=provider,
            console=con,
            yes=True,
            had_missing_fields=True,
            input_fn=_deny_prompt,
        )
    )
    assert prompted["count"] == 1
    assert ok_blocked is False

    # Test [r] rewrite -> [e] edit -> [y] approve workflow
    choices = iter(["r", "make it shorter", "e", "y"])

    def _fake_editor(text: str) -> str:
        return text.replace("Shorter rewritten body paragraph.", "Final edited body paragraph.")

    ok_done, final_spec = asyncio.run(
        approve_letter_spec(
            gen.spec,
            provider=provider,
            console=con,
            yes=False,
            had_missing_fields=False,
            input_fn=lambda _: next(choices),
            editor_fn=_fake_editor,
        )
    )
    assert ok_done is True
    assert final_spec.subject == "Permission Request (Concise)"
    assert final_spec.paragraphs == ["Final edited body paragraph."]

    json_p, txt_p = save_letter_draft(final_spec)
    assert json_p.exists() and txt_p.exists()
    assert "Final edited body paragraph." in txt_p.read_text(encoding="utf-8")

    # Test CLI `spark letter-draft "..." --yes` end-to-end with mocked provider
    provider_cli = FakeLetterProvider(
        responses=[
            json.dumps(
                {
                    "letter_type": "leave",
                    "recipient_title": "Manager",
                    "reason": "medical checkup",
                    "raw_dates": "12 December",
                }
            ),
            json.dumps(
                {
                    "subject": "Leave Application for 12 December 2026",
                    "paragraphs": ["I respectfully request leave on 12 December 2026 for a medical checkup."],
                }
            ),
        ]
    )
    monkeypatch.setattr("spark_cli.providers.factory.get_provider", lambda cfg: provider_cli)

    res = cli_runner.invoke(
        app,
        ["letter-draft", "leave letter to Manager on 12 December for medical checkup", "--yes"],
    )
    assert res.exit_code == 0
    assert "Saved letter draft" in res.output
    saved_jsons = list((tmp_path / "outputs" / "letters").glob("*/letter_spec.json"))
    assert len(saved_jsons) >= 2
