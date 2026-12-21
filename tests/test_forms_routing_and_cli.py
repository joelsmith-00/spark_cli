"""Tests for Stage 7F: Natural-language routing, `spark form` alias flags, `/form` slash command, and `outputs`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home, get_outputs_dir, load_config
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes import RecipeResult, get_recipe_by_name
from spark_cli.recipes.forms import FormSpec, Question
from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe
from spark_cli.ui.session import InteractiveSession, SLASH_COMMANDS

runner = CliRunner()


class FakeRoutingProvider(BaseProvider):
    """Fake provider for Stage 7F routing and input extraction tests."""

    @property
    def name(self) -> str:
        return "fake-routing-provider"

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
        temperature: float = 0.0,
    ) -> str:
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "questions" in props and "topic" in props:
            return json.dumps(
                {
                    "topic": "college event feedback",
                    "questions": 3,
                    "type": "short_answer",
                    "quiz": False,
                    "email": False,
                    "copy": False,
                }
            )
        return "{}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


def test_recipe_routing_table_and_unmatched_weather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify natural-language routing matches expected recipes and returns None for weather."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    provider = FakeRoutingProvider()

    cases = [
        ("create a google form with 10 MCQs on python", "google-form"),
        (
            "create a google form with 3 short answer questions about my college event feedback",
            "google-form",
        ),
        ("summarize this page https://example.com", "page-summarizer"),
        ("create an attendance form for CSE Year 2", "attendance-form"),
        ("make a quiz from pdf lecture.pdf", "quiz-from-pdf"),
        ("scrape table from https://example.com/courses", "data-scraper"),
    ]
    for query, expected_name in cases:
        matched, score = match_recipe(query, config=cfg, provider=provider)
        assert matched is not None, f"Expected match for {query!r}"
        assert matched.name == expected_name, f"Got {matched.name} for {query!r} (score={score})"

    unmatched, _ = match_recipe("what's the weather", config=cfg, provider=provider)
    assert unmatched is None


def test_extract_recipe_inputs_google_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify input extraction produces topic, questions count, and short_answer type."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    recipe = get_recipe_by_name("google-form")
    assert recipe is not None

    extracted = asyncio.run(
        extract_recipe_inputs(
            recipe,
            "create a google form with 3 short answer questions about my college event feedback",
            None,
            FakeRoutingProvider(),
        )
    )
    assert extracted["questions"] == 3
    assert extracted["type"] == "short_answer"
    assert "college event feedback" in str(extracted["topic"]).lower()


def test_spark_form_alias_flags_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `spark form` forwards --questions, --type, --quiz, --email, --yes, --copy cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    provider = FakeRoutingProvider()

    fake_spec = FormSpec(
        title="Alias Flag Form",
        quiz_mode=True,
        collect_email=True,
        questions=[
            Question(
                type="multiple_choice",
                text="Q1?",
                options=["A", "B"],
                correct_answers=["A"],
                points=1,
            )
        ],
    )
    captured_gen: dict[str, Any] = {}
    captured_run: dict[str, Any] = {}

    async def _fake_gen(**kwargs: Any) -> FormSpec:
        captured_gen.update(kwargs)
        return fake_spec

    async def _fake_run(recipe: Any, raw_inputs: dict[str, Any], **kwargs: Any) -> RecipeResult:
        captured_run["recipe"] = recipe.name
        captured_run["raw_inputs"] = raw_inputs
        return RecipeResult(
            success=True,
            recipe_name=recipe.name,
            message="ok",
            outputs={"share_url": "https://forms.gle/mock"},
        )

    with patch("spark_cli.providers.factory.get_provider", return_value=provider):
        with patch("spark_cli.recipes.forms.generator.generate_form_spec", side_effect=_fake_gen):
            with patch("spark_cli.recipes.runner.run_recipe", side_effect=_fake_run):
                res = runner.invoke(
                    app,
                    [
                        "form",
                        "Python quizzes",
                        "--questions",
                        "4",
                        "--type",
                        "mcq",
                        "--quiz",
                        "--email",
                        "--yes",
                        "--copy",
                    ],
                )

    assert res.exit_code == 0, res.stdout
    assert captured_gen["topic"] == "Python quizzes"
    assert captured_gen["num_questions"] == 4
    assert captured_gen["question_type"] == "mcq"
    assert captured_gen["quiz_mode"] is True
    assert captured_gen["collect_email"] is True
    assert captured_run["recipe"] == "google-form"
    assert captured_run["raw_inputs"]["copy"] is True
    assert captured_run["raw_inputs"]["quiz"] is True
    assert captured_run["raw_inputs"]["email"] is True


def test_slash_form_and_outputs_lists_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `/form` slash command parses flags and `spark outputs` lists saved form artifacts."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    assert "/form" in SLASH_COMMANDS
    assert "/recipes" in SLASH_COMMANDS
    assert "/outputs" in SLASH_COMMANDS

    captured_form: dict[str, Any] = {}

    def _spy_form_cmd(**kwargs: Any) -> None:
        captured_form.update(kwargs)

    session = InteractiveSession()
    with patch("spark_cli.main.form_cmd", side_effect=_spy_form_cmd):
        keep_going = session.handle_line(
            '/form "College Event Feedback" --questions 3 --type short_answer --quiz --email --yes --copy --no-dashboard'
        )
    assert keep_going is True
    assert captured_form["topic"] == "College Event Feedback"
    assert captured_form["questions"] == 3
    assert captured_form["qtype"] == "short_answer"
    assert captured_form["quiz"] is True
    assert captured_form["email"] is True
    assert captured_form["yes"] is True
    assert captured_form["copy"] is True
    assert captured_form["no_dashboard"] is True

    # Ensure `spark outputs` lists forms directory files too
    forms_dir = get_outputs_dir() / "forms"
    forms_dir.mkdir(parents=True, exist_ok=True)
    (forms_dir / "python_quiz_demo.json").write_text('{"title":"Demo"}', encoding="utf-8")

    out_res = runner.invoke(app, ["outputs"])
    assert out_res.exit_code == 0
    assert "forms/python_quiz_demo.json" in out_res.stdout


def test_google_form_nl_explicit_title_preserves_subject_and_typo_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`create a google form with 5 MCQs on Python basics, title Spark Test - Python` & feedback/typo forms extract cleanly."""
    from spark_cli.providers.base import BaseProvider
    from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe

    class _EmptyJsonProv(BaseProvider):
        name = "fake-empty"
        supports_vision = False
        def chat(self, messages, json_schema=None): return "{}"
        def chat_json(self, messages, schema, temperature=0.1): return "{}"
        def embed(self, text): return [0.1] * 4

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    prov = _EmptyJsonProv()
    p1 = "create a google form with 5 MCQs on Python basics, title Spark Test - Python"
    r1, _ = match_recipe(p1, provider=None)
    assert r1 is not None and r1.name == "google-form"
    in1 = asyncio.run(extract_recipe_inputs(r1, p1, None, prov))
    assert in1["questions"] == 5
    assert in1["type"] == "mcq"
    assert in1["quiz"] is False
    assert in1["form_title"] == "Spark Test - Python"
    assert "Python basics" in in1["topic"]

    p2 = "create a quiz form with 3 questions on Big Data with correct answers and collect email"
    in2 = asyncio.run(extract_recipe_inputs(r1, p2, None, prov))
    assert in2["questions"] == 3
    assert in2["quiz"] is True
    assert in2["email"] is True
    assert "Big Data" in in2["topic"]

    p3 = "creat a fedback form for my college event with 4 questions"
    r3, sc3 = match_recipe(p3, provider=None)
    assert r3 is not None and r3.name == "google-form" and sc3 >= 0.4
    in3 = asyncio.run(extract_recipe_inputs(r3, p3, None, prov))
    assert in3["questions"] == 4
    assert "with 4 questions" not in in3["topic"].lower()
