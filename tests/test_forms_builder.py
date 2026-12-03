"""Tests for Stage 7C: Google Forms Basic Browser Builder, Blocker Handoff, Fallback, and Safety."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest

from spark_cli.browser import BrowserSession, SparkBrowserError
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes import GoogleFormRecipe, run_recipe
from spark_cli.recipes.forms import (
    FormSpec,
    Question,
    assert_action_not_sharing,
    build_google_form,
)
from spark_cli.ui.dashboard import SparkDashboard


class FakeBuilderProvider(BaseProvider):
    """Fake provider supporting input schema, FormSpec batching, and Stage 5 fallback."""

    def __init__(self, spec_dict: Optional[dict[str, Any]] = None) -> None:
        self._spec_dict = spec_dict
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-builder-provider"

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
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "subgoals" in props:
            return json.dumps({"subgoals": ["Complete fallback step"]})
        if "done" in props:
            return json.dumps({"done": True})
        if "oneOf" in (schema or {}) or schema.get("discriminator", {}).get("propertyName") == "action":
            return json.dumps({"action": "finish", "success": True, "result": "Fallback done"})
        if self._spec_dict is not None:
            return json.dumps(self._spec_dict)
        return json.dumps({"title": "Python Basics", "description": "Intro", "questions": []})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 4 for _ in texts]


@pytest.fixture(scope="module")
def forms_server() -> LocalTestServer:
    """Start local HTTP test server hosting mock Google Forms routes."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_google_form_builder_all_steps_on_fake_pages(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GoogleFormRecipe executes every step end-to-end against mock Google Forms routes."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    forms_server.reset_mock_form()

    form_spec = FormSpec(
        title="Python Basics Survey",
        description="First year checkpoint",
        questions=[
            Question(
                type="multiple_choice",
                text="Which keyword defines a function in Python?",
                options=["def", "func", "function", "lambda"],
                required=True,
            ),
            Question(
                type="short_answer",
                text="What IDE do you use?",
                required=False,
            ),
            Question(
                type="dropdown",
                text="Select your experience level",
                options=["Beginner", "Intermediate", "Advanced"],
                required=True,
            ),
        ],
    )

    recipe = GoogleFormRecipe()
    step_labels = recipe.step_names({"form_spec": form_spec.model_dump()})
    assert "Add question 2/3" in step_labels

    copied_urls: list[str] = []

    def _fake_copy(val: str) -> bool:
        copied_urls.append(val)
        return True

    provider = FakeBuilderProvider()
    with patch("spark_cli.recipes.forms.google_form.copy_to_clipboard", side_effect=_fake_copy):
        res = asyncio.run(
            run_recipe(
                recipe,
                {
                    "topic": "Python Basics",
                    "form_spec": form_spec,
                    "forms_url": f"{forms_server.base_url}/forms/u/0/?hl=en",
                    "copy": True,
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
    assert res.outputs["title"] == "Python Basics Survey"
    assert res.outputs["questions"] == 3
    assert "/forms/d/mock-form-123/edit" in res.outputs["edit_url"]
    assert res.outputs["share_url"] == "https://forms.gle/mockShort123"
    assert copied_urls == ["https://forms.gle/mockShort123"]

    # Both run-folder result.json and ~/.spark/outputs/forms/*.json must exist
    assert res.run_dir is not None
    run_res_json = Path(res.run_dir) / "result.json"
    assert run_res_json.exists()
    out_forms = list((tmp_path / ".spark" / "outputs" / "forms").glob("*.json"))
    assert len(out_forms) >= 1

    # Server mock state captured all 3 questions with options and Required states
    srv_state = forms_server._server._mock_form_state  # type: ignore[union-attr]
    assert srv_state["title"] == "Python Basics Survey"
    assert len(srv_state["questions"]) == 3
    assert srv_state["questions"][0]["options"] == ["def", "func", "function", "lambda"]
    assert srv_state["questions"][0]["required"] is True
    assert srv_state["questions"][1]["required"] is False


def test_google_form_signed_out_triggers_wait_for_human(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify signed-out redirect runs detect_blocker + wait_for_human with exact prompt."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()

    spec = FormSpec(
        title="SignIn Check",
        questions=[Question(type="short_answer", text="Name?")],
    )
    reasons: list[str] = []

    async def _fake_wait(session: BrowserSession, reason: str, **kwargs: Any) -> None:
        reasons.append(reason)
        raise SparkBrowserError("Paused for login")

    async def _run() -> dict[str, Any]:
        with patch("spark_cli.recipes.forms.builder.wait_for_human", side_effect=_fake_wait):
            async with BrowserSession(headless=True, config=cfg) as session:
                return await build_google_form(
                    spec,
                    session,
                    forms_home_url=f"{forms_server.base_url}/forms/signin",
                    config=cfg,
                    yolo=True,
                )

    out = asyncio.run(_run())
    assert out["success"] is False
    assert reasons
    assert "spark login google" in reasons[0]


def test_builder_step_retry_and_agent_fallback_and_sharing_blocked(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sharing permission action is blocked and missing locator triggers 2 retries + fallback."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()

    # 1. Sharing permission rule strictly refuses sharing/collaborator actions
    with pytest.raises(SparkBrowserError, match="Blocked by recipe safety policy"):
        assert_action_not_sharing(
            "Change sharing permissions",
            url="https://docs.google.com/forms/d/123/edit",
        )
    with pytest.raises(SparkBrowserError, match="Blocked by recipe safety policy"):
        assert_action_not_sharing(
            "Add collaborators",
            url="https://docs.google.com/forms/d/123/edit",
        )

    # 2. Missing locator in Blank form step retries 2x (3 attempts) then falls back to Stage 5 loop
    spec = FormSpec(
        title="Fallback Form",
        questions=[Question(type="short_answer", text="Q1?")],
    )
    provider = FakeBuilderProvider()

    orig_find = __import__("spark_cli.recipes.forms.builder", fromlist=["_find_first_visible"])._find_first_visible
    blank_calls = 0

    async def _flaky_find(root: Any, candidates: list[Any], timeout_ms: int = 3000) -> Any:
        nonlocal blank_calls
        if any("Blank form" in desc for desc, _ in candidates):
            blank_calls += 1
            raise SparkBrowserError("Simulated missing Blank form locator")
        return await orig_find(root, candidates, timeout_ms=timeout_ms)

    fallback_goals: list[str] = []

    async def _spy_agent(task: str, *args: Any, **kwargs: Any) -> Any:
        from spark_cli.agent.loop import RunResult

        fallback_goals.append(task)
        sess = kwargs.get("session")
        if sess is not None:
            await sess.goto(f"{forms_server.base_url}/forms/d/mock-form-123/edit")
        return RunResult(
            success=True,
            result_text="Recovered via fallback",
            steps=1,
            final_url=f"{forms_server.base_url}/forms/d/mock-form-123/edit",
        )

    async def _run() -> dict[str, Any]:
        with patch("spark_cli.recipes.forms.builder._find_first_visible", side_effect=_flaky_find):
            with patch("spark_cli.agent.loop.run_task", side_effect=_spy_agent):
                async with BrowserSession(headless=True, config=cfg) as session:
                    return await build_google_form(
                        spec,
                        session,
                        forms_home_url=f"{forms_server.base_url}/forms/u/0/?hl=en",
                        provider=provider,
                        config=cfg,
                        yolo=True,
                    )

    # First Blank-form step will fail 3x -> fallback -> subsequent steps depend on URL; confirm retry+fallback happened!
    _ = asyncio.run(_run())
    assert blank_calls == 3
    assert any("Blank form" in g for g in fallback_goals)


def test_dashboard_shows_question_progress_format(tmp_path: Path) -> None:
    """Verify SparkDashboard notice renders 'question 4/10' style progress cleanly."""
    dash = SparkDashboard(
        task="Recipe google-form",
        max_steps=14,
        model="fake",
        no_dashboard=True,
    )
    dash.set_notice("question 4/10")
    rendered = dash._build_plan_panel()
    assert "question 4/10" in str(rendered.renderable)


def test_modern_real_google_forms_aria_and_publish_regression(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test reproducing real 2026 Google Forms DOM: option Blank form, Gemini modal, aria-labelledby, checkbox Required, Publish."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    forms_server.reset_mock_form()

    spec = FormSpec(
        title="Spark Test - Modern UI Regression",
        description="Modern Google Forms structure",
        questions=[
            Question(
                type="multiple_choice",
                text="Q1 Modern aria-labelledby",
                options=["Choice A", "Choice B", "Choice C"],
                required=True,
            ),
            Question(
                type="multiple_choice",
                text="Q2 Modern Required checkbox",
                options=["Yes", "No"],
                required=False,
            ),
        ],
    )

    res = asyncio.run(
        run_recipe(
            GoogleFormRecipe(),
            {
                "topic": spec.title,
                "form_spec": spec,
                "forms_url": f"{forms_server.base_url}/forms/u/0/modern?hl=en",
                "yes": True,
            },
            provider=FakeBuilderProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res.success is True, res.message
    assert (res.outputs.get("verification") or {}).get("ok") is True
    assert res.outputs["share_url"].endswith("/forms/d/e/mock-view-123/viewform")

    srv_state = forms_server._server._mock_form_state  # type: ignore[union-attr]
    assert srv_state["title"] == "Spark Test - Modern UI Regression"
    assert len(srv_state["questions"]) == 2
    assert srv_state["questions"][0]["options"] == ["Choice A", "Choice B", "Choice C"]
    assert srv_state["questions"][0]["required"] is True
    assert srv_state["questions"][1]["required"] is False


def test_modern_real_google_forms_quiz_email_and_detached_ak_regression(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test reproducing real Quiz checkbox, View responses settings listbox, detached Answer key panel, points, and feedback modal."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    forms_server.reset_mock_form()

    spec = FormSpec(
        title="Spark Test - Modern Quiz Email Regression",
        description="Quiz and email regression",
        quiz_mode=True,
        collect_email=True,
        questions=[
            Question(
                type="multiple_choice",
                text="Q1 Quiz Detached AK",
                options=["Choice A", "Choice B", "Choice C"],
                required=True,
                correct_answers=["Choice B"],
                points=2,
                explanation="Because B is right.",
            ),
            Question(
                type="multiple_choice",
                text="Q2 Quiz Points",
                options=["True", "False"],
                required=True,
                correct_answers=["True"],
                points=1,
            ),
        ],
    )

    res = asyncio.run(
        run_recipe(
            GoogleFormRecipe(),
            {
                "topic": spec.title,
                "form_spec": spec,
                "forms_url": f"{forms_server.base_url}/forms/u/0/modern?hl=en",
                "yes": True,
            },
            provider=FakeBuilderProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res.success is True, res.message
    verif = res.outputs.get("verification") or {}
    assert verif.get("ok") is True, verif
    assert verif.get("actual_count") == 2

    srv_state = forms_server._server._mock_form_state  # type: ignore[union-attr]
    assert srv_state["quiz_mode"] is True
    assert srv_state["collect_email"] is True
    assert srv_state["questions"][0]["points"] == 2
    assert srv_state["questions"][0]["correct_answers"] == ["Choice B"]
    assert srv_state["questions"][0]["explanation"] == "Because B is right."
    assert srv_state["questions"][1]["points"] == 1
    assert srv_state["questions"][1]["correct_answers"] == ["True"]


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("SPARK_LIVE_TEST") != "1",
    reason="Set SPARK_LIVE_TEST=1 to run live Google Forms builder check.",
)
def test_live_google_forms_creation(tmp_path: Path) -> None:
    """Optional real Google Forms creation smoke test (requires signed-in Chrome profile)."""
    cfg = load_config()
    recipe = GoogleFormRecipe()
    res = asyncio.run(
        run_recipe(
            recipe,
            {
                "topic": "Python basics for first year students",
                "questions": 5,
                "type": "mcq",
                "yes": True,
            },
            config=cfg,
            headless=False,
            no_dashboard=True,
        )
    )
    assert res.success is True
    assert "docs.google.com/forms/" in str(res.outputs.get("edit_url", ""))
