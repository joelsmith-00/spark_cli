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

    # 2. Missing locator in Start Blank form retries 2x (3 attempts) and NEVER invokes generic agent-loop fallback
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

    out_fail = asyncio.run(_run())
    assert out_fail["success"] is False
    assert blank_calls == 3
    # Stage 13B rule: agent-loop fallback MUST be disabled for Start Blank form (no junk draft forms)
    assert fallback_goals == []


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


def test_forms_overlays_side_panel_modal_tooltip_dismissed_and_element_uncovered(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dismiss_overlays clears modal + side panel + tooltip covering Form title and records created_items.json."""
    from spark_cli.cleanup import list_created_items

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = load_config()
    forms_server.reset_mock_form()

    spec = FormSpec(
        title="Spark Test - Overlay Regression",
        description="Overlay test",
        questions=[
            Question(type="short_answer", text="Favorite language?", required=True),
        ],
    )
    res = asyncio.run(
        run_recipe(
            GoogleFormRecipe(),
            {
                "topic": spec.title,
                "form_spec": spec,
                "forms_url": f"{forms_server.base_url}/forms/u/0/overlays?hl=en",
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
    assert "mock-overlay-form-123" in str(res.outputs.get("edit_url") or "")
    srv_state = forms_server._server._mock_form_state  # type: ignore[union-attr]
    assert srv_state["title"] == "Spark Test - Overlay Regression"

    recorded = list_created_items(test_only=True)
    assert any(it["title"] == "Spark Test - Overlay Regression" and it["type"] == "google-form" for it in recorded)


def test_forms_idempotent_crash_retry_reuses_same_form_id_and_cleanup_cli(
    forms_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crash at question 2 records form_id in progress.json; resume reuses same form and never creates a second form."""
    from typer.testing import CliRunner
    from spark_cli.main import app
    from spark_cli.recipes.forms import resume_google_form_run
    from spark_cli.recipes.progress import load_progress

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = load_config()
    forms_server.reset_mock_form()

    spec = FormSpec(
        title="Spark Test - Idempotent Form",
        description="No junk drafts",
        questions=[
            Question(type="short_answer", text="Q1 First"),
            Question(type="short_answer", text="Q2 Crash Target"),
        ],
    )

    orig_find = __import__("spark_cli.recipes.forms.builder", fromlist=["_find_first_visible"])._find_first_visible
    q2_failed_once = False

    async def _crash_q2(root: Any, candidates: list[Any], timeout_ms: int = 3000) -> Any:
        nonlocal q2_failed_once
        # Fail only on Q2 "Add question" click after Q1 succeeded
        if not q2_failed_once:
            state_q = forms_server._server._mock_form_state.get("questions", [])  # type: ignore[union-attr]
            if len(state_q) >= 1 and any("Add question" in d for d, _ in candidates):
                raise SparkBrowserError("Simulated Q2 crash")
        return await orig_find(root, candidates, timeout_ms=timeout_ms)

    agent_goals: list[str] = []

    async def _fail_agent_spy(task: str, *args: Any, **kwargs: Any) -> Any:
        from spark_cli.agent.loop import RunResult

        agent_goals.append(task)
        return RunResult(success=False, result_text="Stopped fallback", steps=1)

    with (
        patch("spark_cli.recipes.forms.builder._find_first_visible", side_effect=_crash_q2),
        patch("spark_cli.agent.loop.run_task", side_effect=_fail_agent_spy),
    ):
        res1 = asyncio.run(
            run_recipe(
                GoogleFormRecipe(),
                {
                    "topic": spec.title,
                    "form_spec": spec,
                    "forms_url": f"{forms_server.base_url}/forms/u/0/?hl=en",
                    "yes": True,
                },
                provider=FakeBuilderProvider(),
                config=cfg,
                headless=True,
                no_dashboard=True,
                yolo=True,
            )
        )

    assert res1.success is False
    assert res1.run_id
    run_dir = Path(str(res1.run_dir))
    prog = load_progress(run_dir)
    assert prog is not None
    assert prog.outputs.get("form_id") == "mock-form-123"
    assert "mock-form-123" in str(prog.outputs.get("edit_url") or "")

    req_log = list(forms_server._server._request_paths)  # type: ignore[union-attr]
    home_visits_before = [p for p in req_log if "/forms/u/0" in p]
    assert len(home_visits_before) >= 1

    # Resume same run: Q2 succeeds now, Blank form home is NEVER visited again
    q2_failed_once = True
    forms_server._server._request_paths.clear()  # type: ignore[union-attr]
    res2 = asyncio.run(
        resume_google_form_run(
            res1.run_id,
            provider=FakeBuilderProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res2.success is True, res2.message
    req_log_after = list(forms_server._server._request_paths)  # type: ignore[union-attr]
    assert not any("/forms/u/0" in p for p in req_log_after), f"Unexpected blank-form home revisit: {req_log_after}"
    assert any("/forms/d/mock-form-123/edit" in p for p in req_log_after)

    # spark cleanup list prints title/type/time/run_id, hiding links unless --links is given
    cli_runner = CliRunner()
    out_plain = cli_runner.invoke(app, ["cleanup", "list"], env={"COLUMNS": "160", "NO_COLOR": "1"})
    assert out_plain.exit_code == 0
    assert "Spark Test - Idempotent Form" in out_plain.stdout
    assert "google-form" in out_plain.stdout
    assert res1.run_id in out_plain.stdout
    assert "http://" not in out_plain.stdout

    out_links = cli_runner.invoke(app, ["cleanup", "list", "--links"], env={"COLUMNS": "160", "NO_COLOR": "1"})
    assert out_links.exit_code == 0
    assert "mock-form-123" in out_links.stdout


def test_forms_smart_autodetect_linear_scale_override_recovered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When Forms auto-switches a card to Linear scale after typing 'How would you rate...', builder switches back to Multiple choice."""
    from spark_cli.recipes.forms.builder import _fill_choice_options, _fill_textbox, _set_question_type

    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    html_page = """<!doctype html><html><body>
      <div class="card">
        <textarea aria-label="Question"></textarea>
        <div role="listbox" aria-label="Question type" id="qtype">Multiple choice</div>
        <div id="opts"><input aria-label="option value" value="Option 1" /></div>
      </div>
      <div id="menu" style="display:none">
        <div role="option" onclick="setType('Multiple choice')">Multiple choice</div>
        <div role="option" onclick="setType('Linear scale')">Linear scale</div>
      </div>
      <script>
        const qt = document.getElementById('qtype');
        const opts = document.getElementById('opts');
        const menu = document.getElementById('menu');
        function setType(t) {
          qt.textContent = t;
          menu.style.display = 'none';
          if (t === 'Multiple choice') {
            opts.innerHTML = '<input aria-label="option value" value="Option 1" /><button type="button" aria-label="Add option" onclick="addOpt()">Add option</button>';
          } else {
            opts.innerHTML = '<span id="scale">1 to 5</span>';
          }
        }
        function addOpt() {
          const inp = document.createElement('input');
          inp.setAttribute('aria-label', 'option value');
          opts.insertBefore(inp, opts.querySelector('button'));
        }
        qt.onclick = () => { menu.style.display = 'block'; };
        document.querySelector('textarea').addEventListener('input', (e) => {
          if (e.target.value.toLowerCase().includes('how would you rate')) {
            setTimeout(() => setType('Linear scale'), 150);
          }
        });
      </script>
    </body></html>"""

    async def _run() -> list[str]:
        async with BrowserSession(headless=True) as sess:
            await sess.page.set_content(html_page)
            card = sess.page.locator(".card")
            q = Question(type="multiple_choice", text="How would you rate the event?", options=["Good", "Excellent"])
            await _fill_textbox(card.get_by_role("textbox", name="Question"), q.text)
            await asyncio.sleep(0.45)
            await _set_question_type(sess.page, card, q, {})
            await _fill_choice_options(card, q.options)
            inps = card.locator('input[aria-label="option value"]')
            return [await inps.nth(i).input_value() for i in range(await inps.count())]

    vals = asyncio.run(_run())
    assert vals == ["Good", "Excellent"]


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
