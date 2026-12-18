"""Stage 19A tests: LLM timeout retry, no generic fallback on recipe error, deterministic form flags, quiz rule."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest
from rich.console import Console
import typer

from spark_cli.agent.loop import run_task as agent_run_task
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.main import run_task as cli_run_task
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.ollama import (
    OllamaProvider,
    OllamaTimeoutError,
    ollama_status_scope,
    reset_warm_cache,
)
from spark_cli.recipes.forms.google_form import GoogleFormRecipe
from spark_cli.recipes.registry import extract_recipe_inputs, parse_google_form_command_flags
from spark_cli.recipes.runner import try_route_and_run_recipe
from spark_cli.ui.session import InteractiveSession


class _FlakyTimeoutProvider(BaseProvider):
    """Times out N times then returns valid strict-JSON FormSpec questions."""

    def __init__(self, fail_times: int = 1) -> None:
        self.fail_times = fail_times
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake-timeout"

    @property
    def supports_vision(self) -> bool:
        return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]

    def chat(self, messages: list[dict[str, Any]], json_schema: Optional[dict[str, Any]] = None) -> str:
        return self.chat_json(messages, json_schema or {})

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise OllamaTimeoutError("Unexpected error communicating with Ollama: timed out")
        return json.dumps(
            {
                "title": "Networking Basics Quiz",
                "description": "Practice form",
                "questions": [
                    {
                        "type": "multiple_choice",
                        "text": f"Sample question {i}?",
                        "options": ["Option A", "Option B", "Option C", "Option D"],
                        "required": True,
                        "correct_answers": ["Option A"],
                        "points": 1,
                    }
                    for i in range(1, 6)
                ],
            }
        )


def test_ollama_provider_timeout_retry_and_scaled_cold_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First call after idle scales >=120s, emits 'model is loading...' and retries once on timeout."""
    reset_warm_cache()
    seen_timeouts: list[float] = []
    status_msgs: list[str] = []
    call_no = 0

    class _FakeClient:
        def __init__(self, *, timeout_s: float) -> None:
            self.timeout_s = timeout_s

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def post(self, path: str, json: Any = None) -> Any:  # type: ignore[override]
            nonlocal call_no
            seen_timeouts.append(self.timeout_s)
            call_no += 1
            if call_no == 1:
                raise httpx.ReadTimeout("timed out")
            m = MagicMock()
            m.status_code = 200
            m.raise_for_status = lambda: None
            m.json = lambda: {"message": {"content": '{"ok": true}'}}
            return m

    prov = OllamaProvider(model="qwen2.5:3b-instruct", timeout=60.0)
    monkeypatch.setattr(prov, "_is_model_warm", lambda: False)
    monkeypatch.setattr(prov, "_get_client", lambda ts=None: _FakeClient(timeout_s=float(ts or 0)))

    with ollama_status_scope(status_msgs.append):
        out = prov.chat([{"role": "user", "content": "hi"}], json_schema={"type": "object"})

    assert out == '{"ok": true}'
    assert len(seen_timeouts) == 2
    assert seen_timeouts[0] >= 180.0  # cold + schema scaled cleanly past 120s
    assert seen_timeouts[1] >= 180.0
    assert status_msgs == ["model is loading..."]


def test_form_timeout_first_retry_succeeds_and_always_timeout_never_hits_generic_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timeout on 1st generation call retries & succeeds; persistent timeout prints friendly panel and NEVER runs generic agent."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    recipe = GoogleFormRecipe()
    # 1. Fails once -> automatic retry in generate_form_spec succeeds
    prov_retry = _FlakyTimeoutProvider(fail_times=1)
    spec = asyncio.run(
        recipe.generate(
            {"topic": "Networking Basics Quiz", "questions": 5, "type": "mcq", "quiz": False, "yes": True},
            prov_retry,
        )
    )
    assert prov_retry.calls == 2
    assert len(spec["form_spec"]["questions"]) == 5

    # 2. Persistent timeout in try_route_and_run_recipe -> friendly panel + preserved inputs + NO generic loop
    prov_dead = _FlakyTimeoutProvider(fail_times=99)
    buf = StringIO()
    con = Console(file=buf, width=110, no_color=True)

    with patch("spark_cli.agent.loop.run_task", side_effect=AssertionError("Generic agent loop MUST NOT run!")):
        res = asyncio.run(
            try_route_and_run_recipe(
                task='spark form build "Networking Basics Quiz" --questions 5 --yes',
                url=None,
                provider=prov_dead,
                config=SparkConfig(headless=True),
                console=con,
                yes=True,
                headless=True,
                no_dashboard=True,
            )
        )

    assert res is not None
    assert res.success is False
    assert res.outputs.get("model_timeout") is True
    assert res.outputs["preserved_inputs"]["topic"] == "Networking Basics Quiz"
    assert res.outputs["preserved_inputs"]["questions"] == 5
    out_txt = buf.getvalue()
    assert "The local model did not answer in time" in out_txt
    assert "ollama ps" in out_txt
    assert "Networking Basics Quiz" in out_txt

    # 3. CLI run_task wrapper never falls back to generic agent loop when matched recipe fails
    monkeypatch.setattr("spark_cli.providers.factory.get_provider", lambda _cfg=None: prov_dead)
    with patch("spark_cli.agent.run_task", side_effect=AssertionError("Generic loop MUST NOT run on recipe failure!")):
        with pytest.raises((SystemExit, typer.Exit)):
            cli_run_task(
                target_or_task="spark",
                extra_args=["form", "build", "Networking Basics Quiz", "--questions", "5", "--yes"],
                headless=True,
                dry_run=False,
                no_recipe=False,
                yes=True,
                no_dashboard=True,
            )


def test_deterministic_form_parser_quiz_rule_and_interactive_spark_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests parser flags, strict quiz rule (word 'Quiz' in title != quiz=True), and `spark form build ...` in InteractiveSession."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    # Deterministic flag parser
    p1 = parse_google_form_command_flags('spark form build "Networking Basics Quiz" --questions 5 --yes')
    assert p1 is not None
    assert p1["topic"] == "Networking Basics Quiz"
    assert p1["questions"] == 5
    assert p1["type"] == "mcq"
    assert p1["quiz"] is False  # NOT inferred from 'Quiz' in quoted title
    assert p1["yes"] is True

    p2 = parse_google_form_command_flags('form "Python Check" -n 3 -t short_answer --quiz --email')
    assert p2 is not None
    assert p2["topic"] == "Python Check"
    assert p2["questions"] == 3
    assert p2["type"] == "short_answer"
    assert p2["quiz"] is True
    assert p2["email"] is True

    # Natural-language quiz rule: title containing "Quiz" without quiz intent keeps quiz=False; explicit quiz/answers turns quiz=True
    prov_stub = _FlakyTimeoutProvider(fail_times=99)  # extract_recipe_inputs must still succeed gracefully!
    ext_title_quiz = asyncio.run(
        extract_recipe_inputs(
            GoogleFormRecipe(),
            'create a google form with 5 MCQs on Python basics, title "Python Basics Quiz"',
            None,
            prov_stub,
        )
    )
    assert ext_title_quiz["quiz"] is False
    assert ext_title_quiz["questions"] == 5

    ext_explicit_quiz = asyncio.run(
        extract_recipe_inputs(
            GoogleFormRecipe(),
            "create a quiz form with 3 questions on Big Data with correct answers and collect email",
            None,
            prov_stub,
        )
    )
    assert ext_explicit_quiz["quiz"] is True
    assert ext_explicit_quiz["email"] is True
    assert ext_explicit_quiz["questions"] == 3

    # InteractiveSession strips leading "spark" cleanly and invokes form recipe directly (never generic loop)
    seen_calls: list[dict[str, Any]] = []

    async def _fake_try_route(**kwargs: Any) -> Any:
        seen_calls.append(kwargs)
        from spark_cli.recipes.base import RecipeResult

        return RecipeResult(success=True, recipe_name="google-form", message="ok")

    monkeypatch.setattr("spark_cli.recipes.runner.try_route_and_run_recipe", _fake_try_route)
    monkeypatch.setattr("spark_cli.providers.factory.get_provider", lambda _c=None: _FlakyTimeoutProvider(fail_times=0))

    sess = InteractiveSession(console=Console(file=StringIO(), no_color=True), config=SparkConfig(headless=True))
    with patch("spark_cli.agent.loop.run_task", side_effect=AssertionError("Must not call generic agent!")):
        keep = sess.handle_line('spark form build "Networking Basics Quiz" --questions 5 --yes')
    assert keep is True
    assert len(seen_calls) == 1
    assert seen_calls[0]["task"] == 'form build "Networking Basics Quiz" --questions 5 --yes'
    assert seen_calls[0]["yes"] is True


def test_generic_task_without_url_asks_clean_single_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free-text generic task lacking a URL asks a clear single URL question once and stops cleanly on empty reply."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    prompts: list[str] = []
    monkeypatch.setattr("builtins.input", lambda p="": (prompts.append(p), "")[1])

    class _NoUrlPlanProvider(_FlakyTimeoutProvider):
        def chat_json(self, messages: list[dict[str, Any]], schema: dict[str, Any], temperature: float = 0.1) -> str:
            return json.dumps({"subgoals": ["Open page"], "start_url": None})

    res = asyncio.run(
        agent_run_task(
            task="inspect the mysterious widget on screen",
            url=None,
            provider=_NoUrlPlanProvider(fail_times=0),
            config=SparkConfig(headless=True),
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            no_dashboard=True,
            skip_url_prompt=False,
        )
    )
    assert res.success is False
    assert len(prompts) == 1
    assert "What URL should Spark open?" in prompts[0]
