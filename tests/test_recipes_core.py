"""Tests for Stage 7A: Recipe Engine Core and page-summarizer."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.agent.actions import ClickAction
from spark_cli.agent.runlog import RunLogger
from spark_cli.agent.snapshot import Snapshot, SnapshotElement
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home, get_outputs_dir, load_config
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes import (
    PageSummarizerRecipe,
    Step,
    discover_user_recipes,
    execute_recipe_steps,
    get_recipe_by_name,
    list_all_recipes,
    load_progress,
    load_yaml_recipe,
    match_recipe,
    run_recipe,
    run_step,
    validate_yaml_recipe_file,
)
from spark_cli.safety import Risk, RiskLevel, classify, evaluate_policy
from spark_cli.safety.policy import DomainPolicy

runner = CliRunner()


class FakeRecipeProvider(BaseProvider):
    """Deterministic fake provider supporting agent actions, YAML content, and summaries."""

    def __init__(
        self,
        *,
        summary_bullets: Optional[list[str]] = None,
        takeaway: str = "Spark CLI summarizes web pages reliably offline.",
        generated_payload: Optional[dict[str, Any]] = None,
        agent_actions: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self._summary_bullets = summary_bullets or [
            "Point 1: Local test page renders heading cleanly.",
            "Point 2: Interactive button updates status text on click.",
            "Point 3: Form text input accepts user entries.",
            "Point 4: Dropdown color selector provides options.",
            "Point 5: Download and popup links work deterministically.",
        ]
        self._takeaway = takeaway
        self._generated_payload = generated_payload or {"note": "Hello YAML World"}
        self._agent_actions = list(agent_actions or [])
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-recipe-provider"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return self.chat_json(messages, json_schema or {}, temperature=0.1)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}

        # Summary JSON schema
        if "bullets" in props and "takeaway" in props:
            return json.dumps({"bullets": self._summary_bullets, "takeaway": self._takeaway})

        # Input extraction schema (contains url for page-summarizer)
        if "url" in props and "action" not in props:
            text_blob = "\n".join(str(m.get("content", "")) for m in messages)
            url_val = "https://example.com"
            for tok in text_blob.split():
                if tok.startswith(("http://", "https://")):
                    url_val = tok.rstrip(".,)")
                    break
            return json.dumps({"url": url_val})

        # Stage 5 Planner schema
        if "subgoals" in props:
            return json.dumps({"subgoals": ["Complete target element interaction", "Finish step"]})

        # Stage 5 Verifier schema
        if "done" in props:
            return json.dumps({"done": True})

        # Stage 5 Action schema (uses oneOf + discriminator on 'action')
        if (
            "action" in props
            or "oneOf" in (schema or {})
            or (isinstance(schema, dict) and schema.get("discriminator", {}).get("propertyName") == "action")
        ):
            if self._agent_actions:
                return json.dumps(self._agent_actions.pop(0))
            return json.dumps({"action": "finish", "success": True, "result": "Fallback completed"})

        return json.dumps(self._generated_payload)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vec = [0.0] * 8
            if "summar" in low or "tldr" in low or "bullet" in low:
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            out.append(vec)
        return out


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    """Start local HTTP test server for Stage 7A recipe tests."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_step_retry_exact_count_and_fallback_to_agent_loop(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Step retries exactly twice (3 tries total) then runs Stage 5 fallback with max_steps=6."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    attempts_seen = 0

    async def always_fail(session: BrowserSession, state: dict[str, Any]) -> None:
        nonlocal attempts_seen
        attempts_seen += 1
        raise RuntimeError(f"boom attempt {attempts_seen}")

    step = Step(
        name="Click Submit With Fallback",
        action_fn=always_fail,
        max_retries=2,
        fallback_goal="Click the 'Click Me' button and finish",
    )
    provider = FakeRecipeProvider(
        agent_actions=[
            {"action": "click", "id": 1},
            {"action": "finish", "success": True, "result": "Clicked via fallback"},
        ]
    )

    observed_max_steps: list[int] = []

    async def _run() -> Any:
        from spark_cli.agent import loop as agent_loop_mod

        orig_run_task = agent_loop_mod.run_task

        async def _spy_run_task(*args: Any, **kwargs: Any) -> Any:
            observed_max_steps.append(int(kwargs.get("max_steps", -1)))
            return await orig_run_task(*args, **kwargs)

        with patch("spark_cli.agent.loop.run_task", side_effect=_spy_run_task):
            async with BrowserSession(headless=True, config=cfg) as session:
                await session.goto(f"{test_server.base_url}/")
                return await run_step(
                    step,
                    session,
                    {},
                    provider=provider,
                    config=cfg,
                    yolo=True,
                )

    result = asyncio.run(_run())
    assert attempts_seen == 3  # 1 initial + 2 retries
    assert result.attempts == 3
    assert result.used_fallback is True
    assert result.ok is True
    assert observed_max_steps == [6]


def test_progress_json_written_after_each_step(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify progress.json is saved to the run folder incrementally after each step."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    logger = RunLogger(
        task="test_progress",
        url=f"{test_server.base_url}/",
        provider_name="fake",
        model_name="fake",
    )
    mid_run_statuses: list[str] = []

    async def step_one(session: BrowserSession, state: dict[str, Any]) -> str:
        await session.goto(f"{test_server.base_url}/")
        state["s1"] = True
        return "step1-done"

    async def step_two(session: BrowserSession, state: dict[str, Any]) -> str:
        # Read progress.json *before* step 2 completes to prove incremental persistence
        prog = load_progress(logger.run_dir)
        assert prog is not None
        mid_run_statuses.append(prog.steps[0].status)
        mid_run_statuses.append(prog.steps[1].status)
        return "step2-done"

    steps = [
        Step(name="Step One", action_fn=step_one),
        Step(name="Step Two", action_fn=step_two),
    ]

    async def _run() -> tuple[bool, Any]:
        async with BrowserSession(headless=True, config=cfg) as session:
            ok, prog, _, _ = await execute_recipe_steps(
                "progress-test",
                steps,
                {"url": f"{test_server.base_url}/"},
                session,
                config=cfg,
                logger=logger,
                yolo=True,
            )
            return ok, prog

    ok, final_prog = asyncio.run(_run())
    assert ok is True
    assert mid_run_statuses == ["done", "running"]

    disk_prog = load_progress(logger.run_dir)
    assert disk_prog is not None
    assert disk_prog.status == "completed"
    assert [s.status for s in disk_prog.steps] == ["done", "done"]
    assert (logger.run_dir / "progress.json").exists()
    assert final_prog.recipe_name == "progress-test"


def test_yaml_recipe_validation_errors_and_execution(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Pydantic YAML validation errors and YAML recipe execution against LocalTestServer."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    recipes_dir = tmp_path / ".spark" / "recipes"
    recipes_dir.mkdir(parents=True, exist_ok=True)

    # 1. Invalid YAML cases raise clear ValueError
    bad_action_yaml = recipes_dir / "bad_action.yaml"
    bad_action_yaml.write_text(
        "name: bad\ndescription: bad\nsteps:\n  - name: s1\n    action: explode\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid recipe schema"):
        validate_yaml_recipe_file(bad_action_yaml)

    missing_steps_yaml = recipes_dir / "missing_steps.yaml"
    missing_steps_yaml.write_text(
        "name: nosteps\ndescription: missing steps\nsteps: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid recipe schema"):
        validate_yaml_recipe_file(missing_steps_yaml)

    # 2. Valid YAML recipe executes deterministically on LocalTestServer
    bad_action_yaml.unlink()
    missing_steps_yaml.unlink()

    good_yaml = recipes_dir / "local_harness_yaml.yaml"
    good_yaml.write_text(
        f"""
name: local-harness-yaml
description: Fill text input, click Click Me, and extract status.
keywords:
  - local harness
  - yaml test
inputs:
  - name: url
    type: str
    default: "{test_server.base_url}/"
    required: true
  - name: entry
    type: str
    default: "Spark YAML Entry"
content_prompt: "Return JSON with a short note field."
steps:
  - name: Open local page
    action: goto
    url: "{{url}}"
    expect_text: "Spark Local Test Harness"
  - name: Type text into input
    action: type
    locator:
      placeholder: "Enter text here"
    value: "{{entry}}"
  - name: Click button
    action: click
    locator:
      role: button
      name: "Click Me"
    expect_text: "Clicked!"
  - name: Extract page text
    action: extract
    what: text
""",
        encoding="utf-8",
    )

    discovered = discover_user_recipes()
    assert len(discovered) == 1
    assert discovered[0].name == "local-harness-yaml"
    assert discovered[0].source == "user"

    loaded = load_yaml_recipe(good_yaml)
    provider = FakeRecipeProvider()
    res = asyncio.run(
        run_recipe(
            loaded,
            {"url": f"{test_server.base_url}/", "entry": "Spark YAML Entry"},
            provider=provider,
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=True,
        )
    )
    assert res.success is True
    assert res.steps_run == 4
    assert "Clicked!" in str(res.outputs.get("state", {}).get("last_extracted", ""))
    assert (Path(res.run_dir) / "progress.json").exists()


def test_recipe_routing_and_no_recipe_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify matching queries route to page-summarizer, unmatched return None, and --no-recipe bypasses."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    provider = FakeRecipeProvider()

    matched, score = match_recipe(
        "summarize this page https://example.com",
        config=cfg,
        provider=provider,
    )
    assert matched is not None
    assert matched.name == "page-summarizer"
    assert score >= cfg.recipe_match_threshold

    unmatched, low_score = match_recipe(
        "what's the weather in Seattle",
        config=cfg,
        provider=provider,
    )
    assert unmatched is None
    assert low_score < cfg.recipe_match_threshold

    # --no-recipe skips recipe routing completely and goes to agent_run_task
    from spark_cli.agent.loop import RunResult

    fake_agent_res = RunResult(
        success=True,
        result_text="Ran generic agent loop",
        steps=1,
        final_url="https://example.com",
        files=[],
        run_id="mock_run",
    )
    with patch("spark_cli.main.agent_run_task", return_value=fake_agent_res) as mock_agent:
        with patch("spark_cli.recipes.runner.try_route_and_run_recipe") as mock_route:
            cli_res = runner.invoke(
                app,
                ["summarize this page https://example.com", "--no-recipe", "--no-dashboard"],
            )
    assert cli_res.exit_code == 0
    mock_route.assert_not_called()
    mock_agent.assert_called_once()


def test_recipe_safety_blocks_sharing_and_trusted_caution_asks_once() -> None:
    """Verify sharing permissions/collaborators/invites are BLOCKED in recipes and CAUTION asks once."""
    snap = Snapshot(
        title="Form Editor",
        url="https://docs.google.com/forms/d/123/edit",
        elements=[
            SnapshotElement(
                id=1,
                tag="button",
                role="button",
                label="Change sharing permissions",
            ),
            SnapshotElement(
                id=2,
                tag="button",
                role="button",
                label="Add collaborators and send invites",
            ),
            SnapshotElement(
                id=3,
                tag="button",
                role="button",
                label="Create Form",
            ),
        ],
    )

    r1 = classify(
        ClickAction(action="click", id=1),
        snap,
        task="build form",
        url="https://docs.google.com/forms/d/123/edit",
        in_recipe=True,
    )
    assert r1.level == RiskLevel.BLOCKED

    r2 = classify(
        ClickAction(action="click", id=2),
        snap,
        task="build form",
        url="https://docs.google.com/forms/d/123/edit",
        in_recipe=True,
    )
    assert r2.level == RiskLevel.BLOCKED

    # Trusted domain + CAUTION (create_edit) in recipe mode must ask once, then remember
    policy = DomainPolicy(trusted_domains=["docs.google.com"], denied_domains=[])
    caution_risk = Risk(level=RiskLevel.CAUTION, kind="create_edit", reason="Creating content")
    remembered: set[str] = set()

    d1 = evaluate_policy(
        caution_risk,
        "https://docs.google.com/forms/d/123/edit",
        policy,
        "normal",
        remembered_caution_kinds=remembered,
        in_recipe=True,
    )
    assert d1.decision == "ask"

    remembered.add("create_edit")
    d2 = evaluate_policy(
        caution_risk,
        "https://docs.google.com/forms/d/123/edit",
        policy,
        "normal",
        remembered_caution_kinds=remembered,
        in_recipe=True,
    )
    assert d2.decision == "allow"


def test_page_summarizer_end_to_end_and_cli_listings(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify page-summarizer produces 5-bullet markdown in ~/.spark/outputs/summaries/ + CLI listings."""
    monkeypatch.setenv("HOME", str(tmp_path))
    ensure_spark_home()
    cfg = load_config()
    provider = FakeRecipeProvider()
    recipe = PageSummarizerRecipe()

    target_url = f"{test_server.base_url}/"
    result = asyncio.run(
        run_recipe(
            recipe,
            {"url": target_url},
            provider=provider,
            config=cfg,
            headless=True,
            no_dashboard=True,
            yolo=False,
        )
    )

    assert result.success is True
    assert result.recipe_name == "page-summarizer"
    assert len(result.files) == 1
    out_file = Path(result.files[0])
    assert out_file.exists()
    assert out_file.parent == get_outputs_dir() / "summaries"

    md_text = out_file.read_text(encoding="utf-8")
    assert "## Key Points" in md_text
    assert md_text.count("\n- Point ") == 5
    assert "## Takeaway" in md_text

    # CLI listing commands (`spark recipes` and `spark outputs`)
    rec_cli = runner.invoke(app, ["recipes"])
    assert rec_cli.exit_code == 0
    assert "page-summarizer" in rec_cli.stdout

    out_cli = runner.invoke(app, ["outputs"])
    assert out_cli.exit_code == 0
    assert out_file.name in out_cli.stdout

    # Builtin lookup helpers
    assert get_recipe_by_name("page-summarizer") is not None
    assert any(r.name == "page-summarizer" for r in list_all_recipes())
