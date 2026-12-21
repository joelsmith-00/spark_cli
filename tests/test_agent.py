"""Tests for Stage 5 Agent Loop, Planner, Prompts, Guardrails, Safety Gate, and Run Logs."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
import os
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.loop import RunResult, run_task
from spark_cli.agent.prompts import SYSTEM_PROMPT, build_step_prompt
from spark_cli.agent.runlog import list_runs, load_run
from spark_cli.agent.safety import needs_confirmation
from spark_cli.agent.actions import ClickAction, UploadFileAction
from spark_cli.agent.snapshot import Snapshot, SnapshotElement, estimate_tokens
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider

runner = CliRunner()


class ScriptedProvider(BaseProvider):
    """Fake deterministic LLM provider returning scripted JSON responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "scripted"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        self.calls.append({"messages": messages, "schema": json_schema, "temperature": 0.1})
        if not self._responses:
            return json.dumps({"action": "finish", "success": True, "result": "Auto finished"})
        return self._responses.pop(0)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
        if not self._responses:
            return json.dumps({"action": "finish", "success": True, "result": "Auto finished"})
        return self._responses.pop(0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    """Start local HTTP test server for agent loop tests."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_prompt_budgets_under_limits() -> None:
    """Verify SYSTEM_PROMPT < 400 tokens and build_step_prompt < 2500 tokens."""
    assert estimate_tokens(SYSTEM_PROMPT) < 400

    from spark_cli.agent.planner import Plan

    huge_text = "word " * 3000
    snap = Snapshot(
        title="Big Page",
        url="https://example.com",
        elements=[
            SnapshotElement(id=i, tag="button", role="button", label=f"Button {i}")
            for i in range(1, 61)
        ],
        visible_text=huge_text,
    )
    plan = Plan(subgoals=["Step 1", "Step 2", "Step 3"])
    prompt = build_step_prompt(
        task="Fill out the form",
        plan=plan,
        snapshot=snap,
        recent_actions=[f"{i}. click [{i}] -> ok" for i in range(1, 6)],
        warning="Be careful",
        hints=["Hint 1", "Hint 2", "Hint 3"],
        done_so_far=["Fields filled: Full Name=\"Joel\""],
        no_effect_warning="Those actions had no effect. Choose a DIFFERENT action.",
    )
    assert estimate_tokens(prompt) < 2500
    assert prompt.index("CURRENT SUB-GOAL:") < prompt.index("PAGE:")
    assert prompt.index("DONE SO FAR:") < prompt.index("PAGE:")
    assert "Those actions had no effect. Choose a DIFFERENT action." in prompt


def test_agent_full_form_run_and_logs(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test full successful form fill, finish guard, run logs, and secret redaction."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    # Inspect /form element layout dynamically in first call or use known IDs from /form:
    # Let's drive a provider that picks IDs from the snapshot prompt dynamically!
    class DynamicFormProvider(ScriptedProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.step = 0

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
        ) -> str:
            self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
            user_msg = messages[-1]["content"]
            # Planner call
            if "Break the browser task" in messages[0]["content"]:
                return json.dumps({"subgoals": ["Enter name", "Agree terms", "Submit form", "Finish"]})
            # Finish verification call
            if "Verify if the browser task" in messages[0]["content"]:
                return json.dumps({"done": True, "reason": "Form submitted successfully."})

            # Parse IDs from ELEMENTS section
            def _find_id(needle: str) -> int:
                for line in user_msg.splitlines():
                    if needle in line and line.startswith("["):
                        return int(line.split("]", 1)[0][1:])
                return 1

            self.step += 1
            if self.step == 1:
                return json.dumps({
                    "action": "type",
                    "id": _find_id('"Full Name"'),
                    "text": "Joel",
                    "thought": "Enter full name Joel",
                    "done_subgoal": 1,
                })
            if self.step == 2:
                return json.dumps({
                    "action": "click",
                    "id": _find_id('"Subscribe to newsletter"'),
                    "done_subgoal": 2,
                })
            if self.step == 3:
                return json.dumps({
                    "action": "click",
                    "id": _find_id('"Submit Form"'),
                    "done_subgoal": 3,
                })
            return json.dumps({
                "action": "finish",
                "success": True,
                "result": "Form filled and submitted!",
                "done_subgoal": 4,
            })

    cfg = SparkConfig(headless=True, safe_mode=True)
    prov = DynamicFormProvider()
    console = Console(file=StringIO(), no_color=True)

    async def _run() -> RunResult:
        return await run_task(
            task="Fill form with name Joel and submit",
            url=f"{test_server.base_url}/form",
            provider=prov,
            config=cfg,
            ui=console,
            headless=True,
            yolo=True,
            fastpath=False,
        )

    res = asyncio.run(_run())
    assert res.success is True
    assert 3 <= res.steps <= 4
    assert "submitted" in res.result_text.lower()

    # Verify run logs written
    runs = list_runs()
    assert len(runs) == 1
    run_data = load_run(res.run_id)
    assert len(run_data["steps"]) == res.steps
    assert run_data["result"]["success"] is True
    assert (Path(res.run_dir) / "step_001.jpg").exists()
    assert (spark_dir / "dataset" / "steps.jsonl").exists()


def test_agent_invalid_id_correction_counts_as_one_step(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify invalid-id triggers re-prompt with valid IDs and counts as one step."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    prov = ScriptedProvider([
        # Invalid ID 999 -> should trigger re-prompt inside step 1 (short task skips planning)
        json.dumps({"action": "click", "id": 999}),
        # Corrected valid ID 1
        json.dumps({"action": "click", "id": 1}),
        json.dumps({"action": "finish", "success": True, "result": "Clicked"}),
        json.dumps({"done": True, "reason": "Done"}),
    ])
    cfg = SparkConfig(headless=True)
    console = Console(file=StringIO(), no_color=True)

    res = asyncio.run(
        run_task(
            task="Click the button",
            url=test_server.base_url,
            provider=prov,
            config=cfg,
            ui=console,
            headless=True,
            yolo=True,
        )
    )
    assert res.success is True
    assert res.steps == 2
    # Check that the re-prompt contained the invalid ID error message
    reprompt_msg = prov.calls[1]["messages"][-1]["content"]
    assert "999" in reprompt_msg and "does not exist" in reprompt_msg


def test_agent_repeat_detection_and_stuck_escalation(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify repeat detector injects hint + raises temp, and escalates to ask_user after 3 hints."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    # Repeat scroll up at top (unchanged page & identical action) 5 times -> triggers hints & stuck escalation
    responses = []
    for _ in range(5):
        responses.append(json.dumps({"action": "scroll", "direction": "up", "amount": 100}))
    responses.append(json.dumps({"action": "finish", "success": True, "result": "Unstuck"}))
    responses.append(json.dumps({"done": True, "reason": "Finished after user hint"}))

    prov = ScriptedProvider(responses)
    cfg = SparkConfig(headless=True, max_steps=10)
    out_buf = StringIO()
    console = Console(file=out_buf, no_color=True)

    with patch("builtins.input", return_value="Try clicking link 1") as mock_input:
        res = asyncio.run(
            run_task(
                task="Test stuck",
                url=test_server.base_url,
                provider=prov,
                config=cfg,
                ui=console,
                headless=True,
                yolo=True,
            )
        )

    assert res.success is True
    assert mock_input.called
    # Verify temperature was raised above 0.1 after repeat hint
    assert any(c["temperature"] > 0.1 for c in prov.calls)
    # Verify user guidance was fed back into prompt
    assert any("Try clicking link 1" in c["messages"][-1]["content"] for c in prov.calls)


def test_agent_blocker_handling_on_login_page(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify detect_blocker triggers wait_for_human when navigating to login page."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    prov = ScriptedProvider([
        json.dumps({"action": "goto", "url": f"{test_server.base_url}/login"}),
        json.dumps({"action": "finish", "success": True, "result": "Logged in"}),
        json.dumps({"done": True, "reason": "Complete"}),
    ])
    cfg = SparkConfig(headless=True)
    console = Console(file=StringIO(), no_color=True)

    with patch("spark_cli.agent.loop.wait_for_human", new=AsyncMock()) as mock_handoff:
        res = asyncio.run(
            run_task(
                task="Go to login and finish",
                url=test_server.base_url,
                provider=prov,
                config=cfg,
                ui=console,
                headless=True,
                yolo=True,
            )
        )

    assert res.success is True
    mock_handoff.assert_awaited_once()
    assert mock_handoff.call_args.args[1] == "login"


def test_safety_gate_refuses_delete_click(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify safety gate prompts on sensitive actions and tells model when refused."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    # Unit check on needs_confirmation
    snap = Snapshot(
        elements=[
            SnapshotElement(id=1, tag="button", role="button", label="Delete Account"),
            SnapshotElement(id=2, tag="input", role="file", label="File"),
        ]
    )
    assert needs_confirmation(ClickAction(id=1), snap)[0] is True
    assert needs_confirmation(UploadFileAction(id=2, path="/tmp/a.txt"), snap)[0] is True

    # End-to-end refusal on Submit Form
    class RefusalProvider(ScriptedProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.step = 0

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
        ) -> str:
            self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
            if "Break the browser task" in messages[0]["content"]:
                return json.dumps({"subgoals": ["Submit form"]})
            if "Verify if the browser task" in messages[0]["content"]:
                return json.dumps({"done": True, "reason": "Handled refusal"})

            user_msg = messages[-1]["content"]
            self.step += 1
            if self.step == 1:
                submit_id = 1
                for line in user_msg.splitlines():
                    if '"Submit Form"' in line and line.startswith("["):
                        submit_id = int(line.split("]", 1)[0][1:])
                return json.dumps({"action": "click", "id": submit_id})
            return json.dumps({
                "action": "finish",
                "success": True,
                "result": "Stopped after user refused submit",
            })

    prov = RefusalProvider()
    cfg = SparkConfig(headless=True, safe_mode=True)
    console = Console(file=StringIO(), no_color=True)

    with patch("spark_cli.agent.safety.typer.confirm", return_value=False) as mock_confirm:
        res = asyncio.run(
            run_task(
                task="Submit the form",
                url=f"{test_server.base_url}/form",
                provider=prov,
                config=cfg,
                ui=console,
                headless=True,
                yolo=False,
            )
        )

    assert res.success is True
    assert mock_confirm.called
    # Verify model received "the user refused this action"
    assert any("the user refused this action" in c["messages"][-1]["content"] for c in prov.calls)


def test_max_steps_and_dry_run_and_secret_redaction(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify max_steps limit, --dry-run touches nothing, and password typing is redacted in logs."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    # 1. Dry-run touches no browser and writes no run logs
    prov_dry = ScriptedProvider([])
    res_dry = asyncio.run(
        run_task(
            task="Dry run test",
            url=test_server.base_url,
            provider=prov_dry,
            config=SparkConfig(),
            ui=Console(file=StringIO(), no_color=True),
            dry_run=True,
        )
    )
    assert res_dry.success is True
    assert res_dry.steps == 0
    assert list_runs() == []

    # 2. Password redaction in run logs + max_steps stop
    prov_max = ScriptedProvider([
        json.dumps({"action": "scroll", "direction": "down", "amount": 100}),
        json.dumps({"action": "scroll", "direction": "up", "amount": 100}),
    ])
    res_max = asyncio.run(
        run_task(
            task="Max steps test",
            url=test_server.base_url,
            provider=prov_max,
            config=SparkConfig(headless=True, max_steps=2),
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
            max_steps=2,
        )
    )
    assert res_max.success is False
    assert res_max.steps == 2
    assert "Maximum steps" in res_max.result_text

    # 3. Secret redaction in run logs & dataset/steps.jsonl on password input
    prov_secret = ScriptedProvider([
        json.dumps({"action": "type", "id": 2, "text": "SuperSecret123!"}),
        json.dumps({"action": "finish", "success": True, "result": "Done"}),
        json.dumps({"done": True, "reason": "Done"}),
    ])
    with patch("spark_cli.agent.loop.wait_for_human", new=AsyncMock()):
        res_sec = asyncio.run(
            run_task(
                task="Login test",
                url=f"{test_server.base_url}/login",
                provider=prov_secret,
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
            )
        )
    assert res_sec.success is True

    steps_raw = (Path(res_sec.run_dir) / "steps.jsonl").read_text(encoding="utf-8")
    assert "SuperSecret123!" not in steps_raw
    assert "[REDACTED]" in steps_raw

    dataset_raw = (spark_dir / "dataset" / "steps.jsonl").read_text(encoding="utf-8")
    assert "SuperSecret123!" not in dataset_raw


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("SPARK_LIVE_TEST"),
    reason="Set SPARK_LIVE_TEST=1 to run live local LLM browser test",
)
def test_live_local_model_on_local_page(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Optional live test using the real local Ollama model on a simple local page."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    cfg = SparkConfig(headless=True, max_steps=6)
    prov = get_provider(cfg)

    res = asyncio.run(
        run_task(
            task="Read the heading on this page and finish with its text.",
            url=test_server.base_url,
            provider=prov,
            config=cfg,
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
        )
    )
    assert res.steps >= 1


def test_noop_detector_repeats_same_type_and_still_finishes(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fake provider repeats the same type 5x -> code detects no-op, marks field done, and finishes."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    exec_calls: list[str] = []
    from spark_cli.agent import loop as loop_mod

    orig_execute = loop_mod.execute

    async def spy_execute(action: Any, session: Any, snapshot: Any, *args: Any, **kwargs: Any) -> Any:
        exec_calls.append(action.action)
        return await orig_execute(action, session, snapshot, *args, **kwargs)

    class RepeatingProvider(ScriptedProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.turn = 0

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
            max_tokens: Optional[int] = None,
        ) -> str:
            self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
            if "Verify if the browser task" in messages[0]["content"]:
                return json.dumps({"done": True, "reason": "Completed after no-ops"})
            user_msg = messages[-1]["content"]
            name_id = 1
            for line in user_msg.splitlines():
                if '"Full Name"' in line and line.startswith("["):
                    name_id = int(line.split("]", 1)[0][1:])
            self.turn += 1
            if self.turn <= 5:
                # Deliberately try to repeat type 5 times in a row (omitting done_subgoal)
                return json.dumps({"action": "type", "id": name_id, "text": "Joel"})
            return json.dumps({"action": "finish", "success": True, "result": "Name typed once"})

    prov = RepeatingProvider()
    cfg = SparkConfig(headless=True, max_steps=10)
    console = Console(file=StringIO(), no_color=True)

    with (
        patch("spark_cli.agent.loop.execute", side_effect=spy_execute),
        patch("builtins.input", return_value="Stop typing and finish"),
    ):
        res = asyncio.run(
            run_task(
                task="Enter Joel in name",
                url=f"{test_server.base_url}/form",
                provider=prov,
                config=cfg,
                ui=console,
                headless=True,
                yolo=True,
                fastpath=False,
            )
        )

    assert res.success is True
    # Only the very first `type` should actually execute; the remaining 4 are blocked as no-ops!
    assert exec_calls.count("type") == 1
    prompts_seen = [c["messages"][-1]["content"] for c in prov.calls]
    assert any("already contains 'Joel' - this field is DONE" in p for p in prompts_seen)
    assert any("✓filled" in p and "⚠empty" in p and "FORM STATUS:" in p for p in prompts_seen)
    assert any("Those actions had no effect. Choose a DIFFERENT action." in p for p in prompts_seen)


def test_fastpath_fills_form_leaves_null_empty_and_preserves_safety_gate(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast-path fills mapped fields in 1 LLM call, leaves null fields empty, and keeps safety gate."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    class FastPathProvider(ScriptedProvider):
        def __init__(self) -> None:
            super().__init__([])

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
            max_tokens: Optional[int] = None,
        ) -> str:
            self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
            sys_msg = messages[0]["content"]
            user_msg = messages[-1]["content"]
            if "concrete UI outcome sub-goals" in sys_msg:
                return json.dumps({
                    "subgoals": ["Fields filled", "Form submitted"],
                    "start_url": f"{test_server.base_url}/form",
                })
            if "Extract values from the user task" in sys_msg:
                # Map IDs dynamically from the field lines; leave Email as null
                mapping: dict[str, Any] = {}
                for line in user_msg.splitlines():
                    if 'id="' not in line:
                        continue
                    fid = line.split('id="', 1)[1].split('"', 1)[0]
                    if 'label="Full Name"' in line:
                        mapping[fid] = "Joel"
                    elif 'label="Email"' in line:
                        mapping[fid] = None
                    elif 'label="Color"' in line:
                        mapping[fid] = "Blue"
                    elif "newsletter" in line.lower():
                        mapping[fid] = True
                return json.dumps(mapping)
            if "Decide if the current sub-goal" in sys_msg:
                return json.dumps({"done": True})
            if "Verify if the browser task" in sys_msg:
                return json.dumps({"done": True, "reason": "Submitted!"})

            # Normal loop resumes AFTER fast-path -> check prompt markers & click Submit Form
            assert "4 of" not in user_msg  # Email was left null, so 3 of 4 filled!
            assert "3 of 4 fields filled" in user_msg
            if "Submitted!" in user_msg:
                return json.dumps({"action": "finish", "success": True, "result": "Submitted!"})
            submit_id = 1
            for line in user_msg.splitlines():
                if '"Submit Form"' in line and line.startswith("["):
                    submit_id = int(line.split("]", 1)[0][1:])
            return json.dumps({"action": "click", "id": submit_id})

    prov = FastPathProvider()
    cfg = SparkConfig(headless=True, safe_mode=True)
    console = Console(file=StringIO(), no_color=True)

    async def _run_and_inspect() -> tuple[RunResult, dict[str, Any]]:
        async with BrowserSession(
            profile="fp_test",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as session:
            with patch("spark_cli.agent.safety.typer.confirm", return_value=True) as mock_confirm:
                res = await run_task(
                    task="Fill the form with name Joel, pick blue color, tick newsletter, and submit it",
                    url=f"{test_server.base_url}/form",
                    session=session,
                    provider=prov,
                    config=cfg,
                    ui=console,
                    headless=True,
                    yolo=False,
                    fastpath=True,
                )
            dom_state = await session.page.evaluate(
                """() => ({
                    name: document.getElementById('f-name').value,
                    email: document.getElementById('f-email').value,
                    color: document.getElementById('f-color').value,
                    newsletter: document.getElementById('f-newsletter').checked,
                    status: document.getElementById('form-status').textContent,
                })"""
            )
            assert mock_confirm.called is True
            return res, dom_state

    res, dom_state = asyncio.run(_run_and_inspect())
    assert res.success is True
    assert 2 <= res.steps <= 3  # loop-owned completion finishes at step 2 (<= 3)
    assert dom_state == {
        "name": "Joel",
        "email": "",
        "color": "blue",
        "newsletter": True,
        "status": "Submitted!",
    }


def test_planner_limits_subgoal_verification_and_cli_flags(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify short-task plan skip, 4-goal cap, loop-owned advance, --no-fastpath, and recommend cmd."""
    from spark_cli.agent.loop import RunResult
    from spark_cli.agent.planner import Plan, create_plan

    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    # 1. Short task (<12 words) skips LLM planner call
    class FailIfCalledProvider(ScriptedProvider):
        def chat_json(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("Should not invoke LLM planner for short tasks")

    short_plan = asyncio.run(
        create_plan("Fill form with Joel", "https://example.com", FailIfCalledProvider([]))
    )
    assert short_plan.subgoals == ["Fill form with Joel"]

    # 2. Long task caps subgoals at 4
    long_prov = ScriptedProvider([
        json.dumps({"subgoals": ["S1", "S2", "S3", "S4", "S5", "S6"]}),
    ])
    long_plan = asyncio.run(
        create_plan(
            "One two three four five six seven eight nine ten eleven twelve thirteen",
            "https://example.com",
            long_prov,
        )
    )
    assert len(long_plan.subgoals) == 4

    # 3. Code ignores model done_subgoal and advances via loop verify_subgoal
    class IgnoreDoneSubgoalProvider(ScriptedProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.step = 0

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
            max_tokens: Optional[int] = None,
        ) -> str:
            self.calls.append({"messages": messages, "schema": schema, "max_tokens": max_tokens})
            sys_msg = messages[0]["content"]
            if "concrete UI outcome sub-goals" in sys_msg:
                return json.dumps({"subgoals": ["Button clicked", "Done"]})
            if "Decide if the current sub-goal" in sys_msg:
                return json.dumps({"done": True})
            if "Verify if the browser task" in sys_msg:
                return json.dumps({"done": True, "reason": "Finished"})
            self.step += 1
            if self.step == 1:
                # Explicitly omit done_subgoal
                return json.dumps({"action": "click", "id": 1})
            return json.dumps({"action": "finish", "success": True, "result": "Clicked"})

    prov_sub = IgnoreDoneSubgoalProvider()
    res_sub = asyncio.run(
        run_task(
            task="Please click the main action button on this test page and finish now",
            url=test_server.base_url,
            provider=prov_sub,
            config=SparkConfig(headless=True),
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
            fastpath=False,
        )
    )
    assert res_sub.success is True
    # Confirm verify_subgoal saw CURRENT SUB-GOAL advance to "Done" by step 2
    assert any("CURRENT SUB-GOAL: Done" in c["messages"][-1]["content"] for c in prov_sub.calls)

    # 4. --no-fastpath forwards fastpath=False
    fake_res = RunResult(success=True, result_text="OK", steps=1)
    with patch("spark_cli.main.agent_run_task", new=AsyncMock(return_value=fake_res)) as mock_agent:
        res_cli = runner.invoke(app, [test_server.base_url, "fill form", "--no-fastpath"])
    assert res_cli.exit_code == 0
    assert mock_agent.call_args.kwargs["fastpath"] is False

    # 5. spark models recommend displays RAM and Q4 advice
    with (
        patch("spark_cli.main.get_recommended_model", return_value=(6.6, "qwen2.5:3b-instruct")),
        patch("spark_cli.main.get_local_ollama_models", return_value=["qwen2.5:3b-instruct", "qwen3:4b"]),
    ):
        res_rec = runner.invoke(app, ["models", "recommend"])
    assert res_rec.exit_code == 0
    assert "6.6 GB" in res_rec.stdout
    assert "qwen2.5:7b-instruct" in res_rec.stdout
    assert "spark models use" in res_rec.stdout


def test_prompt_trimming_preserves_form_status_and_done_so_far() -> None:
    """Prompt trimming must drop page/history noise first and preserve DONE SO FAR and FORM STATUS."""
    from spark_cli.agent.planner import Plan

    elements = [
        SnapshotElement(id=1, tag="input", role="textbox", label="Full Name", value="Test User", in_form=True),
        SnapshotElement(id=2, tag="input", role="textbox", label="Email", value="test@example.com", in_form=True),
        SnapshotElement(id=3, tag="button", role="button", label="Submit Form", button_type="submit", in_form=True),
    ] + [
        SnapshotElement(id=10 + i, tag="button", role="button", label=f"Extra Button {i}")
        for i in range(18)
    ]
    snap = Snapshot(
        title="Large Form Page",
        url="http://127.0.0.1/form",
        elements=elements,
        visible_text="Extra body noise " * 400,
    )
    prompt = build_step_prompt(
        task="Fill Full Name and Email and click Submit Form",
        plan=Plan(subgoals=["Fill fields", "Click Submit Form", "Call finish"], completed={0}, current_index=1),
        snapshot=snap,
        recent_actions=[f"{i}. step action -> ok" for i in range(1, 8)],
        hints=["Hint one", "Hint two", "Hint three"],
        done_so_far=['Fields filled: Full Name="Test User", Email="test@example.com"'],
        max_total_tokens=240,
        snapshot_max_tokens=200,
        history_steps=3,
    )
    assert len(prompt) <= 240 * 4
    assert "DONE SO FAR:" in prompt
    assert "FORM STATUS:" in prompt


def test_action_truncation_raises_num_predict_and_recovers(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When raw JSON output is cut at low num_predict, loop doubles max_tokens and succeeds."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    class TruncatingProvider(BaseProvider):
        def __init__(self) -> None:
            self.seen_max_tokens: list[Optional[int]] = []

        @property
        def name(self) -> str:
            return "trunc-fake"

        @property
        def supports_vision(self) -> bool:
            return False

        def chat(self, messages: list[dict[str, Any]], temperature: float = 0.2, **kwargs: Any) -> str:
            return "ok"

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
            max_tokens: Optional[int] = None,
            **kwargs: Any,
        ) -> str:
            self.seen_max_tokens.append(max_tokens)
            sys_low = (messages[0].get("content") or "").lower()
            if "plan" in sys_low or "satisfied" in sys_low or "achieved" in sys_low:
                return json.dumps({"done": True, "subgoals": ["Complete"], "reason": "ok"})
            if max_tokens is not None and max_tokens < 400:
                return '{"action":"finish","success":true,"result":"Trunc'
            return json.dumps({"action": "finish", "success": True, "result": "Completed cleanly"})

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

    prov = TruncatingProvider()
    res = asyncio.run(
        run_task(
            task="Finish cleanly",
            url=test_server.base_url,
            provider=prov,
            config=SparkConfig(headless=True, action_num_predict=64, max_steps=4),
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
            fastpath=False,
            no_dashboard=True,
        )
    )
    assert res.success is True
    assert any((mt is not None and mt >= 400) for mt in prov.seen_max_tokens)


def test_verify_all_mock_form_regression_and_repeat_sig_forces_fastpath(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mock /form flow keeps email visible in live prompt (redacted on disk) and forces fastpath on 3 unchanged steps."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    class FormRegressionProvider(BaseProvider):
        def __init__(self) -> None:
            self.action_prompts: list[str] = []
            self.step_turns = 0

        @property
        def name(self) -> str:
            return "form-reg-fake"

        @property
        def supports_vision(self) -> bool:
            return False

        def chat(self, messages: list[dict[str, Any]], temperature: float = 0.2, **kwargs: Any) -> str:
            return "ok"

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
            **kwargs: Any,
        ) -> str:
            sys_msg = messages[0].get("content", "")
            user_msg = messages[-1].get("content", "")
            if "Extract values from the user task" in sys_msg:
                return json.dumps({"1": "Test User", "2": "test@example.com", "3": None, "4": None})
            if "finished" in sys_msg.lower() or "satisfied" in sys_msg.lower():
                return json.dumps({"done": True, "reason": "Verified"})
            self.action_prompts.append(user_msg)
            self.step_turns += 1
            if self.step_turns == 1:
                # Mimic a failing repeat on Email field once, then recover to submit & finish
                return json.dumps({"action": "type", "id": 2, "text": "test@example.com"})
            if self.step_turns == 2:
                return json.dumps({"action": "click", "id": 5})
            return json.dumps({"action": "finish", "success": True, "result": "Form submitted"})

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

    prov = FormRegressionProvider()
    res = asyncio.run(
        run_task(
            task="Fill Full Name with Test User and Email with test@example.com then click Submit Form.",
            url=f"{test_server.base_url}/form",
            provider=prov,
            config=SparkConfig(headless=True, max_steps=6),
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
            fastpath=True,
            no_dashboard=True,
        )
    )
    assert res.success is True
    # Prompt saw Email unmasked in DONE SO FAR / LAST ACTIONS while disk steps.jsonl redacted it
    assert any('Email="test@example.com"' in p and "FORM STATUS:" in p for p in prov.action_prompts)
    steps_disk = (Path(res.run_dir) / "steps.jsonl").read_text(encoding="utf-8")
    assert "test@example.com" not in steps_disk
    assert "[REDACTED]" in steps_disk or "[REDACTED_EMAIL]" in steps_disk

    # Part B: 3 unchanged steps on /form after navigating from / forces run_form_fastpath automatically
    class LateFormProvider(BaseProvider):
        def __init__(self) -> None:
            self.turn = 0
            self.fastpath_called = 0

        @property
        def name(self) -> str:
            return "late-form-fake"

        @property
        def supports_vision(self) -> bool:
            return False

        def chat(self, messages: list[dict[str, Any]], temperature: float = 0.2, **kwargs: Any) -> str:
            return "ok"

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: dict[str, Any],
            temperature: float = 0.1,
            **kwargs: Any,
        ) -> str:
            sys_msg = messages[0].get("content", "")
            user_msg = messages[-1].get("content", "")
            if "Extract values from the user task" in sys_msg:
                self.fastpath_called += 1
                return json.dumps({"1": "Test User", "2": "test@example.com", "3": None, "4": None})
            if "plan" in sys_msg.lower() or "finished" in sys_msg.lower() or "satisfied" in sys_msg.lower():
                return json.dumps({"done": True, "subgoals": ["Open /form", "Fill form", "Submit"], "reason": "Verified"})
            self.turn += 1
            if self.turn == 1:
                return json.dumps({"action": "goto", "url": f"{test_server.base_url}/form"})
            if self.turn <= 4:
                return json.dumps({"action": "scroll", "direction": "up", "amount": 100})
            if "Form fast-path filled the remaining fields" in user_msg:
                return json.dumps({"action": "click", "id": 5})
            return json.dumps({"action": "finish", "success": True, "result": "Done"})

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

    prov_late = LateFormProvider()
    res_late = asyncio.run(
        run_task(
            task="Go to form page then fill Full Name with Test User and Email with test@example.com and click Submit Form",
            url=test_server.base_url,
            provider=prov_late,
            config=SparkConfig(headless=True, max_steps=8),
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
            fastpath=True,
            no_dashboard=True,
        )
    )
    assert prov_late.fastpath_called >= 1
    assert res_late.success is True


def test_planner_drops_redundant_nav_and_memory_skips_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planner strips redundant Navigate-to-URL subgoals and memory skips cross-endpoint loopback noise."""
    from spark_cli.agent.memory import get_hints_for_task
    from spark_cli.agent.planner import _parse_plan_payload

    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    raw = json.dumps({
        "subgoals": [
            "Navigate to URL https://127.0.0.1:9999/search",
            "Type Spark and click Search",
            "Open the second result Result 2",
        ]
    })
    plan = _parse_plan_payload(raw, fallback_task="fallback", given_url="http://127.0.0.1:9999/search")
    assert plan.subgoals == ["Type Spark and click Search", "Open the second result Result 2"]
    assert get_hints_for_task("search for Spark", url="http://127.0.0.1:9999/search") == []

    shop_raw = json.dumps({"subgoals": ["Click 'Add to Cart'", "Click 'Proceed to Checkout'"]})
    shop_plan = _parse_plan_payload(
        shop_raw,
        fallback_task="add Keyboard to cart and finish WITHOUT clicking Checkout",
        given_url="http://127.0.0.1:9999/shop",
    )
    assert shop_plan.subgoals == ["Click 'Add to Cart'"]


def test_loop_finishes_on_leaf_navigation(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loop completes immediately when a click opens an interactive-free target page verified done."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    cfg = SparkConfig(headless=True, max_steps=10)
    prov = ScriptedProvider([
        json.dumps({"action": "type", "id": 1, "text": "Spark", "clear": True, "submit": True}),
        json.dumps({"action": "click", "id": 2}),
        json.dumps({"action": "click", "id": 4}),
        json.dumps({"done": True}),
    ])
    res = asyncio.run(
        run_task(
            task="search for Spark and open Result 2",
            url=f"{test_server.base_url}/search",
            provider=prov,
            config=cfg,
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
            no_dashboard=True,
        )
    )
    assert res.success is True
    assert "/search/result-2" in (res.final_url or "")
    assert res.steps <= 3


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("SPARK_LIVE_TEST"),
    reason="Set SPARK_LIVE_TEST=1 to run live local LLM form test",
)
def test_live_ollama_form_task(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live local-model test filling /form with fast-path and submitting."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    cfg = SparkConfig(headless=True, max_steps=10)
    prov = get_provider(cfg)
    res = asyncio.run(
        run_task(
            task="fill the form with name Joel, email joel@example.com, pick blue, tick newsletter, and submit it",
            url=f"{test_server.base_url}/form",
            provider=prov,
            config=cfg,
            ui=Console(file=StringIO(), no_color=True),
            headless=True,
            yolo=True,
        )
    )
    assert res.success is True
