"""Tests for Stage 13F-1: loop-owned completion detection and repeat-success guard."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
import re
from typing import Any, Optional

import pytest
from rich.console import Console

from spark_cli.agent.actions import ClickAction
from spark_cli.agent.completion import (
    detect_completion_signal,
    is_state_changing_goal_action,
    verify_completion_yes_no,
)
from spark_cli.agent.loop import run_task
from spark_cli.agent.snapshot import Snapshot, SnapshotElement
from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.providers.base import BaseProvider


class ScriptedRepeatSubmitProvider(BaseProvider):
    """Scripted provider that ALWAYS repeats Click [Submit Form] and never chooses finish."""

    def __init__(self, *, verify_done: bool = True, fail_verify: bool = False) -> None:
        self.verify_done = verify_done
        self.fail_verify = fail_verify
        self.verify_calls = 0

    @property
    def name(self) -> str:
        return "scripted-repeat-submit"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
        max_retries: int = 3,
        temperature: float = 0.1,
    ) -> str:
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        if json_schema is not None:
            props = json_schema.get("properties", {})
            if "fills" in props or "fields" in props or "values" in props:
                return json.dumps(
                    {
                        "fills": [
                            {"id": 1, "value": "Test User"},
                            {"id": 2, "value": "test@example.com"},
                        ],
                        "values": {"1": "Test User", "2": "test@example.com"},
                    }
                )
            if "subgoals" in props:
                return json.dumps({"subgoals": ["Fill form and submit"]})
            if set(props.keys()) == {"done"} and "required" in json_schema and len(json_schema["required"]) == 1:
                self.verify_calls += 1
                if self.fail_verify:
                    raise RuntimeError("Simulated verifier outage")
                return json.dumps({"done": self.verify_done})
            if "complete" in props or "done" in props:
                return json.dumps({"complete": self.verify_done, "done": self.verify_done, "reason": "ok"})

            # Find Submit button ID cleanly and ALWAYS return click(submit), never finish
            m_sub = re.search(r"\[(\d+)\][^\n]*Submit Form", prompt, re.I)
            sub_id = int(m_sub.group(1)) if m_sub else 5
            return json.dumps({"action": "click", "id": sub_id})
        return "ok"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return self.chat(messages, json_schema=json_schema, temperature=temperature)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


def _make_snap(
    *,
    url: str = "http://localhost/form",
    text: str = "Form\nReady",
    content_hash: str = "h1",
    elements: Optional[list[SnapshotElement]] = None,
) -> Snapshot:
    return Snapshot(
        url=url,
        title="Form",
        visible_text=text,
        content_hash=content_hash,
        elements=elements
        or [
            SnapshotElement(id=1, tag="input", role="textbox", label="Name"),
            SnapshotElement(id=5, tag="button", role="button", label="Submit Form", input_type="submit"),
        ],
    )


def test_completion_signal_rejection_on_errors_and_unchanged_and_structural() -> None:
    """Reject error/unchanged pages cleanly; detect URL, text, and structural button/form signals."""
    before = _make_snap(text="Full Name\nSubmit Form\nReady", content_hash="a1")
    act = ClickAction(id=5)
    assert is_state_changing_goal_action(act, before, "Fill and submit form") is True

    # 1. Unchanged page -> None
    same = _make_snap(text="Full Name\nSubmit Form\nReady", content_hash="a1")
    assert detect_completion_signal(before, same, action=act, task="submit form") is None

    # 2. Error phrases ("failed", "invalid", "required") -> None
    for err_line in ("Submission failed", "Invalid email format", "Full Name is required"):
        err_snap = _make_snap(text=f"Full Name\nSubmit Form\n{err_line}", content_hash="err1")
        assert detect_completion_signal(before, err_snap, action=act, task="submit form") is None

    # 3. Positive phrase flip -> success_text
    done_snap = _make_snap(text="Full Name\nSubmit Form\nSubmitted!", content_hash="ok1")
    sig = detect_completion_signal(before, done_snap, action=act, task="submit form")
    assert sig is not None
    assert sig.kind == "success_text"
    assert "Submitted!" in sig.snippet

    # 4. Language-agnostic structural signal (submit button removed + form replaced cleanly)
    no_form = _make_snap(
        url="http://localhost/form",
        text="Done #42",
        content_hash="st1",
        elements=[SnapshotElement(id=9, tag="a", role="link", label="Home")],
    )
    sig_struct = detect_completion_signal(before, no_form, action=act, task="submit form")
    assert sig_struct is not None
    assert sig_struct.kind == "structural"

    # 5. Heuristic fallback when completion verification LLM fails or outputs garbage
    class _BrokenVerifier(BaseProvider):
        @property
        def name(self) -> str:
            return "broken"

        @property
        def supports_vision(self) -> bool:
            return False

        def chat(self, *a: Any, **kw: Any) -> str:
            raise TimeoutError("model offline")

        def embed(self, texts: list[str]) -> list[list[float]]:
            return []

    ok_fb, msg_fb = asyncio.run(verify_completion_yes_no("submit form", before, done_snap, sig, _BrokenVerifier()))
    assert ok_fb is True
    assert "Submitted!" in msg_fb


def test_auto_finish_and_no_double_submit_with_forever_click_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider repeating Click Submit forever finishes in <=4 steps, submits ONCE, marks loop-completed."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(provider="ollama", headless=True, safe_mode=True, safety_mode="normal")
    prov = ScriptedRepeatSubmitProvider(verify_done=True)
    con = Console(file=StringIO(), no_color=True, width=120)

    with LocalTestServer() as srv:
        srv.reset_mock_form()
        res = asyncio.run(
            run_task(
                "Fill Full Name with Test User and Email with test@example.com then click Submit Form.",
                url=f"{srv.base_url}/form",
                provider=prov,
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                fastpath=True,
                no_dashboard=True,
                skip_url_prompt=True,
            )
        )
        submissions = list(getattr(srv._server, "_mock_simple_form_submissions", []))

    assert res.success is True
    assert res.steps <= 4
    assert res.loop_completed is True
    assert "Submitted!" in res.result_text
    assert len(submissions) == 1
    assert prov.verify_calls == 1

    # Verify result.json and steps.jsonl record loop-completed
    run_dir = Path(res.run_dir)
    result_meta = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result_meta["loop_completed"] is True
    steps_txt = (run_dir / "steps.jsonl").read_text(encoding="utf-8")
    assert "loop-completed" in steps_txt


def test_repeat_success_guard_blocks_repeat_never_double_prompts_and_auto_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When verifier says false first, repeat-success guard blocks repeat without a 2nd safety prompt & auto-finishes."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(provider="ollama", headless=True, safe_mode=True, safety_mode="strict")
    prov = ScriptedRepeatSubmitProvider(verify_done=False)
    con = Console(file=StringIO(), no_color=True, width=120)

    confirm_prompts: list[str] = []

    def _fake_confirm(risk: Any, action: Any, *_a: Any, **_kw: Any) -> str:
        confirm_prompts.append(f"{risk.kind}:{getattr(action, 'id', '')}")
        return "y"

    monkeypatch.setattr("spark_cli.agent.loop.ask_action_confirmation", _fake_confirm)

    with LocalTestServer() as srv:
        srv.reset_mock_form()
        res = asyncio.run(
            run_task(
                "Fill Full Name with Test User and Email with test@example.com then click Submit Form.",
                url=f"{srv.base_url}/form",
                provider=prov,
                config=cfg,
                ui=con,
                headless=True,
                yolo=False,
                fastpath=True,
                no_dashboard=True,
                skip_url_prompt=True,
            )
        )
        submissions = list(getattr(srv._server, "_mock_simple_form_submissions", []))

    assert res.success is True
    assert res.loop_completed is True
    assert res.steps <= 4
    # Exactly ONE real form submission and NEVER more than one safety prompt for Submit!
    assert len(submissions) == 1
    assert len(confirm_prompts) == 1

    # Check the 1st repeat attempt recorded the exact guard message cleanly in steps.jsonl
    steps_lines = [
        json.loads(line)
        for line in (Path(res.run_dir) / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    messages = [st["result"]["message"] for st in steps_lines]
    assert "This action already succeeded and the task looks complete. Call finish." in messages
    assert any(m.startswith("loop-completed:") for m in messages)


def test_verifier_failure_triggers_heuristic_fallback_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When completion verify LLM throws/fails, heuristic fallback still completes cleanly in <=4 steps."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(provider="ollama", headless=True, safe_mode=True, safety_mode="normal")
    prov = ScriptedRepeatSubmitProvider(fail_verify=True)
    con = Console(file=StringIO(), no_color=True, width=120)

    with LocalTestServer() as srv:
        srv.reset_mock_form()
        res = asyncio.run(
            run_task(
                "Fill Full Name with Test User and Email with test@example.com then click Submit Form.",
                url=f"{srv.base_url}/form",
                provider=prov,
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                fastpath=True,
                no_dashboard=True,
                skip_url_prompt=True,
            )
        )
        submissions = list(getattr(srv._server, "_mock_simple_form_submissions", []))

    assert res.success is True
    assert res.loop_completed is True
    assert res.steps <= 4
    assert len(submissions) == 1
