"""Tests for Stage 8A persistent chat mode (`spark chat`, `spark chats`)."""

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

from spark_cli.agent.snapshot import estimate_tokens, take_snapshot
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.chat.manager import ChatRunner, run_chat_session
from spark_cli.chat.store import (
    ChatSessionState,
    ChatTurn,
    build_chat_hints,
    compact_chat_history,
    create_chat_state,
    list_chats,
    load_chat,
    save_chat,
    save_chat_as_recipe,
)
from spark_cli.config import SparkConfig
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.loader import validate_yaml_recipe_file

cli_runner = CliRunner()


class ChatFakeProvider(BaseProvider):
    """Deterministic fake provider for multi-turn chat testing."""

    def __init__(self, responses: Optional[list[str]] = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-chat"

    @property
    def model(self) -> str:
        return "fake-chat-model"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        self.calls.append({"messages": messages, "schema": json_schema})
        if self._responses:
            return self._responses.pop(0)
        return json.dumps({"action": "finish", "success": True, "result": "Done"})

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        if self._responses:
            return self._responses.pop(0)
        # Planner schemas look for subgoals
        if "subgoals" in str(schema):
            return json.dumps({"subgoals": ["Execute requested turn"], "start_url": None})
        return json.dumps({"action": "finish", "success": True, "result": "Done"})

    def embed(self, text: str) -> list[float]:
        return [0.0] * 16


def test_rolling_summary_cap_and_secret_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rolling summary keeps <=600 tokens, preserves last 6 turns, and redacts secrets."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    tok_a = "sk" + "-1234567890abcdefghijklmnop"
    tok_b = "sk" + "-secret1234567890abcdef"
    state = create_chat_state(profile="default", start_url="https://example.com")
    for idx in range(1, 13):
        state.turns.append(
            ChatTurn(
                turn=idx,
                user=f"Step {idx}: use token {tok_a} and fill form",
                assistant=f"Completed turn {idx} cleanly with {tok_b}",
                url=f"https://example.com/step/{idx}",
                success=True,
                steps=2,
            )
        )

    compact_chat_history(state)
    save_chat(state)

    assert state.summary
    assert estimate_tokens(state.summary) <= 600
    assert tok_a[:13] not in state.summary
    assert tok_b[:13] not in state.summary

    hints = build_chat_hints(state, "https://example.com/step/12")
    joined = "\n".join(hints)
    assert "Turn 7" in joined
    assert "Turn 12" in joined
    assert tok_a[:13] not in joined

    loaded = load_chat(state.chat_id)
    assert len(loaded.turns) == 12
    transcript = (tmp_path / "chats" / state.chat_id / "transcript.md").read_text(
        encoding="utf-8"
    )
    assert tok_a[:13] not in transcript


def test_chat_persistent_session_followup_preserves_state_and_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Follow-up turns reuse the exact BrowserSession without losing form state + slash commands work."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    with LocalTestServer() as srv:
        start_url = f"{srv.base_url}/form"

        async def _scenario() -> None:
            buf = StringIO()
            console = Console(file=buf, no_color=True, width=100)
            cfg = SparkConfig(headless=True)

            async with BrowserSession(
                profile="test_chat_p", headless=True, config=cfg
            ) as sess:
                await sess.goto(start_url)
                snap = await take_snapshot(sess.page, include_screenshot=False)
                # Find the name input ID dynamically from snapshot
                name_id = next(
                    el.id for el in snap.elements if el.role in ("textbox", "input", "combobox")
                )

                # Turn 1: type "Alice Chat" into field (12 chars skips planner -> 1 action + 1 finish + verifier)
                # Turn 2: follow-up on the SAME open page inspects value via finish
                provider = ChatFakeProvider(
                    responses=[
                        json.dumps({"action": "type", "id": name_id, "text": "Alice Chat", "clear": True, "submit": False}),
                        json.dumps({"action": "finish", "success": True, "result": "Filled name"}),
                        json.dumps({"done": True, "reason": "Field filled"}),
                        json.dumps({"action": "finish", "success": True, "result": "Confirmed on open page"}),
                        json.dumps({"done": True, "reason": "Confirmed"}),
                    ]
                )

                commands = iter(
                    [
                        "set name field",
                        "/url",
                        "/snap",
                        "/plan",
                        "/undo-note",
                        "/new-tab " + f"{srv.base_url}/",
                        "/tabs",
                        "/close",
                        "check page",
                        "/save my-chat-flow",
                        "/new-tab file:///etc/passwd",
                        "/exit",
                    ]
                )

                state = await run_chat_session(
                    session=sess,
                    provider=provider,
                    config=cfg,
                    console=console,
                    no_recipe=True,
                    yolo=True,
                    prompt_fn=lambda: next(commands),
                )

                assert len(state.turns) == 2
                assert state.turns[0].undo_noted is True
                # BrowserSession stayed open on /form and kept DOM value typed in Turn 1!
                input_val = await sess.page.locator("input").first.input_value()
                assert input_val == "Alice Chat"

                # Turn 2 received chat hints referencing Turn 1 and undo-note
                turn2_prompts = " ".join(
                    m["content"]
                    for c in provider.calls
                    for m in c["messages"]
                    if "UNDO-NOTED" in m.get("content", "")
                )
                assert "UNDO-NOTED" in turn2_prompts

                # Recipe saved cleanly & passes YAML recipe schema validation
                saved_yaml = tmp_path / "recipes" / "my-chat-flow.yaml"
                assert saved_yaml.exists()
                spec = validate_yaml_recipe_file(saved_yaml)
                assert spec.name == "my-chat-flow"

                # Blocked URL audit logged on /new-tab file:///etc/passwd
                out_text = buf.getvalue()
                assert "Blocked" in out_text
                assert "Open Tabs" in out_text
                assert "Page Snapshot" in out_text

        asyncio.run(_scenario())

    # Saved chat appears in list_chats & can be listed via CLI
    chats = list_chats()
    assert len(chats) == 1
    res = cli_runner.invoke(app, ["chats"], env={"COLUMNS": "160"})
    assert res.exit_code == 0
    assert chats[0]["chat_id"] in res.output


def test_chat_ctrl_c_cancels_turn_only_and_resume_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C inside an active turn aborts only that turn; session persists & resumes cleanly."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    with LocalTestServer() as srv:
        url = f"{srv.base_url}/"

        async def _scenario() -> str:
            buf = StringIO()
            console = Console(file=buf, no_color=True, width=100)
            cfg = SparkConfig(headless=True)
            state = create_chat_state(profile="default", start_url=url)

            async with BrowserSession(profile="c_chat", headless=True, config=cfg) as sess:
                await sess.goto(url)
                runner_obj = ChatRunner(
                    state=state,
                    session=sess,
                    provider=ChatFakeProvider(),
                    config=cfg,
                    console=console,
                    no_recipe=True,
                )

                calls = {"n": 0}

                async def _interrupting_turn(msg: str) -> ChatTurn:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise KeyboardInterrupt()
                    t = ChatTurn(
                        turn=len(state.turns) + 1,
                        user=msg,
                        assistant="Recovered turn",
                        url=url,
                        success=True,
                        steps=1,
                    )
                    state.turns.append(t)
                    save_chat(state)
                    return t

                monkeypatch.setattr(runner_obj, "handle_user_turn", _interrupting_turn)
                prompts = iter(["abort me", "second try", "/exit"])
                await runner_obj.run_loop(prompt_fn=lambda: next(prompts))

                assert len(state.turns) == 2
                assert state.turns[0].interrupted is True
                assert state.turns[1].success is True
                assert state.turns[1].assistant == "Recovered turn"
                assert not sess.page.is_closed()

            # Verify --resume reloads previous chat cleanly
            prompts2 = iter(["/url", "/exit"])
            resumed = await run_chat_session(
                resume_id=state.chat_id,
                provider=ChatFakeProvider(),
                config=cfg,
                console=console,
                no_recipe=True,
                prompt_fn=lambda: next(prompts2),
            )
            assert resumed.chat_id == state.chat_id
            assert len(resumed.turns) == 2
            return state.chat_id

        cid = asyncio.run(_scenario())
        assert load_chat(cid).last_url == url


def test_save_chat_as_recipe_strips_redacted_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved recipe from chat steps never retains [REDACTED] values or credentials."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    run_dir = tmp_path / "runs" / "20261204_000001_abc123"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "task.json").write_text(
        json.dumps({"run_id": "20261204_000001_abc123", "task": "login"}), encoding="utf-8"
    )
    (run_dir / "steps.jsonl").write_text(
        json.dumps(
            {
                "step": 1,
                "action": {"action": "type", "id": 1, "text": "[REDACTED]", "label": "Secret"},
                "result": {"ok": True, "message": "Typed [REDACTED]"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    state = ChatSessionState(
        chat_id="20261204_000001_chat01",
        start_url="https://example.com",
        last_url="https://example.com",
        turns=[
            ChatTurn(
                turn=1,
                user="fill form",
                assistant="done",
                run_id="20261204_000001_abc123",
            )
        ],
    )
    out_path = save_chat_as_recipe(state, "Clean Recipe")
    raw = out_path.read_text(encoding="utf-8")
    assert "[REDACTED]" not in raw
    validate_yaml_recipe_file(out_path)
