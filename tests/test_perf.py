"""Tests for Stage 11D-2: perf command, non-blocking completers/welcome, warm-up, and fast_model routing."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
import time
from typing import Any, Optional
from unittest.mock import patch

from prompt_toolkit.document import Document
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.loop import run_task
from spark_cli.agent.planner import Plan
from spark_cli.agent.prompts import build_step_prompt
from spark_cli.agent.snapshot import Snapshot, SnapshotElement
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.main import app
from spark_cli.perf import PerfReport, get_perf_json_path, run_perf_suite
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_fast_provider
from spark_cli.ui.session import AllowlistedFileCache, AtFileCompleter, InteractiveSession, SlashCommandCompleter
from spark_cli.ui.welcome import build_welcome_panel


class _RoleTrackingFakeProvider(BaseProvider):
    """Minimal scripted FakeProvider tracking system prompts and returning valid JSON."""

    def __init__(self, responses: list[str], name_tag: str = "fake") -> None:
        self._responses = list(responses)
        self._tag = name_tag
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._tag

    @property
    def supports_vision(self) -> bool:
        return False

    def embed(self, text: str) -> list[float]:
        return [0.0] * 8

    def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
        return "{}"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: Optional[dict[str, Any]] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema, "max_tokens": max_tokens})
        if self._responses:
            return self._responses.pop(0)
        return json.dumps({"action": "finish", "success": True, "result": "Done"})


def test_completers_fast_with_large_fake_list_and_cap_50(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completers cap results at 50 and return instantaneously from memory on 1,500 fake files."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    cache = AllowlistedFileCache(debounce_s=0.15, ttl_s=60.0)
    fake_files = [tmp_path / "docs" / f"lecture_note_{i:04d}.pdf" for i in range(1500)]
    spark_home = str(tmp_path / ".spark")
    cache._cache_key = (spark_home, -1)
    cache._files = fake_files
    cache._loaded_at = time.monotonic()

    at_comp = AtFileCompleter(max_results=100, file_cache=cache)
    assert at_comp.max_results == 50

    with patch.object(AllowlistedFileCache, "_scan_now", side_effect=AssertionError("Must not scan on keystroke!")):
        t0 = time.perf_counter()
        results = list(at_comp.get_completions(Document("@lecture"), None))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(results) == 50
    assert elapsed_ms < 100.0

    slash_comp = SlashCommandCompleter(max_results=100)
    assert slash_comp.max_results == 50
    t1 = time.perf_counter()
    s_results = list(slash_comp.get_completions(Document("/"), None))
    assert len(s_results) <= 50
    assert (time.perf_counter() - t1) * 1000.0 < 100.0


def test_welcome_and_toolbar_non_blocking_on_main_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """non_blocking=True welcome and toolbar never run subprocesses or network pings on main thread."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    with (
        patch("spark_cli.ui.welcome.check_ollama_connected", side_effect=AssertionError("Blocking Ollama check!")),
        patch("spark_cli.ui.welcome.subprocess.run", side_effect=AssertionError("Blocking subprocess!")),
    ):
        panel = build_welcome_panel(config=SparkConfig(), width=100, non_blocking=True)
        con = Console(file=StringIO(), width=100, record=True, force_terminal=False)
        con.print(panel)
        assert "Local-first browser agent" in con.export_text()

        sess = InteractiveSession(console=Console(file=StringIO(), width=100, no_color=True))
        bar = sess.render_bottom_toolbar(width=100)
        assert len(bar) > 0


def test_model_warmup_runs_in_background_and_failures_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model warm-up runs asynchronously with keep_alive and fails silently when Ollama is down."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    sess = InteractiveSession(
        console=Console(file=StringIO(), width=120, no_color=True),
        config=SparkConfig(provider="ollama", model="qwen2.5:3b-instruct", keep_alive="30m"),
    )

    seen_keep_alives: list[str] = []

    def _slow_warmup(self: Any, keep_alive: str = "30m", timeout: float = 5.0) -> bool:
        seen_keep_alives.append(keep_alive)
        time.sleep(0.06)
        raise ConnectionRefusedError("Ollama offline")

    with patch("spark_cli.providers.ollama.OllamaProvider.warmup", new=_slow_warmup):
        sess.start_model_warmup()
        bar_mid = "".join(t[1] for t in sess.render_bottom_toolbar(width=120))
        assert "model warming up..." in bar_mid
        time.sleep(0.15)
        bar_after = "".join(t[1] for t in sess.render_bottom_toolbar(width=120))
        assert "model warming up..." not in bar_after
    assert seen_keep_alives == ["30m"]


def test_perf_json_schema_and_delta_against_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark perf --skip-llm --json` saves ~/.spark/perf.json and records deltas on second run."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    runner = CliRunner()
    res1 = runner.invoke(app, ["perf", "--skip-llm", "--json"])
    assert res1.exit_code == 0, res1.output
    rep1 = PerfReport.model_validate_json(res1.output)
    assert get_perf_json_path().is_file()
    assert any(m.key == "process_start_to_prompt_ms" for m in rep1.metrics)
    assert any(m.key == "mock_agent_step_avg_ms" for m in rep1.metrics)

    rep2 = run_perf_suite(skip_llm=True, cfg=SparkConfig())
    welcome_m = next(m for m in rep2.metrics if m.key == "welcome_render_ms")
    assert welcome_m.delta is not None


def test_fast_model_routing_and_step_token_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fast_model handles planning/verification while main model decides actions; step prompt enforces 3 history + 1200 snapshot."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    cfg = SparkConfig(fast_model="qwen2.5:1.5b-instruct", history_steps=3, snapshot_max_tokens=1200)
    fp = get_fast_provider(cfg)
    assert fp is not None and getattr(fp, "model", "") == "qwen2.5:1.5b-instruct"

    # Prompt budget verification (history_steps=3)
    snap = Snapshot(
        title="Test Page",
        url="https://example.test",
        elements=[SnapshotElement(id=1, tag="button", role="button", label="Go")],
        visible_text="ok",
    )
    prompt = build_step_prompt(
        task="Test",
        plan=Plan(subgoals=["Step A"]),
        snapshot=snap,
        recent_actions=["1. a", "2. b", "3. c", "4. d", "5. e"],
        snapshot_max_tokens=1200,
        history_steps=3,
    )
    assert "1. a" not in prompt and "2. b" not in prompt
    assert "3. c" in prompt and "5. e" in prompt

    # End-to-end fast_provider vs main_provider separation in run_task
    main_prov = _RoleTrackingFakeProvider(
        [
            json.dumps({"action": "extract", "what": "text"}),
            json.dumps({"action": "finish", "success": True, "result": "Completed"}),
        ],
        name_tag="main-fake",
    )
    fast_prov = _RoleTrackingFakeProvider(
        [
            json.dumps({"subgoals": ["Inspect the form", "Confirm ready"]}),
            json.dumps({"done": True}),
            json.dumps({"done": True, "reason": "Verified"}),
        ],
        name_tag="fast-fake",
    )

    with LocalTestServer() as srv:
        res = asyncio.run(
            run_task(
                task="Please inspect all sections on the mock test page and finish carefully now",
                url=f"{srv.base_url}/form",
                provider=main_prov,
                fast_provider=fast_prov,
                config=SparkConfig(headless=True, fast_model="fake-fast"),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                fastpath=False,
                no_dashboard=True,
                out_dir=str(tmp_path / "runs_out"),
            )
        )

    assert res.success is True
    assert len(main_prov.calls) == 2
    assert len(fast_prov.calls) >= 2
