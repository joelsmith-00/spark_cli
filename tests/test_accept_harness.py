"""Tests for Stage 14B `spark accept` harness: PTY driver, scripted confirmations, YES gate, and broken-flow detection."""

from __future__ import annotations

from io import StringIO
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.accept import (
    ALL_ACCEPT_FEATURES,
    build_accept_sandbox,
    build_prompt_matrix,
    run_acceptance_suite,
    run_pty_interaction,
)
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.main import app

cli_runner = CliRunner()


def test_accept_list_and_prompt_matrix_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark accept --list` displays all 10 features with >=5 varied prompts each."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    with LocalTestServer() as srv:
        ws = build_accept_sandbox(tmp_path / "sb", srv.base_url, live_mode=False, mock_server=srv)
        matrix = build_prompt_matrix(ws)
        by_feat: dict[str, list[Any]] = {}
        for c in matrix:
            by_feat.setdefault(c.feature, []).append(c)

        assert set(by_feat.keys()) == set(ALL_ACCEPT_FEATURES)
        for feat, items in by_feat.items():
            assert len(items) >= 5, f"Feature {feat} has only {len(items)} prompts"
            distinct = {tuple(it.build_turns(ws)) for it in items}
            assert len(distinct) >= 5, f"Feature {feat} prompts are not distinct"

    res = cli_runner.invoke(app, ["accept", "--list"])
    assert res.exit_code == 0
    for feat in ALL_ACCEPT_FEATURES:
        assert feat in res.output


def test_accept_yes_gate_blocks_live_actions_without_exact_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live Google features NEVER run unless exact 'YES' is entered."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    pty_calls: list[list[str]] = []

    def _spy_pty(turns: list[str], **_kwargs: Any) -> tuple[int, str]:
        pty_calls.append(turns)
        return 0, "should never run"

    for declined in ("", "y", "yes", "no"):
        buf = StringIO()
        ok, results, _ = run_acceptance_suite(
            features=["google-form"],
            repeat=1,
            mock_only=False,
            yes_gate_fn=lambda _p, ans=declined: ans,
            pty_runner=_spy_pty,
            console=Console(file=buf, no_color=True),
        )
        assert ok is False
        assert results == []
        assert pty_calls == [], f"Live PTY invoked when user answered {declined!r}"
        assert "require exact 'YES'" in buf.getvalue()


def test_accept_pty_driver_and_scripted_confirmations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real PTY driver launches interactive `spark --no-anim` and completes local/youtube preview via scripted responses."""
    pytest.importorskip("pty")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    spark_dir = tmp_path / ".spark"
    spark_dir.mkdir(parents=True, exist_ok=True)
    # Keep PTY unit test fast and CI-offline by avoiding real Ollama warm-up hangs
    (spark_dir / "config.toml").write_text(
        'provider = "ollama"\nmodel = "fake-local"\nollama_host = "http://127.0.0.1:9"\n',
        encoding="utf-8",
    )

    with LocalTestServer() as srv:
        ws = build_accept_sandbox(tmp_path / "sb", srv.base_url, live_mode=False, mock_server=srv)
        rc, out = run_pty_interaction(
            [
                f"where is {ws.files['plan'].name}",
                f"preview youtube upload from {ws.dirs['videos']}",
            ],
            env_overrides={
                "HOME": str(tmp_path),
                "SPARK_HOME": str(spark_dir),
            },
            scripted_answers={"made_for_kids": "n", "yt_start": "n"},
            timeout_s=60.0,
        )
        assert rc == 0
        assert "quarterly_plan_14b.txt" in out
        assert "Made for kids" in out
        assert "Preview / dry-run mode" in out or "preview ready" in out.lower()


def test_accept_harness_catches_deliberately_broken_flow_and_writes_redacted_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance harness catches a deliberately broken flow and persists redacted JSON report."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    def _broken_pty(turns: list[str], **_kwargs: Any) -> tuple[int, str]:
        return 1, "Step 2/4 failed: Broken step — simulated locator missing\nRun: spark diagnose 20261211_test"

    buf = StringIO()
    ok, results, report_path = run_acceptance_suite(
        features=["office"],
        repeat=2,
        mock_only=True,
        pty_runner=_broken_pty,
        console=Console(file=buf, no_color=True),
    )
    assert ok is False
    assert len(results) == 5
    for r in results:
        assert r.passes == 0
        assert r.total == 2
        assert r.failing_step

    assert report_path.exists()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["repeat"] == 2
    assert data["summary"]["total_cases"] == 5
    assert data["summary"]["full_pass_cases"] == 0
