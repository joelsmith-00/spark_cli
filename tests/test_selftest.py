"""Tests for Stage 10B: offline `spark selftest`, doctor additions, packaging metadata, and failure exit codes."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
from typing import Any

import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home, load_config
from spark_cli.main import app
from spark_cli.selftest import run_selftest

cli_runner = CliRunner()


def _setup_spark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    return ensure_spark_home()


def test_selftest_passes_offline_and_warns_when_ollama_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark selftest` passes offline in <60s even when Ollama is unreachable (reporting WARN, not FAIL)."""
    _setup_spark(tmp_path, monkeypatch)
    cfg = load_config().model_copy(update={"ollama_host": "http://127.0.0.1:19999"})

    # Test API with unreachable Ollama
    rep = asyncio.run(run_selftest(config=cfg))
    assert rep.passed is True
    assert rep.total_duration_s < 60.0
    by_name = {c.name: c for c in rep.checks}
    assert by_name["Config & ~/.spark Layout"].status == "PASS"
    assert by_name["Safety Classifier"].status == "PASS"
    assert by_name["Browser, Snapshot & Execute"].status == "PASS"
    assert by_name["Queue Engine"].status == "PASS"
    assert by_name["File Index (FTS5)"].status == "PASS"
    assert by_name["Office Tools (Word/PPTX)"].status == "PASS"
    assert by_name["Ollama Connection"].status == "WARN"

    # CLI test
    cli_res = cli_runner.invoke(app, ["selftest"])
    assert cli_res.exit_code == 0, cli_res.output
    clean = re.sub(r"\x1b\[[0-9;]*m", "", cli_res.output)
    assert "Selftest PASSED" in clean


def test_selftest_returns_nonzero_on_failed_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deliberately broken check causes `selftest` to report FAIL and exit non-zero."""
    _setup_spark(tmp_path, monkeypatch)

    def _broken_safety() -> tuple[str, str]:
        raise RuntimeError("Simulated classifier corruption")

    rep = asyncio.run(
        run_selftest(checks_override={"Safety Classifier": _broken_safety})
    )
    assert rep.passed is False
    by_name = {c.name: c for c in rep.checks}
    assert by_name["Safety Classifier"].status == "FAIL"
    assert "Simulated classifier corruption" in by_name["Safety Classifier"].details

    # CLI exits 1 when any check fails
    monkeypatch.setattr("spark_cli.selftest._check_safety_classifier", _broken_safety)
    cli_fail = cli_runner.invoke(app, ["selftest"])
    assert cli_fail.exit_code == 1
    assert "Selftest FAILED" in re.sub(r"\x1b\[[0-9;]*m", "", cli_fail.output)


def test_doctor_reports_model_safety_allowlist_schedule_plugins_and_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify new Stage 10B health rows appear in `spark doctor` output."""
    _setup_spark(tmp_path, monkeypatch)
    res = cli_runner.invoke(app, ["doctor"], env={"COLUMNS": "160"})
    clean = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    for label in (
        "Active / Tuned Model",
        "Safety Mode",
        "Allowlisted Folders",
        "Schedules Installed",
        "Plugins Enabled",
        "~/.spark Disk Use",
    ):
        assert label in clean, f"Missing doctor row: {label}"
