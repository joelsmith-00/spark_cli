"""Tests for Stage 10A: full-repo hygiene/privacy/secret audit and quick eval suite."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
import subprocess

from typer.testing import CliRunner

from spark_cli.audit_repo import audit_repository
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.main import app
from spark_cli.train.eval import run_eval
from tests.test_eval import FakeBenchmarkProvider

cli_runner = CliRunner()


def test_audit_detects_planted_secrets_pii_large_stray_and_passes_clean(tmp_path: Path) -> None:
    """Verify `audit_repository` flags secrets, personal strings, >2MB files, stray files, and passes when clean."""
    repo = tmp_path / "clean_repo"
    repo.mkdir()
    (repo / "app.py").write_text("print('hello clean repo')\n", encoding="utf-8")

    rep_clean = audit_repository(repo, include_history=False)
    assert rep_clean.passed is True
    assert rep_clean.tree_findings == []

    # Plant secret, personal token, large >2MB sparse file, and stray '=10.0.0'
    (repo / "leak.py").write_text(
        f"KEY = {'ghp' + '_FAKE998877665544'!r}\nURL = {'canva.com/' + 'design/TESTID'!r}\n",
        encoding="utf-8",
    )
    (repo / "=10.0.0").write_text("", encoding="utf-8")
    big = repo / "weights.bin"
    with big.open("wb") as fh:
        fh.truncate(3 * 1024 * 1024)

    rep_dirty = audit_repository(
        repo,
        include_history=False,
        extra_privacy_terms=("SensitiveProjectAlpha",),
    )
    assert rep_dirty.passed is False
    cats = {f.category for f in rep_dirty.tree_findings}
    assert "secret:github_token" in cats
    assert "privacy:private_canva_link" in cats
    assert "stray_file" in cats
    assert "large_file" in cats

    # CLI check on poisoned vs clean repo
    res_bad = cli_runner.invoke(app, ["audit-repo", "--path", str(repo), "--no-history"])
    assert res_bad.exit_code == 1
    assert "FAIL" in re.sub(r"\x1b\[[0-9;]*m", "", res_bad.output)

    (repo / "leak.py").unlink()
    (repo / "=10.0.0").unlink()
    big.unlink()

    res_ok = cli_runner.invoke(app, ["audit-repo", "--path", str(repo), "--no-history"])
    assert res_ok.exit_code == 0, res_ok.output
    assert "PASS" in re.sub(r"\x1b\[[0-9;]*m", "", res_ok.output)


def test_live_workspace_audit_and_quick_eval_suite(tmp_path: Path, monkeypatch) -> None:
    """Verify current Spark repository working tree passes `audit_repository` and `quick` eval runs 6 tasks cleanly."""
    repo_root = Path(__file__).resolve().parent.parent
    live_rep = audit_repository(repo_root, include_history=False)
    assert live_rep.passed is True, f"Tree findings: {live_rep.tree_findings}"

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    cfg = load_config()
    prov = FakeBenchmarkProvider()

    quick_rep = asyncio.run(
        run_eval("fake-quick", suite="quick", provider=prov, config=cfg, save_report=False)
    )
    assert quick_rep.suite == "quick"
    assert quick_rep.total_tasks == 6
    assert quick_rep.passed_tasks >= 5

    limited_rep = asyncio.run(
        run_eval("fake-lim", suite="quick", limit=2, provider=prov, config=cfg, save_report=False)
    )
    assert limited_rep.total_tasks == 2
