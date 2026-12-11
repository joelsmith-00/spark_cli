"""Tests for Stage 13F-2: multitasking verify checks (#17-#20) and status.json -> /status 14-day integration."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.cleanup import record_created_item
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.main import app
from spark_cli.status import (
    collect_offline_status,
    get_status_json_path,
    render_status_report,
)
from spark_cli.verify_all import (
    VerifyCheckResult,
    _check_17_jobs_mock,
    _check_18_jobs_real,
    _check_19_jobs_exclusive,
    _check_20_cleanup_list,
    _persist_verify_results_to_status_json,
)
from tests.test_verify_all import FakeVerifyProvider

cli_runner = CliRunner()


def test_checks_17_to_20_multitasking_exclusive_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify checks #17-#20 assert done statuses, distinct tabs, queue waits, STOP, exclusive refusal, and cleanup counts."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(provider="ollama", headless=True, max_workers=2, parallel_model_slots=1)
    prov = FakeVerifyProvider()
    con = Console(file=StringIO(), width=120, no_color=True)

    record_created_item(
        item_type="google-form",
        title="Spark Test - Form Sample",
        edit_url="https://example.invalid/forms/d/mock1/edit",
        run_id="r_test_1",
    )

    with LocalTestServer() as srv:
        ctx = {
            "cfg": cfg,
            "provider": prov,
            "console": con,
            "urls": {
                "jobs_real_1": f"{srv.base_url}/",
                "jobs_real_2": f"{srv.base_url.replace('127.0.0.1', 'localhost')}/scrape",
            },
        }
        r17 = asyncio.run(_check_17_jobs_mock(ctx))
        assert r17.status == "PASS", r17
        assert "distinct tabs" in r17.reason
        assert "queue wait=" in r17.reason

        r18 = asyncio.run(_check_18_jobs_real(ctx))
        assert r18.status == "PASS", r18
        assert "2 parallel summaries done" in r18.reason

    r19 = asyncio.run(_check_19_jobs_exclusive({"cfg": cfg, "console": con}))
    assert r19.status == "PASS", r19

    r20 = asyncio.run(_check_20_cleanup_list({"cfg": cfg, "console": con}))
    assert r20.status == "PASS", r20
    assert "1 tracked item(s) (1 form(s), 0 doc(s))" in r20.reason
    # Cleanup check safe_reason carries counts only, never item URLs/titles
    assert "example.invalid" not in r20.safe_reason
    assert "Sample" not in r20.safe_reason


def test_status_json_shows_verified_date_within_14_days_and_expires_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify-all PASS persists verified date to status.json; /status shows `✔ OK (verified <date>)` <=14d and reverts >14d."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(provider="ollama", headless=True)

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    sample_results = [
        VerifyCheckResult(
            num=1,
            id="local-model",
            title="Local model (Ollama)",
            status="PASS",
            reason="qwen2.5:3b-instruct: 10.5 tok/s",
            safe_reason="qwen2.5:3b-instruct: 10.5 tok/s",
        ),
        VerifyCheckResult(
            num=5,
            id="google-form",
            title="Google Form (REAL create)",
            status="PASS",
            reason="Created & verified 3 Qs",
            safe_reason="Created & verified 3-question Google Form",
        ),
        VerifyCheckResult(
            num=7,
            id="classroom",
            title="Classroom (REAL read-only)",
            status="PASS",
            reason="Private Course Name -> secret.pdf",
            safe_reason="Scanned 5 courses/2 items & verified 2p PDF",
        ),
        VerifyCheckResult(
            num=16,
            id="gmail-send",
            title="Gmail send (manual only)",
            status="MANUAL",
            reason="manual",
            safe_reason="manual: never auto-tested",
        ),
    ]

    with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
        _persist_verify_results_to_status_json(sample_results, cfg)
        raw_st = get_status_json_path().read_text(encoding="utf-8")
        assert "Private Course Name" not in raw_st

        rep = collect_offline_status(cfg)

    by_id = {f.id: f for f in rep.features}
    assert by_id["google-forms"].state == "ok"
    assert by_id["classroom-downloader"].state == "ok"
    assert by_id["local-model"].last_live_checked is not None
    assert by_id["gmail-send"].summary == "manual: never auto-tested"

    buf = StringIO()
    render_status_report(rep, console=Console(file=buf, width=130, no_color=True))
    table_txt = buf.getvalue()
    assert f"✔ OK (verified {today_str})" in table_txt
    assert "⚠ Unverified live" in table_txt  # unverified web features (e.g. docs/gmail-read) remain unverified
    assert "manual: never auto-tested" in table_txt

    # Expire google-forms older than 14 days -> must revert back to offline `unverified`
    stale_iso = (datetime.now(timezone.utc) - timedelta(days=15)).isoformat(timespec="seconds")
    st_json = json.loads(get_status_json_path().read_text(encoding="utf-8"))
    st_json["live"]["google-forms"]["last_live_checked"] = stale_iso
    get_status_json_path().write_text(json.dumps(st_json, indent=2), encoding="utf-8")

    with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
        rep_stale = collect_offline_status(cfg)
    by_stale = {f.id: f for f in rep_stale.features}
    assert by_stale["google-forms"].state != "ok"
