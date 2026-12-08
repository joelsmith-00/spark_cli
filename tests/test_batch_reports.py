"""Tests for Stage 8B batch mode, run history filters, replay, and HTML reports."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from typing import Any, Optional

from PIL import Image
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.actions import ClickAction, FinishAction, GotoAction, TypeAction
from spark_cli.agent.loop import RunResult
from spark_cli.agent.runlog import export_run, list_runs, replay_run
from spark_cli.batch.runner import parse_batch_tasks, parse_col_map, run_batch
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig
from spark_cli.main import app
from spark_cli.queue.engine import load_queue
from spark_cli.reports.html import generate_batch_report, generate_run_report
from spark_cli.safety.audit import log_audit_event

cli_runner = CliRunner()


def _create_fake_run(
    spark_home: Path,
    run_id: str,
    *,
    task: str,
    url: str = "https://example.com",
    success: bool = True,
    started_at: Optional[str] = None,
    steps: Optional[list[dict[str, Any]]] = None,
    with_screenshot: bool = False,
) -> Path:
    rdir = spark_home / "runs" / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    started = started_at or datetime.now().isoformat(timespec="seconds")
    (rdir / "task.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "task": task,
                "url": url,
                "provider": "fake",
                "model": "fake-3b",
                "started_at": started,
                "plan": ["Open URL", "Complete task"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    step_list = steps or []
    if with_screenshot and step_list:
        img = Image.new("RGB", (960, 540), color=(20, 140, 210))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        (rdir / "step_001.jpg").write_bytes(buf.getvalue())
        step_list[0]["screenshot"] = "step_001.jpg"

    (rdir / "steps.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in step_list),
        encoding="utf-8",
    )
    (rdir / "result.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "success": success,
                "result_text": f"Outcome for {task}",
                "steps": len(step_list),
                "final_url": url,
                "files": [],
                "duration_s": 1.25,
                "finished_at": started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return rdir


def test_runs_filters_and_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """spark runs supports --success/--failed, --since, --recipe, --search, and export md/json."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    now = datetime.now()
    old_stamp = (now - timedelta(days=10)).isoformat(timespec="seconds")
    recent_stamp = (now - timedelta(hours=2)).isoformat(timespec="seconds")

    _create_fake_run(
        tmp_path,
        "20261201_000001_old111",
        task="old failing search task",
        success=False,
        started_at=old_stamp,
    )
    _create_fake_run(
        tmp_path,
        "20261204_000002_ok2222",
        task="recipe:google-forms create quiz",
        success=True,
        started_at=recent_stamp,
        steps=[
            {
                "step": 1,
                "action": {"action": "goto", "url": "https://example.com"},
                "result": {"ok": True, "message": "Loaded with " + "sk" + "-abc12345678901234567890"},
                "duration_s": 0.4,
            }
        ],
    )
    log_audit_event(
        "20261204_000002_ok2222",
        "submit form",
        "CAUTION",
        "allowed",
        "Approved in run",
        url="https://example.com",
    )

    assert len(list_runs(success=True)) == 1
    assert len(list_runs(success=False)) == 1
    assert len(list_runs(since="24h")) == 1
    assert len(list_runs(recipe="google-forms")) == 1
    assert len(list_runs(search="quiz")) == 1

    res_fail = cli_runner.invoke(app, ["runs", "--failed"], env={"COLUMNS": "140"})
    assert res_fail.exit_code == 0
    assert "20261201_000001_old111" in res_fail.output
    assert "20261204_000002_ok2222" not in res_fail.output

    res_recipe = cli_runner.invoke(
        app, ["runs", "--recipe", "google-forms", "--since", "24h"], env={"COLUMNS": "140"}
    )
    assert res_recipe.exit_code == 0
    assert "20261204_000002_ok2222" in res_recipe.output

    md_text = export_run("20261204_000002_ok2222", fmt="md")
    assert "# Spark Run `20261204_000002_ok2222`" in md_text
    assert ("sk" + "-abc12345678901234567890") not in md_text
    assert "Safety & Audit Decisions" in md_text

    json_out = tmp_path / "exported.json"
    res_exp = cli_runner.invoke(
        app,
        ["runs", "export", "20261204_000002_ok2222", "--format", "json", "--out", str(json_out)],
    )
    assert res_exp.exit_code == 0
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["run_id"] == "20261204_000002_ok2222"
    assert len(parsed["audit"]) == 1


def test_replay_dry_run_and_live_skips_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spark replay skips typed secrets and replays safe actions through safety."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    with LocalTestServer() as srv:
        form_url = f"{srv.base_url}/form"
        run_id = "20261204_111111_rep001"
        _create_fake_run(
            tmp_path,
            run_id,
            task="fill form safely",
            url=form_url,
            success=True,
            steps=[
                {
                    "step": 1,
                    "action": {"action": "type", "id": 1, "text": "Bob Replay", "label": "Full Name"},
                    "result": {"ok": True, "message": "Typed", "new_url": form_url},
                    "duration_s": 0.2,
                },
                {
                    "step": 2,
                    "action": {"action": "type", "id": 2, "text": "[REDACTED]", "label": "Password"},
                    "result": {"ok": True, "message": "Typed [REDACTED]", "new_url": form_url},
                    "duration_s": 0.2,
                },
            ],
        )

        # CLI --dry-run
        dry_res = cli_runner.invoke(app, ["replay", run_id, "--dry-run"], env={"COLUMNS": "140"})
        assert dry_res.exit_code == 0
        assert "SKIP:" in dry_res.output
        assert "REPLAY" in dry_res.output

        # Live replay against LocalTestServer skips step 2 secret and types Bob Replay into step 1
        async def _live_replay() -> dict[str, Any]:
            cfg = SparkConfig(headless=True)
            buf = StringIO()
            con = Console(file=buf, no_color=True)
            async with BrowserSession(profile="replay_test", headless=True, config=cfg) as sess:
                return await replay_run(run_id, dry_run=False, console=con, session=sess)

        outcome = asyncio.run(_live_replay())
        assert outcome["executed"] >= 2  # goto + type
        assert outcome["skipped"] == 1
        assert outcome["failed"] == 0


def test_html_reports_self_contained_with_thumbnails_and_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTML run and batch reports are offline self-contained, embed base64 thumbnails, and redact secrets."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    assert SparkConfig().auto_report is False

    run_id = "20261204_120000_html01"
    tok_html = "sk" + "-secret1234567890abcdef"
    _create_fake_run(
        tmp_path,
        run_id,
        task=f"Inspect page with {tok_html}",
        url="https://example.com",
        success=True,
        with_screenshot=True,
        steps=[
            {
                "step": 1,
                "action": {"action": "extract", "what": "text"},
                "thought": "Read content",
                "result": {"ok": True, "message": f"Extracted {tok_html} cleanly"},
                "duration_s": 0.5,
            }
        ],
    )
    log_audit_event(run_id, "extract text", "SAFE", "auto", "Safe read")

    report_path = generate_run_report(run_id)
    assert report_path.exists()
    html_text = report_path.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html_text
    assert tok_html not in html_text
    assert "Safety & Audit Decisions" in html_text
    assert "copySummary()" in html_text
    # Zero external script/stylesheet/CDN references
    assert not re.search(r'<script[^>]+src=', html_text, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html_text, re.IGNORECASE)


def test_batch_txt_csv_confirm_stop_on_error_resume_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch mode handles preview cancel, CSV --map, --stop-on-error, resume, and batch HTML report."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    # Sensitive path guard
    with pytest.raises(PermissionError):
        parse_batch_tasks("/etc/passwd")

    txt_file = tmp_path / "tasks.txt"
    txt_file.write_text(
        "# Comment line\nhttps://example.com summarize first page\nsecond task fails\nthird task succeeds\n",
        encoding="utf-8",
    )

    csv_file = tmp_path / "jobs.csv"
    csv_file.write_text(
        "prompt,website\nfirst csv row,https://example.com\nsecond csv row,https://example.org\n",
        encoding="utf-8",
    )
    parsed_csv = parse_batch_tasks(
        csv_file, col_map=parse_col_map(["task=prompt,url=website"])
    )
    assert len(parsed_csv) == 2
    assert parsed_csv[0]["task"] == "first csv row"
    assert parsed_csv[0]["url"] == "https://example.com"

    call_log: list[str] = []
    fail_second = {"should_fail": True}

    async def _fake_run_task(**kwargs: Any) -> RunResult:
        t = str(kwargs.get("task", ""))
        call_log.append(t)
        if "second" in t and fail_second["should_fail"]:
            return RunResult(
                success=False,
                result_text="Simulated task failure",
                steps=1,
                run_id="20261204_fail01",
            )
        return RunResult(
            success=True,
            result_text=f"Completed {t}",
            steps=1,
            final_url=kwargs.get("url"),
            run_id=f"run_{len(call_log)}",
        )

    monkeypatch.setattr("spark_cli.batch.runner.run_task", _fake_run_task)

    # 1. Declining confirmation runs 0 tasks
    buf = StringIO()
    con = Console(file=buf, no_color=True, width=120)
    cancelled_q = asyncio.run(
        run_batch(
            txt_file,
            yes=False,
            console=con,
            no_dashboard=True,
            no_recipe=True,
            input_fn=lambda _: "n",
        )
    )
    assert cancelled_q.status == "cancelled"
    assert call_log == []

    # 2. Running with --yes and --stop-on-error stops after task 2 fails
    stopped_q = asyncio.run(
        run_batch(
            txt_file,
            yes=True,
            stop_on_error=True,
            console=con,
            no_dashboard=True,
            no_recipe=True,
        )
    )
    assert stopped_q.status == "stopped"
    assert stopped_q.jobs[0].status == "done"
    assert stopped_q.jobs[1].status == "failed"
    assert stopped_q.jobs[2].status == "pending"
    assert len(call_log) == 2

    # 3. Resuming via CLI completes remaining pending job without re-running task 1
    fail_second["should_fail"] = False
    res_resume = cli_runner.invoke(
        app, ["batch", "resume", stopped_q.queue_id, "--no-dashboard"], env={"COLUMNS": "140"}
    )
    assert res_resume.exit_code == 0
    reloaded = load_queue(stopped_q.queue_id)
    assert reloaded.status == "completed"
    assert reloaded.jobs[2].status == "done"

    # 4. Generate self-contained batch HTML report via CLI
    rep_res = cli_runner.invoke(app, ["report", "--batch", stopped_q.queue_id])
    assert rep_res.exit_code == 0
    batch_html = tmp_path / "reports" / f"batch_{stopped_q.queue_id}.html"
    assert batch_html.exists()
    assert "Spark CLI Batch Report" in batch_html.read_text(encoding="utf-8")
