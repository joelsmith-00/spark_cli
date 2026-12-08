"""Tests for Stage 8G-2: gmail-send-files safety, validation, dedupe, Compose verification, and queue stops."""

from __future__ import annotations

import asyncio
import csv
from datetime import date
from io import StringIO
import json
from pathlib import Path
import re
from typing import Any, Optional

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.runlog import build_replay_plan, replay_run
from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, get_spark_home, load_config
from spark_cli.mail.sender import (
    assert_gmail_send_interactive,
    plan_send_files_queue,
    prompt_typed_count_confirmation,
    send_files_via_gmail,
    validate_recipient_email,
)
from spark_cli.main import app
from spark_cli.safety.audit import read_audit_log
from spark_cli.safety.confirm import reset_unattended_guard, set_unattended_guard
from spark_cli.safety.paths import add_allowed_root
from spark_cli.schedule.scheduler import add_schedule

cli_runner = CliRunner()


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    with LocalTestServer() as srv:
        yield srv


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    folder = tmp_path / "sendbox"
    folder.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(folder))
    return folder


def test_validation_limits_executables_exclusions_and_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce allowlist, recipient syntax & 25-recipient cap, 25 MB cap, executable block, typed confirm, and unattended/yolo/schedule/replay refusals."""
    folder = _setup_env(tmp_path, monkeypatch)
    cfg = load_config()

    # Recipient syntax validation
    assert validate_recipient_email("Alice.Test@Example.ORG ") == "alice.test@example.org"
    with pytest.raises(ValueError):
        validate_recipient_email("not-an-email")
    with pytest.raises(ValueError):
        validate_recipient_email("bad\n@example.com")

    # Outside allowlist refused
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "doc.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(PermissionError):
        asyncio.run(plan_send_files_queue(outside, to="alice@example.com", config=cfg))

    # Executable, hidden, and >25 MB checks
    (folder / "notes.txt").write_text("hello world", encoding="utf-8")
    (folder / ".hidden.txt").write_text("secret", encoding="utf-8")
    (folder / "tool.exe").write_bytes(b"MZbinary")
    (folder / "disguised.pdf").write_bytes(b"\x7fELFnotpdf")
    plan = asyncio.run(plan_send_files_queue(folder, to="alice@example.com", config=cfg))
    assert len(plan.items) == 1
    assert Path(plan.items[0].files[0]).name == "notes.txt"
    skipped_names = {name for name, _ in plan.skipped_files}
    assert ".hidden.txt" in skipped_names
    assert "tool.exe" in skipped_names
    assert "disguised.pdf" in skipped_names

    # >25 MB file refused
    big = folder / "huge.txt"
    with big.open("wb") as fh:
        fh.truncate(26 * 1024 * 1024)
    with pytest.raises(ValueError, match="25 MB"):
        asyncio.run(plan_send_files_queue(folder, to="alice@example.com", config=cfg))
    big.unlink()

    # >25 distinct recipients refused unless --max-recipients increased
    map_file = folder / "recipients.csv"
    with map_file.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "recipient"])
        for i in range(26):
            p = folder / f"item_{i:02d}.txt"
            p.write_text(f"payload {i}", encoding="utf-8")
            w.writerow([p.name, f"user{i:02d}@example.com"])
    with pytest.raises(ValueError, match="25"):
        asyncio.run(plan_send_files_queue(folder, map_csv=map_file, config=cfg))
    plan_over = asyncio.run(
        plan_send_files_queue(folder, map_csv=map_file, max_recipients=30, config=cfg)
    )
    assert len(plan_over.distinct_recipients) == 26

    # Typed confirmation must match exact count
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=120)
    assert not prompt_typed_count_confirmation(3, console=con, input_fn=lambda _p: "y")
    assert not prompt_typed_count_confirmation(3, console=con, input_fn=lambda _p: "2")
    assert prompt_typed_count_confirmation(3, console=con, input_fn=lambda _p: "3")

    # --yolo, unattended context, schedule, and replay must all refuse
    with pytest.raises(PermissionError, match="yolo"):
        assert_gmail_send_interactive(yolo=True, config=cfg)

    tok = set_unattended_guard(frozenset(["click"]))
    try:
        with pytest.raises(PermissionError, match="unattended"):
            assert_gmail_send_interactive(config=cfg)
    finally:
        reset_unattended_guard(tok)

    with pytest.raises(PermissionError, match="gmail-send-files"):
        add_schedule(
            "0 9 * * *",
            "spark mail send-files ./sendbox --to a@example.com",
            recipe="gmail-send-files",
        )

    runs_dir = get_spark_home() / "runs" / "20261208_fake"
    runs_dir.mkdir(parents=True, exist_ok=True)
    task_meta = {
        "run_id": "20261208_fake",
        "task": "spark mail send-files ./sendbox --to alice@example.com",
        "recipe": "gmail-send-files",
        "started_at": "2026-12-08T10:00:00",
    }
    (runs_dir / "task.json").write_text(json.dumps(task_meta), encoding="utf-8")
    with pytest.raises(PermissionError, match="replay"):
        build_replay_plan(runs_dir.name)
    with pytest.raises(PermissionError, match="replay"):
        asyncio.run(replay_run(runs_dir.name, console=con))

    # Dry-run CLI does not open browser or send anything
    res_dry = cli_runner.invoke(
        app,
        ["mail", "send-files", str(folder), "--to", "alice@example.com", "--dry-run"],
    )
    assert res_dry.exit_code == 0, res_dry.output
    clean_dry_out = re.sub(r"\x1b\[[0-9;]*m", "", res_dry.output)
    assert "Dry run complete: 0 emails sent" in clean_dry_out

    # Guarded --test CLI without SPARK_LIVE_TEST=1 and without SPARK_TEST_EMAIL
    monkeypatch.delenv("SPARK_LIVE_TEST", raising=False)
    res_guard = cli_runner.invoke(app, ["mail", "send-files", "--test"])
    assert res_guard.exit_code == 1
    assert "SPARK_LIVE_TEST=1" in re.sub(r"\x1b\[[0-9;]*m", "", res_guard.output)

    monkeypatch.setenv("SPARK_LIVE_TEST", "1")
    monkeypatch.delenv("SPARK_TEST_EMAIL", raising=False)
    res_no_email = cli_runner.invoke(app, ["mail", "send-files", "--test"])
    assert res_no_email.exit_code == 1
    assert "SPARK_TEST_EMAIL" in re.sub(r"\x1b\[[0-9;]*m", "", res_no_email.output)


def test_mock_gmail_compose_send_dedupe_bundle_draft_and_stops(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise sequential send, field verification, pause timing, dedupe, --bundle, --draft, --map, CSV log, limit & captcha stops."""
    folder = _setup_env(tmp_path, monkeypatch)
    test_server.reset_mock_form()
    cfg = load_config()
    compose_url = f"{test_server.base_url}/mail/compose"

    (folder / "alpha.txt").write_text("Alpha file contents", encoding="utf-8")
    (folder / "beta.txt").write_text("Beta file contents", encoding="utf-8")
    map_dir = tmp_path / "maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(map_dir))
    map_csv = map_dir / "map.csv"
    map_csv.write_text("file,recipient\nalpha.txt,bob@example.com\nbeta.txt,bob@example.com\n", encoding="utf-8")

    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    recorded_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    async def _run_browser_cases() -> dict[str, Any]:
        async with BrowserSession(headless=True, downloads_dir=cfg.downloads_dir, config=cfg) as sess:
            # 1. Sequential 1-file-per-mail send + 5-10s pause + field verification + dedupe record
            sent_res = await send_files_via_gmail(
                folder,
                session=sess,
                to="alice@example.com",
                subject_template="Attachment: {filename}",
                body_template="Hello {recipient},\nAttached {filename} ({size}).",
                compose_url=compose_url,
                pause_range=(5.0, 10.0),
                config=cfg,
                console=con,
                input_fn=lambda _p: "2",
                sleep_fn=fake_sleep,
            )

            # 2. Second run without --allow-resend skips identical files
            assert sent_res["sent"] == 2, f"Expected 2 sent, got {sent_res}"
            dup_res = await send_files_via_gmail(
                folder,
                session=sess,
                to="alice@example.com",
                compose_url=compose_url,
                pause_range=(0.0, 0.0),
                config=cfg,
                console=con,
                input_fn=lambda _p: "99",
                sleep_fn=fake_sleep,
            )

            # 3. --bundle + --map + --draft + --cc
            draft_res = await send_files_via_gmail(
                folder,
                session=sess,
                map_csv=map_csv,
                cc="manager@example.com",
                bundle=True,
                draft=True,
                compose_url=compose_url,
                pause_range=(0.0, 0.0),
                config=cfg,
                console=con,
                input_fn=lambda _p: "1",
                sleep_fn=fake_sleep,
            )

            # 4. Daily limit stops entire queue immediately (does not proceed to 2nd file)
            limit_res = await send_files_via_gmail(
                folder,
                session=sess,
                to="limit-test@example.com",
                compose_url=f"{compose_url}?mode=limit",
                pause_range=(0.0, 0.0),
                config=cfg,
                console=con,
                input_fn=lambda _p: "2",
                sleep_fn=fake_sleep,
            )

            # 5. Captcha stops entire queue immediately
            captcha_res = await send_files_via_gmail(
                folder,
                session=sess,
                to="captcha-test@example.com",
                compose_url=f"{compose_url}?mode=captcha",
                pause_range=(0.0, 0.0),
                config=cfg,
                console=con,
                input_fn=lambda _p: "2",
                sleep_fn=fake_sleep,
            )

            # 6. "couldn't send" stops queue immediately
            fail_res = await send_files_via_gmail(
                folder,
                session=sess,
                to="fail-test@example.com",
                compose_url=f"{compose_url}?mode=fail",
                pause_range=(0.0, 0.0),
                config=cfg,
                console=con,
                input_fn=lambda _p: "2",
                sleep_fn=fake_sleep,
            )

            return {
                "sent_res": sent_res,
                "dup_res": dup_res,
                "draft_res": draft_res,
                "limit_res": limit_res,
                "captcha_res": captcha_res,
                "fail_res": fail_res,
            }

    outcomes = asyncio.run(_run_browser_cases())

    # Verify sequential send
    assert outcomes["sent_res"]["sent"] == 2
    assert outcomes["sent_res"]["failed"] == 0
    sent_mails = test_server._server._mock_gmail_sent
    assert len(sent_mails) == 2
    assert sent_mails[0]["to"] == "alice@example.com"
    assert sent_mails[0]["files"] == ["alpha.txt"]
    assert sent_mails[1]["files"] == ["beta.txt"]
    assert any(5.0 <= d <= 10.0 for d in recorded_delays)

    # Verify dedupe skipped both
    assert outcomes["dup_res"]["sent"] == 0
    assert outcomes["dup_res"]["skipped_duplicates"] == 2

    # Verify --bundle + --map + --draft + --cc
    assert outcomes["draft_res"]["drafted"] == 1
    assert outcomes["draft_res"]["sent"] == 0
    draft_mails = test_server._server._mock_gmail_drafts
    assert len(draft_mails) == 1
    draft_rec = draft_mails[0]
    assert draft_rec["to"] == "bob@example.com"
    assert draft_rec["cc"] == "manager@example.com"
    assert set(draft_rec["files"]) == {"alpha.txt", "beta.txt"}

    # Verify limit stop halted queue immediately after 1st job
    q_limit = outcomes["limit_res"]["queue"]
    assert q_limit.status == "stopped"
    assert "limit" in (q_limit.stop_reason or "").lower()
    assert q_limit.counts()["failed"] == 1
    assert q_limit.counts()["pending"] == 1

    # Verify captcha stop halted queue immediately
    q_cap = outcomes["captcha_res"]["queue"]
    assert q_cap.status == "stopped"
    assert "captcha" in (q_cap.stop_reason or "").lower()

    # Verify couldn't send halted queue immediately
    q_fail = outcomes["fail_res"]["queue"]
    assert q_fail.status == "stopped"
    assert q_fail.counts()["failed"] == 1
    assert q_fail.counts()["pending"] == 1

    # Verify result CSV written with NO mail body content
    csv_path = get_spark_home() / "outputs" / "mail" / f"{date.today().isoformat()}.csv"
    assert csv_path.exists()
    csv_raw = csv_path.read_text(encoding="utf-8")
    assert "alpha.txt" in csv_raw
    assert "alice@example.com" in csv_raw
    assert "Alpha file contents" not in csv_raw
    assert "Attached alpha.txt" not in csv_raw

    # Verify DANGEROUS audit entries recorded without mail body
    audit_entries = read_audit_log(limit=50)
    assert any(
        str(e.get("action", "")).startswith("send(") and e.get("risk_level") == "DANGEROUS"
        for e in audit_entries
    )
    assert not any(
        "Attached alpha.txt" in " ".join(str(v) for v in e.values())
        for e in audit_entries
    )
