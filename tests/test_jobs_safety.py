"""Tests for Stage 12B: safe parallel execution (confirmation queue, needs-human, STOP, rate limits, audit)."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
import time
from typing import Any, Optional

import pytest
from rich.console import Console

from spark_cli.agent.actions import ClickAction
from spark_cli.agent.snapshot import Snapshot, SnapshotElement
from spark_cli.browser.handoff import wait_for_human
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.jobs import (
    DomainRateLimiter,
    Job,
    JobManager,
    RateLimitBlockedError,
    TabBrowserAdapter,
    append_job_step_log,
    confirm_ctrl_c_stop_all,
    detect_rate_limit_or_block,
    is_exclusive_job,
    read_job_step_log,
)
from spark_cli.safety.audit import clear_stop_file, read_audit_log, write_stop_file
from spark_cli.safety.confirm import (
    UnattendedApprovalRequired,
    ask_action_confirmation,
    reset_unattended_guard,
    set_unattended_guard,
)
from spark_cli.safety.risk import Risk, RiskLevel


def test_confirmation_queue_serializes_prompts_with_job_id_and_default_no_isolates_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent jobs requesting confirmation prompt one at a time with job_id; NO refuses only that action."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    prompts_seen: list[str] = []
    console_buf = StringIO()
    con = Console(file=console_buf, width=110, no_color=True)

    def _fake_input(prompt_str: str) -> str:
        prompts_seen.append(prompt_str)
        # Delay slightly while holding lock so second job must wait behind ConfirmationQueue
        time.sleep(0.08)
        # First job gets "n", second gets "y"
        return "n" if len(prompts_seen) == 1 else "y"

    cfg = SparkConfig(max_workers=2)
    snap = Snapshot(
        title="Mock",
        url="https://example.org/app",
        elements=[SnapshotElement(id=1, tag="button", role="button", label="Submit")],
    )
    risk = Risk(level=RiskLevel.CAUTION, kind="form_submit", reason="Submit button", element_label="Submit")
    act = ClickAction(id=1)

    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], _mgr: JobManager) -> dict[str, Any]:
        choice = await asyncio.to_thread(
            ask_action_confirmation,
            risk,
            act,
            snap,
            task=job.task,
            url=snap.url,
        )
        if choice == "n":
            return {"success": False, "error": "Action refused by user (only this action)"}
        return {"success": True, "result": "Confirmed & finished"}

    async def _run() -> None:
        mgr = JobManager(
            config=cfg,
            runner_fn=runner,
            free_ram_mb_fn=lambda: 4096,
            confirm_input_fn=_fake_input,
            console=con,
        )
        j1 = mgr.submit("first confirmation task", domain="a.example")
        j2 = mgr.submit("second confirmation task", domain="b.example")
        await mgr.wait_until_idle(timeout=15.0)
        await mgr.shutdown()

        assert mgr.confirmation_queue.max_concurrent_prompts == 1
        out = console_buf.getvalue()
        assert j1.id in out and j2.id in out
        statuses = {mgr.get_job(j1.id).status, mgr.get_job(j2.id).status}
        assert statuses == {"failed", "done"}

        # Audit entries carry respective job_ids cleanly
        a1 = read_audit_log(job_id=j1.id)
        a2 = read_audit_log(job_id=j2.id)
        assert len(a1) >= 1 and a1[0]["job_id"] == j1.id
        assert len(a2) >= 1 and a2[0]["job_id"] == j2.id

    asyncio.run(_run())


def test_needs_human_pauses_one_job_and_notifies_without_blocking_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Needs-human pauses job A and sends desktop notification while job B finishes unaffected; /resume resumes A."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    notifs: list[dict[str, Any]] = []

    def _mock_notify(task: str, **kw: Any) -> None:
        notifs.append({"task": task, **kw})

    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], mgr: JobManager) -> dict[str, Any]:
        if "login" in job.task:
            # Triggers job handoff hook -> status='paused' + notification, suspends until resume_job
            await wait_for_human(object(), "login")  # type: ignore[arg-type]
            append_job_step_log(job.id, "Completed after resume")
            return {"success": True, "result": "Logged in and done"}
        append_job_step_log(job.id, "Fast sibling step")
        return {"success": True, "result": "Sibling done"}

    async def _run() -> None:
        mgr = JobManager(
            config=SparkConfig(max_workers=2),
            runner_fn=runner,
            free_ram_mb_fn=lambda: 4096,
            notify_fn=_mock_notify,
        )
        ja = mgr.submit("needs login task", domain="a.example")
        jb = mgr.submit("sibling quick task", domain="b.example")

        # wait_until_idle finishes jb while ja remains paused cleanly
        await mgr.wait_until_idle(timeout=10.0)
        assert mgr.get_job(jb.id).status == "done"
        assert mgr.get_job(ja.id).status == "paused"
        assert "needs human" in (mgr.get_job(ja.id).waiting_reason or "")
        assert any(n.get("needs_human") is True for n in notifs)

        # Resume paused job A and confirm completion
        assert await mgr.resume_job(ja.id) is True
        await mgr.wait_until_idle(timeout=10.0)
        assert mgr.get_job(ja.id).status == "done"

        # Per-job step logs are strictly separated
        la = "\n".join(read_job_step_log(ja.id))
        lb = "\n".join(read_job_step_log(jb.id))
        assert "Completed after resume" in la and "Fast sibling step" not in la
        assert "Fast sibling step" in lb and "Completed after resume" not in lb
        await mgr.shutdown()

    asyncio.run(_run())


def test_stop_switch_stops_all_and_ctrl_c_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """~/.spark/STOP cancels all running/queued jobs cleanly; Ctrl+C helper defaults N."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    clear_stop_file()

    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], mgr: JobManager) -> dict[str, Any]:
        for _ in range(40):
            await mgr.wait_if_paused(job.id)
            await asyncio.sleep(0.05)
        return {"success": True, "result": "ok"}

    async def _run() -> None:
        mgr = JobManager(config=SparkConfig(max_workers=2), runner_fn=runner, free_ram_mb_fn=lambda: 4096)
        j1 = mgr.submit("long task 1")
        j2 = mgr.submit("long task 2")
        j3 = mgr.submit("queued task 3")
        await mgr.dispatch_ready()
        await asyncio.sleep(0.06)

        assert confirm_ctrl_c_stop_all(mgr, input_fn=lambda _p: "") is False
        assert confirm_ctrl_c_stop_all(mgr, input_fn=lambda _p: "y") is True

        write_stop_file("test kill switch")
        try:
            await mgr.wait_until_idle(timeout=10.0)
        finally:
            clear_stop_file()

        for jid in (j1.id, j2.id, j3.id):
            assert mgr.get_job(jid).status == "cancelled"
        await mgr.shutdown()

    asyncio.run(_run())


def test_domain_spacing_global_cap_and_rate_limit_stop_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-domain spacing >= 1s and global actions/min enforced; rate-limit block stops only that job."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    # Deterministic virtual clock check for DomainRateLimiter
    now_t = {"v": 100.0}
    limiter = DomainRateLimiter(domain_spacing_s=1.0, actions_per_minute=3, clock_fn=lambda: now_t["v"])
    assert limiter.reserve_delay("example.com") == 0.0
    # Same domain immediate call must wait >= 1.0s
    assert pytest.approx(limiter.reserve_delay("example.com"), abs=1e-6) == 1.0
    # Different domain at t=100.0 gets 0.0 delay (3rd action in 60s window)
    assert limiter.reserve_delay("other.org") == 0.0
    # 4th global action must wait until oldest (100.0) + 60.0 = 160.0
    assert pytest.approx(limiter.reserve_delay("third.net"), abs=1e-6) == 60.0

    # Rate limit / block detection
    assert detect_rate_limit_or_block("https://x.test", "Too many requests - slow down") is not None
    assert detect_rate_limit_or_block("https://x.test", "Normal page", status_code=429) is not None
    assert detect_rate_limit_or_block("https://x.test", "Hello world") is None

    # Blocking one job stops ONLY that job while sibling succeeds
    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], mgr: JobManager) -> dict[str, Any]:
        await mgr.rate_limiter.wait_turn(job.domain)
        if "blocked" in job.task:
            raise RateLimitBlockedError("HTTP 429 Too Many Requests")
        return {"success": True, "result": "ok"}

    async def _run() -> None:
        mgr = JobManager(
            config=SparkConfig(max_workers=2),
            runner_fn=runner,
            free_ram_mb_fn=lambda: 4096,
            domain_spacing_s=0.05,
        )
        jb = mgr.submit("blocked site job", domain="x.test")
        jg = mgr.submit("good site job", domain="y.test")
        await mgr.wait_until_idle(timeout=10.0)
        assert mgr.get_job(jb.id).status == "failed"
        assert mgr.get_job(jb.id).waiting_reason == "rate limit / block detected"
        assert mgr.get_job(jg.id).status == "done"
        assert len(read_audit_log(job_id=jb.id, risk="BLOCKED")) >= 1
        await mgr.shutdown()

    asyncio.run(_run())


def test_unattended_guard_and_exclusive_dangerous_rules_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unattended guard denies CAUTION/DANGEROUS; DANGEROUS/gmail-send-files remain exclusive."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    tok = set_unattended_guard(["read_only"])
    try:
        with pytest.raises(UnattendedApprovalRequired):
            ask_action_confirmation(
                Risk(level=RiskLevel.DANGEROUS, kind="send_mail", reason="Send email"),
                ClickAction(id=1),
            )
    finally:
        reset_unattended_guard(tok)

    assert is_exclusive_job("send", recipe="gmail-send-files") is True
    assert is_exclusive_job("dangerous task", risk_level=RiskLevel.DANGEROUS) is True
    assert is_exclusive_job("summarize", recipe="page-summarizer") is False
