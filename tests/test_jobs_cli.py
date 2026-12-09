"""Tests for Stage 12C: spark bg, /jobs UI, status bar badges, notifications, parallel mock end-to-end, and PTY smoke."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import time
from typing import Any, Optional
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.jobs import (
    BackgroundJobRunner,
    Job,
    JobManager,
    append_job_step_log,
    build_jobs_table,
    watch_jobs_live,
)
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.ui.session import InteractiveSession

cli_runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


class FakeParallelPageProvider(BaseProvider):
    """Fake provider completing mock-page tasks in ~2 steps cleanly."""

    @property
    def name(self) -> str:
        return "fake-parallel"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return "ok"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        temperature: float = 0.1,
        **kwargs: Any,
    ) -> str:
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        low = prompt.lower()
        props = json_schema.get("properties", {}) if json_schema else {}
        if "subgoals" in props:
            return json.dumps({"subgoals": ["Complete mock page task"]})
        if "complete" in props or "goal_complete" in props:
            return json.dumps({"complete": True, "goal_complete": True, "reason": "Verified"})

        last_sec = low.split("last actions:")[-1].split("page:")[0] if "last actions:" in low else ""
        if "/form" in low:
            m_inp = re.search(r"\[(\d+)\]\s+textbox[^\n]*Name", prompt, re.I)
            if m_inp and "typing" not in last_sec and "✓filled" not in low:
                return json.dumps({"action": "type", "id": int(m_inp.group(1)), "text": "Mock User", "clear": True, "submit": False})
        else:
            m_btn = re.search(r"\[(\d+)\]\s+button", prompt, re.I)
            if m_btn and "clicking" not in last_sec:
                return json.dumps({"action": "click", "id": int(m_btn.group(1))})
        return json.dumps({"action": "finish", "success": True, "result": "Parallel mock task done"})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


def test_cli_bg_returns_immediately_and_jobs_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark bg` queues immediately; `spark jobs`, `show`, `pause`, `cancel`, `clear` operate cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    t0 = time.monotonic()
    with patch("spark_cli.jobs.spawn_detached_jobs_worker") as mock_spawn:
        res1 = cli_runner.invoke(
            app,
            ["bg", "Scrape table", "--recipe", "data-scraper", "--arg", "url=https://example.org", "--url", "https://example.org"],
        )
        elapsed = time.monotonic() - t0
    assert res1.exit_code == 0
    assert elapsed < 3.0
    assert "Queued background job:" in res1.stdout
    mock_spawn.assert_called_once()

    m_id = re.search(r"(job_[0-9a-f]{8})", res1.stdout)
    assert m_id is not None
    jid1 = m_id.group(1)

    res_jobs = cli_runner.invoke(app, ["jobs"])
    assert res_jobs.exit_code == 0
    assert jid1 in res_jobs.stdout
    collapsed_jobs = " ".join(_strip_ansi(res_jobs.stdout).replace("│", " ").split())
    assert "Scrape table" in collapsed_jobs

    append_job_step_log(jid1, "Step 1: queued test log")
    res_show = cli_runner.invoke(app, ["jobs", "show", jid1])
    assert res_show.exit_code == 0
    assert "Step 1: queued test log" in res_show.stdout

    res_pause = cli_runner.invoke(app, ["jobs", "pause", jid1])
    assert res_pause.exit_code == 0
    res_cancel = cli_runner.invoke(app, ["jobs", "cancel", jid1])
    assert res_cancel.exit_code == 0

    # Add a queued job that stays queued when clear runs
    res2 = cli_runner.invoke(app, ["bg", "Keep queued task", "--no-start"])
    jid2 = re.search(r"(job_[0-9a-f]{8})", res2.stdout).group(1)  # type: ignore[union-attr]

    res_clr = cli_runner.invoke(app, ["jobs", "clear"])
    assert res_clr.exit_code == 0
    assert "Cleared 1 finished" in _strip_ansi(res_clr.stdout)

    res_after = cli_runner.invoke(app, ["jobs"])
    assert jid1 not in res_after.stdout
    assert jid2 in res_after.stdout


def test_session_bg_ampersand_jobs_table_watch_and_toolbar_status_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/bg`, `&` shorthand, `/jobs`, `/job`, `/pause`, `/cancel`, `/jobs clear`, watch & toolbar alert work cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    buf = StringIO()
    con = Console(file=buf, width=120, no_color=True)
    sess = InteractiveSession(console=con, config=SparkConfig(max_workers=2))

    async def hold_runner(job: Job, _adapter: Any, mgr: JobManager) -> dict[str, Any]:
        for _ in range(30):
            await mgr.wait_if_paused(job.id)
            await asyncio.sleep(0.05)
        return {"success": True, "result": "ok"}

    sess._bg_runner = BackgroundJobRunner(config=SparkConfig(max_workers=2), console=con, runner_fn=hold_runner)
    try:
        assert sess.handle_line("summarize mock page &") is True
        assert sess.handle_line("/bg visit second page") is True
        out = buf.getvalue()
        jids = re.findall(r"job_[0-9a-f]{8}", out)
        assert len(jids) >= 2

        time.sleep(0.1)
        # Put 1 job into waiting-for-you and keep 1 running to verify exact status bar format
        j_list = sess._bg_runner.list_jobs()
        assert len(j_list) == 2
        j_list[0].status = "running"
        j_list[1].status = "running"
        j_extra = sess._bg_runner.manager.submit("waiting third job")
        j_extra.status = "waiting-for-you"
        j_extra.waiting_reason = "Confirmation needed"

        bar_text = "".join(t[1] for t in sess.render_bottom_toolbar(width=120))
        assert "jobs: 2 running · 1 waiting" in bar_text
        assert "1 need you" in bar_text

        tbl = build_jobs_table(sess._bg_runner.list_jobs())
        headers = [c.header for c in tbl.columns]
        assert headers == ["ID", "Task", "Status", "Current Step", "Elapsed", "Tab", "Waiting Reason"]

        watch_jobs_live(lambda: [Job(id="j1", task="done task", status="done")], console=con, poll_interval=0.01, max_ticks=1)

        assert sess.handle_line("/jobs") is True
        assert sess.handle_line(f"/job {jids[0]}") is True
        assert sess.handle_line(f"/pause {jids[0]}") is True
        assert sess.handle_line(f"/cancel {jids[0]}") is True
        assert sess.handle_line(f"/cancel {jids[1]}") is True
        assert sess.handle_line(f"/cancel {j_extra.id}") is True
        assert sess.handle_line("/jobs clear") is True
        assert len(sess._bg_runner.list_jobs()) == 0
    finally:
        sess._bg_runner.shutdown()


def test_doctor_and_status_show_jobs_limits_and_notifications_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark status` and `spark doctor` show background job limits; notifications fire on done/fail/needs-human."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    res_st = cli_runner.invoke(app, ["status"])
    assert res_st.exit_code == 0
    assert "Background jobs:" in res_st.stdout
    assert "max_workers=" in res_st.stdout

    with patch("spark_cli.main._lazy", side_effect=lambda name: (lambda *a, **kw: None) if name == "BrowserSession" else __import__("spark_cli.main", fromlist=[name])):
        pass
    res_doc = cli_runner.invoke(app, ["doctor"])
    assert "Background Jobs" in res_doc.stdout
    assert "max_workers=" in res_doc.stdout

    notifs: list[dict[str, Any]] = []

    async def runner(job: Job, _adapter: Any, _mgr: JobManager) -> dict[str, Any]:
        if "fail" in job.task:
            return {"success": False, "error": "boom"}
        return {"success": True, "result": "finished"}

    async def _run() -> None:
        mgr = JobManager(
            config=SparkConfig(max_workers=2),
            runner_fn=runner,
            free_ram_mb_fn=lambda: 4096,
            notify_fn=lambda task, **kw: notifs.append({"task": task, **kw}),
        )
        mgr.submit("success job")
        mgr.submit("fail job")
        await mgr.wait_until_idle(timeout=10.0)
        await mgr.shutdown()

    asyncio.run(_run())
    assert any(n["task"] == "success job" and n["success"] is True for n in notifs)
    assert any(n["task"] == "fail job" and n["success"] is False for n in notifs)


def test_end_to_end_two_mock_page_jobs_finishing_in_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two real agent jobs execute concurrently on LocalTestServer mock pages using shared BrowserSession + FakeProvider."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    cfg = SparkConfig(
        max_workers=2,
        parallel_model_slots=1,
        headless=True,
        safety_mode="yolo",
        safe_mode=False,
    )
    fake_prov = FakeParallelPageProvider()

    async def _run() -> None:
        with LocalTestServer() as srv:
            mgr = JobManager(
                config=cfg,
                provider=fake_prov,
                fast_provider=fake_prov,
                free_ram_mb_fn=lambda: 4096,
                domain_spacing_s=0.05,
                headless=True,
            )
            j1 = mgr.submit("Fill Name with Mock User on form", url=f"{srv.base_url}/form")
            j2 = mgr.submit("Click button and finish on root", url=f"{srv.base_url}/")
            try:
                await mgr.wait_until_idle(timeout=40.0)
            finally:
                await mgr.shutdown()

            assert mgr.get_job(j1.id).status == "done"
            assert mgr.get_job(j2.id).status == "done"
            assert mgr.get_job(j1.id).tab_id != mgr.get_job(j2.id).tab_id
            assert mgr.model_queue.max_concurrent_seen == 1

    asyncio.run(_run())


def test_pty_smoke_bg_and_jobs_commands(tmp_path: Path) -> None:
    """PTY smoke test driving `/bg`, `/jobs`, `/jobs clear`, and Ctrl+D cleanly in real `spark --no-anim`."""
    pty = pytest.importorskip("pty")
    termios = pytest.importorskip("termios")
    fcntl = pytest.importorskip("fcntl")

    spark_home = tmp_path / ".spark"
    spark_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["SPARK_HOME"] = str(spark_home)
    env["NO_COLOR"] = "1"
    env["TERM"] = "xterm-256color"

    master, slave = pty.openpty()
    try:
        winsize = bytes([32, 0, 120, 0, 0, 0, 0, 0])
        fcntl.ioctl(slave, termios.TIOCSWINSZ, winsize)
    except Exception:
        pass

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "spark_cli.main", "--no-anim"],
        cwd=str(repo_root),
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
    )
    os.close(slave)

    chunks: list[str] = []

    def _wait_for(substr: str, timeout_s: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            r, _, _ = select.select([master], [], [], 0.1)
            if master in r:
                try:
                    data = os.read(master, 4096)
                    if not data:
                        break
                    chunks.append(data.decode("utf-8", errors="replace"))
                except OSError:
                    break
            if substr in _strip_ansi("".join(chunks)):
                return True
        return False

    try:
        assert _wait_for("Type your task", 8.0), f"Prompt did not start: {_strip_ansi(''.join(chunks))!r}"
        os.write(master, b"/bg check status\r")
        if not _wait_for("Queued background job:", 4.0):
            os.write(master, b"\r")
        assert _wait_for("Queued background job:", 6.0), f"Missing /bg confirmation: {_strip_ansi(''.join(chunks))!r}"
        os.write(master, b"/jobs\r")
        if not _wait_for("Spark Background Jobs", 4.0):
            os.write(master, b"\r")
        assert _wait_for("Spark Background Jobs", 6.0), f"Missing /jobs output: {_strip_ansi(''.join(chunks))!r}"
        os.write(master, b"\x04")
        proc.wait(timeout=8)
    finally:
        try:
            os.close(master)
        except OSError:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
