"""Tests for Part 7.5B resumable job queue engine, CLI commands, and dashboard queue view."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home
from spark_cli.main import app
from spark_cli.queue import (
    Job,
    JobQueue,
    cancel_queue,
    create_queue,
    get_queue_json_path,
    list_queues,
    load_queue,
    reset_failed_jobs,
    run_queue,
    save_queue,
)
from spark_cli.safety.audit import clear_stop_file, write_stop_file
from spark_cli.ui.dashboard import SparkDashboard

runner = CliRunner()


def _prep_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    clear_stop_file()


def test_crash_and_resume_skips_done_and_runs_strictly_sequentially(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated mid-queue crash preserves done jobs and never repeats them on resume."""
    _prep_home(tmp_path, monkeypatch)
    q = create_queue(
        [
            ("upload", {"title": "video1.mp4"}),
            ("upload", {"title": "video2.mp4"}),
            ("upload", {"title": "video3.mp4"}),
        ],
        name="Test Batch",
        kind="video",
        max_retries=1,
        backoff_base_s=0.0,
    )

    executed: list[str] = []
    in_flight = 0
    max_concurrent = 0

    class CrashSimulated(BaseException):
        pass

    async def worker_crash_on_second(job: Job, _queue: JobQueue) -> str:
        nonlocal in_flight, max_concurrent
        in_flight += 1
        max_concurrent = max(max_concurrent, in_flight)
        await asyncio.sleep(0.01)
        executed.append(job.id)
        try:
            if job.id == "job_002":
                raise CrashSimulated("Sudden process abort")
            return f"ok:{job.id}"
        finally:
            in_flight -= 1

    with pytest.raises(CrashSimulated):
        asyncio.run(run_queue(q.queue_id, worker_crash_on_second))

    mid = load_queue(q.queue_id)
    assert mid.jobs[0].status == "done"
    assert mid.jobs[1].status == "running"  # left running on crash
    assert mid.jobs[2].status == "pending"
    assert max_concurrent == 1

    resumed_calls: list[str] = []

    async def worker_finish(job: Job, _queue: JobQueue) -> str:
        resumed_calls.append(job.id)
        return f"resumed:{job.id}"

    final_q = asyncio.run(run_queue(q.queue_id, worker_finish))
    assert final_q.status == "completed"
    assert executed == ["job_001", "job_002"]
    # job_001 was NOT repeated; job_002 (stale running) and job_003 ran cleanly
    assert resumed_calls == ["job_002", "job_003"]
    assert all(j.status == "done" for j in final_q.jobs)


def test_retries_and_exponential_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default 2 retries allow 3 total attempts with exponential backoff delays."""
    _prep_home(tmp_path, monkeypatch)
    q = create_queue(
        [("task", {"title": "flaky"})],
        max_retries=2,
        backoff_base_s=0.5,
    )
    sleeps: list[float] = []
    attempts_seen = 0

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    async def flaky_worker(_job: Job, _queue: JobQueue) -> str:
        nonlocal attempts_seen
        attempts_seen += 1
        if attempts_seen < 3:
            raise RuntimeError(f"transient #{attempts_seen}")
        return "recovered"

    done_q = asyncio.run(run_queue(q.queue_id, flaky_worker, sleep_fn=fake_sleep))
    assert done_q.status == "completed"
    assert done_q.jobs[0].status == "done"
    assert done_q.jobs[0].attempts == 3
    assert done_q.jobs[0].result == "recovered"
    assert sleeps == [0.5, 1.0]


def test_per_job_timeout_and_stop_on_consecutive_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timeout marks job failed after retries, and 3 consecutive failures stop the queue."""
    _prep_home(tmp_path, monkeypatch)
    q = create_queue(
        [
            ("t", {"title": "fail1"}),
            ("t", {"title": "fail2"}),
            ("t", {"title": "fail3_timeout"}),
            ("t", {"title": "should_never_run"}),
        ],
        max_retries=1,
        backoff_base_s=0.0,
        job_timeout_s=0.06,
        stop_after_consecutive_failures=3,
    )
    ran: list[str] = []

    async def failing_worker(job: Job, _queue: JobQueue) -> str:
        ran.append(job.id)
        if job.id == "job_003":
            await asyncio.sleep(0.3)  # exceeds timeout
        raise ValueError("boom")

    stopped_q = asyncio.run(run_queue(q.queue_id, failing_worker, sleep_fn=lambda _: asyncio.sleep(0)))
    assert stopped_q.status == "stopped"
    assert "3 consecutive" in (stopped_q.stop_reason or "")
    assert "job_004" not in ran
    assert stopped_q.jobs[0].status == "failed"
    assert stopped_q.jobs[1].status == "failed"
    assert stopped_q.jobs[2].status == "failed"
    assert "timed out" in (stopped_q.jobs[2].error or "")
    assert stopped_q.jobs[3].status == "pending"


def test_kill_switch_stops_queue_between_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writing ~/.spark/STOP cleanly halts execution before the next pending job."""
    _prep_home(tmp_path, monkeypatch)
    q = create_queue(
        [("t", {"title": "first"}), ("t", {"title": "second"})],
        backoff_base_s=0.0,
    )
    seen: list[str] = []

    async def worker(job: Job, _queue: JobQueue) -> str:
        seen.append(job.id)
        if job.id == "job_001":
            write_stop_file("Stop after job 1")
        return "ok"

    stopped = asyncio.run(run_queue(q.queue_id, worker))
    clear_stop_file()
    assert stopped.status == "stopped"
    assert "STOP" in (stopped.stop_reason or "")
    assert seen == ["job_001"]
    assert stopped.jobs[0].status == "done"
    assert stopped.jobs[1].status == "pending"


def test_atomic_persistence_dashboard_queue_table_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify atomic queue JSON persistence, dashboard queue panel formatting, and CLI commands."""
    _prep_home(tmp_path, monkeypatch)
    dash = SparkDashboard(task="YouTube Batch", max_steps=12, model="qwen2.5:3b", no_dashboard=True)
    q = create_queue(
        [("upload", {"title": f"vid_{i}.mp4"}) for i in range(1, 5)],
        name="Uploads",
        kind="video",
        meta={"item_label": "video", "active_phase": "uploading"},
    )
    q_file = get_queue_json_path(q.queue_id)
    assert q_file.exists()
    assert not any(p.name.startswith("queue.json.tmp") for p in q_file.parent.iterdir())

    # Simulate partial state via dashboard update
    dash.set_queue_state(
        summary="video 3/12 ▶ uploading",
        done=2,
        failed=0,
        pending=10,
        total=12,
        eta="04:30",
        jobs=[
            {"index": 1, "id": "j1", "title": "vid_1.mp4", "status": "done", "duration_s": 10.0},
            {"index": 2, "id": "j2", "title": "vid_2.mp4", "status": "done", "duration_s": 12.0},
            {"index": 3, "id": "j3", "title": "vid_3.mp4", "status": "running", "duration_s": 0.0},
        ],
    )
    panel = dash._build_queue_panel()
    from io import StringIO
    from rich.console import Console

    sio = StringIO()
    Console(file=sio, force_terminal=False, width=120).print(panel)
    rendered = sio.getvalue()
    assert "video 3/12 ▶ uploading" in rendered
    assert "done: 2" in rendered
    assert "failed: 0" in rendered
    assert "ETA: 04:30" in rendered

    # Mark a failure then test CLI show / retry-failed / cancel / list
    q.jobs[0].status = "failed"
    q.jobs[0].error = "network glitch"
    save_queue(q)

    res_list = runner.invoke(app, ["queue", "list"])
    assert res_list.exit_code == 0
    assert q.queue_id in res_list.stdout

    res_show = runner.invoke(app, ["queue", "show", q.queue_id])
    assert res_show.exit_code == 0
    assert "network glitch" in res_show.stdout

    res_retry = runner.invoke(app, ["queue", "retry-failed", q.queue_id, "--reset-only"])
    assert res_retry.exit_code == 0
    assert load_queue(q.queue_id).jobs[0].status == "pending"

    res_cancel = runner.invoke(app, ["queue", "cancel", q.queue_id])
    assert res_cancel.exit_code == 0
    assert load_queue(q.queue_id).status == "cancelled"
    assert all(j.status == "skipped" for j in load_queue(q.queue_id).jobs)
    assert len(list_queues()) == 1
