"""Tests for Stage 12A: background job manager (worker pool, tabs per job, model queue, locks)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import Any, Optional

import pytest

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.jobs.manager import (
    HARD_MAX_WORKERS,
    Job,
    JobManager,
    TabBrowserAdapter,
    get_jobs_json_path,
)
from spark_cli.providers.base import BaseProvider


class SlowFakeProvider(BaseProvider):
    """Fake provider tracking overlapping calls in time."""

    def __init__(self, delay_s: float = 0.08) -> None:
        self.delay_s = delay_s
        self.in_flight = 0
        self.max_concurrent = 0
        self.call_intervals: list[tuple[float, float]] = []

    @property
    def name(self) -> str:
        return "slow-fake"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        t0 = time.monotonic()
        self.in_flight += 1
        if self.in_flight > self.max_concurrent:
            self.max_concurrent = self.in_flight
        try:
            time.sleep(self.delay_s)
            return "ok"
        finally:
            self.in_flight -= 1
            self.call_intervals.append((t0, time.monotonic()))

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        temperature: float = 0.1,
        **kwargs: Any,
    ) -> str:
        self.chat(messages)
        return json.dumps({"action": "finish", "success": True, "result": "done"})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


def test_concurrent_mock_page_jobs_tab_isolation_and_crash_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two jobs run concurrently in ONE shared BrowserContext with isolated tabs; a crash only closes its own tab."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    cfg = SparkConfig(max_workers=2, headless=True)
    seen_pages: dict[str, Any] = {}
    both_running = {"flag": False}

    async def _run() -> JobManager:
        with LocalTestServer() as srv:
            async def runner(job: Job, adapter: Optional[TabBrowserAdapter], mgr: JobManager) -> dict[str, Any]:
                assert adapter is not None
                seen_pages[job.id] = adapter.page
                await adapter.goto(job.url or f"{srv.base_url}/")
                if "crash" in job.task:
                    await asyncio.sleep(0.15)
                    raise RuntimeError("Simulated crash in job 1")
                # Wait briefly so both tabs exist concurrently
                for _ in range(20):
                    if len(seen_pages) >= 2:
                        both_running["flag"] = True
                        break
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.25)
                assert not adapter.page.is_closed()
                info = await adapter.get_page_info()
                return {"success": True, "result": info.get("title", "ok")}

            mgr = JobManager(config=cfg, runner_fn=runner, free_ram_mb_fn=lambda: 4096, headless=True)
            j1 = mgr.submit("crash job on form", url=f"{srv.base_url}/form")
            j2 = mgr.submit("healthy job on root", url=f"{srv.base_url}/")
            try:
                await mgr.wait_until_idle(timeout=30.0)
                assert both_running["flag"] is True
                assert seen_pages[j1.id] is not seen_pages[j2.id]
                assert seen_pages[j1.id].is_closed() is True
                assert seen_pages[j2.id].is_closed() is True
                assert mgr.get_job(j1.id).status == "failed"
                assert "RuntimeError" in (mgr.get_job(j1.id).error or "")
                assert mgr.get_job(j2.id).status == "done"
                assert mgr._shared_session is not None
            finally:
                await mgr.shutdown()
            return mgr

    asyncio.run(_run())


def test_model_semaphore_serializes_llm_calls_and_logs_wait_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared ModelQueue forces parallel jobs to take turns generating and records wait_s."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    fake_prov = SlowFakeProvider(delay_s=0.12)
    cfg = SparkConfig(max_workers=2, parallel_model_slots=1)

    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], mgr: JobManager) -> dict[str, Any]:
        qp = mgr.make_queued_provider(job.id, is_fast=False)
        res = await asyncio.to_thread(qp.chat, [{"role": "user", "content": "hi"}])
        return {"success": True, "result": res}

    async def _run() -> None:
        mgr = JobManager(
            config=cfg,
            provider=fake_prov,
            runner_fn=runner,
            free_ram_mb_fn=lambda: 4096,
        )
        j1 = mgr.submit("llm call 1")
        j2 = mgr.submit("llm call 2")
        try:
            await mgr.wait_until_idle(timeout=15.0)
        finally:
            await mgr.shutdown()

        assert fake_prov.max_concurrent == 1
        assert mgr.model_queue.max_concurrent_seen == 1
        total_wait = mgr.get_job(j1.id).llm_wait_s + mgr.get_job(j2.id).llm_wait_s
        assert total_wait >= 0.08

    asyncio.run(_run())


def test_ram_guard_queues_extra_worker_on_low_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second worker stays queued with 'low memory' until free RAM meets threshold."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    ram_state = {"mb": 600}
    cfg = SparkConfig(max_workers=3, min_free_ram_mb=1200)
    gate = asyncio.Event()

    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], _mgr: JobManager) -> dict[str, Any]:
        if job.task == "first":
            await gate.wait()
        return {"success": True, "result": "ok"}

    async def _run() -> None:
        mgr = JobManager(config=cfg, runner_fn=runner, free_ram_mb_fn=lambda: ram_state["mb"])
        j1 = mgr.submit("first")
        j2 = mgr.submit("second")
        await mgr.dispatch_ready()
        await asyncio.sleep(0.05)

        assert mgr.get_job(j1.id).status == "running"
        assert mgr.get_job(j2.id).status == "queued"
        assert mgr.get_job(j2.id).waiting_reason == "low memory"

        # Free up RAM -> now j2 starts immediately even while j1 runs
        ram_state["mb"] = 2500
        await mgr.dispatch_ready()
        await asyncio.sleep(0.05)
        assert mgr.get_job(j2.id).status == "done"

        gate.set()
        await mgr.wait_until_idle(timeout=10.0)
        assert mgr.get_job(j1.id).status == "done"
        await mgr.shutdown()

    asyncio.run(_run())


def test_resource_locks_domain_caps_and_exclusive_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locks block same file/Google item/queue; domain limits and exclusive jobs never overlap."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    # Cap max_workers at 3 even if higher configured
    bad_cfg = SparkConfig.model_construct(max_workers=9, parallel_model_slots=1, min_free_ram_mb=1200)
    hold_events: dict[str, asyncio.Event] = {}

    async def runner(job: Job, _adapter: Optional[TabBrowserAdapter], _mgr: JobManager) -> dict[str, Any]:
        ev = hold_events.get(job.id)
        if ev is not None:
            await ev.wait()
        return {"success": True, "result": "ok"}

    async def _run() -> None:
        mgr = JobManager(config=bad_cfg, runner_fn=runner, free_ram_mb_fn=lambda: 8192)
        assert mgr.max_workers == HARD_MAX_WORKERS

        # 1. Same file lock conflict
        f_a = str(tmp_path / "notes.txt")
        j1 = mgr.submit("edit file 1", inputs={"file": f_a})
        j2 = mgr.submit("edit file 2", inputs={"file": f_a})
        hold_events[j1.id] = asyncio.Event()
        await mgr.dispatch_ready()
        assert mgr.get_job(j1.id).status == "running"
        assert mgr.get_job(j2.id).status == "queued"
        assert "locked:" in (mgr.get_job(j2.id).waiting_reason or "")
        hold_events[j1.id].set()
        await mgr.wait_until_idle(timeout=10.0)
        assert mgr.get_job(j2.id).status == "done"

        # 2. Same Google Form/Doc ID conflict
        g1 = mgr.submit("form a", url="https://docs.google.com/forms/d/ABC123456789/edit")
        g2 = mgr.submit("form b", url="https://docs.google.com/forms/d/ABC123456789/edit")
        hold_events[g1.id] = asyncio.Event()
        await mgr.dispatch_ready()
        assert mgr.get_job(g1.id).status == "running"
        assert mgr.get_job(g2.id).status == "queued"
        assert "locked:" in (mgr.get_job(g2.id).waiting_reason or "")
        hold_events[g1.id].set()
        await mgr.wait_until_idle(timeout=10.0)

        # 3. Domain cap: <= 2 on generic site, <= 1 on mail.google.com
        m1 = mgr.submit("read mail 1", url="https://mail.google.com/mail/u/0/")
        m2 = mgr.submit("read mail 2", url="https://mail.google.com/mail/u/0/")
        hold_events[m1.id] = asyncio.Event()
        await mgr.dispatch_ready()
        assert mgr.get_job(m1.id).status == "running"
        assert mgr.get_job(m2.id).status == "queued"
        assert "site limit (1)" in (mgr.get_job(m2.id).waiting_reason or "")
        hold_events[m1.id].set()
        await mgr.wait_until_idle(timeout=10.0)

        # 4. Exclusive job (gmail-send-files) blocks normal jobs and waits for idle pool
        norm = mgr.submit("normal web task", url="https://example.org/a")
        excl = mgr.submit("send files batch", recipe="gmail-send-files")
        assert excl.exclusive is True
        hold_events[norm.id] = asyncio.Event()
        hold_events[excl.id] = asyncio.Event()
        await mgr.dispatch_ready()
        assert mgr.get_job(norm.id).status == "running"
        assert mgr.get_job(excl.id).status == "queued"
        assert "exclusive job" in (mgr.get_job(excl.id).waiting_reason or "")

        hold_events[norm.id].set()
        await asyncio.sleep(0.05)
        # Now exclusive job should start, blocking a third normal job submitted now
        norm2 = mgr.submit("normal while excl", url="https://example.org/b")
        await mgr.dispatch_ready()
        assert mgr.get_job(excl.id).status == "running"
        assert mgr.get_job(norm2.id).status == "queued"
        assert "exclusive job active" in (mgr.get_job(norm2.id).waiting_reason or "")

        hold_events[excl.id].set()
        await mgr.wait_until_idle(timeout=10.0)
        assert mgr.get_job(norm2.id).status == "done"
        await mgr.shutdown()

    asyncio.run(_run())


def test_atomic_persistence_and_restart_marks_active_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarting JobManager marks previously running/waiting jobs as 'interrupted' without auto-resuming."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    p = get_jobs_json_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "version": 1,
                "jobs": [
                    {"id": "job_run1", "task": "was running", "status": "running"},
                    {"id": "job_wait1", "task": "was waiting", "status": "waiting-for-you"},
                    {"id": "job_q1", "task": "still queued", "status": "queued"},
                    {"id": "job_done1", "task": "already done", "status": "done"},
                ],
            }
        ),
        encoding="utf-8",
    )

    mgr = JobManager(config=SparkConfig())
    assert mgr.get_job("job_run1").status == "interrupted"
    assert mgr.get_job("job_wait1").status == "interrupted"
    assert mgr.get_job("job_q1").status == "queued"
    assert mgr.get_job("job_done1").status == "done"

    persisted = json.loads(p.read_text(encoding="utf-8"))
    by_id = {j["id"]: j["status"] for j in persisted["jobs"]}
    assert by_id["job_run1"] == "interrupted"
    assert by_id["job_wait1"] == "interrupted"
