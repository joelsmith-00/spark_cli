"""Atomic-persisted, resumable, single-worker job queue engine."""

from __future__ import annotations

import asyncio
from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence
import uuid

from pydantic import BaseModel, Field

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.audit import is_stop_requested, log_audit_event

JobStatus = Literal["pending", "running", "done", "failed", "skipped"]
QueueStatus = Literal["pending", "running", "completed", "stopped", "cancelled"]


class QueueFatalError(RuntimeError):
    """Raised by a job handler when the whole queue must halt immediately without retries."""


class Job(BaseModel):
    """Single unit of work inside a persistent JobQueue."""

    id: str
    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = "pending"
    attempts: int = 0
    error: Optional[str] = None
    result: Optional[Any] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_s: float = 0.0


class JobQueue(BaseModel):
    """Resumable serialized job queue persisted to ~/.spark/queues/<id>/queue.json."""

    queue_id: str
    name: str = ""
    kind: str = "generic"
    jobs: list[Job] = Field(default_factory=list)
    status: QueueStatus = "pending"
    max_retries: int = 2
    backoff_base_s: float = 1.0
    job_timeout_s: float = 1800.0
    stop_after_consecutive_failures: int = 3
    consecutive_failures: int = 0
    stop_reason: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    meta: dict[str, Any] = Field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        """Return counts grouped by job status."""
        out = {"pending": 0, "running": 0, "done": 0, "failed": 0, "skipped": 0, "total": len(self.jobs)}
        for job in self.jobs:
            out[job.status] = out.get(job.status, 0) + 1
        return out


JobExecutorFn = Callable[[Job, JobQueue], Any | Awaitable[Any]]
QueueHandler = Callable[..., Awaitable[JobQueue]]

_QUEUE_HANDLERS: dict[str, QueueHandler] = {}


def register_queue_handler(kind: str, handler: QueueHandler) -> None:
    """Register a high-level resume handler for a queue kind."""
    _QUEUE_HANDLERS[kind] = handler


def get_queue_handler(kind: str) -> Optional[QueueHandler]:
    """Look up a registered resume handler for a queue kind."""
    return _QUEUE_HANDLERS.get(kind)


def get_queues_root() -> Path:
    """Return ~/.spark/queues directory path."""
    return get_spark_home() / "queues"


def get_queue_dir(queue_id: str) -> Path:
    """Return ~/.spark/queues/<queue_id> directory path."""
    return get_queues_root() / queue_id


def get_queue_json_path(queue_id: str) -> Path:
    """Return ~/.spark/queues/<queue_id>/queue.json path."""
    return get_queue_dir(queue_id) / "queue.json"


def make_queue_id(prefix: str = "q") -> str:
    """Generate a compact timestamped queue identifier."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def save_queue(queue: JobQueue) -> Path:
    """Atomically persist JobQueue state to ~/.spark/queues/<id>/queue.json."""
    ensure_spark_home()
    queue.updated_at = datetime.now().isoformat(timespec="seconds")
    qdir = get_queue_dir(queue.queue_id)
    qdir.mkdir(parents=True, exist_ok=True)
    target = get_queue_json_path(queue.queue_id)
    tmp = qdir / f"queue.json.tmp.{os.getpid()}"
    payload = queue.model_dump_json(indent=2)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return target


def load_queue(queue_id: str) -> JobQueue:
    """Load a persisted JobQueue by ID."""
    path = get_queue_json_path(queue_id)
    if not path.exists():
        raise FileNotFoundError(f"Queue '{queue_id}' not found at '{path}'.")
    return JobQueue.model_validate_json(path.read_text(encoding="utf-8"))


def list_queues() -> list[JobQueue]:
    """List all queues sorted newest-first."""
    root = get_queues_root()
    if not root.exists():
        return []
    out: list[JobQueue] = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        qfile = d / "queue.json"
        if not qfile.exists():
            continue
        try:
            out.append(JobQueue.model_validate_json(qfile.read_text(encoding="utf-8")))
        except Exception:
            continue
    out.sort(key=lambda q: q.updated_at, reverse=True)
    return out


def create_queue(
    jobs: Sequence[tuple[str, dict[str, Any]] | Job],
    *,
    name: str = "",
    kind: str = "generic",
    queue_id: Optional[str] = None,
    max_retries: int = 2,
    backoff_base_s: float = 1.0,
    job_timeout_s: float = 1800.0,
    stop_after_consecutive_failures: int = 3,
    meta: Optional[dict[str, Any]] = None,
) -> JobQueue:
    """Create and persist a new JobQueue from job payloads or Job instances."""
    qid = queue_id or make_queue_id(prefix=kind[:8] or "q")
    job_objs: list[Job] = []
    for idx, item in enumerate(jobs, 1):
        if isinstance(item, Job):
            job_objs.append(item)
        else:
            jkind, jpayload = item
            job_objs.append(Job(id=f"job_{idx:03d}", kind=jkind, payload=dict(jpayload)))

    q = JobQueue(
        queue_id=qid,
        name=name or qid,
        kind=kind,
        jobs=job_objs,
        max_retries=max(0, int(max_retries)),
        backoff_base_s=max(0.0, float(backoff_base_s)),
        job_timeout_s=max(0.05, float(job_timeout_s)),
        stop_after_consecutive_failures=max(1, int(stop_after_consecutive_failures)),
        meta=dict(meta or {}),
    )
    save_queue(q)
    return q


def cancel_queue(queue_id: str, reason: str = "Cancelled by user") -> JobQueue:
    """Cancel a queue and mark pending jobs as skipped."""
    q = load_queue(queue_id)
    now = datetime.now().isoformat(timespec="seconds")
    q.status = "cancelled"
    q.stop_reason = reason
    for job in q.jobs:
        if job.status in ("pending", "running"):
            job.status = "skipped"
            job.updated_at = now
    save_queue(q)
    log_audit_event(queue_id, "queue_cancel", "CAUTION", "cancelled", reason)
    return q


def reset_failed_jobs(queue_id: str) -> JobQueue:
    """Reset failed (and stale running) jobs back to pending for retry."""
    q = load_queue(queue_id)
    now = datetime.now().isoformat(timespec="seconds")
    reset_count = 0
    for job in q.jobs:
        if job.status in ("failed", "running"):
            job.status = "pending"
            job.error = None
            job.updated_at = now
            reset_count += 1
    q.consecutive_failures = 0
    q.stop_reason = None
    if q.status in ("stopped", "cancelled"):
        q.status = "pending"
    save_queue(q)
    log_audit_event(queue_id, "queue_retry_failed", "CAUTION", "allowed", f"Reset {reset_count} failed job(s)")
    return q


def estimate_eta_seconds(queue: JobQueue) -> Optional[float]:
    """Estimate remaining seconds from average completed job duration."""
    completed_durs = [j.duration_s for j in queue.jobs if j.status == "done" and j.duration_s > 0]
    remaining = sum(1 for j in queue.jobs if j.status in ("pending", "running"))
    if not completed_durs or remaining == 0:
        return None
    avg = sum(completed_durs) / len(completed_durs)
    return avg * remaining


def format_eta(seconds: Optional[float]) -> str:
    """Format ETA seconds as MM:SS or HH:MM:SS (or '--:--' when unknown)."""
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _sync_dashboard(dashboard: Optional[Any], queue: JobQueue, active_idx: Optional[int], phase: str) -> None:
    """Push current queue progress snapshot into SparkDashboard if present."""
    if dashboard is None or not hasattr(dashboard, "set_queue_state"):
        return
    counts = queue.counts()
    total = counts["total"]
    done_cnt = counts["done"]
    failed_cnt = counts["failed"]
    skipped_cnt = counts["skipped"]
    eta_str = format_eta(estimate_eta_seconds(queue))
    idx_display = (active_idx + 1) if active_idx is not None else min(done_cnt + failed_cnt + skipped_cnt, total)
    label = (queue.meta.get("item_label") or queue.kind or "job").strip()
    summary = f"{label} {idx_display}/{total} ▶ {phase}"
    dashboard.set_queue_state(
        summary=summary,
        done=done_cnt,
        failed=failed_cnt,
        pending=counts["pending"] + counts["running"],
        total=total,
        eta=eta_str,
        jobs=[
            {
                "index": i + 1,
                "id": j.id,
                "title": str(j.payload.get("title") or j.payload.get("name") or j.id),
                "status": j.status,
                "duration_s": j.duration_s,
                "error": j.error or "",
            }
            for i, j in enumerate(queue.jobs)
        ],
    )


async def run_queue(
    queue_id: str,
    worker_fn: JobExecutorFn,
    *,
    dashboard: Optional[Any] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> JobQueue:
    """Execute pending jobs sequentially with atomic persistence, retries, backoff, kill-switch, and crash resume."""
    queue = load_queue(queue_id)
    if queue.status == "cancelled":
        return queue

    # If a previous run crashed mid-job, reset any stale 'running' job back to 'pending' (never touch 'done')
    recovered_stale = False
    for job in queue.jobs:
        if job.status == "running":
            job.status = "pending"
            job.updated_at = datetime.now().isoformat(timespec="seconds")
            recovered_stale = True
    queue.status = "running"
    queue.stop_reason = None
    if recovered_stale or True:
        save_queue(queue)

    total = len(queue.jobs)
    for idx, job in enumerate(queue.jobs):
        if job.status in ("done", "skipped", "failed"):
            continue

        # Refresh cancellation status from disk if modified externally
        try:
            latest_disk = load_queue(queue_id)
            if latest_disk.status == "cancelled":
                queue.status = "cancelled"
                queue.stop_reason = latest_disk.stop_reason or "Cancelled"
                save_queue(queue)
                break
        except Exception:
            pass

        # Kill-switch check (~/.spark/STOP) between jobs
        if is_stop_requested():
            queue.status = "stopped"
            queue.stop_reason = "Kill switch (~/.spark/STOP) triggered."
            save_queue(queue)
            log_audit_event(queue.queue_id, f"queue_stop({job.id})", "CAUTION", "stopped", queue.stop_reason)
            _sync_dashboard(dashboard, queue, idx, "stopped (STOP file)")
            return queue

        # consecutive failure circuit breaker
        if queue.consecutive_failures >= queue.stop_after_consecutive_failures:
            queue.status = "stopped"
            queue.stop_reason = (
                f"Stopped after {queue.consecutive_failures} consecutive job failures."
            )
            save_queue(queue)
            log_audit_event(queue.queue_id, "queue_circuit_breaker", "DANGEROUS", "stopped", queue.stop_reason)
            _sync_dashboard(dashboard, queue, idx, "stopped (consecutive failures)")
            return queue

        job.status = "running"
        job.started_at = datetime.now().isoformat(timespec="seconds")
        job.updated_at = job.started_at
        save_queue(queue)
        phase_text = str(job.payload.get("phase") or queue.meta.get("active_phase") or "running")
        _sync_dashboard(dashboard, queue, idx, phase_text)

        started_mono = time.monotonic()
        max_attempts = 1 + queue.max_retries
        succeeded = False
        fatal_msg: Optional[str] = None
        last_err: Optional[str] = None

        for attempt_idx in range(max_attempts):
            job.attempts += 1
            job.updated_at = datetime.now().isoformat(timespec="seconds")
            save_queue(queue)
            try:
                async def _invoke() -> Any:
                    res = worker_fn(job, queue)
                    return await res if inspect.isawaitable(res) else res

                result = await asyncio.wait_for(_invoke(), timeout=queue.job_timeout_s)
                job.status = "done"
                job.result = result
                job.error = None
                job.finished_at = datetime.now().isoformat(timespec="seconds")
                job.updated_at = job.finished_at
                job.duration_s = round(time.monotonic() - started_mono, 3)
                queue.consecutive_failures = 0
                save_queue(queue)
                succeeded = True
                log_audit_event(
                    queue.queue_id,
                    f"job_done({job.id})",
                    "SAFE",
                    "allowed",
                    f"Completed in {job.duration_s:.1f}s (attempts={job.attempts})",
                )
                break
            except QueueFatalError as fatal_exc:
                fatal_msg = str(fatal_exc)
                last_err = fatal_msg
                job.error = fatal_msg
                job.status = "failed"
                job.finished_at = datetime.now().isoformat(timespec="seconds")
                job.updated_at = job.finished_at
                job.duration_s = round(time.monotonic() - started_mono, 3)
                save_queue(queue)
                break
            except asyncio.TimeoutError:
                last_err = f"Job '{job.id}' timed out after {queue.job_timeout_s:.1f}s"
            except Exception as exc:
                last_err = str(exc) or exc.__class__.__name__

            job.error = last_err
            job.updated_at = datetime.now().isoformat(timespec="seconds")
            save_queue(queue)

            if attempt_idx + 1 < max_attempts:
                delay_s = queue.backoff_base_s * (2**attempt_idx)
                _sync_dashboard(dashboard, queue, idx, f"retry {attempt_idx + 1}/{queue.max_retries}")
                if delay_s > 0:
                    await sleep_fn(delay_s)

        if fatal_msg is not None:
            queue.status = "stopped"
            queue.stop_reason = fatal_msg
            save_queue(queue)
            log_audit_event(queue.queue_id, f"queue_fatal({job.id})", "BLOCKED", "stopped", fatal_msg)
            _sync_dashboard(dashboard, queue, idx, "stopped (fatal)")
            return queue

        if not succeeded:
            job.status = "failed"
            job.error = last_err or "Job failed"
            job.finished_at = datetime.now().isoformat(timespec="seconds")
            job.updated_at = job.finished_at
            job.duration_s = round(time.monotonic() - started_mono, 3)
            queue.consecutive_failures += 1
            save_queue(queue)
            log_audit_event(
                queue.queue_id,
                f"job_failed({job.id})",
                "CAUTION",
                "failed",
                job.error,
            )

        _sync_dashboard(dashboard, queue, idx, "done" if succeeded else "failed")

        if queue.consecutive_failures >= queue.stop_after_consecutive_failures:
            queue.status = "stopped"
            queue.stop_reason = (
                f"Stopped after {queue.consecutive_failures} consecutive job failures."
            )
            save_queue(queue)
            log_audit_event(queue.queue_id, "queue_circuit_breaker", "DANGEROUS", "stopped", queue.stop_reason)
            return queue

    # Re-evaluate final queue status
    counts = queue.counts()
    if queue.status not in ("stopped", "cancelled"):
        queue.status = "completed" if counts["pending"] == 0 and counts["running"] == 0 else "stopped"
        save_queue(queue)
    _sync_dashboard(dashboard, queue, total - 1 if total else None, queue.status)
    return queue
