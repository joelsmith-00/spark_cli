"""Stage 12B: Safety controls for parallel jobs (confirmation queue, rate limits, STOP, per-job logs)."""

from __future__ import annotations

import asyncio
from collections import deque
import contextvars
from datetime import datetime
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from rich.console import Console

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.audit import is_stop_requested, log_audit_event
from spark_cli.safety.confirm import ConfirmChoice, ask_action_confirmation
from spark_cli.safety.risk import Risk, RiskLevel
from spark_cli.safety.secrets import redact_secrets

if TYPE_CHECKING:
    from spark_cli.agent.actions import SparkAction
    from spark_cli.agent.snapshot import Snapshot
    from spark_cli.jobs.manager import Job, JobManager


class RateLimitBlockedError(RuntimeError):
    """Raised when a site responds with rate-limit or bot-block markers (no retries)."""


class JobStoppedError(RuntimeError):
    """Raised when ~/.spark/STOP kill switch halts a background job."""


_RATE_LIMIT_BLOCK_MARKERS: tuple[str, ...] = (
    "too many requests",
    "rate limit exceeded",
    "try again later",
    "unusual traffic from your computer",
    "we'll have you designing again soon",
    "rayid",
    "error 429",
    "http 429",
    "attention required! | cloudflare",
    "automated queries",
)


def detect_rate_limit_or_block(
    url: str = "",
    body_text: str = "",
    *,
    status_code: Optional[int] = None,
) -> Optional[str]:
    """Detect site rate-limiting or bot-block pages so jobs stop cleanly without retrying/bypassing."""
    if status_code == 429:
        return "HTTP 429 Too Many Requests"
    if status_code == 403 and "cloudflare" in (body_text or "").lower():
        return "HTTP 403 Cloudflare block"

    txt_low = (body_text or "").lower()
    url_low = (url or "").lower()
    for cue in _RATE_LIMIT_BLOCK_MARKERS:
        if cue in txt_low or cue in url_low:
            return f"Rate-limit or block detected ('{cue}')"
    return None


def get_job_dir(job_id: str) -> Path:
    """Return per-job artifact/log directory ``~/.spark/jobs/<job_id>/``."""
    ensure_spark_home()
    d = get_spark_home() / "jobs" / str(job_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_job_steps_log_path(job_id: str) -> Path:
    """Return per-job separated step log path ``~/.spark/jobs/<job_id>/steps.log``."""
    return get_job_dir(job_id) / "steps.log"


def append_job_step_log(job_id: str, line: str) -> Path:
    """Append one redacted timestamped line to a job's isolated step log."""
    p = get_job_steps_log_path(job_id)
    ts = datetime.now().isoformat(timespec="seconds")
    clean = redact_secrets(str(line or "").strip())
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {clean}\n")
    return p


def read_job_step_log(job_id: str, *, limit: Optional[int] = None) -> list[str]:
    """Read lines from a job's separated step log."""
    p = get_job_steps_log_path(job_id)
    if not p.is_file():
        return []
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None and limit > 0:
        return lines[-limit:]
    return lines


class DomainRateLimiter:
    """Cross-job limiter enforcing >=1s spacing per domain and global actions-per-minute cap."""

    def __init__(
        self,
        *,
        domain_spacing_s: float = 1.0,
        actions_per_minute: int = 60,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.domain_spacing_s = max(0.0, float(domain_spacing_s))
        self.actions_per_minute = max(1, int(actions_per_minute))
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._domain_next_at: dict[str, float] = {}
        self._global_timestamps: deque[float] = deque()

    def reserve_delay(self, domain: Optional[str]) -> float:
        """Reserve next legal execution slot and return delay in seconds before firing."""
        dom_key = (domain or "_global_").strip().lower()
        with self._lock:
            now = self._clock()
            wait_s = 0.0

            # 1. Per-domain minimum spacing (>= 1.0s default)
            next_dom = self._domain_next_at.get(dom_key, 0.0)
            if domain and next_dom > now:
                wait_s = max(wait_s, next_dom - now)

            # 2. Global actions-per-minute rolling 60s window
            cutoff = now + wait_s - 60.0
            while self._global_timestamps and self._global_timestamps[0] <= cutoff:
                self._global_timestamps.popleft()
            if len(self._global_timestamps) >= self.actions_per_minute:
                oldest = self._global_timestamps[0]
                cap_ready = oldest + 60.0
                if cap_ready > now + wait_s:
                    wait_s = cap_ready - now

            scheduled_at = now + wait_s
            if domain:
                self._domain_next_at[dom_key] = scheduled_at + self.domain_spacing_s
            self._global_timestamps.append(scheduled_at)
            return max(0.0, wait_s)

    async def wait_turn(self, domain: Optional[str]) -> float:
        """Async sleep until domain spacing and global actions-per-minute allow proceeding."""
        delay = self.reserve_delay(domain)
        if delay > 0.0:
            await asyncio.sleep(delay)
        return delay


_JOB_RATE_LIMITER: contextvars.ContextVar[Optional[DomainRateLimiter]] = contextvars.ContextVar(
    "spark_job_rate_limiter", default=None
)


def set_job_rate_limiter(
    limiter: Optional[DomainRateLimiter],
) -> contextvars.Token[Optional[DomainRateLimiter]]:
    return _JOB_RATE_LIMITER.set(limiter)


def reset_job_rate_limiter(token: contextvars.Token[Optional[DomainRateLimiter]]) -> None:
    _JOB_RATE_LIMITER.reset(token)


def get_job_rate_limiter() -> Optional[DomainRateLimiter]:
    return _JOB_RATE_LIMITER.get()


class ConfirmationQueue:
    """Single serialized safety confirmation queue shared across all parallel jobs."""

    def __init__(
        self,
        *,
        timeout_s: float = 60.0,
        input_fn: Optional[Callable[[str], str]] = None,
        console: Optional[Console] = None,
        on_state_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.input_fn = input_fn
        self.console = console
        self._on_state_change = on_state_change
        self._prompt_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self.waiting_job_ids: list[str] = []
        self.active_prompt_job_id: Optional[str] = None
        self.max_concurrent_prompts: int = 0
        self._current_prompts: int = 0

    def ask_for_job(
        self,
        job: "Job",
        risk: Risk,
        action: "SparkAction",
        snapshot: Optional["Snapshot"] = None,
        *,
        task: str = "",
        url: Optional[str] = None,
        provider: Optional[Any] = None,
        console: Optional[Console] = None,
        timeout_s: Optional[float] = None,
        input_fn: Optional[Callable[[str], str]] = None,
    ) -> ConfirmChoice:
        """Transition job to 'waiting-for-you', wait on the single prompt lock, and ask user once."""
        prev_status = job.status
        with self._meta_lock:
            if job.id not in self.waiting_job_ids:
                self.waiting_job_ids.append(job.id)
        job.status = "waiting-for-you"
        job.waiting_reason = f"Confirmation needed ({risk.level.value}): {risk.reason}"
        if self._on_state_change:
            self._on_state_change()

        with self._prompt_lock:
            with self._meta_lock:
                self.active_prompt_job_id = job.id
                self._current_prompts += 1
                if self._current_prompts > self.max_concurrent_prompts:
                    self.max_concurrent_prompts = self._current_prompts
            try:
                if is_stop_requested() or job.status == "cancelled":
                    return "s"
                job_label = f"{job.id}: {job.task[:42]}"
                choice = ask_action_confirmation(
                    risk,
                    action,
                    snapshot,
                    task=task or job.task,
                    url=url,
                    provider=provider,
                    console=console or self.console,
                    timeout_s=self.timeout_s if timeout_s is None else timeout_s,
                    input_fn=input_fn or self.input_fn,
                    job_label=job_label,
                )
                log_audit_event(
                    job.run_id or job.id,
                    f"confirm:{action.action}",
                    risk.level.value,
                    f"prompt:{choice}",
                    risk.reason,
                    url=url or "",
                    job_id=job.id,
                )
                return choice
            finally:
                with self._meta_lock:
                    self._current_prompts = max(0, self._current_prompts - 1)
                    self.active_prompt_job_id = None
                    if job.id in self.waiting_job_ids:
                        self.waiting_job_ids.remove(job.id)
                if job.status == "waiting-for-you":
                    job.status = prev_status if prev_status == "paused" else "running"
                    job.waiting_reason = None
                    if self._on_state_change:
                        self._on_state_change()


def confirm_ctrl_c_stop_all(
    manager: "JobManager",
    *,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    """Ask before cancelling background jobs on interactive Ctrl+C; default N leaves them running."""
    active_count = len(
        [
            j
            for j in manager.list_jobs()
            if j.status in ("queued", "running", "waiting-for-you", "paused")
        ]
    )
    if active_count <= 0:
        return False
    reader = input_fn or input
    msg = f"{active_count} jobs running; stop all? [y/N]: "
    try:
        ans = reader(msg).strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = "n"
    return ans in ("y", "yes")
