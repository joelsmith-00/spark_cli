"""Stage 12C: Rich table views, live watch, arg parser, and background loop runner for jobs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Optional, Sequence

from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.jobs.manager import Job, JobManager, get_jobs_json_path
from spark_cli.jobs.safety import read_job_step_log
from spark_cli.ui.theme import BLUE, CYAN, DIM_GRAY, GREEN, ORANGE, PURPLE, RED, YELLOW, create_console

STATUS_COLORS: dict[str, str] = {
    "queued": DIM_GRAY,
    "running": CYAN,
    "waiting-for-you": YELLOW,
    "paused": YELLOW,
    "done": GREEN,
    "failed": RED,
    "cancelled": RED,
    "interrupted": ORANGE,
}


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def format_job_elapsed(job: Job) -> str:
    """Format elapsed seconds for running or completed jobs cleanly."""
    start = _parse_iso_dt(job.started_at) or _parse_iso_dt(job.created_at)
    if start is None:
        return "-"
    end = _parse_iso_dt(job.finished_at) or datetime.now(timezone.utc)
    secs = max(0, int((end - start).total_seconds()))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    return f"{mins}m{rem:02d}s"


def parse_bg_command_tokens(
    tokens: Sequence[str],
) -> tuple[str, Optional[str], dict[str, Any], Optional[str]]:
    """Parse `--recipe`, `--arg key=val`, `--url` tokens alongside freeform task text."""
    recipe: Optional[str] = None
    url: Optional[str] = None
    inputs: dict[str, Any] = {}
    task_parts: list[str] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--recipe" and i + 1 < len(tokens):
            recipe = tokens[i + 1].strip()
            i += 2
            continue
        if tok.startswith("--recipe="):
            recipe = tok.split("=", 1)[1].strip()
            i += 1
            continue
        if tok == "--url" and i + 1 < len(tokens):
            url = tokens[i + 1].strip()
            i += 2
            continue
        if tok.startswith("--url="):
            url = tok.split("=", 1)[1].strip()
            i += 1
            continue
        if tok == "--arg" and i + 1 < len(tokens):
            kv = tokens[i + 1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                inputs[k.strip()] = v.strip()
            i += 2
            continue
        if tok.startswith("--arg="):
            kv = tok.split("=", 1)[1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                inputs[k.strip()] = v.strip()
            i += 1
            continue
        task_parts.append(tok)
        i += 1

    task = " ".join(task_parts).strip()
    if not task and recipe:
        task = f"recipe:{recipe}"
    if url and "url" not in inputs and recipe:
        inputs["url"] = url
    return task, recipe, inputs, url


def parse_bg_command_string(text: str) -> tuple[str, Optional[str], dict[str, Any], Optional[str]]:
    """Split a `/bg ...` command line cleanly into `(task, recipe, inputs, url)`."""
    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()
    return parse_bg_command_tokens(tokens)


def build_jobs_table(jobs: Sequence[Job]) -> Table:
    """Build compact Rich table showing id, task, status, current step, elapsed, tab, waiting reason."""
    tbl = Table(
        title=f"[bold {CYAN}]Spark Background Jobs ({len(jobs)})[/]",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("ID", style=f"bold {CYAN}", no_wrap=True)
    tbl.add_column("Task", no_wrap=True, max_width=32, overflow="ellipsis")
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Current Step", max_width=24)
    tbl.add_column("Elapsed", justify="right", width=7)
    tbl.add_column("Tab", width=7)
    tbl.add_column("Waiting Reason", style=DIM_GRAY)

    for j in jobs:
        col = STATUS_COLORS.get(j.status, DIM_GRAY)
        status_cell = f"[{col}]{j.status}[/{col}]"
        reason_cell = j.waiting_reason or j.error or (j.result or "")
        if len(reason_cell) > 60:
            reason_cell = reason_cell[:57] + "..."
        tbl.add_row(
            j.id,
            j.task[:32],
            status_cell,
            (j.current_step or "-")[:24],
            format_job_elapsed(j),
            j.tab_id or "-",
            reason_cell or "-",
        )
    return tbl


def render_jobs_table(jobs: Sequence[Job], console: Optional[Console] = None) -> None:
    """Render background jobs table (or a concise empty hint)."""
    con = console or create_console()
    if not jobs:
        con.print(f"[{DIM_GRAY}]No background jobs queued or recorded. Start one with `spark bg \"<task>\"` or `/bg <task>`.[/]")
        return
    con.print(build_jobs_table(jobs))


def render_job_detail(
    job: Job,
    step_lines: Optional[Sequence[str]] = None,
    console: Optional[Console] = None,
) -> None:
    """Print detailed job status and separated per-job step log."""
    con = console or create_console()
    lines = list(step_lines) if step_lines is not None else read_job_step_log(job.id)
    col = STATUS_COLORS.get(job.status, DIM_GRAY)
    info = "\n".join(
        [
            f"[bold]Job ID:[/bold] [{CYAN}]{job.id}[/]",
            f"[bold]Task:[/bold] {job.task}",
            f"[bold]Status:[/bold] [{col}]{job.status}[/{col}]  [dim]Elapsed: {format_job_elapsed(job)} · Tab: {job.tab_id or '-'}[/dim]",
            f"[bold]Domain:[/bold] {job.domain or '-'}  [bold]Exclusive:[/bold] {job.exclusive}  [bold]LLM wait:[/bold] {job.llm_wait_s:.2f}s",
            f"[bold]Run ID:[/bold] {job.run_id or '-'}",
            f"[bold]Waiting / Outcome:[/bold] {job.waiting_reason or job.error or job.result or '-'}",
        ]
    )
    con.print(
        Panel(
            info,
            title=f"[bold {YELLOW}]Job Details ({job.id})[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if lines:
        con.print(
            Panel(
                "\n".join(lines[-50:]),
                title=f"[bold {CYAN}]Step Log (~/.spark/jobs/{job.id}/steps.log)[/]",
                border_style=BLUE,
                padding=(0, 2),
            )
        )
    else:
        con.print(f"[{DIM_GRAY}]No step log entries recorded yet for {job.id}.[/]")


def load_jobs_snapshot(jobs_path: Optional[Path] = None) -> list[Job]:
    """Read current persisted jobs directly from ``~/.spark/jobs/jobs.json`` without side effects."""
    p = jobs_path or get_jobs_json_path()
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = raw.get("jobs") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    out: list[Job] = []
    for item in items or []:
        if isinstance(item, dict):
            try:
                out.append(Job.model_validate(item))
            except Exception:
                continue
    return out


def count_jobs_by_activity(jobs: Sequence[Job]) -> tuple[int, int]:
    """Return ``(running_count, waiting_or_paused_count)`` for status bar badges."""
    running = sum(1 for j in jobs if j.status == "running")
    waiting = sum(1 for j in jobs if j.status in ("waiting-for-you", "paused"))
    return running, waiting


def watch_jobs_live(
    jobs_fn: Any,
    *,
    console: Optional[Console] = None,
    poll_interval: float = 0.3,
    max_ticks: Optional[int] = None,
) -> None:
    """Compact Rich Live watcher for background jobs until idle or Ctrl+C."""
    con = console or create_console()
    ticks = 0
    with Live(build_jobs_table(jobs_fn()), console=con, refresh_per_second=4, transient=False) as live:
        try:
            while True:
                current = jobs_fn()
                live.update(build_jobs_table(current))
                ticks += 1
                if max_ticks is not None and ticks >= max_ticks:
                    break
                if current and not any(
                    j.status in ("queued", "running", "waiting-for-you", "paused") for j in current
                ):
                    break
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            pass


def spawn_detached_jobs_worker() -> bool:
    """Launch a single detached background worker process for CLI `spark bg` if not already running."""
    ensure_spark_home()
    pid_file = get_spark_home() / "jobs" / "worker.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            return False  # Already running
        except Exception:
            pid_file.unlink(missing_ok=True)

    try:
        log_path = get_spark_home() / "jobs" / "worker.log"
        log_f = open(log_path, "a", encoding="utf-8")
        subprocess.Popen(
            [sys.executable, "-m", "spark_cli.jobs.worker"],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
            close_fds=True,
        )
        return True
    except Exception:
        return False


class BackgroundJobRunner:
    """Dedicated background asyncio thread owning one in-process ``JobManager`` for interactive sessions."""

    def __init__(
        self,
        *,
        config: Optional[SparkConfig] = None,
        provider: Optional[Any] = None,
        console: Optional[Console] = None,
        runner_fn: Optional[Any] = None,
    ) -> None:
        self._config = config or load_config()
        self._provider = provider
        self._console = console
        self._runner_fn = runner_fn
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._manager: Optional[JobManager] = None

    @property
    def manager(self) -> JobManager:
        if self._manager is None:
            self._ensure_started()
        assert self._manager is not None
        return self._manager

    def _ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._ready.clear()

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._manager = JobManager(
                config=self._config,
                provider=self._provider,
                runner_fn=self._runner_fn,
                console=self._console,
            )
            self._ready.set()
            try:
                loop.run_forever()
            finally:
                try:
                    loop.run_until_complete(self._manager.shutdown())
                except Exception:
                    pass
                loop.close()

        self._thread = threading.Thread(target=_thread_main, daemon=True, name="spark-bg-loop")
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _call_async(self, coro: Any) -> Any:
        self._ensure_started()
        assert self._loop is not None
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=10.0)

    def submit(
        self,
        task: str,
        *,
        recipe: Optional[str] = None,
        inputs: Optional[dict[str, Any]] = None,
        url: Optional[str] = None,
        allow_exclusive: bool = True,
    ) -> Job:
        mgr = self.manager
        job = mgr.submit(
            task,
            recipe=recipe,
            inputs=inputs,
            url=url,
            allow_exclusive=allow_exclusive,
        )
        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(mgr.dispatch_ready(), self._loop)
        return job

    def list_jobs(self) -> list[Job]:
        if self._manager is None:
            return load_jobs_snapshot()
        return self._manager.list_jobs()

    def get_job(self, job_id: str) -> Optional[Job]:
        if self._manager is None:
            return next((j for j in load_jobs_snapshot() if j.id == job_id), None)
        return self._manager.get_job(job_id)

    def pause(self, job_id: str) -> bool:
        return self.manager.pause_job(job_id)

    def resume(self, job_id: str) -> bool:
        return bool(self._call_async(self.manager.resume_job(job_id)))

    def cancel(self, job_id: str) -> bool:
        return bool(self._call_async(self.manager.cancel_job(job_id)))

    def stop_all(self) -> int:
        return int(self._call_async(self.manager.stop_all_jobs()))

    def clear_finished(self) -> int:
        return self.manager.clear_finished()

    def shutdown(self) -> None:
        if self._loop is not None and self._loop.is_running():
            if self._manager is not None:
                try:
                    fut = asyncio.run_coroutine_threadsafe(self._manager.shutdown(), self._loop)
                    fut.result(timeout=5.0)
                except Exception:
                    pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
