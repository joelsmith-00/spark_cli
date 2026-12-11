"""Stage 12A: Background job manager with worker pool, RAM guard, shared model queue, tab isolation, and locks."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence
import uuid

from pydantic import BaseModel, Field

from spark_cli.browser.handoff import reset_job_handoff_hook, set_job_handoff_hook
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.jobs.safety import (
    ConfirmationQueue,
    DomainRateLimiter,
    JobStoppedError,
    RateLimitBlockedError,
    append_job_step_log,
    reset_job_rate_limiter,
    set_job_rate_limiter,
)
from spark_cli.notify import maybe_notify_completion
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.audit import (
    is_stop_requested,
    log_audit_event,
    reset_current_job_id,
    set_current_job_id,
)
from spark_cli.safety.confirm import reset_job_confirm_hook, set_job_confirm_hook
from spark_cli.safety.policy import extract_host
from spark_cli.safety.risk import RiskLevel
from spark_cli.safety.secrets import redact_secrets

JobStatus = Literal[
    "queued",
    "running",
    "waiting-for-you",
    "paused",
    "done",
    "failed",
    "cancelled",
    "interrupted",
]

DEFAULT_MAX_WORKERS = 2
HARD_MAX_WORKERS = 3
DEFAULT_MIN_FREE_RAM_MB = 1200

EXCLUSIVE_RECIPES: frozenset[str] = frozenset(
    {
        "gmail-send-files",
        "verify-all",
        "train",
        "eval",
        "dataset-build",
    }
)

STRICT_SINGLE_DOMAINS: frozenset[str] = frozenset(
    {
        "accounts.google.com",
        "mail.google.com",
    }
)

_GOOGLE_ITEM_RE = re.compile(
    r"/(?:forms|document|spreadsheets|presentation|file)/d/(?:e/)?([A-Za-z0-9_-]{8,})"
)

_FILE_INPUT_KEYS: frozenset[str] = frozenset(
    {"file", "path", "template", "content", "out", "csv", "attachment", "map"}
)
_FOLDER_INPUT_KEYS: frozenset[str] = frozenset({"folder", "dest", "out_dir", "dir"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_jobs_dir() -> Path:
    """Return ``~/.spark/jobs/`` directory cleanly."""
    ensure_spark_home()
    d = get_spark_home() / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_jobs_json_path() -> Path:
    """Return ``~/.spark/jobs/jobs.json`` persistence file path."""
    return get_jobs_dir() / "jobs.json"


def default_free_ram_mb() -> int:
    """Return available system RAM in MiB via psutil (with /proc/meminfo fallback)."""
    try:
        import psutil

        return int(psutil.virtual_memory().available // (1024 * 1024))
    except Exception:
        pass
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb // 1024
    except Exception:
        pass
    return 4096


def infer_job_domain(task: str, recipe: Optional[str], url: Optional[str]) -> Optional[str]:
    """Infer target domain from URL or known recipe for per-site concurrency limits."""
    host = extract_host(url)
    if host:
        return host
    r_low = (recipe or "").strip().lower()
    if r_low.startswith("gmail"):
        return "mail.google.com"
    if r_low in ("google-form", "attendance-form", "google-docs", "docs-letter"):
        return "docs.google.com"
    if r_low == "classroom-download":
        return "classroom.google.com"
    if r_low == "youtube-upload":
        return "studio.youtube.com"
    t_low = (task or "").lower()
    if "accounts.google.com" in t_low:
        return "accounts.google.com"
    if "mail.google.com" in t_low:
        return "mail.google.com"
    return None


def is_exclusive_job(
    task: str,
    recipe: Optional[str] = None,
    inputs: Optional[dict[str, Any]] = None,
    *,
    risk_level: Optional[RiskLevel] = None,
) -> bool:
    """Return True if a job must run strictly alone (exclusive pool lock)."""
    r_low = (recipe or "").strip().lower()
    if r_low in EXCLUSIVE_RECIPES or r_low.startswith("gmail-send"):
        return True
    if risk_level == RiskLevel.DANGEROUS:
        return True
    if r_low:
        try:
            from spark_cli.recipes.registry import get_recipe_by_name

            rec_obj = get_recipe_by_name(r_low)
            if rec_obj is not None and getattr(rec_obj, "risk_level", None) == RiskLevel.DANGEROUS:
                return True
        except Exception:
            pass
    t_low = (task or "").strip().lower()
    if any(
        tok in t_low
        for tok in (
            "gmail-send-files",
            "send-files",
            "spark verify-all",
            "verify-all",
            "spark eval",
            "spark train",
        )
    ):
        return True
    if isinstance(inputs, dict) and inputs.get("exclusive") is True:
        return True
    return False


def ensure_background_allowed(
    task: str,
    recipe: Optional[str] = None,
    inputs: Optional[dict[str, Any]] = None,
) -> None:
    """Refuse submitting exclusive/DANGEROUS/verify/train jobs as background tasks."""
    if is_exclusive_job(task, recipe, inputs):
        target = recipe or task
        raise PermissionError(
            f"Cannot queue '{target}' as a background job (exclusive: runs alone). Run interactively instead."
        )


def extract_lock_keys(
    task: str = "",
    recipe: Optional[str] = None,
    inputs: Optional[dict[str, Any]] = None,
    url: Optional[str] = None,
) -> list[str]:
    """Derive deterministic resource lock keys for files, folders, Google items, and queues."""
    keys: list[str] = []
    seen: set[str] = set()

    def _add(k: str) -> None:
        if k and k not in seen:
            seen.add(k)
            keys.append(k)

    inp = inputs or {}
    for k, v in inp.items():
        if not v:
            continue
        k_low = str(k).strip().lower()
        if isinstance(v, (str, Path)) and k_low in _FILE_INPUT_KEYS:
            try:
                _add(f"path:{Path(v).expanduser().resolve()}")
            except Exception:
                _add(f"path:{v}")
        elif isinstance(v, (str, Path)) and k_low in _FOLDER_INPUT_KEYS:
            try:
                _add(f"folder:{Path(v).expanduser().resolve()}")
            except Exception:
                _add(f"folder:{v}")
        elif k_low == "queue_id":
            _add(f"queue:{str(v).strip()}")

    for text_src in (url or "", task or "", *(str(v) for v in inp.values() if isinstance(v, str))):
        for m in _GOOGLE_ITEM_RE.finditer(text_src):
            _add(f"gitem:{m.group(1)}")

    return keys


def _is_resource_conflict(key_a: str, key_b: str) -> bool:
    if key_a == key_b:
        return True
    kind_a, _, val_a = key_a.partition(":")
    kind_b, _, val_b = key_b.partition(":")
    if kind_a not in ("path", "folder") or kind_b not in ("path", "folder"):
        return False
    # Exact file vs same file already covered; check folder-vs-path / folder-vs-folder containment
    if "folder" not in (kind_a, kind_b):
        return False
    try:
        pa = Path(val_a)
        pb = Path(val_b)
    except Exception:
        return False
    if kind_a == "folder" and (pa == pb or pa in pb.parents):
        return True
    if kind_b == "folder" and (pb == pa or pb in pa.parents):
        return True
    return False


class ResourceLockRegistry:
    """In-memory lock table ensuring no two running jobs touch the same resource simultaneously."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict[str, set[str]] = {}  # job_id -> {lock_keys}

    def find_conflict(self, job_id: str, keys: Sequence[str]) -> Optional[str]:
        with self._lock:
            for other_id, other_keys in self._held.items():
                if other_id == job_id:
                    continue
                for k in keys:
                    for ok in other_keys:
                        if _is_resource_conflict(k, ok):
                            return k
        return None

    def try_acquire(self, job_id: str, keys: Sequence[str]) -> Optional[str]:
        """Acquire all `keys` atomically for `job_id`, or return first conflicting key without acquiring."""
        with self._lock:
            for other_id, other_keys in self._held.items():
                if other_id == job_id:
                    continue
                for k in keys:
                    for ok in other_keys:
                        if _is_resource_conflict(k, ok):
                            return k
            if keys:
                self._held[job_id] = set(keys)
            return None

    def release(self, job_id: str) -> None:
        with self._lock:
            self._held.pop(job_id, None)

    def held_by(self, job_id: str) -> set[str]:
        with self._lock:
            return set(self._held.get(job_id, set()))


class ModelQueue:
    """Shared LLM serialization queue across concurrent jobs (default 1 slot; optional fast_model slot)."""

    def __init__(
        self,
        *,
        parallel_slots: int = 1,
        has_fast_model: bool = False,
        on_wait_recorded: Optional[Callable[[str, float], None]] = None,
    ) -> None:
        self._slots = 2 if (int(parallel_slots) >= 2 and has_fast_model) else 1
        self._main_sem = threading.BoundedSemaphore(1)
        self._fast_sem = threading.BoundedSemaphore(1) if self._slots >= 2 else self._main_sem
        self._on_wait_recorded = on_wait_recorded
        self._lock = threading.Lock()
        self.total_wait_by_job: dict[str, float] = {}
        self.active_calls: int = 0
        self.max_concurrent_seen: int = 0

    @property
    def slots(self) -> int:
        return self._slots

    def _pick_sem(self, is_fast: bool) -> threading.BoundedSemaphore:
        return self._fast_sem if (is_fast and self._slots >= 2) else self._main_sem

    def _record_wait(self, job_id: str, waited_s: float) -> None:
        with self._lock:
            self.total_wait_by_job[job_id] = round(self.total_wait_by_job.get(job_id, 0.0) + waited_s, 4)
        if self._on_wait_recorded is not None and waited_s > 0.0:
            try:
                self._on_wait_recorded(job_id, waited_s)
            except Exception:
                pass

    @contextmanager
    def slot_sync(self, job_id: str, *, is_fast: bool = False):
        sem = self._pick_sem(is_fast)
        t0 = time.monotonic()
        sem.acquire()
        waited = time.monotonic() - t0
        self._record_wait(job_id, waited)
        with self._lock:
            self.active_calls += 1
            if self.active_calls > self.max_concurrent_seen:
                self.max_concurrent_seen = self.active_calls
        try:
            yield waited
        finally:
            with self._lock:
                self.active_calls = max(0, self.active_calls - 1)
            sem.release()

    @asynccontextmanager
    async def slot_async(self, job_id: str, *, is_fast: bool = False):
        sem = self._pick_sem(is_fast)
        t0 = time.monotonic()
        await asyncio.to_thread(sem.acquire)
        waited = time.monotonic() - t0
        self._record_wait(job_id, waited)
        with self._lock:
            self.active_calls += 1
            if self.active_calls > self.max_concurrent_seen:
                self.max_concurrent_seen = self.active_calls
        try:
            yield waited
        finally:
            with self._lock:
                self.active_calls = max(0, self.active_calls - 1)
            sem.release()


class QueuedProvider(BaseProvider):
    """Provider proxy that routes every LLM call through the shared ``ModelQueue``."""

    def __init__(
        self,
        inner: BaseProvider,
        queue: ModelQueue,
        job_id: str,
        *,
        is_fast: bool = False,
    ) -> None:
        self._inner = inner
        self._queue = queue
        self._job_id = job_id
        self._is_fast = is_fast

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def supports_vision(self) -> bool:
        return self._inner.supports_vision

    @property
    def model(self) -> str:
        return str(getattr(self._inner, "model", self._inner.name))

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        with self._queue.slot_sync(self._job_id, is_fast=self._is_fast):
            return self._inner.chat(messages, **kwargs)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        temperature: float = 0.1,
        **kwargs: Any,
    ) -> str:
        with self._queue.slot_sync(self._job_id, is_fast=self._is_fast):
            return self._inner.chat_json(messages, json_schema, temperature=temperature, **kwargs)

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._queue.slot_sync(self._job_id, is_fast=self._is_fast):
            return self._inner.embed(texts)


class TabBrowserAdapter:
    """Tab-isolated adapter over a single shared ``BrowserSession`` context.

    Each background job receives its own dedicated Playwright ``Page`` tab (and tracks
    only child popups opened by that tab). Closing or crashing a job closes strictly
    its own tab(s) without ever closing the shared context or sibling jobs' tabs.
    """

    def __init__(self, shared_session: Any, initial_page: Any, *, job_id: str, tab_id: str) -> None:
        self._session = shared_session
        self.job_id = job_id
        self.tab_id = tab_id
        self._pages: list[Any] = [initial_page]
        self._current_page: Any = initial_page
        self.config = shared_session.config
        self.profile = shared_session.profile
        self.downloads_dir = shared_session.downloads_dir
        self._attach_tab(initial_page)

    def _attach_tab(self, p: Any) -> None:
        try:
            p.on("popup", self._on_child_page)
        except Exception:
            pass
        try:
            p.on("close", lambda _pg=p: self._on_tab_closed(_pg))
        except Exception:
            pass

    def _on_child_page(self, p: Any) -> None:
        if p not in self._pages:
            self._pages.append(p)
            self._attach_tab(p)
        self._current_page = p

    def _on_tab_closed(self, p: Any) -> None:
        if p in self._pages:
            self._pages.remove(p)
        if self._current_page is p:
            live = self.pages
            self._current_page = live[-1] if live else None

    @property
    def context(self) -> Any:
        return self._session.context

    @property
    def pages(self) -> list[Any]:
        return [p for p in self._pages if not p.is_closed()]

    @property
    def page(self) -> Any:
        from spark_cli.browser.errors import SparkBrowserError

        live = self.pages
        if self._current_page is not None and not self._current_page.is_closed():
            return self._current_page
        if live:
            self._current_page = live[-1]
            return self._current_page
        raise SparkBrowserError(f"No open tab remaining for job {self.job_id}.")

    async def current_page(
        self,
        fallback_url: Optional[str] = None,
        *,
        navigate_fallback: bool = True,
    ) -> Any:
        """Return the live Playwright page for this isolated job tab."""
        _ = (fallback_url, navigate_fallback)
        return self.page

    async def __aenter__(self) -> "TabBrowserAdapter":
        return self

    async def __aexit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        await self.close()

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        """Close ONLY this job's tabs; never closes the shared BrowserContext."""
        for p in list(self._pages):
            try:
                if not p.is_closed():
                    await p.close()
            except Exception:
                pass
        self._pages.clear()
        self._current_page = None

    async def new_tab(self, url: Optional[str] = None) -> Any:
        p = await self._session.context.new_page()
        self._pages.append(p)
        self._attach_tab(p)
        self._current_page = p
        if url:
            await self.goto(url)
        return p

    async def list_tabs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, p in enumerate(self.pages):
            try:
                title = await p.title()
            except Exception:
                title = ""
            out.append({"index": idx, "url": p.url, "title": title, "active": p is self._current_page})
        return out

    async def switch_tab(self, target: Any) -> Any:
        open_p = self.pages
        chosen = open_p[target] if isinstance(target, int) else target
        self._current_page = chosen
        try:
            await chosen.bring_to_front()
        except Exception:
            pass
        return chosen

    async def close_tab(self, target: Any = None) -> None:
        to_close = self.page if target is None else (self.pages[target] if isinstance(target, int) else target)
        await to_close.close()

    async def goto(self, url: str, timeout: int = 30_000) -> str:
        from spark_cli.browser import helpers

        return await helpers.goto(self, url, timeout=timeout)

    async def click(self, selector_or_locator: Any, *, timeout: int = 10_000, wait_after_ms: int = 400) -> None:
        from spark_cli.browser import helpers

        await helpers.click(self, selector_or_locator, timeout=timeout, wait_after_ms=wait_after_ms)

    async def type_text(
        self,
        selector_or_locator: Any,
        text: str,
        *,
        clear: bool = True,
        submit: bool = False,
        timeout: int = 10_000,
    ) -> None:
        from spark_cli.browser import helpers

        await helpers.type_text(self, selector_or_locator, text, clear=clear, submit=submit, timeout=timeout)

    async def select_option(self, selector_or_locator: Any, option: str, *, timeout: int = 10_000) -> list[str]:
        from spark_cli.browser import helpers

        return await helpers.select_option(self, selector_or_locator, option, timeout=timeout)

    async def press_key(self, key: str, selector_or_locator: Any = None, *, timeout: int = 10_000) -> None:
        from spark_cli.browser import helpers

        await helpers.press_key(self, key, selector_or_locator, timeout=timeout)

    async def scroll(self, direction: str = "down", amount: int = 600) -> dict[str, int]:
        from spark_cli.browser import helpers

        return await helpers.scroll(self, direction=direction, amount=amount)

    async def wait_for_stable(self, *, timeout_ms: int = 5000, quiet_ms: int = 400) -> None:
        from spark_cli.browser import helpers

        await helpers.wait_for_stable(self, timeout_ms=timeout_ms, quiet_ms=quiet_ms)

    async def screenshot(self, full_page: bool = False) -> bytes:
        from spark_cli.browser import helpers

        return await helpers.screenshot(self, full_page=full_page)

    async def get_page_info(self) -> dict[str, Any]:
        from spark_cli.browser import helpers

        return await helpers.get_page_info(self)


class Job(BaseModel):
    """Persistent descriptor and runtime status record for one background Spark job."""

    id: str
    task: str
    recipe: Optional[str] = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    url: Optional[str] = None
    profile: str = "default"
    status: JobStatus = "queued"
    created_at: str = Field(default_factory=_utc_now_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Optional[str] = None
    error: Optional[str] = None
    run_id: Optional[str] = None
    waiting_reason: Optional[str] = None
    current_step: str = ""
    tab_id: Optional[str] = None
    domain: Optional[str] = None
    exclusive: bool = False
    lock_keys: list[str] = Field(default_factory=list)
    llm_wait_s: float = 0.0


JobRunnerFn = Callable[
    [Job, Optional[TabBrowserAdapter], "JobManager"],
    Awaitable[dict[str, Any]],
]


class JobManager:
    """In-process asyncio background worker pool with shared browser context, model queue, RAM guard, and locks."""

    def __init__(
        self,
        *,
        config: Optional[SparkConfig] = None,
        provider: Optional[BaseProvider] = None,
        fast_provider: Optional[BaseProvider] = None,
        jobs_path: Optional[Path] = None,
        free_ram_mb_fn: Optional[Callable[[], int]] = None,
        runner_fn: Optional[JobRunnerFn] = None,
        headless: bool = True,
        confirm_timeout_s: float = 60.0,
        confirm_input_fn: Optional[Callable[[str], str]] = None,
        domain_spacing_s: float = 1.0,
        notify_fn: Optional[Callable[..., Any]] = None,
        console: Optional[Any] = None,
    ) -> None:
        self.config: SparkConfig = config or load_config()
        self.jobs_path: Path = jobs_path or get_jobs_json_path()
        self.max_workers: int = min(
            HARD_MAX_WORKERS,
            max(1, int(getattr(self.config, "max_workers", DEFAULT_MAX_WORKERS))),
        )
        self.min_free_ram_mb: int = max(
            1,
            int(getattr(self.config, "min_free_ram_mb", DEFAULT_MIN_FREE_RAM_MB)),
        )
        self._free_ram_mb_fn = free_ram_mb_fn or default_free_ram_mb
        self._base_provider = provider
        self._base_fast_provider = fast_provider
        has_fast = bool((getattr(self.config, "fast_model", "") or "").strip() or fast_provider is not None)
        self.model_queue = ModelQueue(
            parallel_slots=int(getattr(self.config, "parallel_model_slots", 1)),
            has_fast_model=has_fast,
            on_wait_recorded=self._on_llm_wait,
        )
        self.locks = ResourceLockRegistry()
        self.confirmation_queue = ConfirmationQueue(
            timeout_s=confirm_timeout_s,
            input_fn=confirm_input_fn,
            console=console,
            on_state_change=self._save_jobs_atomic,
        )
        self.rate_limiter = DomainRateLimiter(
            domain_spacing_s=domain_spacing_s,
            actions_per_minute=int(getattr(self.config, "actions_per_minute", 60)),
        )
        self._notify_fn = notify_fn or maybe_notify_completion
        self._console = console
        self._runner_fn = runner_fn
        self._headless = headless

        self._file_lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._resume_events: dict[str, asyncio.Event] = {}
        self._tab_counter = 0
        self._shared_session: Optional[Any] = None
        self._browser_lock: Optional[asyncio.Lock] = None
        self._idle_event: Optional[asyncio.Event] = None
        self._stopping = False

        self._load_and_recover_interrupted()

    def _on_llm_wait(self, job_id: str, waited_s: float) -> None:
        job = self._jobs.get(job_id)
        if job is not None:
            job.llm_wait_s = round(job.llm_wait_s + waited_s, 4)

    def _load_and_recover_interrupted(self) -> None:
        if not self.jobs_path.is_file():
            return
        try:
            raw = json.loads(self.jobs_path.read_text(encoding="utf-8"))
        except Exception:
            return
        items = raw.get("jobs") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        changed = False
        for item in items or []:
            if not isinstance(item, dict):
                continue
            try:
                job = Job.model_validate(item)
            except Exception:
                continue
            if job.status in ("running", "waiting-for-you"):
                job.status = "interrupted"
                job.waiting_reason = "Interrupted by process restart (not auto-resumed)"
                job.finished_at = job.finished_at or _utc_now_iso()
                changed = True
            self._jobs[job.id] = job
        if changed:
            self._save_jobs_atomic()

    def _save_jobs_atomic(self) -> None:
        self.jobs_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": _utc_now_iso(),
            "jobs": [j.model_dump() for j in self._jobs.values()],
        }
        serialized = redact_secrets(json.dumps(payload, indent=2)) + "\n"
        with self._file_lock:
            tmp_path = self.jobs_path.parent / f".jobs_{os.getpid()}_{uuid.uuid4().hex[:6]}.tmp"
            try:
                tmp_path.write_text(serialized, encoding="utf-8")
                os.replace(tmp_path, self.jobs_path)
            finally:
                tmp_path.unlink(missing_ok=True)

    def submit(
        self,
        task: str,
        *,
        recipe: Optional[str] = None,
        inputs: Optional[dict[str, Any]] = None,
        url: Optional[str] = None,
        profile: Optional[str] = None,
        exclusive: Optional[bool] = None,
        domain: Optional[str] = None,
        lock_keys: Optional[Sequence[str]] = None,
        allow_exclusive: bool = True,
    ) -> Job:
        """Queue a new background job and persist to ``jobs.json`` atomically."""
        inp_copy = dict(inputs or {})
        if not allow_exclusive:
            ensure_background_allowed(task, recipe=recipe, inputs=inp_copy)
        eff_domain = domain if domain is not None else infer_job_domain(task, recipe, url)
        eff_exclusive = (
            bool(exclusive)
            if exclusive is not None
            else is_exclusive_job(task, recipe, inp_copy)
        )
        eff_locks = (
            list(lock_keys)
            if lock_keys is not None
            else extract_lock_keys(task, recipe, inp_copy, url)
        )
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job = Job(
            id=job_id,
            task=task.strip(),
            recipe=recipe,
            inputs=inp_copy,
            url=url,
            profile=profile or self.config.profile,
            status="queued",
            domain=eff_domain,
            exclusive=eff_exclusive,
            lock_keys=eff_locks,
        )
        self._jobs[job.id] = job
        self._save_jobs_atomic()
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        return list(self._jobs.values())

    def active_jobs(self) -> list[Job]:
        return [j for j in self._jobs.values() if j.status in ("running", "waiting-for-you")]

    def clear_finished(self) -> int:
        to_del = [
            jid for jid, j in self._jobs.items() if j.status in ("done", "failed", "cancelled", "interrupted")
        ]
        for jid in to_del:
            self._jobs.pop(jid, None)
        if to_del:
            self._save_jobs_atomic()
        return len(to_del)

    def make_queued_provider(self, job_id: str, *, is_fast: bool = False) -> BaseProvider:
        from spark_cli.providers.factory import get_fast_provider, get_provider

        base = (
            (self._base_fast_provider or get_fast_provider(self.config, fallback=self._base_provider))
            if is_fast
            else (self._base_provider or get_provider(self.config))
        )
        if base is None:
            base = self._base_provider or get_provider(self.config)
        return QueuedProvider(base, self.model_queue, job_id, is_fast=is_fast)

    async def _ensure_shared_session(self, profile: str) -> Any:
        from spark_cli.browser.session import BrowserSession

        if self._browser_lock is None:
            self._browser_lock = asyncio.Lock()
        async with self._browser_lock:
            if self._shared_session is None:
                sess = BrowserSession(
                    profile=profile,
                    headless=self._headless,
                    downloads_dir=self.config.downloads_dir,
                    config=self.config,
                )
                await sess.start()
                self._shared_session = sess
            return self._shared_session

    async def open_tab_for_job(self, job: Job) -> TabBrowserAdapter:
        """Open one isolated browser tab inside the shared persistent context for ``job``."""
        sess = await self._ensure_shared_session(job.profile)
        page = await sess.context.new_page()
        self._tab_counter += 1
        tab_id = f"tab_{self._tab_counter}"
        job.tab_id = tab_id
        self._save_jobs_atomic()
        return TabBrowserAdapter(sess, page, job_id=job.id, tab_id=tab_id)

    def _can_start_job(self, job: Job) -> tuple[bool, Optional[str]]:
        active = self.active_jobs()

        # Exclusive mode: wait if any active job exists or if an exclusive job is active
        if any(a.exclusive for a in active):
            return False, "exclusive job active"
        if job.exclusive and active:
            return False, "waiting for idle pool (exclusive job)"

        # Worker pool cap (hard max 3)
        if len(active) >= self.max_workers:
            return False, f"worker pool busy ({len(active)}/{self.max_workers})"

        # RAM guard: require ~1.2 GB free per additional worker
        if len(active) >= 1:
            free_mb = self._free_ram_mb_fn()
            if free_mb < self.min_free_ram_mb:
                return False, "low memory"

        # Per-site domain cap: <= 1 on sensitive Google accounts/mail, <= 2 otherwise
        if job.domain:
            dom = job.domain.lower()
            cap = 1 if (dom in STRICT_SINGLE_DOMAINS or (job.recipe or "").startswith("gmail-send")) else 2
            dom_count = sum(1 for a in active if (a.domain or "").lower() == dom)
            if dom_count >= cap:
                return False, f"site limit ({cap}) for {dom}"

        # Resource locks check
        conflict = self.locks.find_conflict(job.id, job.lock_keys)
        if conflict is not None:
            return False, f"locked: {conflict}"

        return True, None

    async def _default_run_job(
        self,
        job: Job,
        adapter: Optional[TabBrowserAdapter],
        _manager: "JobManager",
    ) -> dict[str, Any]:
        q_prov = self.make_queued_provider(job.id, is_fast=False)
        q_fast = self.make_queued_provider(job.id, is_fast=True)

        if job.recipe:
            from spark_cli.recipes.registry import get_recipe_by_name
            from spark_cli.recipes.runner import run_recipe

            rec = get_recipe_by_name(job.recipe)
            if rec is None:
                raise ValueError(f"Unknown recipe '{job.recipe}'")
            assert adapter is not None
            rres = await run_recipe(
                rec,
                job.inputs,
                session=adapter,  # type: ignore[arg-type]
                provider=q_prov,
                config=self.config,
                headless=self._headless,
                yolo=False,
                no_dashboard=True,
            )
            return {
                "success": rres.success,
                "result": rres.message,
                "run_id": rres.run_id,
            }

        from spark_cli.agent.loop import run_task

        assert adapter is not None
        res = await run_task(
            task=job.task,
            url=job.url,
            session=adapter,  # type: ignore[arg-type]
            provider=q_prov,
            fast_provider=q_fast,
            config=self.config,
            headless=self._headless,
            no_dashboard=True,
            skip_url_prompt=True,
        )
        return {
            "success": res.success,
            "result": res.result_text,
            "run_id": res.run_id,
        }

    async def pause_for_human(self, job_id: str, reason: str) -> None:
        """Pause one job cleanly (login/captcha/2FA/manual pause) and notify without stealing focus."""
        job = self._jobs.get(job_id)
        if job is None:
            return
        ev = self._resume_events.get(job_id)
        if ev is None:
            ev = asyncio.Event()
            self._resume_events[job_id] = ev
        else:
            ev.clear()

        job.status = "paused"
        job.waiting_reason = f"needs human ({reason})"
        self._save_jobs_atomic()
        append_job_step_log(job_id, f"PAUSED: {job.waiting_reason}")
        log_audit_event(
            job.run_id or job.id,
            f"needs_human:{reason}",
            RiskLevel.CAUTION.value,
            "paused",
            job.waiting_reason,
            url=job.url or "",
            job_id=job.id,
        )
        try:
            self._notify_fn(
                job.task,
                success=False,
                message=f"Job {job.id} needs human: {reason}",
                needs_human=True,
                force=True,
            )
        except Exception:
            pass
        self._check_idle_signal()
        await ev.wait()
        if is_stop_requested() or job.status == "cancelled":
            raise JobStoppedError("Stopped by STOP switch")
        if job.status == "paused":
            job.status = "running"
            job.waiting_reason = None
            self._save_jobs_atomic()
            append_job_step_log(job_id, "RESUMED after human intervention")

    def pause_job(self, job_id: str) -> bool:
        """Request pause for a queued/running job by ID."""
        job = self._jobs.get(job_id)
        if job is None or job.status in ("done", "failed", "cancelled", "interrupted"):
            return False
        ev = self._resume_events.get(job_id)
        if ev is None:
            ev = asyncio.Event()
            self._resume_events[job_id] = ev
        else:
            ev.clear()
        job.status = "paused"
        job.waiting_reason = "Paused by user (/pause)"
        self._save_jobs_atomic()
        append_job_step_log(job_id, "PAUSED by user")
        self._check_idle_signal()
        return True

    async def wait_if_paused(self, job_id: str) -> None:
        """Suspend inside a running job if paused manually or via needs-human."""
        job = self._jobs.get(job_id)
        if is_stop_requested():
            raise JobStoppedError("Stopped by ~/.spark/STOP kill switch")
        if job is not None and job.status == "paused":
            ev = self._resume_events.get(job_id)
            if ev is None:
                ev = asyncio.Event()
                self._resume_events[job_id] = ev
            await ev.wait()
            if is_stop_requested() or job.status == "cancelled":
                raise JobStoppedError("Stopped by ~/.spark/STOP kill switch")
            if job.status == "paused":
                job.status = "running"
                job.waiting_reason = None
                self._save_jobs_atomic()

    async def resume_job(self, job_id: str) -> bool:
        """Resume a paused (or interrupted) job cleanly."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.status == "paused":
            if job_id in self._tasks:
                job.status = "running"
                job.waiting_reason = None
                ev = self._resume_events.get(job_id)
                if ev is not None:
                    ev.set()
                self._save_jobs_atomic()
                return True
            job.status = "queued"
            job.waiting_reason = None
            self._save_jobs_atomic()
            await self.dispatch_ready()
            return True
        if job.status == "interrupted":
            job.status = "queued"
            job.waiting_reason = None
            self._save_jobs_atomic()
            await self.dispatch_ready()
            return True
        return False

    async def cancel_job(self, job_id: str, *, reason: str = "Cancelled by user") -> bool:
        """Cancel one job cleanly without disturbing other jobs."""
        job = self._jobs.get(job_id)
        if job is None or job.status in ("done", "failed", "cancelled"):
            return False
        task = self._tasks.get(job_id)
        job.status = "cancelled"
        job.waiting_reason = reason
        job.finished_at = _utc_now_iso()
        ev = self._resume_events.get(job_id)
        if ev is not None:
            ev.set()
        if task is not None and not task.done():
            task.cancel()
        else:
            self.locks.release(job_id)
            self._save_jobs_atomic()
            self._check_idle_signal()
        append_job_step_log(job_id, f"CANCELLED: {reason}")
        return True

    async def stop_all_jobs(self, *, reason: str = "Stopped by STOP kill switch") -> int:
        """Cancel all queued, paused, waiting, and running jobs cleanly."""
        targets = [
            j.id
            for j in self._jobs.values()
            if j.status in ("queued", "running", "waiting-for-you", "paused")
        ]
        for jid in targets:
            await self.cancel_job(jid, reason=reason)
        return len(targets)

    async def _execute_job(self, job: Job) -> None:
        adapter: Optional[TabBrowserAdapter] = None
        tok_jid = set_current_job_id(job.id)
        tok_conf = set_job_confirm_hook(
            lambda risk, action, snapshot=None, **kw: self.confirmation_queue.ask_for_job(
                job, risk, action, snapshot, **kw
            )
        )
        tok_hand = set_job_handoff_hook(lambda reason: self.pause_for_human(job.id, reason))
        tok_lim = set_job_rate_limiter(self.rate_limiter)
        t_job_start = time.monotonic()
        try:
            if is_stop_requested():
                raise JobStoppedError("Stopped by ~/.spark/STOP kill switch")
            await self.wait_if_paused(job.id)
            append_job_step_log(job.id, f"START task='{job.task}' url='{job.url or ''}'")

            needs_browser = (
                self._runner_fn is None
                or bool(job.url)
                or bool(job.inputs.get("open_browser_tab"))
            )
            if needs_browser:
                adapter = await self.open_tab_for_job(job)

            fn = self._runner_fn or self._default_run_job
            out = await fn(job, adapter, self)
            if is_stop_requested() or job.status == "cancelled":
                raise JobStoppedError("Stopped by ~/.spark/STOP kill switch")

            ok = bool(out.get("success", True))
            job.status = "done" if ok else "failed"
            job.result = redact_secrets(str(out.get("result") or ""))[:1000] if out.get("result") else None
            job.run_id = out.get("run_id") or job.run_id
            if not ok:
                job.error = redact_secrets(str(out.get("error") or out.get("result") or "Job failed"))[:500]
            job.waiting_reason = None
            append_job_step_log(job.id, f"FINISH status={job.status} result={job.result or job.error or ''}")
            try:
                self._notify_fn(
                    job.task,
                    success=ok,
                    duration_s=time.monotonic() - t_job_start,
                    message=job.result or job.error or job.status,
                    force=True,
                )
            except Exception:
                pass
        except (asyncio.CancelledError, JobStoppedError) as exc:
            job.status = "cancelled"
            job.waiting_reason = str(exc) or "Cancelled"
            append_job_step_log(job.id, f"CANCELLED: {job.waiting_reason}")
        except RateLimitBlockedError as exc:
            job.status = "failed"
            job.error = redact_secrets(str(exc))[:500]
            job.waiting_reason = "rate limit / block detected"
            append_job_step_log(job.id, f"STOPPED (rate-limit/block): {job.error}")
            log_audit_event(
                job.run_id or job.id,
                "rate_limit_stop",
                RiskLevel.BLOCKED.value,
                "stopped",
                job.error,
                url=job.url or "",
                job_id=job.id,
            )
        except Exception as exc:
            job.status = "failed"
            job.error = redact_secrets(f"{type(exc).__name__}: {exc}")[:500]
            job.waiting_reason = None
            append_job_step_log(job.id, f"ERROR: {job.error}")
            try:
                self._notify_fn(
                    job.task,
                    success=False,
                    duration_s=time.monotonic() - t_job_start,
                    message=job.error,
                    force=True,
                )
            except Exception:
                pass
        finally:
            reset_job_rate_limiter(tok_lim)
            reset_job_handoff_hook(tok_hand)
            reset_job_confirm_hook(tok_conf)
            reset_current_job_id(tok_jid)
            if adapter is not None:
                try:
                    await adapter.close()
                except Exception:
                    pass
            job.finished_at = _utc_now_iso()
            self.locks.release(job.id)
            self._tasks.pop(job.id, None)
            self._save_jobs_atomic()
            await self.dispatch_ready()
            self._check_idle_signal()

    def _check_idle_signal(self) -> None:
        if self._idle_event is None:
            return
        pending = [
            j
            for j in self._jobs.values()
            if j.status in ("queued", "running", "waiting-for-you")
        ]
        # Paused tasks sit idle on their resume_event until user calls resume_job
        running_non_paused = [
            jid
            for jid in self._tasks
            if (self._jobs.get(jid) is not None and self._jobs[jid].status != "paused")
        ]
        if not pending and not running_non_paused:
            self._idle_event.set()

    async def dispatch_ready(self) -> list[Job]:
        """Start all eligible queued jobs subject to STOP, pool, RAM, domain, lock, and exclusive guards."""
        started: list[Job] = []
        if self._stopping:
            return started

        if is_stop_requested():
            await self.stop_all_jobs(reason="Stopped by ~/.spark/STOP kill switch")
            return started

        queued = [j for j in self._jobs.values() if j.status == "queued"]
        dirty = False
        for job in queued:
            can_go, wait_reason = self._can_start_job(job)
            if not can_go:
                if job.waiting_reason != wait_reason:
                    job.waiting_reason = wait_reason
                    dirty = True
                continue
            conflict = self.locks.try_acquire(job.id, job.lock_keys)
            if conflict is not None:
                msg = f"locked: {conflict}"
                if job.waiting_reason != msg:
                    job.waiting_reason = msg
                    dirty = True
                continue
            job.status = "running"
            job.started_at = job.started_at or _utc_now_iso()
            job.waiting_reason = None
            dirty = True
            started.append(job)
            task = asyncio.create_task(self._execute_job(job), name=f"spark-{job.id}")
            self._tasks[job.id] = task

        if dirty:
            self._save_jobs_atomic()
        self._check_idle_signal()
        return started

    async def wait_until_idle(self, *, timeout: Optional[float] = 60.0) -> None:
        """Dispatch queued jobs repeatedly and wait until non-paused queued/active jobs finish."""
        self._idle_event = asyncio.Event()
        await self.dispatch_ready()

        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while True:
            if is_stop_requested():
                await self.stop_all_jobs(reason="Stopped by ~/.spark/STOP kill switch")
                return

            pending = [
                j
                for j in self._jobs.values()
                if j.status in ("queued", "running", "waiting-for-you")
            ]
            active_unpaused = [
                jid
                for jid in self._tasks
                if (self._jobs.get(jid) is not None and self._jobs[jid].status != "paused")
            ]
            if not pending and not active_unpaused:
                return
            if not active_unpaused:
                # Pending queued jobs waiting on RAM / locks / external factor
                await self.dispatch_ready()
                active_unpaused = [
                    jid
                    for jid in self._tasks
                    if (self._jobs.get(jid) is not None and self._jobs[jid].status != "paused")
                ]
                if not active_unpaused:
                    await asyncio.sleep(0.05)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for blocked/queued jobs.")
                    continue
            rem = (deadline - time.monotonic()) if deadline is not None else 1.0
            if rem <= 0:
                raise TimeoutError("Timed out waiting for background jobs.")
            self._idle_event.clear()
            try:
                await asyncio.wait_for(self._idle_event.wait(), timeout=min(0.25, rem))
            except asyncio.TimeoutError:
                await self.dispatch_ready()

    async def shutdown(self) -> None:
        """Cancel active tasks cleanly and close the shared persistent BrowserSession if open."""
        self._stopping = True
        for t in list(self._tasks.values()):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        if self._shared_session is not None:
            try:
                await self._shared_session.close()
            except Exception:
                pass
            self._shared_session = None
        self._save_jobs_atomic()
