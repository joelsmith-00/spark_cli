"""Cron parser, schedule registry (~/.spark/schedule.toml), and unattended strict runner."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any, Callable, Optional
import uuid

from pydantic import BaseModel, Field
from rich.console import Console
import tomli_w

from spark_cli.agent.loop import run_task
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.notify import maybe_notify_completion
from spark_cli.providers import BaseProvider, get_provider
from spark_cli.recipes.registry import get_recipe_by_name
from spark_cli.recipes.runner import run_recipe, try_route_and_run_recipe
from spark_cli.safety.audit import is_stop_requested, log_audit_event
from spark_cli.safety.confirm import (
    UnattendedApprovalRequired,
    reset_unattended_guard,
    set_unattended_guard,
)
from spark_cli.safety.policy import is_denied_url, load_domain_policy
from spark_cli.safety.risk import RiskLevel
from spark_cli.ui.theme import create_console

_CRON_MACROS: dict[str, str] = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
}

CRON_BLOCK_BEGIN = "# BEGIN SPARK SCHEDULE"
CRON_BLOCK_END = "# END SPARK SCHEDULE"


class ScheduleEntry(BaseModel):
    """Single scheduled job persisted inside ~/.spark/schedule.toml."""

    id: str
    cron: str
    task: str
    url: Optional[str] = None
    recipe: Optional[str] = None
    profile: str = "default"
    paused: bool = False
    approved_low_risk: list[str] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    last_run_at: Optional[str] = None
    last_status: Optional[str] = None
    last_run_id: Optional[str] = None
    last_error: Optional[str] = None


def get_schedule_toml_path() -> Path:
    """Return path to ~/.spark/schedule.toml."""
    ensure_spark_home()
    return get_spark_home() / "schedule.toml"


def get_schedules_lock_dir() -> Path:
    """Return ~/.spark/schedules/ for lockfiles and runtime metadata."""
    ensure_spark_home()
    sdir = get_spark_home() / "schedules"
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir


def _normalize_cron(expr: str) -> list[str]:
    raw = (expr or "").strip().lower()
    expanded = _CRON_MACROS.get(raw, expr.strip())
    parts = expanded.split()
    if len(parts) != 5:
        raise ValueError(
            f"Invalid cron expression '{expr}'. Expected 5 fields (minute hour day month weekday)."
        )
    return parts


def _parse_cron_field(
    field_str: str,
    minimum: int,
    maximum: int,
    *,
    is_dow: bool = False,
) -> tuple[set[int], bool]:
    """Parse one cron field into allowed ints and whether wildcard '*' was used."""
    raw = field_str.strip()
    is_wildcard = raw == "*"
    allowed: set[int] = set()

    for token in raw.split(","):
        piece = token.strip()
        if not piece:
            raise ValueError(f"Empty cron segment in '{field_str}'.")

        step = 1
        if "/" in piece:
            base, step_s = piece.split("/", 1)
            if not step_s.isdigit() or int(step_s) <= 0:
                raise ValueError(f"Invalid cron step '{piece}'.")
            step = int(step_s)
        else:
            base = piece

        if base == "*":
            lo, hi = minimum, maximum
        elif "-" in base:
            lo_s, hi_s = base.split("-", 1)
            if not (lo_s.isdigit() and hi_s.isdigit()):
                raise ValueError(f"Invalid cron range '{piece}'.")
            lo, hi = int(lo_s), int(hi_s)
        else:
            if not base.isdigit():
                raise ValueError(f"Invalid cron value '{piece}'.")
            lo = hi = int(base)

        if is_dow:
            if lo == 7:
                lo = 0
            if hi == 7:
                hi = 7

        if lo < minimum or hi > (7 if is_dow else maximum) or lo > hi:
            raise ValueError(
                f"Cron value '{piece}' out of range [{minimum}..{maximum}]."
            )

        for val in range(lo, hi + 1, step):
            allowed.add(0 if (is_dow and val == 7) else val)

    return allowed, is_wildcard


def validate_cron(expr: str) -> str:
    """Validate cron syntax and return canonical 5-field (or macro) expression."""
    parts = _normalize_cron(expr)
    _parse_cron_field(parts[0], 0, 59)
    _parse_cron_field(parts[1], 0, 23)
    _parse_cron_field(parts[2], 1, 31)
    _parse_cron_field(parts[3], 1, 12)
    _parse_cron_field(parts[4], 0, 6, is_dow=True)
    return " ".join(parts)


def cron_matches(expr: str, dt: datetime) -> bool:
    """Return True if ``dt`` matches cron schedule ``expr`` at minute resolution."""
    parts = _normalize_cron(expr)
    mins, _ = _parse_cron_field(parts[0], 0, 59)
    hrs, _ = _parse_cron_field(parts[1], 0, 23)
    doms, dom_wild = _parse_cron_field(parts[2], 1, 31)
    months, _ = _parse_cron_field(parts[3], 1, 12)
    dows, dow_wild = _parse_cron_field(parts[4], 0, 6, is_dow=True)

    if dt.minute not in mins or dt.hour not in hrs or dt.month not in months:
        return False

    # Python weekday(): Monday=0..Sunday=6 -> cron: Sunday=0, Monday=1..Saturday=6
    cron_dow = (dt.weekday() + 1) % 7
    if dom_wild and dow_wild:
        return True
    if dom_wild:
        return cron_dow in dows
    if dow_wild:
        return dt.day in doms
    return (dt.day in doms) or (cron_dow in dows)


def next_run_after(expr: str, after: Optional[datetime] = None) -> datetime:
    """Compute the next matching run timestamp strictly after ``after``."""
    validate_cron(expr)
    cur = (after or datetime.now()).replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit = cur + timedelta(days=366)
    while cur <= limit:
        if cron_matches(expr, cur):
            return cur
        cur += timedelta(minutes=1)
    raise ValueError(f"Could not find next occurrence within 1 year for '{expr}'.")


def is_schedule_due(entry: ScheduleEntry, now: Optional[datetime] = None) -> bool:
    """Return True when ``entry`` is active and has an unexecuted due cron slot."""
    if entry.paused:
        return False
    cur_min = (now or datetime.now()).replace(second=0, microsecond=0)
    last_dt: Optional[datetime] = None
    if entry.last_run_at:
        try:
            last_dt = datetime.fromisoformat(entry.last_run_at).replace(
                second=0, microsecond=0
            )
            if last_dt >= cur_min:
                return False
        except ValueError:
            last_dt = None

    if cron_matches(entry.cron, cur_min):
        return True

    # Handle slight tick drift (check missed minute slots since last_run_at up to 60m back)
    if last_dt is not None:
        lookback_start = max(last_dt + timedelta(minutes=1), cur_min - timedelta(minutes=60))
        probe = lookback_start
        while probe <= cur_min:
            if cron_matches(entry.cron, probe):
                return True
            probe += timedelta(minutes=1)
    return False


def load_schedules() -> list[ScheduleEntry]:
    """Load all schedules from ~/.spark/schedule.toml."""
    path = get_schedule_toml_path()
    if not path.exists():
        return []
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        out: list[ScheduleEntry] = []
        for item in raw.get("schedules", []):
            if isinstance(item, dict):
                out.append(ScheduleEntry(**item))
        return out
    except Exception:
        return []


def save_schedules(entries: list[ScheduleEntry]) -> None:
    """Persist schedules atomically to ~/.spark/schedule.toml."""
    path = get_schedule_toml_path()
    payload = {
        "schedules": [
            {k: v for k, v in e.model_dump().items() if v is not None}
            for e in entries
        ]
    }
    tmp = path.with_suffix(".toml.tmp")
    tmp.write_text(tomli_w.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def get_schedule(schedule_id: str) -> ScheduleEntry:
    """Find a schedule by exact ID (or unambiguous prefix, or 'latest'/'last')."""
    entries = load_schedules()
    for e in entries:
        if e.id == schedule_id:
            return e
    if schedule_id.lower() in ("latest", "last") and entries:
        return entries[-1]
    matches = [e for e in entries if e.id.startswith(schedule_id)]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Schedule '{schedule_id}' not found.")


def _update_entry(updated: ScheduleEntry) -> None:
    entries = load_schedules()
    for idx, e in enumerate(entries):
        if e.id == updated.id:
            entries[idx] = updated
            save_schedules(entries)
            return
    entries.append(updated)
    save_schedules(entries)


def add_schedule(
    cron_expr: str,
    task: str,
    *,
    url: Optional[str] = None,
    recipe: Optional[str] = None,
    profile: str = "default",
    approved_low_risk: Optional[list[str]] = None,
    schedule_id: Optional[str] = None,
) -> ScheduleEntry:
    """Validate cron expression and add a new schedule to ~/.spark/schedule.toml."""
    if (recipe or "").strip().lower() == "gmail-send-files" or any(
        k in (task or "").lower() for k in ("gmail-send-files", "send-files")
    ):
        raise PermissionError(
            "Refused: `gmail-send-files` is DANGEROUS and can NEVER be scheduled for unattended execution."
        )
    canonical_cron = validate_cron(cron_expr)
    if url:
        policy = load_domain_policy()
        if is_denied_url(url, policy):
            raise PermissionError(f"URL '{url}' is blocked by deny_domains policy.")

    entries = load_schedules()
    sid = schedule_id or f"sch_{uuid.uuid4().hex[:6]}"
    if any(e.id == sid for e in entries):
        raise ValueError(f"Schedule ID '{sid}' already exists.")

    entry = ScheduleEntry(
        id=sid,
        cron=canonical_cron,
        task=task.strip(),
        url=url,
        recipe=recipe,
        profile=profile,
        approved_low_risk=list(approved_low_risk or []),
    )
    entries.append(entry)
    save_schedules(entries)
    log_audit_event(
        sid,
        f"schedule_add {canonical_cron}",
        RiskLevel.CAUTION.value,
        "approved",
        f"Added schedule '{entry.task}'",
        url=url or "",
    )
    return entry


def pause_schedule(schedule_id: str) -> ScheduleEntry:
    entry = get_schedule(schedule_id)
    entry.paused = True
    _update_entry(entry)
    return entry


def resume_schedule(schedule_id: str) -> ScheduleEntry:
    entry = get_schedule(schedule_id)
    entry.paused = False
    _update_entry(entry)
    return entry


def remove_schedule(schedule_id: str) -> ScheduleEntry:
    target = get_schedule(schedule_id)
    remaining = [e for e in load_schedules() if e.id != target.id]
    save_schedules(remaining)
    return target


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def _acquire_schedule_lock(schedule_id: str) -> Optional[Path]:
    """Acquire atomic lockfile for ``schedule_id``; return None if an active run overlaps."""
    lock_path = get_schedules_lock_dir() / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', schedule_id)}.lock"
    if lock_path.exists():
        try:
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            pid = int(data.get("pid", 0))
            if _pid_alive(pid):
                return None
        except Exception:
            pass
        try:
            lock_path.unlink()
        except Exception:
            pass

    payload = json.dumps(
        {"pid": os.getpid(), "started_at": datetime.now().isoformat(timespec="seconds")}
    )
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        return lock_path
    except FileExistsError:
        return None


def _needs_human_from_message(msg: str) -> bool:
    low = (msg or "").lower()
    needles = (
        "needs human",
        "login",
        "sign in",
        "2fa",
        "captcha",
        "verification",
        "unattended strict mode",
        "requires human",
    )
    return any(n in low for n in needles)


async def run_schedule_now(
    schedule_id: str,
    *,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
) -> ScheduleEntry:
    """Execute one scheduled task immediately in unattended strict mode."""
    entry = get_schedule(schedule_id)
    if (entry.recipe or "").strip().lower() == "gmail-send-files" or any(
        k in (entry.task or "").lower() for k in ("gmail-send-files", "send-files")
    ):
        raise PermissionError(
            "Refused: `gmail-send-files` is DANGEROUS and can NEVER run unattended in a scheduled job."
        )
    out_console = console or create_console()
    cfg = (config or load_config()).model_copy(
        update={
            "safety_mode": "strict",
            "headless": True,
            "profile": entry.profile,
        }
    )

    if is_stop_requested():
        entry.last_run_at = datetime.now().isoformat(timespec="seconds")
        entry.last_status = "skipped_stop"
        entry.last_error = "STOP file present (~/.spark/STOP)."
        _update_entry(entry)
        log_audit_event(entry.id, "schedule_run", RiskLevel.CAUTION.value, "stopped", entry.last_error)
        maybe_notify_completion(
            entry.task,
            success=False,
            message=entry.last_error,
            needs_human=True,
            force=True,
        )
        return entry

    lock_path = _acquire_schedule_lock(entry.id)
    if lock_path is None:
        entry.last_status = "skipped_overlap"
        entry.last_error = "Previous scheduled run is still active (overlap skipped)."
        _update_entry(entry)
        log_audit_event(entry.id, "schedule_run", RiskLevel.SAFE.value, "skipped", entry.last_error)
        return entry

    token = set_unattended_guard(entry.approved_low_risk)
    run_success = False
    run_id: Optional[str] = None
    outcome_msg = ""
    needs_human = False
    duration_s = 0.0

    try:
        active_provider = provider or get_provider(cfg)
        if entry.recipe:
            rec = get_recipe_by_name(entry.recipe)
            if rec is None:
                outcome_msg = f"Unknown recipe '{entry.recipe}'."
            else:
                rres = await run_recipe(
                    rec,
                    {"url": entry.url} if entry.url else {},
                    provider=active_provider,
                    config=cfg,
                    ui=out_console,
                    headless=True,
                    yolo=False,
                    profile=entry.profile,
                    no_dashboard=True,
                )
                run_success = rres.success
                run_id = rres.run_id
                outcome_msg = rres.message
                duration_s = rres.duration_s
        else:
            routed = await try_route_and_run_recipe(
                entry.task,
                entry.url,
                provider=active_provider,
                config=cfg,
                console=out_console,
                headless=True,
                yolo=False,
                yes=True,
                profile=entry.profile,
                no_dashboard=True,
            )
            if routed is not None:
                run_success = routed.success
                run_id = routed.run_id
                outcome_msg = routed.message
                duration_s = routed.duration_s
            else:
                tres = await run_task(
                    task=entry.task,
                    url=entry.url,
                    provider=active_provider,
                    config=cfg,
                    ui=out_console,
                    headless=True,
                    yolo=False,
                    profile=entry.profile,
                    no_dashboard=True,
                    skip_url_prompt=True,
                )
                run_success = tres.success
                run_id = tres.run_id
                outcome_msg = tres.result_text
                duration_s = tres.duration_s

        needs_human = (not run_success) and _needs_human_from_message(outcome_msg)
    except UnattendedApprovalRequired as exc:
        run_success = False
        outcome_msg = str(exc)
        needs_human = True
    except Exception as exc:
        run_success = False
        outcome_msg = str(exc)
        needs_human = _needs_human_from_message(outcome_msg)
    finally:
        reset_unattended_guard(token)
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass

    entry.last_run_at = datetime.now().isoformat(timespec="seconds")
    entry.last_run_id = run_id
    if run_success:
        entry.last_status = "ok"
        entry.last_error = None
    elif needs_human:
        entry.last_status = "needs_human"
        entry.last_error = outcome_msg
        log_audit_event(
            entry.id,
            f"schedule:{entry.task}",
            RiskLevel.DANGEROUS.value,
            "needs_human",
            outcome_msg,
            url=entry.url or "",
        )
    else:
        entry.last_status = "failed"
        entry.last_error = outcome_msg

    _update_entry(entry)
    maybe_notify_completion(
        entry.task,
        success=run_success,
        duration_s=duration_s,
        message=outcome_msg,
        needs_human=needs_human,
        force=True,
    )
    return entry


async def tick_schedules(
    *,
    now: Optional[datetime] = None,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
) -> list[ScheduleEntry]:
    """Check all schedules and execute every active due schedule."""
    executed: list[ScheduleEntry] = []
    entries = load_schedules()
    for entry in entries:
        if is_schedule_due(entry, now=now):
            updated = await run_schedule_now(
                entry.id,
                config=config,
                provider=provider,
                console=console,
            )
            executed.append(updated)
    return executed


def install_cron_tick(*, run_fn: Optional[Any] = None) -> str:
    """Idempotently install ``* * * * * spark schedule tick`` into user's crontab."""
    crontab_exe = shutil.which("crontab")
    if not crontab_exe and run_fn is None:
        raise RuntimeError("'crontab' command is not installed on this system.")

    runner = run_fn or subprocess.run
    existing = ""
    res_list = runner(
        [crontab_exe or "crontab", "-l"],
        shell=False,
        capture_output=True,
        text=True,
    )
    if getattr(res_list, "returncode", 1) == 0:
        existing = getattr(res_list, "stdout", "") or ""

    # Strip any prior Spark schedule block cleanly
    cleaned_lines: list[str] = []
    inside = False
    for line in existing.splitlines():
        if line.strip() == CRON_BLOCK_BEGIN:
            inside = True
            continue
        if line.strip() == CRON_BLOCK_END:
            inside = False
            continue
        if not inside:
            cleaned_lines.append(line)

    log_file = get_spark_home() / "schedule.log"
    cron_line = f"* * * * * {sys.executable} -m spark_cli.main schedule tick >> {log_file} 2>&1"
    cleaned_lines.extend([CRON_BLOCK_BEGIN, cron_line, CRON_BLOCK_END])
    new_crontab = "\n".join(l for l in cleaned_lines if l is not None).strip() + "\n"

    res_write = runner(
        [crontab_exe or "crontab", "-"],
        input=new_crontab,
        shell=False,
        capture_output=True,
        text=True,
    )
    if getattr(res_write, "returncode", 1) != 0:
        err = getattr(res_write, "stderr", "") or "failed writing crontab"
        raise RuntimeError(f"Failed to install cron entry: {err}")
    return cron_line


def uninstall_cron_tick(*, run_fn: Optional[Any] = None) -> bool:
    """Remove Spark's managed block from the user's crontab."""
    crontab_exe = shutil.which("crontab")
    if not crontab_exe and run_fn is None:
        raise RuntimeError("'crontab' command is not installed on this system.")

    runner = run_fn or subprocess.run
    res_list = runner(
        [crontab_exe or "crontab", "-l"],
        shell=False,
        capture_output=True,
        text=True,
    )
    if getattr(res_list, "returncode", 1) != 0:
        return False

    existing = getattr(res_list, "stdout", "") or ""
    if CRON_BLOCK_BEGIN not in existing:
        return False

    cleaned_lines: list[str] = []
    inside = False
    for line in existing.splitlines():
        if line.strip() == CRON_BLOCK_BEGIN:
            inside = True
            continue
        if line.strip() == CRON_BLOCK_END:
            inside = False
            continue
        if not inside:
            cleaned_lines.append(line)

    new_crontab = ("\n".join(cleaned_lines).strip() + "\n") if any(l.strip() for l in cleaned_lines) else ""
    res_write = runner(
        [crontab_exe or "crontab", "-"],
        input=new_crontab,
        shell=False,
        capture_output=True,
        text=True,
    )
    if getattr(res_write, "returncode", 1) != 0:
        err = getattr(res_write, "stderr", "") or "failed updating crontab"
        raise RuntimeError(f"Failed to update crontab: {err}")
    return True
