"""Append-only redacted safety audit log and kill-switch control (~/.spark/STOP)."""

from __future__ import annotations

import contextvars
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Optional

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.secrets import redact_secrets

_CURRENT_JOB_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "spark_current_job_id", default=None
)


def set_current_job_id(job_id: Optional[str]) -> contextvars.Token[Optional[str]]:
    """Bind a background job ID to the current async/thread execution context for audit logs."""
    return _CURRENT_JOB_ID.set(job_id)


def reset_current_job_id(token: contextvars.Token[Optional[str]]) -> None:
    """Restore previous job ID binding."""
    _CURRENT_JOB_ID.reset(token)


def get_current_job_id() -> Optional[str]:
    """Return active background job ID from context, or None."""
    return _CURRENT_JOB_ID.get()


def get_audit_log_path() -> Path:
    """Return path to ~/.spark/audit.log."""
    return get_spark_home() / "audit.log"


def get_stop_file_path() -> Path:
    """Return path to the kill-switch file ~/.spark/STOP."""
    return get_spark_home() / "STOP"


def is_stop_requested() -> bool:
    """Return True when the ~/.spark/STOP kill-switch file exists."""
    return get_stop_file_path().exists()


def write_stop_file(reason: str = "Stopped by spark stop") -> Path:
    """Create ~/.spark/STOP so running Spark agents halt cleanly at the next step."""
    ensure_spark_home()
    stop_path = get_stop_file_path()
    stop_path.write_text(
        f"{datetime.now().isoformat(timespec='seconds')} | {reason}\n",
        encoding="utf-8",
    )
    return stop_path


def clear_stop_file() -> None:
    """Remove ~/.spark/STOP if present."""
    stop_path = get_stop_file_path()
    if stop_path.exists():
        stop_path.unlink()


def log_audit_event(
    run_id: str,
    action: str,
    risk_level: str,
    decision: str,
    reason: str,
    url: str = "",
    job_id: Optional[str] = None,
) -> dict[str, Any]:
    """Append one redacted JSON-lines record to ~/.spark/audit.log."""
    ensure_spark_home()
    eff_job_id = job_id if job_id is not None else _CURRENT_JOB_ID.get()
    entry: dict[str, Any] = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "action": redact_secrets(action or ""),
        "risk_level": risk_level,
        "decision": decision,
        "reason": redact_secrets(reason or ""),
        "url": redact_secrets(url or ""),
    }
    if eff_job_id:
        entry["job_id"] = str(eff_job_id)
    audit_path = get_audit_log_path()
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read_audit_log(
    limit: Optional[int] = None,
    run_id: Optional[str] = None,
    risk: Optional[str] = None,
    job_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Read audit log entries filtered optionally by run_id, risk level, and/or job_id."""
    audit_path = get_audit_log_path()
    if not audit_path.exists():
        return []

    records: list[dict[str, Any]] = []
    risk_upper = risk.strip().upper() if risk else None
    run_filter = run_id.strip() if run_id else None
    job_filter = job_id.strip() if job_id else None

    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if run_filter and item.get("run_id") != run_filter:
            continue
        if risk_upper and str(item.get("risk_level", "")).upper() != risk_upper:
            continue
        if job_filter and item.get("job_id") != job_filter:
            continue
        records.append(item)

    if limit is not None and limit >= 0:
        return records[-limit:] if limit > 0 else []
    return records
