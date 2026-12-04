"""Desktop and optional Telegram notifications for Spark CLI."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tomllib
from typing import Any, Optional

import httpx
from pydantic import BaseModel
import tomli_w

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.secrets import redact_secrets

TELEGRAM_TOKEN_ENV = "SPARK_TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID_ENV = "SPARK_TELEGRAM_CHAT_ID"
DEFAULT_NOTIFY_AFTER_S = 60.0


class NotifySettings(BaseModel):
    """Non-secret notification preferences stored at ~/.spark/notify.toml."""

    desktop_enabled: bool = True
    telegram_enabled: bool = False
    telegram_chat_id: str = ""
    notify_after_seconds: float = DEFAULT_NOTIFY_AFTER_S


def get_notify_toml_path() -> Path:
    """Return path to ~/.spark/notify.toml."""
    return get_spark_home() / "notify.toml"


def load_notify_settings() -> NotifySettings:
    """Load notification preferences (bot token always stays strictly in env var)."""
    ensure_spark_home()
    path = get_notify_toml_path()
    if not path.exists():
        settings = NotifySettings()
        save_notify_settings(settings)
        return settings
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        # Never persist or read bot_token from file
        data.pop("bot_token", None)
        data.pop("telegram_bot_token", None)
        return NotifySettings(**data)
    except Exception:
        return NotifySettings()


def save_notify_settings(settings: NotifySettings) -> None:
    """Save non-secret notification preferences cleanly."""
    ensure_spark_home()
    payload = settings.model_dump()
    get_notify_toml_path().write_text(tomli_w.dumps(payload), encoding="utf-8")


def send_desktop_notification(title: str, body: str) -> tuple[bool, str]:
    """Send desktop notification via ``notify-send``, degrading gracefully if unavailable."""
    exe = shutil.which("notify-send")
    if not exe:
        return False, "notify-send not found on PATH; desktop notification skipped cleanly."

    clean_title = redact_secrets(title)[:120]
    clean_body = redact_secrets(body)[:300]
    try:
        proc = subprocess.run(
            [exe, clean_title, clean_body],
            shell=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return True, "Desktop notification sent via notify-send."
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return False, f"notify-send unavailable in current session: {err}"
    except Exception as exc:
        return False, f"notify-send failed cleanly: {exc}"


def send_telegram_notification(
    title: str,
    body: str,
    *,
    chat_id: Optional[str] = None,
    post_fn: Optional[Any] = None,
) -> tuple[bool, str]:
    """Send notification to Telegram bot webhook using ``SPARK_TELEGRAM_BOT_TOKEN``."""
    token = (os.environ.get(TELEGRAM_TOKEN_ENV) or "").strip()
    if not token:
        return False, f"{TELEGRAM_TOKEN_ENV} not set; Telegram skipped."

    settings = load_notify_settings()
    resolved_chat = (
        chat_id
        or os.environ.get(TELEGRAM_CHAT_ID_ENV)
        or settings.telegram_chat_id
        or ""
    ).strip()
    if not resolved_chat:
        return False, f"Telegram chat ID not set ({TELEGRAM_CHAT_ID_ENV} or ~/.spark/notify.toml)."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    msg = redact_secrets(f"{title}\n{body}").replace(token, "[REDACTED]")[:3500]
    payload = {"chat_id": resolved_chat, "text": msg}

    try:
        sender = post_fn or httpx.post
        resp = sender(url, json=payload, timeout=8.0)
        code = getattr(resp, "status_code", 200)
        if 200 <= int(code) < 300:
            return True, "Telegram notification sent."
        return False, f"Telegram API returned status {code}."
    except Exception as exc:
        safe_err = redact_secrets(str(exc)).replace(token, "[REDACTED]")
        return False, f"Telegram request failed: {safe_err}"


def dispatch_notification(
    title: str,
    body: str,
    *,
    settings: Optional[NotifySettings] = None,
) -> dict[str, Any]:
    """Send notifications across enabled channels cleanly without raising or leaking secrets."""
    cfg = settings or load_notify_settings()
    results: dict[str, Any] = {}

    if cfg.desktop_enabled:
        ok, msg = send_desktop_notification(title, body)
        results["desktop"] = {"ok": ok, "message": msg}
    else:
        results["desktop"] = {"ok": False, "message": "Desktop notifications disabled."}

    token_present = bool((os.environ.get(TELEGRAM_TOKEN_ENV) or "").strip())
    if cfg.telegram_enabled or token_present:
        ok, msg = send_telegram_notification(title, body)
        results["telegram"] = {"ok": ok, "message": msg}
    else:
        results["telegram"] = {"ok": False, "message": "Telegram not configured."}

    return results


def maybe_notify_completion(
    label: str,
    *,
    success: Optional[bool],
    duration_s: float = 0.0,
    message: str = "",
    needs_human: bool = False,
    force: bool = False,
) -> Optional[dict[str, Any]]:
    """Notify when a run lasts >60s, needs human intervention, or ``force=True``."""
    settings = load_notify_settings()
    if not force and not needs_human and duration_s <= settings.notify_after_seconds:
        return None

    if needs_human:
        status_label = "NEEDS HUMAN"
    elif success is True:
        status_label = "COMPLETED"
    else:
        status_label = "FAILED"

    title = f"Spark CLI [{status_label}]: {label[:60]}"
    body = redact_secrets(f"{message} ({duration_s:.1f}s)".strip())
    return dispatch_notification(title, body, settings=settings)
