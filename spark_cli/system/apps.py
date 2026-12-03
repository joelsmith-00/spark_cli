"""Allowlisted local application and path opening via xdg-open / gtk-launch (~/.spark/apps.toml).

Security model:
- No arbitrary shell command execution or `run-command` tool exists.
- `open_path(path)` strictly enforces Stage 6 `check_path` allowlist and uses `xdg-open` with `shell=False`.
- `open_app(name)` strictly validates against `~/.spark/apps.toml` allowlisted categories/apps
  and launches via `gtk-launch` (desktop entries) or resolved binary with `shell=False`.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
import tomli_w

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path

DEFAULT_APPS: dict[str, list[str]] = {
    "browser": ["google-chrome", "chromium", "chromium-browser", "firefox", "xdg-open"],
    "file_manager": ["nautilus", "dolphin", "thunar", "nemo", "pcmanfm", "xdg-open"],
    "text_editor": ["code", "gedit", "kate", "mousepad", "xed", "pluma", "xdg-open"],
}

_UNSAFE_APP_CHARS = re.compile(r"[;&|`$<>()\\!\n\r\t\s]")


class AppsPolicy(BaseModel):
    """Allowlisted desktop application categories/commands stored in ~/.spark/apps.toml."""

    apps: dict[str, list[str]] = Field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_APPS.items()}
    )


def get_apps_toml_path() -> Path:
    """Return path to ~/.spark/apps.toml."""
    return get_spark_home() / "apps.toml"


def load_apps_policy() -> AppsPolicy:
    """Load ~/.spark/apps.toml, writing default browser/file_manager/text_editor entries on first run."""
    ensure_spark_home()
    path = get_apps_toml_path()
    if not path.exists():
        pol = AppsPolicy()
        save_apps_policy(pol)
        return pol
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        raw_apps = data.get("apps", {})
        if not isinstance(raw_apps, dict) or not raw_apps:
            pol = AppsPolicy()
            save_apps_policy(pol)
            return pol
        cleaned: dict[str, list[str]] = {}
        for cat, items in raw_apps.items():
            if isinstance(items, list):
                cleaned[str(cat)] = [str(x).strip() for x in items if str(x).strip()]
        return AppsPolicy(apps=cleaned or {k: list(v) for k, v in DEFAULT_APPS.items()})
    except Exception:
        return AppsPolicy()


def save_apps_policy(policy: AppsPolicy) -> None:
    """Persist AppsPolicy cleanly to ~/.spark/apps.toml."""
    ensure_spark_home()
    get_apps_toml_path().write_text(
        tomli_w.dumps({"apps": policy.apps}),
        encoding="utf-8",
    )


def list_allowed_apps() -> dict[str, list[str]]:
    """Return configured allowlisted application categories and names."""
    return load_apps_policy().apps


def _validate_app_token(name: str) -> str:
    """Reject empty app names, path separators, or shell metacharacters."""
    cleaned = (name or "").strip()
    if not cleaned:
        raise PermissionError("Application name cannot be empty.")
    if "/" in cleaned or "\\" in cleaned or _UNSAFE_APP_CHARS.search(cleaned):
        raise PermissionError(
            f"Blocked unsafe application identifier '{name}': path separators, spaces, and shell characters are not allowed."
        )
    return cleaned


def add_allowed_app(category: str, app_name: str) -> AppsPolicy:
    """Add an app token to a category in ~/.spark/apps.toml."""
    cat = _validate_app_token(category)
    tok = _validate_app_token(app_name)
    pol = load_apps_policy()
    items = pol.apps.setdefault(cat, [])
    if tok not in items:
        items.append(tok)
    save_apps_policy(pol)
    return load_apps_policy()


def remove_allowed_app(app_name: str) -> AppsPolicy:
    """Remove an app token from all categories in ~/.spark/apps.toml."""
    tok = (app_name or "").strip()
    pol = load_apps_policy()
    for cat in list(pol.apps.keys()):
        pol.apps[cat] = [x for x in pol.apps[cat] if x != tok]
    save_apps_policy(pol)
    return load_apps_policy()


def open_path(
    path: str | Path,
    *,
    run_id: str = "apps",
    launcher: Optional[Callable[..., Any]] = None,
) -> Path:
    """Open an allowlisted local file or directory using `xdg-open` (never shell=True)."""
    try:
        resolved = check_path(path, mode="read")
    except PermissionError as err:
        log_audit_event(run_id, f"open_path({path})", "BLOCKED", "blocked", str(err))
        raise

    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: '{resolved}'")

    xdg_bin = shutil.which("xdg-open")
    if launcher is None and not xdg_bin:
        raise FileNotFoundError("xdg-open is not installed on this system.")

    cmd = [xdg_bin or "xdg-open", str(resolved)]
    spawn = launcher or subprocess.Popen
    spawn(
        cmd,
        shell=False,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    log_audit_event(run_id, f"open_path({resolved})", "SAFE", "allowed", "Opened via xdg-open")
    return resolved


def open_app(
    name: str,
    target: Optional[str | Path] = None,
    *,
    run_id: str = "apps",
    launcher: Optional[Callable[..., Any]] = None,
) -> list[str]:
    """Launch an allowlisted app by name or category ('browser', 'file_manager', 'text_editor')."""
    try:
        token = _validate_app_token(name)
    except PermissionError as err:
        log_audit_event(run_id, f"open_app({name})", "BLOCKED", "blocked", str(err))
        raise

    pol = load_apps_policy()
    low = token.lower()

    # Collect candidates from category match OR exact app name match across categories
    candidates: list[str] = []
    for cat, entries in pol.apps.items():
        if cat.lower() == low:
            candidates.extend(entries)
            break
    if not candidates:
        for entries in pol.apps.values():
            for ent in entries:
                if ent.lower() == low:
                    candidates.append(ent)

    if not candidates:
        err_msg = (
            f"Application '{token}' is not in ~/.spark/apps.toml allowlist. "
            f"Allowed entries: {pol.apps}"
        )
        log_audit_event(run_id, f"open_app({token})", "BLOCKED", "blocked", err_msg)
        raise PermissionError(err_msg)

    target_args: list[str] = []
    if target is not None:
        try:
            checked_target = check_path(target, mode="read")
        except PermissionError as err:
            log_audit_event(run_id, f"open_app({token}, {target})", "BLOCKED", "blocked", str(err))
            raise
        target_args.append(str(checked_target))

    chosen_cmd: Optional[list[str]] = None
    for cand in candidates:
        if cand.endswith(".desktop"):
            gtk_bin = shutil.which("gtk-launch")
            if gtk_bin or launcher is not None:
                chosen_cmd = [gtk_bin or "gtk-launch", cand, *target_args]
                break
        else:
            resolved_bin = shutil.which(cand)
            if resolved_bin:
                chosen_cmd = [resolved_bin, *target_args]
                break
            if launcher is not None:
                chosen_cmd = [cand, *target_args]
                break

    if chosen_cmd is None:
        raise FileNotFoundError(
            f"None of the allowlisted executables for '{token}' are installed: {candidates}"
        )

    spawn = launcher or subprocess.Popen
    spawn(
        chosen_cmd,
        shell=False,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    log_audit_event(
        run_id,
        f"open_app({os.path.basename(chosen_cmd[0])})",
        "CAUTION",
        "allowed",
        f"Launched allowlisted app for '{token}'",
    )
    return chosen_cmd
