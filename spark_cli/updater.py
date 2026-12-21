"""Release checker and interactive updater (`spark update`, `spark version --check`)."""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Optional

import httpx
from pydantic import BaseModel, Field

from spark_cli import __version__

_PLACEHOLDER_HOSTS = ("example.invalid", "OWNER/spark_cli", "owner/spark_cli")


class ReleaseInfo(BaseModel):
    """Metadata describing the latest GitHub release."""

    tag_name: str
    version: tuple[int, int, int] = (0, 0, 0)
    html_url: str = ""
    zipball_url: str = ""
    body: str = ""
    repo_url: str = ""


class UpdateCheckResult(BaseModel):
    """Comparison between installed version and latest upstream release."""

    current_version: str
    latest_version: str = ""
    update_available: bool = False
    release: Optional[ReleaseInfo] = None
    repo_url: str = ""
    note: str = ""


def parse_semver(raw: str) -> tuple[int, int, int]:
    """Parse ``v1.2.3`` or ``1.2.3`` into a comparable 3-tuple of ints."""
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", str(raw or "").strip())
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def normalize_github_repo_url(raw_url: str) -> str:
    """Convert git SSH or .git HTTPS URLs into canonical ``https://github.com/owner/repo``."""
    s = str(raw_url or "").strip()
    if not s:
        return ""
    m_ssh = re.match(r"^git@github\.com:([^/]+/[^/]+?)(?:\.git)?/?$", s)
    if m_ssh:
        return f"https://github.com/{m_ssh.group(1)}"
    if "github.com/" in s:
        s = re.sub(r"\.git/?$", "", s).rstrip("/")
        m_http = re.search(r"https?://github\.com/([^/]+/[^/]+)$", s)
        if m_http:
            return f"https://github.com/{m_http.group(1)}"
    return s.rstrip("/")


def resolve_repo_url(repo_dir: Optional[Path] = None) -> str:
    """Resolve upstream repo URL from SPARK_REPO_URL, git origin remote, or package metadata."""
    env_url = os.environ.get("SPARK_REPO_URL", "").strip()
    if env_url:
        return normalize_github_repo_url(env_url)

    check_dir = repo_dir or Path(__file__).resolve().parents[1]
    if (check_dir / ".git").exists():
        try:
            remote_out = subprocess.check_output(
                ["git", "remote", "get-url", "origin"],
                cwd=str(check_dir),
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            if remote_out:
                return normalize_github_repo_url(remote_out)
        except Exception:
            pass

    try:
        meta = importlib.metadata.metadata("spark_cli")
        for line in meta.get_all("Project-URL") or ():
            if "," in line:
                label, val = [x.strip() for x in line.split(",", 1)]
                if label.lower() in ("repository", "homepage") and "github.com/" in val:
                    return normalize_github_repo_url(val)
    except Exception:
        pass

    return "https://github.com/OWNER/spark_cli"


def github_latest_release_api_url(repo_url: str) -> str:
    """Return the GitHub REST API releases/latest endpoint for *repo_url*."""
    canon = normalize_github_repo_url(repo_url)
    m = re.match(r"^https?://github\.com/([^/]+/[^/]+)$", canon)
    if not m:
        raise ValueError(f"Unsupported repository URL for release check: '{repo_url}'")
    return f"https://api.github.com/repos/{m.group(1)}/releases/latest"


def _default_fetch_release(api_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        resp = client.get(
            api_url,
            headers={"Accept": "application/vnd.github+json", "User-Agent": f"spark-cli/{__version__}"},
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("Unexpected JSON payload from GitHub releases API.")
        return data


def check_for_updates(
    *,
    repo_url: Optional[str] = None,
    current_version: str = __version__,
    fetch_fn: Optional[Callable[[str], dict[str, Any]]] = None,
) -> UpdateCheckResult:
    """Query latest GitHub release tag and compare against *current_version* cleanly."""
    api_override = os.environ.get("SPARK_UPDATE_API_URL", "").strip()
    if api_override and api_override.startswith(("http://127.0.0.1:", "http://localhost:")):
        api_url = api_override
        resolved_repo = normalize_github_repo_url(repo_url) if repo_url else "https://example.invalid/spark_cli"
    else:
        resolved_repo = normalize_github_repo_url(repo_url or resolve_repo_url())
        if not resolved_repo or any(ph in resolved_repo for ph in _PLACEHOLDER_HOSTS):
            return UpdateCheckResult(
                current_version=current_version,
                repo_url=resolved_repo,
                note="Repository URL is still a placeholder; set origin remote or SPARK_REPO_URL to check GitHub releases.",
            )
        api_url = github_latest_release_api_url(resolved_repo)
    fetcher = fetch_fn or _default_fetch_release
    payload = fetcher(api_url)

    tag = str(payload.get("tag_name") or "").strip()
    latest_ver = parse_semver(tag)
    cur_ver = parse_semver(current_version)
    rel = ReleaseInfo(
        tag_name=tag,
        version=latest_ver,
        html_url=str(payload.get("html_url") or f"{resolved_repo}/releases"),
        zipball_url=str(payload.get("zipball_url") or ""),
        body=str(payload.get("body") or "").strip(),
        repo_url=resolved_repo,
    )
    return UpdateCheckResult(
        current_version=current_version,
        latest_version=".".join(str(x) for x in latest_ver) if tag else "",
        update_available=bool(tag and latest_ver > cur_ver),
        release=rel,
        repo_url=resolved_repo,
        note="Update available" if (tag and latest_ver > cur_ver) else "Already up to date",
    )


def apply_update(
    release: ReleaseInfo,
    *,
    checkout_dir: Optional[Path] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> tuple[bool, str]:
    """Update local git checkout + editable/venv package using the current Python interpreter.

    Never performs a force reset or silent overwrite; uses `git pull --ff-only` when inside git.
    """
    exec_fn = runner or subprocess.run
    pkg_root = checkout_dir or Path(__file__).resolve().parents[1]

    if (pkg_root / ".git").exists():
        pull = exec_fn(
            ["git", "pull", "--ff-only"],
            cwd=str(pkg_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if pull.returncode != 0:
            err = (pull.stderr or pull.stdout or "git pull --ff-only failed").strip()
            return False, f"Git pull stopped cleanly: {err}"
        install_target = f"{pkg_root}[docs]"
    else:
        src = release.zipball_url or f"git+{release.repo_url}.git@{release.tag_name}"
        install_target = src

    pip_proc = exec_fn(
        [sys.executable, "-m", "pip", "install", "--upgrade", install_target],
        cwd=str(pkg_root) if pkg_root.exists() else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if pip_proc.returncode != 0:
        err = (pip_proc.stderr or pip_proc.stdout or "pip install --upgrade failed").strip()
        return False, f"Package upgrade failed: {err}"

    return True, f"Updated Spark CLI to {release.tag_name}."
