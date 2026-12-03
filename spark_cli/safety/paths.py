"""Path allowlist foundation (~/.spark/access.toml) and symlink-safe path checks.

Note: file delete actions are NOT implemented in Stage 6. Any future delete
support MUST move files into ~/.spark/trash instead of unlinking directly.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional, Sequence
import tomllib

from pydantic import BaseModel, Field
import tomli_w

from spark_cli.config import ensure_spark_home, get_spark_home, load_config


class AccessPolicy(BaseModel):
    """Allowed filesystem root directories persisted in ~/.spark/access.toml."""

    allowed_roots: list[str] = Field(default_factory=list)


def get_access_toml_path() -> Path:
    """Return path to ~/.spark/access.toml."""
    return get_spark_home() / "access.toml"


def _default_downloads_root() -> str:
    """Resolve the default downloads root directory."""
    try:
        dl = load_config().downloads_dir
    except Exception:
        dl = "./downloads"
    return str(Path(dl).expanduser().resolve())


def _always_denied_paths() -> tuple[Path, ...]:
    """Return sensitive system and hidden credential directories always denied."""
    home = Path.home().expanduser().resolve()
    spark_profiles = (get_spark_home() / "profiles").resolve()
    return (
        (home / ".ssh").resolve(),
        (home / ".gnupg").resolve(),
        (home / ".config").resolve(),
        (home / ".aws").resolve(),
        spark_profiles,
        Path("/etc").resolve(),
        Path("/proc").resolve(),
        Path("/sys").resolve(),
        Path("/boot").resolve(),
    )


def _is_under(candidate: Path, parent: Path) -> bool:
    """Return True if ``candidate`` equals or is inside ``parent``."""
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def load_access_policy() -> AccessPolicy:
    """Load ~/.spark/access.toml, defaulting to the downloads directory."""
    ensure_spark_home()
    path = get_access_toml_path()
    if not path.exists():
        policy = AccessPolicy(allowed_roots=[_default_downloads_root()])
        save_access_policy(policy)
        return policy
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        roots = [
            str(Path(r).expanduser().resolve())
            for r in data.get("allowed_roots", [])
            if str(r).strip()
        ]
        if not roots:
            roots = [_default_downloads_root()]
        return AccessPolicy(allowed_roots=roots)
    except Exception:
        return AccessPolicy(allowed_roots=[_default_downloads_root()])


def save_access_policy(policy: AccessPolicy) -> None:
    """Persist AccessPolicy to ~/.spark/access.toml."""
    ensure_spark_home()
    normalized = []
    for r in policy.allowed_roots:
        resolved = str(Path(r).expanduser().resolve())
        if resolved not in normalized:
            normalized.append(resolved)
    get_access_toml_path().write_text(
        tomli_w.dumps({"allowed_roots": normalized}),
        encoding="utf-8",
    )


def list_allowed_roots() -> list[str]:
    """Return the list of configured allowed root directories."""
    return load_access_policy().allowed_roots


def add_allowed_root(folder: str) -> AccessPolicy:
    """Add a folder to ~/.spark/access.toml allowed_roots (blocking sensitive system folders)."""
    resolved = Path(os.path.realpath(str(Path(folder).expanduser())))
    for denied in _always_denied_paths():
        if _is_under(resolved, denied) or _is_under(denied, resolved):
            # Adding /home/user when ~/.ssh exists is allowed because check_path blocks ~/.ssh anyway,
            # but directly adding ~/.ssh or /etc is refused cleanly.
            if _is_under(resolved, denied):
                raise PermissionError(
                    f"Cannot allow sensitive folder '{resolved}' (inside denied path '{denied}')."
                )
    policy = load_access_policy()
    root_str = str(resolved)
    if root_str not in policy.allowed_roots:
        policy.allowed_roots.append(root_str)
    save_access_policy(policy)
    return load_access_policy()


def remove_allowed_root(folder: str) -> AccessPolicy:
    """Remove a folder from ~/.spark/access.toml allowed_roots."""
    resolved = str(Path(os.path.realpath(str(Path(folder).expanduser()))))
    policy = load_access_policy()
    policy.allowed_roots = [
        r for r in policy.allowed_roots if str(Path(r).expanduser().resolve()) != resolved
    ]
    save_access_policy(policy)
    return load_access_policy()


def check_path(
    path: str | Path,
    mode: Literal["read", "write"] = "read",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Resolve symlinks and '..' and verify ``path`` is inside allowed roots and never sensitive dirs.

    Args:
        path: Target filesystem path to check.
        mode: Access mode ('read' or 'write').
        extra_allowed_roots: Optional additional roots explicitly permitted by a caller.

    Returns:
        Canonical resolved Path if allowed.

    Raises:
        PermissionError: If path resolves to a denied system/hidden folder or outside allowed roots.
        ValueError: If mode is invalid.
    """
    if mode not in ("read", "write"):
        raise ValueError(f"Invalid access mode '{mode}'. Use 'read' or 'write'.")

    raw_expanded = Path(path).expanduser()
    resolved = Path(os.path.realpath(str(raw_expanded)))

    # 1. Always deny sensitive hidden/system directories even inside an allowed root or via symlink
    for denied in _always_denied_paths():
        if _is_under(resolved, denied):
            raise PermissionError(
                f"Access denied ({mode}): '{resolved}' is inside protected directory '{denied}'."
            )
        # Also block unresolved path matching denied folder before symlink resolution
        raw_abs = Path(os.path.abspath(str(raw_expanded)))
        if _is_under(raw_abs, denied):
            raise PermissionError(
                f"Access denied ({mode}): '{raw_abs}' is inside protected directory '{denied}'."
            )

    # 2. Must reside within configured allowed_roots (or explicit caller roots)
    allowed_candidates: list[Path] = [
        Path(os.path.realpath(str(Path(r).expanduser())))
        for r in load_access_policy().allowed_roots
    ]
    if extra_allowed_roots:
        for r in extra_allowed_roots:
            allowed_candidates.append(Path(os.path.realpath(str(Path(r).expanduser()))))

    if any(_is_under(resolved, root) for root in allowed_candidates):
        return resolved

    allowed_str = ", ".join(str(r) for r in allowed_candidates) or "(none)"
    raise PermissionError(
        f"Access denied ({mode}): '{resolved}' is outside allowed roots ({allowed_str}). "
        "Add a root via: spark access add <folder>"
    )
