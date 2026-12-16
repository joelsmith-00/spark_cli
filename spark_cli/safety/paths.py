"""Path allowlist foundation (~/.spark/access.toml) and symlink-safe path checks.

Note: file delete actions are NOT implemented in Stage 6. Any future delete
support MUST move files into ~/.spark/trash instead of unlinking directly.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
import os
from pathlib import Path
import re
import tempfile
from typing import Awaitable, Callable, Iterator, Literal, Optional, Sequence
import tomllib

from pydantic import BaseModel, Field
import tomli_w

from spark_cli.config import ensure_spark_home, get_spark_home, load_config


class AccessPolicy(BaseModel):
    """Allowed filesystem root directories persisted in ~/.spark/access.toml."""

    allowed_roots: list[str] = Field(default_factory=list)


class OutsideAllowedRootsError(PermissionError):
    """Raised when a path passes protected-dir checks but lies outside allowed_roots."""

    def __init__(
        self,
        message: str,
        *,
        target_path: Path,
        suggested_folder: Path,
        mode: str = "read",
    ) -> None:
        super().__init__(message)
        self.target_path = target_path
        self.suggested_folder = suggested_folder
        self.mode = mode


_INTERACTIVE_ALLOWLIST_PROMPT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "spark_interactive_allowlist_prompt",
    default=False,
)


def is_interactive_allowlist_prompt_active() -> bool:
    """Return True while running inside an interactive prompt capable of [y/n] allowlist recovery."""
    return _INTERACTIVE_ALLOWLIST_PROMPT.get()


@contextmanager
def interactive_allowlist_prompt_scope(enabled: bool = True) -> Iterator[None]:
    """Enable interactive [y/n] allowlist recovery within the dynamic scope."""
    token = _INTERACTIVE_ALLOWLIST_PROMPT.set(enabled)
    try:
        yield
    finally:
        _INTERACTIVE_ALLOWLIST_PROMPT.reset(token)


def format_allowed_roots_preview(
    roots: Sequence[str | Path],
    *,
    max_items: int = 5,
) -> str:
    """Format at most ``max_items`` allowed roots cleanly with '+N more' overflow."""
    items = [str(r) for r in roots if str(r).strip()]
    if not items:
        return "(none)"
    if len(items) <= max_items:
        return ", ".join(items)
    return ", ".join(items[:max_items]) + f", +{len(items) - max_items} more"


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


_COMMON_EXTENSION_TOKENS: frozenset[str] = frozenset(
    {
        "pdf",
        "docx",
        "doc",
        "dotx",
        "pptx",
        "ppt",
        "xlsx",
        "xls",
        "csv",
        "txt",
        "md",
        "rtf",
        "odt",
        "ods",
        "odp",
        "png",
        "jpg",
        "jpeg",
        "webp",
        "gif",
        "mp4",
        "mov",
        "mkv",
        "webm",
        "avi",
        "mp3",
        "wav",
        "m4a",
        "html",
        "htm",
        "json",
        "yaml",
        "yml",
        "toml",
        "xml",
    }
)


def looks_like_extension_only(raw: str) -> bool:
    """Return True if *raw* looks like a bare extension ('.pdf', 'pdf', '.docx', etc.)."""
    token = str(raw or "").strip().lstrip("@").strip("\"'").strip()
    if not token or "/" in token or "\\" in token:
        return False
    if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", token):
        return True
    return token.lower() in _COMMON_EXTENSION_TOKENS


def path_leaf_looks_like_extension_only(raw: str) -> bool:
    """Return True if *raw* itself or its final path component is an extension-only name."""
    cleaned = str(raw or "").strip().lstrip("@").strip("\"'").strip()
    if not cleaned:
        return False
    if looks_like_extension_only(cleaned):
        return True
    leaf = Path(cleaned).name
    return bool(leaf) and looks_like_extension_only(leaf)


def _spark_source_roots() -> tuple[Path, Path]:
    """Return (spark_cli_package_dir, spark_cli_repo_root) resolved paths."""
    pkg_dir = Path(os.path.realpath(str(Path(__file__).resolve().parents[1])))
    return pkg_dir, pkg_dir.parent


def _has_hidden_component(path_obj: Path) -> bool:
    """Return True if any non-trivial segment in *path_obj* starts with '.'."""
    return any(part.startswith(".") and part not in (".", "..") for part in path_obj.parts)


def validate_allowlist_candidate(folder: str | Path) -> Optional[str]:
    """Return a refusal reason if *folder* must never be added to allowed_roots, else None."""
    raw_str = str(folder or "").strip()
    if not raw_str:
        return "Cannot allow an empty path."
    if path_leaf_looks_like_extension_only(raw_str):
        return f"Cannot allow extension-only name '{raw_str}'."

    raw_expanded = Path(raw_str).expanduser()
    resolved = Path(os.path.realpath(str(raw_expanded)))

    if resolved == resolved.parent:
        return f"Cannot allow filesystem root '{resolved}'."

    home_resolved = Path(os.path.realpath(str(Path.home().expanduser())))
    if resolved == home_resolved:
        return f"Cannot allow home directory '{home_resolved}' directly; choose a subfolder instead."

    if _has_hidden_component(raw_expanded) or _has_hidden_component(resolved):
        return f"Cannot allow hidden folder or dot-named path '{resolved}'."

    for denied in _always_denied_paths():
        if _is_under(resolved, denied):
            return f"Cannot allow sensitive folder '{resolved}' (inside denied path '{denied}')."

    pkg_dir, repo_dir = _spark_source_roots()
    if _is_under(resolved, pkg_dir) or resolved == repo_dir:
        return f"Cannot allow Spark CLI source folder '{resolved}'."

    return None


def add_allowed_root(folder: str) -> AccessPolicy:
    """Add a folder to ~/.spark/access.toml allowed_roots (blocking unsafe/forbidden targets)."""
    reason = validate_allowlist_candidate(folder)
    if reason is not None:
        raise PermissionError(reason)

    resolved = Path(os.path.realpath(str(Path(folder).expanduser())))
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


def find_prunable_allowed_roots() -> list[tuple[str, str]]:
    """Return ``[(root_str, reason), ...]`` for missing roots or temporary directories under /tmp."""
    path = get_access_toml_path()
    if not path.exists():
        return []
    raw_roots = list_allowed_roots()
    tmp_real = Path(os.path.realpath(tempfile.gettempdir()))
    tmp_slash = Path("/tmp")
    prunable: list[tuple[str, str]] = []
    for raw in raw_roots:
        p = Path(raw).expanduser()
        resolved = Path(os.path.realpath(str(p)))
        is_ext_only = path_leaf_looks_like_extension_only(raw)
        is_tmp = (
            _is_under(p, tmp_slash)
            or _is_under(resolved, tmp_slash)
            or _is_under(resolved, tmp_real)
        )
        is_missing = not p.exists()
        if is_ext_only:
            prunable.append((raw, "extension-only name"))
        elif is_missing and is_tmp:
            prunable.append((raw, "missing, /tmp"))
        elif is_tmp:
            prunable.append((raw, "under /tmp"))
        elif is_missing:
            prunable.append((raw, "does not exist"))
    return prunable


def prune_allowed_roots(
    roots_to_remove: Optional[Sequence[str]] = None,
) -> tuple[list[str], AccessPolicy]:
    """Remove missing and /tmp allowed roots (or an explicit subset) from access.toml."""
    if roots_to_remove is None:
        targets = [r for r, _reason in find_prunable_allowed_roots()]
    else:
        targets = list(roots_to_remove)
    if not targets:
        return [], load_access_policy()

    target_set = {str(Path(t).expanduser().resolve()) for t in targets}
    raw_targets = set(targets)
    policy = load_access_policy()
    removed: list[str] = []
    kept: list[str] = []
    for root in policy.allowed_roots:
        norm = str(Path(root).expanduser().resolve())
        if root in raw_targets or norm in target_set:
            removed.append(root)
        else:
            kept.append(root)
    policy.allowed_roots = kept
    save_access_policy(policy)
    return removed, load_access_policy()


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

    suggested_folder = (
        (resolved if resolved.is_dir() else resolved.parent)
        if resolved.exists()
        else (resolved.parent if resolved.suffix else resolved)
    )
    allowed_str = format_allowed_roots_preview(allowed_candidates, max_items=5)
    raise OutsideAllowedRootsError(
        f"Access denied ({mode}): '{resolved}' is outside allowed roots ({allowed_str}). "
        f"Run 'spark access list' or allow this folder via: spark access add {suggested_folder}",
        target_path=resolved,
        suggested_folder=suggested_folder,
        mode=mode,
    )


def validate_existing_file_input(
    raw: str,
    *,
    allow_extensions: Optional[Sequence[str]] = None,
) -> tuple[Optional[Path], Optional[str]]:
    """Validate a raw file-path string BEFORE touching the allowlist.

    Rejects empty strings, bare extension tokens (``.pdf``, ``pdf``, ``.docx``),
    protected directories, nonexistent paths, directories, and unsupported extensions.
    Returns ``(expanded_path, None)`` when valid or ``(None, error_message)`` otherwise.
    """
    cleaned = str(raw or "").strip().lstrip("@").strip("\"'").strip()
    if not cleaned:
        return None, "Empty path. Type the full path of the file."

    if path_leaf_looks_like_extension_only(cleaned):
        return (
            None,
            f"'{cleaned}' is only a file extension, not a file. Type the full path of the file.",
        )

    expanded = Path(cleaned).expanduser()
    raw_abs = Path(os.path.abspath(str(expanded)))
    resolved = Path(os.path.realpath(str(expanded)))

    for denied in _always_denied_paths():
        if _is_under(raw_abs, denied) or _is_under(resolved, denied):
            raise PermissionError(
                f"Access denied (read): '{resolved}' is inside protected directory '{denied}'."
            )

    if not expanded.exists():
        return None, f"That path does not exist: {expanded}. Type the full path of the file."

    if expanded.is_dir():
        return None, f"That path is a folder, not a file: {expanded}. Type the full path of the file."

    if allow_extensions:
        allowed_set = {e.lower() for e in allow_extensions}
        if expanded.suffix.lower() not in allowed_set:
            return (
                None,
                f"Unsupported file type '{expanded.suffix or '(none)'}'. Expected {', '.join(sorted(allowed_set))}.",
            )

    return expanded, None


def looks_like_file_path_attempt(raw: str) -> bool:
    """Return True if *raw* appears intended as a file path rather than pasted inline text."""
    s = str(raw or "").strip()
    if not s or "\n" in s:
        return False
    if s.startswith("@") or path_leaf_looks_like_extension_only(s):
        return True
    toks = s.split()
    if len(toks) > 1:
        return False
    if s.startswith(("/", "~/", "./", "../")) or "/" in s or "\\" in s:
        return True
    p = Path(s)
    return p.suffix.lower() in {f".{ext}" for ext in _COMMON_EXTENSION_TOKENS}


def discover_browsable_files(
    *,
    extensions: Optional[Sequence[str]] = None,
    preferred_subfolders: Sequence[str] = (),
    limit: int = 20,
) -> list[Path]:
    """List matching files from preferred workspace subfolders, workspace root, or allowed roots."""
    ext_set = {e.lower() for e in extensions} if extensions else None
    candidates: list[Path] = []
    seen: set[str] = set()

    search_roots: list[Path] = []
    try:
        cfg = load_config()
        ws = getattr(cfg, "workspace", None)
        ws_path = Path(str(ws)).expanduser() if ws else (Path.home() / "Videos" / "spark")
        if ws_path.is_dir():
            for sub in preferred_subfolders:
                sub_dir = ws_path / sub
                if sub_dir.is_dir() and sub_dir not in search_roots:
                    search_roots.append(sub_dir)
            if ws_path not in search_roots:
                search_roots.append(ws_path)
    except Exception:
        pass
    default_ws = Path.home() / "Videos" / "spark"
    if default_ws.is_dir() and default_ws not in search_roots:
        for sub in preferred_subfolders:
            sub_dir = default_ws / sub
            if sub_dir.is_dir() and sub_dir not in search_roots:
                search_roots.append(sub_dir)
        search_roots.append(default_ws)

    for root_str in list_allowed_roots():
        rp = Path(root_str).expanduser()
        if rp.is_dir() and rp not in search_roots:
            search_roots.append(rp)

    for root in search_roots:
        try:
            for item in sorted(root.rglob("*")):
                if len(candidates) >= limit:
                    return candidates
                if not item.is_file():
                    continue
                if item.name == "README.txt" or any(part.startswith(".") for part in item.relative_to(root).parts):
                    continue
                if ext_set and item.suffix.lower() not in ext_set:
                    continue
                key = str(item.resolve())
                if key not in seen:
                    seen.add(key)
                    candidates.append(item)
        except OSError:
            continue
    return candidates


def _resolve_workspace_or_index_fallback(
    raw: str,
    *,
    extensions: Optional[Sequence[str]],
    preferred_subfolders: Sequence[str],
    prompt_fn: Optional[Callable[[str], str]] = None,
) -> Optional[Path]:
    """Try resolving a bare filename/query through Spark workspace -> Stage 8I index."""
    cleaned = raw.strip().lstrip("@").strip("\"'").strip()
    if not cleaned or looks_like_extension_only(cleaned) or "/" in cleaned or "\\" in cleaned:
        return None
    try:
        from spark_cli.workspace.resolver import resolve_spark_file

        res = resolve_spark_file(
            cleaned,
            preferred_subfolders=preferred_subfolders,
            extensions=extensions or (),
            input_fn=prompt_fn,
            prompt_if_ambiguous=prompt_fn is not None,
        )
        return res.path
    except Exception:
        return None


def _handle_browse_sync(
    *,
    extensions: Optional[Sequence[str]],
    preferred_subfolders: Sequence[str],
    prompt_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> Optional[Path]:
    files = discover_browsable_files(
        extensions=extensions,
        preferred_subfolders=preferred_subfolders,
    )
    if not files:
        print_fn("No matching files found in the Spark folder or allowed folders. Type the full path of the file.")
        return None
    for idx, fpath in enumerate(files, 1):
        print_fn(f"  [{idx}] {fpath}")
    pick = (prompt_fn("Pick file number (or press Enter to type a path): ") or "").strip()
    if pick.isdigit():
        num = int(pick)
        if 1 <= num <= len(files):
            return files[num - 1]
    return None


async def _handle_browse_async(
    *,
    extensions: Optional[Sequence[str]],
    preferred_subfolders: Sequence[str],
    async_prompt_fn: Callable[[str], Awaitable[str]],
    print_fn: Callable[[str], None],
) -> Optional[Path]:
    files = discover_browsable_files(
        extensions=extensions,
        preferred_subfolders=preferred_subfolders,
    )
    if not files:
        print_fn("No matching files found in the Spark folder or allowed folders. Type the full path of the file.")
        return None
    for idx, fpath in enumerate(files, 1):
        print_fn(f"  [{idx}] {fpath}")
    pick = (await async_prompt_fn("Pick file number (or press Enter to type a path): ") or "").strip()
    if pick.isdigit():
        num = int(pick)
        if 1 <= num <= len(files):
            return files[num - 1]
    return None


def prompt_for_validated_file_sync(
    prompt_text: str,
    *,
    extensions: Optional[Sequence[str]] = None,
    preferred_subfolders: Sequence[str] = (),
    prompt_fn: Callable[[str], str],
    print_fn: Callable[[str], None] = print,
    max_tries: int = 3,
    allow_inline_text: bool = False,
) -> tuple[Optional[Path], str]:
    """Prompt synchronously up to *max_tries* until an existing file (or inline text) is entered."""
    last_err = "No valid file path provided."
    tries = 0
    while tries < max_tries:
        raw = prompt_fn(prompt_text) or ""
        stripped = raw.strip()
        if stripped.lower() == "browse":
            picked = _handle_browse_sync(
                extensions=extensions,
                preferred_subfolders=preferred_subfolders,
                prompt_fn=prompt_fn,
                print_fn=print_fn,
            )
            if picked is not None:
                return picked, ""
            continue
        candidate, err = validate_existing_file_input(stripped, allow_extensions=extensions)
        if candidate is not None:
            return candidate, ""
        resolved_ws = _resolve_workspace_or_index_fallback(
            stripped,
            extensions=extensions,
            preferred_subfolders=preferred_subfolders,
            prompt_fn=prompt_fn,
        )
        if resolved_ws is not None:
            cand2, err2 = validate_existing_file_input(str(resolved_ws), allow_extensions=extensions)
            if cand2 is not None:
                return cand2, ""
            err = err2 or err
        if allow_inline_text and stripped and not looks_like_file_path_attempt(stripped):
            return None, stripped
        last_err = err or last_err
        print_fn(last_err)
        tries += 1
    raise FileNotFoundError(last_err)


async def prompt_for_validated_file_async(
    prompt_text: str,
    *,
    extensions: Optional[Sequence[str]] = None,
    preferred_subfolders: Sequence[str] = (),
    async_prompt_fn: Callable[[str], Awaitable[str]],
    print_fn: Callable[[str], None] = print,
    max_tries: int = 3,
    allow_inline_text: bool = False,
) -> tuple[Optional[Path], str]:
    """Prompt asynchronously up to *max_tries* until an existing file (or inline text) is entered."""
    last_err = "No valid file path provided."
    tries = 0
    while tries < max_tries:
        raw = (await async_prompt_fn(prompt_text)) or ""
        stripped = raw.strip()
        if stripped.lower() == "browse":
            picked = await _handle_browse_async(
                extensions=extensions,
                preferred_subfolders=preferred_subfolders,
                async_prompt_fn=async_prompt_fn,
                print_fn=print_fn,
            )
            if picked is not None:
                return picked, ""
            continue
        candidate, err = validate_existing_file_input(stripped, allow_extensions=extensions)
        if candidate is not None:
            return candidate, ""
        resolved_ws = _resolve_workspace_or_index_fallback(
            stripped,
            extensions=extensions,
            preferred_subfolders=preferred_subfolders,
        )
        if resolved_ws is not None:
            cand2, err2 = validate_existing_file_input(str(resolved_ws), allow_extensions=extensions)
            if cand2 is not None:
                return cand2, ""
            err = err2 or err
        if allow_inline_text and stripped and not looks_like_file_path_attempt(stripped):
            return None, stripped
        last_err = err or last_err
        print_fn(last_err)
        tries += 1
    raise FileNotFoundError(last_err)
