"""Allowlist-enforced async-safe file operations with soft Trash and audit logging."""

from __future__ import annotations

import asyncio
import builtins
from datetime import datetime
import fnmatch
import inspect
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Awaitable, Callable, Optional, Sequence
import uuid

from pydantic import BaseModel
from rich import box
from rich.console import Console
from rich.table import Table
import typer

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path, load_access_policy
from spark_cli.ui.theme import CYAN, PURPLE, YELLOW, create_console

ConfirmOverwriteFn = Callable[[Path], bool | Awaitable[bool]]
ConfirmBulkFn = Callable[[Sequence["BulkItem"], str], bool | Awaitable[bool]]

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})

_ORIG_INPUT = builtins.input
_ORIG_TYPER_CONFIRM = typer.confirm


class FileEntry(BaseModel):
    """Metadata summary for a file or directory entry."""

    name: str
    path: str
    is_dir: bool
    is_symlink: bool = False
    size_bytes: int
    size_human: str
    modified: str
    ext: str = ""


class FileInfo(BaseModel):
    """Detailed file inspection record including optional ffprobe duration for videos."""

    name: str
    path: str
    kind: str
    mime_type: str
    size_bytes: int
    size_human: str
    modified: str
    ext: str = ""
    duration_s: Optional[float] = None
    duration_human: Optional[str] = None


class TrashEntry(BaseModel):
    """Manifest record for an item moved into ~/.spark/trash."""

    id: str
    name: str
    original_path: str
    trash_path: str
    trashed_at: str
    size_bytes: int
    is_dir: bool


class BulkItem(BaseModel):
    """Planned single item in a bulk file operation preview."""

    action: str
    source: str
    destination: str
    size_bytes: int


def format_size(size_bytes: int) -> str:
    """Format byte count as a compact human-readable string."""
    val = float(max(0, int(size_bytes)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{int(size_bytes)} B"


def format_duration(seconds: Optional[float]) -> Optional[str]:
    """Format duration in seconds cleanly as MM:SS or HH:MM:SS."""
    if seconds is None or seconds < 0:
        return None
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def parse_size(spec: str | int | float) -> int:
    """Parse human-readable size strings like '10MB', '500KB', '1.5GB', or byte ints."""
    if isinstance(spec, (int, float)):
        val = int(spec)
        if val < 0:
            raise ValueError(f"Size must be non-negative, got {spec!r}.")
        return val
    raw = (spec or "").strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmgt]?i?b?)?", raw, flags=re.I)
    if not m:
        raise ValueError(f"Invalid size specification: {spec!r}. Example: '10MB' or '500KB'.")
    num = float(m.group(1))
    unit = (m.group(2) or "b").lower()
    factors = {
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "kib": 1024,
        "m": 1024**2,
        "mb": 1024**2,
        "mib": 1024**2,
        "g": 1024**3,
        "gb": 1024**3,
        "gib": 1024**3,
        "t": 1024**4,
        "tb": 1024**4,
        "tib": 1024**4,
    }
    if unit not in factors:
        raise ValueError(f"Unsupported size unit in {spec!r}.")
    return int(num * factors[unit])


def _parse_date_cutoff(spec: str | datetime) -> datetime:
    """Parse ISO date/datetime filter strings cleanly."""
    if isinstance(spec, datetime):
        return spec
    return datetime.fromisoformat(str(spec).strip())


def _dir_size(path: Path) -> int:
    """Compute recursive size of a directory without following external symlinks."""
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                pass
    return total


def _probe_video_duration_sync(path: Path) -> Optional[float]:
    """Query video duration via ffprobe if installed, returning None gracefully otherwise."""
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out:
            val = float(out)
            if val >= 0:
                return val
    except Exception:
        return None
    return None


def _get_trash_root() -> Path:
    """Return ~/.spark/trash directory path."""
    return get_spark_home() / "trash"


def _get_trash_manifest_path() -> Path:
    """Return ~/.spark/trash/manifest.json path."""
    return _get_trash_root() / "manifest.json"


def _load_trash_manifest_sync() -> list[dict[str, Any]]:
    """Read ~/.spark/trash/manifest.json cleanly."""
    manifest_path = _get_trash_manifest_path()
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_trash_manifest_sync(records: list[dict[str, Any]]) -> None:
    """Atomically persist ~/.spark/trash/manifest.json."""
    ensure_spark_home()
    trash_root = _get_trash_root()
    trash_root.mkdir(parents=True, exist_ok=True)
    manifest_path = _get_trash_manifest_path()
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def _checked_or_audit(
    path: str | Path,
    *,
    mode: str,
    action_name: str,
    run_id: str,
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Validate path with Stage 6 allowlist, audit-logging any denied access."""
    try:
        return check_path(
            path,
            mode="write" if mode == "write" else "read",
            extra_allowed_roots=extra_allowed_roots,
        )
    except PermissionError as err:
        log_audit_event(
            run_id=run_id,
            action=f"{action_name}({path})",
            risk_level="BLOCKED",
            decision="blocked",
            reason=str(err),
        )
        raise


async def _ask_overwrite(
    dest: Path,
    *,
    overwrite: Optional[bool],
    confirm_overwrite: Optional[ConfirmOverwriteFn],
    run_id: str,
    action_name: str,
) -> None:
    """Enforce overwrite confirmation whenever ``dest`` already exists."""
    if not dest.exists() and not dest.is_symlink():
        return
    if overwrite is True:
        return
    if overwrite is False:
        log_audit_event(
            run_id=run_id,
            action=f"{action_name}->{dest}",
            risk_level="CAUTION",
            decision="denied",
            reason=f"Destination already exists: '{dest}'.",
        )
        raise FileExistsError(f"Refused to overwrite existing path '{dest}'.")

    allowed = False
    if confirm_overwrite is not None:
        res = confirm_overwrite(dest)
        allowed = bool(await res if inspect.isawaitable(res) else res)
    elif os.environ.get("SPARK_NON_INTERACTIVE") == "1":
        allowed = False
    elif (
        builtins.input is not _ORIG_INPUT
        or typer.confirm is not _ORIG_TYPER_CONFIRM
        or (sys.stdin is not None and sys.stdin.isatty())
    ):
        try:
            allowed = bool(typer.confirm(f"Overwrite existing '{dest}'?", default=False))
        except Exception:
            allowed = False

    if not allowed:
        log_audit_event(
            run_id=run_id,
            action=f"{action_name}->{dest}",
            risk_level="CAUTION",
            decision="denied",
            reason=f"Overwrite declined for '{dest}'.",
        )
        raise FileExistsError(
            f"Destination '{dest}' already exists and overwrite was not confirmed."
        )


def _render_bulk_preview(
    items: Sequence[BulkItem],
    operation: str,
    console: Optional[Console] = None,
) -> None:
    """Render a Stage 2.5 preview table for bulk file operations."""
    out = console or create_console()
    table = Table(
        title=f"[bold {YELLOW}]⚡ Bulk File Preview: {operation} ({len(items)} items)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Action", style=f"bold {CYAN}")
    table.add_column("Source")
    table.add_column("Destination / Target")
    table.add_column("Size", justify="right")
    for idx, item in enumerate(items, 1):
        table.add_row(
            str(idx),
            item.action,
            item.source,
            item.destination,
            format_size(item.size_bytes),
        )
    out.print(table)


async def confirm_bulk_operation(
    items: Sequence[BulkItem],
    *,
    operation: str,
    console: Optional[Console] = None,
    confirm_fn: Optional[ConfirmBulkFn] = None,
    run_id: str = "files",
) -> bool:
    """Show a preview table and ask confirmation whenever > 3 files are affected."""
    if len(items) <= 3:
        return True

    _render_bulk_preview(items, operation, console=console)
    approved = False
    if confirm_fn is not None:
        res = confirm_fn(items, operation)
        approved = bool(await res if inspect.isawaitable(res) else res)
    elif os.environ.get("SPARK_NON_INTERACTIVE") == "1":
        approved = False
    elif (
        builtins.input is not _ORIG_INPUT
        or typer.confirm is not _ORIG_TYPER_CONFIRM
        or (sys.stdin is not None and sys.stdin.isatty())
    ):
        try:
            approved = bool(
                typer.confirm(
                    f"Proceed with bulk {operation} on {len(items)} files?",
                    default=False,
                )
            )
        except Exception:
            approved = False

    log_audit_event(
        run_id=run_id,
        action=f"bulk_{operation}({len(items)} files)",
        risk_level="DANGEROUS" if operation == "trash" else "CAUTION",
        decision="allowed" if approved else "denied",
        reason=f"Bulk preview confirmation ({len(items)} items)",
    )
    return approved


def _entry_from_path_sync(p: Path) -> FileEntry:
    """Build FileEntry from an already allowlist-verified Path."""
    is_link = p.is_symlink()
    st = p.lstat() if is_link else p.stat()
    is_dir = p.is_dir() and not is_link
    size_b = 0 if is_dir else int(st.st_size)
    mod = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
    return FileEntry(
        name=p.name,
        path=str(p),
        is_dir=is_dir,
        is_symlink=is_link,
        size_bytes=size_b,
        size_human=format_size(size_b),
        modified=mod,
        ext="" if is_dir else p.suffix.lower(),
    )


async def list_dir(
    path: str | Path,
    *,
    include_hidden: bool = False,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> list[FileEntry]:
    """List directory entries inside an allowlisted folder."""
    resolved = _checked_or_audit(
        path,
        mode="read",
        action_name="fs_list",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: '{resolved}'")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Not a directory: '{resolved}'")

    def _scan() -> list[FileEntry]:
        entries: list[FileEntry] = []
        for child in sorted(resolved.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if not include_hidden and child.name.startswith("."):
                continue
            # Never surface or follow symlinks pointing into denied/external paths
            if child.is_symlink():
                try:
                    check_path(child, mode="read", extra_allowed_roots=extra_allowed_roots)
                except PermissionError:
                    continue
            try:
                entries.append(_entry_from_path_sync(child))
            except OSError:
                continue
        return entries

    entries = await asyncio.to_thread(_scan)
    log_audit_event(
        run_id=run_id,
        action=f"fs_list({resolved})",
        risk_level="SAFE",
        decision="allowed",
        reason=f"Listed {len(entries)} entries",
    )
    return entries


async def find(
    path: str | Path,
    *,
    glob: str = "*",
    name: Optional[str] = None,
    ext: Optional[str] = None,
    min_size: Optional[str | int | float] = None,
    max_size: Optional[str | int | float] = None,
    modified_after: Optional[str | datetime] = None,
    modified_before: Optional[str | datetime] = None,
    recursive: bool = True,
    include_dirs: bool = False,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> list[FileEntry]:
    """Find files inside an allowlisted root using glob/name/ext/size/date filters."""
    resolved = _checked_or_audit(
        path,
        mode="read",
        action_name="fs_find",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: '{resolved}'")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Not a directory: '{resolved}'")

    min_bytes = parse_size(min_size) if min_size is not None else None
    max_bytes = parse_size(max_size) if max_size is not None else None
    after_dt = _parse_date_cutoff(modified_after) if modified_after is not None else None
    before_dt = _parse_date_cutoff(modified_before) if modified_before is not None else None

    ext_set: set[str] = set()
    if ext:
        for raw_ext in re.split(r"[,\s]+", ext.strip()):
            cleaned = raw_ext.strip().lower()
            if cleaned:
                ext_set.add(cleaned if cleaned.startswith(".") else f".{cleaned}")

    def _walk() -> list[FileEntry]:
        matches: list[FileEntry] = []
        for root_str, dirnames, filenames in os.walk(resolved, followlinks=False):
            root_path = Path(root_str)
            # Prune subdirectories that are denied or external symlinks
            safe_dirs: list[str] = []
            for dname in sorted(dirnames):
                cand_dir = root_path / dname
                try:
                    check_path(cand_dir, mode="read", extra_allowed_roots=extra_allowed_roots)
                    safe_dirs.append(dname)
                except PermissionError:
                    continue
                if include_dirs:
                    if glob and glob != "*" and not fnmatch.fnmatch(dname.lower(), glob.lower()):
                        continue
                    if name and name.lower() not in dname.lower():
                        continue
                    matches.append(_entry_from_path_sync(cand_dir))
            if recursive:
                dirnames[:] = safe_dirs
            else:
                dirnames[:] = []

            for fname in sorted(filenames):
                cand_file = root_path / fname
                try:
                    real_file = check_path(cand_file, mode="read", extra_allowed_roots=extra_allowed_roots)
                except PermissionError:
                    continue
                if glob and glob != "*" and not fnmatch.fnmatch(fname.lower(), glob.lower()):
                    continue
                if name and name.lower() not in fname.lower():
                    continue
                if ext_set and real_file.suffix.lower() not in ext_set:
                    continue
                try:
                    st = real_file.stat()
                except OSError:
                    continue
                if min_bytes is not None and st.st_size < min_bytes:
                    continue
                if max_bytes is not None and st.st_size > max_bytes:
                    continue
                mtime_dt = datetime.fromtimestamp(st.st_mtime)
                if after_dt is not None and mtime_dt < after_dt:
                    continue
                if before_dt is not None and mtime_dt > before_dt:
                    continue
                matches.append(_entry_from_path_sync(cand_file))
        return matches

    matches = await asyncio.to_thread(_walk)
    log_audit_event(
        run_id=run_id,
        action=f"fs_find({resolved}, ext={ext}, glob={glob})",
        risk_level="SAFE",
        decision="allowed",
        reason=f"Matched {len(matches)} item(s)",
    )
    return matches


async def file_info(
    path: str | Path,
    *,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> FileInfo:
    """Return file metadata (size, MIME type, modified timestamp, video duration via ffprobe)."""
    resolved = _checked_or_audit(
        path,
        mode="read",
        action_name="fs_info",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: '{resolved}'")

    def _inspect() -> FileInfo:
        st = resolved.stat()
        is_dir = resolved.is_dir()
        size_b = _dir_size(resolved) if is_dir else int(st.st_size)
        mime, _ = mimetypes.guess_type(str(resolved))
        kind = "directory" if is_dir else (mime or "application/octet-stream")
        dur_s = None if is_dir else _probe_video_duration_sync(resolved)
        return FileInfo(
            name=resolved.name,
            path=str(resolved),
            kind="dir" if is_dir else "file",
            mime_type=kind,
            size_bytes=size_b,
            size_human=format_size(size_b),
            modified=datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            ext="" if is_dir else resolved.suffix.lower(),
            duration_s=dur_s,
            duration_human=format_duration(dur_s),
        )

    info = await asyncio.to_thread(_inspect)
    log_audit_event(
        run_id=run_id,
        action=f"fs_info({resolved})",
        risk_level="SAFE",
        decision="allowed",
        reason=f"Inspected {info.kind} ({info.size_human})",
    )
    return info


async def read_text(
    path: str | Path,
    *,
    max_bytes: int = 65536,
    encoding: str = "utf-8",
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> str:
    """Read UTF-8/text file safely up to ``max_bytes`` inside allowlisted folders."""
    resolved = _checked_or_audit(
        path,
        mode="read",
        action_name="fs_read",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: '{resolved}'")
    if resolved.is_dir():
        raise IsADirectoryError(f"Cannot read text from directory: '{resolved}'")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")

    def _read() -> tuple[str, bool, int]:
        size_b = resolved.stat().st_size
        with open(resolved, "rb") as f:
            chunk = f.read(max_bytes + 1)
        truncated = len(chunk) > max_bytes
        if truncated:
            chunk = chunk[:max_bytes]
        if b"\x00" in chunk:
            raise ValueError(f"Binary file cannot be read as text: '{resolved}'.")
        text = chunk.decode(encoding, errors="replace")
        return text, truncated, size_b

    text, truncated, total_size = await asyncio.to_thread(_read)
    log_audit_event(
        run_id=run_id,
        action=f"fs_read({resolved})",
        risk_level="SAFE",
        decision="allowed",
        reason=f"Read {min(total_size, max_bytes)} of {total_size} bytes",
    )
    if truncated:
        return text + f"\n\n[truncated at {max_bytes} of {total_size} bytes]"
    return text


async def make_dir(
    path: str | Path,
    *,
    parents: bool = True,
    exist_ok: bool = True,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Create a directory inside an allowlisted root."""
    resolved = _checked_or_audit(
        path,
        mode="write",
        action_name="fs_mkdir",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    await asyncio.to_thread(resolved.mkdir, parents=parents, exist_ok=exist_ok)
    log_audit_event(
        run_id=run_id,
        action=f"fs_mkdir({resolved})",
        risk_level="CAUTION",
        decision="allowed",
        reason="Created directory inside allowed root",
    )
    return resolved


async def copy(
    src: str | Path,
    dst: str | Path,
    *,
    overwrite: Optional[bool] = None,
    confirm_overwrite: Optional[ConfirmOverwriteFn] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Copy a file or directory within allowlisted roots with overwrite protection."""
    src_resolved = _checked_or_audit(
        src,
        mode="read",
        action_name="fs_copy_src",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not src_resolved.exists():
        raise FileNotFoundError(f"Source not found: '{src_resolved}'")

    dst_resolved = _checked_or_audit(
        dst,
        mode="write",
        action_name="fs_copy_dst",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    final_dst = (dst_resolved / src_resolved.name) if dst_resolved.is_dir() else dst_resolved
    final_dst = _checked_or_audit(
        final_dst,
        mode="write",
        action_name="fs_copy_dst",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )

    await _ask_overwrite(
        final_dst,
        overwrite=overwrite,
        confirm_overwrite=confirm_overwrite,
        run_id=run_id,
        action_name="fs_copy",
    )

    def _do_copy() -> None:
        final_dst.parent.mkdir(parents=True, exist_ok=True)
        if src_resolved.is_dir():
            shutil.copytree(src_resolved, final_dst, dirs_exist_ok=bool(overwrite), symlinks=False)
        else:
            shutil.copy2(src_resolved, final_dst)

    await asyncio.to_thread(_do_copy)
    log_audit_event(
        run_id=run_id,
        action=f"fs_copy({src_resolved} -> {final_dst})",
        risk_level="CAUTION",
        decision="allowed",
        reason="Copied inside allowed roots",
    )
    return final_dst


async def move(
    src: str | Path,
    dst: str | Path,
    *,
    overwrite: Optional[bool] = None,
    confirm_overwrite: Optional[ConfirmOverwriteFn] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Move a file or directory within allowlisted roots with overwrite protection."""
    src_resolved = _checked_or_audit(
        src,
        mode="write",
        action_name="fs_move_src",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not src_resolved.exists():
        raise FileNotFoundError(f"Source not found: '{src_resolved}'")

    dst_resolved = _checked_or_audit(
        dst,
        mode="write",
        action_name="fs_move_dst",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    final_dst = (dst_resolved / src_resolved.name) if dst_resolved.is_dir() else dst_resolved
    final_dst = _checked_or_audit(
        final_dst,
        mode="write",
        action_name="fs_move_dst",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )

    if final_dst == src_resolved:
        return final_dst

    await _ask_overwrite(
        final_dst,
        overwrite=overwrite,
        confirm_overwrite=confirm_overwrite,
        run_id=run_id,
        action_name="fs_move",
    )

    def _do_move() -> None:
        final_dst.parent.mkdir(parents=True, exist_ok=True)
        if final_dst.exists() and overwrite:
            # Move displaced target to soft trash before overwriting instead of permanent delete
            _move_to_trash_sync(final_dst, run_id=run_id)
        shutil.move(str(src_resolved), str(final_dst))

    await asyncio.to_thread(_do_move)
    log_audit_event(
        run_id=run_id,
        action=f"fs_move({src_resolved} -> {final_dst})",
        risk_level="CAUTION",
        decision="allowed",
        reason="Moved inside allowed roots",
    )
    return final_dst


async def rename(
    path: str | Path,
    new_name: str,
    *,
    overwrite: Optional[bool] = None,
    confirm_overwrite: Optional[ConfirmOverwriteFn] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Rename a file or directory in place (rejecting path separators in new_name)."""
    cleaned_name = (new_name or "").strip()
    if not cleaned_name or "/" in cleaned_name or "\\" in cleaned_name or cleaned_name in (".", ".."):
        raise ValueError(f"Invalid new name '{new_name}': must be a single filename without slashes.")
    src_resolved = _checked_or_audit(
        path,
        mode="write",
        action_name="fs_rename",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not src_resolved.exists():
        raise FileNotFoundError(f"Path not found: '{src_resolved}'")
    target = src_resolved.with_name(cleaned_name)
    return await move(
        src_resolved,
        target,
        overwrite=overwrite,
        confirm_overwrite=confirm_overwrite,
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )


def _move_to_trash_sync(resolved: Path, *, run_id: str = "files") -> TrashEntry:
    """Move an already-allowlisted path into ~/.spark/trash/<YYYY-MM-DD>/ and update manifest."""
    today = datetime.now().strftime("%Y-%m-%d")
    item_id = uuid.uuid4().hex[:10]
    trash_day_dir = _get_trash_root() / today
    trash_day_dir.mkdir(parents=True, exist_ok=True)
    safe_name = resolved.name.replace("/", "_")
    dest_in_trash = trash_day_dir / f"{item_id}_{safe_name}"

    is_dir = resolved.is_dir() and not resolved.is_symlink()
    size_b = _dir_size(resolved) if is_dir else (resolved.lstat().st_size if resolved.is_symlink() else resolved.stat().st_size)

    shutil.move(str(resolved), str(dest_in_trash))
    entry = TrashEntry(
        id=item_id,
        name=resolved.name,
        original_path=str(resolved),
        trash_path=str(dest_in_trash),
        trashed_at=datetime.now().isoformat(timespec="seconds"),
        size_bytes=int(size_b),
        is_dir=is_dir,
    )
    manifest = _load_trash_manifest_sync()
    manifest.append(entry.model_dump())
    _save_trash_manifest_sync(manifest)
    log_audit_event(
        run_id=run_id,
        action=f"fs_trash({resolved} -> {dest_in_trash})",
        risk_level="DANGEROUS",
        decision="allowed",
        reason=f"Moved to Spark Trash id={item_id} (no permanent delete)",
    )
    return entry


async def trash(
    path: str | Path,
    *,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> TrashEntry:
    """Move a file or directory to ~/.spark/trash/<date>/ (never permanently delete)."""
    resolved = _checked_or_audit(
        path,
        mode="write",
        action_name="fs_trash",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    if not resolved.exists() and not resolved.is_symlink():
        raise FileNotFoundError(f"Path not found: '{resolved}'")

    # Never allow trashing a configured allowed root folder itself
    configured_roots = {Path(r).resolve() for r in load_access_policy().allowed_roots}
    if resolved in configured_roots:
        raise PermissionError(
            f"Cannot trash configured allowed root folder '{resolved}' itself."
        )

    return await asyncio.to_thread(_move_to_trash_sync, resolved, run_id=run_id)


async def list_trash() -> list[TrashEntry]:
    """Return all entries currently stored in ~/.spark/trash/manifest.json."""
    raw = await asyncio.to_thread(_load_trash_manifest_sync)
    return [TrashEntry.model_validate(item) for item in raw]


async def restore(
    trash_id: str,
    *,
    dest: Optional[str | Path] = None,
    overwrite: Optional[bool] = None,
    confirm_overwrite: Optional[ConfirmOverwriteFn] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> Path:
    """Restore an entry from ~/.spark/trash back to its original (or specified) allowlisted path."""
    tid = (trash_id or "").strip()
    manifest = await asyncio.to_thread(_load_trash_manifest_sync)
    match_idx: Optional[int] = None
    match_item: Optional[TrashEntry] = None
    for idx, raw in enumerate(manifest):
        entry = TrashEntry.model_validate(raw)
        if entry.id == tid:
            match_idx = idx
            match_item = entry
            break
    if match_item is None or match_idx is None:
        raise FileNotFoundError(f"Trash ID '{trash_id}' was not found in ~/.spark/trash/manifest.json.")

    trash_src = Path(match_item.trash_path)
    if not trash_src.exists() and not trash_src.is_symlink():
        raise FileNotFoundError(f"Trashed payload missing on disk: '{trash_src}'.")

    target_raw = Path(dest) if dest is not None else Path(match_item.original_path)
    target_resolved = _checked_or_audit(
        target_raw,
        mode="write",
        action_name="fs_restore",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )

    await _ask_overwrite(
        target_resolved,
        overwrite=overwrite,
        confirm_overwrite=confirm_overwrite,
        run_id=run_id,
        action_name="fs_restore",
    )

    def _do_restore() -> None:
        target_resolved.parent.mkdir(parents=True, exist_ok=True)
        if target_resolved.exists() and overwrite:
            _move_to_trash_sync(target_resolved, run_id=run_id)
        shutil.move(str(trash_src), str(target_resolved))
        updated = _load_trash_manifest_sync()
        updated = [row for row in updated if row.get("id") != tid]
        _save_trash_manifest_sync(updated)

    await asyncio.to_thread(_do_restore)
    log_audit_event(
        run_id=run_id,
        action=f"fs_restore({tid} -> {target_resolved})",
        risk_level="CAUTION",
        decision="allowed",
        reason=f"Restored trash item {tid}",
    )
    return target_resolved


def _resolve_bulk_sources_sync(sources: Sequence[str | Path], extra_allowed_roots: Optional[Sequence[str | Path]]) -> list[Path]:
    """Validate and resolve a list of source paths through the allowlist."""
    resolved_list: list[Path] = []
    for s in sources:
        p = check_path(s, mode="write", extra_allowed_roots=extra_allowed_roots)
        if not p.exists():
            raise FileNotFoundError(f"Source not found: '{p}'")
        resolved_list.append(p)
    return resolved_list


async def bulk_copy(
    sources: Sequence[str | Path],
    dest_dir: str | Path,
    *,
    overwrite: Optional[bool] = None,
    confirm_overwrite: Optional[ConfirmOverwriteFn] = None,
    confirm_bulk: Optional[ConfirmBulkFn] = None,
    console: Optional[Console] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> list[Path]:
    """Copy multiple files into ``dest_dir``, requiring preview+confirm when > 3 files."""
    dst_root = _checked_or_audit(
        dest_dir,
        mode="write",
        action_name="fs_bulk_copy",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    checked_srcs = await asyncio.to_thread(
        lambda: [
            check_path(s, mode="read", extra_allowed_roots=extra_allowed_roots)
            for s in sources
        ]
    )
    items = [
        BulkItem(
            action="copy",
            source=str(p),
            destination=str(dst_root / p.name),
            size_bytes=_dir_size(p) if p.is_dir() else p.stat().st_size,
        )
        for p in checked_srcs
    ]
    if not await confirm_bulk_operation(
        items, operation="copy", console=console, confirm_fn=confirm_bulk, run_id=run_id
    ):
        raise PermissionError("Bulk copy cancelled by user.")

    results: list[Path] = []
    for p in checked_srcs:
        results.append(
            await copy(
                p,
                dst_root / p.name,
                overwrite=overwrite,
                confirm_overwrite=confirm_overwrite,
                run_id=run_id,
                extra_allowed_roots=extra_allowed_roots,
            )
        )
    return results


async def bulk_move(
    sources: Sequence[str | Path],
    dest_dir: str | Path,
    *,
    overwrite: Optional[bool] = None,
    confirm_overwrite: Optional[ConfirmOverwriteFn] = None,
    confirm_bulk: Optional[ConfirmBulkFn] = None,
    console: Optional[Console] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> list[Path]:
    """Move multiple files into ``dest_dir``, requiring preview+confirm when > 3 files."""
    dst_root = _checked_or_audit(
        dest_dir,
        mode="write",
        action_name="fs_bulk_move",
        run_id=run_id,
        extra_allowed_roots=extra_allowed_roots,
    )
    try:
        checked_srcs = _resolve_bulk_sources_sync(sources, extra_allowed_roots)
    except PermissionError as err:
        log_audit_event(
            run_id=run_id,
            action="fs_bulk_move",
            risk_level="BLOCKED",
            decision="blocked",
            reason=str(err),
        )
        raise

    items = [
        BulkItem(
            action="move",
            source=str(p),
            destination=str(dst_root / p.name),
            size_bytes=_dir_size(p) if p.is_dir() else p.stat().st_size,
        )
        for p in checked_srcs
    ]
    if not await confirm_bulk_operation(
        items, operation="move", console=console, confirm_fn=confirm_bulk, run_id=run_id
    ):
        raise PermissionError("Bulk move cancelled by user.")

    results: list[Path] = []
    for p in checked_srcs:
        results.append(
            await move(
                p,
                dst_root / p.name,
                overwrite=overwrite,
                confirm_overwrite=confirm_overwrite,
                run_id=run_id,
                extra_allowed_roots=extra_allowed_roots,
            )
        )
    return results


async def bulk_trash(
    sources: Sequence[str | Path],
    *,
    confirm_bulk: Optional[ConfirmBulkFn] = None,
    console: Optional[Console] = None,
    run_id: str = "files",
    extra_allowed_roots: Optional[Sequence[str | Path]] = None,
) -> list[TrashEntry]:
    """Move multiple files into ~/.spark/trash, requiring preview+confirm when > 3 files."""
    try:
        checked_srcs = _resolve_bulk_sources_sync(sources, extra_allowed_roots)
    except PermissionError as err:
        log_audit_event(
            run_id=run_id,
            action="fs_bulk_trash",
            risk_level="BLOCKED",
            decision="blocked",
            reason=str(err),
        )
        raise

    items = [
        BulkItem(
            action="trash",
            source=str(p),
            destination="~/.spark/trash/",
            size_bytes=_dir_size(p) if p.is_dir() else p.stat().st_size,
        )
        for p in checked_srcs
    ]
    if not await confirm_bulk_operation(
        items, operation="trash", console=console, confirm_fn=confirm_bulk, run_id=run_id
    ):
        raise PermissionError("Bulk trash cancelled by user.")

    results: list[TrashEntry] = []
    for p in checked_srcs:
        results.append(
            await trash(p, run_id=run_id, extra_allowed_roots=extra_allowed_roots)
        )
    return results
