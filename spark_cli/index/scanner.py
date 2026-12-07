"""Allowlist-enforced incremental file scanner for Spark CLI's local index."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Optional, Sequence

from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from spark_cli.config import SparkConfig, load_config
from spark_cli.index.extract import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_TEXT_BYTES,
    chunk_text,
    classify_kind,
    extract_file_text,
    is_excluded_dir,
    is_excluded_path,
)
from spark_cli.index.store import IndexStore
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path, list_allowed_roots
from spark_cli.ui.theme import CYAN, PURPLE, create_console

SHA256_SIZE_LIMIT = 50 * 1024 * 1024  # 50 MB


class IndexBuildSummary(BaseModel):
    """Summary metrics returned after building or updating the local file index."""

    roots: list[str] = Field(default_factory=list)
    scanned: int = 0
    indexed_new: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    removed_deleted: int = 0
    excluded_name_only: int = 0
    total_chunks: int = 0
    errors: int = 0
    duration_s: float = 0.0


def _stream_sha256(path: Path) -> Optional[str]:
    """Compute SHA-256 in 1 MB streaming chunks without loading file into RAM."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    except OSError:
        return None


def _resolve_scan_roots(
    paths: Optional[Sequence[str | Path]],
    *,
    run_id: str = "index",
) -> list[Path]:
    """Resolve and allowlist-validate scan roots."""
    if paths:
        resolved_roots: list[Path] = []
        for raw in paths:
            try:
                safe = check_path(raw, mode="read")
            except PermissionError as err:
                log_audit_event(run_id, f"index_build({raw})", "BLOCKED", "blocked", str(err))
                raise
            if not safe.exists():
                raise FileNotFoundError(f"Path not found: '{safe}'")
            if safe not in resolved_roots:
                resolved_roots.append(safe)
        return resolved_roots

    defaults = list_allowed_roots()
    resolved_roots = []
    for raw in defaults:
        try:
            safe = check_path(raw, mode="read")
        except PermissionError:
            continue
        if safe.exists() and safe not in resolved_roots:
            resolved_roots.append(safe)
    return resolved_roots


def _collect_candidates(
    roots: Sequence[Path],
    user_patterns: Sequence[str],
) -> list[tuple[Path, Path, bool]]:
    """Collect allowlisted files across ``roots`` with hidden/excluded directory pruning.

    Returns list of ``(file_path, scan_root, is_name_only_excluded)``.
    """
    candidates: list[tuple[Path, Path, bool]] = []
    seen_real: set[str] = set()

    for root in roots:
        if root.is_file():
            excluded, hidden = is_excluded_path(root, root=root.parent, user_patterns=user_patterns)
            if not hidden:
                real_str = str(root)
                if real_str not in seen_real:
                    seen_real.add(real_str)
                    candidates.append((root, root.parent, excluded))
            continue

        for dirpath_str, dirnames, filenames in os.walk(root, followlinks=False):
            dirpath = Path(dirpath_str)
            safe_dirs: list[str] = []
            for dname in sorted(dirnames):
                cand_dir = dirpath / dname
                if cand_dir.is_symlink():
                    continue
                try:
                    check_path(cand_dir, mode="read")
                except PermissionError:
                    continue
                if is_excluded_dir(cand_dir, root, user_patterns=user_patterns):
                    continue
                safe_dirs.append(dname)
            dirnames[:] = safe_dirs

            for fname in sorted(filenames):
                cand_file = dirpath / fname
                if cand_file.is_symlink():
                    try:
                        real_file = check_path(cand_file, mode="read")
                    except PermissionError:
                        continue
                else:
                    try:
                        real_file = check_path(cand_file, mode="read")
                    except PermissionError:
                        continue

                excluded, hidden = is_excluded_path(
                    cand_file,
                    root=root,
                    user_patterns=user_patterns,
                )
                if hidden:
                    continue

                real_str = str(real_file)
                if real_str in seen_real:
                    continue
                seen_real.add(real_str)
                candidates.append((real_file, root, excluded))

    return candidates


def build_index(
    paths: Optional[Sequence[str | Path]] = None,
    *,
    store: Optional[IndexStore] = None,
    config: Optional[SparkConfig] = None,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    show_progress: bool = True,
    console: Optional[Console] = None,
    run_id: str = "index",
) -> IndexBuildSummary:
    """Scan allowlisted directories incrementally and update the local SQLite FTS5 index."""
    t0 = time.monotonic()
    cfg = config or load_config()
    out_console = console or create_console()
    owns_store = store is None
    idx_store = store or IndexStore()

    try:
        roots = _resolve_scan_roots(paths, run_id=run_id)
        user_patterns = list(cfg.index_exclude or [])
        candidates = _collect_candidates(roots, user_patterns)

        summary = IndexBuildSummary(
            roots=[str(r) for r in roots],
            scanned=len(candidates),
        )
        seen_paths: set[str] = set()

        def _process_one(file_path: Path, is_excluded_content: bool) -> None:
            path_str = str(file_path)
            seen_paths.add(path_str)
            try:
                st = file_path.stat()
            except OSError:
                summary.errors += 1
                return

            size_b = int(st.st_size)
            mtime = float(st.st_mtime)
            ctime = float(getattr(st, "st_ctime", mtime))

            existing = idx_store.get_file(path_str)
            if existing is not None:
                same_size = int(existing.get("size", -1)) == size_b
                same_mtime = abs(float(existing.get("modified", -1.0)) - mtime) < 1e-4
                was_content = bool(existing.get("content_indexed", 0))
                # Re-index if exclusion policy changed to exclude previously indexed content
                exclusion_mismatch = is_excluded_content and was_content
                if same_size and same_mtime and not exclusion_mismatch:
                    summary.skipped_unchanged += 1
                    if is_excluded_content:
                        summary.excluded_name_only += 1
                    return

            sha = None
            chunks: list[str] = []
            duration_s: Optional[float] = None
            content_indexed = False

            if is_excluded_content:
                summary.excluded_name_only += 1
            else:
                if size_b < SHA256_SIZE_LIMIT:
                    sha = _stream_sha256(file_path)
                ext_res = extract_file_text(file_path, max_text_bytes=max_text_bytes)
                duration_s = ext_res.duration_s
                if ext_res.content_indexed and ext_res.text:
                    chunks = chunk_text(ext_res.text, chunk_size=chunk_size)
                    content_indexed = bool(chunks)

            idx_store.upsert_file(
                path=path_str,
                name=file_path.name,
                ext=file_path.suffix.lower(),
                kind=classify_kind(file_path),
                size=size_b,
                created=ctime,
                modified=mtime,
                sha256=sha,
                duration_s=duration_s,
                chunks=chunks,
                content_indexed=content_indexed,
            )
            summary.total_chunks += len(chunks)
            if existing is None:
                summary.indexed_new += 1
            else:
                summary.updated += 1

        if show_progress and candidates:
            with Progress(
                SpinnerColumn(style=CYAN),
                TextColumn("[bold]{task.description}"),
                BarColumn(complete_style=PURPLE, finished_style=CYAN),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=out_console,
                transient=True,
            ) as progress:
                task_id = progress.add_task("Indexing allowlisted files...", total=len(candidates))
                for fpath, _root, excl in candidates:
                    _process_one(fpath, excl)
                    progress.advance(task_id)
        else:
            for fpath, _root, excl in candidates:
                _process_one(fpath, excl)

        summary.removed_deleted = idx_store.prune_missing(seen_paths, roots)
        idx_store.set_meta("last_built_at", str(time.time()))
        summary.duration_s = round(time.monotonic() - t0, 3)

        log_audit_event(
            run_id=run_id,
            action=f"index_build({len(roots)} roots)",
            risk_level="SAFE",
            decision="allowed",
            reason=(
                f"scanned={summary.scanned}, new={summary.indexed_new}, "
                f"updated={summary.updated}, skipped={summary.skipped_unchanged}, "
                f"removed={summary.removed_deleted}"
            ),
        )
        return summary
    finally:
        if owns_store:
            idx_store.close()
