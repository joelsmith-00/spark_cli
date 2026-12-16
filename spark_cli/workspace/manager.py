"""Spark workspace folder management: init, classification sort, undo, watch, status, and default destinations."""

from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Optional, Sequence
import uuid

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import SparkConfig, get_outputs_dir, load_config, save_config
from spark_cli.safety.paths import add_allowed_root, check_path, list_allowed_roots
from spark_cli.ui.theme import BLUE, CYAN, DIM_GRAY, GREEN, ORANGE, PURPLE, YELLOW, create_console

WORKSPACE_SUBFOLDERS: dict[str, str] = {
    "papers": "Reference papers and templates (.pdf, .docx, .dotx, .pptx). Put sample papers or templates here.",
    "pdf": "General PDF files (reports, handouts, scanned forms, non-article PDFs).",
    "docs": "Word and text documents (.docx, .doc, .odt, .rtf, .txt, .md).",
    "sheets": "Spreadsheets and tabular data (.xlsx, .xls, .csv, .ods, .tsv).",
    "slides": "Presentations and slide decks (.pptx, .ppt, .odp).",
    "images": "Images, diagrams, charts, and screenshots (.png, .jpg, .jpeg, .webp, .gif, .svg).",
    "videos": "Video files (.mp4, .mov, .mkv, .webm, .avi).",
    "audio": "Audio files and recordings (.mp3, .wav, .m4a, .flac, .ogg).",
    "notes": "Class notes and course material (default folder for Google Classroom downloads).",
    "mail": "Mail attachments downloaded by Spark.",
    "downloads": "Files downloaded by Spark from the web.",
    "content": "Your own source text/content files for papers, letters, PDFs, and forms.",
    "outputs": "Everything Spark creates: letters, papers, form exports, summaries, fill-pdf results.",
    "inbox": "Drop ANY unsorted files here; run 'spark workspace sort' to move them to the right folder.",
}

_EXT_FOLDER_MAP: dict[str, str] = {
    ".dotx": "papers",
    ".docx": "docs",
    ".doc": "docs",
    ".odt": "docs",
    ".rtf": "docs",
    ".txt": "docs",
    ".md": "docs",
    ".xlsx": "sheets",
    ".xls": "sheets",
    ".csv": "sheets",
    ".tsv": "sheets",
    ".ods": "sheets",
    ".pptx": "slides",
    ".ppt": "slides",
    ".odp": "slides",
    ".png": "images",
    ".jpg": "images",
    ".jpeg": "images",
    ".webp": "images",
    ".gif": "images",
    ".svg": "images",
    ".bmp": "images",
    ".mp4": "videos",
    ".mov": "videos",
    ".mkv": "videos",
    ".webm": "videos",
    ".avi": "videos",
    ".m4v": "videos",
    ".mp3": "audio",
    ".wav": "audio",
    ".m4a": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".aac": "audio",
}


@dataclass
class WorkspaceInitResult:
    """Summary returned by ``init_workspace``."""

    root: Path
    created_dirs: list[str] = field(default_factory=list)
    created_readmes: list[str] = field(default_factory=list)
    allowed_added: bool = False
    indexed_files: int = 0
    already_initialized: bool = False


@dataclass
class SortMoveItem:
    """Planned or completed move from inbox/ to a workspace subfolder."""

    src: Path
    dst: Path
    target_folder: str
    reason: str


@dataclass
class WorkspaceSortResult:
    """Result of ``apply_workspace_sort``."""

    root: Path
    moves: list[SortMoveItem] = field(default_factory=list)
    batch_id: str = ""
    cancelled: bool = False


@dataclass
class WorkspaceUndoResult:
    """Result of ``undo_last_sort``."""

    root: Path
    restored: list[tuple[Path, Path]] = field(default_factory=list)
    batch_id: str = ""


@dataclass
class FolderStat:
    """Per-subfolder counts and byte total."""

    name: str
    file_count: int
    total_bytes: int


@dataclass
class WorkspaceStatus:
    """Snapshot of workspace counts, newest files, inbox count, and index freshness."""

    root: Path
    initialized: bool
    folders: list[FolderStat] = field(default_factory=list)
    total_files: int = 0
    total_bytes: int = 0
    inbox_count: int = 0
    newest_files: list[tuple[str, float, int]] = field(default_factory=list)
    indexed_files: int = 0
    index_fresh: bool = True
    index_note: str = ""


def default_workspace_path() -> Path:
    """Return the default workspace root (``~/Videos/spark``)."""
    return (Path.home() / "Videos" / "spark").expanduser().resolve()


def get_workspace_root(cfg: Optional[SparkConfig] = None, path: Optional[str | Path] = None) -> Path:
    """Resolve the Spark workspace root path from explicit argument or config."""
    if path is not None and str(path).strip():
        return Path(str(path)).expanduser().resolve()
    config = cfg or load_config()
    raw = str(getattr(config, "workspace", "") or "~/Videos/spark").strip()
    return Path(raw).expanduser().resolve()


def is_workspace_initialized(cfg: Optional[SparkConfig] = None) -> bool:
    """Return True if the configured Spark workspace exists AND is allowlisted in active SPARK_HOME."""
    root = get_workspace_root(cfg=cfg)
    if not (root.is_dir() and (root / "inbox").is_dir() and (root / "papers").is_dir()):
        return False
    try:
        from spark_cli.safety.paths import get_access_toml_path

        toml_p = get_access_toml_path()
        if not toml_p.is_file():
            return False
        resolved_str = str(root.resolve())
        return resolved_str in list_allowed_roots()
    except Exception:
        return False


def get_classroom_default_dest(cfg: Optional[SparkConfig] = None) -> Path:
    """Return default Classroom downloads destination (workspace ``notes/`` when initialized)."""
    config = cfg or load_config()
    override = str(getattr(config, "classroom_dest", "") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_workspace_initialized(config):
        return (get_workspace_root(config) / "notes").resolve()
    return (Path.home() / "Documents" / "Classroom").expanduser().resolve()


def get_mail_default_dest(cfg: Optional[SparkConfig] = None) -> Path:
    """Return default mail attachments destination (workspace ``mail/`` when initialized)."""
    config = cfg or load_config()
    override = str(getattr(config, "mail_dest", "") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_workspace_initialized(config):
        return (get_workspace_root(config) / "mail").resolve()
    return (Path.home() / "Documents" / "MailAttachments").expanduser().resolve()


def get_downloads_default_dest(cfg: Optional[SparkConfig] = None) -> Path:
    """Return default web downloads destination (workspace ``downloads/`` when initialized)."""
    config = cfg or load_config()
    raw = str(getattr(config, "downloads_dir", "./downloads") or "./downloads").strip()
    if raw == "./downloads" and is_workspace_initialized(config):
        return (get_workspace_root(config) / "downloads").resolve()
    return Path(raw).expanduser().resolve()


def get_feature_outputs_dir(feature: str, cfg: Optional[SparkConfig] = None) -> Path:
    """Return default outputs subfolder for *feature* (workspace ``outputs/<feature>`` when initialized)."""
    config = cfg or load_config()
    override = str(getattr(config, "workspace_outputs_dir", "") or "").strip()
    clean_feature = feature.strip("/\\ ") or "general"
    if override:
        target = Path(override).expanduser().resolve() / clean_feature
        target.mkdir(parents=True, exist_ok=True)
        return target
    if is_workspace_initialized(config):
        target = (get_workspace_root(config) / "outputs" / clean_feature).resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target
    target = get_outputs_dir() / clean_feature
    target.mkdir(parents=True, exist_ok=True)
    return target


def _confirm_yes_no(
    prompt: str,
    *,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    if yes:
        return True
    reader = input_fn or builtins.input
    try:
        ans = (reader(prompt) or "").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in ("y", "yes")


def _safe_incremental_index(root: Path) -> int:
    """Run local Stage 8I incremental index on *root* cleanly, returning scanned count."""
    try:
        from spark_cli.index.scanner import build_index

        summary = build_index([root], show_progress=False, run_id="workspace")
        return int(summary.scanned)
    except Exception:
        return 0


def init_workspace(
    path: Optional[str | Path] = None,
    *,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    run_index: bool = True,
) -> WorkspaceInitResult:
    """Create the Spark workspace tree, per-folder README.txt files, allowlist ONLY the root, and index it."""
    out = console or create_console()
    cfg = load_config()
    root = get_workspace_root(cfg=cfg, path=path)
    already_existed = is_workspace_initialized(cfg) and (root == get_workspace_root(cfg))

    if not yes:
        out.print(
            Panel(
                f"Workspace root: [bold {CYAN}]{root}[/]\n"
                f"Subfolders: {', '.join(WORKSPACE_SUBFOLDERS.keys())}\n"
                f"Only the workspace root will be added to ~/.spark/access.toml and indexed locally.",
                title=f"[bold {YELLOW}]⚡ Spark Workspace Setup[/]",
                box=box.ROUNDED,
                border_style=BLUE,
            )
        )
        if not _confirm_yes_no(
            f"Create/initialize Spark workspace at '{root}' and add root to allowlist? [y/n]: ",
            yes=yes,
            input_fn=input_fn,
        ):
            raise PermissionError("Workspace initialization cancelled by user.")

    created_dirs: list[str] = []
    created_readmes: list[str] = []

    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
        created_dirs.append(str(root))

    for sub, readme_desc in WORKSPACE_SUBFOLDERS.items():
        sub_dir = root / sub
        if not sub_dir.exists():
            sub_dir.mkdir(parents=True, exist_ok=True)
            created_dirs.append(sub)
        readme = sub_dir / "README.txt"
        if not readme.exists():
            readme.write_text(f"Spark Workspace — {sub}/\n{readme_desc}\n", encoding="utf-8")
            created_readmes.append(f"{sub}/README.txt")

    # Add ONLY the root folder to ~/.spark/access.toml (idempotent)
    resolved_root = str(root.resolve())
    allowed_added = False
    if resolved_root not in list_allowed_roots():
        add_allowed_root(resolved_root)
        allowed_added = True

    # Persist workspace path in ~/.spark/config.toml
    cfg.workspace = resolved_root
    save_config(cfg)

    indexed = _safe_incremental_index(root) if run_index else 0

    out.print(f"[{GREEN}]✔ Spark workspace ready:[/] {root}")
    return WorkspaceInitResult(
        root=root,
        created_dirs=created_dirs,
        created_readmes=created_readmes,
        allowed_added=allowed_added,
        indexed_files=indexed,
        already_initialized=already_existed,
    )


def _is_two_column_article_pdf(pdf_path: Path) -> bool:
    """Fast local heuristic detecting two-column academic/conference PDF layouts."""
    try:
        import pymupdf
    except Exception:
        return False

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception:
        return False

    try:
        if len(doc) == 0:
            return False
        pg = doc[0]
        pw = float(pg.rect.width or 595.0)
        blocks = pg.get_text("blocks") or []
        left_boxes: list[tuple[float, float]] = []
        right_boxes: list[tuple[float, float]] = []
        for blk in blocks:
            if len(blk) < 5:
                continue
            x0, y0, x1, y1, txt = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4] or "")
            if len(txt.strip()) < 8:
                continue
            if x1 <= pw * 0.52 and x0 >= pw * 0.02:
                left_boxes.append((y0, y1))
            elif x0 >= pw * 0.48 and x1 <= pw * 0.98:
                right_boxes.append((y0, y1))
        if len(left_boxes) >= 2 and len(right_boxes) >= 2:
            # Verify vertical side-by-side overlap between left and right columns
            for ly0, ly1 in left_boxes:
                for ry0, ry1 in right_boxes:
                    if max(ly0, ry0) < min(ly1, ry1):
                        return True
        return False
    except Exception:
        return False
    finally:
        doc.close()


def classify_inbox_file(file_path: Path) -> tuple[str, str]:
    """Classify an unsorted file into a workspace subfolder, returning ``(folder, reason)``."""
    ext = file_path.suffix.lower()
    low_name = file_path.stem.lower()

    if ext == ".pdf":
        if _is_two_column_article_pdf(file_path):
            return "papers", "two-column article PDF"
        if any(k in low_name for k in ("paper", "template", "ieee", "conference")):
            return "papers", "reference paper PDF (filename hint)"
        return "pdf", "standard PDF document"

    if ext in _EXT_FOLDER_MAP:
        mapped = _EXT_FOLDER_MAP[ext]
        if mapped == "docs" and ext in (".docx", ".doc", ".dotx") and any(
            k in low_name for k in ("paper", "template", "ieee")
        ):
            return "papers", f"template/paper ({ext})"
        if mapped == "docs" and ext in (".txt", ".md") and any(
            k in low_name for k in ("content", "draft", "notes")
        ):
            return "content", f"user text content ({ext})"
        return mapped, f"{ext} file"

    return "downloads", f"other file ({ext or 'no ext'})"


def _allocate_non_clashing_dest(dest_dir: Path, filename: str, claimed: set[str]) -> Path:
    """Return a destination path in *dest_dir* appending ``-1``, ``-2``, ... on name clashes."""
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    cand = dest_dir / filename
    counter = 1
    while cand.exists() or str(cand.resolve()) in claimed:
        cand = dest_dir / f"{stem}-{counter}{suffix}"
        counter += 1
    claimed.add(str(cand.resolve()))
    return cand


def _moves_log_path(root: Path) -> Path:
    return root / ".spark-moves.log"


def plan_workspace_sort(workspace_root: Optional[str | Path] = None) -> list[SortMoveItem]:
    """Inspect ``workspace/inbox/`` and produce a preview move plan without modifying files."""
    root = get_workspace_root(path=workspace_root)
    inbox_dir = root / "inbox"
    if not inbox_dir.is_dir():
        return []

    check_path(inbox_dir, mode="read")
    claimed: set[str] = set()
    plan: list[SortMoveItem] = []

    for item in sorted(inbox_dir.iterdir(), key=lambda p: p.name.lower()):
        if not item.is_file():
            continue
        if item.name == "README.txt" or item.name.startswith("."):
            continue
        target_folder, reason = classify_inbox_file(item)
        dest_dir = root / target_folder
        dest_path = _allocate_non_clashing_dest(dest_dir, item.name, claimed)
        plan.append(
            SortMoveItem(
                src=item,
                dst=dest_path,
                target_folder=target_folder,
                reason=reason,
            )
        )
    return plan


def apply_workspace_sort(
    plan: Optional[list[SortMoveItem]] = None,
    *,
    workspace_root: Optional[str | Path] = None,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> WorkspaceSortResult:
    """Display preview table, confirm, move files from ``inbox/`` (never delete), and log moves."""
    out = console or create_console()
    root = get_workspace_root(path=workspace_root)
    items = plan if plan is not None else plan_workspace_sort(root)
    if not items:
        out.print(f"[{DIM_GRAY}]Inbox is empty ({root / 'inbox'}). Nothing to sort.[/]")
        return WorkspaceSortResult(root=root)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Inbox Sort Preview ({len(items)} file(s))[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("File", style=f"bold {CYAN}")
    table.add_column("Classification", style="dim")
    table.add_column("Destination", style=f"bold {GREEN}")

    for mv in items:
        rel_dst = f"{mv.target_folder}/{mv.dst.name}"
        table.add_row(mv.src.name, mv.reason, rel_dst)
    out.print(table)

    if not _confirm_yes_no(
        f"Move {len(items)} file(s) from inbox/ into workspace folders? [y/n]: ",
        yes=yes,
        input_fn=input_fn,
    ):
        out.print(f"[{YELLOW}]Sort cancelled. Files remain in inbox/.[/]")
        return WorkspaceSortResult(root=root, cancelled=True)

    batch_id = uuid.uuid4().hex[:8]
    moved: list[SortMoveItem] = []
    claimed: set[str] = set()
    for mv in items:
        check_path(mv.src, mode="write")
        check_path(mv.dst.parent, mode="write")
        mv.dst.parent.mkdir(parents=True, exist_ok=True)
        final_dst = mv.dst
        if final_dst.exists() or str(final_dst.resolve()) in claimed:
            final_dst = _allocate_non_clashing_dest(mv.dst.parent, mv.src.name, claimed)
        else:
            claimed.add(str(final_dst.resolve()))
        shutil.move(str(mv.src), str(final_dst))
        moved.append(
            SortMoveItem(
                src=mv.src,
                dst=final_dst,
                target_folder=mv.target_folder,
                reason=mv.reason,
            )
        )

    entry = {
        "batch_id": batch_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "moves": [
            {"src": str(m.src), "dst": str(m.dst), "folder": m.target_folder}
            for m in moved
        ],
    }
    log_path = _moves_log_path(root)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

    _safe_incremental_index(root)
    out.print(f"[{GREEN}]✔ Sorted {len(moved)} file(s) (batch {batch_id}). Undo anytime with `spark workspace undo`.[/]")
    return WorkspaceSortResult(root=root, moves=moved, batch_id=batch_id)


def undo_last_sort(
    workspace_root: Optional[str | Path] = None,
    *,
    console: Optional[Console] = None,
) -> WorkspaceUndoResult:
    """Restore the most recent batch recorded in ``workspace/.spark-moves.log``."""
    out = console or create_console()
    root = get_workspace_root(path=workspace_root)
    log_path = _moves_log_path(root)
    if not log_path.exists():
        out.print(f"[{DIM_GRAY}]No move history found at {log_path}. Nothing to undo.[/]")
        return WorkspaceUndoResult(root=root)

    raw_lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        out.print(f"[{DIM_GRAY}]Move history is empty. Nothing to undo.[/]")
        return WorkspaceUndoResult(root=root)

    last_entry = json.loads(raw_lines[-1])
    remaining = raw_lines[:-1]
    log_path.write_text(("\n".join(remaining) + "\n") if remaining else "", encoding="utf-8")

    restored: list[tuple[Path, Path]] = []
    for rec in reversed(last_entry.get("moves", [])):
        src_orig = Path(rec["src"])
        dst_curr = Path(rec["dst"])
        if not dst_curr.exists():
            continue
        check_path(dst_curr, mode="write")
        check_path(src_orig.parent, mode="write")
        src_orig.parent.mkdir(parents=True, exist_ok=True)
        target_restore = src_orig
        if target_restore.exists():
            target_restore = _allocate_non_clashing_dest(src_orig.parent, src_orig.name, set())
        shutil.move(str(dst_curr), str(target_restore))
        restored.append((dst_curr, target_restore))

    _safe_incremental_index(root)
    batch_id = str(last_entry.get("batch_id", ""))
    out.print(f"[{GREEN}]✔ Undid sort batch {batch_id}: restored {len(restored)} file(s) back to inbox/.[/]")
    return WorkspaceUndoResult(root=root, restored=restored, batch_id=batch_id)


def _iter_user_files_in_folder(folder: Path) -> list[Path]:
    """Return user files under *folder* excluding dotfiles and generated README.txt placeholders."""
    if not folder.is_dir():
        return []
    found: list[Path] = []
    for item in folder.rglob("*"):
        if not item.is_file():
            continue
        rel_parts = item.relative_to(folder).parts
        if any(p.startswith(".") for p in rel_parts):
            continue
        if len(rel_parts) == 1 and item.name == "README.txt":
            continue
        found.append(item)
    return found


def get_workspace_status(
    workspace_root: Optional[str | Path] = None,
    *,
    cfg: Optional[SparkConfig] = None,
) -> WorkspaceStatus:
    """Compute counts, sizes, newest files, inbox count, and index freshness for Spark workspace."""
    config = cfg or load_config()
    root = get_workspace_root(cfg=config, path=workspace_root)
    initialized = root.is_dir() and (root / "inbox").is_dir() and (root / "papers").is_dir()
    if not initialized:
        return WorkspaceStatus(root=root, initialized=False, index_fresh=False, index_note="not initialized")

    folder_stats: list[FolderStat] = []
    all_files: list[tuple[str, float, int]] = []
    total_files = 0
    total_bytes = 0
    inbox_count = 0
    newest_mtime = 0.0

    for sub in WORKSPACE_SUBFOLDERS:
        sub_dir = root / sub
        files = _iter_user_files_in_folder(sub_dir)
        sub_bytes = 0
        for fp in files:
            try:
                st = fp.stat()
                sz = int(st.st_size)
                mt = float(st.st_mtime)
            except OSError:
                sz = 0
                mt = 0.0
            sub_bytes += sz
            newest_mtime = max(newest_mtime, mt)
            all_files.append((f"{sub}/{fp.relative_to(sub_dir)}", mt, sz))
        folder_stats.append(FolderStat(name=sub, file_count=len(files), total_bytes=sub_bytes))
        total_files += len(files)
        total_bytes += sub_bytes
        if sub == "inbox":
            inbox_count = len(files)

    all_files.sort(key=lambda t: t[1], reverse=True)
    newest_files = all_files[:5]

    indexed_count = 0
    latest_indexed_at = 0.0
    index_fresh = total_files == 0
    index_note = "empty" if total_files == 0 else "stale (run index rebuild)"

    try:
        from spark_cli.index.store import IndexStore

        root_prefix = str(root.resolve()) + os.sep
        with IndexStore() as store:
            cur = store._conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(indexed_at), 0), COALESCE(MAX(modified), 0) "
                "FROM files WHERE path LIKE ?",
                (root_prefix + "%",),
            )
            row = cur.fetchone()
            if row:
                indexed_count = int(row[0] or 0)
                latest_indexed_at = float(row[2] or row[1] or 0.0)
        if total_files == 0:
            index_fresh = True
            index_note = "up to date (0 files)"
        elif indexed_count > 0 and latest_indexed_at >= newest_mtime - 1.0:
            index_fresh = True
            index_note = f"fresh ({indexed_count} indexed)"
        else:
            index_fresh = False
            index_note = f"needs refresh ({indexed_count}/{total_files} indexed)"
    except Exception:
        index_fresh = False
        index_note = "index unavailable"

    return WorkspaceStatus(
        root=root,
        initialized=True,
        folders=folder_stats,
        total_files=total_files,
        total_bytes=total_bytes,
        inbox_count=inbox_count,
        newest_files=newest_files,
        indexed_files=indexed_count,
        index_fresh=index_fresh,
        index_note=index_note,
    )


def format_workspace_summary_line(cfg: Optional[SparkConfig] = None) -> str:
    """Return single-line summary for /status and `spark doctor`."""
    st = get_workspace_status(cfg=cfg)
    if not st.initialized:
        return f"Spark folder: {st.root} (not initialized — run /workspace init)"
    return f"Spark folder: {st.root}, {st.total_files} files, inbox: {st.inbox_count}"


def render_workspace_status(st: WorkspaceStatus, console: Optional[Console] = None) -> None:
    """Render Rich summary table of workspace folder counts, sizes, newest files, and index freshness."""
    out = console or create_console()
    if not st.initialized:
        out.print(
            Panel(
                f"Workspace not initialized at [bold]{st.root}[/].\n"
                "Run [cyan]spark workspace init[/] (or [cyan]/workspace init[/]) to create it.",
                title=f"[bold {YELLOW}]⚡ Spark Workspace[/]",
                box=box.ROUNDED,
                border_style=ORANGE,
            )
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Workspace: {st.root}[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Folder", style=f"bold {CYAN}")
    table.add_column("Files", justify="right")
    table.add_column("Size", justify="right", style="dim")

    for fs in st.folders:
        sz_str = f"{fs.total_bytes / 1024:.1f} KB" if fs.total_bytes >= 1024 else f"{fs.total_bytes} B"
        table.add_row(f"{fs.name}/", str(fs.file_count), sz_str)
    out.print(table)

    newest_lines = [
        f"• {rel} ({sz} B)"
        for rel, _mt, sz in st.newest_files
    ] or ["(no files yet)"]

    out.print(
        Panel(
            f"[bold]Total:[/bold] {st.total_files} file(s) · Inbox: {st.inbox_count} · "
            f"Index: {st.index_note}\n"
            f"[bold]Newest files:[/bold]\n" + "\n".join(newest_lines),
            box=box.ROUNDED,
            border_style=BLUE,
        )
    )


class WorkspaceWatcher:
    """Low-priority daemon polling watcher that ONLY runs incremental local indexing on new/changed files.

    Never opens the browser, never performs network calls, and never triggers uploads or sends.
    """

    def __init__(
        self,
        workspace_root: Optional[str | Path] = None,
        *,
        poll_interval_s: float = 10.0,
        on_notice: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.root = get_workspace_root(path=workspace_root)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.on_notice = on_notice
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seen_snapshot: dict[str, tuple[int, int]] = {}
        self.notices: list[str] = []

    def _scan_snapshot(self) -> dict[str, tuple[int, int]]:
        snap: dict[str, tuple[int, int]] = {}
        if not self.root.is_dir():
            return snap
        for sub in WORKSPACE_SUBFOLDERS:
            sub_dir = self.root / sub
            for fp in _iter_user_files_in_folder(sub_dir):
                try:
                    st = fp.stat()
                    snap[str(fp.resolve())] = (int(st.st_size), int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))))
                except OSError:
                    continue
        return snap

    def poll_once(self) -> list[str]:
        """Perform one polling diff; on new/changed files run local incremental indexing ONLY."""
        current = self._scan_snapshot()
        changed_by_folder: dict[str, int] = {}
        for path_str, sig in current.items():
            if self._seen_snapshot.get(path_str) != sig:
                try:
                    rel_parts = Path(path_str).relative_to(self.root).parts
                    folder = rel_parts[0] if rel_parts else ""
                except ValueError:
                    folder = ""
                changed_by_folder[folder] = changed_by_folder.get(folder, 0) + 1

        self._seen_snapshot = current
        if not changed_by_folder:
            return []

        _safe_incremental_index(self.root)
        notices_out: list[str] = []
        for folder, count in sorted(changed_by_folder.items()):
            noun = "file" if count == 1 else "files"
            msg = f"{count} new {noun} in {folder}/" if folder else f"{count} new {noun} in workspace"
            notices_out.append(msg)
            self.notices.append(msg)
            if self.on_notice is not None:
                self.on_notice(msg)
        return notices_out

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                self.poll_once()
            except Exception:
                continue

    def start(self) -> None:
        """Start the daemon watcher thread after seeding the initial file snapshot."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._seen_snapshot = self._scan_snapshot()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="spark-workspace-watch",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal watcher thread to exit and wait up to *timeout* seconds."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
