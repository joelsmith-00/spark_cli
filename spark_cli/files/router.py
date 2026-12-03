"""Deterministic natural-language local task routing for file tools and allowlisted apps."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from rich import box
from rich.console import Console
from rich.table import Table

from spark_cli.files.tools import file_info, find, list_dir
from spark_cli.ui.theme import CYAN, PURPLE, YELLOW, create_console

_KNOWN_EXTS = (
    "pdf",
    "mp4",
    "mov",
    "mkv",
    "webm",
    "avi",
    "txt",
    "md",
    "csv",
    "json",
    "yaml",
    "yml",
    "docx",
    "xlsx",
    "png",
    "jpg",
    "jpeg",
    "zip",
    "py",
)

_FOLDER_RE = re.compile(r"(?:in|from|inside|under|folder|dir|at)\s+([~./][^\s'\"]+|/[^\s'\"]+)", re.I)
_TRAILING_PATH_RE = re.compile(r"([~./][^\s'\"]+|/[^\s'\"]+)")


def _extract_path_token(task: str) -> Optional[str]:
    """Extract a filesystem path token cleanly from a natural-language task."""
    m = _FOLDER_RE.search(task or "")
    if m:
        return m.group(1).rstrip(".,;)?!")
    m2 = _TRAILING_PATH_RE.search(task or "")
    if m2:
        return m2.group(1).rstrip(".,;)?!")
    return None


def classify_local_route(task: str) -> Optional[dict[str, Any]]:
    """Deterministically route natural-language file/app prompts without arbitrary shell execution."""
    raw = (task or "").strip()
    low = raw.lower()
    if not raw:
        return None

    # Do not intercept browser upload or web URLs (allow local paths whose folder names include 'YouTube')
    if "http://" in low or "https://" in low or "google form" in low or ("upload" in low and "youtube" in low):
        return None

    path_tok = _extract_path_token(raw)

    # 1. Extension-filtered find: e.g., "list the pdf files in <folder>", "find mp4 files in ..."
    if any(w in low for w in ("list", "find", "show", "search")) and (
        "file" in low or "pdf" in low or "video" in low or "mp4" in low or "folder" in low or "dir" in low
    ):
        if path_tok:
            matched_exts = [
                ext
                for ext in _KNOWN_EXTS
                if re.search(rf"\b\.?{re.escape(ext)}s?\b", low)
            ]
            if matched_exts:
                return {"route": "files_find", "path": path_tok, "ext": ",".join(matched_exts)}
            if any(w in low for w in ("video", "videos", "movie", "movies")):
                return {"route": "files_find", "path": path_tok, "ext": "mp4,mov,mkv,webm"}
            return {"route": "files_ls", "path": path_tok}

    # 2. File info: e.g. "file info for <path>" / "info about <path>"
    if ("file info" in low or "info on" in low or "info about" in low or "inspect file" in low) and path_tok:
        return {"route": "files_info", "path": path_tok}

    # 3. Allowlisted app/path open: e.g. "open folder <path>" / "open file <path>"
    if path_tok and any(low.startswith(p) for p in ("open folder ", "open file ", "open path ")):
        return {"route": "open_path", "path": path_tok}

    return None


async def execute_local_route(
    route_spec: dict[str, Any],
    *,
    console: Optional[Console] = None,
) -> bool:
    """Execute a routed local file/app task via allowlist-guarded tools."""
    out = console or create_console()
    rtype = route_spec.get("route")

    if rtype == "files_find":
        path_str = str(route_spec["path"])
        ext_str = str(route_spec.get("ext") or "")
        matches = await find(path_str, ext=ext_str or None)
        table = Table(
            title=f"[bold {YELLOW}]⚡ Files matching ({ext_str}) in {Path(path_str).expanduser()}[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("#", justify="right", width=4)
        table.add_column("Name", style=f"bold {CYAN}")
        table.add_column("Path", style="dim", overflow="fold")
        table.add_column("Size", justify="right", width=10)
        table.add_column("Modified", style="dim", width=20)
        for i, ent in enumerate(matches, 1):
            table.add_row(str(i), ent.name, ent.path, ent.size_human, ent.modified)
        out.print(table)
        return True

    if rtype == "files_ls":
        path_str = str(route_spec["path"])
        entries = await list_dir(path_str)
        table = Table(
            title=f"[bold {YELLOW}]⚡ Files in {Path(path_str).expanduser()}[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Type", width=6)
        table.add_column("Name", style=f"bold {CYAN}")
        table.add_column("Size", justify="right", width=10)
        table.add_column("Modified", style="dim", width=20)
        for ent in entries:
            kind = "[purple]dir[/]" if ent.is_dir else "file"
            table.add_row(kind, ent.name + ("/" if ent.is_dir else ""), ent.size_human, ent.modified)
        out.print(table)
        return True

    if rtype == "files_info":
        info = await file_info(str(route_spec["path"]))
        out.print(f"[{CYAN}]{info.name}[/] | {info.kind} | {info.size_human} | {info.modified}")
        return True

    if rtype == "open_path":
        from spark_cli.system import open_path

        opened = open_path(str(route_spec["path"]))
        out.print(f"[{CYAN}]Opened allowlisted path:[/] {opened}")
        return True

    return False
