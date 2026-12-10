"""Local inventory of Spark-created remote items for manual cleanup (`spark cleanup list`)."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Optional, Sequence

from rich import box
from rich.console import Console
from rich.table import Table

from spark_cli.config import get_spark_home
from spark_cli.ui.theme import BLUE, CYAN, DIM_GRAY, YELLOW, create_console


def get_created_items_path(spark_home: Optional[Path] = None) -> Path:
    """Return path to ``~/.spark/created_items.json``."""
    root = spark_home or get_spark_home()
    root.mkdir(parents=True, exist_ok=True)
    return root / "created_items.json"


def _load_raw_items(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return [x for x in data["items"] if isinstance(x, dict)]
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
    except Exception:
        pass
    return []


def _write_raw_items(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"items": items}, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=".created_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def record_created_item(
    *,
    title: str,
    item_type: str,
    edit_url: str = "",
    item_id: str = "",
    run_id: str = "",
    spark_home: Optional[Path] = None,
) -> Path:
    """Record or update an item created by Spark in ``~/.spark/created_items.json``."""
    path = get_created_items_path(spark_home)
    items = _load_raw_items(path)
    now_iso = datetime.now().isoformat(timespec="seconds")

    clean_title = (title or "").strip() or "(untitled)"
    clean_type = (item_type or "").strip() or "item"
    clean_url = (edit_url or "").strip()
    clean_id = (item_id or "").strip()
    clean_run = (run_id or "").strip()

    entry = {
        "title": clean_title,
        "type": clean_type,
        "item_id": clean_id,
        "edit_url": clean_url,
        "run_id": clean_run,
        "created_at": now_iso,
    }

    updated = False
    for idx, cur in enumerate(items):
        same_id = clean_id and cur.get("item_id") == clean_id and cur.get("type") == clean_type
        same_url = clean_url and cur.get("edit_url") == clean_url and cur.get("type") == clean_type
        if same_id or same_url:
            entry["created_at"] = str(cur.get("created_at") or now_iso)
            items[idx] = entry
            updated = True
            break

    if not updated:
        items.append(entry)

    _write_raw_items(path, items)
    return path


def list_created_items(
    *,
    test_only: bool = True,
    spark_home: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """List created items (by default only those titled ``Spark Test -...``)."""
    path = get_created_items_path(spark_home)
    items = _load_raw_items(path)
    if not test_only:
        return items
    return [
        it
        for it in items
        if str(it.get("title") or "").strip().lower().startswith("spark test -")
    ]


def render_cleanup_list(
    items: Sequence[dict[str, Any]],
    *,
    show_links: bool = False,
    console: Optional[Console] = None,
) -> None:
    """Print cleanup table of Spark-created items; never deletes remote resources."""
    con = console or create_console()
    if not items:
        con.print(
            f"[{DIM_GRAY}]No matching created items recorded in ~/.spark/created_items.json.[/]"
        )
        return

    tbl = Table(
        title=f"[bold {CYAN}]Spark Created Items ({len(items)})[/]",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("Title", style="bold")
    tbl.add_column("Type", style=CYAN, no_wrap=True)
    tbl.add_column("Time", no_wrap=True)
    tbl.add_column("Run ID", style=DIM_GRAY, no_wrap=True)
    if show_links:
        tbl.add_column("Edit Link", style=DIM_GRAY)

    for it in items:
        row = [
            str(it.get("title") or "-"),
            str(it.get("type") or "-"),
            str(it.get("created_at") or "-"),
            str(it.get("run_id") or "-"),
        ]
        if show_links:
            row.append(str(it.get("edit_url") or "-"))
        tbl.add_row(*row)

    con.print(tbl)
    hint = "Pass `--links` to print edit URLs in the terminal." if not show_links else "Open each link in Google to delete test items manually."
    con.print(f"[{DIM_GRAY}]Spark never deletes remote Google items automatically. {hint}[/]")
