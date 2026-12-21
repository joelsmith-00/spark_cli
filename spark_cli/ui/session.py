"""Interactive prompt session for Spark CLI.

Powered by prompt_toolkit with slash-command autocomplete dropdown,
persistent history at ~/.spark/history.txt, Ctrl+C line clearing,
Ctrl+D / /exit termination, and reuse of existing CLI command handlers.
"""

from __future__ import annotations

import builtins
import os
import re
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from rich import box

if TYPE_CHECKING:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completion
    from prompt_toolkit.document import Document
    from prompt_toolkit.formatted_text import FormattedText
    from spark_cli.config import SparkConfig
from rich.console import Console
from rich.style import Style as RichStyle
from rich.table import Table
import typer

from spark_cli.config_fast import get_spark_home_fast, load_config_fast
from spark_cli.ui.anim import RunningAnimator
from spark_cli.ui.theme import (
    BLUE,
    CYAN,
    DIM_GRAY,
    GREEN,
    PURPLE,
    RED,
    YELLOW,
    create_console,
    get_theme_palette,
    is_no_color,
    is_truecolor,
    render_friendly_error,
)

_DEFAULT_RAG_COLLECTIONS: tuple[str, ...] = ("documents", "notes", "web", "code")

SLASH_COMMANDS: dict[str, str] = {
    "/help": "Show grouped commands or search (/help [keyword])",
    "/status": "Show feature status screen (/status [--live] [--json])",
    "/verify": "Run one-by-one feature verification (/verify [--only <feature>] [--list])",
    "/perf": "Measure startup, UI, Ollama & step latencies (/perf [--compare-models])",
    "/setup": "Interactive setup wizard (folders, Ollama model & safety)",
    "/theme": "Switch color theme (/theme dark | light | mono)",
    "/compact": "Toggle compact welcome banner (/compact [on|off])",
    "/logo": "Set welcome logo variant (/logo big | slim | line)",
    "/anim": "Toggle running animation (/anim on | off)",
    "/shortcuts": "Show keyboard & prompt shortcuts",
    "/doctor": "Check Python, Playwright, Chromium, Ollama & models",
    "/models": "List or manage local models (pull | use)",
    "/config": "Show or update settings (set <key> <value>)",
    "/rag": "Manage RAG knowledge base (add | search | list | clear)",
    "/ask": "Ask a question using RAG + local LLM",
    "/login": "Sign in to a site in a visible browser and save session",
    "/open": "Open a URL, screenshot it, and inspect page info",
    "/profiles": "List or delete saved browser profiles",
    "/browser-test": "Run built-in browser engine capability self-test",
    "/inspect": "Inspect a URL and print compact DOM snapshot",
    "/act": "Execute a JSON action on a URL once",
    "/playground": "Launch interactive no-LLM action playground",
    "/runs": "List recent agent runs or show details (show <id>)",
    "/chat": "Start persistent multi-turn browser chat (/chat [url])",
    "/accept": "Run real-UI acceptance suite (/accept [--feature F] [--repeat N])",
    "/diagnose": "Inspect failure step, locators, elements & overlays (/diagnose [run_id])",
    "/bg": "Queue a background task (/bg <task> | --recipe ... --arg k=v)",
    "/jobs": "List or watch background jobs (/jobs [--watch | clear])",
    "/job": "Show details and step log for one job (/job <id>)",
    "/pause": "Pause a background job (/pause <id>)",
    "/resume": "Resume a paused job or failed recipe run (/resume <id>)",
    "/cancel": "Cancel a background job (/cancel <id>)",
    "/recipes": "List built-in and user recipes",
    "/form": "Create a Google Form from a topic (/form <topic> --questions N)",
    "/letter": "Write a formal letter (/letter <request> [--local] [--format both|docx|pdf] [--yes])",
    "/fill-pdf": "Fill content into a sample PDF (/fill-pdf --ref <sample.pdf> --content <file>)",
    "/paper": "Guided section-by-section paper writer from a reference PDF/DOCX (/paper [--ref <file>] [--resume <id>])",
    "/pdf-analyze": "Classify and inspect fields/regions in a PDF (/pdf-analyze <file.pdf>)",
    "/files": "Inspect and manage allowlisted files (ls | find | info | trash | restore | trash-list)",
    "/workspace": "Manage Spark workspace folder (init | sort | undo | status)",
    "/index": "Manage local SQLite FTS5 file index (build | status | clear | exclude)",
    "/where": "Locate files in local index (/where <description>)",
    "/ask-files": "Ask a question about indexed local files (/ask-files <question>)",
    "/recent": "Show recently modified indexed files (/recent [--days 7] [--ext pdf])",
    "/duplicates": "Find duplicate indexed files by SHA-256 (/duplicates [path])",
    "/folder-summary": "Summarize folder counts, newest files & size (/folder-summary <path>)",
    "/outputs": "List saved outputs in ~/.spark/outputs",
    "/office": "Run local Word/Excel/PPTX/PDF tools (/office word|excel|pptx|pdf ...)",
    "/schedule": "Manage recurring schedules (list | add | show | run-now | remove)",
    "/update": "Check GitHub releases or update Spark CLI (/update [--check] [--yes])",
    "/clear": "Clear the terminal screen",
    "/exit": "Exit Spark interactive session",
}

SUBCOMMANDS: dict[str, dict[str, str]] = {
    "/theme": {
        "dark": "High-contrast dark terminal palette",
        "light": "Darkened colors readable on light terminals",
        "mono": "Monochrome palette with minimal color",
    },
    "/compact": {
        "on": "Use slim 3-row welcome logo",
        "off": "Restore big 6-row welcome logo",
    },
    "/logo": {
        "big": "Big 6-row block SPARK letters with horizontal gradient",
        "slim": "Slim 3-row block SPARK letters with horizontal gradient",
        "line": "Single-line bold SPARK header with version",
    },
    "/anim": {
        "on": "Enable running bolt pulse and spinner animation",
        "off": "Show static bolt and indicators",
    },
    "/workspace": {
        "init": "Create ~/Videos/spark subfolders, READMEs, allowlist root & index",
        "sort": "Classify and move files from workspace/inbox/",
        "undo": "Restore files from the last workspace sort",
        "status": "Show folder file counts, sizes, newest files & index freshness",
    },
    "/models": {
        "pull": "Download a model from Ollama",
        "use": "Set active default chat model",
    },
    "/config": {
        "set": "Update a configuration key and value",
    },
    "/rag": {
        "add": "Ingest a file or folder into RAG",
        "search": "Search ingested documents",
        "list": "Show RAG collections and chunk counts",
        "clear": "Clear documents from a collection",
    },
    "/profiles": {
        "delete": "Delete a saved browser profile",
    },
    "/runs": {
        "show": "Inspect step log for a run ID",
    },
    "/jobs": {
        "--watch": "Live updating background jobs table",
        "clear": "Remove finished jobs only",
    },
    "/files": {
        "ls": "List folder entries",
        "find": "Search files with filters",
        "info": "Inspect file metadata",
        "trash": "Move file to Spark Trash",
        "restore": "Restore trashed file by ID",
        "trash-list": "List Spark Trash contents",
    },
    "/index": {
        "build": "Build or incrementally update local file index",
        "status": "Show local file index statistics",
        "clear": "Clear local file index",
        "exclude": "Add or list index exclusion patterns",
    },
    "/login": {
        "google": "Sign in to Google",
        "github": "Sign in to GitHub",
        "linkedin": "Sign in to LinkedIn",
        "classroom": "Sign in to Google Classroom",
    },
    "/schedule": {
        "list": "List scheduled tasks",
        "add": "Add a recurring schedule",
        "show": "Inspect one schedule",
        "run-now": "Run a schedule once immediately",
        "pause": "Pause a schedule",
        "resume": "Resume a paused schedule",
        "remove": "Delete a schedule",
    },
    "/update": {
        "--check": "Check latest release without applying changes",
    },
}


_SLASH_CACHE_LOCK = threading.Lock()
_SLASH_COMMANDS_CACHE: Optional[dict[str, str]] = None


def get_registered_slash_commands(*, use_cache: bool = True) -> dict[str, str]:
    """Return slash commands merged dynamically with top-level CLI command descriptions (cached)."""
    global _SLASH_COMMANDS_CACHE
    with _SLASH_CACHE_LOCK:
        if use_cache and _SLASH_COMMANDS_CACHE is not None:
            return _SLASH_COMMANDS_CACHE

    merged = dict(SLASH_COMMANDS)
    try:
        from spark_cli.main import app

        for cmd in getattr(app, "registered_commands", ()) or ():
            cname = cmd.name or (
                cmd.callback.__name__.replace("_", "-") if getattr(cmd, "callback", None) else ""
            )
            if not cname:
                continue
            slash_name = f"/{cname}"
            if slash_name not in merged:
                raw_doc = (
                    getattr(cmd, "help", None)
                    or getattr(cmd, "short_help", None)
                    or (getattr(cmd.callback, "__doc__", "") if getattr(cmd, "callback", None) else "")
                    or ""
                )
                first_line = next((ln.strip() for ln in raw_doc.splitlines() if ln.strip()), "")
                merged[slash_name] = first_line[:72] or f"Run `spark {cname}`"

        for grp in getattr(app, "registered_groups", ()) or ():
            gname = getattr(grp, "name", None)
            if not gname:
                continue
            slash_name = f"/{gname}"
            if slash_name not in merged:
                raw_doc = (
                    getattr(grp, "help", None)
                    or getattr(grp, "short_help", None)
                    or (getattr(grp.typer_instance.info, "help", "") if getattr(grp, "typer_instance", None) else "")
                    or ""
                )
                first_line = next((ln.strip() for ln in raw_doc.splitlines() if ln.strip()), "")
                merged[slash_name] = first_line[:72] or f"Run `spark {gname}`"
    except Exception:
        pass
    with _SLASH_CACHE_LOCK:
        _SLASH_COMMANDS_CACHE = merged
    return merged


def refresh_slash_cache_async() -> None:
    """Warm dynamic slash command cache in a background daemon thread without blocking startup."""
    with _SLASH_CACHE_LOCK:
        if _SLASH_COMMANDS_CACHE is not None:
            return
    t = threading.Thread(
        target=lambda: get_registered_slash_commands(use_cache=False),
        daemon=True,
        name="spark-slash-cache",
    )
    t.start()


class SlashCommandCompleter:
    """Autocomplete slash commands (from registry cache, cap 50) and their subcommands."""

    def __init__(self, max_results: int = 50) -> None:
        self.max_results = min(max(1, max_results), 50)

    def get_completions(
        self, document: "Document", complete_event: object
    ) -> Iterable["Completion"]:
        """Yield up to 50 completions when the input begins with '/'."""
        from prompt_toolkit.completion import Completion

        text = document.text_before_cursor
        stripped = text.lstrip()
        if not stripped.startswith("/"):
            return

        parts = stripped.split(" ")

        # Completing top-level slash command (no space yet)
        if len(parts) == 1:
            prefix = parts[0].lower()
            commands = get_registered_slash_commands(use_cache=True)
            ordered_cmds = sorted(c for c in commands if c in SLASH_COMMANDS) + sorted(
                c for c in commands if c not in SLASH_COMMANDS
            )
            yielded = 0
            for cmd in ordered_cmds:
                if cmd.startswith(prefix):
                    yield Completion(
                        cmd,
                        start_position=-len(parts[0]),
                        display_meta=commands[cmd],
                    )
                    yielded += 1
                    if yielded >= self.max_results:
                        break
            return

        cmd = parts[0].lower()

        # Completing third token for /config set <key> or /rag clear <collection>
        if len(parts) == 3:
            sub = parts[1].lower()
            cur = parts[2].lower()
            if cmd == "/config" and sub == "set":
                from spark_cli.config import SparkConfig

                yielded = 0
                for key in sorted(SparkConfig.model_fields.keys()):
                    if key.startswith(cur):
                        yield Completion(
                            key,
                            start_position=-len(parts[2]),
                            display_meta="config key",
                        )
                        yielded += 1
                        if yielded >= self.max_results:
                            break
            elif cmd == "/rag" and sub == "clear":
                for col in (*_DEFAULT_RAG_COLLECTIONS, "all"):
                    if col.startswith(cur):
                        yield Completion(
                            col,
                            start_position=-len(parts[2]),
                            display_meta="RAG collection",
                        )
            return

        # Completing second token (subcommand)
        if len(parts) == 2 and cmd in SUBCOMMANDS:
            cur = parts[1].lower()
            for sub_name, sub_desc in SUBCOMMANDS[cmd].items():
                if sub_name.startswith(cur):
                    yield Completion(
                        sub_name,
                        start_position=-len(parts[1]),
                        display_meta=sub_desc,
                    )


def _fuzzy_score(query: str, text: str) -> Optional[int]:
    """Return lower score for closer fuzzy match, or None when ``query`` is not a subsequence."""
    q = query.strip().lower()
    if not q:
        return 0
    t = text.lower()
    if q in t:
        return t.index(q)
    pos = 0
    for ch in q:
        idx = t.find(ch, pos)
        if idx == -1:
            return None
        pos = idx + 1
    return 100 + pos


class AllowlistedFileCache:
    """In-memory cache of allowlisted file Paths refreshed asynchronously with 150ms debounce."""

    def __init__(self, debounce_s: float = 0.15, ttl_s: float = 15.0) -> None:
        self.debounce_s = debounce_s
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._cache_key: Optional[tuple[str, int]] = None
        self._files: list[Path] = []
        self._loaded_at: float = 0.0
        self._timer: Optional[threading.Timer] = None

    @staticmethod
    def _access_mtime_ns(spark_home: str) -> int:
        p = Path(spark_home) / "access.toml"
        try:
            return p.stat().st_mtime_ns
        except OSError:
            return -1

    @staticmethod
    def _scan_now(roots_tuple: tuple[str, ...]) -> list[Path]:
        root_paths: list[Path] = []
        for r in roots_tuple:
            try:
                root_paths.append(Path(r).expanduser().resolve())
            except OSError:
                continue

        candidates: list[Path] = []
        seen: set[str] = set()

        def _is_under_roots(resolved: Path) -> bool:
            return any(resolved == rt or resolved.is_relative_to(rt) for rt in root_paths)

        try:
            from spark_cli.index.store import IndexStore, get_index_db_path

            dbp = get_index_db_path()
            if dbp.exists():
                with IndexStore(dbp) as store:
                    rows = store._conn.execute(
                        "SELECT path FROM files ORDER BY modified DESC LIMIT 1000"
                    ).fetchall()
                for row in rows:
                    p = Path(str(row[0]))
                    name = p.name
                    if not name or name.startswith("."):
                        continue
                    try:
                        rp = p.resolve()
                    except OSError:
                        continue
                    if _is_under_roots(rp):
                        s = str(rp)
                        if s not in seen:
                            seen.add(s)
                            candidates.append(rp)
        except Exception:
            pass

        if len(candidates) < 250:
            for root in root_paths:
                if not root.exists() or not root.is_dir():
                    continue
                for dirpath, dirnames, filenames in os.walk(root):
                    dirnames[:] = [
                        d
                        for d in dirnames
                        if not d.startswith(".") and d not in ("node_modules", ".git", ".venv", "__pycache__")
                    ]
                    for fname in filenames:
                        if fname.startswith("."):
                            continue
                        p = Path(dirpath) / fname
                        s = str(p)
                        if s not in seen:
                            seen.add(s)
                            candidates.append(p)
                        if len(candidates) >= 1000:
                            break
                    if len(candidates) >= 1000:
                        break
        return candidates

    def refresh_now(self) -> list[Path]:
        """Synchronously rebuild the in-memory allowlisted file snapshot once."""
        from spark_cli.safety.paths import list_allowed_roots

        spark_home = str(get_spark_home_fast())
        mtime_ns = self._access_mtime_ns(spark_home)
        roots = tuple(sorted(list_allowed_roots()))
        items = self._scan_now(roots)
        with self._lock:
            self._cache_key = (spark_home, mtime_ns)
            self._files = items
            self._loaded_at = time.monotonic()
            return list(items)

    def schedule_refresh(self) -> None:
        """Schedule a 150ms-debounced background refresh without blocking keystrokes."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()

            def _bg() -> None:
                try:
                    self.refresh_now()
                except Exception:
                    pass

            self._timer = threading.Timer(self.debounce_s, _bg)
            self._timer.daemon = True
            self._timer.start()

    def get_candidates(self) -> list[Path]:
        """Return cached files immediately on keystrokes; only prime synchronously on cold miss."""
        spark_home = str(get_spark_home_fast())
        mtime_ns = self._access_mtime_ns(spark_home)
        key = (spark_home, mtime_ns)
        with self._lock:
            if self._cache_key == key:
                stale = (time.monotonic() - self._loaded_at) > self.ttl_s
                snap = list(self._files)
                if stale:
                    self.schedule_refresh()
                return snap
        return self.refresh_now()


_GLOBAL_FILE_CACHE = AllowlistedFileCache(debounce_s=0.15, ttl_s=15.0)


class AtFileCompleter:
    """Autocomplete `@path` mentions strictly from cached allowlisted files (cap 50, zero keystroke I/O)."""

    def __init__(self, max_results: int = 50, file_cache: Optional[AllowlistedFileCache] = None) -> None:
        self.max_results = min(max(1, max_results), 50)
        self._cache = file_cache or _GLOBAL_FILE_CACHE

    def _collect_allowlisted_candidates(self, fragment: str) -> list[Path]:
        """Filter cached allowlisted file paths in memory (never hits disk or DB on keystroke)."""
        candidates = self._cache.get_candidates()
        if not fragment.strip():
            return candidates[: self.max_results]

        scored: list[tuple[int, Path]] = []
        for c in candidates:
            sc = _fuzzy_score(fragment, f"{c.name} {c}")
            if sc is not None:
                scored.append((sc, c))
        scored.sort(key=lambda item: (item[0], item[1].name.lower()))
        return [p for _, p in scored[: self.max_results]]

    def get_completions(
        self, document: "Document", complete_event: object
    ) -> Iterable["Completion"]:
        """Yield `@/abs/path` completions when current token begins with '@'."""
        from prompt_toolkit.completion import Completion

        before = document.text_before_cursor
        m = re.search(r"(?:^|\s)(@[^\s]*)$", before)
        if not m:
            return
        token = m.group(1)
        fragment = token[1:]
        home = Path.home().expanduser().resolve()

        for path in self._collect_allowlisted_candidates(fragment):
            try:
                folder_display = "~/" + path.parent.relative_to(home).as_posix()
            except ValueError:
                folder_display = str(path.parent)
            yield Completion(
                f"@{path}",
                start_position=-len(token),
                display=f"@{path.name}",
                display_meta=folder_display,
            )


class SparkCompleter:
    """Unified completer dispatching `@` file mentions and `/` registry commands."""

    def __init__(self) -> None:
        self._slash = SlashCommandCompleter()
        self._at = AtFileCompleter()

    def get_completions(
        self, document: "Document", complete_event: object
    ) -> Iterable["Completion"]:
        text = document.text_before_cursor
        if text.lstrip().startswith("/"):
            yield from self._slash.get_completions(document, complete_event)
            return
        yield from self._at.get_completions(document, complete_event)


def prompt_and_add_allowed_root(
    err: PermissionError,
    console: Console,
    *,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    """Ask the user `[y/n]` to allowlist the folder behind an OutsideAllowedRootsError."""
    from spark_cli.safety.audit import log_audit_event
    from spark_cli.safety.paths import (
        OutsideAllowedRootsError,
        add_allowed_root,
        path_leaf_looks_like_extension_only,
        validate_allowlist_candidate,
    )

    if not isinstance(err, OutsideAllowedRootsError):
        return False

    if path_leaf_looks_like_extension_only(str(err.target_path)):
        console.print(
            f"[bold red]✘ Invalid path:[/bold red] '{err.target_path}' looks like a file extension only. "
            "Type the full path of the file."
        )
        return False

    if err.mode == "read" and not err.target_path.exists():
        console.print(
            f"[bold red]✘ That path does not exist:[/bold red] {err.target_path}. "
            "Type the full path of the file."
        )
        return False

    folder = err.suggested_folder
    if err.target_path.is_file():
        folder = err.target_path.parent

    forbidden_reason = validate_allowlist_candidate(folder)
    if forbidden_reason is not None:
        console.print(f"[bold red]✘ Denied:[/bold red] {forbidden_reason}")
        return False

    if err.target_path != folder:
        console.print(f"[dim]Parent folder to allow: {folder}[/dim]")

    reader = input_fn or builtins.input
    try:
        ans = (reader(f"{folder} is not allowed yet. Add it now? [y/n] ") or "").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False

    if ans not in ("y", "yes"):
        console.print(
            f"[dim]Skipped. Add later via: spark access add {folder}[/dim]"
        )
        return False

    try:
        add_allowed_root(str(folder))
    except PermissionError as deny_err:
        console.print(f"[bold red]✘ Denied:[/bold red] {deny_err}")
        return False

    log_audit_event(
        "interactive",
        f"access_add({folder})",
        "CAUTION",
        "allowed",
        "Confirmed interactively via [y/n] allowlist prompt",
    )
    _GLOBAL_FILE_CACHE.schedule_refresh()
    console.print(f"[green]✔ Added allowed root:[/green] {folder}")
    return True


def resolve_at_file_mentions(
    line: str,
    console: Console,
    *,
    input_fn: Optional[Callable[[str], str]] = None,
) -> tuple[str, bool]:
    """Expand ``@path`` mentions to allowlisted absolute paths; optionally prompt `[y/n]` to add."""
    from spark_cli.safety.paths import (
        OutsideAllowedRootsError,
        check_path,
        validate_existing_file_input,
    )

    pattern = re.compile(r'(?:(?<=^)|(?<=\s))@("[^"]+"|\S+)')
    matches = list(pattern.finditer(line))
    if not matches:
        return line, True

    out = line
    offset = 0
    for m in matches:
        raw_tok = m.group(1).strip('"')
        resolved_tok = raw_tok
        try:
            _, val_err = validate_existing_file_input(resolved_tok)
        except PermissionError as err:
            console.print(f"[bold red]✘ Attachment '@{raw_tok}' refused:[/bold red] {err}")
            return line, False
        if val_err is not None and "/" not in resolved_tok and "\\" not in resolved_tok:
            from spark_cli.workspace.resolver import resolve_spark_file

            ws_match = resolve_spark_file(
                resolved_tok,
                console=console,
                input_fn=input_fn,
                prompt_if_ambiguous=input_fn is not None,
            )
            if ws_match.path is not None:
                resolved_tok = str(ws_match.path)
                val_err = None
        if val_err is not None:
            console.print(f"[bold red]✘ Attachment '@{raw_tok}' invalid:[/bold red] {val_err}")
            return line, False

        try:
            resolved = check_path(resolved_tok, mode="read")
        except OutsideAllowedRootsError as err:
            if input_fn is not None and prompt_and_add_allowed_root(
                err, console=console, input_fn=input_fn
            ):
                try:
                    resolved = check_path(resolved_tok, mode="read")
                except PermissionError as err2:
                    console.print(f"[bold red]✘ Attachment '@{raw_tok}' refused:[/bold red] {err2}")
                    return line, False
            else:
                console.print(
                    f"[bold red]✘ Attachment '@{raw_tok}' refused:[/bold red] {err}\n"
                    f"Allowlist its parent folder first with: [cyan]spark access add {err.suggested_folder}[/cyan]"
                )
                return line, False
        except PermissionError as err:
            console.print(
                f"[bold red]✘ Attachment '@{raw_tok}' refused:[/bold red] {err}\n"
                f"Allowlist its parent folder first with: [cyan]spark access add {Path(resolved_tok).expanduser().parent}[/cyan]"
            )
            return line, False

        abs_str = str(resolved)
        replacement = f'"{abs_str}"' if " " in abs_str else abs_str
        start, end = m.start() + offset, m.end() + offset
        out = out[:start] + replacement + out[end:]
        offset += len(replacement) - (m.end() - m.start())

    return out, True


class ToolbarStatusCache:
    """Non-blocking background status cache for Ollama, git, queue/schedule counts, and warm-up."""

    def __init__(self, host: str = "http://localhost:11434", interval_s: float = 15.0) -> None:
        self.host = host
        self.interval_s = interval_s
        self.ollama_ok: bool = False
        self.git_label: str = ""
        self.queue_cnt: int = 0
        self.sched_cnt: int = 0
        self.jobs_running: int = 0
        self.jobs_waiting: int = 0
        self.warmup_status: str = ""  # "", "warming", "ready"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False

    def set_job_counts(self, running: int, waiting: int) -> None:
        with self._lock:
            self.jobs_running = max(0, int(running))
            self.jobs_waiting = max(0, int(waiting))

    def set_warmup_status(self, status: str) -> None:
        with self._lock:
            self.warmup_status = status

    def _poll_once(self) -> None:
        from spark_cli.ui.welcome import check_ollama_connected, format_cwd_tilde, get_git_status_summary

        ok = check_ollama_connected(self.host, timeout=0.6)
        cwd_txt = format_cwd_tilde()
        branch, changed = get_git_status_summary()
        git_str = f"{cwd_txt} ({branch}{'*' if changed > 0 else ''})" if branch else cwd_txt

        spark_home = get_spark_home_fast()
        q_cnt = 0
        q_dir = spark_home / "queues"
        if q_dir.is_dir():
            try:
                q_cnt = sum(1 for p in q_dir.iterdir() if p.is_dir())
            except OSError:
                q_cnt = 0

        s_cnt = 0
        sched_file = spark_home / "schedule.toml"
        if sched_file.is_file():
            try:
                import tomllib

                sdata = tomllib.loads(sched_file.read_text(encoding="utf-8"))
                s_cnt = sum(1 for s in (sdata.get("schedules") or []) if s.get("enabled", True))
            except Exception:
                s_cnt = 0

        j_run = 0
        j_wait = 0
        jobs_file = spark_home / "jobs" / "jobs.json"
        if jobs_file.is_file():
            try:
                import json

                jdata = json.loads(jobs_file.read_text(encoding="utf-8"))
                jlist = jdata.get("jobs") if isinstance(jdata, dict) else []
                for item in jlist or []:
                    st = item.get("status") if isinstance(item, dict) else None
                    if st == "running":
                        j_run += 1
                    elif st in ("waiting-for-you", "paused"):
                        j_wait += 1
            except Exception:
                pass

        with self._lock:
            self.ollama_ok = ok
            self.git_label = git_str
            self.queue_cnt = q_cnt
            self.sched_cnt = s_cnt
            self.jobs_running = j_run
            self.jobs_waiting = j_wait

    def start(self) -> None:
        if self._started:
            return
        self._started = True

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    self._poll_once()
                except Exception:
                    pass
                self._stop_event.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True, name="spark-toolbar-poller")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def snapshot(self) -> tuple[bool, str, int, int, str, int, int]:
        with self._lock:
            return (
                self.ollama_ok,
                self.git_label,
                self.queue_cnt,
                self.sched_cnt,
                self.warmup_status,
                self.jobs_running,
                self.jobs_waiting,
            )


def _get_console() -> Console:
    """Create a Rich Console respecting theme and NO_COLOR."""
    return create_console()


def _split_tokens(text: str) -> list[str]:
    """Split user input like a shell, falling back to whitespace split on unclosed quotes."""
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


class InteractiveSession:
    """Stateful controller for Spark's interactive CLI prompt."""

    def __init__(
        self,
        console: Optional[Console] = None,
        *,
        config: Optional["SparkConfig"] = None,
        input_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        """Initialize session helpers and non-blocking toolbar status cache."""
        home = get_spark_home_fast()
        home.mkdir(parents=True, exist_ok=True)
        self.console = console or _get_console()
        self.history_path: Path = home / "history.txt"
        self._explicit_config: Optional[Any] = config
        self._input_fn: Optional[Callable[[str], str]] = input_fn
        self._compact_mode: bool = False
        self._bg_runner: Optional[Any] = None
        self._warmup_done_event = threading.Event()
        self._warmup_done_event.set()
        self._warmup_started = False
        cfg = config or load_config_fast()
        self._toolbar_cache = ToolbarStatusCache(host=cfg.ollama_host, interval_s=15.0)
        anim_on = bool(getattr(cfg, "animation", True)) and sys.stdin.isatty() and sys.stdout.isatty()
        self._animator = RunningAnimator(enabled=anim_on, fps=6.0)

    def _get_confirm_input_fn(self) -> Callable[[str], str]:
        return self._input_fn if self._input_fn is not None else builtins.input

    def start_model_warmup(self) -> None:
        """Warm the configured Ollama model in a background thread (silent on failure)."""
        cfg = self._explicit_config or load_config_fast()
        if (cfg.provider or "ollama").lower().strip() != "ollama":
            self._warmup_done_event.set()
            return
        self._warmup_started = True
        self._warmup_done_event.clear()
        self._toolbar_cache.set_warmup_status("warming")

        def _bg_warmup() -> None:
            try:
                from spark_cli.providers.ollama import OllamaProvider

                prov = OllamaProvider(
                    model=cfg.model,
                    embed_model=cfg.embed_model,
                    host=cfg.ollama_host,
                )
                ok = prov.warmup(keep_alive=getattr(cfg, "keep_alive", "30m"), timeout=120.0)
                self._toolbar_cache.set_warmup_status("ready" if ok else "")
            except Exception:
                self._toolbar_cache.set_warmup_status("")
            finally:
                self._warmup_done_event.set()

        t = threading.Thread(target=_bg_warmup, daemon=True, name="spark-model-warmup")
        t.start()

    def render_bottom_toolbar(self, *, width: Optional[int] = None) -> "FormattedText":
        """Build the live status bar strictly from non-blocking cached state (<1ms)."""
        from prompt_toolkit.formatted_text import FormattedText
        from spark_cli.ui.welcome import format_cwd_tilde

        ollama_ok, cached_git, queue_cnt, sched_cnt, warmup_st, j_run, j_wait = self._toolbar_cache.snapshot()
        if self._bg_runner is not None:
            try:
                from spark_cli.jobs.ui import count_jobs_by_activity

                j_run, j_wait = count_jobs_by_activity(self._bg_runner.list_jobs())
            except Exception:
                pass
        left = cached_git or format_cwd_tilde()
        cfg = self._explicit_config or load_config_fast()

        eff_width = width or self.console.width
        dot_style = f"fg:{GREEN}" if ollama_ok else f"fg:{RED}"
        anim_frame = self._animator.frame()
        fragments: list[tuple[str, str]] = [
            ("class:toolbar.left", f" {left}  "),
            ("class:toolbar.sep", "│  "),
        ]
        if anim_frame.state != "idle":
            sym_style = f"fg:{anim_frame.color}" if anim_frame.color else "class:toolbar.mid"
            spin_part = f" {anim_frame.spinner}" if anim_frame.spinner else ""
            fragments.append((sym_style, f"{anim_frame.symbol}{spin_part} {anim_frame.label}  "))
            fragments.append(("class:toolbar.sep", "│  "))
        elif warmup_st == "warming":
            fragments.append(("class:toolbar.right", "model warming up...  "))
            fragments.append(("class:toolbar.sep", "│  "))

        if j_run > 0 or j_wait > 0:
            fragments.append(("class:toolbar.mid", f"jobs: {j_run} running · {j_wait} waiting  "))
            if j_wait > 0:
                fragments.append((f"fg:{YELLOW} bold", f"⚠ {j_wait} need you  "))
            fragments.append(("class:toolbar.sep", "│  "))

        right = (
            f"{cfg.model} · profile {cfg.profile}"
            if eff_width < 80
            else f"{cfg.model} · profile {cfg.profile} · queue {queue_cnt} · schedule {sched_cnt}"
        )
        fragments.extend(
            [
                ("class:toolbar.mid", f"safety: {cfg.safety_mode} "),
                (dot_style, "●"),
                ("class:toolbar.mid", " ollama  │  "),
                ("class:toolbar.right", f"{right} "),
            ]
        )
        return FormattedText(fragments)

    def print_help(self, query: Optional[str] = None) -> None:
        """Display grouped slash commands (optionally filtered by search ``query``)."""
        cfg = self._explicit_config or load_config_fast()
        palette = get_theme_palette(config=cfg)
        q = (query or "").strip().lower()

        groups: tuple[tuple[str, tuple[str, ...]], ...] = (
                ("Session & UI", ("/help", "/status", "/verify", "/perf", "/setup", "/theme", "/compact", "/logo", "/anim", "/shortcuts", "/clear", "/exit")),
            (
                "Diagnostics & Config",
                ("/doctor", "/models", "/config", "/rag", "/ask"),
            ),
            (
                "Browser & Agent",
                ("/login", "/open", "/profiles", "/browser-test", "/inspect", "/act", "/playground", "/runs", "/bg", "/jobs", "/job", "/pause", "/resume", "/cancel"),
            ),
            (
                "Recipes & Documents",
                ("/recipes", "/form", "/letter", "/paper", "/fill-pdf", "/pdf-analyze", "/outputs"),
            ),
            (
                "Files & Local Index",
                ("/files", "/workspace", "/index", "/where", "/ask-files", "/recent", "/duplicates", "/folder-summary"),
            ),
        )

        all_cmds = get_registered_slash_commands()
        categorized = {c for _, cmds in groups for c in cmds}
        extra_cmds = tuple(sorted(c for c in all_cmds if c not in categorized))

        table = Table(
            title=f"[bold {palette.yellow}]⚡ Spark Interactive Commands"
            + (f" (filter: {query})" if q else "")
            + "[/]",
            box=box.ROUNDED,
            border_style=palette.purple,
            header_style=f"bold {palette.yellow}",
            padding=(0, 1),
            title_justify="left",
        )
        table.add_column("Group", style=palette.dim_gray, no_wrap=True)
        table.add_column("Command", style=f"bold {palette.cyan}", min_width=20)
        table.add_column("Description")

        shown = 0
        for grp_name, grp_cmds in (*groups, ("Additional CLI", extra_cmds)):
            first_in_grp = True
            for c in grp_cmds:
                if c not in all_cmds:
                    continue
                desc = all_cmds[c]
                if q and q not in c.lower() and q not in desc.lower() and q not in grp_name.lower():
                    continue
                table.add_row(grp_name if first_in_grp else "", c, desc)
                first_in_grp = False
                shown += 1

        if shown == 0:
            self.console.print(
                f"[{palette.yellow}]No commands matching '{query}'.[/{palette.yellow}] Run [bold]/help[/bold] to see all commands."
            )
            return

        self.console.print(table)
        self.console.print(
            "Tip: /help <keyword> filters commands · @path attaches allowlisted files · /shortcuts for keybindings.",
            style=RichStyle(color=palette.dim_gray),
        )

    def print_shortcuts(self) -> None:
        """Render concise interactive keyboard & prompt shortcuts cheat sheet."""
        cfg = self._explicit_config or load_config_fast()
        palette = get_theme_palette(config=cfg)
        tbl = Table(
            title=f"[bold {palette.cyan}]Spark Prompt Shortcuts[/]",
            box=box.ROUNDED,
            border_style=palette.blue,
            header_style=f"bold {palette.yellow}",
            title_justify="left",
        )
        tbl.add_column("Key / Syntax", style=f"bold {palette.cyan}", no_wrap=True)
        tbl.add_column("Action")
        for key, action in (
            ("Enter", "Apply highlighted completion or submit prompt"),
            ("Shift+Enter / Alt+Enter", "Insert a newline inside multiline prompt"),
            ("Tab / ↑ / ↓", "Cycle slash/file completions or command history"),
            ("/<command>", "Run slash or CLI command directly in session"),
            ("@path/to/file", "Attach an allowlisted file (tab-complete enabled)"),
            ("Ctrl+C", "Clear current prompt line without quitting"),
            ("Ctrl+D or /exit", "Exit Spark interactive session cleanly"),
        ):
            tbl.add_row(key, action)
        self.console.print(tbl)

    def handle_slash_command(self, line: str) -> bool:
        """Execute a slash command, reusing existing CLI command functions.

        Args:
            line: Raw user input starting with '/'.

        Returns:
            True to keep the session running, False to exit.
        """
        from spark_cli.main import (
            act_cmd,
            ask_cmd,
            browser_test_cmd,
            delete_profile_cmd,
            doctor_cmd,
            form_cmd,
            inspect_cmd,
            list_models_cmd,
            list_outputs_cmd,
            list_profiles_cmd,
            list_recipes_cmd,
            list_runs_cmd,
            login_cmd,
            open_cmd,
            playground_cmd,
            pull_model_cmd,
            rag_add_cmd,
            rag_clear_cmd,
            rag_list_cmd,
            rag_search_cmd,
            set_config_cmd,
            show_config_callback,
            show_run_cmd,
            use_model_cmd,
        )

        tokens = _split_tokens(line.strip())
        if not tokens:
            return True

        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in ("/exit", "/quit"):
            self.console.print("[cyan]Goodbye! ⚡[/cyan]")
            return False

        if cmd == "/clear":
            self.console.clear()
            return True

        if cmd == "/help":
            self.print_help(query=" ".join(args) if args else None)
            return True

        if cmd == "/shortcuts":
            self.print_shortcuts()
            return True

        if cmd == "/theme":
            cfg_now = self._explicit_config or load_config_fast()
            if not args:
                pal = get_theme_palette(config=cfg_now)
                self.console.print(
                    f"Active theme: [bold {pal.cyan}]{pal.name}[/] (available: dark, light, mono · change via `/theme <mode>`)"
                )
                return True
            target_theme = args[0].strip().lower()
            try:
                from spark_cli.config import set_config_value

                updated_cfg, _ = set_config_value("theme", target_theme)
                if self._explicit_config is not None:
                    self._explicit_config = updated_cfg
                pal = get_theme_palette(config=updated_cfg)
                self.console.print(f"[{pal.green}]✔ Theme set to '{pal.name}' and saved to config.toml[/{pal.green}]")
            except ValueError as err:
                self.console.print(f"[bold red]✘ {err}[/bold red]")
            return True

        if cmd == "/compact":
            from spark_cli.ui.welcome import build_welcome_panel

            if args and args[0].lower() in ("on", "true", "1"):
                self._compact_mode = True
            elif args and args[0].lower() in ("off", "false", "0"):
                self._compact_mode = False
            else:
                self._compact_mode = not self._compact_mode
            cfg_now = self._explicit_config or load_config_fast()
            self.console.print(build_welcome_panel(config=cfg_now, width=self.console.width, compact=self._compact_mode))
            return True

        if cmd == "/logo":
            from spark_cli.config import set_config_value
            from spark_cli.ui.welcome import build_welcome_panel

            cfg_now = self._explicit_config or load_config_fast()
            pal = get_theme_palette(config=cfg_now)
            if not args:
                cur_logo = getattr(cfg_now, "logo", "big")
                self.console.print(
                    f"Active logo variant: [bold {pal.cyan}]{cur_logo}[/] (available: big, slim, line · change via `/logo <variant>`)"
                )
                return True
            target_logo = args[0].strip().lower()
            if target_logo not in ("big", "slim", "line"):
                self.console.print("[bold red]✘ Invalid logo variant.[/bold red] Use `/logo big`, `/logo slim`, or `/logo line`.")
                return True
            updated_cfg, typed_logo = set_config_value("logo", target_logo)
            if self._explicit_config is not None:
                self._explicit_config = updated_cfg
            self.console.print(f"[{pal.green}]✔ Logo variant set to '{typed_logo}' and saved to config.toml[/{pal.green}]")
            self.console.print(build_welcome_panel(config=updated_cfg, width=self.console.width, logo=typed_logo))
            return True

        if cmd == "/anim":
            cfg_now = self._explicit_config or load_config_fast()
            pal = get_theme_palette(config=cfg_now)
            if not args:
                state_str = "on" if getattr(cfg_now, "animation", True) else "off"
                self.console.print(
                    f"Animation is currently [bold {pal.cyan}]{state_str}[/]. Change with `/anim on` or `/anim off`."
                )
                return True
            raw_val = args[0].strip().lower()
            if raw_val not in ("on", "off", "true", "false", "1", "0"):
                self.console.print("[bold red]✘ Invalid animation setting.[/bold red] Use `/anim on` or `/anim off`.")
                return True
            from spark_cli.config import set_config_value

            updated_cfg, typed_val = set_config_value("animation", raw_val)
            if self._explicit_config is not None:
                self._explicit_config = updated_cfg
            self._animator.enabled = bool(typed_val) and sys.stdin.isatty() and sys.stdout.isatty() and not is_no_color()
            if not typed_val:
                self._animator.stop()
            self.console.print(
                f"[{pal.green}]✔ Animation set to '{'on' if typed_val else 'off'}' and saved to config.toml[/{pal.green}]"
            )
            return True

        try:
            if cmd == "/perf":
                from spark_cli.perf import compare_models_benchmark, render_perf_report, run_perf_suite

                if "--compare-models" in args:
                    compare_models_benchmark(console=self.console)
                    return True
                rep = run_perf_suite(skip_llm="--skip-llm" in args)
                if "--json" in args:
                    self.console.print_json(rep.model_dump_json())
                else:
                    render_perf_report(rep, console=self.console)
                return True

            if cmd == "/setup":
                from spark_cli.main import setup_cmd

                setup_cmd(non_interactive=False)
                return True

            if cmd == "/status":
                from spark_cli.status import (
                    collect_offline_status,
                    render_status_report,
                    resolve_live_targets,
                    run_live_status_probes,
                    save_cached_status_report,
                )
                from spark_cli.main import _run_async

                s_live = "--live" in args
                s_yes = "--yes" in args or "-y" in args
                s_json = "--json" in args
                s_feats = [a for a in args if not a.startswith("-")]
                if s_live:
                    try:
                        targets = resolve_live_targets(s_feats or None)
                    except ValueError as err:
                        self.console.print(f"[bold red]✘ {err}[/bold red]")
                        return True
                    if not s_yes:
                        from rich.prompt import Confirm

                        ok_go = Confirm.ask(
                            f"Run read-only live browser check for [{', '.join(targets)}]? "
                            "(Saves 1 screenshot each to ~/.spark/debug/status/; no mutations.)",
                            console=self.console,
                            default=False,
                        )
                        if not ok_go:
                            self.console.print("[yellow]Live probe cancelled. Showing offline status.[/yellow]")
                            s_live = False
                if s_live:
                    rep = _run_async(run_live_status_probes(s_feats or None))
                else:
                    rep = collect_offline_status()
                    save_cached_status_report(rep)
                if s_json:
                    self.console.print_json(rep.model_dump_json())
                else:
                    render_status_report(rep, console=self.console)
                return True

            if cmd == "/verify":
                from spark_cli.main import _run_async
                from spark_cli.verify_all import render_verify_list, run_verify_all

                if "--list" in args:
                    render_verify_list(console=self.console)
                    return True
                only_list: list[str] = []
                repeat_n = 1
                stop_fail = False
                i = 0
                while i < len(args):
                    tok = args[i]
                    if tok == "--only" and i + 1 < len(args):
                        only_list.append(args[i + 1])
                        i += 2
                        continue
                    if tok == "--repeat" and i + 1 < len(args):
                        try:
                            repeat_n = max(1, int(args[i + 1]))
                        except ValueError:
                            self.console.print("[bold red]✘ --repeat must be an integer >= 1[/bold red]")
                            return True
                        i += 2
                        continue
                    if tok == "--stop-on-fail":
                        stop_fail = True
                        i += 1
                        continue
                    if not tok.startswith("-"):
                        only_list.append(tok)
                    i += 1
                try:
                    _run_async(
                        run_verify_all(
                            only=only_list or None,
                            repeat=repeat_n,
                            stop_on_fail=stop_fail,
                            console=self.console,
                        )
                    )
                except ValueError as err:
                    self.console.print(f"[bold red]✘ {err}[/bold red]")
                return True

            if cmd == "/doctor":
                doctor_cmd()
                return True

            if cmd == "/models":
                if not args:
                    list_models_cmd(ctx=None)
                elif args[0].lower() == "pull" and len(args) >= 2:
                    pull_model_cmd(name=args[1])
                elif args[0].lower() == "use" and len(args) >= 2:
                    use_model_cmd(name=args[1])
                else:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /models | /models pull <name> | /models use <name>"
                    )
                return True

            if cmd == "/config":
                if not args:
                    show_config_callback(ctx=None)
                elif args[0].lower() == "set" and len(args) >= 3:
                    set_config_cmd(key=args[1], value=" ".join(args[2:]))
                else:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /config | /config set <key> <value>"
                    )
                return True

            if cmd == "/rag":
                if not args:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /rag add <path> | /rag search <query> | "
                        "/rag list | /rag clear <collection>"
                    )
                    return True
                sub = args[0].lower()
                if sub == "list":
                    rag_list_cmd()
                elif sub == "add" and len(args) >= 2:
                    rag_add_cmd(path=" ".join(args[1:]))
                elif sub == "search" and len(args) >= 2:
                    rag_search_cmd(query=" ".join(args[1:]), k=4)
                elif sub == "clear" and len(args) >= 2:
                    rag_clear_cmd(collection=args[1])
                else:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /rag add <path> | /rag search <query> | "
                        "/rag list | /rag clear <collection>"
                    )
                return True

            if cmd == "/ask":
                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /ask <question>")
                else:
                    ask_cmd(question=" ".join(args), k=4)
                return True

            if cmd == "/bg":
                raw_bg = line.strip()[3:].strip()
                if not raw_bg:
                    self.console.print('[yellow]Usage:[/yellow] /bg "<task>" | /bg --recipe <name> --arg k=v')
                    return True
                self._queue_bg_task(raw_bg)
                return True

            if cmd == "/jobs":
                from spark_cli.jobs.ui import load_jobs_snapshot, render_jobs_table, watch_jobs_live

                if args and args[0].lower() == "clear":
                    if self._bg_runner is not None:
                        cleared = self._bg_runner.clear_finished()
                    else:
                        from spark_cli.jobs import JobManager

                        cleared = JobManager(config=self._explicit_config).clear_finished()
                    self.console.print(f"[green]✔ Cleared {cleared} finished job(s).[/green]")
                    return True
                if "--watch" in args:
                    jobs_fn = (
                        self._bg_runner.list_jobs
                        if self._bg_runner is not None
                        else load_jobs_snapshot
                    )
                    watch_jobs_live(jobs_fn, console=self.console)
                    return True
                jobs_list = (
                    self._bg_runner.list_jobs()
                    if self._bg_runner is not None
                    else load_jobs_snapshot()
                )
                render_jobs_table(jobs_list, console=self.console)
                return True

            if cmd == "/job":
                from spark_cli.jobs.ui import load_jobs_snapshot, render_job_detail

                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /job <id>")
                    return True
                jid = args[0].strip()
                job_obj = (
                    self._bg_runner.get_job(jid)
                    if self._bg_runner is not None
                    else next((j for j in load_jobs_snapshot() if j.id == jid), None)
                )
                if job_obj is None:
                    self.console.print(f"[bold red]✘ Job '{jid}' not found.[/bold red]")
                    return True
                render_job_detail(job_obj, console=self.console)
                return True

            if cmd == "/pause":
                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /pause <id>")
                    return True
                jid = args[0].strip()
                runner = self._ensure_bg_runner()
                if runner.pause(jid):
                    self.console.print(f"[yellow]⏸ Paused job {jid}.[/yellow]")
                else:
                    self.console.print(f"[bold red]✘ Could not pause '{jid}'.[/bold red]")
                return True

            if cmd == "/chat":
                from spark_cli.main import chat_cmd

                chat_url = None
                chat_headless: Optional[bool] = None
                chat_yolo = False
                for a in args:
                    if a == "--headless":
                        chat_headless = True
                    elif a == "--show":
                        chat_headless = False
                    elif a == "--yolo":
                        chat_yolo = True
                    elif not a.startswith("-") and chat_url is None:
                        chat_url = a
                chat_cmd(
                    url=chat_url,
                    profile=None,
                    headless=chat_headless,
                    resume=None,
                    max_steps=15,
                    yolo=chat_yolo,
                    provider=None,
                    model=None,
                    no_dashboard=True,
                    no_recipe=False,
                )
                return True

            if cmd == "/accept":
                from spark_cli.accept import run_acceptance_cli

                list_only = "--list" in args
                mock_only = "--mock-only" in args
                rep_val = 3
                feats: list[str] = []
                ai = 0
                while ai < len(args):
                    tok = args[ai]
                    if tok == "--repeat" and ai + 1 < len(args):
                        try:
                            rep_val = max(1, int(args[ai + 1]))
                        except ValueError:
                            pass
                        ai += 2
                        continue
                    if tok == "--feature" and ai + 1 < len(args):
                        feats.append(args[ai + 1])
                        ai += 2
                        continue
                    ai += 1
                run_acceptance_cli(
                    features=feats or None,
                    repeat=rep_val,
                    list_only=list_only,
                    mock_only=mock_only,
                    console=self.console,
                )
                return True

            if cmd == "/diagnose":
                from spark_cli.recipes.diagnose import load_diagnostic, render_diagnose_panel

                rid = args[0].strip() if args else None
                try:
                    _rd, rep = load_diagnostic(rid)
                    render_diagnose_panel(rep, console=self.console)
                except FileNotFoundError as exc:
                    self.console.print(f"[bold red]✘ Diagnose failed:[/bold red] {exc}")
                return True

            if cmd == "/resume":
                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /resume <run_or_job_id>")
                    return True
                jid = args[0].strip()
                from spark_cli.config import get_spark_home

                if (get_spark_home() / "runs" / jid / "progress.json").exists():
                    from spark_cli.recipes.diagnose import resume_recipe_run

                    res = _run_async(resume_recipe_run(jid, console=self.console))
                    if getattr(res, "success", False):
                        self.console.print(f"[green]✔ {res.message}[/green]")
                    else:
                        self.console.print(f"[bold red]✘ {getattr(res, 'message', 'Resume failed.')}[/bold red]")
                    return True
                runner = self._ensure_bg_runner()
                if runner.resume(jid):
                    self.console.print(f"[green]▶ Resumed job {jid}.[/green]")
                else:
                    self.console.print(f"[bold red]✘ Could not resume '{jid}'.[/bold red]")
                return True

            if cmd == "/cancel":
                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /cancel <id>")
                    return True
                jid = args[0].strip()
                runner = self._ensure_bg_runner()
                if runner.cancel(jid):
                    self.console.print(f"[yellow]⏹ Cancelled job {jid}.[/yellow]")
                else:
                    self.console.print(f"[bold red]✘ Could not cancel '{jid}'.[/bold red]")
                return True

            if cmd == "/login":
                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /login <site|url> [--profile NAME]")
                else:
                    site_arg = args[0]
                    prof_arg: Optional[str] = None
                    if "--profile" in args:
                        pidx = args.index("--profile")
                        if pidx + 1 < len(args):
                            prof_arg = args[pidx + 1]
                    login_cmd(site=site_arg, profile=prof_arg)
                return True

            if cmd == "/open":
                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /open <url> [--profile NAME] [--headless]")
                else:
                    url_arg = args[0]
                    prof_arg = None
                    headless_flag = "--headless" in args
                    if "--profile" in args:
                        pidx = args.index("--profile")
                        if pidx + 1 < len(args):
                            prof_arg = args[pidx + 1]
                    open_cmd(url=url_arg, profile=prof_arg, headless=headless_flag)
                return True

            if cmd == "/profiles":
                if not args:
                    list_profiles_cmd(ctx=None)
                elif args[0].lower() == "delete" and len(args) >= 2:
                    delete_profile_cmd(name=args[1])
                else:
                    self.console.print("[yellow]Usage:[/yellow] /profiles | /profiles delete <name>")
                return True

            if cmd == "/browser-test":
                browser_test_cmd(headless="--headless" in args)
                return True

            if cmd == "/inspect":
                if not args:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /inspect <url> [--profile NAME] [--headless] [--json]"
                    )
                else:
                    url_arg = args[0]
                    prof_arg = None
                    if "--profile" in args:
                        pidx = args.index("--profile")
                        if pidx + 1 < len(args):
                            prof_arg = args[pidx + 1]
                    max_els = 60
                    if "--max-elements" in args:
                        midx = args.index("--max-elements")
                        if midx + 1 < len(args) and args[midx + 1].isdigit():
                            max_els = int(args[midx + 1])
                    inspect_cmd(
                        url=url_arg,
                        profile=prof_arg,
                        headless="--headless" in args,
                        as_json="--json" in args,
                        max_elements=max_els,
                    )
                return True

            if cmd == "/act":
                if len(args) < 2:
                    self.console.print(
                        '[yellow]Usage:[/yellow] /act <url> "<json action>" [--profile NAME] [--headless]'
                    )
                else:
                    url_arg = args[0]
                    action_arg = args[1]
                    prof_arg = None
                    if "--profile" in args:
                        pidx = args.index("--profile")
                        if pidx + 1 < len(args):
                            prof_arg = args[pidx + 1]
                    act_cmd(
                        url=url_arg,
                        action_json=action_arg,
                        profile=prof_arg,
                        headless="--headless" in args,
                    )
                return True

            if cmd == "/playground":
                if not args:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /playground <url> [--profile NAME] [--headless]"
                    )
                else:
                    url_arg = args[0]
                    prof_arg = None
                    if "--profile" in args:
                        pidx = args.index("--profile")
                        if pidx + 1 < len(args):
                            prof_arg = args[pidx + 1]
                    playground_cmd(
                        url=url_arg,
                        profile=prof_arg,
                        headless="--headless" in args,
                    )
                return True

            if cmd == "/runs":
                if not args:
                    list_runs_cmd(
                        ctx=None,
                        success=None,
                        since=None,
                        recipe=None,
                        search=None,
                        limit=20,
                    )
                elif args[0].lower() == "show" and len(args) >= 2:
                    show_run_cmd(run_id=args[1])
                else:
                    self.console.print("[yellow]Usage:[/yellow] /runs | /runs show <run_id>")
                return True

            if cmd == "/recipes":
                list_recipes_cmd()
                return True

            if cmd == "/form":
                if not args:
                    self.console.print(
                        '[yellow]Usage:[/yellow] /form "<topic>" [--questions 5] [--type mcq] [--quiz] [--email] [--yes] [--copy]'
                    )
                    return True
                f_pos: list[str] = []
                f_questions = 5
                f_type = "mcq"
                f_quiz = False
                f_email = False
                f_yes = False
                f_copy = False
                f_headless: Optional[bool] = None
                f_profile: Optional[str] = None
                f_no_dashboard = False
                f_yolo = False
                f_idx = 0
                while f_idx < len(args):
                    tok = args[f_idx]
                    if tok in ("--questions", "-n") and f_idx + 1 < len(args):
                        try:
                            f_questions = int(args[f_idx + 1])
                        except ValueError:
                            pass
                        f_idx += 1
                    elif tok in ("--type", "-t") and f_idx + 1 < len(args):
                        f_type = args[f_idx + 1]
                        f_idx += 1
                    elif tok == "--quiz":
                        f_quiz = True
                    elif tok == "--email":
                        f_email = True
                    elif tok in ("--yes", "-y"):
                        f_yes = True
                    elif tok == "--copy":
                        f_copy = True
                    elif tok == "--headless":
                        f_headless = True
                    elif tok == "--show":
                        f_headless = False
                    elif tok == "--no-dashboard":
                        f_no_dashboard = True
                    elif tok == "--yolo":
                        f_yolo = True
                    elif tok == "--profile" and f_idx + 1 < len(args):
                        f_profile = args[f_idx + 1]
                        f_idx += 1
                    else:
                        f_pos.append(tok)
                    f_idx += 1
                if not f_pos:
                    self.console.print('[yellow]Usage:[/yellow] /form "<topic>" ...')
                    return True
                if f_pos[0].lower() == "build" and len(f_pos) >= 2:
                    f_pos = f_pos[1:]
                form_cmd(
                    topic=" ".join(f_pos),
                    questions=f_questions,
                    qtype=f_type,
                    quiz=f_quiz,
                    email=f_email,
                    yes=f_yes,
                    copy=f_copy,
                    headless=f_headless,
                    profile=f_profile,
                    no_dashboard=f_no_dashboard,
                    yolo=f_yolo,
                )
                return True

            if cmd == "/letter":
                from spark_cli.main import doc_letter_cmd

                rest = tokens[1:]
                l_local = "--local" in rest
                l_yes = "--yes" in rest or "-y" in rest
                l_yolo = "--yolo" in rest
                l_copy = "--copy" in rest
                l_open = "--open" in rest
                l_no_dash = "--no-dashboard" in rest
                l_headless: Optional[bool] = None
                l_fmt = "both"
                l_length = "normal"
                l_tone = "formal"
                l_dl: Optional[str] = None
                req_parts: list[str] = []
                i = 0
                while i < len(rest):
                    tok = rest[i]
                    if tok in ("--local", "--yes", "-y", "--yolo", "--copy", "--open", "--no-dashboard"):
                        i += 1
                    elif tok == "--show":
                        l_headless = False
                        i += 1
                    elif tok == "--headless":
                        l_headless = True
                        i += 1
                    elif tok == "--format" and i + 1 < len(rest):
                        l_fmt = rest[i + 1]
                        i += 2
                    elif tok == "--length" and i + 1 < len(rest):
                        l_length = rest[i + 1]
                        i += 2
                    elif tok == "--tone" and i + 1 < len(rest):
                        l_tone = rest[i + 1]
                        i += 2
                    elif tok == "--download-dir" and i + 1 < len(rest):
                        l_dl = rest[i + 1]
                        i += 2
                    else:
                        req_parts.append(tok)
                        i += 1
                req_str = " ".join(req_parts).strip()
                if not req_str:
                    self.console.print('[yellow]Usage:[/yellow] /letter "<request>" [--local] [--format both|docx|pdf] [--yes]')
                    return True
                doc_letter_cmd(
                    request=req_str,
                    length=l_length,
                    tone=l_tone,
                    language="English",
                    fmt=l_fmt,
                    local=l_local,
                    download_dir=l_dl,
                    url="https://docs.new",
                    copy=l_copy,
                    open_folder=l_open,
                    headless=l_headless,
                    profile=None,
                    no_dashboard=l_no_dash,
                    yes=l_yes,
                    yolo=l_yolo,
                    test_live=False,
                )
                return True

            if cmd == "/outputs":
                list_outputs_cmd()
                return True

            if cmd == "/files":
                from spark_cli.main import (
                    files_find_cmd,
                    files_info_cmd,
                    files_ls_cmd,
                    files_restore_cmd,
                    files_trash_cmd,
                    files_trash_list_cmd,
                )

                sub = tokens[1].lower() if len(tokens) > 1 else "ls"
                rest = tokens[2:] if len(tokens) > 2 else []
                if sub == "ls":
                    files_ls_cmd(path=rest[0] if rest else ".", all_files="--all" in rest or "-a" in rest)
                elif sub == "info" and rest:
                    files_info_cmd(path=rest[0])
                elif sub == "find" and rest:
                    target_p = rest[0]
                    ext_v = None
                    min_v = None
                    glob_v = "*"
                    i = 1
                    while i < len(rest):
                        if rest[i] == "--ext" and i + 1 < len(rest):
                            ext_v = rest[i + 1]
                            i += 2
                        elif rest[i] == "--min-size" and i + 1 < len(rest):
                            min_v = rest[i + 1]
                            i += 2
                        elif rest[i] == "--glob" and i + 1 < len(rest):
                            glob_v = rest[i + 1]
                            i += 2
                        else:
                            i += 1
                    files_find_cmd(
                        path=target_p,
                        ext=ext_v,
                        min_size=min_v,
                        max_size=None,
                        name=None,
                        glob_pat=glob_v,
                        no_recursive=False,
                    )
                elif sub == "trash" and rest:
                    yes_v = "--yes" in rest or "-y" in rest
                    p_list = [r for r in rest if r not in ("--yes", "-y")]
                    files_trash_cmd(paths=p_list, yes=yes_v)
                elif sub == "trash-list":
                    files_trash_list_cmd()
                elif sub == "restore" and rest:
                    files_restore_cmd(trash_id=rest[0])
                else:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /files ls <path> | find <path> [--ext ...] [--min-size ...] | info <path> | trash <path> | restore <id> | trash-list"
                    )
                return True

            if cmd == "/workspace":
                from spark_cli.workspace.manager import (
                    apply_workspace_sort,
                    get_workspace_status,
                    init_workspace,
                    render_workspace_status,
                    undo_last_sort,
                )

                sub = tokens[1].lower() if len(tokens) > 1 else "status"
                rest = tokens[2:] if len(tokens) > 2 else []
                confirm_reader = self._get_confirm_input_fn()
                if sub == "init":
                    w_path: Optional[str] = None
                    w_yes = "--yes" in rest or "-y" in rest
                    i = 0
                    while i < len(rest):
                        if rest[i] in ("--path", "-p") and i + 1 < len(rest):
                            w_path = rest[i + 1]
                            i += 2
                        elif rest[i] not in ("--yes", "-y") and w_path is None:
                            w_path = rest[i]
                            i += 1
                        else:
                            i += 1
                    init_workspace(
                        path=w_path,
                        yes=w_yes,
                        console=self.console,
                        input_fn=confirm_reader,
                    )
                    _GLOBAL_FILE_CACHE.schedule_refresh()
                elif sub == "sort":
                    w_yes = "--yes" in rest or "-y" in rest
                    apply_workspace_sort(
                        yes=w_yes,
                        console=self.console,
                        input_fn=confirm_reader,
                    )
                    _GLOBAL_FILE_CACHE.schedule_refresh()
                elif sub == "undo":
                    undo_last_sort(console=self.console)
                    _GLOBAL_FILE_CACHE.schedule_refresh()
                elif sub == "status":
                    render_workspace_status(get_workspace_status(), console=self.console)
                else:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /workspace init [--path P] [--yes] | sort [--yes] | undo | status"
                    )
                return True

            if cmd == "/index":
                from spark_cli.main import (
                    index_build_cmd,
                    index_clear_cmd,
                    index_exclude_add_cmd,
                    index_exclude_list_cmd,
                    index_status_cmd,
                )

                sub = tokens[1].lower() if len(tokens) > 1 else "status"
                rest = tokens[2:] if len(tokens) > 2 else []
                if sub == "status":
                    index_status_cmd()
                elif sub == "build":
                    p_list: list[str] = []
                    i = 0
                    no_prog = "--no-progress" in rest
                    while i < len(rest):
                        if rest[i] in ("--path", "-p") and i + 1 < len(rest):
                            p_list.append(rest[i + 1])
                            i += 2
                        elif rest[i] == "--no-progress":
                            i += 1
                        else:
                            p_list.append(rest[i])
                            i += 1
                    index_build_cmd(paths=p_list or None, no_progress=no_prog)
                elif sub == "clear":
                    index_clear_cmd(yes="--yes" in rest or "-y" in rest)
                elif sub == "exclude":
                    esub = rest[0].lower() if rest else "list"
                    if esub == "add" and len(rest) >= 2:
                        index_exclude_add_cmd(pattern=rest[1])
                    elif esub == "list":
                        index_exclude_list_cmd()
                    else:
                        self.console.print(
                            "[yellow]Usage:[/yellow] /index exclude add <pattern> | /index exclude list"
                        )
                else:
                    self.console.print(
                        "[yellow]Usage:[/yellow] /index build [--path P] | status | clear [--yes] | exclude add <pattern> | exclude list"
                    )
                return True

            if cmd == "/where":
                from spark_cli.main import where_cmd

                if not args:
                    self.console.print('[yellow]Usage:[/yellow] /where "<description>" [--ext pdf]')
                    return True
                w_pos: list[str] = []
                w_ext: Optional[str] = None
                w_kind: Optional[str] = None
                w_folder: Optional[str] = None
                wi = 0
                while wi < len(args):
                    if args[wi] == "--ext" and wi + 1 < len(args):
                        w_ext = args[wi + 1]
                        wi += 2
                    elif args[wi] == "--kind" and wi + 1 < len(args):
                        w_kind = args[wi + 1]
                        wi += 2
                    elif args[wi] == "--folder" and wi + 1 < len(args):
                        w_folder = args[wi + 1]
                        wi += 2
                    else:
                        w_pos.append(args[wi])
                        wi += 1
                where_cmd(description=" ".join(w_pos), ext=w_ext, kind=w_kind, folder=w_folder, limit=15)
                return True

            if cmd == "/ask-files":
                from spark_cli.main import ask_files_cmd

                if not args:
                    self.console.print('[yellow]Usage:[/yellow] /ask-files "<question>"')
                else:
                    ask_files_cmd(question=" ".join(args), limit=10)
                return True

            if cmd == "/recent":
                from spark_cli.main import recent_cmd

                r_days = 7
                r_ext: Optional[str] = None
                r_kind: Optional[str] = None
                r_folder: Optional[str] = None
                ri = 0
                while ri < len(args):
                    if args[ri] in ("--days", "-d") and ri + 1 < len(args):
                        try:
                            r_days = int(args[ri + 1])
                        except ValueError:
                            pass
                        ri += 2
                    elif args[ri] == "--ext" and ri + 1 < len(args):
                        r_ext = args[ri + 1]
                        ri += 2
                    elif args[ri] == "--kind" and ri + 1 < len(args):
                        r_kind = args[ri + 1]
                        ri += 2
                    elif args[ri] == "--folder" and ri + 1 < len(args):
                        r_folder = args[ri + 1]
                        ri += 2
                    else:
                        ri += 1
                recent_cmd(days=r_days, ext=r_ext, kind=r_kind, folder=r_folder, limit=30)
                return True

            if cmd == "/duplicates":
                from spark_cli.main import duplicates_cmd

                duplicates_cmd(path=args[0] if args else None)
                return True

            if cmd == "/folder-summary":
                from spark_cli.main import folder_summary_cmd

                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /folder-summary <path>")
                else:
                    folder_summary_cmd(path=args[0])
                return True

            if cmd == "/pdf-analyze":
                from spark_cli.main import pdf_analyze_cmd

                if not args:
                    self.console.print("[yellow]Usage:[/yellow] /pdf-analyze <file.pdf>")
                else:
                    pdf_analyze_cmd(file=args[0].lstrip("@"))
                return True

            if cmd == "/paper":
                from spark_cli.main import paper_cmd

                p_ref: Optional[str] = None
                p_resume: Optional[str] = None
                p_out: Optional[str] = None
                p_docs: Optional[bool] = None
                p_show = False
                p_headless = False
                p_yes = False
                pi = 0
                while pi < len(args):
                    tok = args[pi]
                    if tok in ("--ref", "-r") and pi + 1 < len(args):
                        p_ref = args[pi + 1].lstrip("@")
                        pi += 2
                    elif tok == "--resume" and pi + 1 < len(args):
                        p_resume = args[pi + 1]
                        pi += 2
                    elif tok in ("--out", "-o") and pi + 1 < len(args):
                        p_out = args[pi + 1].lstrip("@")
                        pi += 2
                    elif tok == "--docs":
                        p_docs = True
                        pi += 1
                    elif tok == "--no-docs":
                        p_docs = False
                        pi += 1
                    elif tok == "--show":
                        p_show = True
                        pi += 1
                    elif tok == "--headless":
                        p_headless = True
                        pi += 1
                    elif tok in ("--yes", "-y"):
                        p_yes = True
                        pi += 1
                    elif not tok.startswith("-") and p_ref is None:
                        p_ref = tok.lstrip("@")
                        pi += 1
                    else:
                        pi += 1
                paper_cmd(
                    ref_arg=None,
                    ref=p_ref,
                    resume=p_resume,
                    docs=p_docs,
                    out=p_out,
                    show=p_show,
                    headless=p_headless,
                    yes=p_yes,
                )
                return True

            if cmd == "/fill-pdf":
                from spark_cli.main import fill_pdf_cmd

                p_ref: Optional[str] = None
                p_content: Optional[str] = None
                p_text: Optional[str] = None
                p_out: Optional[str] = None
                p_mode = "auto"
                p_flatten = False
                p_preview = False
                p_yes = False
                p_blank: Optional[bool] = None
                p_gdocs = False
                pi = 0
                while pi < len(args):
                    tok = args[pi]
                    if tok in ("--ref", "-r") and pi + 1 < len(args):
                        p_ref = args[pi + 1].lstrip("@")
                        pi += 2
                    elif tok in ("--content", "-c") and pi + 1 < len(args):
                        p_content = args[pi + 1].lstrip("@")
                        pi += 2
                    elif tok == "--text" and pi + 1 < len(args):
                        p_text = args[pi + 1]
                        pi += 2
                    elif tok in ("--out", "-o") and pi + 1 < len(args):
                        p_out = args[pi + 1].lstrip("@")
                        pi += 2
                    elif tok == "--mode" and pi + 1 < len(args):
                        p_mode = args[pi + 1]
                        pi += 2
                    elif tok == "--flatten":
                        p_flatten = True
                        pi += 1
                    elif tok == "--preview":
                        p_preview = True
                        pi += 1
                    elif tok == "--blank-images":
                        p_blank = True
                        pi += 1
                    elif tok == "--keep-images":
                        p_blank = False
                        pi += 1
                    elif tok == "--to-google-docs":
                        p_gdocs = True
                        pi += 1
                    elif tok in ("--yes", "-y"):
                        p_yes = True
                        pi += 1
                    elif not tok.startswith("-") and p_ref is None:
                        p_ref = tok.lstrip("@")
                        pi += 1
                    else:
                        pi += 1
                if not p_ref:
                    self.console.print('[yellow]Usage:[/yellow] /fill-pdf --ref <sample.pdf> [--content <file> | --text "..."] [--out file] [--flatten] [--preview] [--blank-images|--keep-images] [--to-google-docs] [--yes]')
                else:
                    fill_pdf_cmd(
                        ref=p_ref,
                        content=p_content,
                        text=p_text,
                        out=p_out,
                        mode=p_mode,
                        flatten=p_flatten,
                        preview=p_preview,
                        blank_images=p_blank,
                        to_google_docs=p_gdocs,
                        yes=p_yes,
                    )
                return True

            if cmd in ("/schedule", "/update", "/office", "/version"):
                from spark_cli.main import app as _cli_app

                _cli_app([cmd.lstrip("/"), *args], standalone_mode=False)
                return True

            if cmd in ("/word", "/excel", "/pptx", "/pdf"):
                from spark_cli.main import app as _cli_app

                _cli_app(["office", cmd.lstrip("/"), *args], standalone_mode=False)
                return True

            self.console.print(
                f"[yellow]Unknown command '{tokens[0]}'.[/yellow] Type [cyan]/help[/cyan] for commands."
            )
            return True

        except (typer.Exit, SystemExit):
            # Existing CLI commands exit with typer.Exit on errors; keep interactive session alive.
            return True
        except KeyboardInterrupt:
            self.console.print("[yellow]Cancelled.[/yellow]")
            return True
        except Exception as exc:
            from spark_cli.safety.paths import OutsideAllowedRootsError, is_interactive_allowlist_prompt_active

            if isinstance(exc, OutsideAllowedRootsError) and is_interactive_allowlist_prompt_active():
                raise
            if type(exc).__name__ == "Abort":
                self.console.print("[yellow]Cancelled.[/yellow]")
                return True
            render_friendly_error(
                self.console,
                exc,
                verbose="--verbose" in args,
                context=cmd,
                config=self._explicit_config,
            )
            return True

    def _ensure_bg_runner(self) -> Any:
        if self._bg_runner is None:
            from spark_cli.config import load_config
            from spark_cli.jobs.ui import BackgroundJobRunner

            cfg_now = self._explicit_config or load_config()
            self._bg_runner = BackgroundJobRunner(config=cfg_now, console=self.console)
        return self._bg_runner

    def _queue_bg_task(self, raw_text: str) -> None:
        from spark_cli.jobs.ui import count_jobs_by_activity, parse_bg_command_string

        task, recipe, inputs, url = parse_bg_command_string(raw_text)
        if not task:
            self.console.print("[yellow]Usage:[/yellow] /bg <task> or <task> &")
            return
        runner = self._ensure_bg_runner()
        try:
            job = runner.submit(task, recipe=recipe, inputs=inputs, url=url, allow_exclusive=False)
        except PermissionError as exc:
            self.console.print(f"[bold red]✘ {exc}[/bold red]")
            return
        r_cnt, w_cnt = count_jobs_by_activity(runner.list_jobs())
        self._toolbar_cache.set_job_counts(r_cnt, w_cnt)
        self.console.print(f"[bold green]✔ Queued background job:[/bold green] [cyan]{job.id}[/cyan] — {job.task}")

    def handle_task_input(self, line: str) -> bool:
        """Treat non-slash input as a browser task or URL + task (supports trailing ` &` for background)."""
        from spark_cli.main import _run_async, run_task
        from spark_cli.recipes.registry import parse_google_form_command_flags, strip_leading_spark_command

        if self._warmup_started and not self._warmup_done_event.is_set():
            self.console.print("[dim]⏳ Waiting for local model warm-up to finish...[/dim]")
            self._warmup_done_event.wait(timeout=45.0)

        raw_stripped = strip_leading_spark_command(line.strip())
        if not raw_stripped:
            return True
        if raw_stripped.endswith(" &") or raw_stripped == "&":
            bg_body = raw_stripped[:-2].strip() if raw_stripped.endswith(" &") else ""
            if bg_body:
                self._queue_bg_task(bg_body)
                return True

        tokens = _split_tokens(raw_stripped)
        if not tokens:
            return True

        # Dispatch known Spark CLI subcommands typed without a leading `/` inside the interactive session
        head_tok = tokens[0].lower()
        rest_low = tokens[1].lower() if len(tokens) > 1 else ""
        is_office_sub = (
            (head_tok == "word" and rest_low in ("replace", "fill", "merge", "--help"))
            or (head_tok == "excel" and rest_low in ("from-csv", "summarize", "clean", "--help"))
            or (head_tok == "pptx" and rest_low in ("build", "--help"))
            or (head_tok == "pdf" and rest_low in ("merge", "split", "extract", "rotate", "watermark", "to-text", "--help"))
        )
        is_explicit_cli_subcmd = (
            head_tok in ("workspace", "schedule", "update", "version", "fill-pdf", "pdf-analyze", "selftest", "office")
            or (head_tok == "paper" and (len(tokens) == 1 or tokens[1].startswith("--")))
            or (head_tok == "duplicates" and (len(tokens) == 1 or tokens[1].startswith(("-", "/", "~", "."))))
            or is_office_sub
            or (head_tok == "cleanup" and rest_low in ("list", "--help"))
        )
        if is_explicit_cli_subcmd:
            if head_tok in ("workspace", "fill-pdf", "pdf-analyze", "paper", "duplicates", "schedule", "update", "version", "office"):
                slash_equiv = "/" + raw_stripped
                return self.handle_slash_command(slash_equiv)
            cli_argv = ["office", *tokens] if is_office_sub else tokens
            try:
                from click.exceptions import Exit as _ClickExit
                from spark_cli.main import app as _cli_app

                _cli_app(cli_argv, standalone_mode=False)
            except (typer.Exit, SystemExit, _ClickExit):
                pass
            except KeyboardInterrupt:
                self.console.print("[yellow]Cancelled.[/yellow]")
            except Exception as exc:
                render_friendly_error(
                    self.console,
                    exc,
                    verbose="--verbose" in tokens,
                    context=head_tok,
                    config=self._explicit_config,
                )
            return True

        # Preserve explicit `form build "<topic>" --questions 5 --yes` / `form "<topic>"` flags cleanly
        form_parsed = parse_google_form_command_flags(raw_stripped)
        if form_parsed is not None:
            from spark_cli.config import load_config
            from spark_cli.providers.factory import get_provider
            from spark_cli.recipes.forms.google_form import GoogleFormRecipe
            from spark_cli.recipes.runner import try_route_and_run_recipe

            f_headless: Optional[bool] = None
            f_profile: Optional[str] = None
            f_no_dashboard = False
            f_yolo = False
            f_yes = bool(form_parsed.get("yes", False))
            for i, tok in enumerate(tokens):
                if tok == "--headless":
                    f_headless = True
                elif tok == "--show":
                    f_headless = False
                elif tok == "--no-dashboard":
                    f_no_dashboard = True
                elif tok == "--yolo":
                    f_yolo = True
                elif tok in ("--yes", "-y"):
                    f_yes = True
                elif tok == "--profile" and i + 1 < len(tokens):
                    f_profile = tokens[i + 1]

            cfg_now = self._explicit_config or load_config()
            prov = get_provider(cfg_now)
            self._animator.set_state("running", reset_timer=True)
            self._animator.start()
            try:
                res = _run_async(
                    try_route_and_run_recipe(
                        task=raw_stripped,
                        url=None,
                        provider=prov,
                        config=cfg_now,
                        console=self.console,
                        headless=f_headless,
                        yolo=f_yolo,
                        yes=f_yes,
                        profile=f_profile,
                        no_dashboard=f_no_dashboard,
                        input_fn=self._get_confirm_input_fn(),
                    )
                )
                self._animator.set_state("done" if (res and res.success) else "error")
            except (typer.Exit, SystemExit):
                self._animator.set_state("done")
            except KeyboardInterrupt:
                self._animator.set_state("idle")
            finally:
                self._animator.stop()
            return True

        positional: list[str] = []
        headless: Optional[bool] = None
        provider: Optional[str] = None
        model: Optional[str] = None
        max_steps: Optional[int] = None
        yolo = False
        profile: Optional[str] = None
        out: Optional[str] = None
        verbose = False
        dry_run = False
        no_fastpath = False
        no_dashboard = False
        no_recipe = False
        yes = False

        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--headless":
                headless = True
            elif tok == "--show":
                headless = False
            elif tok == "--yolo":
                yolo = True
            elif tok == "--verbose":
                verbose = True
            elif tok == "--dry-run":
                dry_run = True
            elif tok == "--no-fastpath":
                no_fastpath = True
            elif tok == "--no-dashboard":
                no_dashboard = True
            elif tok == "--no-recipe":
                no_recipe = True
            elif tok in ("--yes", "-y"):
                yes = True
            elif tok == "--provider" and idx + 1 < len(tokens):
                provider = tokens[idx + 1]
                idx += 1
            elif tok == "--model" and idx + 1 < len(tokens):
                model = tokens[idx + 1]
                idx += 1
            elif tok == "--max-steps" and idx + 1 < len(tokens):
                try:
                    max_steps = int(tokens[idx + 1])
                except ValueError:
                    pass
                idx += 1
            elif tok == "--profile" and idx + 1 < len(tokens):
                profile = tokens[idx + 1]
                idx += 1
            elif tok == "--out" and idx + 1 < len(tokens):
                out = tokens[idx + 1]
                idx += 1
            else:
                positional.append(tok)
            idx += 1

        if not positional:
            return True

        self._animator.set_state("running", reset_timer=True)
        self._animator.start()
        try:
            run_task(
                target_or_task=positional[0],
                extra_args=positional[1:] if len(positional) > 1 else None,
                headless=headless,
                provider=provider,
                model=model,
                max_steps=max_steps,
                yolo=yolo,
                profile=profile,
                out=out,
                verbose=verbose,
                dry_run=dry_run,
                no_fastpath=no_fastpath,
                no_dashboard=no_dashboard,
                no_recipe=no_recipe,
                yes=yes,
            )
            self._animator.set_state("done")
        except (typer.Exit, SystemExit):
            self._animator.set_state("done")
        except KeyboardInterrupt:
            self._animator.set_state("idle")
        except Exception as exc:
            from spark_cli.safety.paths import OutsideAllowedRootsError, is_interactive_allowlist_prompt_active

            if isinstance(exc, OutsideAllowedRootsError) and is_interactive_allowlist_prompt_active():
                self._animator.set_state("waiting")
                raise
            self._animator.set_state("error")
            render_friendly_error(
                self.console,
                exc,
                verbose=verbose,
                context="Task",
                config=self._explicit_config,
            )
        finally:
            self._animator.stop()

        return True

    def handle_line(self, line: str) -> bool:
        """Process one line of user input.

        Returns:
            True to continue session, False to exit.
        """
        from spark_cli.safety.paths import (
            OutsideAllowedRootsError,
            interactive_allowlist_prompt_scope,
        )

        stripped = line.strip()
        if not stripped:
            return True

        confirm_reader = self._get_confirm_input_fn()
        with interactive_allowlist_prompt_scope(True):
            if not stripped.startswith("/"):
                stripped_no_spark = line.strip()
                if stripped_no_spark.lower().startswith("spark "):
                    stripped_no_spark = stripped_no_spark[6:].strip()
                expanded, ok = resolve_at_file_mentions(
                    stripped_no_spark, self.console, input_fn=confirm_reader
                )
                if not ok:
                    return True
            else:
                expanded = stripped

            for _attempt in range(4):
                try:
                    if stripped.startswith("/"):
                        return self.handle_slash_command(expanded)
                    return self.handle_task_input(expanded)
                except OutsideAllowedRootsError as err:
                    if not prompt_and_add_allowed_root(
                        err, console=self.console, input_fn=confirm_reader
                    ):
                        self.console.print(f"[bold red]✘ Access denied:[/bold red] {err}")
                        return True
        return True

    def create_prompt_session(self) -> "PromptSession[str]":
        """Build a configured multiline prompt_toolkit PromptSession with rounded blue box and toolbar."""
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, ThreadedCompleter
        from prompt_toolkit.filters import has_completions
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
        from prompt_toolkit.layout.containers import (
            ConditionalContainer,
            FloatContainer,
            HSplit,
            Window,
        )
        from prompt_toolkit.output import ColorDepth
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets import Frame
        from prompt_toolkit.widgets.base import Border

        class _PTCompleterAdapter(Completer):
            def __init__(self, inner: SparkCompleter) -> None:
                self._inner = inner

            def get_completions(self, document: Any, complete_event: Any) -> Iterable[Any]:
                return self._inner.get_completions(document, complete_event)

        kb = KeyBindings()

        @kb.add("c-c")
        def _clear_line(event: KeyPressEvent) -> None:
            """Clear the current input buffer on Ctrl+C without exiting."""
            event.current_buffer.reset()

        @kb.add("enter")
        def _submit_or_complete(event: KeyPressEvent) -> None:
            """Apply highlighted completion if active, otherwise submit multiline buffer."""
            buf = event.current_buffer
            if buf.complete_state and buf.complete_state.current_completion:
                buf.apply_completion(buf.complete_state.current_completion)
                return
            buf.validate_and_handle()

        @kb.add("escape", "enter")
        def _insert_newline_alt(event: KeyPressEvent) -> None:
            """Insert newline on Alt+Enter."""
            event.current_buffer.insert_text("\n")

        try:
            @kb.add("s-enter")
            def _insert_newline_shift(event: KeyPressEvent) -> None:
                """Insert newline on Shift+Enter where terminal supports CSI-u."""
                event.current_buffer.insert_text("\n")
        except Exception:
            pass

        no_color = is_no_color()
        cfg_now = self._explicit_config or load_config_fast()
        pal = get_theme_palette(config=cfg_now)
        style = (
            Style.from_dict({})
            if no_color
            else Style.from_dict(
                {
                    "frame.border": pal.blue,
                    "prompt": f"bold {pal.cyan}",
                    "placeholder": f"{pal.dim_gray} italic",
                    "completion-menu": f"bg:{pal.menu_bg}",
                    "completion-menu.completion": f"bg:{pal.menu_bg} {pal.menu_fg} bold",
                    "completion-menu.completion.current": f"bg:{pal.blue} #FFFFFF bold",
                    "completion-menu.meta.completion": f"bg:{pal.menu_bg} {pal.dim_gray}",
                    "completion-menu.meta.completion.current": f"bg:{pal.blue} #FFFFFF",
                    "scrollbar.background": f"bg:{pal.menu_bg}",
                    "scrollbar.button": f"bg:{pal.blue}",
                    "bottom-toolbar": f"bg:{pal.toolbar_bg} {pal.toolbar_fg}",
                    "toolbar.left": f"bold {pal.cyan}",
                    "toolbar.mid": pal.toolbar_fg,
                    "toolbar.right": pal.dim_gray,
                    "toolbar.sep": pal.dim_gray,
                }
            )
        )

        if no_color:
            color_depth = ColorDepth.DEPTH_1_BIT
        elif is_truecolor():
            color_depth = ColorDepth.DEPTH_24_BIT
        else:
            color_depth = ColorDepth.DEPTH_8_BIT

        prompt_message = FormattedText([("class:prompt", " ❯ ")])
        placeholder = FormattedText(
            [("class:placeholder", "Type your task, a URL, or @path/to/file")]
        )

        self._toolbar_cache.start()

        pt_session: PromptSession[str] = PromptSession(
            message=prompt_message,
            placeholder=placeholder,
            multiline=True,
            history=FileHistory(str(self.history_path)),
            completer=ThreadedCompleter(_PTCompleterAdapter(SparkCompleter())),
            complete_while_typing=True,
            reserve_space_for_menu=0,
            key_bindings=kb,
            bottom_toolbar=self.render_bottom_toolbar,
            refresh_interval=2.0,
            style=style,
            color_depth=color_depth,
        )

        # Wrap the input container inside a rounded ╭─╮ │ ╰─╯ frame,
        # reserving menu space *below* the bottom border when completions appear.
        root_children = getattr(pt_session.layout.container, "children", [])
        if root_children:
            first = root_children[0]
            fc = getattr(first, "alternative_content", None)
            if isinstance(fc, FloatContainer):
                framed = Frame(fc.content).__pt_container__()
                fc.content = HSplit(
                    [
                        framed,
                        ConditionalContainer(Window(height=6), filter=has_completions),
                    ]
                )

                corner_map = {
                    Border.TOP_LEFT: "╭",
                    Border.TOP_RIGHT: "╮",
                    Border.BOTTOM_LEFT: "╰",
                    Border.BOTTOM_RIGHT: "╯",
                }
                for win in pt_session.layout.find_all_windows():
                    ch = getattr(win, "char", None)
                    if ch in corner_map:
                        win.char = corner_map[ch]

        return pt_session

    def run(
        self,
        prompt_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        """Run the interactive prompt loop until /exit or Ctrl+D (EOFError).

        Args:
            prompt_fn: Optional callable returning the next input line (used for testing).
        """
        if prompt_fn is None:
            refresh_slash_cache_async()
            _GLOBAL_FILE_CACHE.schedule_refresh()
            self.start_model_warmup()
            try:
                from spark_cli.workspace.manager import (
                    apply_workspace_sort,
                    get_workspace_status,
                    is_workspace_initialized,
                )

                if is_workspace_initialized(self._explicit_config):
                    ws_st = get_workspace_status(cfg=self._explicit_config)
                    if ws_st.inbox_count > 0 and sys.stdin.isatty():
                        self.console.print(
                            f"[yellow]Inbox has {ws_st.inbox_count} unsorted file(s) in {ws_st.root / 'inbox'}.[/yellow]"
                        )
                        apply_workspace_sort(
                            workspace_root=ws_st.root,
                            yes=False,
                            console=self.console,
                            input_fn=self._get_confirm_input_fn(),
                        )
            except Exception:
                pass
            if sys.stdin.isatty():
                pt_session = self.create_prompt_session()
                prompt_fn = pt_session.prompt
            else:
                def _stdin_prompt() -> str:
                    self.console.print("> ", end="")
                    raw = sys.stdin.readline()
                    if raw == "":
                        raise EOFError
                    return raw.rstrip("\r\n")

                prompt_fn = _stdin_prompt

        try:
            while True:
                try:
                    line = prompt_fn()
                except KeyboardInterrupt:
                    # Ctrl+C clears current line; only stops background jobs if user explicitly confirms
                    if self._bg_runner is not None:
                        from spark_cli.jobs.safety import confirm_ctrl_c_stop_all

                        if confirm_ctrl_c_stop_all(self._bg_runner.manager, console=self.console):
                            stopped = self._bg_runner.stop_all()
                            self.console.print(f"[yellow]⏹ Stopped {stopped} background job(s).[/yellow]")
                    self.console.print("")
                    continue
                except EOFError:
                    self.console.print("[cyan]Goodbye! ⚡[/cyan]")
                    break

                should_continue = self.handle_line(line)
                if not should_continue:
                    break
        finally:
            if self._bg_runner is not None:
                try:
                    self._bg_runner.shutdown()
                except Exception:
                    pass
            self._animator.stop()
            self._toolbar_cache.stop()


def run_interactive_session(console: Optional[Console] = None) -> None:
    """Start Spark's interactive prompt session."""
    session = InteractiveSession(console=console)
    session.run()
