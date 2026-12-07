"""Interactive prompt session for Spark CLI.

Powered by prompt_toolkit with slash-command autocomplete dropdown,
persistent history at ~/.spark/history.txt, Ctrl+C line clearing,
Ctrl+D / /exit termination, and reuse of existing CLI command handlers.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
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
from rich import box
from rich.console import Console
from rich.style import Style as RichStyle
from rich.table import Table
import typer

from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home
from spark_cli.rag.store import DEFAULT_COLLECTIONS
from spark_cli.ui.theme import (
    CYAN,
    DIM_GRAY,
    PURPLE,
    YELLOW,
    create_console,
    is_no_color,
    is_truecolor,
)

SLASH_COMMANDS: dict[str, str] = {
    "/help": "Show available slash commands",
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
    "/recipes": "List built-in and user recipes",
    "/form": "Create a Google Form from a topic (/form <topic> --questions N)",
    "/letter": "Write a formal letter (/letter <request> [--local] [--format both|docx|pdf] [--yes])",
    "/files": "Inspect and manage allowlisted files (ls | find | info | trash | restore | trash-list)",
    "/index": "Manage local SQLite FTS5 file index (build | status | clear | exclude)",
    "/where": "Locate files in local index (/where <description>)",
    "/ask-files": "Ask a question about indexed local files (/ask-files <question>)",
    "/recent": "Show recently modified indexed files (/recent [--days 7] [--ext pdf])",
    "/duplicates": "Find duplicate indexed files by SHA-256 (/duplicates [path])",
    "/folder-summary": "Summarize folder counts, newest files & size (/folder-summary <path>)",
    "/outputs": "List saved outputs in ~/.spark/outputs",
    "/clear": "Clear the terminal screen",
    "/exit": "Exit Spark interactive session",
}

SUBCOMMANDS: dict[str, dict[str, str]] = {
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
}


class SlashCommandCompleter(Completer):
    """Autocomplete slash commands and their subcommands with descriptions."""

    def get_completions(
        self, document: Document, complete_event: object
    ) -> Iterable[Completion]:
        """Yield completions when the input begins with '/'."""
        text = document.text_before_cursor
        stripped = text.lstrip()
        if not stripped.startswith("/"):
            return

        parts = stripped.split(" ")
        word = document.get_word_before_cursor(WORD=True)

        # Completing top-level slash command (no space yet)
        if len(parts) == 1:
            prefix = parts[0].lower()
            for cmd, desc in SLASH_COMMANDS.items():
                if cmd.startswith(prefix):
                    yield Completion(
                        cmd,
                        start_position=-len(parts[0]),
                        display_meta=desc,
                    )
            return

        cmd = parts[0].lower()

        # Completing third token for /config set <key> or /rag clear <collection>
        if len(parts) == 3:
            sub = parts[1].lower()
            cur = parts[2].lower()
            if cmd == "/config" and sub == "set":
                for key in sorted(SparkConfig.model_fields.keys()):
                    if key.startswith(cur):
                        yield Completion(
                            key,
                            start_position=-len(parts[2]),
                            display_meta="config key",
                        )
            elif cmd == "/rag" and sub == "clear":
                for col in (*DEFAULT_COLLECTIONS, "all"):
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

    def __init__(self, console: Optional[Console] = None) -> None:
        """Initialize session helpers and ensure Spark home exists."""
        ensure_spark_home()
        self.console = console or _get_console()
        self.history_path: Path = get_spark_home() / "history.txt"

    def print_help(self) -> None:
        """Display available slash commands and task examples."""
        table = Table(
            title=f"[bold {YELLOW}]⚡ Spark Interactive Commands[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
            title_justify="left",
        )
        table.add_column("Command", style=f"bold {CYAN}", min_width=24)
        table.add_column("Description")

        for cmd, desc in SLASH_COMMANDS.items():
            table.add_row(cmd, desc)

        self.console.print(table)
        self.console.print(
            "Tip: Enter any task or URL directly (e.g. "
            'https://forms.google.com "make a quiz form") to run a browser task.',
            style=RichStyle(color=DIM_GRAY),
        )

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
            self.print_help()
            return True

        try:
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
                    list_runs_cmd(ctx=None)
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
                    files_find_cmd(path=target_p, ext=ext_v, min_size=min_v, glob_pat=glob_v)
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

            self.console.print(
                f"[yellow]Unknown command '{tokens[0]}'.[/yellow] Type [cyan]/help[/cyan] for commands."
            )
            return True

        except (typer.Exit, SystemExit):
            # Existing CLI commands exit with typer.Exit on errors; keep interactive session alive.
            return True

    def handle_task_input(self, line: str) -> bool:
        """Treat non-slash input as a browser task or URL + task.

        Reuses ``run_task`` from ``spark_cli.main``.
        """
        from spark_cli.main import run_task

        tokens = _split_tokens(line.strip())
        if not tokens:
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
        except (typer.Exit, SystemExit):
            pass

        return True

    def handle_line(self, line: str) -> bool:
        """Process one line of user input.

        Returns:
            True to continue session, False to exit.
        """
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.startswith("/"):
            return self.handle_slash_command(stripped)
        return self.handle_task_input(stripped)

    def create_prompt_session(self) -> PromptSession[str]:
        """Build a configured prompt_toolkit PromptSession with a rounded purple input box."""
        kb = KeyBindings()

        @kb.add("c-c")
        def _clear_line(event: KeyPressEvent) -> None:
            """Clear the current input line on Ctrl+C without exiting."""
            event.current_buffer.reset()

        no_color = is_no_color()
        style = (
            Style.from_dict({})
            if no_color
            else Style.from_dict(
                {
                    "frame.border": PURPLE,
                    "prompt": f"bold {CYAN}",
                    "placeholder": f"{DIM_GRAY} italic",
                    "completion-menu": "bg:#161822",
                    "completion-menu.completion": "bg:#161822 #E6E8F0 bold",
                    "completion-menu.completion.current": f"bg:{CYAN} #000000 bold",
                    "completion-menu.meta.completion": f"bg:#161822 {DIM_GRAY}",
                    "completion-menu.meta.completion.current": f"bg:{CYAN} #000000",
                    "scrollbar.background": "bg:#161822",
                    "scrollbar.button": f"bg:{PURPLE}",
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
            [("class:placeholder", "Enter a task or URL, or / for commands")]
        )

        pt_session: PromptSession[str] = PromptSession(
            message=prompt_message,
            placeholder=placeholder,
            history=FileHistory(str(self.history_path)),
            completer=SlashCommandCompleter(),
            complete_while_typing=True,
            reserve_space_for_menu=0,
            key_bindings=kb,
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

        while True:
            try:
                line = prompt_fn()
            except KeyboardInterrupt:
                # Ctrl+C clears current line and keeps session active
                self.console.print("")
                continue
            except EOFError:
                self.console.print("[cyan]Goodbye! ⚡[/cyan]")
                break

            should_continue = self.handle_line(line)
            if not should_continue:
                break


def run_interactive_session(console: Optional[Console] = None) -> None:
    """Start Spark's interactive prompt session."""
    session = InteractiveSession(console=console)
    session.run()
