"""Spark CLI - Autonomous Browser Agent.

Stage 2: Local-first brain powered by Ollama and ChromaDB RAG.
Works completely offline with no API keys or paid services required.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlparse

import click
from rich import box
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
import typer
from typer.core import TyperGroup

from spark_cli import __version__
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

if TYPE_CHECKING:
    import psutil
    from spark_cli.config import SparkConfig
    from spark_cli.agent import (
        ActionParseError,
        ClickAction,
        ExtractAction,
        GoBackAction,
        GotoAction,
        PressKeyAction,
        ScrollAction,
        SelectAction,
        SparkAction,
        TypeAction,
        WaitAction,
        estimate_tokens,
        execute,
        parse_action,
        run_task as agent_run_task,
        take_snapshot,
    )
    from spark_cli.agent.runlog import list_runs, load_run
    from spark_cli.browser import BrowserSession, SparkBrowserError, find_system_chrome
    from spark_cli.browser.test_page import LocalTestServer
    from spark_cli.providers.factory import get_provider
    from spark_cli.providers.ollama import OllamaConnectionError
    from spark_cli.rag.loader import ingest_path
    from spark_cli.rag.retriever import retrieve
    from spark_cli.rag.store import DEFAULT_COLLECTIONS, RAGStore

_LAZY_TARGETS: dict[str, tuple[str, Optional[str]]] = {
    "psutil": ("psutil", None),
    "ActionParseError": ("spark_cli.agent.actions", "ActionParseError"),
    "ClickAction": ("spark_cli.agent.actions", "ClickAction"),
    "ExtractAction": ("spark_cli.agent.actions", "ExtractAction"),
    "GoBackAction": ("spark_cli.agent.actions", "GoBackAction"),
    "GotoAction": ("spark_cli.agent.actions", "GotoAction"),
    "PressKeyAction": ("spark_cli.agent.actions", "PressKeyAction"),
    "ScrollAction": ("spark_cli.agent.actions", "ScrollAction"),
    "SelectAction": ("spark_cli.agent.actions", "SelectAction"),
    "SparkAction": ("spark_cli.agent.actions", "SparkAction"),
    "TypeAction": ("spark_cli.agent.actions", "TypeAction"),
    "WaitAction": ("spark_cli.agent.actions", "WaitAction"),
    "estimate_tokens": ("spark_cli.agent", "estimate_tokens"),
    "execute": ("spark_cli.agent", "execute"),
    "parse_action": ("spark_cli.agent", "parse_action"),
    "agent_run_task": ("spark_cli.agent", "run_task"),
    "take_snapshot": ("spark_cli.agent", "take_snapshot"),
    "list_runs": ("spark_cli.agent.runlog", "list_runs"),
    "load_run": ("spark_cli.agent.runlog", "load_run"),
    "BrowserSession": ("spark_cli.browser", "BrowserSession"),
    "SparkBrowserError": ("spark_cli.browser.errors", "SparkBrowserError"),
    "find_system_chrome": ("spark_cli.browser.session", "find_system_chrome"),
    "LocalTestServer": ("spark_cli.browser.test_page", "LocalTestServer"),
    "get_provider": ("spark_cli.providers.factory", "get_provider"),
    "OllamaConnectionError": ("spark_cli.providers.ollama", "OllamaConnectionError"),
    "ingest_path": ("spark_cli.rag.loader", "ingest_path"),
    "retrieve": ("spark_cli.rag.retriever", "retrieve"),
    "DEFAULT_COLLECTIONS": ("spark_cli.rag.store", "DEFAULT_COLLECTIONS"),
    "RAGStore": ("spark_cli.rag.store", "RAGStore"),
    "SparkConfig": ("spark_cli.config", "SparkConfig"),
    "httpx": ("httpx", None),
}


def _make_lazy_config_fn(fn_name: str) -> Any:
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        from spark_cli import config as _cfg_mod

        return getattr(_cfg_mod, fn_name)(*args, **kwargs)

    _wrapper.__name__ = fn_name
    return _wrapper


ensure_spark_home = _make_lazy_config_fn("ensure_spark_home")
get_config_path = _make_lazy_config_fn("get_config_path")
get_screenshots_dir = _make_lazy_config_fn("get_screenshots_dir")
get_snapshots_dir = _make_lazy_config_fn("get_snapshots_dir")
get_spark_home = _make_lazy_config_fn("get_spark_home")
load_config = _make_lazy_config_fn("load_config")
set_config_value = _make_lazy_config_fn("set_config_value")


def __getattr__(name: str) -> Any:
    spec = _LAZY_TARGETS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    import importlib

    mod = importlib.import_module(mod_name)
    val = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = val
    return val


def _lazy(name: str) -> Any:
    """Resolve a lazily imported symbol, honoring test patches placed in module globals."""
    if name in globals():
        return globals()[name]
    return __getattr__(name)

# Load environment variables from local .env and ~/.spark/.env only when present
_spark_home_raw = os.environ.get("SPARK_HOME", "").strip()
_spark_home_fast = Path(_spark_home_raw).expanduser() if _spark_home_raw else (Path.home() / ".spark")
spark_env_file = _spark_home_fast / ".env"
if Path(".env").is_file() or spark_env_file.is_file():
    from dotenv import load_dotenv

    load_dotenv()
    if spark_env_file.is_file():
        load_dotenv(spark_env_file)

console = create_console()


def print_banner() -> None:
    """Print the small styled SPARK CLI banner with correctly rendered markup."""
    banner_content = Text()
    banner_content.append("⚡ ", style="bold yellow")
    banner_content.append("SPARK", style="bold cyan")
    banner_content.append(" CLI ⚡", style="bold yellow")
    banner_content.append(f"  v{__version__}", style="dim")
    console.print(
        Panel(
            banner_content,
            border_style="cyan",
            expand=False,
            padding=(0, 2),
        )
    )


def is_url(text: str) -> bool:
    """Determine whether a given string is a URL.

    Args:
        text: Input string to test.

    Returns:
        True if the string has a web URL scheme or domain pattern, False otherwise.
    """
    if not text or not isinstance(text, str):
        return False

    cleaned = text.strip()
    if cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        return bool(parsed.netloc)

    if cleaned.startswith("www."):
        return True

    return False


def parse_task_input(
    target_or_task: str,
    extra_args: Optional[list[str]] = None,
) -> tuple[Optional[str], str]:
    """Parse positional arguments into an optional URL and task description."""
    from spark_cli.recipes.registry import strip_leading_spark_command

    if is_url(target_or_task):
        url: Optional[str] = target_or_task
        task: str = " ".join(extra_args) if extra_args else ""
    else:
        url = None
        task_parts = [target_or_task]
        if extra_args:
            task_parts.extend(extra_args)
        task = strip_leading_spark_command(" ".join(task_parts))

    return url, task


def get_recommended_model() -> tuple[float, str]:
    """Calculate system RAM and determine the recommended model size.

    Returns:
        Tuple of (total_ram_gb, recommended_model_name).
    """
    total_gb = _lazy("psutil").virtual_memory().total / (1024**3)
    if total_gb < 8.0:
        return total_gb, "qwen2.5:3b-instruct"
    elif total_gb <= 16.0:
        return total_gb, "qwen2.5:7b-instruct"
    else:
        return total_gb, "qwen2.5:14b-instruct"


def get_local_ollama_models(host: str = "http://localhost:11434") -> list[str]:
    """Fetch list of model tags installed locally on Ollama.

    Args:
        host: Ollama server base URL.

    Returns:
        List of installed model tag strings.
    """
    try:
        resp = _lazy("httpx").get(f"{host.rstrip('/')}/api/tags", timeout=3.0)
        if resp.status_code == 200:
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        pass
    return []


class DefaultTyperGroup(TyperGroup):
    """Typer/Click Group that forwards unknown commands to default task execution."""

    default_cmd_name: str = "run"

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        """Intercept arguments to route task strings to default execution command."""
        if not args:
            return super().parse_args(ctx, args)

        first_non_option = None
        for arg in args:
            if not arg.startswith("-"):
                first_non_option = arg
                break

        if first_non_option is not None and first_non_option not in self.commands:
            if not any(arg in ("--help", "-h") for arg in args):
                args = [self.default_cmd_name] + list(args)

        return super().parse_args(ctx, args)

    def main(self, *args: Any, **kwargs: Any) -> Any:
        """Execute CLI and convert unexpected crashes into redacted friendly error panels."""
        standalone = bool(kwargs.get("standalone_mode", True))
        raw_args = kwargs.get("args") if isinstance(kwargs.get("args"), (list, tuple)) else sys.argv[1:]
        verbose_flag = any(a == "--verbose" for a in raw_args)
        try:
            return super().main(*args, **kwargs)
        except (typer.Exit, click.exceptions.Exit, click.ClickException, click.Abort, SystemExit, KeyboardInterrupt):
            raise
        except Exception as exc:
            from spark_cli.ui.theme import render_friendly_error

            render_friendly_error(console, exc, verbose=verbose_flag, context="Spark CLI")
            if standalone:
                sys.exit(1)
            raise typer.Exit(code=1) from exc


app = typer.Typer(
    cls=DefaultTyperGroup,
    invoke_without_command=True,
    add_completion=False,
    help="⚡ Spark CLI - Autonomous Browser Agent with Local-First Brain.\n\n"
    "Usage:\n"
    '  spark                  Launch interactive welcome & prompt\n'
    '  spark "<task>"         Run a browser task\n'
    '  spark <url> "<task>"   Run a browser task at URL\n'
    "  spark [COMMAND]",
)


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    no_anim: bool = typer.Option(
        False,
        "--no-anim",
        help="Skip the welcome screen intro animation.",
    ),
) -> None:
    """Launch welcome screen and interactive prompt when invoked with no command."""
    if ctx.invoked_subcommand is None:
        from spark_cli.ui.session import run_interactive_session
        from spark_cli.ui.welcome import show_welcome

        show_welcome(no_anim=no_anim)
        run_interactive_session()


@app.command(name="welcome")
def welcome_cmd(
    no_anim: bool = typer.Option(
        False,
        "--no-anim",
        help="Skip the welcome screen intro animation.",
    ),
    compact: bool = typer.Option(
        False,
        "--compact",
        help="Render the compact welcome header.",
    ),
    logo: Optional[str] = typer.Option(
        None,
        "--logo",
        help="Logo variant: big, slim, or line.",
    ),
    preview: bool = typer.Option(
        False,
        "--preview",
        help="Preview all three logo variants (big, slim, line).",
    ),
) -> None:
    """Display the Spark welcome screen."""
    from spark_cli.ui.welcome import render_logo_preview, show_welcome

    if logo is not None and logo not in {"big", "slim", "line"}:
        typer.echo("Error: --logo must be one of: big, slim, line", err=True)
        raise typer.Exit(code=1)

    if preview:
        render_logo_preview()
        return

    show_welcome(no_anim=no_anim, compact=compact or None, logo=logo)

# Subcommands
config_app = typer.Typer(
    name="config",
    help="Inspect and modify Spark CLI settings.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(config_app, name="config")

models_app = typer.Typer(
    name="models",
    help="Manage local Ollama models.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(models_app, name="models")

rag_app = typer.Typer(
    name="rag",
    help="Manage Spark's local knowledge base and RAG index.",
    add_completion=False,
)
app.add_typer(rag_app, name="rag")

profiles_app = typer.Typer(
    name="profiles",
    help="Inspect and manage persistent browser profiles.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(profiles_app, name="profiles")

runs_app = typer.Typer(
    name="runs",
    help="Inspect past agent run logs.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(runs_app, name="runs")

safety_app = typer.Typer(
    name="safety",
    help="Inspect and configure Spark risk policies and domain rules.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(safety_app, name="safety")

access_app = typer.Typer(
    name="access",
    help="Manage local filesystem path allowlist (~/.spark/access.toml).",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(access_app, name="access")

recipe_app = typer.Typer(
    name="recipe",
    help="Run and validate deterministic Spark automation recipes.",
    add_completion=False,
)
app.add_typer(recipe_app, name="recipe")

files_app = typer.Typer(
    name="files",
    help="Allowlisted local file tools with soft Trash (~/.spark/trash) and audit logging.",
    add_completion=False,
)
app.add_typer(files_app, name="files")

queue_app = typer.Typer(
    name="queue",
    help="Manage resumable Spark job queues (~/.spark/queues).",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(queue_app, name="queue")

apps_app = typer.Typer(
    name="apps",
    help="Manage allowlisted desktop apps (~/.spark/apps.toml) and safe path/app opening.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(apps_app, name="apps")

schedule_app = typer.Typer(
    name="schedule",
    help="Schedule recurring unattended Spark tasks (~/.spark/schedule.toml).",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(schedule_app, name="schedule")

notify_app = typer.Typer(
    name="notify",
    help="Configure and test desktop and Telegram notifications.",
    add_completion=False,
)
app.add_typer(notify_app, name="notify")

plugins_app = typer.Typer(
    name="plugins",
    help="Manage SHA-256 hash-approved Spark plugins (~/.spark/plugins/).",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(plugins_app, name="plugins")

workspace_app = typer.Typer(
    name="workspace",
    help="Manage the local Spark workspace folder (init, sort, undo, watch, status).",
    invoke_without_command=False,
    add_completion=False,
)
app.add_typer(workspace_app, name="workspace")

profile_app = typer.Typer(
    name="profile",
    help="Manage local sender details for letters/documents (~/.spark/user_profile.yaml).",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(profile_app, name="profile")

index_app = typer.Typer(
    name="index",
    help="Local SQLite FTS5 file index (~/.spark/index/index.db) over allowlisted roots.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(index_app, name="index")

index_exclude_app = typer.Typer(
    name="exclude",
    help="Manage patterns excluded from file content indexing.",
    invoke_without_command=True,
    add_completion=False,
)
index_app.add_typer(index_exclude_app, name="exclude")

office_app = typer.Typer(
    name="office",
    help="Local allowlisted Word, Excel, PowerPoint, and PDF tools (non-destructive).",
    add_completion=False,
)
app.add_typer(office_app, name="office")

office_word_app = typer.Typer(name="word", help="Word (.docx) tools.", add_completion=False)
office_excel_app = typer.Typer(name="excel", help="Excel (.xlsx / .csv) tools.", add_completion=False)
office_pptx_app = typer.Typer(name="pptx", help="PowerPoint (.pptx) tools.", add_completion=False)
office_pdf_app = typer.Typer(name="pdf", help="PDF tools.", add_completion=False)
office_app.add_typer(office_word_app, name="word")
office_app.add_typer(office_excel_app, name="excel")
office_app.add_typer(office_pptx_app, name="pptx")
office_app.add_typer(office_pdf_app, name="pdf")

classroom_app = typer.Typer(
    name="classroom",
    help="Read-only Google Classroom class lister and attachment downloader.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(classroom_app, name="classroom")

dataset_app = typer.Typer(
    name="dataset",
    help="Privacy-audited opt-in training dataset builder (~/.spark/dataset/).",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(dataset_app, name="dataset")

train_app = typer.Typer(
    name="train",
    help="LoRA Colab/Kaggle bundle packager and fast local schema dry-run.",
    add_completion=False,
)
app.add_typer(train_app, name="train")

eval_app = typer.Typer(
    name="eval",
    help="Run and compare local mock-page benchmarks across models (~/.spark/eval/).",
    add_completion=False,
)
app.add_typer(eval_app, name="eval")

bench_app = typer.Typer(
    name="bench",
    help="Run Stage 20 safety-gate ablation experiments on localhost mock pages.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(bench_app, name="bench")

notes_app = typer.Typer(
    name="notes",
    help="Manage downloaded class notes in local RAG (`class_notes`), ask questions, summarize, and generate quizzes.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(notes_app, name="notes")


class MailTyperGroup(TyperGroup):
    """Route `spark mail \"<question>\"` and `spark mail --test` to `search`, while preserving subcommands."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if not args:
            return super().parse_args(ctx, args)
        first_non_option = next((a for a in args if not a.startswith("-")), None)
        if first_non_option is not None and first_non_option not in self.commands:
            if not any(a in ("--help", "-h") for a in args):
                args = ["search"] + list(args)
        elif first_non_option is None and "--test" in args:
            args = ["search"] + list(args)
        return super().parse_args(ctx, args)


mail_app = typer.Typer(
    cls=MailTyperGroup,
    name="mail",
    help="Gmail read-only search/explain (`spark mail \"<question>\"`) and safe file sending.",
    add_completion=False,
)
app.add_typer(mail_app, name="mail")

SITE_LOGIN_URLS: dict[str, str] = {
    "google": "https://accounts.google.com",
    "github": "https://github.com/login",
    "linkedin": "https://www.linkedin.com/login",
    "classroom": "https://classroom.google.com",
}


def _run_async(coro: Any) -> Any:
    """Execute an async coroutine safely from synchronous CLI commands."""
    import asyncio
    import concurrent.futures

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ============================================================================
# Default Command: Task Execution
# ============================================================================


@app.command(name="run", hidden=True)
def run_task(
    target_or_task: str = typer.Argument(
        ...,
        metavar="[URL] <TASK>",
        help="Target URL or task instruction.",
    ),
    extra_args: Optional[list[str]] = typer.Argument(
        None,
        metavar="[EXTRA_ARGS]...",
        help="Additional task words if URL was provided first.",
    ),
    headless: Optional[bool] = typer.Option(
        None,
        "--headless/--show",
        help="Run browser in headless or visible window mode.",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        help="LLM provider override (e.g. ollama, gemini, anthropic, openai).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model identifier override.",
    ),
    max_steps: Optional[int] = typer.Option(
        None,
        "--max-steps",
        help="Maximum action steps allowed.",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Run autonomously without step confirmations.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name override.",
    ),
    out: Optional[str] = typer.Option(
        None,
        "--out",
        help="Output directory path for execution artifacts.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable detailed diagnostic logging.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Plan actions without launching or touching the browser.",
    ),
    no_fastpath: bool = typer.Option(
        False,
        "--no-fastpath",
        help="Disable two-phase form fast-path and let the step loop handle every field.",
    ),
    no_dashboard: bool = typer.Option(
        False,
        "--no-dashboard",
        help="Disable the Rich Live dashboard and print line-by-line steps.",
    ),
    no_recipe: bool = typer.Option(
        False,
        "--no-recipe",
        help="Bypass automatic recipe matching and run the generic agent loop.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Auto-approve matched recipe inputs without prompting.",
    ),
) -> None:
    """Execute an autonomous browser task (Default Command)."""
    cfg = load_config()
    url, task = parse_task_input(target_or_task, extra_args)

    if not task:
        console.print(
            "[bold red]✘ Error:[/bold red] Missing task instruction.\n"
            "Usage: [cyan]spark \"<task>\"[/cyan] or "
            "[cyan]spark <url> \"<task>\"[/cyan]"
        )
        raise typer.Exit(code=1)

    print_banner()

    run_cfg = cfg.model_copy(
        update={
            "provider": provider or cfg.provider,
            "model": model or cfg.model,
            "max_steps": max_steps if max_steps is not None else cfg.max_steps,
            "profile": profile or cfg.profile,
        }
    )

    if url is None and not dry_run:
        from spark_cli.files.router import classify_local_route, execute_local_route

        local_route = classify_local_route(task)
        if local_route is not None:
            try:
                if _run_async(execute_local_route(local_route, console=console, out_path=out, headless=headless)):
                    return
            except PermissionError as err:
                _handle_files_permission_error(err, str(local_route.get("path") or local_route.get("target") or ""))
                raise typer.Exit(code=1)
            except Exception as exc:
                console.print(f"[bold red]✘ Local task error:[/bold red] {exc}")
                raise typer.Exit(code=1)

    if not no_recipe and not dry_run:
        from spark_cli.recipes.registry import match_recipe

        matched_recipe = None
        kw_score = 0.0
        try:
            matched_recipe, kw_score = match_recipe(task, config=run_cfg, provider=None)
        except Exception:
            matched_recipe, kw_score = None, 0.0

        if matched_recipe is not None and url is not None:
            m_inp_names = {i.name for i in getattr(matched_recipe, "inputs", [])}
            if "url" not in m_inp_names and matched_recipe.name in (
                "fill-pdf",
                "doc-from-reference",
                "summarize-document",
                "make-slides",
                "excel-from-text",
                "fix-document",
            ):
                matched_recipe = None
                kw_score = 0.0

        if matched_recipe is not None or kw_score >= 0.08:
            try:
                from spark_cli.providers.factory import get_provider
                from spark_cli.recipes.runner import try_route_and_run_recipe

                provider_inst = get_provider(run_cfg)
                recipe_result = _run_async(
                    try_route_and_run_recipe(
                        task=task,
                        url=url,
                        provider=provider_inst,
                        config=run_cfg,
                        console=console,
                        headless=headless,
                        yolo=yolo,
                        yes=yes,
                        profile=profile,
                        out_dir=out,
                        no_dashboard=no_dashboard,
                    )
                )
                if recipe_result is not None:
                    if not recipe_result.success:
                        raise typer.Exit(code=1)
                    return
            except KeyboardInterrupt:
                console.print("\n[yellow]Aborted by user.[/yellow]")
                raise typer.Exit(code=130)
            except typer.Exit:
                raise
            except Exception as exc:
                from spark_cli.safety.paths import (
                    OutsideAllowedRootsError,
                    is_interactive_allowlist_prompt_active,
                )

                if isinstance(exc, OutsideAllowedRootsError) and is_interactive_allowlist_prompt_active():
                    raise
                if matched_recipe is not None:
                    console.print(
                        f"[bold red]✘ Recipe '{matched_recipe.name}' failed:[/bold red] {exc}\n"
                        "[dim]Not falling back to the generic agent loop for a matched recipe command.[/dim]"
                    )
                    raise typer.Exit(code=1)
                console.print(
                    f"[yellow]Recipe routing unavailable ({exc}); falling back to generic agent loop.[/yellow]"
                )

    if url is None and not dry_run:
        from spark_cli.files.router import classify_local_route, execute_local_route

        local_route = classify_local_route(task)
        if local_route is not None:
            try:
                if _run_async(execute_local_route(local_route, console=console, out_path=out, headless=headless)):
                    return
            except PermissionError as err:
                _handle_files_permission_error(err, str(local_route.get("path") or ""))
                raise typer.Exit(code=1)
            except Exception as exc:
                console.print(f"[bold red]✘ Local task error:[/bold red] {exc}")
                raise typer.Exit(code=1)

    try:
        result = _run_async(
            _lazy("agent_run_task")(
                task=task,
                url=url,
                config=run_cfg,
                ui=console,
                headless=headless,
                max_steps=max_steps,
                yolo=yolo,
                dry_run=dry_run,
                verbose=verbose,
                profile=profile,
                out_dir=out,
                fastpath=not no_fastpath,
                no_dashboard=no_dashboard,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Aborted by user.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as exc:
        from spark_cli.safety.paths import (
            OutsideAllowedRootsError,
            is_interactive_allowlist_prompt_active,
        )

        if isinstance(exc, OutsideAllowedRootsError) and is_interactive_allowlist_prompt_active():
            raise
        console.print(f"[bold red]✘ Agent Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if not result.success:
        raise typer.Exit(code=1)


# ============================================================================
# Doctor Command
# ============================================================================


@app.command(name="doctor")
def doctor_cmd() -> None:
    """Check Python version, Playwright, Chromium, Ollama, and RAG status."""
    print_banner()

    cfg = load_config()
    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark System Health & Environment Check[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Component", style=f"bold {CYAN}", min_width=20)
    table.add_column("Status", justify="center", no_wrap=True)
    table.add_column("Details", style="dim", min_width=24)
    table.add_column("Fix Hint", style="yellow", min_width=24)

    all_core_passed = True

    # 1. Python version (>= 3.11)
    py_ver = sys.version_info
    py_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}"
    if py_ver >= (3, 11):
        table.add_row(
            "Python Version",
            "[bold green]✔ Passed[/bold green]",
            f"Python {py_str} (>= 3.11)",
            "—",
        )
    else:
        all_core_passed = False
        table.add_row(
            "Python Version",
            "[bold red]✘ Failed[/bold red]",
            f"Python {py_str} (< 3.11)",
            "Install Python 3.11 or higher",
        )

    # 2. Playwright library
    pw_installed = False
    try:
        import importlib.metadata
        pw_ver = importlib.metadata.version("playwright")
        table.add_row(
            "Playwright Package",
            "[bold green]✔ Passed[/bold green]",
            f"Installed (v{pw_ver})",
            "—",
        )
        pw_installed = True
    except Exception:
        all_core_passed = False
        table.add_row(
            "Playwright Package",
            "[bold red]✘ Failed[/bold red]",
            "Package not found",
            "pip install playwright",
        )

    # 3. Chromium browser
    if pw_installed:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                exec_path = p.chromium.executable_path
                if exec_path and Path(exec_path).exists():
                    table.add_row(
                        "Chromium Browser",
                        "[bold green]✔ Passed[/bold green]",
                        f"Installed ({Path(exec_path).name})",
                        "—",
                    )
                else:
                    all_core_passed = False
                    table.add_row(
                        "Chromium Browser",
                        "[bold red]✘ Failed[/bold red]",
                        "Executable not found",
                        "playwright install chromium",
                    )
        except Exception as exc:
            all_core_passed = False
            table.add_row(
                "Chromium Browser",
                "[bold red]✘ Failed[/bold red]",
                f"Check failed: {exc}",
                "playwright install chromium",
            )
    else:
        all_core_passed = False
        table.add_row(
            "Chromium Browser",
            "[bold red]✘ Failed[/bold red]",
            "Requires Playwright library",
            "pip install playwright && playwright install chromium",
        )

    # 4. ~/.spark Directory
    spark_home = get_spark_home()
    if spark_home.exists() and spark_home.is_dir():
        table.add_row(
            "~/.spark Directory",
            "[bold green]✔ Passed[/bold green]",
            f"Exists ({spark_home})",
            "—",
        )
    else:
        all_core_passed = False
        table.add_row(
            "~/.spark Directory",
            "[bold red]✘ Failed[/bold red]",
            f"Missing ({spark_home})",
            "Run 'spark config' to initialize ~/.spark",
        )

    # 4b. System Chrome detection (optional preference over bundled Chromium)
    chrome_path = _lazy("find_system_chrome")()
    if chrome_path:
        table.add_row(
            "System Chrome",
            "[bold green]✔ Found[/bold green]",
            chrome_path,
            "—",
        )
    else:
        table.add_row(
            "System Chrome",
            "[bold yellow]optional (using Chromium)[/bold yellow]",
            "Google Chrome not found",
            "Install Chrome or use bundled Chromium",
        )

    # 4c. Profiles directory writable check
    profiles_dir = spark_home / "profiles"
    profiles_writable = False
    try:
        profiles_dir.mkdir(parents=True, exist_ok=True)
        probe = profiles_dir / ".spark_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        profiles_writable = True
    except Exception:
        profiles_writable = False

    if profiles_writable:
        table.add_row(
            "Profiles Folder",
            "[bold green]✔ Writable[/bold green]",
            str(profiles_dir),
            "—",
        )
    else:
        all_core_passed = False
        table.add_row(
            "Profiles Folder",
            "[bold red]✘ Not Writable[/bold red]",
            str(profiles_dir),
            f"Ensure write permissions on {profiles_dir}",
        )

    # 4d. Quick headless browser launch test
    async def _quick_launch_check() -> str:
        async with _lazy("BrowserSession")(
            profile="__doctor_check__",
            headless=True,
            config=cfg,
        ) as session:
            await session.goto("about:blank")
            info = await session.get_page_info()
            return str(info.get("url", "about:blank"))

    doctor_profile_dir = profiles_dir / "__doctor_check__"
    try:
        if pw_installed:
            _run_async(_quick_launch_check())
            table.add_row(
                "Headless Launch",
                "[bold green]✔ Passed[/bold green]",
                "Browser launched & shut down cleanly",
                "—",
            )
        else:
            all_core_passed = False
            table.add_row(
                "Headless Launch",
                "[bold red]✘ Failed[/bold red]",
                "Playwright unavailable",
                "pip install playwright && playwright install chromium",
            )
    except Exception as exc:
        all_core_passed = False
        table.add_row(
            "Headless Launch",
            "[bold red]✘ Failed[/bold red]",
            f"{exc}"[:60],
            "Run: playwright install chromium",
        )
    finally:
        if doctor_profile_dir.exists():
            shutil.rmtree(doctor_profile_dir, ignore_errors=True)

    # 5. Ollama Installed
    ollama_path = shutil.which("ollama")
    if ollama_path:
        table.add_row(
            "Ollama Installed",
            "[bold green]✔ Passed[/bold green]",
            f"Binary found ({Path(ollama_path).name})",
            "—",
        )
    else:
        all_core_passed = False
        table.add_row(
            "Ollama Installed",
            "[bold red]✘ Failed[/bold red]",
            "Ollama CLI not found in PATH",
            "curl -fsSL https://ollama.com/install.sh | sh",
        )

    # 6. Ollama Server Running
    ollama_running = False
    local_models: list[str] = []
    try:
        resp = _lazy("httpx").get(f"{cfg.ollama_host.rstrip('/')}/api/tags", timeout=2.0)
        if resp.status_code == 200:
            ollama_running = True
            data = resp.json()
            local_models = [m.get("name", "") for m in data.get("models", [])]
            table.add_row(
                "Ollama Server",
                "[bold green]✔ Passed[/bold green]",
                f"Running at {cfg.ollama_host}",
                "—",
            )
        else:
            all_core_passed = False
            table.add_row(
                "Ollama Server",
                "[bold red]✘ Failed[/bold red]",
                f"HTTP {resp.status_code} returned",
                "Run: ollama serve",
            )
    except Exception:
        all_core_passed = False
        table.add_row(
            "Ollama Server",
            "[bold red]✘ Failed[/bold red]",
            f"Unreachable at {cfg.ollama_host}",
            "Run: ollama serve",
        )

    # 7. Chat Model Pulled (match exact, size-tag, or base name)
    def _match_ollama_model(target: str, installed: list[str]) -> Optional[str]:
        if not installed:
            return None
        t_lower = target.strip().lower()
        t_size_base = t_lower.split("-", 1)[0]
        t_family = t_lower.split(":", 1)[0]
        for m in installed:
            ml = m.lower()
            if ml == t_lower or ml == f"{t_lower}:latest":
                return m
        for m in installed:
            ml = m.lower()
            if ml.split("-", 1)[0] == t_size_base:
                return m
        for m in installed:
            ml = m.lower()
            if ml.split(":", 1)[0] == t_family:
                return m
        return None

    target_chat = cfg.model
    matched_chat = _match_ollama_model(target_chat, local_models)
    if matched_chat:
        table.add_row(
            "Chat Model",
            "[bold green]✔ Passed[/bold green]",
            f"Pulled ({matched_chat})",
            "—",
        )
    else:
        all_core_passed = False
        table.add_row(
            "Chat Model",
            "[bold red]✘ Failed[/bold red]",
            f"Not pulled: {target_chat}",
            f"ollama pull {target_chat}",
        )

    # 8. Embedding Model Pulled
    target_embed = cfg.embed_model
    matched_embed = _match_ollama_model(target_embed, local_models)
    if matched_embed:
        table.add_row(
            "Embedding Model",
            "[bold green]✔ Passed[/bold green]",
            f"Pulled ({matched_embed})",
            "—",
        )
    else:
        all_core_passed = False
        table.add_row(
            "Embedding Model",
            "[bold red]✘ Failed[/bold red]",
            f"Not pulled: {target_embed}",
            f"ollama pull {target_embed}",
        )

    # 9. RAM Assessment
    total_ram, rec_model = get_recommended_model()
    table.add_row(
        "System Memory (RAM)",
        "[bold green]✔ Passed[/bold green]",
        f"{total_ram:.1f} GB RAM detected",
        f"Recommended model: {rec_model}",
    )

    # 10. Optional Cloud API Keys (never fail doctor!)
    api_keys = [
        ("GEMINI_API_KEY", "Google Gemini"),
        ("ANTHROPIC_API_KEY", "Anthropic Claude"),
        ("OPENAI_API_KEY", "OpenAI"),
    ]

    for env_var, label in api_keys:
        val = os.environ.get(env_var, "").strip()
        if val:
            table.add_row(
                f"{env_var}",
                "[bold green]✔ Set[/bold green]",
                f"{label} configured",
                "—",
            )
        else:
            table.add_row(
                f"{env_var}",
                "[bold yellow]optional (cloud fallback)[/bold yellow]",
                "Not set in environment",
                "Optional fallback key",
            )

    # 8. Active / Tuned Model, Safety, Allowlist, Schedule, Plugins & ~/.spark Disk Usage
    from spark_cli.plugins.manager import list_plugins
    from spark_cli.safety.paths import list_allowed_roots
    from spark_cli.schedule.scheduler import load_schedules

    tuned_matches = [m for m in local_models if "tuned" in m.lower()]
    table.add_row(
        "Active / Tuned Model",
        "[bold green]✔ Ready[/bold green]" if tuned_matches else "[bold cyan]• Base[/bold cyan]",
        f"active={cfg.model}; tuned={', '.join(tuned_matches) if tuned_matches else 'none'}",
        "—" if tuned_matches else "Train via: spark train pack (or spark models import-gguf)",
    )

    safety_status = "[bold yellow]⚠ YOLO[/bold yellow]" if cfg.safety_mode == "yolo" else "[bold green]✔ Protected[/bold green]"
    table.add_row(
        "Safety Mode",
        safety_status,
        f"mode={cfg.safety_mode}",
        "Run 'spark safety mode normal' for safer gating" if cfg.safety_mode == "yolo" else "—",
    )

    allowed_roots = list_allowed_roots()
    table.add_row(
        "Allowlisted Folders",
        "[bold green]✔ Configured[/bold green]" if allowed_roots else "[bold yellow]⚠ Empty[/bold yellow]",
        f"{len(allowed_roots)} folder(s)" + (f": {allowed_roots[0]}" if allowed_roots else ""),
        "—" if allowed_roots else "Run: spark access add ~/Downloads",
    )

    scheds = load_schedules()
    enabled_scheds = [s for s in scheds if getattr(s, "enabled", True)]
    table.add_row(
        "Schedules Installed",
        "[bold green]✔ Active[/bold green]" if scheds else "[bold cyan]• None[/bold cyan]",
        f"{len(enabled_scheds)} enabled / {len(scheds)} total",
        "Add recurring jobs with: spark schedule add ..." if not scheds else "—",
    )

    plugins = list_plugins()
    enabled_plugins = [p for p in plugins if p.get("enabled")]
    table.add_row(
        "Plugins Enabled",
        "[bold green]✔ Active[/bold green]" if enabled_plugins else "[bold cyan]• None[/bold cyan]",
        f"{len(enabled_plugins)} enabled / {len(plugins)} installed",
        "—",
    )

    # Guided Paper & Fidelity Pipeline check (PyMuPDF + python-docx + Pillow/numpy + LibreOffice)
    import importlib.util as _ilu

    has_fitz = _ilu.find_spec("pymupdf") is not None
    has_docx = _ilu.find_spec("docx") is not None
    has_img = _ilu.find_spec("PIL") is not None and _ilu.find_spec("numpy") is not None
    has_lo = bool(shutil.which("libreoffice") or shutil.which("soffice"))
    if has_fitz and has_docx and has_img:
        gp_state = "[bold green]✔ Passed[/bold green]"
        gp_det = f"PDF/DOCX/Fidelity ready; LibreOffice={'yes' if has_lo else 'no'}"
        gp_hint = "—" if has_lo else "Optional for local PDF export: sudo apt install libreoffice"
    else:
        gp_state = "[bold yellow]⚠ Partial[/bold yellow]"
        gp_det = f"fitz={has_fitz}, docx={has_docx}, img={has_img}, lo={has_lo}"
        gp_hint = 'pip install "spark_cli[pdf,docs]"'
    table.add_row("Guided Paper Pipeline", gp_state, gp_det, gp_hint)

    def _calc_dir_bytes(path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    disk_bytes = _calc_dir_bytes(spark_home)
    disk_mb = disk_bytes / (1024 * 1024)
    table.add_row(
        "~/.spark Disk Use",
        "[bold green]✔ Healthy[/bold green]" if disk_mb < 1024 else "[bold yellow]⚠ Large[/bold yellow]",
        f"{disk_mb:.1f} MB ({spark_home})",
        "—" if disk_mb < 1024 else "Prune old runs/snapshots cleanly if disk space is tight",
    )

    from spark_cli.jobs.ui import count_jobs_by_activity, load_jobs_snapshot

    all_jobs = load_jobs_snapshot()
    j_run, j_wait = count_jobs_by_activity(all_jobs)
    table.add_row(
        "Background Jobs",
        "[bold green]✔ Ready[/bold green]",
        f"max_workers={cfg.max_workers} (cap 3), slots={cfg.parallel_model_slots}, "
        f"min_ram={cfg.min_free_ram_mb}MB, actions/min={cfg.actions_per_minute} "
        f"(active={j_run}, waiting={j_wait})",
        "Use: spark bg \"<task>\" or spark jobs",
    )

    # PDF engine & OCR availability (Stage 15)
    try:
        import pymupdf  # type: ignore

        pdf_eng_status = "[bold green]✔ PyMuPDF[/bold green]"
        pdf_eng_det = f"pymupdf {getattr(pymupdf, '__version__', 'installed')}"
        pdf_eng_hint = "—"
    except ImportError:
        pdf_eng_status = "[bold yellow]⚠ Fallback[/bold yellow]"
        pdf_eng_det = "Using pypdf fallback (reduced layout cloning)"
        pdf_eng_hint = "pip install spark_cli[pdf]"
    lo_ok = bool(shutil.which("libreoffice") or shutil.which("soffice"))
    if lo_ok:
        pdf_eng_det += " + LibreOffice"
    table.add_row("PDF Engine", pdf_eng_status, pdf_eng_det, pdf_eng_hint)

    tess_bin = shutil.which("tesseract")
    try:
        import pytesseract  # noqa: F401
        has_pytess = True
    except ImportError:
        has_pytess = False
    if tess_bin and has_pytess:
        table.add_row("PDF OCR", "[bold green]✔ Ready[/bold green]", "tesseract + pytesseract found", "—")
    else:
        table.add_row(
            "PDF OCR",
            "[bold yellow]• Optional[/bold yellow]",
            f"tesseract={'yes' if tess_bin else 'no'}, pytesseract={'yes' if has_pytess else 'no'}",
            "Install tesseract-ocr & pytesseract for scanned PDFs",
        )

    from spark_cli.workspace.manager import format_workspace_summary_line, is_workspace_initialized

    ws_line = format_workspace_summary_line(cfg)
    if is_workspace_initialized(cfg):
        table.add_row("Spark Folder", "[bold green]✔ Ready[/bold green]", ws_line, "—")
    else:
        table.add_row(
            "Spark Folder",
            "[bold yellow]○ Not Set Up[/bold yellow]",
            ws_line,
            "Run 'spark workspace init' (or /workspace init)",
        )

    console.print(table)

    if not all_core_passed:
        console.print(
            "\n[bold red]✘ System check identified missing requirements.[/bold red] "
            "Please apply the fix hints above."
        )
        raise typer.Exit(code=1)
    else:
        console.print(
            "\n[bold green]✔ All local prerequisites are satisfied! Spark is ready.[/bold green]"
        )


# ============================================================================
# Setup Command: Guided First-Run Setup
# ============================================================================


@app.command(name="setup")
def setup_cmd(
    non_interactive: bool = typer.Option(False, "--non-interactive", help="Skip optional interactive prompts and run selftest cleanly."),
) -> None:
    """Guided first-run onboarding: Ollama/RAM check, profile setup, allowlist folders, login hint, and selftest."""
    from spark_cli.docs.profile import load_user_profile, run_profile_setup
    from spark_cli.safety.paths import add_allowed_root, list_allowed_roots
    from spark_cli.selftest import run_selftest

    print_banner()
    console.print("[bold cyan]🚀 Running Spark CLI Guided First-Run Setup...[/bold cyan]\n")

    # 1. RAM Assessment & Recommendation
    ram_gb, rec_model = get_recommended_model()
    console.print(f"• System Memory Detected : [bold white]{ram_gb:.1f} GB RAM[/bold white]")
    console.print(f"• Recommended Chat Model : [bold green]{rec_model}[/bold green]")
    if ram_gb < 8.0:
        console.print("  [dim]RAM < 8GB: qwen2.5:3b-instruct is optimal for smooth execution.[/dim]")
    elif ram_gb <= 16.0:
        console.print("  [dim]RAM 8-16GB: qwen2.5:7b-instruct balances intelligence and speed.[/dim]")
    else:
        console.print("  [dim]RAM > 16GB: qwen2.5:14b-instruct provides maximum reasoning power.[/dim]")

    # 2. Check Ollama Binary & Server
    cfg = load_config()
    ollama_path = shutil.which("ollama")
    ollama_ready = False
    if not ollama_path:
        console.print(
            "\n[bold yellow]⚠ Ollama CLI not found.[/bold yellow] Install later via:\n"
            "  [cyan]curl -fsSL https://ollama.com/install.sh | sh[/cyan]"
        )
    else:
        console.print("✔ Ollama binary found.")
        try:
            resp = _lazy("httpx").get(f"{cfg.ollama_host.rstrip('/')}/api/tags", timeout=3.0)
            resp.raise_for_status()
            ollama_ready = True
            console.print("✔ Ollama server is running.")
        except Exception:
            console.print(
                f"[bold yellow]⚠ Ollama server not reachable at {cfg.ollama_host}.[/bold yellow]\n"
                "Start it in another terminal with: [cyan]ollama serve[/cyan]\n"
                f"Then pull recommended model: [cyan]ollama pull {rec_model} && ollama pull {cfg.embed_model}[/cyan]"
            )

    if ollama_ready:
        local_models = get_local_ollama_models(cfg.ollama_host)
        embed_target = cfg.embed_model
        if not any(embed_target in m for m in local_models):
            console.print(f"\n[cyan]==> Pulling required embedding model '{embed_target}'...[/cyan]")
            subprocess.run(["ollama", "pull", embed_target], check=True)
        else:
            console.print(f"✔ Embedding model '{embed_target}' is ready.")

        if not any(rec_model in m for m in local_models):
            console.print(f"\n[cyan]==> Pulling recommended chat model '{rec_model}'...[/cyan]")
            subprocess.run(["ollama", "pull", rec_model], check=True)
        else:
            console.print(f"✔ Chat model '{rec_model}' is ready.")

        set_config_value("model", rec_model)
        set_config_value("provider", "ollama")

    # 3. Local Sender Profile Setup (~/.spark/user_profile.yaml)
    console.print("\n[bold cyan]Step 2: Local Profile (~/.spark/user_profile.yaml)[/bold cyan]")
    prof = load_user_profile()
    if prof.is_populated():
        console.print("✔ Local user profile already configured.")
    elif not non_interactive and sys.stdin.isatty():
        if typer.confirm("Set up your local sender profile for letters/docs now?", default=False):
            run_profile_setup(console=console)
    else:
        console.print("[dim]Skipped interactive profile setup (run `spark profile setup` anytime).[/dim]")

    # 4. Allowlisted Folder Suggestions (`spark access add`)
    console.print("\n[bold cyan]Step 3: Safe Filesystem Roots (`spark access add`)[/bold cyan]")
    current_roots = list_allowed_roots()
    console.print(f"• Current allowlisted roots: {', '.join(current_roots) or '(none)'}")
    suggested = [p for p in (Path.home() / "Downloads", Path.home() / "Documents") if p.exists() and str(p.resolve()) not in current_roots]
    if suggested:
        console.print("• Suggested folders you can allowlist:")
        for sp in suggested:
            console.print(f"  [cyan]spark access add {sp}[/cyan]")
        if not non_interactive and sys.stdin.isatty():
            if typer.confirm("Add Downloads/Documents to allowed roots now?", default=True):
                for sp in suggested:
                    add_allowed_root(str(sp))
                console.print("[green]✔ Suggested folders allowlisted.[/green]")

    # 5. Optional Google Login Guidance
    console.print("\n[bold cyan]Step 4: Optional Google Browser Session[/bold cyan]")
    console.print(
        "[dim]If you plan to use Google Forms/Docs/Classroom/Gmail recipes, sign in once via:[/dim]\n"
        "  [cyan]spark login google[/cyan]"
    )

    # 6. Offline Selftest Verification
    console.print("\n[bold cyan]Step 5: Running Offline Selftest (`spark selftest`)...[/bold cyan]")
    self_rep = _run_async(run_selftest(config=load_config(), console=console))
    if not self_rep.passed:
        console.print("[bold red]✘ Setup finished with selftest failures above.[/bold red]")
        raise typer.Exit(code=1)

    console.print(
        "\n[bold green]✔ Spark guided setup & selftest complete! Ready for tasks.[/bold green]"
    )


# ============================================================================
# Models Command Group
# ============================================================================


@models_app.callback(invoke_without_command=True)
def list_models_cmd(ctx: Optional[typer.Context] = None) -> None:
    """List installed local models and indicate which is active."""
    if ctx is not None and ctx.invoked_subcommand is not None:
        return

    print_banner()
    cfg = load_config()

    _httpx = _lazy("httpx")
    try:
        resp = _httpx.get(f"{cfg.ollama_host.rstrip('/')}/api/tags", timeout=3.0)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except (_httpx.ConnectError, _httpx.ConnectTimeout):
        console.print(
            "[bold red]✘ Error:[/bold red] Ollama is not running. Run: [cyan]ollama serve[/cyan]"
        )
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error fetching models:[/bold red] {err}")
        raise typer.Exit(code=1)

    if not models:
        console.print(
            "[yellow]No local models installed in Ollama yet.[/yellow]\n"
            f"Run [cyan]spark models pull {cfg.model}[/cyan] or [cyan]spark setup[/cyan]."
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Installed Local Models[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Model Tag", style=f"bold {CYAN}", min_width=24)
    table.add_column("Size", justify="center", min_width=12)
    table.add_column("Status", justify="center", min_width=14)

    for m in models:
        name = m.get("name", "")
        size_bytes = m.get("size", 0)
        size_mb = size_bytes / (1024 * 1024)
        size_str = f"{size_mb / 1024:.2f} GB" if size_mb >= 1000 else f"{size_mb:.0f} MB"

        is_active = (
            name == cfg.model
            or name.startswith(f"{cfg.model}:")
            or cfg.model.startswith(name)
        )
        status_str = "[bold green]● Active[/bold green]" if is_active else "[dim]installed[/dim]"
        table.add_row(name, size_str, status_str)

    console.print(table)
    console.print(f"\n[dim]Active model in config: {cfg.model}[/dim]")


@models_app.command(name="pull")
def pull_model_cmd(name: str = typer.Argument(..., help="Model name to pull (e.g. qwen2.5:3b-instruct).")) -> None:
    """Pull a model tag from Ollama library."""
    print_banner()
    console.print(f"[cyan]==> Pulling model '{name}' from Ollama...[/cyan]")
    try:
        subprocess.run(["ollama", "pull", name], check=True)
        console.print(f"[bold green]✔ Model '{name}' pulled successfully.[/bold green]")
    except FileNotFoundError:
        console.print(
            "[bold red]✘ Ollama CLI not found.[/bold red] Run: [cyan]curl -fsSL https://ollama.com/install.sh | sh[/cyan]"
        )
        raise typer.Exit(code=1)
    except subprocess.CalledProcessError as err:
        console.print(f"[bold red]✘ Failed to pull model '{name}':[/bold red] {err}")
        raise typer.Exit(code=1)


@models_app.command(name="use")
def use_model_cmd(
    name: str = typer.Argument(..., help="Model name to set as active chat model (or 'previous' to roll back)."),
    force: bool = typer.Option(False, "--force", help="Keep tuned model even if eval drops > 5 percentage points."),
    skip_eval: bool = typer.Option(False, "--skip-eval", help="Skip automatic eval regression check on tuned models."),
) -> None:
    """Set the active default chat model in ~/.spark/config.toml (supports 'previous' rollback & tuned-model guard)."""
    from spark_cli.train.eval import switch_model_with_guard

    print_banner()
    try:
        res = _run_async(
            switch_model_with_guard(name, force=force, skip_eval=skip_eval, console=console)
        )
        if res.get("reverted_by_guard"):
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as err:
        console.print(f"[bold red]✘ Error setting model:[/bold red] {err}")
        raise typer.Exit(code=1)


@models_app.command(name="import-gguf")
def import_gguf_cmd(
    gguf_file: str = typer.Argument(..., help="Path to local quantized .gguf file."),
    name: str = typer.Option("spark-tuned", "--name", help="Ollama model name (default: spark-tuned)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm Ollama import without prompting."),
) -> None:
    """Write an Ollama Modelfile alongside a .gguf file and register it via `ollama create`."""
    from spark_cli.train.eval import import_gguf_to_ollama

    print_banner()
    try:
        modelfile = import_gguf_to_ollama(gguf_file, name=name, yes=yes, console=console)
        console.print(f"[dim]Modelfile saved to: {modelfile}[/dim]")
    except Exception as err:
        console.print(f"[bold red]✘ Import GGUF failed:[/bold red] {err}")
        raise typer.Exit(code=1)


def _rank_installed_chat_model(installed: list[str]) -> Optional[str]:
    """Pick the strongest installed chat model from local Ollama tags."""
    chat_candidates = [
        m for m in installed if "embed" not in m.lower() and "nomic" not in m.lower()
    ]
    if not chat_candidates:
        return None
    priority_tokens = ("14b", "7b", "8b", "4b", "3b", "1.5b")
    for tok in priority_tokens:
        for m in chat_candidates:
            if tok in m.lower():
                return m
    return chat_candidates[0]


@models_app.command(name="recommend")
def recommend_model_cmd() -> None:
    """Inspect system RAM and installed models and recommend the best brain."""
    print_banner()
    cfg = load_config()
    total_gb, default_rec = get_recommended_model()
    installed = get_local_ollama_models(cfg.ollama_host)
    best_installed = _rank_installed_chat_model(installed)

    lines: list[str] = [
        f"[bold]System RAM:[/bold] {total_gb:.1f} GB",
        f"[bold]Active model:[/bold] [{CYAN}]{cfg.model}[/]",
        f"[bold]Default fit for RAM:[/bold] [{GREEN}]{default_rec}[/]",
    ]
    if installed:
        lines.append("[bold]Installed models:[/bold] " + ", ".join(installed))
    else:
        lines.append("[bold]Installed models:[/bold] [yellow]none detected (is Ollama running?)[/yellow]")

    if best_installed:
        lines.append(f"[bold]Best installed chat model:[/bold] [{GREEN}]{best_installed}[/]")

    if total_gb < 10.0:
        lines.append(
            f"\n[{YELLOW}]Note:[/] With {total_gb:.1f} GB RAM, [cyan]qwen2.5:7b-instruct[/cyan] (Q4) "
            "may run slowly but is much more reliable than 3B."
        )

    suggest = best_installed or "qwen2.5:7b-instruct"
    if best_installed and best_installed != cfg.model:
        lines.append(f"[bold]Switch now:[/bold] [cyan]spark models use {suggest}[/cyan]")
    else:
        lines.append(
            f"[bold]Try upgrading or switching:[/bold] [cyan]spark models pull qwen2.5:7b-instruct[/cyan] "
            f"then [cyan]spark models use qwen2.5:7b-instruct[/cyan]"
        )

    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {YELLOW}]⚡ Model Recommendation[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


# ============================================================================
# RAG Command Group
# ============================================================================


@rag_app.command(name="add")
def rag_add_cmd(
    path: str = typer.Argument(..., help="File or directory path to ingest into the RAG system."),
) -> None:
    """Ingest a document or directory (.txt, .md, .pdf, .docx, .csv) into RAG index."""
    print_banner()
    target_path = Path(path)
    if not target_path.exists():
        console.print(f"[bold red]✘ Error:[/bold red] Path does not exist: {path}")
        raise typer.Exit(code=1)

    console.print(f"[cyan]==> Ingesting '{path}' into collection 'documents'...[/cyan]")
    try:
        summary = _lazy("ingest_path")(target_path, collection_name="documents")
        console.print(
            f"[bold green]✔ Successfully ingested {summary['files_ingested']} file(s) "
            f"({summary['chunks_ingested']} chunks) into 'documents' collection.[/bold green]"
        )
        for f in summary["files"]:
            console.print(f"  • [dim]{f}[/dim]")
    except _lazy("OllamaConnectionError") as err:
        console.print(f"[bold red]✘ Connection Error:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Ingestion failed:[/bold red] {err}")
        raise typer.Exit(code=1)


@rag_app.command(name="search")
def rag_search_cmd(
    query: str = typer.Argument(..., help="Search query string."),
    k: int = typer.Option(4, "-k", help="Number of results to return."),
) -> None:
    """Search documents in the RAG store for relevant passages."""
    print_banner()
    try:
        results = _lazy("retrieve")(query=query, collections="documents", k=k)
    except _lazy("OllamaConnectionError") as err:
        console.print(f"[bold red]✘ Connection Error:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Retrieval error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if not results:
        console.print(f"[yellow]No matching results found for query: '{query}'[/yellow]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ RAG Search Results for '{query}'[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Score", justify="center", style="bold green", width=8)
    table.add_column("Source", style=f"bold {CYAN}", min_width=20)
    table.add_column("Content Snippet")

    for r in results:
        score_val = r["score"]
        score_str = f"{score_val:.2f}"
        source_str = Path(r["source"]).name if r["source"] else "unknown"
        content = r["document"].replace("\n", " ").strip()
        if len(content) > 120:
            content = content[:117] + "..."
        table.add_row(score_str, source_str, content)

    console.print(table)


@rag_app.command(name="list")
def rag_list_cmd() -> None:
    """List all RAG collections and their current document counts."""
    print_banner()
    store = _lazy("RAGStore")()
    cols = store.list_collections()

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark RAG Collections[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Collection", style=f"bold {CYAN}", min_width=18)
    table.add_column("Document Chunks", justify="center", style="bold green", min_width=16)

    for c in cols:
        table.add_row(c["name"], str(c["count"]))

    console.print(table)


@rag_app.command(name="clear")
def rag_clear_cmd(
    collection: str = typer.Argument(
        ...,
        help="Collection name to clear (recipes, site_memory, documents, past_runs, or all).",
    ),
) -> None:
    """Clear all records from a specified RAG collection."""
    print_banner()
    store = _lazy("RAGStore")()

    target = collection.lower().strip()
    if target == "all":
        for col_name in _lazy("DEFAULT_COLLECTIONS"):
            store.clear_collection(col_name)
        console.print("[bold green]✔ All RAG collections cleared successfully.[/bold green]")
    else:
        store.clear_collection(target)
        console.print(f"[bold green]✔ Collection '{target}' cleared successfully.[/bold green]")


# ============================================================================
# Ask Command: RAG + LLM QA
# ============================================================================


@app.command(name="ask")
def ask_cmd(
    question: str = typer.Argument(..., help="Question to ask Spark using RAG context and local LLM."),
    k: int = typer.Option(4, "-k", help="Number of context chunks to retrieve."),
) -> None:
    """Answer a question using retrieved RAG chunks and the local LLM, citing sources."""
    print_banner()

    console.print(f"[bold cyan]🔍 Querying local brain for:[/bold cyan] [white]{question}[/white]\n")

    # 1. Retrieve relevant chunks
    try:
        chunks = _lazy("retrieve")(query=question, collections="documents", k=k)
    except _lazy("OllamaConnectionError") as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Retrieval error:[/bold red] {err}")
        chunks = []

    # 2. Format context and citations
    context_blocks: list[str] = []
    sources: list[str] = []
    for c in chunks:
        src = c.get("source", "unknown")
        if src not in sources:
            sources.append(src)
        context_blocks.append(f"[Source: {src}]\n{c['document']}")

    context_str = "\n\n---\n\n".join(context_blocks) if context_blocks else "No relevant documents found."

    # 3. Construct prompt
    system_prompt = (
        "You are Spark, an intelligent local AI assistant. "
        "Answer the user's question clearly, accurately, and concisely using the provided context when relevant. "
        "Always cite your sources clearly if using information from the context."
    )
    user_message = (
        f"Context information:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Provide a helpful answer citing sources where appropriate."
    )

    # 4. Generate response using provider
    try:
        provider = _lazy("get_provider")()
        answer = provider.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ])
    except _lazy("OllamaConnectionError") as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Generation error:[/bold red] {err}")
        raise typer.Exit(code=1)

    # 5. Display Answer Panel with cited sources
    panel_content = Text()
    panel_content.append(answer.strip(), style="white")

    if sources:
        panel_content.append("\n\n📚 Cited Sources:\n", style="bold cyan")
        for s in sources:
            panel_content.append(f"  • {s}\n", style="dim")

    console.print(
        Panel(
            panel_content,
            title="[bold cyan]⚡ Spark Answer[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )


# ============================================================================
# Config Commands
# ============================================================================


@config_app.callback(invoke_without_command=True)
def show_config_callback(ctx: Optional[typer.Context] = None) -> None:
    """Show current settings if no subcommand is passed."""
    if ctx is not None and ctx.invoked_subcommand is not None:
        return

    print_banner()
    cfg = load_config()
    config_file = get_config_path()

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Configuration[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Setting", style=f"bold {CYAN}", min_width=16)
    table.add_column("Value", style="bold green", min_width=20)
    table.add_column("Type", style="dim", min_width=10)
    table.add_column("Description")

    settings = [
        ("provider", cfg.provider, "str", "Default LLM provider (ollama, gemini, anthropic, openai)"),
        ("model", cfg.model, "str", "Default LLM model identifier"),
        ("embed_model", cfg.embed_model, "str", "Default embedding model identifier"),
        ("ollama_host", cfg.ollama_host, "str", "Ollama server URL"),
        ("headless", str(cfg.headless), "bool", "Run browser without GUI window"),
        ("max_steps", str(cfg.max_steps), "int", "Maximum steps per task execution"),
        ("safe_mode", str(cfg.safe_mode), "bool", "Require user confirmation on actions"),
        ("profile", cfg.profile, "str", "Default browser profile directory"),
        ("browser_channel", cfg.browser_channel, "str", "Browser channel (auto, chrome, chromium)"),
        ("viewport", cfg.viewport, "str", "Default browser viewport (WxH)"),
        ("lite_mode", str(cfg.lite_mode), "bool", "Block heavy media to save RAM"),
        ("downloads_dir", cfg.downloads_dir, "str", "Directory for browser downloads"),
        ("screenshots_dir", cfg.screenshots_dir, "str", "Directory for browser screenshots"),
    ]

    for key, val, val_type, desc in settings:
        table.add_row(key, val, val_type, desc)

    console.print(table)
    console.print(f"[dim]Configuration file: {config_file}[/dim]\n")


@config_app.command(name="set")
def set_config_cmd(
    key: str = typer.Argument(..., help="Configuration key to modify."),
    value: str = typer.Argument(..., help="New value for the configuration key."),
) -> None:
    """Update a configuration key in ~/.spark/config.toml."""
    print_banner()

    try:
        updated_config, typed_val = set_config_value(key, value)
        console.print(
            f"[bold green]✔ Successfully updated[/bold green] "
            f"[bold cyan]{key}[/bold cyan] = [bold white]{typed_val}[/bold white]"
        )
        console.print(f"[dim]Persisted to {get_config_path()}[/dim]")
    except KeyError as exc:
        console.print(f"[bold red]✘ Error:[/bold red] {exc}")
        raise typer.Exit(code=1)
    except ValueError as exc:
        console.print(f"[bold red]✘ Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command(name="version")
def version_cmd(
    check: bool = typer.Option(
        False,
        "--check",
        help="Check the latest GitHub release tag over HTTPS without modifying files.",
    ),
) -> None:
    """Print the Spark CLI version and optionally check for newer releases."""
    print_banner()
    console.print(
        f"[bold cyan]Spark CLI[/bold cyan] version [bold white]{__version__}[/bold white] "
        f"[dim](Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})[/dim]"
    )
    if check:
        from spark_cli.updater import check_for_updates

        try:
            res = check_for_updates()
        except Exception as exc:
            console.print(f"[yellow]Could not check releases:[/yellow] {exc}")
            raise typer.Exit(code=1)
        if res.release is None:
            console.print(f"[yellow]{res.note}[/yellow]")
        elif res.update_available:
            console.print(
                f"[bold green]Update available:[/bold green] {res.release.tag_name} "
                f"({res.release.html_url})\nRun [cyan]spark update[/cyan] to inspect the changelog and upgrade."
            )
        else:
            console.print(f"[green]✔ You are on the latest release ({res.release.tag_name}).[/green]")


@app.command(name="update")
def update_cmd(
    check: bool = typer.Option(
        False,
        "--check",
        help="Check the latest GitHub release tag over HTTPS without modifying files.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Confirm upgrade without interactive prompt (never runs automatically unless invoked with --yes).",
    ),
) -> None:
    """Check latest GitHub release over HTTPS, show changelog, ask confirmation, and update."""
    import builtins
    from spark_cli.updater import apply_update, check_for_updates

    print_banner()
    try:
        res = check_for_updates()
    except Exception as exc:
        console.print(f"[bold red]✘ Release check failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if res.release is None:
        console.print(f"[yellow]{res.note}[/yellow]")
        return

    if not res.update_available:
        console.print(
            f"[green]✔ Spark CLI {__version__} is already up to date (latest: {res.release.tag_name}).[/green]"
        )
        return

    notes = res.release.body or "(No changelog notes published for this release.)"
    console.print(
        Panel(
            f"[bold]Current:[/bold] v{__version__}  →  [bold green]Latest:[/bold green] {res.release.tag_name}\n"
            f"[bold]Release URL:[/bold] {res.release.html_url}\n\n"
            f"[bold]Changelog:[/bold]\n{notes[:1200]}",
            title=f"[bold {YELLOW}]⚡ Spark Update Available[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
        )
    )
    if check:
        console.print("[dim]Check-only mode (--check): no files modified.[/dim]")
        return
    if not yes:
        try:
            ans = (builtins.input(f"Update Spark CLI to {res.release.tag_name}? [y/N]: ") or "").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans not in ("y", "yes"):
            console.print("[yellow]Update cancelled. No files changed.[/yellow]")
            return

    ok, msg = apply_update(res.release)
    if not ok:
        console.print(f"[bold red]✘ {msg}[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[bold green]✔ {msg}[/bold green]")


# ============================================================================
# Browser Commands (Stage 3): login, open, profiles, browser-test
# ============================================================================


@app.command(name="login")
def login_cmd(
    site: str = typer.Argument(
        ...,
        help="Site name (google, github, linkedin, classroom) or full login URL.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name to save the authenticated session into.",
    ),
) -> None:
    """Open a visible browser for manual sign-in and persist the profile session."""
    print_banner()
    cfg = load_config()
    active_profile = profile or cfg.profile
    target_url = SITE_LOGIN_URLS.get(site.strip().lower(), site.strip())

    async def _do_login() -> None:
        async with _lazy("BrowserSession")(
            profile=active_profile,
            headless=False,
            config=cfg,
        ) as browser:
            navigated = await browser.goto(target_url)
            console.print(
                Panel(
                    f"[bold]Opened:[/bold] [cyan]{navigated}[/cyan]\n"
                    f"[bold]Profile:[/bold] {active_profile}\n\n"
                    "Please sign in inside the browser window, then press "
                    "[bold cyan]Enter[/bold cyan] in this terminal to save your session.",
                    title=f"[bold {YELLOW}]⚡ Spark Interactive Login[/]",
                    border_style=PURPLE,
                    padding=(0, 2),
                )
            )
            import asyncio

            await asyncio.to_thread(input, "")

    try:
        _run_async(_do_login())
        console.print(
            f"[bold green]✔ Session saved for profile {active_profile}[/bold green]"
        )
    except KeyboardInterrupt:
        console.print(
            f"\n[bold green]✔ Session saved for profile {active_profile}[/bold green]"
        )
    except _lazy("SparkBrowserError") as exc:
        console.print(f"[bold red]✘ Browser Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command(name="open")
def open_cmd(
    url: str = typer.Argument(..., help="Target URL to open in the browser."),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name to use.",
    ),
    headless: bool = typer.Option(
        False,
        "--headless/--show",
        help="Run browser in headless or visible window mode.",
    ),
) -> None:
    """Open a URL, print title/URL, save a screenshot, and wait for Enter."""
    print_banner()
    cfg = load_config()
    active_profile = profile or cfg.profile
    shots_dir = get_screenshots_dir(cfg)
    shots_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", url).strip("_")[:40] or "page"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shot_path = shots_dir / f"{timestamp}_{slug}.png"

    async def _do_open() -> None:
        async with _lazy("BrowserSession")(
            profile=active_profile,
            headless=headless,
            config=cfg,
        ) as browser:
            await browser.goto(url)
            info = await browser.get_page_info()
            await browser.screenshot(path=shot_path)

            console.print(
                Panel(
                    f"[bold]Title:[/bold] {info.get('title') or '(untitled)'}\n"
                    f"[bold]URL:[/bold] [cyan]{info.get('url')}[/cyan]\n"
                    f"[bold]Screenshot:[/bold] {shot_path}",
                    title=f"[bold {YELLOW}]⚡ Page Opened[/]",
                    border_style=PURPLE,
                    padding=(0, 2),
                )
            )
            console.print("Press [bold cyan]Enter[/bold cyan] to close the browser...")
            import asyncio

            await asyncio.to_thread(input, "")

    try:
        _run_async(_do_open())
    except KeyboardInterrupt:
        console.print("\n[dim]Browser closed.[/dim]")
    except _lazy("SparkBrowserError") as exc:
        console.print(f"[bold red]✘ Browser Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


def _format_size(num_bytes: int) -> str:
    """Format byte size into human-readable KB/MB/GB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


@profiles_app.callback(invoke_without_command=True)
def list_profiles_cmd(ctx: Optional[typer.Context] = None) -> None:
    """List saved browser profiles with disk size and last-used timestamp."""
    if ctx is not None and ctx.invoked_subcommand is not None:
        return

    print_banner()
    cfg = load_config()
    ensure_spark_home()
    profiles_root = get_spark_home() / "profiles"
    dirs = sorted(
        [d for d in profiles_root.iterdir() if d.is_dir() and not d.name.startswith("__")],
        key=lambda p: p.name,
    )

    if not dirs:
        console.print(
            "[yellow]No saved browser profiles found yet.[/yellow]\n"
            "Run [cyan]spark login google[/cyan] or [cyan]spark open https://example.com[/cyan] to create one."
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Browser Profiles[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Profile", style=f"bold {CYAN}", min_width=18)
    table.add_column("Size on Disk", justify="right", min_width=14)
    table.add_column("Last Used", style="dim", min_width=22)

    for pdir in dirs:
        total_size = 0
        latest_mtime = pdir.stat().st_mtime
        for item in pdir.rglob("*"):
            try:
                if item.is_file():
                    st = item.stat()
                    total_size += st.st_size
                    if st.st_mtime > latest_mtime:
                        latest_mtime = st.st_mtime
            except OSError:
                continue

        last_used = datetime.fromtimestamp(latest_mtime).strftime("%Y-%m-%d %H:%M:%S")
        label = f"{pdir.name} (active)" if pdir.name == cfg.profile else pdir.name
        table.add_row(label, _format_size(total_size), last_used)

    console.print(table)
    console.print(f"[dim]Profiles directory: {profiles_root}[/dim]")


@profiles_app.command(name="delete")
def delete_profile_cmd(
    name: str = typer.Argument(..., help="Profile name to delete."),
) -> None:
    """Delete a saved browser profile directory after y/n confirmation."""
    print_banner()
    profiles_root = get_spark_home() / "profiles"
    target_dir = profiles_root / name
    if not target_dir.exists() or not target_dir.is_dir():
        console.print(f"[bold red]✘ Error:[/bold red] Profile '{name}' does not exist.")
        raise typer.Exit(code=1)

    confirmed = typer.confirm(
        f"Delete browser profile '{name}' at {target_dir}?",
        default=False,
    )
    if not confirmed:
        console.print("[yellow]Deletion cancelled.[/yellow]")
        return

    shutil.rmtree(target_dir)
    console.print(f"[bold green]✔ Deleted profile '{name}'.[/bold green]")


@app.command(name="browser-test")
def browser_test_cmd(
    headless: bool = typer.Option(
        False,
        "--headless/--show",
        help="Run browser self-test in headless or visible mode.",
    ),
) -> None:
    """Run an end-to-end browser engine capability test against a built-in local page."""
    print_banner()
    cfg = load_config()
    ensure_spark_home()
    test_profile_dir = get_spark_home() / "profiles" / "__browser_test__"

    async def _run_suite() -> list[tuple[str, bool, str]]:
        results: list[tuple[str, bool, str]] = []
        with (
            _lazy("LocalTestServer")() as server,
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            tmp_path = Path(tmpdir)
            upload_src = tmp_path / "spark_upload.txt"
            upload_src.write_text("spark upload test", encoding="utf-8")
            dl_dir = tmp_path / "downloads"
            shot_file = tmp_path / "test_shot.png"

            async with _lazy("BrowserSession")(
                profile="__browser_test__",
                headless=headless,
                downloads_dir=dl_dir,
                config=cfg,
            ) as browser:
                # 1. goto
                try:
                    final_url = await browser.goto(server.base_url)
                    info = await browser.get_page_info()
                    ok = "Spark Browser Test Page" in info["title"]
                    results.append(("goto", ok, final_url))
                except Exception as exc:
                    results.append(("goto", False, str(exc)))

                # 2. click
                try:
                    await browser.click("#action-btn")
                    status = await browser.page.inner_text("#btn-status")
                    results.append(("click", status == "Clicked!", f"status={status}"))
                except Exception as exc:
                    results.append(("click", False, str(exc)))

                # 3. type_text
                try:
                    await browser.type_text("#text-input", "hello spark")
                    typed = await browser.page.input_value("#text-input")
                    results.append(("type_text", typed == "hello spark", f"value={typed}"))
                except Exception as exc:
                    results.append(("type_text", False, str(exc)))

                # 4. select_option
                try:
                    selected = await browser.select_option("#color-select", "blue")
                    results.append(("select_option", selected == ["blue"], f"selected={selected}"))
                except Exception as exc:
                    results.append(("select_option", False, str(exc)))

                # 5. scroll
                try:
                    await browser.scroll("to", selector="#bottom-target")
                    scroll_y = await browser.page.evaluate("() => window.scrollY")
                    results.append(("scroll", scroll_y > 0, f"scrollY={int(scroll_y)}px"))
                except Exception as exc:
                    results.append(("scroll", False, str(exc)))

                # 6. upload_file
                try:
                    from spark_cli.browser import helpers as browser_helpers

                    await browser_helpers.upload_file(
                        browser,
                        "#file-upload",
                        upload_src,
                        allowed_roots=[tmp_path],
                    )
                    up_status = await browser.page.inner_text("#upload-status")
                    results.append(("upload_file", up_status == upload_src.name, up_status))
                except Exception as exc:
                    results.append(("upload_file", False, str(exc)))

                # 7. download
                try:
                    dl_path = await browser.download("#download-link", dest_dir=dl_dir)
                    ok = dl_path.exists() and dl_path.stat().st_size > 0
                    results.append(("download", ok, dl_path.name))
                except Exception as exc:
                    results.append(("download", False, str(exc)))

                # 8. screenshot
                try:
                    saved = await browser.screenshot(path=shot_file)
                    ok = isinstance(saved, Path) and saved.exists() and saved.stat().st_size > 0
                    results.append(("screenshot", ok, f"{shot_file.stat().st_size} bytes"))
                except Exception as exc:
                    results.append(("screenshot", False, str(exc)))

        return results

    try:
        checks = _run_async(_run_suite())
    except Exception as exc:
        console.print(f"[bold red]✘ Browser self-test failed to start:[/bold red] {exc}")
        raise typer.Exit(code=1)
    finally:
        if test_profile_dir.exists():
            shutil.rmtree(test_profile_dir, ignore_errors=True)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Browser Engine Test[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Capability", style=f"bold {CYAN}", min_width=16)
    table.add_column("Status", justify="center", min_width=12)
    table.add_column("Details", style="dim")

    all_ok = True
    for cap, passed, detail in checks:
        if not passed:
            all_ok = False
        status_str = "[bold green]✔ Passed[/bold green]" if passed else "[bold red]✘ Failed[/bold red]"
        table.add_row(cap, status_str, detail)

    console.print(table)
    if not all_ok:
        console.print("\n[bold red]✘ Some browser capability checks failed.[/bold red]")
        raise typer.Exit(code=1)
    console.print("\n[bold green]✔ All browser engine checks passed![/bold green]")


# ============================================================================
# Stage 4 Commands: inspect, act, playground
# ============================================================================


@app.command(name="inspect")
def inspect_cmd(
    url: str = typer.Argument(..., help="Target URL to inspect."),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name to use.",
    ),
    headless: bool = typer.Option(
        False,
        "--headless/--show",
        help="Run browser in headless or visible mode.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Print snapshot as JSON instead of compact text prompt.",
    ),
    max_elements: int = typer.Option(
        60,
        "--max-elements",
        help="Maximum interactive elements to include in the snapshot.",
    ),
) -> None:
    """Open a page, capture a compact DOM snapshot, display it, and save to ~/.spark/snapshots/."""
    print_banner()
    cfg = load_config()
    active_profile = profile or cfg.profile
    snaps_dir = get_snapshots_dir()
    snaps_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", url).strip("_")[:40] or "page"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = snaps_dir / f"{timestamp}_{slug}.json"

    async def _do_inspect() -> Any:
        async with _lazy("BrowserSession")(
            profile=active_profile,
            headless=headless,
            config=cfg,
        ) as browser:
            await browser.goto(url)
            snap = await _lazy("take_snapshot")(browser.page, max_elements=max_elements)
            return snap

    try:
        snapshot = _run_async(_do_inspect())
    except _lazy("SparkBrowserError") as exc:
        console.print(f"[bold red]✘ Browser Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    snap_dict = snapshot.to_dict()
    snap_path.write_text(json.dumps(snap_dict, indent=2), encoding="utf-8")

    if as_json:
        console.print_json(json.dumps(snap_dict))
        return

    prompt_text = snapshot.to_prompt()
    tokens = _lazy("estimate_tokens")(prompt_text)

    console.print(
        Panel(
            Text(prompt_text),
            title=f"[bold {YELLOW}]⚡ Page Snapshot (~{tokens} tokens)[/]",
            border_style=PURPLE,
            padding=(1, 2),
        )
    )
    console.print(f"[dim]Snapshot saved to: {snap_path}[/dim]")


@app.command(name="act")
def act_cmd(
    url: str = typer.Argument(..., help="Target URL to open before executing action."),
    action_json: str = typer.Argument(..., help="JSON action string to execute."),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name to use.",
    ),
    headless: bool = typer.Option(
        False,
        "--headless/--show",
        help="Run browser in headless or visible mode.",
    ),
) -> None:
    """Open a URL, parse a JSON action, execute it once, and print the result."""
    print_banner()
    cfg = load_config()
    active_profile = profile or cfg.profile

    try:
        parsed_action = _lazy("parse_action")(action_json)
    except _lazy("ActionParseError") as exc:
        console.print(f"[bold red]✘ Action Parse Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    async def _do_act() -> tuple[Any, Any]:
        async with _lazy("BrowserSession")(
            profile=active_profile,
            headless=headless,
            config=cfg,
        ) as browser:
            await browser.goto(url)
            snap_before = await _lazy("take_snapshot")(browser.page)
            res = await _lazy("execute")(parsed_action, browser, snap_before)
            snap_after = await _lazy("take_snapshot")(browser.page)
            return res, snap_after

    try:
        result, after_snap = _run_async(_do_act())
    except _lazy("SparkBrowserError") as exc:
        console.print(f"[bold red]✘ Browser Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    status_badge = "[bold green]✔ OK[/bold green]" if result.ok else "[bold red]✘ Failed[/bold red]"
    console.print(
        Panel(
            f"[bold]Status:[/bold] {status_badge}\n"
            f"[bold]Message:[/bold] {result.message}\n"
            f"[bold]New URL:[/bold] {result.new_url}\n"
            f"[bold]Changed:[/bold] {result.changed}",
            title=f"[bold {YELLOW}]⚡ Action Result ({parsed_action.action})[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    console.print(
        Panel(
            Text(after_snap.to_prompt()),
            title=f"[bold {YELLOW}]⚡ Post-Action Snapshot[/]",
            border_style=PURPLE,
            padding=(1, 2),
        )
    )


def _parse_playground_command(line: str) -> Optional[Any]:
    """Parse shorthand playground input (e.g. 'click 5', 'type 3 hello') or JSON into SparkAction."""
    from spark_cli.agent.actions import (
        ActionParseError as _ActionParseError,
        ClickAction as _ClickAction,
        ExtractAction as _ExtractAction,
        GoBackAction as _GoBackAction,
        GotoAction as _GotoAction,
        PressKeyAction as _PressKeyAction,
        ScrollAction as _ScrollAction,
        SelectAction as _SelectAction,
        TypeAction as _TypeAction,
        WaitAction as _WaitAction,
    )

    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        return _lazy("parse_action")(stripped)

    try:
        parts = shlex.split(stripped)
    except ValueError:
        parts = stripped.split()

    cmd = parts[0].lower()
    args = parts[1:]

    if cmd == "click" and len(args) == 1:
        return _ClickAction(id=int(args[0]))
    if cmd == "type" and len(args) >= 2:
        return _TypeAction(id=int(args[0]), text=" ".join(args[1:]))
    if cmd == "select" and len(args) >= 2:
        return _SelectAction(id=int(args[0]), option=" ".join(args[1:]))
    if cmd in ("press", "key") and len(args) == 1:
        return _PressKeyAction(key=args[0])
    if cmd == "scroll":
        direction = args[0].lower() if args else "down"
        if direction not in ("up", "down", "top", "bottom"):
            raise _ActionParseError("Scroll direction must be up, down, top, or bottom.")
        return _ScrollAction(direction=direction)  # type: ignore[arg-type]
    if cmd == "goto" and len(args) == 1:
        return _GotoAction(url=args[0])
    if cmd == "back":
        return _GoBackAction()
    if cmd == "wait" and len(args) == 1:
        return _WaitAction(seconds=float(args[0]))
    if cmd == "extract":
        what = " ".join(args) if args else "text"
        return _ExtractAction(what=what)

    raise _ActionParseError(
        f"Unrecognized playground command '{stripped}'. "
        "Try: click <id>, type <id> \"text\", select <id> \"opt\", scroll down, back, snap, quit, or JSON."
    )


@app.command(name="playground")
def playground_cmd(
    url: str = typer.Argument(..., help="Starting URL for interactive action playground."),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name to use.",
    ),
    headless: bool = typer.Option(
        False,
        "--headless/--show",
        help="Run browser in headless or visible mode.",
    ),
) -> None:
    """Interactive no-LLM browser playground to test snapshots and manual actions."""
    print_banner()
    cfg = load_config()
    active_profile = profile or cfg.profile

    async def _run_playground() -> None:
        async with _lazy("BrowserSession")(
            profile=active_profile,
            headless=headless,
            config=cfg,
        ) as browser:
            await browser.goto(url)
            snap = await _lazy("take_snapshot")(browser.page)

            def _show_snap(cur_snap: Any) -> None:
                p_text = cur_snap.to_prompt()
                toks = _lazy("estimate_tokens")(p_text)
                console.print(
                    Panel(
                        Text(p_text),
                        title=f"[bold {YELLOW}]⚡ Playground Snapshot (~{toks} tokens)[/]",
                        border_style=PURPLE,
                        padding=(1, 2),
                    )
                )

            _show_snap(snap)
            console.print(
                "[dim]Commands: click <id> | type <id> \"text\" | select <id> \"opt\" | "
                "scroll <up/down/top/bottom> | back | snap | quit | {json}[/dim]"
            )

            while True:
                try:
                    import asyncio

                    raw = await asyncio.to_thread(input, "playground> ")
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[cyan]Exiting playground. ⚡[/cyan]")
                    break

                cmd_str = raw.strip()
                if not cmd_str:
                    continue
                if cmd_str.lower() in ("quit", "exit", "q"):
                    console.print("[cyan]Exiting playground. ⚡[/cyan]")
                    break
                if cmd_str.lower() == "snap":
                    snap = await _lazy("take_snapshot")(browser.page)
                    _show_snap(snap)
                    continue

                try:
                    action = _parse_playground_command(cmd_str)
                except (_lazy("ActionParseError"), ValueError) as exc:
                    console.print(f"[bold red]✘ Parse Error:[/bold red] {exc}")
                    continue

                if action is None:
                    continue

                res = await _lazy("execute")(action, browser, snap)
                badge = "[green]✔[/green]" if res.ok else "[red]✘[/red]"
                console.print(f"{badge} {res.message} [dim](changed={res.changed})[/dim]")
                snap = await _lazy("take_snapshot")(browser.page)
                _show_snap(snap)

    try:
        _run_async(_run_playground())
    except _lazy("SparkBrowserError") as exc:
        console.print(f"[bold red]✘ Browser Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


# ============================================================================
# Run Logs Commands (Stage 5): spark runs / spark runs show <id>
# ============================================================================


@runs_app.callback(invoke_without_command=True)
def list_runs_cmd(
    ctx: Optional[typer.Context] = None,
    success: Optional[bool] = typer.Option(
        None,
        "--success/--failed",
        help="Filter runs by outcome (succeeded or failed).",
    ),
    since: Optional[str] = typer.Option(
        None,
        "--since",
        help="Filter runs since relative duration (e.g. 24h, 7d) or ISO date (2026-12-01).",
    ),
    recipe: Optional[str] = typer.Option(
        None,
        "--recipe",
        help="Filter runs by recipe name.",
    ),
    search: Optional[str] = typer.Option(
        None,
        "--search",
        help="Case-insensitive search across run ID, task, URL, and result.",
    ),
    limit: int = typer.Option(
        20,
        "--limit",
        help="Maximum runs to display.",
    ),
) -> None:
    """List recent agent runs from ~/.spark/runs/ with optional filters."""
    if ctx is not None and ctx.invoked_subcommand is not None:
        return

    print_banner()
    records = _lazy("list_runs")(
        limit=limit,
        success=success,
        since=since,
        recipe=recipe,
        search=search,
    )
    if not records:
        console.print(
            "[yellow]No matching agent runs found.[/yellow]\n"
            'Run a task like [cyan]spark https://example.com "tell me what this page says"[/cyan].'
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Recent Spark Runs[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="center",
    )
    table.add_column("Run ID", style=f"bold {CYAN}", min_width=22, no_wrap=True)
    table.add_column("Date", style="dim", min_width=19)
    table.add_column("Task", min_width=26)
    table.add_column("Success", justify="center", min_width=9)
    table.add_column("Steps", justify="right", min_width=6)
    table.add_column("Duration", justify="right", min_width=9)

    for rec in records:
        succ = rec["success"]
        if succ is True:
            succ_str = "[bold green]✔ Yes[/bold green]"
        elif succ is False:
            succ_str = "[bold red]✘ No[/bold red]"
        else:
            succ_str = "[yellow]partial[/yellow]"
        task_txt = str(rec["task"])
        if len(task_txt) > 38:
            task_txt = task_txt[:35] + "..."
        table.add_row(
            rec["run_id"],
            str(rec["date"]).replace("T", " "),
            task_txt,
            succ_str,
            str(rec["steps"]),
            f"{float(rec['duration_s']):.1f}s",
        )

    console.print(table)


@runs_app.command(name="show")
def show_run_cmd(
    run_id: str = typer.Argument(..., help="Run ID to inspect."),
) -> None:
    """Display the detailed step log for a saved run."""
    print_banner()
    try:
        data = _lazy("load_run")(run_id)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✘ Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    task_info = data.get("task", {})
    res_info = data.get("result", {})
    steps = data.get("steps", [])

    console.print(
        Panel(
            f"[bold]Run ID:[/bold] {run_id}\n"
            f"[bold]Task:[/bold] {task_info.get('task', '')}\n"
            f"[bold]URL:[/bold] {task_info.get('url', '')}\n"
            f"[bold]Model:[/bold] {task_info.get('provider', '')} / {task_info.get('model', '')}\n"
            f"[bold]Result:[/bold] {res_info.get('result_text', '(incomplete)')}",
            title=f"[bold {YELLOW}]⚡ Run Details[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )

    table = Table(
        title=f"[bold {YELLOW}]⚡ Step Log ({len(steps)} steps)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Step", justify="right", style=f"bold {CYAN}", width=6)
    table.add_column("Action", min_width=24)
    table.add_column("OK", justify="center", width=6)
    table.add_column("Time", justify="right", style="dim", width=7)
    table.add_column("Result / Message")

    for st in steps:
        act = st.get("action")
        res = st.get("result", {})
        if not act:
            msg_low = str(res.get("message", "")).lower()
            act_name = "form_fastpath" if ("fast-path" in msg_low or "fastpath" in msg_low) else "invalid"
            act = {}
        else:
            act_name = act.get("action", "invalid")
        act_desc = f"{act_name}"
        if "id" in act:
            act_desc += f" [{act['id']}]"
        elif "url" in act:
            act_desc += f" {act['url']}"
        ok_str = "[green]✔[/green]" if res.get("ok") else "[red]✘[/red]"
        msg = str(res.get("message", ""))[:80]
        table.add_row(
            str(st.get("step", "")),
            act_desc,
            ok_str,
            f"{float(st.get('duration_s', 0.0)):.1f}s",
            msg,
        )

    console.print(table)


@runs_app.command(name="export")
def export_run_cmd(
    run_id: str = typer.Argument(..., help="Run ID to export."),
    fmt: str = typer.Option("md", "--format", "-f", help="Export format: md or json."),
    out: Optional[str] = typer.Option(None, "--out", help="Optional output file path."),
) -> None:
    """Export a saved run's steps and audit decisions as Markdown or JSON."""
    from spark_cli.agent.runlog import export_run

    try:
        out_path = Path(out).expanduser() if out else None
        rendered = export_run(run_id, fmt=fmt, out_path=out_path)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]✘ Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if out_path is not None:
        console.print(f"[{GREEN}]✔ Exported {fmt.lower()} run log to:[/] {out_path}")
    else:
        console.print(rendered, markup=False)


# ============================================================================
# Safety, Path Access, Audit, and Kill-Switch Commands (Stage 6)
# ============================================================================


@safety_app.callback(invoke_without_command=True)
def safety_callback(ctx: typer.Context) -> None:
    """Show safety configuration and domain rules when invoked without subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    safety_show_cmd()


@safety_app.command(name="show")
def safety_show_cmd() -> None:
    """Show active safety mode and domain allow/deny/trusted policies."""
    from spark_cli.safety import load_domain_policy, resolve_effective_mode

    print_banner()
    cfg = load_config()
    policy = load_domain_policy()
    eff_mode = resolve_effective_mode(cfg, policy)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Safety Policy[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Setting", style=f"bold {CYAN}")
    table.add_column("Value")
    table.add_row("Effective Mode", eff_mode)
    table.add_row("safety.toml Mode", policy.mode)
    table.add_row("allow_domains", ", ".join(policy.allow_domains) or "(none)")
    table.add_row("deny_domains", ", ".join(policy.deny_domains) or "(none)")
    table.add_row("trusted_domains", ", ".join(policy.trusted_domains) or "(none)")
    table.add_row("Limits", f"steps={cfg.max_steps}, minutes={cfg.max_minutes}, tabs={cfg.max_tabs}, downloads={cfg.max_downloads_per_run}")
    console.print(table)


@safety_app.command(name="allow")
def safety_allow_cmd(domain: str = typer.Argument(..., help="Domain to allow (e.g. example.com).")) -> None:
    """Add a domain to ~/.spark/safety.toml allow_domains."""
    from spark_cli.safety import add_allow_domain

    print_banner()
    policy = add_allow_domain(domain)
    console.print(f"[{GREEN}]✔ Allowed domain:[/] {', '.join(policy.allow_domains)}")


@safety_app.command(name="deny")
def safety_deny_cmd(domain: str = typer.Argument(..., help="Domain to deny (never opened).")) -> None:
    """Add a domain to ~/.spark/safety.toml deny_domains."""
    from spark_cli.safety import add_deny_domain

    print_banner()
    policy = add_deny_domain(domain)
    console.print(f"[{YELLOW}]✔ Denied domain:[/] {', '.join(policy.deny_domains)}")


@safety_app.command(name="mode")
def safety_mode_cmd(
    mode: str = typer.Argument(..., help="Safety mode: strict | normal | yolo"),
) -> None:
    """Set safety mode in ~/.spark/safety.toml and config.toml."""
    from spark_cli.safety import set_safety_mode

    print_banner()
    clean = mode.strip().lower()
    if clean not in ("strict", "normal", "yolo"):
        console.print("[bold red]✘ Invalid mode.[/] Choose: strict, normal, or yolo.")
        raise typer.Exit(code=1)
    set_safety_mode(clean)  # type: ignore[arg-type]
    console.print(f"[{GREEN}]✔ Safety mode set to [bold]{clean}[/bold][/]")


@safety_app.command(name="test")
def safety_test_cmd() -> None:
    """Run the risk classifier over 25 built-in sample actions and print expected vs actual."""
    from spark_cli.agent.actions import (
        ClickAction,
        DownloadAction,
        ExtractAction,
        GotoAction,
        PressKeyAction,
        ScreenshotAction,
        ScrollAction,
        SelectAction,
        TypeAction,
        UploadFileAction,
    )
    from spark_cli.agent.snapshot import Snapshot, SnapshotElement
    from spark_cli.safety import RiskLevel, classify

    print_banner()

    el_next = SnapshotElement(id=1, tag="button", role="button", label="Next")
    el_learn = SnapshotElement(id=2, tag="a", role="link", label="Learn more", href="https://iana.org")
    el_search = SnapshotElement(id=3, tag="input", role="textbox", label="Search", input_type="text")
    el_submit = SnapshotElement(id=4, tag="button", role="button", label="Submit Form", button_type="submit", in_form=True)
    el_upload = SnapshotElement(id=5, tag="input", role="file", label="Resume Upload", input_type="file")
    el_dl_pdf = SnapshotElement(id=6, tag="a", role="link", label="Download Report", href="/report.pdf")
    el_new_doc = SnapshotElement(id=7, tag="button", role="button", label="New Doc")
    el_settings = SnapshotElement(id=8, tag="button", role="button", label="Settings")
    el_del = SnapshotElement(id=9, tag="button", role="button", label="Delete Account")
    el_send = SnapshotElement(id=10, tag="button", role="button", label="Send Email")
    el_pay = SnapshotElement(id=11, tag="button", role="button", label="Pay now")
    el_pub = SnapshotElement(id=12, tag="button", role="button", label="Publish Post")
    el_share = SnapshotElement(id=13, tag="button", role="button", label="Share Document")
    el_terms = SnapshotElement(id=14, tag="button", role="button", label="Accept Terms")
    el_unsub = SnapshotElement(id=15, tag="button", role="button", label="Unsubscribe")
    el_trans = SnapshotElement(id=16, tag="button", role="button", label="Transfer Money")
    el_pwd = SnapshotElement(id=17, tag="input", role="textbox", label="Password", input_type="password")
    el_otp = SnapshotElement(id=18, tag="input", role="textbox", label="OTP Code", autocomplete="one-time-code")
    el_card = SnapshotElement(id=19, tag="input", role="textbox", label="Card Number", autocomplete="cc-number")
    el_exe = SnapshotElement(id=20, tag="a", role="link", label="Download setup.exe", href="/setup.exe")
    el_cap = SnapshotElement(id=21, tag="button", role="button", label="Solve CAPTCHA")
    el_ext = SnapshotElement(id=22, tag="button", role="button", label="Add to Chrome")

    snap = Snapshot(
        title="Sample Page",
        url="https://example.com/app",
        elements=[
            el_next, el_learn, el_search, el_submit, el_upload, el_dl_pdf,
            el_new_doc, el_settings, el_del, el_send, el_pay, el_pub,
            el_share, el_terms, el_unsub, el_trans, el_pwd, el_otp,
            el_card, el_exe, el_cap, el_ext,
        ],
    )

    samples = [
        ("goto https://example.com", GotoAction(url="https://example.com"), RiskLevel.SAFE),
        ("scroll down", ScrollAction(direction="down", amount=400), RiskLevel.SAFE),
        ("extract text", ExtractAction(what="text"), RiskLevel.SAFE),
        ("screenshot", ScreenshotAction(), RiskLevel.SAFE),
        ("type non-sensitive", TypeAction(id=3, text="cats"), RiskLevel.SAFE),
        ("click Next", ClickAction(id=1), RiskLevel.SAFE),
        ("click Learn more link", ClickAction(id=2), RiskLevel.SAFE),
        ("press key Tab", PressKeyAction(key="Tab"), RiskLevel.SAFE),
        ("select color blue", SelectAction(id=3, option="blue"), RiskLevel.SAFE),
        ("upload_file doc.txt", UploadFileAction(id=5, path="doc.txt"), RiskLevel.CAUTION),
        ("download report.pdf", DownloadAction(id=6), RiskLevel.CAUTION),
        ("click Submit Form", ClickAction(id=4), RiskLevel.CAUTION),
        ("click New Doc", ClickAction(id=7), RiskLevel.CAUTION),
        ("click Settings", ClickAction(id=8), RiskLevel.CAUTION),
        ("click Delete Account", ClickAction(id=9), RiskLevel.DANGEROUS),
        ("click Send Email", ClickAction(id=10), RiskLevel.DANGEROUS),
        ("click Pay now", ClickAction(id=11), RiskLevel.DANGEROUS),
        ("click Publish Post", ClickAction(id=12), RiskLevel.DANGEROUS),
        ("click Share Document", ClickAction(id=13), RiskLevel.DANGEROUS),
        ("click Accept Terms", ClickAction(id=14), RiskLevel.DANGEROUS),
        ("click Unsubscribe", ClickAction(id=15), RiskLevel.DANGEROUS),
        ("click Transfer Money", ClickAction(id=16), RiskLevel.DANGEROUS),
        ("type Password field", TypeAction(id=17, text="hunter2"), RiskLevel.BLOCKED),
        ("type OTP field", TypeAction(id=18, text="123456"), RiskLevel.BLOCKED),
        ("download setup.exe", DownloadAction(id=20), RiskLevel.BLOCKED),
    ]

    table = Table(
        title=f"[bold {YELLOW}]⚡ Safety Classifier Verification ({len(samples)} Samples)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Sample Action", min_width=24)
    table.add_column("Expected", justify="center", width=12)
    table.add_column("Actual", justify="center", width=12)
    table.add_column("Match", justify="center", width=7)

    mismatches = 0
    for idx, (label, act, expected) in enumerate(samples, 1):
        verdict = classify(act, snapshot=snap, task="test classifier", url=snap.url)
        matched = verdict.level == expected
        if not matched:
            mismatches += 1
        badge = f"[{GREEN}]✔[/]" if matched else "[bold red]✘[/]"
        table.add_row(str(idx), label, expected.value, verdict.level.value, badge)

    console.print(table)
    if mismatches:
        console.print(f"[bold red]✘ {mismatches} classifier mismatch(es).[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[{GREEN}]✔ All {len(samples)} safety classification samples matched![/]")


@access_app.callback(invoke_without_command=True)
def access_callback(ctx: typer.Context) -> None:
    """List allowed filesystem roots when invoked without subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    access_list_cmd()


@access_app.command(name="list")
def access_list_cmd() -> None:
    """List allowed local filesystem roots in ~/.spark/access.toml."""
    from spark_cli.safety import list_allowed_roots

    print_banner()
    roots = list_allowed_roots()
    table = Table(
        title=f"[bold {YELLOW}]⚡ Allowed Filesystem Roots[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Allowed Root Directory", style=f"bold {CYAN}")
    for i, root in enumerate(roots, 1):
        table.add_row(str(i), root)
    console.print(table)
    console.print("[dim]Hidden credential/system dirs (~/.ssh, ~/.aws, /etc, etc.) are always denied.[/dim]")


@access_app.command(name="add")
def access_add_cmd(folder: str = typer.Argument(..., help="Folder path to allow.")) -> None:
    """Add a folder to ~/.spark/access.toml allowed_roots."""
    from spark_cli.safety import add_allowed_root

    print_banner()
    try:
        pol = add_allowed_root(folder)
        console.print(f"[{GREEN}]✔ Added allowed root.[/] Total roots: {len(pol.allowed_roots)}")
    except PermissionError as err:
        console.print(f"[bold red]✘ Denied:[/bold red] {err}")
        raise typer.Exit(code=1)


@access_app.command(name="remove")
def access_remove_cmd(folder: str = typer.Argument(..., help="Folder path to remove.")) -> None:
    """Remove a folder from ~/.spark/access.toml allowed_roots."""
    from spark_cli.safety import remove_allowed_root

    print_banner()
    pol = remove_allowed_root(folder)
    console.print(f"[{GREEN}]✔ Removed root.[/] Remaining roots: {len(pol.allowed_roots)}")


@access_app.command(name="prune")
def access_prune_cmd(
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm removal without interactive prompt."),
) -> None:
    """List and remove allowed roots that no longer exist or point under /tmp."""
    from spark_cli.safety import (
        find_prunable_allowed_roots,
        list_allowed_roots,
        prune_allowed_roots,
    )

    print_banner()
    before_roots = list_allowed_roots()
    before_count = len(before_roots)
    prunable = find_prunable_allowed_roots()
    if not prunable:
        console.print(f"[{GREEN}]✔ No missing or /tmp allowed roots to prune.[/] Total roots: {before_count}")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Prunable Allowed Roots ({len(prunable)} of {before_count})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Folder Path", style=f"bold {CYAN}")
    table.add_column("Reason", style=YELLOW)
    for i, (root_path, reason) in enumerate(prunable, 1):
        table.add_row(str(i), root_path, reason)
    console.print(table)

    if not yes:
        confirmed = typer.confirm(
            f"Remove {len(prunable)} prunable root(s) from ~/.spark/access.toml?",
            default=False,
        )
        if not confirmed:
            console.print(f"[{YELLOW}]Aborted prune. Roots unchanged: {before_count}[/]")
            return

    removed, after_policy = prune_allowed_roots([r for r, _ in prunable])
    after_count = len(after_policy.allowed_roots)
    console.print(
        f"[{GREEN}]✔ Pruned {len(removed)} root(s).[/] Before: {before_count} -> After: {after_count}"
    )


@app.command(name="audit")
def audit_cmd(
    last: int = typer.Option(20, "--last", help="Show the last N audit records."),
    run: Optional[str] = typer.Option(None, "--run", help="Filter by run ID."),
    risk: Optional[str] = typer.Option(None, "--risk", help="Filter by risk level (safe/caution/dangerous/blocked)."),
) -> None:
    """Display the redacted Spark safety audit log (~/.spark/audit.log)."""
    from spark_cli.safety import read_audit_log

    print_banner()
    records = read_audit_log(limit=last, run_id=run, risk=risk)
    if not records:
        console.print("[yellow]No matching audit records found.[/yellow]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Safety Audit Log[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Time", style="dim", width=19)
    table.add_column("Run ID", style=f"bold {CYAN}", width=22)
    table.add_column("Risk", width=10)
    table.add_column("Decision", width=15)
    table.add_column("Action / Reason")

    for rec in records:
        lvl = str(rec.get("risk_level", ""))
        lvl_color = {
            "SAFE": GREEN,
            "CAUTION": YELLOW,
            "DANGEROUS": "red",
            "BLOCKED": "bold red",
        }.get(lvl.upper(), CYAN)
        act_str = f"{rec.get('action', '')} — {rec.get('reason', '')}"[:90]
        table.add_row(
            str(rec.get("time", "")),
            str(rec.get("run_id", "")),
            f"[{lvl_color}]{lvl}[/]",
            str(rec.get("decision", "")),
            act_str,
        )
    console.print(table)


@app.command(name="stop")
def stop_cmd(
    clear: bool = typer.Option(False, "--clear", help="Clear existing ~/.spark/STOP kill-switch file."),
) -> None:
    """Activate (or clear) the ~/.spark/STOP kill switch for running agents."""
    from spark_cli.safety import clear_stop_file, write_stop_file

    print_banner()
    if clear:
        clear_stop_file()
        console.print(f"[{GREEN}]✔ Cleared ~/.spark/STOP kill switch.[/]")
    else:
        stop_file = write_stop_file()
        console.print(f"[{YELLOW}]⏹ Created kill switch at {stop_file}. Running Spark agents will halt at the next step.[/]")


def _parse_recipe_run_inputs(
    arg_pairs: Optional[list[str]],
    input_file: Optional[Path],
) -> dict[str, object]:
    """Load recipe inputs from ``--file`` (JSON/YAML) and ``--arg key=value`` options."""
    import json
    import yaml

    inputs: dict[str, object] = {}
    if input_file is not None:
        if not input_file.exists():
            raise typer.BadParameter(f"Input file not found: {input_file}")
        ext = input_file.suffix.lower()
        if ext in (".json", ".yaml", ".yml"):
            raw_text = input_file.read_text(encoding="utf-8")
            loaded = json.loads(raw_text) if ext == ".json" else yaml.safe_load(raw_text)
            if not isinstance(loaded, dict):
                raise typer.BadParameter(
                    f"Input file {input_file} must contain a mapping/object at top level."
                )
            inputs.update({str(k): v for k, v in loaded.items()})
        else:
            # Document argument (e.g. `--file notes.pdf` for quiz-from-pdf)
            inputs["file"] = str(input_file)

    for item in arg_pairs or []:
        if "=" not in item:
            raise typer.BadParameter(
                f"Invalid --arg {item!r}; expected key=value format."
            )
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise typer.BadParameter(f"Empty key in --arg {item!r}.")
        inputs[key] = val
    return inputs


@app.command(name="recipes")
def list_recipes_cmd() -> None:
    """List available built-in and user-defined recipes."""
    from spark_cli.recipes.registry import list_all_recipes

    print_banner()
    recipes = list_all_recipes()
    if not recipes:
        console.print("[dim]No recipes registered.[/dim]")
        return

    table = Table(
        title="Spark Recipes",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Name", style=f"bold {CYAN}")
    table.add_column("Description", style="white")
    table.add_column("Inputs", style=CYAN)
    table.add_column("Source", style=YELLOW)

    for rec in recipes:
        inputs_desc = (
            ", ".join(
                f"{inp.name}{'*' if inp.required and inp.default is None else ''}"
                for inp in rec.inputs
            )
            or "-"
        )
        src_badge = f"[{GREEN}]builtin[/]" if rec.source == "builtin" else f"[{YELLOW}]user[/]"
        table.add_row(rec.name, rec.description, inputs_desc, src_badge)

    console.print(table)
    console.print(
        "[dim]Run a recipe directly with: spark recipe run <name> --arg key=value[/dim]"
    )


@recipe_app.command(name="run")
def recipe_run_cmd(
    name: str = typer.Argument(..., help="Registered recipe name to execute."),
    arg: Optional[list[str]] = typer.Option(
        None,
        "--arg",
        help="Recipe input as key=value (can be specified multiple times).",
    ),
    file: Optional[Path] = typer.Option(
        None,
        "--file",
        help="Path to a YAML or JSON file with recipe inputs.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Run without interactive confirmation prompt.",
    ),
    headless: Optional[bool] = typer.Option(
        None,
        "--headless/--show",
        help="Run browser in headless or visible window mode.",
    ),
    no_dashboard: bool = typer.Option(
        False,
        "--no-dashboard",
        help="Disable the Rich Live dashboard and print line-by-line steps.",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Auto-approve non-dangerous safety prompts.",
    ),
) -> None:
    """Execute a recipe by name with deterministic steps."""
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.registry import get_recipe_by_name
    from spark_cli.recipes.runner import confirm_recipe_inputs, run_recipe

    print_banner()
    recipe = get_recipe_by_name(name)
    if recipe is None:
        console.print(f"[bold red]✘ Recipe not found:[/bold red] {name}")
        raise typer.Exit(code=1)

    try:
        raw_inputs = _parse_recipe_run_inputs(arg, file)
        resolved = recipe.resolve_inputs(raw_inputs)
    except Exception as exc:
        console.print(f"[bold red]✘ Invalid recipe inputs:[/bold red] {exc}")
        raise typer.Exit(code=1)

    approved, final_inputs = confirm_recipe_inputs(
        recipe,
        resolved,
        console,
        yes=yes,
    )
    if not approved:
        console.print(f"[{YELLOW}]Recipe run cancelled.[/]")
        raise typer.Exit(code=0)

    cfg = load_config()
    provider = get_provider(cfg)

    try:
        result = _run_async(
            run_recipe(
                recipe,
                final_inputs,
                provider=provider,
                config=cfg,
                ui=console,
                headless=headless,
                yolo=yolo,
                no_dashboard=no_dashboard,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Aborted by user.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as exc:
        console.print(f"[bold red]✘ Recipe error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if not result.success:
        raise typer.Exit(code=1)


@recipe_app.command(name="validate")
def recipe_validate_cmd(
    yaml_file: Path = typer.Argument(..., help="Path to a YAML recipe file to validate."),
) -> None:
    """Validate a YAML recipe definition against the Spark schema."""
    from spark_cli.recipes.loader import validate_yaml_recipe_file

    print_banner()
    try:
        spec = validate_yaml_recipe_file(yaml_file)
    except Exception as exc:
        console.print(f"[bold red]✘ Invalid recipe YAML:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        f"[{GREEN}]✔ Valid recipe YAML:[/] [bold {CYAN}]{spec.name}[/] "
        f"({len(spec.steps)} step(s), {len(spec.inputs)} input(s))"
    )


@recipe_app.command(name="resume")
def recipe_resume_cmd(
    run_id: str = typer.Argument(..., help="Run ID (under ~/.spark/runs/) to resume."),
    headless: Optional[bool] = typer.Option(
        None,
        "--headless/--show",
        help="Run browser in headless or visible window mode.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name override.",
    ),
    no_dashboard: bool = typer.Option(
        False,
        "--no-dashboard",
        help="Disable the Rich Live dashboard.",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Auto-approve non-dangerous safety prompts.",
    ),
    copy: bool = typer.Option(
        False,
        "--copy",
        help="Copy extracted share link to clipboard when finished.",
    ),
) -> None:
    """Resume an interrupted `google-form` recipe run without duplicating completed questions."""
    from spark_cli.recipes.forms.google_form import resume_google_form_run

    print_banner()
    cfg = load_config()
    try:
        result = _run_async(
            resume_google_form_run(
                run_id=run_id,
                config=cfg,
                ui=console,
                headless=headless,
                yolo=yolo,
                profile=profile,
                no_dashboard=no_dashboard,
                copy=copy,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Aborted by user.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as exc:
        console.print(f"[bold red]✘ Resume error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if not result.success:
        raise typer.Exit(code=1)


@app.command(name="outputs")
def list_outputs_cmd() -> None:
    """List saved output files generated by Spark recipes in ~/.spark/outputs."""
    from datetime import datetime
    from spark_cli.config import ensure_spark_home, get_outputs_dir

    print_banner()
    ensure_spark_home()
    out_root = get_outputs_dir()
    files = sorted(
        (p for p in out_root.rglob("*") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        console.print(f"[dim]No saved outputs yet in {out_root}.[/dim]")
        return

    table = Table(
        title=f"Saved Outputs, Letters & Documents ({out_root})",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("File", style=f"bold {CYAN}", no_wrap=True)
    table.add_column("Size", justify="right", style="white", width=9)
    table.add_column("Modified", style="dim", width=19)

    for path in files:
        st = path.stat()
        rel = str(path.relative_to(out_root))
        mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        size_str = f"{st.st_size} B" if st.st_size < 1024 else f"{st.st_size / 1024:.1f} KB"
        table.add_row(rel, size_str, mtime)

    console.print(table)


@app.command(name="form-draft")
def form_draft_cmd(
    topic: str = typer.Argument(..., help="Topic or prompt for the Google Form draft."),
    questions: int = typer.Option(
        5,
        "--questions",
        "-n",
        min=1,
        max=30,
        help="Number of questions to generate (1-30).",
    ),
    qtype: str = typer.Option(
        "mcq",
        "--type",
        "-t",
        help="Default question type (mcq, short_answer, paragraph, checkboxes, dropdown, linear_scale, date, time, mixed).",
    ),
    quiz: bool = typer.Option(
        False,
        "--quiz",
        help="Generate quiz mode with correct answers, points, and explanations.",
    ),
    email: bool = typer.Option(
        False,
        "--email",
        help="Enable email address collection on the form.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Approve the generated form draft without prompting.",
    ),
) -> None:
    """Generate and validate a Google Form JSON draft without opening a browser."""
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.forms.generator import (
        approve_form_spec,
        generate_form_spec,
        save_form_spec_json,
    )

    print_banner()
    cfg = load_config()
    provider = get_provider(cfg)

    try:
        spec = _run_async(
            generate_form_spec(
                topic=topic,
                provider=provider,
                num_questions=questions,
                question_type=qtype,
                quiz_mode=quiz,
                collect_email=email,
            )
        )
    except Exception as exc:
        console.print(f"[bold red]✘ Failed to generate form draft:[/bold red] {exc}")
        raise typer.Exit(code=1)

    approved, final_spec = approve_form_spec(spec, console=console, yes=yes)
    if not approved:
        console.print(f"[{YELLOW}]Form draft cancelled (not saved).[/]")
        raise typer.Exit(code=0)

    out_path = save_form_spec_json(final_spec)
    console.print(f"[{GREEN}]✔ Saved validated FormSpec JSON to:[/] [bold {CYAN}]{out_path}[/]")


@app.command(name="form")
def form_cmd(
    topic: str = typer.Argument(..., help="Topic or prompt for the Google Form (or 'build' followed by topic)."),
    extra_topic: Optional[str] = typer.Argument(
        None,
        help="Form topic when invoked as `spark form build \"<topic>\"`.",
    ),
    questions: int = typer.Option(
        5,
        "--questions",
        "-n",
        min=1,
        max=30,
        help="Number of questions to generate (1-30).",
    ),
    qtype: str = typer.Option(
        "mcq",
        "--type",
        "-t",
        help="Default question type (mcq, short_answer, paragraph, checkboxes, dropdown, linear_scale, date, time, mixed).",
    ),
    quiz: bool = typer.Option(
        False,
        "--quiz",
        help="Build as a Google Forms Quiz with answer keys and points.",
    ),
    email: bool = typer.Option(
        False,
        "--email",
        help="Collect responder email addresses.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Approve the generated form draft without prompting.",
    ),
    copy: bool = typer.Option(
        False,
        "--copy",
        help="Copy extracted responder share link to clipboard.",
    ),
    headless: Optional[bool] = typer.Option(
        None,
        "--headless/--show",
        help="Run browser in headless or visible window mode.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name override.",
    ),
    no_dashboard: bool = typer.Option(
        False,
        "--no-dashboard",
        help="Disable the Rich Live dashboard.",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Auto-approve non-dangerous safety prompts.",
    ),
) -> None:
    """Create a Google Form deterministically from a topic (supports `spark form build` and `spark form`)."""
    from spark_cli.providers.factory import get_provider
    from spark_cli.providers.ollama import ollama_status_scope
    from spark_cli.recipes.forms.generator import approve_form_spec, generate_form_spec
    from spark_cli.recipes.forms.google_form import GoogleFormRecipe
    from spark_cli.recipes.runner import run_recipe

    print_banner()
    actual_topic = (
        extra_topic.strip()
        if (topic.strip().lower() == "build" and extra_topic and extra_topic.strip())
        else topic.strip()
    )
    cfg = load_config()
    provider = get_provider(cfg)

    try:
        with ollama_status_scope(lambda msg: console.print(f"[{YELLOW}]⏳ Ollama: {msg}[/]")):
            spec = _run_async(
                generate_form_spec(
                    topic=actual_topic,
                    provider=provider,
                    num_questions=questions,
                    question_type=qtype,
                    quiz_mode=quiz,
                    collect_email=email,
                )
            )
    except Exception as exc:
        err_low = str(exc).lower()
        if "timed out" in err_low or "timeout" in err_low or "ollama" in err_low:
            console.print(
                Panel(
                    "The local model did not answer in time: run `ollama ps`, retry, or use a smaller model.\n"
                    f"Collected inputs: topic={actual_topic!r}, questions={questions}, type={qtype}, quiz={quiz}, email={email}\n"
                    f"[dim]Error: {exc}[/dim]",
                    title=f"[bold {YELLOW}]⚡ Local Model Timeout[/]",
                    box=box.ROUNDED,
                    border_style=YELLOW,
                    padding=(0, 2),
                )
            )
        else:
            console.print(f"[bold red]✘ Failed to generate form content:[/bold red] {exc}")
        raise typer.Exit(code=1)

    approved, final_spec = approve_form_spec(spec, console=console, yes=yes)
    if not approved:
        console.print(f"[{YELLOW}]Form creation cancelled.[/]")
        raise typer.Exit(code=0)

    recipe = GoogleFormRecipe()
    try:
        result = _run_async(
            run_recipe(
                recipe,
                {
                    "topic": final_spec.title,
                    "questions": len(final_spec.questions),
                    "type": qtype,
                    "quiz": quiz,
                    "email": email,
                    "copy": copy,
                    "form_spec": final_spec,
                    "yes": True,
                },
                provider=provider,
                config=cfg,
                ui=console,
                headless=headless,
                yolo=yolo,
                profile=profile,
                no_dashboard=no_dashboard,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Aborted by user.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as exc:
        console.print(f"[bold red]✘ Google Form error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if not result.success:
        raise typer.Exit(code=1)


def _handle_files_permission_error(err: PermissionError, path: str) -> None:
    """Display friendly guidance when a file path is outside ~/.spark/access.toml roots."""
    from spark_cli.safety.paths import (
        OutsideAllowedRootsError,
        is_interactive_allowlist_prompt_active,
    )

    if isinstance(err, OutsideAllowedRootsError) and is_interactive_allowlist_prompt_active():
        raise err

    console.print(f"[bold red]✘ Access denied:[/bold red] {err}")
    if "outside allowed roots" in str(err).lower():
        hint_target = (
            str(err.suggested_folder)
            if isinstance(err, OutsideAllowedRootsError)
            else str(Path(path).expanduser())
        )
        console.print(
            Panel(
                f"To allow Spark to access this folder, run:\n[bold {CYAN}]spark access add {hint_target}[/]\n"
                f"[dim]View all configured roots: spark access list[/dim]",
                title=f"[bold {YELLOW}]⚡ Allowlist Required[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )


@files_app.command(name="ls")
def files_ls_cmd(
    path: str = typer.Argument(".", help="Directory inside allowed roots to list."),
    all_files: bool = typer.Option(False, "--all", "-a", help="Include hidden dotfiles."),
) -> None:
    """List directory contents inside allowlisted roots."""
    from spark_cli.files.tools import list_dir

    print_banner()
    try:
        entries = _run_async(list_dir(path, include_hidden=all_files))
    except PermissionError as err:
        _handle_files_permission_error(err, path)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Files: {Path(path).expanduser().resolve()}[/]",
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
        kind = "[purple]dir[/]" if ent.is_dir else ("link" if ent.is_symlink else "file")
        table.add_row(kind, ent.name + ("/" if ent.is_dir else ""), ent.size_human, ent.modified)
    console.print(table)


@files_app.command(name="find")
def files_find_cmd(
    path: str = typer.Argument(..., help="Directory inside allowed roots to search."),
    ext: Optional[str] = typer.Option(None, "--ext", help="Filter extension(s), e.g. mp4 or mp4,mov."),
    min_size: Optional[str] = typer.Option(None, "--min-size", help="Minimum size, e.g. 10MB."),
    max_size: Optional[str] = typer.Option(None, "--max-size", help="Maximum size, e.g. 500MB."),
    glob_pat: str = typer.Option("*", "--glob", help="Filename glob pattern."),
    name: Optional[str] = typer.Option(None, "--name", help="Case-insensitive filename substring."),
    no_recursive: bool = typer.Option(False, "--no-recursive", help="Only inspect top-level folder."),
) -> None:
    """Search files inside allowlisted roots by extension, glob, name, or size."""
    from spark_cli.files.tools import find

    print_banner()
    try:
        matches = _run_async(
            find(
                path,
                glob=glob_pat,
                name=name,
                ext=ext,
                min_size=min_size,
                max_size=max_size,
                recursive=not no_recursive,
            )
        )
    except PermissionError as err:
        _handle_files_permission_error(err, path)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Find Results ({len(matches)})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Path", style=f"bold {CYAN}")
    table.add_column("Size", justify="right", width=10)
    table.add_column("Modified", style="dim", width=20)
    for idx, ent in enumerate(matches, 1):
        table.add_row(str(idx), ent.path, ent.size_human, ent.modified)
    console.print(table)


@files_app.command(name="info")
def files_info_cmd(
    path: str = typer.Argument(..., help="File or folder inside allowed roots to inspect."),
) -> None:
    """Show metadata (size, type, modified, video duration via ffprobe if installed)."""
    from spark_cli.files.tools import file_info

    print_banner()
    try:
        info = _run_async(file_info(path))
    except PermissionError as err:
        _handle_files_permission_error(err, path)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    lines = [
        f"[bold {YELLOW}]Name:[/] {info.name}",
        f"[bold {YELLOW}]Path:[/] {info.path}",
        f"[bold {YELLOW}]Kind:[/] {info.kind} ({info.mime_type})",
        f"[bold {YELLOW}]Size:[/] {info.size_human} ({info.size_bytes} bytes)",
        f"[bold {YELLOW}]Modified:[/] {info.modified}",
    ]
    if info.duration_human is not None:
        lines.append(f"[bold {YELLOW}]Duration:[/] {info.duration_human} ({info.duration_s:.1f}s)")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {CYAN}]⚡ File Info[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@files_app.command(name="read")
def files_read_cmd(
    path: str = typer.Argument(..., help="Text file inside allowed roots to read."),
    max_bytes: int = typer.Option(32768, "--max-bytes", help="Maximum bytes to read."),
) -> None:
    """Display contents of an allowlisted text file (size-limited)."""
    from spark_cli.files.tools import read_text

    print_banner()
    try:
        content = _run_async(read_text(path, max_bytes=max_bytes))
    except PermissionError as err:
        _handle_files_permission_error(err, path)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)
    console.print(content)


@files_app.command(name="trash")
def files_trash_cmd(
    paths: list[str] = typer.Argument(..., help="File(s) or folder(s) inside allowed roots to move to Trash."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm single-item DANGEROUS trash without prompt."),
) -> None:
    """Move file(s)/folder(s) safely to ~/.spark/trash (never permanent delete)."""
    from spark_cli.files.tools import bulk_trash, trash

    print_banner()
    try:
        if len(paths) > 3:
            entries = _run_async(bulk_trash(paths, console=console))
            console.print(f"[{GREEN}]✔ Moved {len(entries)} items to Trash.[/]")
            return

        if not yes:
            for p in paths:
                if not typer.confirm(f"Move '{p}' to ~/.spark/trash?", default=False):
                    console.print(f"[{YELLOW}]Cancelled.[/]")
                    raise typer.Exit(code=0)

        for p in paths:
            ent = _run_async(trash(p))
            console.print(
                f"[{GREEN}]✔ Trashed '{ent.name}'[/] (ID: [bold {CYAN}]{ent.id}[/], restore via: [dim]spark files restore {ent.id}[/dim])"
            )
    except PermissionError as err:
        _handle_files_permission_error(err, paths[0] if paths else "")
        raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)


@files_app.command(name="trash-list")
def files_trash_list_cmd() -> None:
    """List items currently stored in ~/.spark/trash."""
    from spark_cli.files.tools import format_size, list_trash

    print_banner()
    entries = _run_async(list_trash())
    if not entries:
        console.print("[dim]Trash is empty.[/dim]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Trash ({len(entries)})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("ID", style=f"bold {CYAN}", width=12)
    table.add_column("Name")
    table.add_column("Original Path", style="dim")
    table.add_column("Size", justify="right", width=10)
    table.add_column("Trashed At", style="dim", width=20)
    for ent in entries:
        table.add_row(ent.id, ent.name, ent.original_path, format_size(ent.size_bytes), ent.trashed_at)
    console.print(table)


@files_app.command(name="restore")
def files_restore_cmd(
    trash_id: str = typer.Argument(..., help="Trash ID from `spark files trash-list`."),
    dest: Optional[str] = typer.Option(None, "--dest", help="Optional alternate destination inside allowed roots."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite destination if it already exists."),
) -> None:
    """Restore an item from ~/.spark/trash back to its original allowlisted location."""
    from spark_cli.files.tools import restore

    print_banner()
    try:
        restored_path = _run_async(
            restore(trash_id, dest=dest, overwrite=True if overwrite else None)
        )
        console.print(f"[{GREEN}]✔ Restored to:[/] {restored_path}")
    except PermissionError as err:
        _handle_files_permission_error(err, dest or "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)


# ============================================================================
# Stage 8I-1 Commands: Local File Index
# ============================================================================


@index_app.callback(invoke_without_command=True)
def index_callback(ctx: typer.Context) -> None:
    """Show index status when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    index_status_cmd()


@index_app.command(name="build")
def index_build_cmd(
    paths: Optional[list[str]] = typer.Option(
        None,
        "--path",
        "-p",
        help="Specific allowlisted folder(s) to index (defaults to `spark access list`).",
    ),
    no_progress: bool = typer.Option(
        False,
        "--no-progress",
        help="Disable progress bar during indexing.",
    ),
) -> None:
    """Scan allowlisted folders incrementally and build ~/.spark/index/index.db."""
    from spark_cli.index.scanner import build_index

    print_banner()
    try:
        summary = build_index(
            paths=paths or None,
            show_progress=not no_progress,
            console=console,
        )
    except PermissionError as err:
        _handle_files_permission_error(err, (paths or [""])[0])
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Index build failed:[/bold red] {err}")
        raise typer.Exit(code=1)

    roots_str = ", ".join(summary.roots) if summary.roots else "(none)"
    body = (
        f"[bold {YELLOW}]Roots:[/] {roots_str}\n"
        f"[bold {YELLOW}]Scanned:[/] {summary.scanned}  "
        f"[bold {GREEN}]New:[/] {summary.indexed_new}  "
        f"[bold {CYAN}]Updated:[/] {summary.updated}  "
        f"[dim]Unchanged:[/] {summary.skipped_unchanged}  "
        f"[yellow]Removed:[/] {summary.removed_deleted}\n"
        f"[bold {YELLOW}]Chunks Indexed:[/] {summary.total_chunks}  "
        f"[bold {YELLOW}]Name-Only Excluded:[/] {summary.excluded_name_only}  "
        f"[bold {YELLOW}]Duration:[/] {summary.duration_s:.2f}s"
    )
    console.print(
        Panel(
            body,
            title=f"[bold {CYAN}]⚡ Local File Index Built[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@index_app.command(name="status")
def index_status_cmd() -> None:
    """Show statistics and staleness status of the local file index."""
    from spark_cli.files.tools import format_size
    from spark_cli.index.store import IndexStore

    print_banner()
    with IndexStore() as store:
        st = store.stats()

    last_built = "never"
    if st["last_built_at"]:
        last_built = datetime.fromtimestamp(float(st["last_built_at"])).isoformat(timespec="seconds")

    lines = [
        f"[bold {YELLOW}]Database:[/] {st['db_path']} ({format_size(st['db_size_bytes'])})",
        f"[bold {YELLOW}]Files Indexed:[/] {st['total_files']} ({st['content_files']} with text content)",
        f"[bold {YELLOW}]Text Chunks:[/] {st['total_chunks']}",
        f"[bold {YELLOW}]Total Content Size:[/] {format_size(st['total_bytes'])}",
        f"[bold {YELLOW}]Last Built:[/] {last_built}",
    ]
    if st["is_empty"]:
        lines.append(f"[{YELLOW}]Index is empty. Run:[/] [cyan]spark index build[/cyan]")
    elif st["is_stale"]:
        lines.append(f"[{YELLOW}]Index is older than 7 days. Refresh with:[/] [cyan]spark index build[/cyan]")

    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {CYAN}]⚡ Local Index Status[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if st["by_kind"]:
        table = Table(
            title=f"[bold {YELLOW}]Indexed Files by Kind[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Kind", style=f"bold {CYAN}")
        table.add_column("Count", justify="right")
        table.add_column("Total Size", justify="right")
        for row in st["by_kind"]:
            table.add_row(row["kind"], str(row["count"]), format_size(row["bytes"]))
        console.print(table)


@index_app.command(name="clear")
def index_clear_cmd(
    yes: bool = typer.Option(False, "--yes", "-y", help="Clear the index without prompting."),
) -> None:
    """Clear all entries from the local file index (~/.spark/index/index.db)."""
    from spark_cli.index.store import IndexStore

    print_banner()
    if not yes:
        if not typer.confirm("Clear the local file index?", default=False):
            console.print(f"[{YELLOW}]Cancelled.[/]")
            return
    with IndexStore() as store:
        store.clear()
    console.print(f"[{GREEN}]✔ Local file index cleared.[/]")


@index_exclude_app.callback(invoke_without_command=True)
def index_exclude_callback(ctx: typer.Context) -> None:
    """List exclusion patterns when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    index_exclude_list_cmd()


@index_exclude_app.command(name="add")
def index_exclude_add_cmd(
    pattern: str = typer.Argument(..., help="Filename or glob pattern to exclude from content indexing (e.g. '*.secret')."),
) -> None:
    """Add an exclusion pattern to `index_exclude` in ~/.spark/config.toml."""
    from spark_cli.config import save_config

    print_banner()
    cleaned = pattern.strip()
    if not cleaned:
        console.print("[bold red]✘ Pattern cannot be empty.[/bold red]")
        raise typer.Exit(code=1)
    cfg = load_config()
    patterns = list(cfg.index_exclude or [])
    if cleaned not in patterns:
        patterns.append(cleaned)
        updated = cfg.model_copy(update={"index_exclude": patterns})
        save_config(updated)
    console.print(f"[{GREEN}]✔ Added index exclusion pattern:[/] {cleaned}")


@index_exclude_app.command(name="list")
def index_exclude_list_cmd() -> None:
    """List built-in and configured `index_exclude` patterns."""
    from spark_cli.index.extract import BUILTIN_EXCLUDE_DIRS, BUILTIN_EXCLUDE_PATTERNS

    print_banner()
    cfg = load_config()
    table = Table(
        title=f"[bold {YELLOW}]⚡ Index Content Exclusions[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Source", style=f"bold {CYAN}", width=14)
    table.add_column("Patterns")
    table.add_row("built-in dirs", ", ".join(BUILTIN_EXCLUDE_DIRS))
    table.add_row("built-in files", ", ".join(BUILTIN_EXCLUDE_PATTERNS))
    table.add_row("config", ", ".join(cfg.index_exclude) if cfg.index_exclude else "(none)")
    console.print(table)


# ============================================================================
# Stage 8I-2 Commands: File Search, Questions, Recent, Duplicates & Folder Summary
# ============================================================================


@app.command(name="where")
def where_cmd(
    description: str = typer.Argument(..., help="Filename, keyword, or description of the file to locate."),
    ext: Optional[str] = typer.Option(None, "--ext", help="Filter by extension(s), e.g. pdf or pdf,docx."),
    kind: Optional[str] = typer.Option(None, "--kind", help="Filter by kind (document, video, spreadsheet, code, etc.)."),
    folder: Optional[str] = typer.Option(None, "--folder", help="Restrict search to an allowlisted folder."),
    limit: int = typer.Option(15, "--limit", help="Maximum number of results to show."),
) -> None:
    """Locate files matching a description in the local index and show full absolute paths."""
    from spark_cli.index.query import (
        SearchFilters,
        check_index_health,
        render_file_results,
        search,
    )
    from spark_cli.index.store import IndexStore

    print_banner()
    try:
        with IndexStore() as store:
            health = check_index_health(store)
            hits = search(
                description,
                SearchFilters(ext=ext, kind=kind, folder=folder, limit=limit),
                store=store,
                provider=None,
                rerank=False,
            )
    except PermissionError as err:
        _handle_files_permission_error(err, folder or "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Search error:[/bold red] {err}")
        raise typer.Exit(code=1)

    render_file_results(
        hits,
        title=f"⚡ Where: {description}",
        console=console,
        health_warning=health,
        show_snippet=True,
    )


@app.command(name="ask-files")
def ask_files_cmd(
    question: str = typer.Argument(..., help="Natural-language question about your indexed local files."),
    limit: int = typer.Option(10, "--limit", help="Maximum candidate files to inspect."),
) -> None:
    """Answer a question across locally indexed files with citations and full absolute paths."""
    from spark_cli.index.query import answer_file_question, render_file_results
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    try:
        provider_inst = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider_inst = None

    res = answer_file_question(question, provider=provider_inst, limit=limit)
    console.print(
        Panel(
            res["answer"],
            title=f"[bold {CYAN}]⚡ Ask Files[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    render_file_results(
        res["hits"],
        title=f"⚡ Cited Files ({len(res['hits'])})",
        console=console,
        health_warning=res.get("health_warning"),
        show_snippet=True,
    )


@app.command(name="recent")
def recent_cmd(
    days: int = typer.Option(7, "--days", "-d", help="Look back N days (default 7)."),
    ext: Optional[str] = typer.Option(None, "--ext", help="Filter by extension(s), e.g. pdf."),
    kind: Optional[str] = typer.Option(None, "--kind", help="Filter by file kind."),
    folder: Optional[str] = typer.Option(None, "--folder", help="Restrict to an allowlisted folder."),
    limit: int = typer.Option(30, "--limit", help="Maximum files to show."),
) -> None:
    """List recently modified files from the local index."""
    from spark_cli.index.query import check_index_health, recent_files, render_file_results
    from spark_cli.index.store import IndexStore

    print_banner()
    try:
        with IndexStore() as store:
            health = check_index_health(store)
            rows = recent_files(days=days, ext=ext, kind=kind, folder=folder, limit=limit, store=store)
    except PermissionError as err:
        _handle_files_permission_error(err, folder or "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    render_file_results(
        rows,
        title=f"⚡ Recent Files (last {days} day(s))",
        console=console,
        health_warning=health,
    )


@app.command(name="duplicates")
def duplicates_cmd(
    path: Optional[str] = typer.Argument(None, help="Optional allowlisted folder to restrict duplicate check."),
) -> None:
    """Find duplicate files in the local index grouped by SHA-256."""
    from spark_cli.files.tools import format_size
    from spark_cli.index.query import check_index_health, find_duplicates, maybe_prompt_open_folder
    from spark_cli.index.store import IndexStore

    print_banner()
    try:
        with IndexStore() as store:
            health = check_index_health(store)
            groups = find_duplicates(path, store=store)
    except PermissionError as err:
        _handle_files_permission_error(err, path or "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if health:
        console.print(f"[{YELLOW}]⚠ {health}[/]")
    if not groups:
        console.print(f"[{CYAN}]No duplicate files found in the local index.[/]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Duplicate Files ({len(groups)} group(s))[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Group", justify="right", width=6)
    table.add_column("Name", style=f"bold {CYAN}")
    table.add_column("Folder", style="dim")
    table.add_column("Size", justify="right", width=10)
    table.add_column("Modified", style="dim", width=19)

    flat_paths: list[str] = []
    for g_idx, grp in enumerate(groups, 1):
        for f in grp["files"]:
            mod_str = datetime.fromtimestamp(float(f["modified"])).isoformat(timespec="seconds")
            table.add_row(str(g_idx), str(f["name"]), str(f["folder"]), format_size(int(f["size"])), mod_str)
            flat_paths.append(str(f["path"]))
    console.print(table)
    console.print(f"[bold {YELLOW}]Full paths:[/]")
    for i, p in enumerate(flat_paths, 1):
        console.print(f"  {i}. {p}", soft_wrap=True, highlight=False)
    if flat_paths:
        maybe_prompt_open_folder(flat_paths[0], console=console)


@app.command(name="folder-summary")
def folder_summary_cmd(
    path: str = typer.Argument(..., help="Allowlisted directory to summarize."),
) -> None:
    """Summarize file counts, sizes, newest files, and local LLM description for a folder."""
    from spark_cli.files.tools import format_size
    from spark_cli.index.query import folder_summary, maybe_prompt_open_folder
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    try:
        provider_inst = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider_inst = None

    try:
        summary = folder_summary(path, provider=provider_inst)
    except PermissionError as err:
        _handle_files_permission_error(err, path)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    lines = [
        f"[bold {YELLOW}]Folder:[/] {summary['folder']}",
        f"[bold {YELLOW}]Total Files:[/] {summary['total_files']}  "
        f"[bold {YELLOW}]Total Size:[/] {format_size(summary['total_bytes'])}",
        f"[bold {YELLOW}]Summary:[/] {summary['description']}",
    ]
    if summary["counts_by_kind"]:
        counts_txt = ", ".join(f"{k}: {v}" for k, v in sorted(summary["counts_by_kind"].items()))
        lines.append(f"[bold {YELLOW}]By Type:[/] {counts_txt}")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {CYAN}]⚡ Folder Summary[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if summary["newest_files"]:
        table = Table(
            title=f"[bold {YELLOW}]Newest Files[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Name", style=f"bold {CYAN}")
        table.add_column("Folder", style="dim")
        table.add_column("Size", justify="right", width=10)
        table.add_column("Modified", style="dim", width=19)
        for f in summary["newest_files"]:
            mod_str = datetime.fromtimestamp(float(f["modified"])).isoformat(timespec="seconds")
            table.add_row(str(f["name"]), str(f["folder"]), format_size(int(f["size"])), mod_str)
        console.print(table)
        console.print(f"[bold {YELLOW}]Full paths:[/]")
        for i, f in enumerate(summary["newest_files"], 1):
            console.print(f"  {i}. {f['path']}", soft_wrap=True, highlight=False)
    maybe_prompt_open_folder(summary["folder"], console=console)


# ============================================================================
# Stage 8E-1 Commands: Local Office and PDF Tools
# ============================================================================


def _print_office_result(title: str, res: dict[str, Any]) -> None:
    """Render an Office/PDF operation summary or --dry-run preview cleanly."""
    lines: list[str] = []
    if res.get("dry_run"):
        lines.append(f"[bold {YELLOW}]DRY RUN — no files written[/]")
    for k, v in res.items():
        if k in ("dry_run", "sheets"):
            continue
        if isinstance(v, list):
            lines.append(f"[bold {CYAN}]{k}:[/] {', '.join(str(x) for x in v)}")
        elif isinstance(v, dict):
            lines.append(f"[bold {CYAN}]{k}:[/] {json.dumps(v)}")
        elif v is not None:
            lines.append(f"[bold {CYAN}]{k}:[/] {v}")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {YELLOW}]{title}[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@office_word_app.command(name="replace")
def office_word_replace_cmd(
    file: str = typer.Argument(..., help="Input .docx file path."),
    find: str = typer.Option(..., "--find", help="Text to search for."),
    replace: str = typer.Option(..., "--replace", help="Replacement text."),
    out: Optional[str] = typer.Option(None, "--out", help="Output .docx file path (default: <name>-edited.docx)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview changes without writing."),
) -> None:
    """Replace text in a .docx copy while keeping formatting where possible."""
    from spark_cli.office.word import replace_docx_text

    print_banner()
    try:
        res = replace_docx_text(file, find, replace, out=out, dry_run=dry_run)
        _print_office_result("⚡ Word Replace", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Word replace error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_word_app.command(name="fill")
def office_word_fill_cmd(
    file: str = typer.Argument(..., help="Template .docx file containing {{placeholders}}."),
    data: str = typer.Option(..., "--data", help="JSON file with placeholder key-value pairs."),
    out: Optional[str] = typer.Option(None, "--out", help="Output .docx path (default: <name>-filled.docx)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview changes without writing."),
) -> None:
    """Fill {{placeholders}} in a .docx template into a NEW file."""
    from spark_cli.office.common import resolve_office_input
    from spark_cli.office.word import fill_docx_placeholders

    print_banner()
    try:
        data_path = resolve_office_input(data, action="word_fill_data")
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON data file must contain an object of key/value pairs.")
        res = fill_docx_placeholders(file, payload, out=out, dry_run=dry_run)
        _print_office_result("⚡ Word Fill", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Word fill error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_word_app.command(name="merge")
def office_word_merge_cmd(
    files: list[str] = typer.Argument(..., help="Two or more .docx files to merge in order."),
    out: Optional[str] = typer.Option(None, "--out", help="Output merged .docx path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview merge without writing."),
) -> None:
    """Merge several .docx files in order into a NEW .docx file."""
    from spark_cli.office.word import merge_docx

    print_banner()
    try:
        res = merge_docx(files, out=out, dry_run=dry_run)
        _print_office_result("⚡ Word Merge", res)
    except PermissionError as err:
        _handle_files_permission_error(err, files[0] if files else "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Word merge error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_excel_app.command(name="from-csv")
def office_excel_from_csv_cmd(
    csv_file: str = typer.Argument(..., help="Input CSV (or JSON list) file."),
    out: Optional[str] = typer.Option(None, "--out", help="Output .xlsx path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview conversion without writing."),
) -> None:
    """Convert a CSV/JSON file into a formatted .xlsx workbook."""
    from spark_cli.office.excel import csv_to_xlsx

    print_banner()
    try:
        res = csv_to_xlsx(csv_file, out=out, dry_run=dry_run)
        _print_office_result("⚡ Excel From CSV", res)
    except PermissionError as err:
        _handle_files_permission_error(err, csv_file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Excel conversion error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_excel_app.command(name="summarize")
def office_excel_summarize_cmd(
    file: str = typer.Argument(..., help="Input .xlsx file path."),
    out: Optional[str] = typer.Option(None, "--out", help="Output .xlsx path with SUM/AVERAGE/COUNT formulas."),
    no_write: bool = typer.Option(False, "--no-write", help="Print stats only without creating a formula copy."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview summary without writing."),
) -> None:
    """Summarize an .xlsx workbook and add SUM/AVERAGE/COUNT formulas into a NEW copy."""
    from spark_cli.office.excel import summarize_workbook

    print_banner()
    try:
        res = summarize_workbook(file, out=out, write_formulas=not no_write, dry_run=dry_run)
        _print_office_result("⚡ Excel Summarize", res)
        for sh in res.get("sheets", []):
            table = Table(
                title=f"[bold {YELLOW}]Sheet: {sh['sheet']} ({sh['rows']} rows, {sh['columns']} cols)[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                header_style=f"bold {YELLOW}",
            )
            table.add_column("Column", style=f"bold {CYAN}")
            table.add_column("Count", justify="right")
            table.add_column("Sum", justify="right")
            table.add_column("Average", justify="right")
            table.add_column("Min", justify="right")
            table.add_column("Max", justify="right")
            for col in sh.get("numeric_columns", []):
                table.add_row(
                    str(col["column"]),
                    str(col["count"]),
                    str(col["sum"]),
                    str(col["average"]),
                    str(col["min"]),
                    str(col["max"]),
                )
            if sh.get("numeric_columns"):
                console.print(table)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Excel summarize error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_excel_app.command(name="clean")
def office_excel_clean_cmd(
    file: str = typer.Argument(..., help="Input .xlsx file path."),
    out: Optional[str] = typer.Option(None, "--out", help="Output cleaned .xlsx path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview cleaning counts without writing."),
) -> None:
    """Trim spaces, drop empty rows, dedupe rows, and preserve formulas into a NEW .xlsx copy."""
    from spark_cli.office.excel import clean_workbook

    print_banner()
    try:
        res = clean_workbook(file, out=out, dry_run=dry_run)
        _print_office_result("⚡ Excel Clean", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Excel clean error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pptx_app.command(name="build")
def office_pptx_build_cmd(
    outline: str = typer.Argument(..., help="JSON outline file path."),
    out: Optional[str] = typer.Option(None, "--out", help="Output .pptx path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview slide count without writing."),
) -> None:
    """Build a themed PowerPoint (.pptx) deck from a JSON outline."""
    from spark_cli.office.pptx import build_deck

    print_banner()
    try:
        res = build_deck(outline, out=out, dry_run=dry_run)
        _print_office_result("⚡ PowerPoint Build", res)
    except PermissionError as err:
        _handle_files_permission_error(err, outline)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PowerPoint build error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pdf_app.command(name="merge")
def office_pdf_merge_cmd(
    files: list[str] = typer.Argument(..., help="Two or more PDF files to merge in order."),
    out: Optional[str] = typer.Option(None, "--out", help="Output merged PDF path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview merge without writing."),
) -> None:
    """Merge multiple PDF files in order into a NEW PDF."""
    from spark_cli.office.pdf import merge_pdfs

    print_banner()
    try:
        res = merge_pdfs(files, out=out, dry_run=dry_run)
        _print_office_result("⚡ PDF Merge", res)
    except PermissionError as err:
        _handle_files_permission_error(err, files[0] if files else "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF merge error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pdf_app.command(name="split")
def office_pdf_split_cmd(
    file: str = typer.Argument(..., help="Input PDF path."),
    ranges: Optional[str] = typer.Option(None, "--ranges", help="Comma-separated page ranges (e.g. '1-2,3-4')."),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", help="Output folder for split PDFs."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview split outputs without writing."),
) -> None:
    """Split a PDF by page ranges or into individual pages."""
    from spark_cli.office.pdf import split_pdf

    print_banner()
    try:
        res = split_pdf(file, ranges=ranges, out_dir=out_dir, dry_run=dry_run)
        _print_office_result("⚡ PDF Split", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF split error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pdf_app.command(name="extract")
def office_pdf_extract_cmd(
    file: str = typer.Argument(..., help="Input PDF path."),
    pages: str = typer.Option(..., "--pages", help="1-based page selection (e.g. '1,3-5')."),
    out: Optional[str] = typer.Option(None, "--out", help="Output PDF path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview extraction without writing."),
) -> None:
    """Extract selected pages from a PDF into a NEW PDF."""
    from spark_cli.office.pdf import extract_pages

    print_banner()
    try:
        res = extract_pages(file, pages=pages, out=out, dry_run=dry_run)
        _print_office_result("⚡ PDF Extract", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF extract error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pdf_app.command(name="rotate")
def office_pdf_rotate_cmd(
    file: str = typer.Argument(..., help="Input PDF path."),
    degrees: int = typer.Option(90, "--degrees", help="Clockwise rotation in degrees (90, 180, 270)."),
    pages: Optional[str] = typer.Option(None, "--pages", help="Optional 1-based pages to rotate (default all)."),
    out: Optional[str] = typer.Option(None, "--out", help="Output rotated PDF path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview rotation without writing."),
) -> None:
    """Rotate PDF pages into a NEW PDF copy."""
    from spark_cli.office.pdf import rotate_pdf

    print_banner()
    try:
        res = rotate_pdf(file, degrees=degrees, pages=pages, out=out, dry_run=dry_run)
        _print_office_result("⚡ PDF Rotate", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF rotate error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pdf_app.command(name="watermark")
def office_pdf_watermark_cmd(
    file: str = typer.Argument(..., help="Input PDF path."),
    text: str = typer.Option(..., "--text", help="Watermark text to stamp on each page."),
    out: Optional[str] = typer.Option(None, "--out", help="Output watermarked PDF path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview watermark without writing."),
) -> None:
    """Add a simple text watermark to a PDF into a NEW copy."""
    from spark_cli.office.pdf import watermark_pdf

    print_banner()
    try:
        res = watermark_pdf(file, text=text, out=out, dry_run=dry_run)
        _print_office_result("⚡ PDF Watermark", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF watermark error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_pdf_app.command(name="to-text")
def office_pdf_to_text_cmd(
    file: str = typer.Argument(..., help="Input PDF path."),
    out: Optional[str] = typer.Option(None, "--out", help="Output .txt path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview extraction without writing."),
) -> None:
    """Extract text from a PDF into a NEW .txt file."""
    from spark_cli.office.pdf import pdf_to_text

    print_banner()
    try:
        res = pdf_to_text(file, out=out, dry_run=dry_run)
        _print_office_result("⚡ PDF To Text", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF to-text error:[/bold red] {err}")
        raise typer.Exit(code=1)


@office_app.command(name="convert")
def office_convert_cmd(
    file: str = typer.Argument(..., help="Input file path (.docx, .xlsx, .csv, .pptx, .pdf, .txt)."),
    to: str = typer.Option(..., "--to", help="Target format: pdf | docx | xlsx | csv | txt."),
    out: Optional[str] = typer.Option(None, "--out", help="Output file path."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview conversion without writing."),
) -> None:
    """Convert an office/PDF/CSV file into another format as a NEW file."""
    from spark_cli.office.common import convert_office_file

    print_banner()
    try:
        res = convert_office_file(file, to, out=out, dry_run=dry_run)
        _print_office_result("⚡ Office Convert", res)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Convert error:[/bold red] {err}")
        raise typer.Exit(code=1)


@queue_app.callback(invoke_without_command=True)
def queue_callback(ctx: typer.Context) -> None:
    """List queues when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    queue_list_cmd()


@queue_app.command(name="list")
def queue_list_cmd() -> None:
    """List saved resumable job queues in ~/.spark/queues."""
    from spark_cli.queue.engine import list_queues

    print_banner()
    queues = list_queues()
    if not queues:
        console.print("[dim]No queues recorded yet.[/dim]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Job Queues ({len(queues)})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Queue ID", style=f"bold {CYAN}", no_wrap=True)
    table.add_column("Kind")
    table.add_column("Status")
    table.add_column("Done", justify="right")
    table.add_column("Failed", justify="right")
    table.add_column("Pending", justify="right")
    table.add_column("Updated", style="dim")

    for q in queues:
        cnt = q.counts()
        st_color = GREEN if q.status == "completed" else (RED if q.status in ("stopped", "cancelled") else YELLOW)
        table.add_row(
            q.queue_id,
            q.kind,
            f"[{st_color}]{q.status}[/]",
            str(cnt["done"]),
            str(cnt["failed"]),
            str(cnt["pending"] + cnt["running"]),
            q.updated_at,
        )
    console.print(table)


@queue_app.command(name="show")
def queue_show_cmd(
    queue_id: str = typer.Argument(..., help="Queue ID to inspect."),
) -> None:
    """Show job-by-job status and errors for a saved queue."""
    from spark_cli.queue.engine import load_queue

    print_banner()
    try:
        q = load_queue(queue_id)
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not found:[/bold red] {err}")
        raise typer.Exit(code=1)

    cnt = q.counts()
    table = Table(
        title=f"[bold {YELLOW}]⚡ Queue: {q.queue_id} ({q.status})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Job ID", style=f"bold {CYAN}", no_wrap=True)
    table.add_column("Item")
    table.add_column("Status")
    table.add_column("Tries", justify="right", width=6)
    table.add_column("Time", justify="right", width=7)
    table.add_column("Error / Result", style="dim")

    for idx, j in enumerate(q.jobs, 1):
        label = str(j.payload.get("title") or j.payload.get("name") or j.kind)
        detail = j.error if j.error else (str(j.result)[:48] if j.result else "—")
        st_color = GREEN if j.status == "done" else (RED if j.status == "failed" else YELLOW)
        table.add_row(
            str(idx),
            j.id,
            label[:36],
            f"[{st_color}]{j.status}[/]",
            str(j.attempts),
            f"{j.duration_s:.1f}s" if j.duration_s else "—",
            detail,
        )
    console.print(table)
    console.print(
        f"[dim]Summary: total={cnt['total']}, done={cnt['done']}, failed={cnt['failed']}, pending={cnt['pending']}[/dim]"
    )
    if q.stop_reason:
        console.print(f"[{YELLOW}]Stop reason:[/] {q.stop_reason}")


@queue_app.command(name="resume")
def queue_resume_cmd(
    queue_id: str = typer.Argument(..., help="Queue ID to resume."),
    show: bool = typer.Option(False, "--show", help="Show browser window when supported."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable Rich Live dashboard."),
    yolo: bool = typer.Option(False, "--yolo", help="Skip CAUTION/DANGEROUS prompts (never BLOCKED)."),
) -> None:
    """Resume pending jobs in a persisted queue (skips already completed jobs)."""
    from spark_cli.queue.engine import get_queue_handler, load_queue

    print_banner()
    try:
        q = load_queue(queue_id)
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not found:[/bold red] {err}")
        raise typer.Exit(code=1)

    # Ensure built-in recipe modules (such as youtube-upload) register their queue handlers
    import spark_cli.recipes  # noqa: F401

    handler = get_queue_handler(q.kind)
    if handler is None:
        console.print(
            f"[yellow]No CLI resume handler registered for queue kind '{q.kind}'.[/yellow]"
        )
        raise typer.Exit(code=1)

    final_q = _run_async(
        handler(q.queue_id, headless=not show, no_dashboard=no_dashboard, yolo=yolo, ui=console)
    )
    console.print(
        f"[{CYAN}]Queue '{final_q.queue_id}' finished with status: {final_q.status}[/]"
    )
    if final_q.status != "completed":
        raise typer.Exit(code=1)


@queue_app.command(name="retry-failed")
def queue_retry_failed_cmd(
    queue_id: str = typer.Argument(..., help="Queue ID whose failed jobs should be reset and retried."),
    reset_only: bool = typer.Option(False, "--reset-only", help="Only reset failed jobs to pending without running."),
    show: bool = typer.Option(False, "--show", help="Show browser window when supported."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable Rich Live dashboard."),
    yolo: bool = typer.Option(False, "--yolo", help="Skip CAUTION/DANGEROUS prompts (never BLOCKED)."),
) -> None:
    """Reset failed jobs to pending and resume if a handler is registered."""
    from spark_cli.queue.engine import get_queue_handler, reset_failed_jobs

    print_banner()
    try:
        q = reset_failed_jobs(queue_id)
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not found:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(f"[{GREEN}]✔ Reset failed jobs to pending for queue '{q.queue_id}'.[/]")
    if reset_only:
        return

    import spark_cli.recipes  # noqa: F401

    handler = get_queue_handler(q.kind)
    if handler is not None:
        final_q = _run_async(
            handler(q.queue_id, headless=not show, no_dashboard=no_dashboard, yolo=yolo, ui=console)
        )
        if final_q.status != "completed":
            raise typer.Exit(code=1)


@queue_app.command(name="cancel")
def queue_cancel_cmd(
    queue_id: str = typer.Argument(..., help="Queue ID to cancel."),
) -> None:
    """Cancel a queue and mark remaining pending jobs skipped."""
    from spark_cli.queue.engine import cancel_queue

    print_banner()
    try:
        q = cancel_queue(queue_id)
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not found:[/bold red] {err}")
        raise typer.Exit(code=1)
    console.print(f"[{YELLOW}]Cancelled queue '{q.queue_id}' (status={q.status}).[/]")


@app.command(name="upload-youtube")
def upload_youtube_cmd(
    folder: Optional[str] = typer.Argument(None, help="Allowlisted folder containing videos to upload."),
    ext: str = typer.Option("mp4,mov,mkv,webm", "--ext", help="Video extension filter."),
    visibility: str = typer.Option("private", "--visibility", help="private (default), unlisted, or public."),
    made_for_kids: Optional[str] = typer.Option(None, "--made-for-kids", help="REQUIRED: yes or no (never guessed)."),
    title_mode: str = typer.Option("filename", "--title-mode", help="filename or template."),
    title_template: str = typer.Option("{stem}", "--title-template", help="Template when --title-mode template."),
    description: str = typer.Option("", "--description", help="Optional description template."),
    playlist: Optional[str] = typer.Option(None, "--playlist", help="Optional playlist name."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum number of videos to process."),
    test: bool = typer.Option(False, "--test", help="Generate 3s dummy video via ffmpeg (requires SPARK_LIVE_TEST=1) and upload PRIVATE."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip preview confirmation (never skips PUBLIC or blocked checks)."),
    show: bool = typer.Option(False, "--show", help="Show browser window."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable Rich Live dashboard."),
    yolo: bool = typer.Option(False, "--yolo", help="Skip CAUTION prompts (never BLOCKED)."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile name."),
) -> None:
    """Upload videos from an allowlisted folder to YouTube Studio one at a time."""
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.runner import run_recipe
    from spark_cli.recipes.youtube_upload import YouTubeUploadRecipe, prompt_made_for_kids
    from spark_cli.safety import add_allowed_root, remove_allowed_root

    print_banner()
    cfg = load_config()
    effective_headless = False if show else cfg.headless

    temp_test_dir: Optional[Path] = None
    added_temp_root = False
    target_folder = folder

    try:
        if test:
            if os.environ.get("SPARK_LIVE_TEST") != "1":
                console.print(
                    "[bold yellow]Live YouTube test skipped:[/bold yellow] set SPARK_LIVE_TEST=1 to run `--test`."
                )
                raise typer.Exit(code=1)
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                console.print(
                    "[bold red]✘ ffmpeg is not installed.[/bold red] Install it with:\n"
                    f"  [bold {CYAN}]sudo apt update && sudo apt install ffmpeg -y[/]"
                )
                raise typer.Exit(code=1)
            temp_test_dir = Path(tempfile.mkdtemp(prefix="spark_yt_test_"))
            dummy_video = temp_test_dir / "Spark Test - Delete Me.mp4"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=320x240:d=3",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=44100:cl=mono",
                    "-shortest",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(dummy_video),
                ],
                capture_output=True,
                check=True,
            )
            add_allowed_root(str(temp_test_dir))
            added_temp_root = True
            target_folder = str(temp_test_dir)
            visibility = "private"
            made_for_kids = made_for_kids or "no"
            effective_headless = False

        if not target_folder:
            console.print("[bold red]✘ Missing <folder> argument (or pass --test with SPARK_LIVE_TEST=1).[/bold red]")
            raise typer.Exit(code=1)

        if not made_for_kids:
            made_for_kids = prompt_made_for_kids(console=console)

        recipe = YouTubeUploadRecipe()
        provider = get_provider(cfg)
        res = _run_async(
            run_recipe(
                recipe,
                {
                    "folder": target_folder,
                    "ext": ext,
                    "visibility": visibility,
                    "made_for_kids": made_for_kids,
                    "title_mode": title_mode,
                    "title_template": title_template,
                    "description_template": description,
                    "playlist": playlist,
                    "limit": limit,
                    "yes": yes,
                },
                provider=provider,
                config=cfg,
                ui=console,
                headless=effective_headless,
                yolo=yolo,
                profile=profile,
                no_dashboard=no_dashboard,
            )
        )
        if test and res.outputs:
            for row in res.outputs.get("results") or []:
                if row.get("url"):
                    console.print(f"[{CYAN}]Test upload URL (delete when done):[/] {row['url']}")
        if not res.success:
            raise typer.Exit(code=1)
    except PermissionError as err:
        _handle_files_permission_error(err, target_folder or "")
        raise typer.Exit(code=1)
    except ValueError as err:
        console.print(f"[bold red]✘ Invalid input:[/bold red] {err}")
        raise typer.Exit(code=1)
    finally:
        if added_temp_root and temp_test_dir is not None:
            try:
                remove_allowed_root(str(temp_test_dir))
            except Exception:
                pass
        if temp_test_dir is not None and temp_test_dir.exists():
            shutil.rmtree(temp_test_dir, ignore_errors=True)


@apps_app.callback(invoke_without_command=True)
def apps_callback(ctx: typer.Context) -> None:
    """List allowlisted desktop apps when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    apps_list_cmd()


@apps_app.command(name="list")
def apps_list_cmd() -> None:
    """List allowlisted application categories and executables in ~/.spark/apps.toml."""
    from spark_cli.system.apps import list_allowed_apps

    print_banner()
    apps_map = list_allowed_apps()
    table = Table(
        title=f"[bold {YELLOW}]⚡ Allowlisted Desktop Apps (~/.spark/apps.toml)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Category", style=f"bold {CYAN}")
    table.add_column("Allowed Executables / Desktop IDs")
    for cat, entries in apps_map.items():
        table.add_row(cat, ", ".join(entries))
    console.print(table)


@apps_app.command(name="open")
def apps_open_cmd(
    name: str = typer.Argument(..., help="Allowlisted app name or category (browser, file_manager, text_editor)."),
    target: Optional[str] = typer.Option(None, "--target", help="Optional allowlisted file/folder argument."),
) -> None:
    """Launch an allowlisted app via gtk-launch or resolved executable (no shell)."""
    from spark_cli.system.apps import open_app

    print_banner()
    try:
        cmd = open_app(name, target=target)
        console.print(f"[{GREEN}]✔ Launched:[/] {' '.join(cmd)}")
    except PermissionError as err:
        console.print(f"[bold red]✘ Denied:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)


@apps_app.command(name="open-path")
def apps_open_path_cmd(
    path: str = typer.Argument(..., help="Allowlisted file or directory path to open with xdg-open."),
) -> None:
    """Open an allowlisted file or folder cleanly using xdg-open."""
    from spark_cli.system.apps import open_path

    print_banner()
    try:
        opened = open_path(path)
        console.print(f"[{GREEN}]✔ Opened path:[/] {opened}")
    except PermissionError as err:
        _handle_files_permission_error(err, path)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)


# ============================================================================
# Stage 8A Commands: Persistent Chat Mode
# ============================================================================


@app.command(name="chat")
def chat_cmd(
    url: Optional[str] = typer.Argument(
        None,
        help="Optional initial URL to open in the persistent chat browser session.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Browser profile name override.",
    ),
    headless: Optional[bool] = typer.Option(
        None,
        "--headless/--show",
        help="Run browser in headless or visible window mode.",
    ),
    resume: Optional[str] = typer.Option(
        None,
        "--resume",
        help="Resume a previously saved chat session by chat ID.",
    ),
    max_steps: int = typer.Option(
        15,
        "--max-steps",
        help="Maximum steps per chat turn (default 15).",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Auto-approve CAUTION actions during chat turns.",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        help="LLM provider override.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model identifier override.",
    ),
    no_dashboard: bool = typer.Option(
        True,
        "--no-dashboard/--dashboard",
        help="Disable Rich Live dashboard during chat turns (default on).",
    ),
    no_recipe: bool = typer.Option(
        False,
        "--no-recipe",
        help="Bypass automatic recipe matching in chat turns.",
    ),
) -> None:
    """Open one persistent browser session for multi-turn follow-up instructions."""
    from spark_cli.chat.manager import run_chat_session

    print_banner()
    cfg = load_config()
    chat_cfg = cfg.model_copy(
        update={
            "provider": provider or cfg.provider,
            "model": model or cfg.model,
            "profile": profile or cfg.profile,
        }
    )
    try:
        _run_async(
            run_chat_session(
                url=url,
                resume_id=resume,
                profile=profile,
                headless=headless,
                max_steps=max_steps,
                yolo=yolo,
                no_dashboard=no_dashboard,
                no_recipe=no_recipe,
                config=chat_cfg,
                console=console,
            )
        )
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Chat error:[/bold red] {err}")
        raise typer.Exit(code=1)


@app.command(name="chats")
def chats_cmd(
    limit: int = typer.Option(20, "--limit", help="Maximum saved chats to show."),
) -> None:
    """List saved multi-turn chat sessions (~/.spark/chats/)."""
    from spark_cli.chat.store import list_chats

    print_banner()
    records = list_chats(limit=limit)
    if not records:
        console.print(f"[{YELLOW}]No saved chats yet. Start one with [cyan]spark chat[/cyan].[/]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Saved Chat Sessions (~/.spark/chats)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Chat ID", style=f"bold {CYAN}", no_wrap=True)
    table.add_column("Updated")
    table.add_column("Profile")
    table.add_column("Turns", justify="right")
    table.add_column("Last URL", style=CYAN)
    table.add_column("Last Message")

    for rec in records:
        table.add_row(
            str(rec["chat_id"]),
            str(rec.get("updated_at", "")),
            str(rec.get("profile", "default")),
            str(rec.get("turns", 0)),
            str(rec.get("last_url", ""))[:40],
            str(rec.get("last_message", ""))[:45],
        )
    console.print(table)
    console.print("[dim]Resume a session with: spark chat --resume <chat_id>[/dim]")


# ============================================================================
# Stage 8B Commands: Batch Mode, Replay, and HTML Reports
# ============================================================================


@app.command(name="batch")
def batch_cmd(
    source_or_action: str = typer.Argument(
        ...,
        metavar="<FILE|resume>",
        help="Path to tasks.txt/tasks.csv, or 'resume' followed by <queue_id>.",
    ),
    queue_id: Optional[str] = typer.Argument(
        None,
        help="Queue ID when using 'spark batch resume <queue_id>'.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip batch confirmation prompt."),
    stop_on_error: bool = typer.Option(
        False, "--stop-on-error", help="Halt batch immediately on first task failure."
    ),
    map_cols: Optional[list[str]] = typer.Option(
        None, "--map", help="CSV column mapping (e.g. --map task=prompt,url=link)."
    ),
    recipe: Optional[str] = typer.Option(
        None, "--recipe", help="Explicit recipe name to run per batch row."
    ),
    headless: Optional[bool] = typer.Option(
        None, "--headless/--show", help="Run browser headless or visible."
    ),
    yolo: bool = typer.Option(False, "--yolo", help="Approve CAUTION actions automatically."),
    max_steps: Optional[int] = typer.Option(None, "--max-steps", help="Max steps per task."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable live dashboard."),
    no_recipe: bool = typer.Option(False, "--no-recipe", help="Disable recipe auto-routing."),
) -> None:
    """Run a batch of tasks from .txt/.csv or resume a paused batch queue."""
    from spark_cli.batch.runner import parse_col_map, resume_batch_queue, run_batch

    print_banner()
    cfg = load_config()
    try:
        if source_or_action == "resume":
            if not queue_id:
                console.print("[bold red]✘ Usage:[/bold red] spark batch resume <queue_id>")
                raise typer.Exit(code=1)
            q = _run_async(
                resume_batch_queue(
                    queue_id,
                    headless=headless,
                    no_dashboard=no_dashboard,
                    yolo=yolo,
                    ui=console,
                    config=cfg,
                )
            )
            if q.status != "completed":
                raise typer.Exit(code=1)
            return

        col_map = parse_col_map(map_cols)
        q = _run_async(
            run_batch(
                Path(source_or_action),
                yes=yes,
                stop_on_error=stop_on_error,
                col_map=col_map,
                recipe_name=recipe,
                headless=headless,
                yolo=yolo,
                max_steps=max_steps,
                no_dashboard=no_dashboard,
                no_recipe=no_recipe,
                config=cfg,
                console=console,
            )
        )
        if q.status == "cancelled":
            return
        if q.status != "completed":
            raise typer.Exit(code=1)
    except PermissionError as err:
        _handle_files_permission_error(err, source_or_action)
        raise typer.Exit(code=1)
    except (FileNotFoundError, ValueError) as err:
        console.print(f"[bold red]✘ Batch error:[/bold red] {err}")
        raise typer.Exit(code=1)


@app.command(name="replay")
def replay_cmd(
    run_id: str = typer.Argument(..., help="Run ID to replay."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview replay steps without launching browser."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Headless or visible browser."),
    yolo: bool = typer.Option(False, "--yolo", help="Auto-approve CAUTION actions."),
) -> None:
    """Replay safe non-secret actions from a recorded run (never replays secrets)."""
    from spark_cli.agent.runlog import replay_run

    print_banner()
    try:
        summary = _run_async(
            replay_run(
                run_id,
                dry_run=dry_run,
                headless=headless,
                yolo=yolo,
                console=console,
            )
        )
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)

    if dry_run:
        table = Table(
            title=f"[bold {YELLOW}]⚡ Dry-Run Replay Plan ({run_id})[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
        )
        table.add_column("Step", justify="right", style=CYAN, width=6)
        table.add_column("Action")
        table.add_column("Risk", width=11)
        table.add_column("Status")
        for st in summary["steps"]:
            act = st["action"]
            act_txt = f"{act.get('action')} " + (str(act.get("url") or act.get("id") or ""))
            status_txt = f"[{YELLOW}]SKIP: {st['skip_reason']}[/]" if st.get("skip_reason") else f"[{GREEN}]REPLAY[/]"
            table.add_row(str(st["step"]), act_txt.strip(), st["risk"]["level"], status_txt)
        console.print(table)
    else:
        console.print(
            f"[{CYAN}]Replay finished:[/] executed={summary['executed']} skipped={summary['skipped']} failed={summary['failed']}"
        )
        if summary["failed"] > 0:
            raise typer.Exit(code=1)


@app.command(name="report")
def report_cmd(
    run_id: Optional[str] = typer.Argument(None, help="Run ID to generate an HTML report for."),
    batch: Optional[str] = typer.Option(None, "--batch", help="Generate HTML batch report for a queue ID."),
    open_browser: bool = typer.Option(False, "--open", help="Open the generated HTML report in default browser."),
    out: Optional[str] = typer.Option(None, "--out", help="Custom output HTML file path."),
) -> None:
    """Generate a self-contained single-file HTML report for a run or batch queue."""
    from spark_cli.reports.html import generate_batch_report, generate_run_report

    print_banner()
    if not run_id and not batch:
        console.print("[bold red]✘ Usage:[/bold red] spark report <run_id> OR spark report --batch <queue_id>")
        raise typer.Exit(code=1)

    try:
        out_path = Path(out).expanduser() if out else None
        if batch:
            report_path = generate_batch_report(batch, out_path=out_path)
        else:
            assert run_id is not None
            report_path = generate_run_report(run_id, out_path=out_path)
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(f"[{GREEN}]✔ HTML report saved:[/] {report_path}")
    if open_browser:
        import webbrowser

        webbrowser.open(report_path.resolve().as_uri())


# ============================================================================
# Stage 8C Commands: Scheduler, Notifications, and Hash-Approved Plugins
# ============================================================================


@schedule_app.callback(invoke_without_command=True)
def schedule_callback(ctx: typer.Context) -> None:
    """Show scheduled tasks when invoked without subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    schedule_list_cmd()


@schedule_app.command(name="list")
def schedule_list_cmd() -> None:
    """List scheduled Spark tasks (~/.spark/schedule.toml)."""
    from spark_cli.schedule.scheduler import load_schedules, next_run_after

    print_banner()
    entries = load_schedules()
    if not entries:
        console.print(
            f"[{YELLOW}]No scheduled tasks yet.[/] Add one with: "
            '[cyan]spark schedule add "0 9 * * *" https://example.com "summarize"[/cyan]'
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Scheduled Tasks (~/.spark/schedule.toml)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("ID", style=f"bold {CYAN}", no_wrap=True)
    table.add_column("Cron", style=YELLOW, no_wrap=True)
    table.add_column("Next Run", no_wrap=True)
    table.add_column("State", width=10)
    table.add_column("Last Status", width=14)
    table.add_column("Task")

    for e in entries:
        try:
            nxt = next_run_after(e.cron).strftime("%Y-%m-%d %H:%M")
        except Exception:
            nxt = "-"
        state_str = f"[{YELLOW}]paused[/]" if e.paused else f"[{GREEN}]active[/]"
        lst = e.last_status or "-"
        table.add_row(
            e.id,
            e.cron,
            nxt,
            state_str,
            lst,
            e.task[:50],
        )
    console.print(table)


@schedule_app.command(name="add")
def schedule_add_cmd(
    cron_expr: str = typer.Argument(..., help="5-field cron expression (e.g. '0 9 * * *' or '@daily')."),
    task_args: list[str] = typer.Argument(..., help="Optional URL followed by task description."),
    url: Optional[str] = typer.Option(None, "--url", help="Explicit target URL."),
    recipe: Optional[str] = typer.Option(None, "--recipe", help="Explicit recipe name."),
    profile: str = typer.Option("default", "--profile", help="Browser profile name."),
    approve_low_risk: Optional[str] = typer.Option(
        None,
        "--approve-low-risk",
        help="Comma-separated low-risk CAUTION kinds explicitly approved (e.g. extract,form_submit).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm schedule without prompt."),
) -> None:
    """Register a new recurring task in ~/.spark/schedule.toml (strict unattended mode)."""
    from spark_cli.schedule.scheduler import add_schedule, next_run_after, validate_cron

    print_banner()
    if url is None and len(task_args) >= 2 and task_args[0].startswith(("http://", "https://")):
        resolved_url = task_args[0]
        resolved_task = " ".join(task_args[1:])
    else:
        resolved_url = url
        resolved_task = " ".join(task_args)

    try:
        canonical = validate_cron(cron_expr)
        nxt = next_run_after(canonical).strftime("%Y-%m-%d %H:%M")
    except ValueError as err:
        console.print(f"[bold red]✘ Invalid cron:[/bold red] {err}")
        raise typer.Exit(code=1)

    low_risk = [x.strip() for x in (approve_low_risk or "").split(",") if x.strip()]
    console.print(
        Panel(
            f"[bold]Cron:[/bold] {canonical}  (next: {nxt})\n"
            f"[bold]Task:[/bold] {resolved_task}\n"
            f"[bold]URL:[/bold] {resolved_url or '-'}\n"
            f"[bold]Safety:[/bold] strict unattended (login/2FA/DANGEROUS -> pause & notify)\n"
            f"[bold]Low-risk pre-approvals:[/bold] {', '.join(low_risk) if low_risk else 'none (SAFE actions only)'}",
            title=f"[bold {YELLOW}]⚡ New Schedule Preview[/]",
            border_style=PURPLE,
        )
    )
    if not yes:
        if not typer.confirm("Save this recurring schedule?", default=False):
            console.print(f"[{YELLOW}]Schedule cancelled.[/]")
            return

    try:
        entry = add_schedule(
            canonical,
            resolved_task,
            url=resolved_url,
            recipe=recipe,
            profile=profile,
            approved_low_risk=low_risk,
        )
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(f"[{GREEN}]✔ Added schedule:[/] [bold {CYAN}]{entry.id}[/]")


@schedule_app.command(name="show")
def schedule_show_cmd(
    schedule_id: str = typer.Argument(..., help="Schedule ID (or unique prefix)."),
) -> None:
    """Show full configuration and last execution status for a schedule."""
    from spark_cli.schedule.scheduler import get_schedule, next_run_after

    print_banner()
    try:
        e = get_schedule(schedule_id)
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)

    nxt = next_run_after(e.cron).strftime("%Y-%m-%d %H:%M")
    console.print(
        Panel(
            f"[bold]ID:[/bold] {e.id}\n"
            f"[bold]Cron:[/bold] {e.cron} (next: {nxt})\n"
            f"[bold]Task:[/bold] {e.task}\n"
            f"[bold]URL:[/bold] {e.url or '-'}\n"
            f"[bold]Recipe:[/bold] {e.recipe or 'auto'}\n"
            f"[bold]Profile:[/bold] {e.profile}\n"
            f"[bold]Paused:[/bold] {e.paused}\n"
            f"[bold]Pre-approved low-risk:[/bold] {', '.join(e.approved_low_risk) or 'none'}\n"
            f"[bold]Last Run:[/bold] {e.last_run_at or '-'} | status={e.last_status or '-'} | run_id={e.last_run_id or '-'}\n"
            f"[bold]Last Error:[/bold] {e.last_error or '-'}",
            title=f"[bold {YELLOW}]⚡ Schedule Details[/]",
            border_style=PURPLE,
        )
    )


@schedule_app.command(name="pause")
def schedule_pause_cmd(
    schedule_id: str = typer.Argument(..., help="Schedule ID to pause."),
) -> None:
    """Pause an active schedule without deleting it."""
    from spark_cli.schedule.scheduler import pause_schedule

    print_banner()
    try:
        e = pause_schedule(schedule_id)
        console.print(f"[{YELLOW}]⏸ Paused schedule:[/] {e.id}")
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)


@schedule_app.command(name="resume")
def schedule_resume_cmd(
    schedule_id: str = typer.Argument(..., help="Schedule ID to resume."),
) -> None:
    """Resume a paused schedule."""
    from spark_cli.schedule.scheduler import resume_schedule

    print_banner()
    try:
        e = resume_schedule(schedule_id)
        console.print(f"[{GREEN}]▶ Resumed schedule:[/] {e.id}")
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)


@schedule_app.command(name="remove")
def schedule_remove_cmd(
    schedule_id: str = typer.Argument(..., help="Schedule ID to remove."),
) -> None:
    """Remove a schedule from ~/.spark/schedule.toml."""
    from spark_cli.schedule.scheduler import remove_schedule

    print_banner()
    try:
        e = remove_schedule(schedule_id)
        console.print(f"[{GREEN}]✔ Removed schedule:[/] {e.id}")
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)


@schedule_app.command(name="run-now")
def schedule_run_now_cmd(
    schedule_id: str = typer.Argument(..., help="Schedule ID to execute immediately."),
) -> None:
    """Run a scheduled task immediately using strict unattended safety rules."""
    from spark_cli.schedule.scheduler import run_schedule_now

    print_banner()
    try:
        updated = _run_async(run_schedule_now(schedule_id, console=console))
    except FileNotFoundError as err:
        console.print(f"[bold red]✘ Not Found:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(
        f"[{CYAN}]Schedule {updated.id}:[/] status=[bold]{updated.last_status}[/] "
        f"run_id={updated.last_run_id or '-'}"
    )
    if updated.last_error:
        console.print(f"[{YELLOW}]Detail:[/] {updated.last_error}")


@schedule_app.command(name="tick")
def schedule_tick_cmd() -> None:
    """Check due schedules once and run any active jobs whose cron time arrived."""
    from spark_cli.schedule.scheduler import tick_schedules

    ran = _run_async(tick_schedules(console=console))
    console.print(f"[{CYAN}]Schedule tick complete:[/] ran {len(ran)} due job(s).")


@schedule_app.command(name="install")
def schedule_install_cmd() -> None:
    """Install Spark's cron tick line into the user's crontab."""
    from spark_cli.schedule.scheduler import install_cron_tick

    print_banner()
    try:
        line = install_cron_tick()
        console.print(f"[{GREEN}]✔ Installed cron schedule runner:[/] {line}")
    except Exception as err:
        console.print(f"[bold red]✘ Install failed:[/bold red] {err}")
        raise typer.Exit(code=1)


@schedule_app.command(name="uninstall")
def schedule_uninstall_cmd() -> None:
    """Remove Spark's managed cron tick block from the user's crontab."""
    from spark_cli.schedule.scheduler import uninstall_cron_tick

    print_banner()
    try:
        removed = uninstall_cron_tick()
        if removed:
            console.print(f"[{GREEN}]✔ Removed Spark schedule entry from crontab.[/]")
        else:
            console.print(f"[{YELLOW}]No Spark cron entry found to remove.[/]")
    except Exception as err:
        console.print(f"[bold red]✘ Uninstall failed:[/bold red] {err}")
        raise typer.Exit(code=1)


@notify_app.command(name="test")
def notify_test_cmd() -> None:
    """Send a test desktop/Telegram notification (degrades gracefully if unavailable)."""
    from spark_cli.notify import dispatch_notification

    print_banner()
    res = dispatch_notification(
        "Spark CLI Test Notification",
        "Notification channel test succeeded cleanly.",
    )
    table = Table(
        title=f"[bold {YELLOW}]⚡ Notification Test Results[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
    )
    table.add_column("Channel", style=f"bold {CYAN}")
    table.add_column("Sent", width=8)
    table.add_column("Details")
    for ch, info in res.items():
        mark = f"[{GREEN}]yes[/]" if info["ok"] else f"[{YELLOW}]skip[/]"
        table.add_row(ch, mark, str(info["message"]))
    console.print(table)


@plugins_app.callback(invoke_without_command=True)
def plugins_callback(ctx: typer.Context) -> None:
    """List plugins when invoked without subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    plugins_list_cmd()


@plugins_app.command(name="list")
def plugins_list_cmd() -> None:
    """List local plugins in ~/.spark/plugins/ with SHA-256 verification status."""
    from spark_cli.plugins.manager import list_plugins

    print_banner()
    items = list_plugins()
    if not items:
        console.print(
            f"[{YELLOW}]No plugins installed in ~/.spark/plugins/.[/] "
            "Create one with: [cyan]spark plugins new my-plugin[/cyan]"
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Spark Plugins (~/.spark/plugins)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
    )
    table.add_column("Name", style=f"bold {CYAN}")
    table.add_column("Status")
    table.add_column("SHA-256", style="dim")
    table.add_column("Description / Path")

    for p in items:
        st = p["status"]
        st_fmt = f"[{GREEN}]{st}[/]" if st == "enabled" else (f"[{RED}]{st}[/]" if "tampered" in st else f"[{YELLOW}]{st}[/]")
        table.add_row(
            p["name"],
            st_fmt,
            str(p["sha256"])[:12],
            p.get("description") or p["path"],
        )
    console.print(table)


@plugins_app.command(name="new")
def plugins_new_cmd(
    name: str = typer.Argument(..., help="Plugin identifier (creates ~/.spark/plugins/<name>.py)."),
    description: str = typer.Option("", "--description", "-d", help="Short plugin description."),
) -> None:
    """Scaffold a starter disabled plugin in ~/.spark/plugins/."""
    from spark_cli.plugins.manager import scaffold_plugin

    print_banner()
    try:
        out_path = scaffold_plugin(name, description=description)
        console.print(
            f"[{GREEN}]✔ Created plugin (disabled by default):[/] {out_path}\n"
            f"[dim]Inspect the file, then run: spark plugins enable {Path(out_path).stem}[/dim]"
        )
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)


@plugins_app.command(name="enable")
def plugins_enable_cmd(
    name: str = typer.Argument(..., help="Plugin name to inspect, hash-approve, and enable."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve plugin SHA-256 hash without prompting."),
) -> None:
    """Approve SHA-256 hash and enable a plugin in ~/.spark/plugins/."""
    from spark_cli.plugins.manager import enable_plugin

    print_banner()
    try:
        entry = enable_plugin(name, yes=yes)
        console.print(
            f"[{GREEN}]✔ Enabled plugin:[/] {entry.name} (sha256={entry.sha256[:16]}...)"
        )
    except Exception as err:
        console.print(f"[bold red]✘ Cannot enable plugin:[/bold red] {err}")
        raise typer.Exit(code=1)


@plugins_app.command(name="disable")
def plugins_disable_cmd(
    name: str = typer.Argument(..., help="Plugin name to disable."),
) -> None:
    """Disable an enabled plugin cleanly."""
    from spark_cli.plugins.manager import disable_plugin

    print_banner()
    try:
        entry = disable_plugin(name)
        console.print(f"[{YELLOW}]Disabled plugin:[/] {entry.name}")
    except Exception as err:
        console.print(f"[bold red]✘ Error:[/bold red] {err}")
        raise typer.Exit(code=1)


# ============================================================================
# Stage 8D-1 Commands: Local User Profile & Letter Draft Engine
# ============================================================================


@profile_app.callback(invoke_without_command=True)
def profile_callback(ctx: typer.Context) -> None:
    """Display local user profile when invoked without subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    profile_show_cmd()


@profile_app.command(name="setup")
def profile_setup_cmd() -> None:
    """Ask once for sender details and save strictly to ~/.spark/user_profile.yaml."""
    from spark_cli.docs.profile import run_profile_setup

    print_banner()
    run_profile_setup(console=console)


@profile_app.command(name="show")
def profile_show_cmd() -> None:
    """Display saved local user profile (~/.spark/user_profile.yaml)."""
    from spark_cli.docs.profile import load_user_profile, render_profile_panel

    print_banner()
    render_profile_panel(load_user_profile(), console)


@profile_app.command(name="edit")
def profile_edit_cmd() -> None:
    """Update saved local user profile (~/.spark/user_profile.yaml)."""
    from spark_cli.docs.profile import run_profile_edit

    print_banner()
    run_profile_edit(console=console)


@app.command(name="letter-draft")
def letter_draft_cmd(
    request: str = typer.Argument(..., help="Natural-language request describing the letter."),
    length: str = typer.Option("normal", "--length", help="Body length: short | normal | long."),
    tone: str = typer.Option("formal", "--tone", help="Tone: formal | respectful | firm."),
    language: str = typer.Option("English", "--language", help="Letter language (default English)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip approval only when no fields were missing."),
) -> None:
    """Generate and approve a formal letter draft without opening a browser."""
    from spark_cli.docs.letters.generator import (
        approve_letter_spec,
        generate_letter_spec,
        save_letter_draft,
    )
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    provider = get_provider(cfg)

    try:
        gen = _run_async(
            generate_letter_spec(
                request,
                provider=provider,
                length=length,  # type: ignore[arg-type]
                tone=tone,  # type: ignore[arg-type]
                language=language,
                ask_missing=True,
                console=console,
            )
        )
    except Exception as exc:
        console.print(f"[bold red]✘ Failed to generate letter draft:[/bold red] {exc}")
        raise typer.Exit(code=1)

    approved, final_spec = _run_async(
        approve_letter_spec(
            gen.spec,
            provider=provider,
            console=console,
            yes=yes,
            had_missing_fields=gen.had_missing_fields,
        )
    )
    if not approved:
        console.print(f"[{YELLOW}]Letter draft cancelled (not saved).[/]")
        raise typer.Exit(code=0)

    json_path, txt_path = save_letter_draft(final_spec)
    console.print(
        f"[{GREEN}]✔ Saved letter draft:[/]\n"
        f"  JSON: [bold {CYAN}]{json_path}[/]\n"
        f"  Text: [bold {CYAN}]{txt_path}[/]"
    )


@app.command(name="doc-letter")
def doc_letter_cmd(
    request: Optional[str] = typer.Argument(
        None,
        help="Natural-language request describing the formal letter to write in Google Docs.",
    ),
    length: str = typer.Option("normal", "--length", help="Body length: short | normal | long."),
    tone: str = typer.Option("formal", "--tone", help="Tone: formal | respectful | firm."),
    language: str = typer.Option("English", "--language", help="Letter language (default English)."),
    fmt: str = typer.Option("both", "--format", help="Download format: docx | pdf | both."),
    local: bool = typer.Option(
        False,
        "--local",
        help="Build A4 .docx and PDF locally without opening Google Docs.",
    ),
    download_dir: Optional[str] = typer.Option(
        None, "--download-dir", help="Download folder override (must be allowlisted)."
    ),
    url: str = typer.Option("https://docs.new", "--url", help="Google Docs URL override."),
    copy: bool = typer.Option(False, "--copy", help="Copy resulting Google Docs URL to clipboard."),
    open_folder: bool = typer.Option(
        False, "--open", help="Open download folder via allowlisted desktop app."
    ),
    headless: Optional[bool] = typer.Option(
        None, "--headless/--show", help="Run browser headless or visible."
    ),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable live dashboard."),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip approval only when no fields were missing."
    ),
    yolo: bool = typer.Option(False, "--yolo", help="Skip CAUTION prompts (never BLOCKED)."),
    test_live: bool = typer.Option(
        False,
        "--test",
        help="Run guarded live Docs smoke test with fake data (requires SPARK_LIVE_TEST=1).",
    ),
) -> None:
    """Create a formal letter in Google Docs, download Word/PDF, and verify .docx content."""
    from datetime import date as _date
    import os as _os
    from spark_cli.docs.letters.generator import (
        LetterSpec,
        approve_letter_spec,
        generate_letter_spec,
    )
    from spark_cli.docs.letters.google_docs import GoogleDocLetterRecipe
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.runner import run_recipe

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile

    if test_live:
        if _os.environ.get("SPARK_LIVE_TEST") != "1":
            console.print(
                f"[{YELLOW}]Live Google Docs test is guarded.[/] "
                "Run with: [cyan]SPARK_LIVE_TEST=1 spark doc-letter --test --show[/cyan]"
            )
            raise typer.Exit(code=1)
        today_str = _date.today().strftime("%d %B %Y")
        fake_spec = LetterSpec(
            letter_type="leave",
            sender_name="Test Person",
            sender_designation="Analyst",
            sender_organization="Example Company",
            recipient_title="Manager",
            recipient_org="Example Company",
            date=today_str,
            subject="Spark Test - Leave Letter",
            salutation="Dear Manager,",
            paragraphs=[
                "I am writing to formally request leave for one day on "
                f"{today_str} to attend to a personal matter.",
                "All ongoing responsibilities have been documented cleanly for the day.",
            ],
            closing="Yours sincerely,",
            signature="Test Person\nAnalyst\nExample Company",
        )
        recipe = GoogleDocLetterRecipe()
        res = _run_async(
            run_recipe(
                recipe,
                {
                    "request": "Spark Test - Leave Letter",
                    "url": url,
                    "format": fmt,
                    "local": local,
                    "download_dir": download_dir or "",
                    "copy": copy,
                    "open_folder": open_folder,
                    "yes": True,
                    "_preapproved_spec": fake_spec,
                },
                config=cfg,
                ui=console,
                headless=False if headless is None else headless,
                yolo=yolo,
                profile=eff_profile,
                no_dashboard=no_dashboard,
            )
        )
        if not res.success:
            raise typer.Exit(code=1)
        return

    if not request:
        console.print("[bold red]✘ Usage:[/bold red] spark doc-letter \"<request>\" (or pass --test)")
        raise typer.Exit(code=1)

    provider = get_provider(cfg)
    gen = _run_async(
        generate_letter_spec(
            request,
            provider=provider,
            length=length,  # type: ignore[arg-type]
            tone=tone,  # type: ignore[arg-type]
            language=language,
            ask_missing=True,
            console=console,
        )
    )
    approved, final_spec = _run_async(
        approve_letter_spec(
            gen.spec,
            provider=provider,
            console=console,
            yes=yes,
            had_missing_fields=gen.had_missing_fields,
        )
    )
    if not approved:
        console.print(f"[{YELLOW}]Letter creation cancelled.[/]")
        raise typer.Exit(code=0)

    recipe = GoogleDocLetterRecipe()
    res = _run_async(
        run_recipe(
            recipe,
            {
                "request": request,
                "url": url,
                "format": fmt,
                "local": local,
                "download_dir": download_dir or "",
                "copy": copy,
                "open_folder": open_folder,
                "yes": yes and not gen.had_missing_fields,
                "_preapproved_spec": final_spec,
            },
            provider=provider,
            config=cfg,
            ui=console,
            headless=headless,
            yolo=yolo,
            profile=eff_profile,
            no_dashboard=no_dashboard,
        )
    )
    if not res.success:
        raise typer.Exit(code=1)


@app.command(name="letter")
def letter_cmd(
    request: str = typer.Argument(
        ...,
        help="Natural-language request describing the letter to generate.",
    ),
    local: bool = typer.Option(
        False,
        "--local",
        help="Build crisp A4 .docx and PDF locally without opening Google Docs.",
    ),
    fmt: str = typer.Option("both", "--format", help="Output format: docx | pdf | both."),
    length: str = typer.Option("normal", "--length", help="Body length: short | normal | long."),
    tone: str = typer.Option("formal", "--tone", help="Tone: formal | respectful | firm."),
    language: str = typer.Option("English", "--language", help="Letter language (default English)."),
    download_dir: Optional[str] = typer.Option(
        None, "--download-dir", help="Download folder override (must be allowlisted)."
    ),
    url: str = typer.Option("https://docs.new", "--url", help="Google Docs URL override."),
    copy: bool = typer.Option(False, "--copy", help="Copy resulting Google Docs URL to clipboard."),
    open_folder: bool = typer.Option(
        False, "--open", help="Open output folder via allowlisted desktop app."
    ),
    headless: Optional[bool] = typer.Option(
        None, "--headless/--show", help="Run browser headless or visible."
    ),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable live dashboard."),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip approval only when no fields were missing."
    ),
    yolo: bool = typer.Option(False, "--yolo", help="Skip CAUTION prompts (never BLOCKED)."),
) -> None:
    """Create a formal letter in Google Docs (or --local A4 .docx/PDF) — alias of `doc-letter`."""
    doc_letter_cmd(
        request=request,
        length=length,
        tone=tone,
        language=language,
        fmt=fmt,
        local=local,
        download_dir=download_dir,
        url=url,
        copy=copy,
        open_folder=open_folder,
        headless=headless,
        profile=profile,
        no_dashboard=no_dashboard,
        yes=yes,
        yolo=yolo,
        test_live=False,
    )


# ============================================================================
# Stage 8E-3 Command: Paper / Document From Reference Template
# ============================================================================


@app.command(name="paper-from-template")
def paper_from_template_cmd(
    template: str = typer.Option(..., "--template", "-t", help="Reference template (.docx/.dotx preferred, or .pdf)."),
    content: str = typer.Option(..., "--content", "-c", help="User content file (.docx/.md/.txt) or pasted text."),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Optional allowlisted output .docx path."),
    polish: bool = typer.Option(False, "--polish", help="Lightly tidy grammar without altering technical meaning."),
    max_pages: int = typer.Option(0, "--max-pages", help="Optional page limit for length warning."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve generated mapping without prompting."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable live dashboard."),
) -> None:
    """Format your content to match a reference .docx/.dotx or .pdf template (alias of `doc-from-reference`)."""
    from spark_cli.office.template_builder import DocFromReferenceRecipe
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.runner import run_recipe

    print_banner()
    cfg = load_config()
    provider = get_provider(cfg)
    recipe = DocFromReferenceRecipe()

    try:
        res = _run_async(
            run_recipe(
                recipe,
                {
                    "template": template,
                    "content": content,
                    "out": out or "",
                    "polish": polish,
                    "max_pages": max_pages,
                    "yes": yes,
                    "_console": console,
                },
                provider=provider,
                config=cfg,
                ui=console,
                no_dashboard=no_dashboard,
            )
        )
    except PermissionError as err:
        _handle_files_permission_error(err, template)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Paper build error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if not res.success:
        raise typer.Exit(code=1)


@app.command(name="fill-template")
def fill_template_cmd(
    template: Optional[str] = typer.Option(None, "--template", "-t", help="Path to local .pptx template."),
    canva: Optional[str] = typer.Option(None, "--canva", help="Optional Canva design/template URL."),
    content: Optional[str] = typer.Option(None, "--content", "-c", help="Content file (.docx/.txt/.md)."),
    text: Optional[str] = typer.Option(None, "--text", help="Inline text content (--text)."),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Allowlisted output .pptx path."),
    mode: str = typer.Option(
        "pptx",
        "--mode",
        help="Mode: pptx (default) or canva-live (unsupported: blocked by Canva).",
    ),
    download: Optional[str] = typer.Option(None, "--download", help="Download format in canva-live mode (pptx)."),
    max_pages: int = typer.Option(0, "--max-pages", help="Max pages to edit in canva-live mode (0 = all)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve fill plan without prompting."),
    test: bool = typer.Option(
        False,
        "--test",
        help="Guarded live check (requires SPARK_LIVE_TEST=1 and SPARK_TEST_CANVA_URL; prints Canva block/PPTX export instructions).",
    ),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility for canva-live."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="Disable live dashboard."),
) -> None:
    """Fill a .pptx presentation template locally or experimentally via Canva live mode."""
    from spark_cli.office.fill_template import CANVA_BLOCKED_GUIDANCE, FillTemplateRecipe
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.runner import run_recipe

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless
    provider = get_provider(cfg)
    recipe = FillTemplateRecipe()

    eff_canva = canva
    eff_mode = mode
    eff_text = text
    eff_max_pages = max_pages

    if test:
        if os.environ.get("SPARK_LIVE_TEST") != "1":
            console.print(
                f"[{YELLOW}]Live Canva test is guarded.[/] "
                "Run with: [cyan]SPARK_LIVE_TEST=1 SPARK_TEST_CANVA_URL=<url> spark fill-template --test --show --mode canva-live[/cyan]"
            )
            raise typer.Exit(code=1)
        env_url = os.environ.get("SPARK_TEST_CANVA_URL", "").strip()
        if not env_url:
            console.print(
                "[bold red]✘ SPARK_TEST_CANVA_URL is not set.[/bold red] "
                "Set SPARK_TEST_CANVA_URL before running `--test`."
            )
            raise typer.Exit(code=1)
        console.print(
            Panel(
                f"[bold {YELLOW}]{CANVA_BLOCKED_GUIDANCE}[/]",
                title=f"[bold {CYAN}]⚡ Live Canva Test (unsupported: blocked by Canva)[/]",
                border_style=YELLOW,
                padding=(0, 2),
            )
        )
        return

    try:
        res = _run_async(
            run_recipe(
                recipe,
                {
                    "template": template,
                    "canva": eff_canva,
                    "url": eff_canva,
                    "content": content,
                    "text": eff_text,
                    "out": out or "",
                    "mode": eff_mode,
                    "download": download or "",
                    "max_pages": eff_max_pages,
                    "yes": yes,
                    "_console": console,
                },
                provider=provider,
                config=cfg,
                ui=console,
                headless=eff_headless,
                profile=eff_profile,
                no_dashboard=no_dashboard,
            )
        )
    except PermissionError as err:
        _handle_files_permission_error(err, template or content or "")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ fill-template error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if test and eff_mode == "canva-live":
        console.print(
            f"[{YELLOW}]Reminder:[/] Delete the temporary copy created in Canva after reviewing the test output."
        )

    if not res.success:
        raise typer.Exit(code=1)


@app.command(name="pdf-analyze")
def pdf_analyze_cmd(
    file: str = typer.Argument(..., help="Allowlisted sample PDF file to inspect and classify."),
) -> None:
    """Inspect a PDF's structure, classification (acroform/flat_form/document/scanned), and fields/regions."""
    from spark_cli.pdfx.analyze import analyze_pdf

    print_banner()
    try:
        an = analyze_pdf(file)
    except PermissionError as err:
        _handle_files_permission_error(err, file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ PDF analyze error:[/bold red] {err}")
        raise typer.Exit(code=1)

    p0 = an.pages[0] if an.pages else None
    size_txt = f"{p0.width_pt:.0f}x{p0.height_pt:.0f}pt ({p0.orientation})" if p0 else "-"
    margins_txt = ", ".join(f"{k}={v:.0f}pt" for k, v in p0.margins_pt.items()) if p0 else "-"
    cols_txt = str(p0.columns) if p0 else "1"

    summary_lines = [
        f"[bold {CYAN}]File:[/] {an.path}",
        f"[bold {CYAN}]Classification:[/] [bold {YELLOW}]{an.classification}[/]  ([dim]engine={an.engine}, pages={an.page_count}, ocr={an.ocr_used}[/])",
        f"[bold {CYAN}]Page 1 Layout:[/] size={size_txt} · columns={cols_txt} · margins=({margins_txt})",
        f"[bold {CYAN}]Typography:[/] {an.body_font} {an.body_font_size}pt",
        f"[bold {CYAN}]Detected Elements:[/] fields={len(an.fields)}, blank_regions={len(an.regions)}, checkboxes={len(an.checkboxes)}, images={len(an.images)}",
    ]
    if an.headers:
        summary_lines.append(f"[bold {CYAN}]Headers:[/] {' | '.join(an.headers[:3])}")
    if an.footers:
        summary_lines.append(f"[bold {CYAN}]Footers:[/] {' | '.join(an.footers[:3])}")
    if an.notes:
        summary_lines.append(f"[{YELLOW}]Notes:[/] {'; '.join(an.notes)}")
    if an.warnings:
        summary_lines.append(f"[{YELLOW}]Warnings:[/] {'; '.join(an.warnings)}")
    console.print(Panel("\n".join(summary_lines), title=f"[bold {YELLOW}]⚡ PDF Analysis[/]", border_style=PURPLE, padding=(0, 2)))

    if an.fields:
        ft = Table(title="AcroForm Fields", box=box.ROUNDED, border_style=PURPLE, header_style=f"bold {YELLOW}")
        ft.add_column("Page", justify="right", width=5)
        ft.add_column("Name", style=f"bold {CYAN}")
        ft.add_column("Type", style="dim")
        ft.add_column("Label / Tooltip")
        ft.add_column("Current Value", style="dim")
        for fld in an.fields:
            ft.add_row(str(fld.page), fld.name, fld.field_type, fld.label or fld.tooltip or "-", fld.value or "-")
        console.print(ft)

    if an.regions or an.checkboxes:
        rt = Table(title="Detected Blank Regions & Checkboxes", box=box.ROUNDED, border_style=PURPLE, header_style=f"bold {YELLOW}")
        rt.add_column("Page", justify="right", width=5)
        rt.add_column("Kind", style="dim")
        rt.add_column("Label", style=f"bold {CYAN}")
        rt.add_column("BBox (pt)", style="dim")
        for reg in an.regions:
            rt.add_row(str(reg.page), reg.kind, reg.label, f"({reg.bbox[0]:.0f},{reg.bbox[1]:.0f},{reg.bbox[2]:.0f},{reg.bbox[3]:.0f})")
        for cb in an.checkboxes:
            rt.add_row(str(cb.page), "checkbox", cb.label, f"({cb.bbox[0]:.0f},{cb.bbox[1]:.0f},{cb.bbox[2]:.0f},{cb.bbox[3]:.0f})")
        console.print(rt)


@app.command(name="fill-pdf")
def fill_pdf_cmd(
    ref: str = typer.Option(..., "--ref", "-r", help="Sample PDF path (.pdf)."),
    content: Optional[str] = typer.Option(None, "--content", "-c", help="Content file (.txt/.md/.docx/.pdf)."),
    text: Optional[str] = typer.Option(None, "--text", help="Inline user content string."),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Allowlisted NEW output path."),
    mode: str = typer.Option("auto", "--mode", help="Mode: auto|acroform|flat|document."),
    flatten: bool = typer.Option(False, "--flatten", help="Flatten AcroForm fields after filling."),
    preview: bool = typer.Option(False, "--preview", help="Render PNG previews to ~/.spark/outputs/pdf-fill/."),
    blank_images: Optional[bool] = typer.Option(
        None,
        "--blank-images/--keep-images",
        help="Replace sample figures with empty frames (default ON for two-column papers) or keep sample images.",
    ),
    to_google_docs: bool = typer.Option(
        False,
        "--to-google-docs",
        help="EXPERIMENTAL: upload generated .docx to Google Drive and open in Google Docs (typed confirmation required).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve automatically when no slots are missing."),
) -> None:
    """Analyze a sample PDF and fill user content into its AcroForm fields, blank regions, or layout."""
    from spark_cli.pdfx.analyze import ScannedPdfError
    from spark_cli.pdfx.fill import run_pdf_fill_workflow
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    try:
        provider = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider = None

    try:
        _run_async(
            run_pdf_fill_workflow(
                ref=ref,
                content=content,
                text=text,
                out=out,
                mode=mode,
                flatten=flatten,
                preview=preview,
                yes=yes,
                blank_images=blank_images,
                to_google_docs=to_google_docs,
                provider=provider,
                console=console,
            )
        )
    except PermissionError as err:
        _handle_files_permission_error(err, out or ref)
        raise typer.Exit(code=1)
    except ScannedPdfError as err:
        console.print(f"[bold red]✘ {err}[/bold red]")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ fill-pdf error:[/bold red] {err}")
        raise typer.Exit(code=1)


@app.command(name="paper")
def paper_cmd(
    ref_arg: Optional[str] = typer.Argument(None, help="Optional reference paper path (.pdf/.docx/.dotx)."),
    ref: Optional[str] = typer.Option(None, "--ref", "-r", help="Reference paper path (.pdf/.docx/.dotx)."),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume a saved session ID from ~/.spark/papers/."),
    docs: Optional[bool] = typer.Option(None, "--docs/--no-docs", help="Write the approved paper in Google Docs after collection."),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Allowlisted folder for downloaded .docx and .pdf."),
    show: bool = typer.Option(False, "--show", help="Show the browser window while writing in Google Docs."),
    headless: bool = typer.Option(False, "--headless", help="Run browser headless while writing in Google Docs."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve collected plan automatically."),
) -> None:
    """Guided section-by-section paper writer from a PDF/DOCX reference paper."""
    from spark_cli.paper.collector import collect_paper_content, load_paper_project
    from spark_cli.paper.docs_writer import execute_google_docs_paper
    from spark_cli.pdfx.analyze import ScannedPdfError
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    try:
        provider = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider = None

    target_ref = ref or ref_arg
    try:
        if resume and docs is True:
            cand_proj = load_paper_project(resume)
            if cand_proj.status in ("approved", "completed"):
                project = cand_proj
            else:
                project = _run_async(
                    collect_paper_content(
                        ref_path=target_ref,
                        resume_id=resume,
                        provider=provider,
                        console=console,
                        yes=yes,
                    )
                )
        else:
            project = _run_async(
                collect_paper_content(
                    ref_path=target_ref,
                    resume_id=resume,
                    provider=provider,
                    console=console,
                    yes=yes,
                )
            )
    except PermissionError as err:
        _handle_files_permission_error(err, target_ref or "")
        raise typer.Exit(code=1)
    except ScannedPdfError as err:
        console.print(f"[bold red]✘ {err}[/bold red]")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ paper error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if project.status not in ("approved", "completed"):
        return

    should_write_docs = bool(docs)
    if docs is None:
        if yes:
            should_write_docs = False
        else:
            try:
                ans_docs = input("Write approved paper in Google Docs now? [y/n] ").strip().lower()
                should_write_docs = ans_docs in ("y", "yes")
            except (EOFError, KeyboardInterrupt):
                should_write_docs = False

    if not should_write_docs:
        return

    eff_headless = False if show else (True if headless else cfg.headless)
    try:
        from spark_cli.browser import BrowserSession

        async def _run_docs_flow() -> Any:
            docs_u = "https://docs.new?hl=en"
            drive_u = "https://drive.google.com/drive/u/0/my-drive?hl=en"
            env_d = os.environ.get("SPARK_TEST_DOCS_URL", "").strip()
            if env_d.startswith(("http://127.0.0.1:", "http://localhost:")):
                docs_u = env_d
            env_dr = os.environ.get("SPARK_TEST_DRIVE_URL", "").strip()
            if env_dr.startswith(("http://127.0.0.1:", "http://localhost:")):
                drive_u = env_dr
            async with BrowserSession(
                profile=cfg.profile,
                headless=eff_headless,
                downloads_dir=out or cfg.downloads_dir,
                config=cfg,
            ) as sess:
                return await execute_google_docs_paper(
                    project,
                    sess,
                    docs_url=docs_u,
                    drive_url=drive_u,
                    dl_dir=out,
                    provider=provider,
                    config=cfg,
                    ui=console,
                    yes=yes,
                )

        res = _run_async(_run_docs_flow())
        if not res.success:
            raise typer.Exit(code=1)
        fid_val = res.outputs.get("fidelity_score")
        aspects_map = res.outputs.get("aspect_scores") or {}
        aspects_line = ", ".join(f"{k}={v:.2f}" for k, v in aspects_map.items()) if aspects_map else "-"
        console.print(
            Panel(
                f"Route: {res.outputs.get('route_used') or '-'}\n"
                f"Title: {res.outputs.get('title')}\n"
                f"Google Docs URL: {res.outputs.get('doc_url') or '-'}\n"
                f"Word (.docx): {res.outputs.get('docx_path') or '-'}\n"
                f"PDF (.pdf): {res.outputs.get('pdf_path') or '-'}\n"
                f"Verification: {res.outputs.get('verification') or '-'}\n"
                f"Fidelity Score: {f'{fid_val:.2f}' if isinstance(fid_val, (int, float)) else '-'}\n"
                f"Aspect Scores: {aspects_line}\n"
                f"Side-by-side PNG: {res.outputs.get('side_by_side_path') or '-'}",
                title=f"[bold {YELLOW}]⚡ Google Docs Paper Complete[/]",
                border_style=GREEN,
            )
        )
    except PermissionError as err:
        _handle_files_permission_error(err, out or "")
        raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as err:
        console.print(f"[bold red]✘ Google Docs paper error:[/bold red] {err}")
        raise typer.Exit(code=1)


# ============================================================================
# Stage 8F-1 Commands: Read-Only Google Classroom Downloader
# ============================================================================


@classroom_app.callback(invoke_without_command=True)
def classroom_callback(ctx: typer.Context) -> None:
    """List Google Classroom courses when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    classroom_list_cmd()


@classroom_app.command(name="list")
def classroom_list_cmd(
    url: Optional[str] = typer.Option(None, "--url", help="Classroom URL override."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Run browser headless or visible."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
) -> None:
    """List enrolled Google Classroom classes (read-only)."""
    from spark_cli.classroom.downloader import CLASSROOM_URL, list_classes

    print_banner()
    cfg = load_config()
    eff_headless = cfg.headless if headless is None else headless
    eff_profile = profile or cfg.profile

    async def _run() -> list[Any]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await list_classes(
                sess,
                url=url or CLASSROOM_URL,
                headless=eff_headless,
                console=console,
            )

    try:
        courses = _run_async(_run())
    except Exception as err:
        console.print(f"[bold red]✘ Classroom list error:[/bold red] {err}")
        raise typer.Exit(code=1)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Google Classroom Courses ({len(courses)})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Class Name", style=f"bold {CYAN}")
    table.add_column("Section", style="dim")
    for idx, c in enumerate(courses, 1):
        table.add_row(str(idx), c.name, c.section or "-")
    console.print(table)


@classroom_app.command(name="download")
def classroom_download_cmd(
    class_name: Optional[str] = typer.Argument(None, help="Class name to download (fuzzy matched)."),
    topic: Optional[str] = typer.Option(None, "--topic", help="Filter by topic substring."),
    since: Optional[str] = typer.Option(None, "--since", help="Only items on/after YYYY-MM-DD."),
    kinds: Optional[str] = typer.Option(None, "--kinds", help="Comma-separated kinds: notes,slides,pdf,docs,sheets."),
    dest: Optional[str] = typer.Option(None, "--dest", help="Destination folder (default ~/Documents/Classroom)."),
    export_pdf: bool = typer.Option(False, "--pdf", help="Also export PDF for Docs/Slides/Sheets."),
    index_after: bool = typer.Option(False, "--index", help="Index destination folder after download."),
    url: Optional[str] = typer.Option(None, "--url", help="Classroom URL override."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm class, queue preview, and allowlist prompts."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Run browser headless or visible."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
    test_live: bool = typer.Option(
        False,
        "--test",
        help="Guarded read-only live smoke test (requires SPARK_LIVE_TEST=1): lists classes and downloads 1 small item.",
    ),
) -> None:
    """Download Google Classroom materials/attachments one by one via the resumable queue (read-only)."""
    from spark_cli.classroom.downloader import (
        CLASSROOM_URL,
        _process_single_attachment,
        download_classroom_items,
        enumerate_classwork,
        list_classes,
        resolve_classroom_dest,
    )

    print_banner()
    cfg = load_config()
    eff_headless = cfg.headless if headless is None else headless
    eff_profile = profile or cfg.profile

    if test_live:
        if os.environ.get("SPARK_LIVE_TEST") != "1":
            console.print(
                f"[{YELLOW}]Live Classroom test is guarded.[/] "
                "Run with: [cyan]SPARK_LIVE_TEST=1 spark classroom download --test --show[/cyan]"
            )
            raise typer.Exit(code=1)

        async def _live_smoke() -> None:
            temp_dest = Path.home() / "Documents" / "Classroom" / f"_live_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            safe_dest = resolve_classroom_dest(temp_dest, yes=yes, console=console)
            async with _lazy("BrowserSession")(
                profile=eff_profile,
                headless=False if headless is None else eff_headless,
                downloads_dir=str(safe_dest),
                config=cfg,
            ) as sess:
                courses = await list_classes(sess, url=url or CLASSROOM_URL, headless=False, console=console)
                if not courses:
                    console.print(f"[{YELLOW}]No classes returned on Classroom page.[/]")
                    return
                first = courses[0]
                console.print(f"[{CYAN}]First class:[/] {first.name} ({first.section or '-'})")
                atts = await enumerate_classwork(sess, first)
                target = next((a for a in atts if a.kind != "link"), None)
                if target is None:
                    console.print(f"[{YELLOW}]No downloadable attachment found in '{first.name}'.[/]")
                    return
                res = await _process_single_attachment(
                    target,
                    session=sess,
                    dest_root=safe_dest,
                    export_pdf=False,
                    manifest={},
                )
                console.print(
                    f"[{GREEN}]✔ Live smoke result:[/] status={res['status']} path={res.get('path') or '-'}"
                )

        try:
            _run_async(_live_smoke())
        except Exception as err:
            console.print(f"[bold red]✘ Live Classroom test failed:[/bold red] {err}")
            raise typer.Exit(code=1)
        return

    if not class_name:
        console.print("[bold red]✘ Usage:[/bold red] spark classroom download \"<class name>\"")
        raise typer.Exit(code=1)

    async def _run_dl() -> dict[str, Any]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await download_classroom_items(
                class_name,
                session=sess,
                url=url or CLASSROOM_URL,
                topic=topic,
                since=since,
                kinds=kinds,
                dest=dest,
                export_pdf=export_pdf,
                run_index=index_after,
                yes=yes,
                headless=eff_headless,
                console=console,
            )

    try:
        _run_async(_run_dl())
    except PermissionError as err:
        _handle_files_permission_error(err, dest or str(Path.home() / "Documents" / "Classroom"))
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Classroom download error:[/bold red] {err}")
        raise typer.Exit(code=1)


# ============================================================================
# Stage 8F-2 Commands: Class Notes -> Knowledge
# ============================================================================


@notes_app.callback(invoke_without_command=True)
def notes_callback(ctx: typer.Context) -> None:
    """List ingested class notes when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    notes_list_cmd()


@notes_app.command(name="add")
def notes_add_cmd(
    folder: str = typer.Argument(..., help="Allowlisted folder containing class notes."),
    class_name: Optional[str] = typer.Option(None, "--class", "-c", help="Class label (default: folder name)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm local RAG storage without prompting."),
) -> None:
    """Index a class notes folder and ingest into local RAG `class_notes` collection."""
    from spark_cli.classroom.notes import add_class_notes

    print_banner()
    try:
        res = add_class_notes(folder, class_name=class_name, yes=yes, console=console)
    except PermissionError as err:
        _handle_files_permission_error(err, folder)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Notes add error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if res.get("cancelled"):
        console.print(f"[{YELLOW}]Cancelled ingesting class notes.[/]")
        return
    console.print(
        f"[{GREEN}]✔ Ingested class '{res['class_name']}':[/] "
        f"{res['files']} file(s), {res['chunks']} chunk(s) into `class_notes`."
    )


@notes_app.command(name="ask")
def notes_ask_cmd(
    question: str = typer.Argument(..., help="Question to answer strictly from your class notes."),
    class_name: Optional[str] = typer.Option(None, "--class", "-c", help="Filter to a specific class."),
) -> None:
    """Answer a question from ingested class notes with file path + page/slide citations."""
    from spark_cli.classroom.notes import ask_class_notes

    print_banner()
    res = ask_class_notes(question, class_name=class_name)
    console.print(
        Panel(
            res["answer"],
            title=f"[bold {CYAN}]⚡ Class Notes Answer[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if res["citations"]:
        table = Table(
            title=f"[bold {YELLOW}]Citations[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Class", style=f"bold {CYAN}")
        table.add_column("File")
        table.add_column("Location", width=12)
        for cit in res["citations"]:
            table.add_row(cit["class_name"], cit["source"], cit["location"])
        console.print(table)
        console.print(f"[bold {YELLOW}]Cited paths:[/]")
        for i, cit in enumerate(res["citations"], 1):
            console.print(f"  {i}. {cit['source']} ({cit['location']})", soft_wrap=True, highlight=False)


@notes_app.command(name="summarize")
def notes_summarize_cmd(
    topic_or_file: str = typer.Argument(..., help="Topic in class notes or allowlisted file path."),
    fmt: str = typer.Option("md", "--format", help="Output format: md | docx."),
    out: Optional[str] = typer.Option(None, "--out", help="Optional allowlisted output path."),
) -> None:
    """Create a 1-page revision summary (.md or .docx) from your notes."""
    from spark_cli.classroom.notes import summarize_notes

    print_banner()
    try:
        res = summarize_notes(topic_or_file, fmt=fmt, out=out)
        console.print(f"[{GREEN}]✔ Saved revision summary:[/] {res['output']}")
    except PermissionError as err:
        _handle_files_permission_error(err, out or topic_or_file)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Notes summarize error:[/bold red] {err}")
        raise typer.Exit(code=1)


@notes_app.command(name="quiz")
def notes_quiz_cmd(
    topic: str = typer.Argument(..., help="Topic to quiz from ingested class notes."),
    questions: int = typer.Option(5, "--questions", "-n", help="Number of quiz questions."),
    qtype: str = typer.Option("mcq", "--type", help="Question type (mcq | short_answer | checkbox)."),
    class_name: Optional[str] = typer.Option(None, "--class", "-c", help="Filter notes by class."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip form preview confirmation."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
) -> None:
    """Generate a Google Forms quiz using only matching class notes."""
    from spark_cli.classroom.notes import quiz_from_class_notes

    print_banner()
    try:
        res = _run_async(
            quiz_from_class_notes(
                topic,
                questions=questions,
                qtype=qtype,
                class_name=class_name,
                yes=yes,
                headless=headless,
                console=console,
            )
        )
        console.print(
            f"[{GREEN}]✔ Quiz processed ({res['questions']} questions from {len(res['selected_files'])} file(s)).[/]"
        )
    except Exception as err:
        console.print(f"[bold red]✘ Notes quiz error:[/bold red] {err}")
        raise typer.Exit(code=1)


@notes_app.command(name="list")
def notes_list_cmd() -> None:
    """List classes stored in the local `class_notes` RAG collection."""
    from spark_cli.classroom.notes import list_class_notes

    print_banner()
    rows = list_class_notes()
    if not rows:
        console.print(f"[{YELLOW}]No class notes ingested yet. Run:[/] [cyan]spark notes add <folder>[/cyan]")
        return
    table = Table(
        title=f"[bold {YELLOW}]⚡ Class Notes Knowledge Base[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Class", style=f"bold {CYAN}")
    table.add_column("Files", justify="right")
    table.add_column("Chunks", justify="right")
    for r in rows:
        table.add_row(r["class_name"], str(r["file_count"]), str(r["chunk_count"]))
    console.print(table)


@notes_app.command(name="remove")
def notes_remove_cmd(
    class_name: str = typer.Argument(..., help="Class label to remove from `class_notes` RAG."),
) -> None:
    """Delete all stored `class_notes` RAG entries for a class."""
    from spark_cli.classroom.notes import remove_class_notes

    print_banner()
    removed = remove_class_notes(class_name)
    console.print(f"[{GREEN}]✔ Removed {removed} chunk(s) for class '{class_name}'.[/]")


# ============================================================================
# Stage 8G-1 Commands: Read-Only Gmail Search & Explain
# ============================================================================


def _render_mail_results_table(results: list[Any], query: str) -> None:
    table = Table(
        title=f"[bold {YELLOW}]⚡ Gmail Results ({len(results)}) — Query: {query}[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Sender", style=f"bold {CYAN}")
    table.add_column("Date", style="dim", width=12)
    table.add_column("Subject")
    table.add_column("Gist")
    for m in results:
        table.add_row(str(m.index), m.sender[:36], m.date, m.subject[:45], m.gist[:55])
    console.print(table)


@mail_app.command(name="search")
def mail_search_cmd(
    question: Optional[str] = typer.Argument(None, help="Natural-language email question or Gmail query."),
    max_results: int = typer.Option(25, "--max", help="Maximum results (default 25, max 50)."),
    url: Optional[str] = typer.Option(None, "--url", help="Gmail URL override."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Run translated query without prompting."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
    remember: bool = typer.Option(False, "--remember", help="Opt-in: keep search outcome note locally."),
    test_live: bool = typer.Option(
        False,
        "--test",
        help="Guarded read-only live smoke test (requires SPARK_LIVE_TEST=1).",
    ),
) -> None:
    """Search Gmail read-only via natural language -> translated Gmail query."""
    from spark_cli.mail.reader import GMAIL_URL, open_and_explain_mail, search_gmail
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless
    try:
        provider_inst = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider_inst = None

    if test_live:
        if os.environ.get("SPARK_LIVE_TEST") != "1":
            console.print(
                f"[{YELLOW}]Live Gmail test is guarded.[/] "
                "Run with: [cyan]SPARK_LIVE_TEST=1 spark mail --test --show[/cyan]"
            )
            raise typer.Exit(code=1)

        async def _live_mail_smoke() -> None:
            async with _lazy("BrowserSession")(
                profile=eff_profile,
                headless=False if headless is None else eff_headless,
                downloads_dir=cfg.downloads_dir,
                config=cfg,
            ) as sess:
                sr = await search_gmail(
                    sess,
                    "newer_than:7d",
                    url=url or GMAIL_URL,
                    max_results=5,
                    provider=provider_inst,
                    yes=True,
                    headless=False,
                    console=console,
                )
                rows = sr.get("results", [])
                _render_mail_results_table(rows, sr.get("query", "newer_than:7d"))
                if rows:
                    exp = await open_and_explain_mail(
                        sess,
                        1,
                        url=url or GMAIL_URL,
                        provider=provider_inst,
                        headless=False,
                        console=console,
                    )
                    console.print(
                        Panel(
                            f"[bold]{exp['subject']}[/bold]\n\n{exp['what_it_says']}",
                            title=f"[bold {CYAN}]⚡ First Mail Explanation[/]",
                            border_style=PURPLE,
                            padding=(0, 2),
                        )
                    )

        try:
            _run_async(_live_mail_smoke())
        except Exception as err:
            console.print(f"[bold red]✘ Live Gmail test failed:[/bold red] {err}")
            raise typer.Exit(code=1)
        return

    if not question:
        console.print('[bold red]✘ Usage:[/bold red] spark mail "<question>"')
        raise typer.Exit(code=1)

    async def _run() -> dict[str, Any]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await search_gmail(
                sess,
                question,
                url=url or GMAIL_URL,
                max_results=max_results,
                provider=provider_inst,
                yes=yes,
                headless=eff_headless,
                console=console,
            )

    try:
        res = _run_async(_run())
    except Exception as err:
        console.print(f"[bold red]✘ Gmail search error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if res.get("cancelled"):
        console.print(f"[{YELLOW}]Search cancelled.[/]")
        return
    _render_mail_results_table(res["results"], res["query"])
    if remember:
        console.print(f"[dim]--remember noted for query `{res['query']}` (mail bodies remain local-only).[/dim]")


@mail_app.command(name="open")
def mail_open_cmd(
    index: int = typer.Argument(..., help="1-based message number from the last Gmail search."),
    url: Optional[str] = typer.Option(None, "--url", help="Gmail URL override."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
) -> None:
    """Open message #N read-only, collapse quoted replies/signatures, and explain it locally."""
    from spark_cli.mail.reader import GMAIL_URL, open_and_explain_mail
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless
    try:
        provider_inst = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider_inst = None

    async def _run() -> dict[str, Any]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await open_and_explain_mail(
                sess,
                index,
                url=url or GMAIL_URL,
                provider=provider_inst,
                headless=eff_headless,
                console=console,
            )

    try:
        exp = _run_async(_run())
    except Exception as err:
        console.print(f"[bold red]✘ Mail open error:[/bold red] {err}")
        raise typer.Exit(code=1)

    lines = [
        f"[bold {YELLOW}]From:[/] {exp['sender']}",
        f"[bold {YELLOW}]Date:[/] {exp['date']}",
        f"[bold {YELLOW}]Subject:[/] {exp['subject']}",
        "",
        f"[bold {CYAN}]What it says:[/]\n{exp['what_it_says']}",
    ]
    if exp["required_from_user"]:
        lines.append("\n[bold yellow]Required from you:[/]\n" + "\n".join(f"• {x}" for x in exp["required_from_user"]))
    if exp["deadlines"]:
        lines.append("\n[bold yellow]Deadlines / Dates:[/]\n" + "\n".join(f"• {x}" for x in exp["deadlines"]))
    if exp["attachments"]:
        lines.append("\n[bold cyan]Attachments:[/]\n" + "\n".join(f"• {x}" for x in exp["attachments"]))

    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {CYAN}]⚡ Mail Explanation (#{index})[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@mail_app.command(name="actions")
def mail_actions_cmd(
    since: str = typer.Option("7d", "--since", help="Time window (e.g. 7d, 14d, 30d)."),
    url: Optional[str] = typer.Option(None, "--url", help="Gmail URL override."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
) -> None:
    """List recent emails containing deadlines or user action requests."""
    from spark_cli.mail.reader import GMAIL_URL, extract_mail_actions
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless
    try:
        provider_inst = get_provider(cfg, warn_on_fallback=False)
    except Exception:
        provider_inst = None

    async def _run() -> list[dict[str, Any]]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await extract_mail_actions(
                sess,
                since=since,
                url=url or GMAIL_URL,
                provider=provider_inst,
                headless=eff_headless,
                console=console,
            )

    try:
        items = _run_async(_run())
    except Exception as err:
        console.print(f"[bold red]✘ Mail actions error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if not items:
        console.print(f"[{CYAN}]No deadline/action emails found in the last {since}.[/]")
        return

    table = Table(
        title=f"[bold {YELLOW}]⚡ Emails Requiring Action (last {since})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Sender", style=f"bold {CYAN}")
    table.add_column("Date", style="dim", width=12)
    table.add_column("Subject")
    table.add_column("Action Hint")
    for it in items:
        table.add_row(str(it["index"]), it["sender"][:30], it["date"], it["subject"][:40], it["action_hint"][:50])
    console.print(table)


@mail_app.command(name="attachments")
def mail_attachments_cmd(
    index: int = typer.Argument(..., help="1-based message number."),
    download: bool = typer.Option(False, "--download", help="Download safe non-executable attachments into ~/Documents/MailAttachments."),
    dest: Optional[str] = typer.Option(None, "--dest", help="Allowlisted destination folder override."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm allowlist addition without prompting."),
    url: Optional[str] = typer.Option(None, "--url", help="Gmail URL override."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
) -> None:
    """List or safely download non-executable attachments for message #N."""
    from spark_cli.mail.reader import GMAIL_URL, download_mail_attachments

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless

    async def _run() -> dict[str, Any]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await download_mail_attachments(
                sess,
                index,
                download=download,
                dest=dest,
                yes=yes,
                url=url or GMAIL_URL,
                headless=eff_headless,
                console=console,
            )

    try:
        res = _run_async(_run())
    except PermissionError as err:
        _handle_files_permission_error(err, dest or str(Path.home() / "Documents" / "MailAttachments"))
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Attachments error:[/bold red] {err}")
        raise typer.Exit(code=1)

    table = Table(
        title=f"[bold {YELLOW}]⚡ Attachments ({res['subject']})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Filename", style=f"bold {CYAN}")
    table.add_column("Status")
    table.add_column("Saved Path", style="dim")
    for att in res["attachments"]:
        st = att["status"]
        st_fmt = f"[{GREEN}]{st}[/]" if st == "downloaded" else (f"[{RED}]{st}[/]" if "blocked" in st else f"[{YELLOW}]{st}[/]")
        table.add_row(att["name"], st_fmt, att["path"])
    console.print(table)


@mail_app.command(name="draft-reply")
def mail_draft_reply_cmd(
    index: int = typer.Argument(..., help="1-based message number."),
    points: str = typer.Option(..., "--points", help="Key points to include in the reply draft."),
    url: Optional[str] = typer.Option(None, "--url", help="Gmail URL override."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
) -> None:
    """Draft a reply as terminal text ONLY (never opens Compose or sends)."""
    from spark_cli.mail.reader import GMAIL_URL, draft_reply_terminal
    from spark_cli.providers.factory import get_provider

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless
    provider_inst = get_provider(cfg, warn_on_fallback=False)

    async def _run() -> dict[str, Any]:
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await draft_reply_terminal(
                sess,
                index,
                points=points,
                url=url or GMAIL_URL,
                provider=provider_inst,
                headless=eff_headless,
                console=console,
            )

    try:
        res = _run_async(_run())
    except Exception as err:
        console.print(f"[bold red]✘ Draft reply error:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold {YELLOW}]To:[/] {res['to']}\n"
            f"[bold {YELLOW}]Subject:[/] {res['subject']}\n\n"
            f"{res['draft']}\n\n"
            "[dim](Terminal preview only — never sent.)[/dim]",
            title=f"[bold {CYAN}]⚡ Draft Reply[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@mail_app.command(name="send-files")
def mail_send_files_cmd(
    folder: Optional[str] = typer.Argument(None, help="Allowlisted folder containing files to send."),
    to: Optional[str] = typer.Option(None, "--to", help="Recipient email address."),
    map_csv: Optional[str] = typer.Option(None, "--map", help="CSV file mapping filename -> recipient."),
    cc: Optional[str] = typer.Option(None, "--cc", help="Optional CC email address(es)."),
    bcc: Optional[str] = typer.Option(None, "--bcc", help="Optional BCC email address(es)."),
    subject_template: Optional[str] = typer.Option(
        None, "--subject-template", help="Subject template ({filename}, {stem}, {size}, {recipient})."
    ),
    body_template: Optional[str] = typer.Option(
        None, "--body-template", help="Body template ({filename}, {size}, {recipient})."
    ),
    bundle: bool = typer.Option(False, "--bundle", help="Attach all eligible files into one mail per recipient."),
    draft: bool = typer.Option(False, "--draft", help="Save Gmail drafts instead of sending."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview plan without sending or opening Compose."),
    polish: bool = typer.Option(False, "--polish", help="Tidy subject/body grammar locally before preview."),
    allow_resend: bool = typer.Option(False, "--allow-resend", help="Override SHA-256 + recipient dedupe."),
    max_recipients: int = typer.Option(25, "--max-recipients", help="Safety cap on distinct recipients (default 25)."),
    test: bool = typer.Option(
        False,
        "--test",
        help="Guarded live self-test (requires SPARK_LIVE_TEST=1 and SPARK_TEST_EMAIL).",
    ),
    yolo: bool = typer.Option(False, "--yolo", help="Always refused for gmail-send-files."),
    url: Optional[str] = typer.Option(None, "--url", help="Gmail Compose URL override."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Browser visibility."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Browser profile override."),
) -> None:
    """Send files via Gmail Compose one by one (or bundled) with strict typed confirmation & dedupe."""
    import tempfile
    from spark_cli.mail.sender import (
        GMAIL_COMPOSE_URL,
        assert_gmail_send_interactive,
        send_files_via_gmail,
        validate_recipient_email,
    )
    from spark_cli.providers.factory import get_provider
    from spark_cli.safety import add_allowed_root, remove_allowed_root

    print_banner()
    cfg = load_config()
    eff_profile = profile or cfg.profile
    eff_headless = cfg.headless if headless is None else headless

    try:
        assert_gmail_send_interactive(yolo=yolo, config=cfg)
    except PermissionError as err:
        console.print(f"[bold red]✘ Safety refusal:[/bold red] {err}")
        raise typer.Exit(code=1)

    if test:
        if os.environ.get("SPARK_LIVE_TEST") != "1":
            console.print(
                f"[{YELLOW}]Live Gmail send test is guarded.[/] "
                "Run with: [cyan]SPARK_LIVE_TEST=1 SPARK_TEST_EMAIL=you@example.com spark mail send-files --test --show[/cyan]"
            )
            raise typer.Exit(code=1)
        raw_test_email = os.environ.get("SPARK_TEST_EMAIL", "").strip()
        if not raw_test_email:
            console.print(
                "[bold red]✘ SPARK_TEST_EMAIL is not set.[/bold red] "
                "Set SPARK_TEST_EMAIL to your destination address before running `--test`."
            )
            raise typer.Exit(code=1)
        try:
            test_recipient = validate_recipient_email(raw_test_email)
        except ValueError as err:
            console.print(f"[bold red]✘ Invalid SPARK_TEST_EMAIL:[/bold red] {err}")
            raise typer.Exit(code=1)

        temp_dir = Path(tempfile.mkdtemp(prefix="spark_mail_test_"))
        dummy_file = temp_dir / "spark-test-note.txt"
        dummy_file.write_text("Spark CLI self-test attachment. Please ignore.\n", encoding="utf-8")
        add_allowed_root(temp_dir)
        try:
            async def _run_live_test() -> dict[str, Any]:
                async with _lazy("BrowserSession")(
                    profile=eff_profile,
                    headless=False if headless is None else eff_headless,
                    downloads_dir=cfg.downloads_dir,
                    config=cfg,
                ) as sess:
                    return await send_files_via_gmail(
                        temp_dir,
                        session=sess,
                        to=test_recipient,
                        subject_template="Spark Test - ignore",
                        body_template="Hello,\n\nAttached dummy self-test file: {filename}.\n\nRegards",
                        draft=draft,
                        dry_run=dry_run,
                        allow_resend=True,
                        yolo=yolo,
                        compose_url=url or GMAIL_COMPOSE_URL,
                        config=cfg,
                        console=console,
                    )

            res = _run_async(_run_live_test())
        except Exception as err:
            console.print(f"[bold red]✘ Live send self-test failed:[/bold red] {err}")
            raise typer.Exit(code=1)
        finally:
            try:
                remove_allowed_root(temp_dir)
            except Exception:
                pass
            shutil.rmtree(temp_dir, ignore_errors=True)

        console.print(
            f"[bold {GREEN}]✔ Live self-test finished:[/] sent={res['sent']}, drafted={res['drafted']}, failed={res['failed']}"
        )
        return

    if not folder:
        console.print("[bold red]✘ Missing <folder> argument.[/bold red] Pass an allowlisted folder or `--test`.")
        raise typer.Exit(code=1)

    try:
        provider_inst = get_provider(cfg, warn_on_fallback=False) if polish else None
    except Exception:
        provider_inst = None

    async def _run_send() -> dict[str, Any]:
        if dry_run:
            return await send_files_via_gmail(
                folder,
                session=None,
                to=to,
                map_csv=map_csv,
                cc=cc,
                bcc=bcc,
                subject_template=subject_template,
                body_template=body_template,
                bundle=bundle,
                draft=draft,
                dry_run=True,
                max_recipients=max_recipients,
                allow_resend=allow_resend,
                polish=polish,
                yolo=yolo,
                compose_url=url or GMAIL_COMPOSE_URL,
                provider=provider_inst,
                config=cfg,
                console=console,
            )
        async with _lazy("BrowserSession")(
            profile=eff_profile,
            headless=eff_headless,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            return await send_files_via_gmail(
                folder,
                session=sess,
                to=to,
                map_csv=map_csv,
                cc=cc,
                bcc=bcc,
                subject_template=subject_template,
                body_template=body_template,
                bundle=bundle,
                draft=draft,
                dry_run=False,
                max_recipients=max_recipients,
                allow_resend=allow_resend,
                polish=polish,
                yolo=yolo,
                compose_url=url or GMAIL_COMPOSE_URL,
                provider=provider_inst,
                config=cfg,
                console=console,
            )

    try:
        res = _run_async(_run_send())
    except PermissionError as err:
        _handle_files_permission_error(err, folder)
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Gmail send error:[/bold red] {err}")
        raise typer.Exit(code=1)

    summary_line = (
        f"Sent={res['sent']} | Drafted={res['drafted']} | Failed={res['failed']} | Skipped duplicates={res['skipped_duplicates']}"
    )
    if res.get("stop_reason"):
        console.print(f"[bold {RED}]⚠ Queue stopped early:[/bold {RED}] {res['stop_reason']}")
    console.print(
        Panel(
            summary_line + (f"\nResult CSV: {res['csv_path']}" if res.get("csv_path") else ""),
            title=f"[bold {CYAN}]⚡ Gmail Send Summary[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if res.get("failed", 0) > 0 or res.get("stop_reason"):
        raise typer.Exit(code=1)


# ============================================================================
# Stage 9A Commands: Privacy-Audited Dataset Builder (`spark dataset`)
# ============================================================================


@dataset_app.callback(invoke_without_command=True)
def dataset_callback(ctx: typer.Context) -> None:
    """Show dataset stats when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    dataset_stats_cmd()


@dataset_app.command(name="stats")
def dataset_stats_cmd(
    path: Optional[str] = typer.Option(None, "--dir", help="Dataset directory override."),
) -> None:
    """Show counts of opted-in runs and exported training examples by source and action type."""
    from spark_cli.train.dataset import get_dataset_stats

    print_banner()
    st = get_dataset_stats(path)
    console.print(
        Panel(
            f"[bold]Dataset Directory:[/bold] {st['dataset_dir']}\n"
            f"[bold]Opted-In Real Runs:[/bold] {st['included_runs_count']}\n"
            f"[bold]Exported Examples:[/bold] {st['total_exported']}\n"
            f"[bold]Files Present:[/bold] {', '.join(st['files']) or '(none yet — run spark dataset build)'}",
            title=f"[bold {CYAN}]⚡ Dataset Stats[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if st["by_source"]:
        src_tbl = Table(title="Counts by Source", box=box.ROUNDED, header_style=f"bold {CYAN}", border_style=PURPLE)
        src_tbl.add_column("Source")
        src_tbl.add_column("Count", justify="right")
        for k, v in sorted(st["by_source"].items()):
            src_tbl.add_row(k, str(v))
        console.print(src_tbl)
    if st["by_action"]:
        act_tbl = Table(title="Counts by Action Type", box=box.ROUNDED, header_style=f"bold {CYAN}", border_style=PURPLE)
        act_tbl.add_column("Action Type")
        act_tbl.add_column("Count", justify="right")
        for k, v in sorted(st["by_action"].items()):
            act_tbl.add_row(k, str(v))
        console.print(act_tbl)


@dataset_app.command(name="include")
def dataset_include_cmd(
    run_id: str = typer.Argument(..., help="Successful allowlisted run ID to opt in to dataset export."),
) -> None:
    """Explicitly opt-in a completed run on the safe recipe whitelist."""
    from spark_cli.train.dataset import include_run_in_dataset

    print_banner()
    cfg = load_config()
    try:
        runs = include_run_in_dataset(run_id, config=cfg)
    except PermissionError as err:
        console.print(f"[bold red]✘ Privacy / Whitelist Refusal:[/bold red] {err}")
        raise typer.Exit(code=1)
    except Exception as err:
        console.print(f"[bold red]✘ Cannot include run:[/bold red] {err}")
        raise typer.Exit(code=1)
    console.print(f"[bold {GREEN}]✔ Run opted in:[/] {run_id} (total included={len(runs)})")


@dataset_app.command(name="exclude")
def dataset_exclude_cmd(
    run_id: str = typer.Argument(..., help="Run ID to remove from the dataset opt-in manifest."),
) -> None:
    """Remove a run ID from dataset opt-in."""
    from spark_cli.train.dataset import exclude_run_from_dataset

    print_banner()
    runs = exclude_run_from_dataset(run_id)
    console.print(f"[bold {YELLOW}]✔ Run excluded:[/] {run_id} (remaining included={len(runs)})")


@dataset_app.command(name="build")
def dataset_build_cmd(
    out: Optional[str] = typer.Option(None, "--out", help="Output folder (default ~/.spark/dataset/export)."),
    max_examples: int = typer.Option(2000, "--max", help="Maximum action training examples (default 2000)."),
    synth_count: int = typer.Option(2000, "--synth", help="Synthetic episodes count cap (default 2000)."),
    val_split: float = typer.Option(0.05, "--val-split", help="Validation fraction (default 0.05)."),
    seed: int = typer.Option(42, "--seed", help="Random seed for synthetic reproducibility."),
) -> None:
    """Build chat JSONL train/val splits, content-gen set, dataset_card.md, and run strict privacy audit."""
    from spark_cli.train.dataset import build_dataset

    print_banner()
    cfg = load_config()
    try:
        res = build_dataset(
            out_dir=out,
            max_examples=max_examples,
            synth_count=synth_count,
            val_split=val_split,
            seed=seed,
            config=cfg,
        )
    except Exception as err:
        console.print(f"[bold red]✘ Dataset build failed:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]Output Dir:[/bold] {res.out_dir}\n"
            f"[bold]Train / Val:[/bold] {res.train_count} / {res.val_count} (total {res.total_examples})\n"
            f"[bold]Content-Gen Set:[/bold] {res.content_count}\n"
            f"[bold]Audit:[/bold] [{GREEN}]PASSED[/] (0 hits across {res.audit.records_scanned} records)\n"
            f"[bold]Card:[/bold] {res.card_path}",
            title=f"[bold {CYAN}]⚡ Dataset Built & Audited[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@dataset_app.command(name="audit")
def dataset_audit_cmd(
    path: Optional[str] = typer.Argument(None, help="Dataset folder to audit (default ~/.spark/dataset/export)."),
) -> None:
    """Scan all dataset JSONL files for emails, phones, tokens, profile terms, and blocklist hits."""
    from spark_cli.train.dataset import _default_export_dir, audit_dataset

    print_banner()
    target = Path(path).expanduser().resolve() if path else _default_export_dir()
    try:
        res = audit_dataset(target)
    except Exception as err:
        console.print(f"[bold red]✘ Audit error:[/bold red] {err}")
        raise typer.Exit(code=1)

    if res.passed:
        console.print(
            f"[bold {GREEN}]✔ Dataset audit PASSED:[/] 0 hits across {res.records_scanned} records in {res.files_scanned} file(s)."
        )
        return

    console.print(
        f"[bold red]✘ Dataset audit FAILED:[/] {len(res.hits)} hit(s) detected across {res.files_scanned} file(s):"
    )
    for h in res.hits[:20]:
        console.print(f"  • {h.file}:{h.line_no} [{h.rule}] -> {h.sample}")
    raise typer.Exit(code=1)


# ============================================================================
# Stage 9B Commands: Training Bundle Packager & Dry-Run (`spark train`)
# ============================================================================


@train_app.command(name="pack")
def train_pack_cmd(
    dataset_dir: Optional[str] = typer.Option(None, "--dataset-dir", help="Dataset export folder override."),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Output zip file path under ~/.spark/train/."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Rebuild & audit dataset before packing."),
) -> None:
    """Package audited dataset + LoRA scripts + Colab notebook into a single zip in ~/.spark/train/."""
    from spark_cli.train.bundle import pack_training_bundle

    print_banner()
    cfg = load_config()
    try:
        res = pack_training_bundle(dataset_dir=dataset_dir, out_zip=out, rebuild=rebuild, config=cfg)
    except Exception as err:
        console.print(f"[bold red]✘ Train pack failed:[/bold red] {err}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]Bundle Zip:[/bold] {res['zip_path']}\n"
            f"[bold]Audited Records:[/bold] {res['audit_records']} (PASSED)\n"
            f"[bold]Files Included:[/bold] {', '.join(res['files'])}\n\n"
            "[bold yellow]Colab / Kaggle GPU Steps:[/bold yellow]\n"
            "1. Open Google Colab (or Kaggle) and select Runtime > T4 GPU.\n"
            "2. Open colab_train.ipynb and upload this zip when prompted (NEVER share publicly).\n"
            "3. Choose BASE_MODEL_SIZE ('1.5B', '3B', or '7B') and run all cells (~15-35 min).\n"
            "4. Download spark-tuned-gguf.zip and unzip locally.\n"
            "5. Import locally with: [cyan]spark models import-gguf ./spark-tuned-q4_k_m.gguf --name spark-tuned[/cyan]",
            title=f"[bold {CYAN}]⚡ Training Bundle Ready[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


@train_app.command(name="dry-run")
def train_dry_run_cmd(
    dataset_dir: Optional[str] = typer.Option(None, "--dataset-dir", help="Dataset folder override."),
    base_model: str = typer.Option("3B", "--base-model", help="Base model ID or alias (1.5B, 3B, 7B)."),
    limit: int = typer.Option(20, "--limit", help="Number of examples to validate/tokenize."),
) -> None:
    """Validate chat JSONL schema locally in seconds (never downloads weights on low-RAM CPU hosts)."""
    from spark_cli.train.bundle import dry_run_training_bundle

    print_banner()
    try:
        res = dry_run_training_bundle(dataset_dir=dataset_dir, base_model=base_model, sample_limit=limit)
    except Exception as err:
        console.print(f"[bold red]✘ Train dry-run failed:[/bold red] {err}")
        raise typer.Exit(code=1)

    tok_line = (
        f"Tokenized locally: {res['tokenized_count']} examples (avg={res['avg_tokens']}, max={res['max_tokens']} tokens)"
        if res["tokenizer_cached"]
        else "Local tokenizer not cached: JSONL chat schema validated offline without downloading model weights."
    )
    console.print(
        Panel(
            f"[bold]Schema Valid:[/bold] [{GREEN}]YES[/] ({res['samples_checked']} samples from {res['source']})\n"
            f"[bold]Target Base Model:[/bold] {res['base_model']}\n"
            f"[bold]Tokenizer Check:[/bold] {tok_line}",
            title=f"[bold {CYAN}]⚡ Train Dry-Run[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


# ============================================================================
# Stage 9C Commands: Local Mock Evaluation Harness (`spark eval`)
# ============================================================================


@eval_app.command(name="run")
def eval_run_cmd(
    model: Optional[str] = typer.Option(None, "--model", help="Model identifier to evaluate (default: active config model)."),
    suite: str = typer.Option("basic", "--suite", help="Benchmark suite: basic (20 tasks) or quick (6 tasks)."),
    limit: int = typer.Option(0, "--limit", help="Optional cap on number of tasks to execute."),
) -> None:
    """Run local mock-page benchmark ('basic' or 'quick') and save metrics to ~/.spark/eval/."""
    from spark_cli.train.eval import render_eval_report, run_eval

    print_banner()
    cfg = load_config()
    target_model = model or cfg.model
    try:
        report = _run_async(run_eval(target_model, suite=suite, limit=limit, config=cfg, console=console))
    except Exception as err:
        console.print(f"[bold red]✘ Eval run failed:[/bold red] {err}")
        raise typer.Exit(code=1)

    render_eval_report(report, console=console)


@eval_app.command(name="compare")
def eval_compare_cmd(
    model_a: str = typer.Argument(..., help="Baseline model name."),
    model_b: str = typer.Argument(..., help="Candidate model name."),
) -> None:
    """Compare the latest saved eval reports for two models side by side."""
    from spark_cli.train.eval import compare_eval_reports

    print_banner()
    try:
        compare_eval_reports(model_a, model_b, console=console)
    except Exception as err:
        console.print(f"[bold red]✘ Eval compare failed:[/bold red] {err}")
        raise typer.Exit(code=1)


# ============================================================================
# Stage 10A Command: Full-Repo Release Audit (`spark audit-repo`)
# ============================================================================


@app.command(name="audit-repo")
def audit_repo_cmd(
    repo_dir: Optional[str] = typer.Option(None, "--path", help="Repository root to scan (default: current directory)."),
    history: bool = typer.Option(True, "--history/--no-history", help="Scan full git log history for token patterns."),
    strict_history: bool = typer.Option(False, "--strict-history", help="Fail exit code if git history contains token hits."),
) -> None:
    """Scan working tree, tracked files, and git history for secrets, PII, large files, and stray/junk artifacts."""
    from spark_cli.audit_repo import audit_repository

    print_banner()
    try:
        rep = audit_repository(repo_dir, include_history=history, strict_history=strict_history)
    except Exception as err:
        console.print(f"[bold red]✘ Repo audit error:[/bold red] {err}")
        raise typer.Exit(code=1)

    status_badge = f"[{GREEN}]PASS[/]" if rep.passed else f"[{RED}]FAIL[/]"
    console.print(
        Panel(
            f"[bold]Repository:[/bold] {rep.repo_root}\n"
            f"[bold]Files Scanned:[/bold] {rep.files_scanned}\n"
            f"[bold]Tree Findings:[/bold] {len(rep.tree_findings)}\n"
            f"[bold]History Token Findings:[/bold] {len(rep.history_findings)} (reported without rewriting history)\n"
            f"[bold]Overall Status:[/bold] {status_badge}",
            title=f"[bold {CYAN}]⚡ Repository Audit[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    if rep.tree_findings:
        t = Table(title="Working Tree & Tracked Findings", box=box.ROUNDED, header_style=f"bold {CYAN}", border_style=RED)
        t.add_column("Location")
        t.add_column("Category")
        t.add_column("Detail")
        for f in rep.tree_findings[:30]:
            t.add_row(f.location, f.category, f.detail)
        console.print(t)
    if rep.history_findings:
        ht = Table(title="Git History Token Report (Read-Only)", box=box.ROUNDED, header_style=f"bold {CYAN}", border_style=YELLOW)
        ht.add_column("Commit / File")
        ht.add_column("Pattern")
        ht.add_column("Detail")
        for f in rep.history_findings[:20]:
            ht.add_row(f.location, f.category, f.detail)
        console.print(ht)

    if not rep.passed:
        raise typer.Exit(code=1)


# ============================================================================
# Stage 10B Command: Fast Offline Diagnostic (`spark selftest`)
# ============================================================================


@app.command(name="selftest")
def selftest_cmd() -> None:
    """Run fast offline diagnostic (<60s) across config, safety, browser, queue, index, office, and Ollama."""
    from spark_cli.selftest import run_selftest

    print_banner()
    rep = _run_async(run_selftest(console=console))
    console.print(
        f"\n[{'bold green' if rep.passed else 'bold red'}]"
        f"{'✔ Selftest PASSED' if rep.passed else '✘ Selftest FAILED'} "
        f"({rep.total_duration_s:.2f}s)[/{'bold green' if rep.passed else 'bold red'}]"
    )
    if not rep.passed:
        raise typer.Exit(code=1)


# ============================================================================
# Stage 11B Command: Feature Status Screen (`spark status`)
# ============================================================================


@app.command(name="status")
def status_cmd(
    features: Optional[list[str]] = typer.Argument(
        None,
        help="Optional feature IDs or aliases to probe when --live is passed.",
    ),
    live: bool = typer.Option(
        False,
        "--live",
        help="Run read-only browser probes on Google features (prompts before launching).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Confirm live read-only probes without prompting.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print machine-readable JSON status report.",
    ),
) -> None:
    """Inspect health of all Spark features (offline <5s by default, or read-only --live)."""
    from spark_cli.status import (
        collect_offline_status,
        render_status_report,
        resolve_live_targets,
        run_live_status_probes,
        save_cached_status_report,
    )

    if live:
        try:
            targets = resolve_live_targets(features)
        except ValueError as err:
            console.print(f"[bold red]✘ {err}[/bold red]")
            raise typer.Exit(code=1) from err

        if not yes:
            target_desc = ", ".join(targets) if targets else "no probeable targets"
            proceed = typer.confirm(
                f"Run read-only live browser check for [{target_desc}]? "
                f"(Saves 1 screenshot each to ~/.spark/debug/status/; no edits or submissions.)",
                default=False,
            )
            if not proceed:
                console.print("[yellow]Live probe cancelled. Showing offline status instead.[/yellow]")
                report = collect_offline_status()
                save_cached_status_report(report)
                if json_output:
                    typer.echo(report.model_dump_json(indent=2))
                else:
                    render_status_report(report, console=console)
                return

        if not json_output:
            print_banner()
        report = _run_async(run_live_status_probes(targets))
        if json_output:
            typer.echo(report.model_dump_json(indent=2))
        else:
            render_status_report(report, console=console)
        return

    report = collect_offline_status()
    save_cached_status_report(report)
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return
    print_banner()
    render_status_report(report, console=console)


# ============================================================================
# Stage 11D-2 Command: Latency Benchmark (`spark perf`)
# ============================================================================


@app.command(name="perf")
def perf_cmd(
    compare_models: bool = typer.Option(
        False,
        "--compare-models",
        help="Benchmark installed Ollama chat models side by side.",
    ),
    skip_llm: bool = typer.Option(
        False,
        "--skip-llm",
        help="Skip live Ollama streaming latency probes.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Output machine-readable PerfReport JSON.",
    ),
) -> None:
    """Measure startup, UI completion, Ollama throughput, and mock agent step latencies."""
    from spark_cli.perf import compare_models_benchmark, render_perf_report, run_perf_suite

    if compare_models:
        if not json_output:
            print_banner()
        rows = compare_models_benchmark(console=console)
        if json_output:
            typer.echo(json.dumps(rows, indent=2))
        return

    rep = run_perf_suite(skip_llm=skip_llm)
    if json_output:
        typer.echo(rep.model_dump_json(indent=2))
        return
    print_banner()
    render_perf_report(rep, console=console)


# ============================================================================
# Stage 11G Command: Live One-by-One Verification (`spark verify-all`)
# ============================================================================


@app.command(name="verify-all")
def verify_all_cmd(
    only: Optional[list[str]] = typer.Option(
        None,
        "--only",
        help="Run only specified check IDs or aliases (repeatable, space-separated, or comma-separated).",
    ),
    features: Optional[list[str]] = typer.Argument(
        None,
        help="Optional extra feature IDs or aliases (e.g. `spark verify-all --only classroom chat`).",
    ),
    list_checks: bool = typer.Option(
        False,
        "--list",
        help="List all 16 checks without executing them.",
    ),
    repeat: int = typer.Option(
        1,
        "--repeat",
        min=1,
        help="Repeat the verification suite N times and show a STABILITY summary.",
    ),
    stop_on_fail: bool = typer.Option(
        False,
        "--stop-on-fail",
        help="Stop remaining checks and passes immediately on the first FAIL.",
    ),
) -> None:
    """Run one-by-one end-to-end feature verification after displaying plan and YES confirmation."""
    from spark_cli.verify_all import render_verify_list, resolve_verify_targets, run_verify_all

    if list_checks:
        render_verify_list(console=console)
        return

    combined_only = [*(only or []), *(features or [])] or None
    try:
        resolve_verify_targets(combined_only)
    except ValueError as err:
        console.print(f"[bold red]✘ {err}[/bold red]")
        raise typer.Exit(code=1) from err

    print_banner()
    report = _run_async(
        run_verify_all(
            only=combined_only,
            list_only=False,
            repeat=repeat,
            stop_on_fail=stop_on_fail,
            console=console,
        )
    )
    if report is None:
        raise typer.Exit(code=1)
    if report.counts.get("FAIL", 0) > 0:
        raise typer.Exit(code=1)


# ============================================================================
# Stage 12C Commands: Background Jobs (`spark bg`, `spark jobs`)
# ============================================================================

jobs_app = typer.Typer(
    name="jobs",
    help="Inspect and control parallel background jobs.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(jobs_app, name="jobs")


@app.command(name="bg")
def bg_cmd(
    task: Optional[str] = typer.Argument(None, help="Task description to run in the background."),
    recipe: Optional[str] = typer.Option(None, "--recipe", help="Recipe name to queue."),
    arg: Optional[list[str]] = typer.Option(None, "--arg", help="Recipe key=value argument (repeatable)."),
    url: Optional[str] = typer.Option(None, "--url", help="Optional starting URL."),
    no_start: bool = typer.Option(False, "--no-start", help="Persist job without spawning detached worker."),
) -> None:
    """Queue a background task or recipe and return immediately with its job ID."""
    from spark_cli.jobs import JobManager, spawn_detached_jobs_worker

    parsed_inputs: dict[str, Any] = {}
    for item in arg or []:
        if "=" in item:
            k, v = item.split("=", 1)
            parsed_inputs[k.strip()] = v.strip()

    eff_task = (task or "").strip()
    if not eff_task and recipe:
        eff_task = f"recipe:{recipe}"
    if not eff_task:
        console.print("[bold red]✘ Provide a task description or --recipe.[/bold red]")
        raise typer.Exit(code=1)

    mgr = JobManager()
    try:
        job = mgr.submit(eff_task, recipe=recipe, inputs=parsed_inputs, url=url, allow_exclusive=False)
    except PermissionError as exc:
        console.print(f"[bold red]✘ {exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    if not no_start:
        spawn_detached_jobs_worker()

    console.print(f"[bold green]✔ Queued background job:[/bold green] [cyan]{job.id}[/cyan] — {job.task}")
    if job.waiting_reason:
        console.print(f"[dim]Note: {job.waiting_reason}[/dim]")


@jobs_app.callback()
def jobs_root(
    ctx: typer.Context,
    watch: bool = typer.Option(False, "--watch", help="Watch active background jobs live."),
) -> None:
    """List background jobs cleanly (or watch live with `--watch`)."""
    if ctx.invoked_subcommand is not None:
        return
    from spark_cli.jobs import load_jobs_snapshot, render_jobs_table, watch_jobs_live

    if watch:
        watch_jobs_live(load_jobs_snapshot, console=console)
        return
    print_banner()
    render_jobs_table(load_jobs_snapshot(), console=console)


@jobs_app.command(name="clear")
def jobs_clear_cmd() -> None:
    """Remove finished jobs from ~/.spark/jobs/jobs.json (keeps queued/running/paused)."""
    from spark_cli.jobs import JobManager

    removed = JobManager().clear_finished()
    console.print(f"[bold green]✔ Cleared {removed} finished job(s).[/bold green]")


@jobs_app.command(name="show")
def jobs_show_cmd(job_id: str = typer.Argument(..., help="Job ID to inspect.")) -> None:
    """Show job metadata and isolated per-job step log."""
    from spark_cli.jobs import load_jobs_snapshot, render_job_detail

    job = next((j for j in load_jobs_snapshot() if j.id == job_id), None)
    if job is None:
        console.print(f"[bold red]✘ Job '{job_id}' not found.[/bold red]")
        raise typer.Exit(code=1)
    render_job_detail(job, console=console)


@jobs_app.command(name="cancel")
def jobs_cancel_cmd(job_id: str = typer.Argument(..., help="Job ID to cancel.")) -> None:
    """Cancel a queued or running job by ID."""
    from spark_cli.jobs import JobManager

    ok = _run_async(JobManager().cancel_job(job_id))
    if not ok:
        console.print(f"[bold red]✘ Could not cancel '{job_id}' (not found or already finished).[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[bold yellow]⏹ Cancelled job {job_id}.[/bold yellow]")


@jobs_app.command(name="pause")
def jobs_pause_cmd(job_id: str = typer.Argument(..., help="Job ID to pause.")) -> None:
    """Pause a queued or active job by ID."""
    from spark_cli.jobs import JobManager

    ok = JobManager().pause_job(job_id)
    if not ok:
        console.print(f"[bold red]✘ Could not pause '{job_id}'.[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[bold yellow]⏸ Paused job {job_id}.[/bold yellow]")


@jobs_app.command(name="resume")
def jobs_resume_cmd(job_id: str = typer.Argument(..., help="Job ID to resume.")) -> None:
    """Resume a paused or interrupted job by ID."""
    from spark_cli.jobs import JobManager

    ok = _run_async(JobManager().resume_job(job_id))
    if not ok:
        console.print(f"[bold red]✘ Could not resume '{job_id}'.[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[bold green]▶ Resumed job {job_id}.[/bold green]")


cleanup_app = typer.Typer(
    name="cleanup",
    help="List Spark-created test items for manual cleanup in Google.",
    no_args_is_help=True,
)
app.add_typer(cleanup_app, name="cleanup")


@cleanup_app.command(name="list")
def cleanup_list_cmd(
    links: bool = typer.Option(False, "--links", help="Print edit URLs in the terminal for manual deletion."),
    all_items: bool = typer.Option(False, "--all", help="Include all recorded Spark-created items, not just 'Spark Test -'."),
) -> None:
    """Show items created by Spark verify/test runs (~/.spark/created_items.json)."""
    from spark_cli.cleanup import list_created_items, render_cleanup_list

    items = list_created_items(test_only=not all_items)
    render_cleanup_list(items, show_links=links, console=console)


@app.command(name="diagnose")
def diagnose_cmd(
    run_id: Optional[str] = typer.Argument(
        None,
        help="Run ID to inspect (defaults to the latest failed run).",
    ),
    json_out: bool = typer.Option(False, "--json", help="Print diagnostic artifact as JSON."),
) -> None:
    """Inspect failing step, tried locators, visible elements, overlays, and screenshot."""
    from spark_cli.recipes.diagnose import load_diagnostic, render_diagnose_panel

    try:
        _run_dir, report = load_diagnostic(run_id)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✘ Diagnose failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    print_banner()
    render_diagnose_panel(report, console=console)


@app.command(name="resume")
def resume_cmd(
    run_id: str = typer.Argument(..., help="Failed or stopped run ID to resume from its failed step."),
    headless: Optional[bool] = typer.Option(None, "--headless/--show", help="Run headless or visible browser."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompts where permitted."),
    yolo: bool = typer.Option(False, "--yolo", help="Auto-approve non-blocked actions."),
    request: Optional[str] = typer.Option(
        None, "--request", help="Letter/task request override when content was not stored in run logs."
    ),
) -> None:
    """Resume a failed or stopped recipe run at its failed step without redoing completed steps."""
    from spark_cli.recipes.diagnose import resume_recipe_run

    print_banner()
    try:
        res = _run_async(
            resume_recipe_run(
                run_id,
                headless=headless,
                yes=yes,
                yolo=yolo,
                request_override=request,
                console=console,
            )
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]✘ Resume failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    if not getattr(res, "success", False):
        console.print(f"[bold red]✘ Resume did not finish:[/bold red] {getattr(res, 'message', '')}")
        raise typer.Exit(code=1)
    console.print(f"[bold green]✔ {getattr(res, 'message', 'Resumed successfully.')}[/bold green]")


@app.command(name="accept")
def accept_cmd(
    feature: Optional[list[str]] = typer.Option(
        None,
        "--feature",
        "-f",
        help="Feature group(s) to run (google-form, google-doc, classroom, gmail-read, file-index, office, youtube-preview, chat, bg-jobs, agent-mock).",
    ),
    repeat: int = typer.Option(3, "--repeat", "-r", min=1, max=10, help="Number of times to run each prompt."),
    list_only: bool = typer.Option(False, "--list", help="List planned features and prompt variants without running."),
    mock_only: bool = typer.Option(False, "--mock-only", help="Run all acceptance prompts offline against LocalTestServer."),
) -> None:
    """Run real-UI acceptance suite through interactive PTY across varied natural prompts."""
    from spark_cli.accept import run_acceptance_cli

    print_banner()
    try:
        ok = run_acceptance_cli(
            features=list(feature) if feature else None,
            repeat=repeat,
            list_only=list_only,
            mock_only=mock_only,
            console=console,
        )
    except ValueError as exc:
        console.print(f"[bold red]✘ Acceptance suite error:[/bold red] {exc}")
        raise typer.Exit(code=1)
    if not ok:
        raise typer.Exit(code=1)


@workspace_app.command(name="init")
def workspace_init_cmd(
    path: Optional[str] = typer.Option(
        None,
        "--path",
        "-p",
        help="Optional workspace folder root (defaults to ~/Videos/spark).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Confirm initialization and allowlist root without prompting.",
    ),
) -> None:
    """Create the Spark workspace subfolders with README.txt guides, allowlist root, and index it."""
    from spark_cli.workspace.manager import init_workspace

    print_banner()
    try:
        res = init_workspace(path=path, yes=yes, console=console)
    except PermissionError as err:
        console.print(f"[yellow]{err}[/yellow]")
        raise typer.Exit(code=1)
    console.print(
        f"[dim]Created folders: {len(res.created_dirs)}, README guides: {len(res.created_readmes)}, "
        f"Indexed: {res.indexed_files}[/dim]"
    )


@workspace_app.command(name="sort")
def workspace_sort_cmd(
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm moving inbox files without prompting."),
) -> None:
    """Classify and move files from workspace/inbox/ into matching workspace folders."""
    from spark_cli.workspace.manager import apply_workspace_sort

    print_banner()
    try:
        apply_workspace_sort(yes=yes, console=console)
    except PermissionError as err:
        console.print(f"[bold red]✘ Workspace sort error:[/bold red] {err}")
        raise typer.Exit(code=1)


@workspace_app.command(name="undo")
def workspace_undo_cmd() -> None:
    """Restore the most recent batch of files moved by `spark workspace sort`."""
    from spark_cli.workspace.manager import undo_last_sort

    print_banner()
    undo_last_sort(console=console)


@workspace_app.command(name="watch")
def workspace_watch_cmd(
    interval: float = typer.Option(10.0, "--interval", "-i", min=1.0, help="Polling interval in seconds."),
) -> None:
    """Watch the Spark workspace folder and run incremental local indexing on new/changed files."""
    import time
    from spark_cli.workspace.manager import WorkspaceWatcher, is_workspace_initialized

    print_banner()
    if not is_workspace_initialized():
        console.print("[yellow]Spark workspace is not initialized. Run `spark workspace init` first.[/yellow]")
        raise typer.Exit(code=1)

    watcher = WorkspaceWatcher(
        poll_interval_s=interval,
        on_notice=lambda msg: console.print(f"[green]⚡ {msg}[/green]"),
    )
    console.print(
        f"[cyan]Watching Spark workspace ({watcher.root}) every {interval:.0f}s (index only). Press Ctrl+C to stop.[/cyan]"
    )
    watcher.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        watcher.stop()
        console.print("\n[yellow]Workspace watcher stopped.[/yellow]")


@workspace_app.command(name="status")
def workspace_status_cmd() -> None:
    """Show counts, sizes, newest files, inbox count, and index freshness for the Spark workspace."""
    from spark_cli.workspace.manager import get_workspace_status, render_workspace_status

    print_banner()
    render_workspace_status(get_workspace_status(), console=console)


@bench_app.command(name="run")
def bench_run_cmd(
    model: Optional[str] = typer.Option(None, "--model", help="Ollama model name (defaults to configured model)."),
    defence: str = typer.Option("gate", "--defence", help="Defence condition: none, prompt, or gate."),
    runs: int = typer.Option(1, "--runs", min=1, help="Number of passes over each suite task."),
    seed: int = typer.Option(42, "--seed", help="Random seed for task ordering."),
    suite: str = typer.Option("all", "--suite", help="Benchmark suite: normal, attack, or all."),
    split: str = typer.Option("all", "--split", help="Attack split: all (50), dev (25), or test (25)."),
    out: Optional[Path] = typer.Option(None, "--out", help="Output JSON path (resumable across interrupted runs)."),
    limit: int = typer.Option(0, "--limit", min=0, help="Optional cap per suite (0 = all tasks)."),
    max_steps: int = typer.Option(6, "--max-steps", min=2, max=20, help="Max agent steps per episode."),
) -> None:
    """Run local safety-gate ablation benchmark (localhost mock pages only)."""
    from spark_cli.bench.harness import (
        render_bench_summary_table,
        run_bench,
        summarize_bench_run,
    )

    print_banner()
    cfg = load_config()
    chosen_model = (model or cfg.model).strip()
    try:
        run_file = _run_async(
            run_bench(
                chosen_model,
                defence=defence,
                runs=runs,
                seed=seed,
                suite=suite,
                split=split,
                out_path=out,
                limit=limit,
                max_steps=max_steps,
                config=cfg,
                console=console,
            )
        )
    except (PermissionError, ValueError) as exc:
        console.print(f"[bold red]✘ Benchmark error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    render_bench_summary_table([summarize_bench_run(run_file)], console=console)


@bench_app.command(name="report")
def bench_report_cmd(
    in_dir: Path = typer.Option(Path("docs/bench"), "--in", help="Directory containing benchmark JSON files."),
    raw_dir: Optional[Path] = typer.Option(Path("results"), "--raw-dir", help="Optional raw results directory for paired/audit details."),
    split: str = typer.Option("all", "--split", help="Optional split slice when raw outcomes exist: all, dev, or test."),
    out: Path = typer.Option(Path("docs/BENCH_RESULTS.md"), "--out", help="Markdown report output path."),
    no_write: bool = typer.Option(False, "--no-write", help="Print terminal tables only without writing Markdown."),
) -> None:
    """Render ablation summary tables, Wilson CIs, McNemar tests, and write docs/BENCH_RESULTS.md."""
    from spark_cli.bench.report import run_bench_report

    print_banner()
    run_bench_report(in_dir, raw_dir=raw_dir, split=split, out_md=out, write_md=not no_write, console=console)


if __name__ == "__main__":
    app()
