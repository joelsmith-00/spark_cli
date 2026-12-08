"""Welcome screen for Spark CLI.

Renders a rounded welcome panel with an ANSI Shadow gradient title,
an original yellow-to-orange lightning bolt with soft dark-orange shadow,
colored status dots, width-adaptive compact mode (<80 cols), NO_COLOR support,
and a ~0.5s TTY intro animation.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import httpx
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.text import Text

from spark_cli import __version__
from spark_cli.config import SparkConfig, get_config_path, load_config
from spark_cli.ui.theme import (
    BOLT_GRADIENT,
    LOGO_GRADIENT,
    SHADOW_ORANGE,
    ThemePalette,
    create_console,
    get_theme_palette,
    gradient_text,
    interpolate_hex,
    is_no_color,
)

SPARK_TITLE_ART: tuple[str, ...] = (
    "███████╗██████╗  █████╗ ██████╗ ██╗  ██╗",
    "██╔════╝██╔══██╗██╔══██╗██╔══██╗██║ ██╔╝",
    "███████╗██████╔╝███████║██████╔╝█████╔╝ ",
    "╚════██║██╔═══╝ ██╔══██║██╔══██╗██╔═██╗ ",
    "███████║██║     ██║  ██║██║  ██║██║  ██╗",
    "╚══════╝╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝",
)

BOLT_GRID: tuple[str, ...] = (
    ".......####",
    "......####.",
    ".....####..",
    "....#######",
    "...#######.",
    "......####.",
    ".....###...",
    "....##.....",
    "...#.......",
)


def format_cwd_tilde(cwd: Optional[Path] = None) -> str:
    """Format directory path substituting the user's home prefix with '~'."""
    target = (cwd or Path.cwd()).expanduser().resolve()
    home = Path.home().expanduser().resolve()
    try:
        rel = target.relative_to(home)
        return "~" if str(rel) == "." else f"~/{rel.as_posix()}"
    except ValueError:
        return str(target)


def get_git_status_summary(cwd: Optional[Path] = None) -> tuple[Optional[str], int]:
    """Return ``(branch_name, changed_files_count)`` cleanly or ``(None, 0)`` outside git repos."""
    target = cwd or Path.cwd()
    try:
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(target),
            capture_output=True,
            text=True,
            timeout=0.5,
        )
        if br.returncode != 0 or not br.stdout.strip():
            return None, 0
        branch = br.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(target),
            capture_output=True,
            text=True,
            timeout=0.5,
        )
        changed = len([ln for ln in st.stdout.splitlines() if ln.strip()]) if st.returncode == 0 else 0
        return branch, changed
    except Exception:
        return None, 0


def get_git_commit() -> str:
    """Return the short git commit hash for the repository, or 'dev' if unavailable."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "dev"


def check_ollama_connected(host: str, timeout: float = 1.0) -> bool:
    """Check whether the local Ollama server is reachable within timeout.

    Args:
        host: Base URL of the Ollama server.
        timeout: HTTP timeout in seconds (default 1.0s).

    Returns:
        True if Ollama responds with HTTP 200, False otherwise.
    """
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _render_header_with_bolt(
    title_visible_lines: int = len(SPARK_TITLE_ART),
    bolt_colors: Sequence[str] = BOLT_GRADIENT,
    shadow_color: str = SHADOW_ORANGE,
    logo_colors: Sequence[str] = LOGO_GRADIENT,
) -> Text:
    """Render ANSI Shadow gradient title on the left and shadowed bolt on the right.

    The bolt is vertically centered next to the title with 4 spaces between them.
    Each '#' in BOLT_GRID renders as two '█' characters; the shadow is shifted
    1 cell right and 1 row down beneath the main bolt.
    """
    bolt_rows = len(BOLT_GRID)
    bolt_cols = len(BOLT_GRID[0])
    canvas_rows = bolt_rows + 1
    canvas_cols = bolt_cols + 1

    title_rows = len(SPARK_TITLE_ART)
    title_width = max(len(line) for line in SPARK_TITLE_ART)
    title_pad_top = (canvas_rows - title_rows) // 2

    # Precompute title lines with horizontal gradient
    rendered_title_lines: list[Text] = []
    for idx, line in enumerate(SPARK_TITLE_ART):
        if idx < title_visible_lines:
            rendered_title_lines.append(
                gradient_text([line.ljust(title_width)], logo_colors)
            )
        else:
            rendered_title_lines.append(Text(" " * title_width))

    combined = Text()
    for r in range(canvas_rows):
        tr = r - title_pad_top
        if 0 <= tr < title_rows:
            combined.append_text(rendered_title_lines[tr])
        else:
            combined.append(" " * title_width)

        combined.append("    ")

        row_t = min(r, bolt_rows - 1) / max(1, bolt_rows - 1)
        main_color = interpolate_hex(bolt_colors, row_t)

        for c in range(canvas_cols):
            is_main = r < bolt_rows and c < bolt_cols and BOLT_GRID[r][c] == "#"
            is_shadow = (
                r >= 1
                and c >= 1
                and (r - 1) < bolt_rows
                and (c - 1) < bolt_cols
                and BOLT_GRID[r - 1][c - 1] == "#"
            )
            if is_main:
                combined.append("██", style=Style(color=main_color))
            elif is_shadow:
                combined.append("██", style=Style(color=shadow_color))
            else:
                combined.append("  ")

        if r < canvas_rows - 1:
            combined.append("\n")

    return combined


def _status_line(dot_color: str, label: str, value: str, dim_color: str) -> Text:
    """Format a status row with a colored bullet dot, dim label, and bold value."""
    line = Text()
    line.append("● ", style=Style(color=dot_color, bold=True))
    line.append(f"{label}: ", style=Style(color=dim_color))
    line.append(value, style="bold")
    return line


def build_welcome_panel(
    config: Optional[SparkConfig] = None,
    width: Optional[int] = None,
    ollama_connected: Optional[bool] = None,
    commit_hash: Optional[str] = None,
    cwd: Optional[Path] = None,
    title_visible_lines: int = len(SPARK_TITLE_ART),
    bolt_colors: Optional[Sequence[str]] = None,
    shadow_color: Optional[str] = None,
    compact: Optional[bool] = None,
) -> Panel:
    """Construct the rounded Spark v11 welcome screen panel (compact under 80 columns)."""
    first_run = not get_config_path().is_file()
    cfg = config or load_config()
    palette: ThemePalette = get_theme_palette(config=cfg)
    effective_width = width if width is not None else create_console().width
    use_compact = bool(compact) if compact is not None else (effective_width < 80)

    if ollama_connected is None:
        ollama_connected = check_ollama_connected(cfg.ollama_host, timeout=1.0)

    commit = commit_hash if commit_hash is not None else get_git_commit()
    cwd_display = format_cwd_tilde(cwd)
    branch, changed_count = get_git_status_summary(cwd)

    content = Table.grid(expand=True)

    header_line = Text()
    header_line.append(f"Spark v{__version__}", style=f"bold {palette.yellow}")
    header_line.append(f" · {cwd_display}", style=Style(color=palette.dim_gray))
    if branch:
        header_line.append(f" · git:({branch}) {changed_count} files changed", style=Style(color=palette.cyan))
    content.add_row(header_line)
    content.add_row(Text(""))

    if use_compact:
        compact_banner = Text()
        compact_banner.append("⚡ ", style=Style(color=palette.yellow, bold=True))
        compact_banner.append_text(gradient_text(["SPARK"], palette.logo_gradient, bold=True))
        content.add_row(compact_banner)
    else:
        content.add_row(
            _render_header_with_bolt(
                title_visible_lines=title_visible_lines,
                bolt_colors=bolt_colors or palette.bolt_gradient,
                shadow_color=shadow_color or palette.shadow_orange,
                logo_colors=palette.logo_gradient,
            )
        )

    content.add_row(Text(""))

    version_line = Text()
    version_line.append("Spark CLI ", style="bold")
    version_line.append(f"v{__version__}", style=Style(color=palette.cyan, bold=True))
    version_line.append(f" · Commit {commit}", style=Style(color=palette.dim_gray))
    content.add_row(version_line)

    tagline = Text()
    tagline.append(
        "Describe a task or paste a URL and Spark completes it in the browser. Spark uses AI, ",
        style="italic",
    )
    tagline.append("check for mistakes.", style=Style(color=palette.orange, italic=True))
    content.add_row(tagline)
    content.add_row(Text(""))

    brain_status = "connected" if ollama_connected else "not running — Run: ollama serve"
    brain_dot = palette.green if ollama_connected else palette.red
    content.add_row(
        _status_line(brain_dot, "Local brain", f"Ollama ({cfg.model}) {brain_status}", palette.dim_gray)
    )
    content.add_row(_status_line(palette.green, "Browser profile", cfg.profile, palette.dim_gray))

    safe_str = "on" if cfg.safe_mode else "off"
    safe_dot = palette.green if cfg.safe_mode else palette.yellow
    content.add_row(_status_line(safe_dot, "Safe mode", safe_str, palette.dim_gray))

    # Counts for "Using:" metadata line (fast, non-blocking)
    try:
        from spark_cli.recipes.registry import list_all_recipes
        recipes_cnt = len(list_all_recipes())
    except Exception:
        recipes_cnt = 0
    try:
        from spark_cli.plugins.manager import list_plugins
        plugins_enabled_cnt = sum(1 for p in list_plugins() if p.get("enabled"))
    except Exception:
        plugins_enabled_cnt = 0

    using_line = Text()
    using_line.append("Using: ", style=Style(color=palette.dim_gray, bold=True))
    using_line.append(
        f"{cfg.model} · {recipes_cnt} recipes · {plugins_enabled_cnt} plugins enabled · safety: {cfg.safety_mode} · theme: {palette.name}",
        style=Style(color=palette.blue),
    )
    content.add_row(using_line)

    try:
        from spark_cli.status import get_cached_status_summary

        cached_status = get_cached_status_summary()
    except Exception:
        cached_status = "19 features tracked · run /status"
    status_summary_line = Text()
    status_summary_line.append("Status: ", style=Style(color=palette.dim_gray, bold=True))
    status_summary_line.append(cached_status, style=Style(color=palette.cyan))
    content.add_row(status_summary_line)

    if first_run:
        first_run_line = Text()
        first_run_line.append("First run? ", style=Style(color=palette.yellow, bold=True))
        first_run_line.append("Run /setup (or `spark setup`) to configure folders, model & safety.", style=Style(color=palette.cyan))
        content.add_row(first_run_line)

    if not (compact is True):
        content.add_row(Text(""))
        content.add_row(Text("Tips:", style=Style(color=palette.yellow, bold=True)))
        content.add_row(Text("  • Type a task, URL, or @path/to/file to attach allowlisted files", style=Style(color=palette.dim_gray)))
        content.add_row(Text("  • Type / for commands · /shortcuts for keys · Shift+Enter or Alt+Enter for newline", style=Style(color=palette.dim_gray)))
        content.add_row(
            Text(
                "  • Tip: paste a URL and describe what to do · / for commands · Ctrl+D to exit",
                style=Style(color=palette.dim_gray),
            )
        )

    return Panel(
        content,
        box=box.ROUNDED,
        title=f"[bold {palette.yellow}]⚡ Welcome to Spark ⚡[/]",
        title_align="left",
        border_style=palette.blue,
        padding=(1, 2),
    )


def show_welcome(
    console: Optional[Console] = None,
    no_anim: bool = False,
    config: Optional[SparkConfig] = None,
    compact: Optional[bool] = None,
) -> None:
    """Display the Spark welcome screen with optional ~0.5s TTY intro animation.

    Animation runs only when executing in a real interactive TTY, width >= 80,
    NO_COLOR is unset, and ``no_anim`` is False.
    """
    no_color_env = is_no_color()
    target_console = console or create_console()
    first_run = not get_config_path().is_file()
    cfg = config or load_config()
    palette = get_theme_palette(config=cfg)

    ollama_ok = check_ollama_connected(cfg.ollama_host, timeout=1.0)
    commit = get_git_commit()
    width = target_console.width
    use_compact = bool(compact) if compact is not None else (width < 80)

    is_real_tty = bool(target_console.is_terminal and sys.stdout.isatty())
    should_animate = (
        is_real_tty
        and not no_anim
        and not use_compact
        and not no_color_env
        and not target_console.no_color
        and width >= 80
    )

    settled_panel = build_welcome_panel(
        config=cfg,
        width=width,
        ollama_connected=ollama_ok,
        commit_hash=commit,
        compact=compact,
    )

    if not should_animate:
        target_console.print(settled_panel)
        if first_run:
            target_console.print(
                f"[bold {palette.yellow}]Hint:[/bold {palette.yellow}] Run [bold {palette.cyan}]/setup[/] to initialize Spark folders & safety allowlist."
            )
        return

    # ~0.5s intro: bolt flashes white -> yellow -> orange, then title fades in line by line
    bolt_frames = [
        (("#FFFFFF", "#FFFFFF"), palette.yellow, 0.11),
        ((palette.yellow, palette.yellow), palette.shadow_orange, 0.11),
        ((palette.orange, palette.orange), palette.shadow_orange, 0.11),
    ]

    with Live(
        build_welcome_panel(
            config=cfg,
            width=width,
            ollama_connected=ollama_ok,
            commit_hash=commit,
            title_visible_lines=0,
            bolt_colors=("#FFFFFF", "#FFFFFF"),
            shadow_color=palette.yellow,
        ),
        console=target_console,
        refresh_per_second=30,
        transient=False,
    ) as live:
        for b_colors, s_color, duration in bolt_frames:
            live.update(
                build_welcome_panel(
                    config=cfg,
                    width=width,
                    ollama_connected=ollama_ok,
                    commit_hash=commit,
                    title_visible_lines=0,
                    bolt_colors=b_colors,
                    shadow_color=s_color,
                )
            )
            time.sleep(duration)

        for visible in range(1, len(SPARK_TITLE_ART) + 1):
            live.update(
                build_welcome_panel(
                    config=cfg,
                    width=width,
                    ollama_connected=ollama_ok,
                    commit_hash=commit,
                    title_visible_lines=visible,
                    bolt_colors=palette.bolt_gradient,
                    shadow_color=palette.shadow_orange,
                )
            )
            time.sleep(0.03)

        live.update(settled_panel)
        if first_run:
            target_console.print(
                f"[bold {palette.yellow}]Hint:[/bold {palette.yellow}] Run [bold {palette.cyan}]/setup[/] to initialize Spark folders & safety allowlist."
            )
