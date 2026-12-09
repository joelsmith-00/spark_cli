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
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.text import Text

from spark_cli import __version__
from spark_cli.config_fast import (
    get_config_path_fast,
    get_spark_home_fast,
    load_config_fast,
)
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

SPARK_LETTERS_GRID: tuple[str, ...] = (
    "####.####..##..###..#..#",
    "#....#..#.#..#.#..#.#.#.",
    "####.####.####.###..##..",
    "...#.#....#..#.#.#..#.#.",
    "####.#....#..#.#..#.#..#",
)

SPARK_TITLE_ART: tuple[str, ...] = tuple(
    "".join("██" if ch == "#" else "  " for ch in row) for row in SPARK_LETTERS_GRID
)

BOLT_GRID: tuple[str, ...] = (
    "......#####",
    ".....#####.",
    "....#####..",
    "...#####...",
    "..#########",
    "..########.",
    ".......###.",
    "......###..",
    ".....###...",
    "....###....",
    "...##......",
    "..#........",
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


def _fast_git_branch(cwd: Optional[Path] = None) -> Optional[str]:
    """Read current git branch directly from .git/HEAD without spawning a subprocess."""
    cur = (cwd or Path.cwd()).expanduser().resolve()
    for d in (cur, *cur.parents):
        dot_git = d / ".git"
        if dot_git.is_dir():
            head = dot_git / "HEAD"
            if head.is_file():
                try:
                    raw = head.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw.startswith("ref: "):
                        return raw.rsplit("/", 1)[-1]
                    return raw[:7] if raw else None
                except OSError:
                    return None
        elif dot_git.is_file():
            return None
    return None


def _fast_git_commit() -> str:
    """Read short commit hash directly from .git without spawning subprocess, falling back to 'dev'."""
    repo_root = Path(__file__).resolve().parents[2]
    head = repo_root / ".git" / "HEAD"
    if head.is_file():
        try:
            raw = head.read_text(encoding="utf-8", errors="ignore").strip()
            if raw.startswith("ref: "):
                ref_path = repo_root / ".git" / raw[5:].strip()
                if ref_path.is_file():
                    sha = ref_path.read_text(encoding="utf-8", errors="ignore").strip()
                    if sha:
                        return sha[:7]
            elif len(raw) >= 7:
                return raw[:7]
        except OSError:
            pass
    return "dev"


def _count_recipes_fast() -> int:
    """Count builtin recipes + user YAML recipes without importing heavy recipe modules."""
    cnt = 19
    rdir = get_spark_home_fast() / "recipes"
    if rdir.is_dir():
        try:
            cnt += sum(1 for p in rdir.iterdir() if p.suffix.lower() in (".yaml", ".yml"))
        except OSError:
            pass
    return cnt


def _count_plugins_fast() -> int:
    """Count enabled plugins cleanly from registry.json without heavy imports."""
    import json

    reg = get_spark_home_fast() / "plugins" / "registry.json"
    if not reg.is_file():
        return 0
    try:
        data = json.loads(reg.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return sum(1 for v in data.values() if isinstance(v, dict) and v.get("enabled"))
    except Exception:
        pass
    return 0


def __getattr__(name: str) -> Any:
    if name == "httpx":
        import httpx as _httpx

        globals()["httpx"] = _httpx
        return _httpx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def check_ollama_connected(host: str, timeout: float = 0.25) -> bool:
    """Check whether the local Ollama server is reachable within timeout.

    Args:
        host: Base URL of the Ollama server.
        timeout: HTTP timeout in seconds (default 0.25s).

    Returns:
        True if Ollama responds with HTTP 200, False otherwise.
    """
    if "httpx" in globals() or "httpx" in sys.modules:
        mod = globals().get("httpx") or sys.modules["httpx"]
        try:
            resp = mod.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    import http.client

    try:
        parsed = urlparse(host)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        netloc = parsed.netloc or "localhost:11434"
        conn = conn_cls(netloc, timeout=timeout)
        try:
            conn.request("GET", "/api/tags")
            resp = conn.getresponse()
            resp.read(64)
            return resp.status == 200
        finally:
            conn.close()
    except Exception:
        return False


def _render_header_with_bolt(
    title_visible_lines: int = len(SPARK_LETTERS_GRID),
    bolt_colors: Optional[Sequence[str]] = None,
    shadow_color: str = SHADOW_ORANGE,
    logo_colors: Sequence[str] = LOGO_GRADIENT,
    show_shadow: bool = False,
) -> Text:
    """Render 5-row solid block SPARK letters on the left and flat-colored zigzag bolt on the right."""
    if show_shadow:
        # Expand 1-cell inter-letter separators (cols 4, 9, 14, 19) to 2 cells so shadows stay crisp.
        letters = tuple(
            f"{r[0:4]}..{r[5:9]}..{r[10:14]}..{r[15:19]}..{r[20:24]}"
            for r in SPARK_LETTERS_GRID
        )
    else:
        letters = SPARK_LETTERS_GRID

    letter_rows = len(letters)
    letter_cols = len(letters[0])
    shadow_extra = 1 if show_shadow else 0

    bolt_rows = len(BOLT_GRID)
    bolt_cols = len(BOLT_GRID[0])
    canvas_rows = max(letter_rows + shadow_extra, bolt_rows + shadow_extra)
    letter_pad_top = (canvas_rows - letter_rows) // 2

    face_color = bolt_colors[0] if bolt_colors else "#FFD500"
    edge_color = (
        bolt_colors[1]
        if bolt_colors and len(bolt_colors) > 1
        else "#FF8A00"
    )

    combined = Text()
    for r in range(canvas_rows):
        lr = r - letter_pad_top
        for c in range(letter_cols + shadow_extra):
            is_fg = (
                0 <= lr < letter_rows
                and lr < title_visible_lines
                and c < letter_cols
                and letters[lr][c] == "#"
            )
            is_sh = (
                show_shadow
                and 0 <= lr - 1 < letter_rows
                and (lr - 1) < title_visible_lines
                and c >= 1
                and (c - 1) < letter_cols
                and letters[lr - 1][c - 1] == "#"
            )
            if is_fg:
                t = c / max(1, letter_cols - 1)
                combined.append("██", style=Style(color=interpolate_hex(logo_colors, t)))
            elif is_sh:
                combined.append("██", style=Style(color=shadow_color))
            else:
                combined.append("  ")

        combined.append("    ")

        for c in range(bolt_cols + shadow_extra):
            is_main = r < bolt_rows and c < bolt_cols and BOLT_GRID[r][c] == "#"
            is_sh = (
                show_shadow
                and r >= 1
                and c >= 1
                and (r - 1) < bolt_rows
                and (c - 1) < bolt_cols
                and BOLT_GRID[r - 1][c - 1] == "#"
            )
            if is_main:
                is_right_edge = (c == bolt_cols - 1) or (BOLT_GRID[r][c + 1] != "#")
                is_bottom_edge = (r == bolt_rows - 1) or (BOLT_GRID[r + 1][c] != "#")
                cell_color = edge_color if (is_right_edge or is_bottom_edge) else face_color
                combined.append("██", style=Style(color=cell_color))
            elif is_sh:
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
    config: Optional[Any] = None,
    width: Optional[int] = None,
    ollama_connected: Optional[bool] = None,
    commit_hash: Optional[str] = None,
    cwd: Optional[Path] = None,
    title_visible_lines: int = len(SPARK_LETTERS_GRID),
    bolt_colors: Optional[Sequence[str]] = None,
    shadow_color: Optional[str] = None,
    compact: Optional[bool] = None,
    non_blocking: bool = False,
) -> Panel:
    """Construct the rounded Spark v11 welcome screen panel (compact under 80 columns)."""
    first_run = not get_config_path_fast().is_file()
    cfg = config or load_config_fast()
    palette: ThemePalette = get_theme_palette(config=cfg)
    effective_width = width if width is not None else create_console().width
    use_compact = bool(compact) if compact is not None else (effective_width < 80)

    if ollama_connected is None:
        if non_blocking:
            ollama_connected = False
        else:
            ollama_connected = check_ollama_connected(cfg.ollama_host, timeout=0.25)

    commit = commit_hash if commit_hash is not None else (_fast_git_commit() if non_blocking else get_git_commit())
    cwd_display = format_cwd_tilde(cwd)
    if non_blocking:
        branch, changed_count = _fast_git_branch(cwd), 0
    else:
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
                show_shadow=(effective_width >= 100 and not is_no_color()),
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

    recipes_cnt = _count_recipes_fast()
    plugins_enabled_cnt = _count_plugins_fast()

    using_line = Text()
    using_line.append("Using: ", style=Style(color=palette.dim_gray, bold=True))
    using_line.append(
        f"{cfg.model} · {recipes_cnt} recipes · {plugins_enabled_cnt} plugins enabled · safety: {cfg.safety_mode} · theme: {palette.name}",
        style=Style(color=palette.blue),
    )
    content.add_row(using_line)

    cached_status = "19 features tracked · run /status"
    if "spark_cli.status" in sys.modules:
        try:
            cached_status = sys.modules["spark_cli.status"].get_cached_status_summary()
        except Exception:
            pass
    else:
        import json

        st_path = get_spark_home_fast() / "status.json"
        if st_path.is_file():
            try:
                st_data = json.loads(st_path.read_text(encoding="utf-8"))
                if isinstance(st_data, dict) and st_data.get("last_summary"):
                    cached_status = str(st_data["last_summary"]).strip()
            except Exception:
                pass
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
    config: Optional[Any] = None,
    compact: Optional[bool] = None,
    non_blocking: bool = False,
) -> None:
    """Display the Spark welcome screen with optional ~0.5s TTY intro animation.

    Animation runs only when executing in a real interactive TTY, width >= 80,
    NO_COLOR is unset, and ``no_anim`` is False.
    """
    no_color_env = is_no_color()
    target_console = console or create_console()
    first_run = not get_config_path_fast().is_file()
    cfg = config or load_config_fast()
    palette = get_theme_palette(config=cfg)

    ollama_ok: Optional[bool] = False if non_blocking else check_ollama_connected(cfg.ollama_host, timeout=0.25)
    commit = _fast_git_commit() if non_blocking else get_git_commit()
    width = target_console.width
    use_compact = bool(compact) if compact is not None else (width < 80)

    is_real_tty = bool(target_console.is_terminal and sys.stdout.isatty())
    anim_enabled = bool(getattr(cfg, "animation", True))
    should_animate = (
        is_real_tty
        and anim_enabled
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

    # ~0.5s intro: bolt flashes yellow -> white -> yellow -> orange
    from rich.live import Live

    bolt_frames = [
        ((palette.yellow, palette.orange), palette.shadow_orange, 0.12),
        (("#FFFFFF", "#FFFFFF"), palette.yellow, 0.12),
        ((palette.yellow, palette.orange), palette.shadow_orange, 0.12),
        ((palette.orange, palette.shadow_orange), palette.shadow_orange, 0.12),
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
