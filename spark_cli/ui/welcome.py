"""Welcome screen for Spark CLI (Stage 11E: neat borderless layout & flat-colored solid logo)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, Optional, Sequence
from urllib.parse import urlparse

from rich.console import Console, RenderableType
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
    LOGO_LETTER_COLORS,
    ThemePalette,
    create_console,
    get_theme_palette,
    is_no_color,
)

LogoVariant = Literal["full", "compact", "line"]

# 5-row solid pixel font (4 cols per letter + 1 empty col separator = 24 cols; rendered 2 chars wide)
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

# 3-row compact half-block pixel font (same 24-col horizontal geometry, no bolt)
COMPACT_LETTERS_GRID: tuple[str, ...] = (
    "█▀▀▀.█▀▀█.▄▀▀▄.█▀▀▄.█.▄▀",
    "▀▀▀█.█▀▀▀.█▀▀█.█▀█..██..",
    "▄▄▄█.█....█..█.█..█.█.▀▄",
)

# Exact 7-row zigzag bolt (# rendered as two █, . rendered as two spaces)
BOLT_GRID: tuple[str, ...] = (
    "......##",
    ".....##.",
    "....##..",
    "..######",
    "....##..",
    "...##...",
    "..#.....",
)

_CELL_MAP_2WIDE: dict[str, str] = {
    "█": "██",
    "▀": "▀▀",
    "▄": "▄▄",
    ".": "  ",
    " ": "  ",
}


def format_cwd_tilde(cwd: Optional[Path] = None) -> str:
    """Format directory path substituting the user's home prefix with '~'."""
    target = (cwd or Path.cwd()).expanduser().resolve()
    home = Path.home().expanduser().resolve()
    try:
        rel = target.relative_to(home)
        return "~" if str(rel) == "." else f"~/{rel.as_posix()}"
    except ValueError:
        return str(target)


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


def get_git_commit() -> str:
    """Return short git commit hash via subprocess, falling back cleanly to 'dev'."""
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


def __getattr__(name: str) -> Any:
    if name == "httpx":
        import httpx as _httpx

        globals()["httpx"] = _httpx
        return _httpx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def check_ollama_connected(host: str, timeout: float = 0.25) -> bool:
    """Check whether the local Ollama server is reachable within timeout."""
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


def _letter_index_for_col(col: int) -> int:
    """Map grid col (0..23) to letter index (0=S, 1=P, 2=A, 3=R, 4=K), -1 for spacer cols."""
    if col % 5 == 4:
        return -1
    return col // 5


def render_logo_block(
    variant: LogoVariant = "full",
    *,
    letter_colors: Sequence[str] = LOGO_LETTER_COLORS,
    bolt_color: str = "#FFD500",
    dim_color: str = "#7A7F8C",
    left_margin: str = "  ",
    no_color: Optional[bool] = None,
) -> Text:
    """Render clean flat-colored SPARK logo variant ('full', 'compact', or 'line').

    All rows within a block share the exact same character width with zero shadows
    and zero box-drawing characters.
    """
    strip_colors = is_no_color() if no_color is None else no_color

    if variant == "line":
        t = Text()
        t.append(left_margin)
        t.append("⚡ ", style=None if strip_colors else Style(color=bolt_color, bold=True))
        for idx, ch in enumerate("SPARK"):
            col_hex = letter_colors[idx % len(letter_colors)]
            t.append(ch, style=Style(bold=True) if strip_colors else Style(color=col_hex, bold=True))
        t.append(f" v{__version__}", style=None if strip_colors else Style(color=dim_color))
        return t

    if variant == "compact":
        out = Text()
        rows = len(COMPACT_LETTERS_GRID)
        cols = len(COMPACT_LETTERS_GRID[0])
        for r in range(rows):
            out.append(left_margin)
            row_str = COMPACT_LETTERS_GRID[r]
            for c in range(cols):
                cell = row_str[c]
                glyph = _CELL_MAP_2WIDE.get(cell, "  ")
                l_idx = _letter_index_for_col(c)
                if glyph.strip() and l_idx >= 0 and not strip_colors:
                    out.append(glyph, style=Style(color=letter_colors[l_idx % len(letter_colors)]))
                else:
                    out.append(glyph)
            if r < rows - 1:
                out.append("\n")
        return out

    # variant == "full": 5-row solid letters + 4 spaces + 7-row flat zigzag bolt (vertically centered)
    letter_rows = len(SPARK_LETTERS_GRID)
    letter_cols = len(SPARK_LETTERS_GRID[0])
    bolt_rows = len(BOLT_GRID)
    bolt_cols = len(BOLT_GRID[0])
    canvas_rows = max(letter_rows, bolt_rows)  # 7 rows (1 above + 5 letters + 1 below)
    letter_pad_top = (canvas_rows - letter_rows) // 2

    out = Text()
    for r in range(canvas_rows):
        out.append(left_margin)
        lr = r - letter_pad_top
        for c in range(letter_cols):
            is_fg = 0 <= lr < letter_rows and SPARK_LETTERS_GRID[lr][c] == "#"
            if is_fg:
                l_idx = _letter_index_for_col(c)
                if l_idx >= 0 and not strip_colors:
                    out.append("██", style=Style(color=letter_colors[l_idx % len(letter_colors)]))
                else:
                    out.append("██")
            else:
                out.append("  ")

        out.append("    ")

        for c in range(bolt_cols):
            is_bolt = r < bolt_rows and BOLT_GRID[r][c] == "#"
            if is_bolt:
                out.append("██", style=None if strip_colors else Style(color=bolt_color))
            else:
                out.append("  ")

        if r < canvas_rows - 1:
            out.append("\n")
    return out


def _resolve_logo_variant(
    cfg: Any,
    width: int,
    logo: Optional[str] = None,
    compact: Optional[bool] = None,
) -> LogoVariant:
    if width < 80:
        return "line"
    if compact is True:
        return "compact"
    raw = (logo or getattr(cfg, "logo", "full") or "full").strip().lower()
    if raw in ("full", "compact", "line"):
        return raw  # type: ignore[return-value]
    return "full"


def _read_cached_features_summary() -> str:
    if "spark_cli.status" in sys.modules:
        try:
            return sys.modules["spark_cli.status"].get_cached_status_summary()
        except Exception:
            pass
    import json

    st_path = get_spark_home_fast() / "status.json"
    if st_path.is_file():
        try:
            st_data = json.loads(st_path.read_text(encoding="utf-8"))
            if isinstance(st_data, dict) and st_data.get("last_summary"):
                return str(st_data["last_summary"]).strip()
        except Exception:
            pass
    return "run /status to inspect"


def _status_cell(dot_color: str, label: str, value: str, dim_color: str, *, no_color: bool) -> Text:
    cell = Text()
    cell.append("● ", style=None if no_color else Style(color=dot_color, bold=True))
    cell.append(f"{label}: ", style=None if no_color else Style(color=dim_color))
    cell.append(value)
    return cell


def build_welcome_panel(
    config: Optional[Any] = None,
    width: Optional[int] = None,
    ollama_connected: Optional[bool] = None,
    commit_hash: Optional[str] = None,
    cwd: Optional[Path] = None,
    compact: Optional[bool] = None,
    logo: Optional[str] = None,
    non_blocking: bool = False,
) -> RenderableType:
    """Build the clean, borderless Spark welcome screen (consistent 2-space margin)."""
    first_run = not get_config_path_fast().is_file()
    cfg = config or load_config_fast()
    palette: ThemePalette = get_theme_palette(config=cfg)
    effective_width = width if width is not None else create_console().width
    strip_colors = is_no_color()

    if ollama_connected is None:
        ollama_connected = False if non_blocking else check_ollama_connected(cfg.ollama_host, timeout=0.25)

    cwd_display = format_cwd_tilde(cwd)
    branch = _fast_git_branch(cwd) if non_blocking else get_git_status_summary(cwd)[0]
    variant = _resolve_logo_variant(cfg, effective_width, logo=logo, compact=compact)

    container = Table.grid(expand=False, padding=(0, 0))

    # 1. Header line (dim)
    hdr = Text("  ")
    hdr_txt = f"Spark v{__version__} · {cwd_display}"
    if branch:
        hdr_txt += f" · git:({branch})"
    hdr.append(hdr_txt, style=None if strip_colors else Style(color=palette.dim_gray))
    container.add_row(hdr)
    container.add_row(Text(""))

    # 2. Logo block
    container.add_row(
        render_logo_block(
            variant,
            letter_colors=palette.logo_letter_colors,
            bolt_color=palette.logo_bolt_color,
            dim_color=palette.dim_gray,
            left_margin="  ",
            no_color=strip_colors,
        )
    )
    container.add_row(Text(""))

    # 3. Tagline in default foreground color
    container.add_row(Text("  Local-first browser agent"))
    container.add_row(Text(""))

    # 4. Aligned two-column compact status lines (neutral text, green/yellow/red dots only)
    model_val = (
        f"{cfg.model} (connected)"
        if ollama_connected
        else f"{cfg.model} (not running)"
    )
    model_dot = palette.green if ollama_connected else palette.red
    safety_val = f"{'on' if cfg.safe_mode else 'off'} ({cfg.safety_mode})"
    safety_dot = palette.green if cfg.safe_mode else palette.yellow
    feat_val = _read_cached_features_summary()

    model_cell = _status_cell(model_dot, "Model", model_val, palette.dim_gray, no_color=strip_colors)
    safety_cell = _status_cell(safety_dot, "Safety", safety_val, palette.dim_gray, no_color=strip_colors)
    profile_cell = _status_cell(palette.green, "Profile", str(cfg.profile), palette.dim_gray, no_color=strip_colors)
    features_cell = _status_cell(palette.green, "Features", feat_val, palette.dim_gray, no_color=strip_colors)

    if effective_width < 80:
        for cell in (model_cell, safety_cell, profile_cell, features_cell):
            row = Text("  ")
            row.append_text(cell)
            container.add_row(row)
    else:
        from rich.padding import Padding

        status_grid = Table.grid(padding=(0, 3))
        status_grid.add_column(no_wrap=True)
        status_grid.add_column(no_wrap=False)
        status_grid.add_row(model_cell, safety_cell)
        status_grid.add_row(profile_cell, features_cell)
        container.add_row(Padding(status_grid, (0, 0, 0, 2)))

    if not ollama_connected:
        ol_hint = Text("  ")
        ol_hint.append(
            "Ollama not started — Run: ollama serve",
            style=None if strip_colors else Style(color=palette.dim_gray),
        )
        container.add_row(ol_hint)

    if first_run:
        fr_line = Text("  ")
        fr_line.append("First run? ", style="bold" if not strip_colors else None)
        fr_line.append("Run /setup to configure folders & safety.", style=None if strip_colors else Style(color=palette.dim_gray))
        container.add_row(fr_line)

    container.add_row(Text(""))

    # 5. Three concise tips in dim gray (no duplicates)
    tip_style = None if strip_colors else Style(color=palette.dim_gray)
    container.add_row(Text("  Tips:", style=tip_style))
    container.add_row(Text("    • Paste a URL, describe a task, or @path to attach allowlisted files", style=tip_style))
    container.add_row(Text("    • Type / for commands · /shortcuts for keybindings · /logo full|compact|line", style=tip_style))
    container.add_row(Text("    • Shift+Enter or Alt+Enter for newline · Ctrl+D to exit", style=tip_style))

    return container


def render_logo_preview(
    console: Optional[Console] = None,
    config: Optional[Any] = None,
) -> None:
    """Print all three welcome logo variants (full, compact, line) for easy visual selection."""
    con = console or create_console()
    cfg = config or load_config_fast()
    pal = get_theme_palette(config=cfg)
    strip_colors = is_no_color() or con.no_color

    for idx, variant in enumerate(("full", "compact", "line")):
        if idx > 0:
            con.print("")
        con.print(
            Text(
                f"  [{variant}]",
                style=None if strip_colors else Style(color=pal.dim_gray, bold=True),
            )
        )
        con.print(
            render_logo_block(
                variant,  # type: ignore[arg-type]
                letter_colors=pal.logo_letter_colors,
                bolt_color=pal.logo_bolt_color,
                dim_color=pal.dim_gray,
                left_margin="  ",
                no_color=strip_colors,
            )
        )


def show_welcome(
    console: Optional[Console] = None,
    no_anim: bool = False,
    config: Optional[Any] = None,
    compact: Optional[bool] = None,
    logo: Optional[str] = None,
    non_blocking: bool = False,
) -> None:
    """Display the borderless static Spark welcome screen cleanly."""
    target_console = console or create_console()
    cfg = config or load_config_fast()
    width = target_console.width

    rendered = build_welcome_panel(
        config=cfg,
        width=width,
        compact=compact,
        logo=logo,
        non_blocking=non_blocking,
    )
    target_console.print(rendered)
