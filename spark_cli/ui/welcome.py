"""Welcome screen for Spark CLI (Stage 11F: clean gradient block logos without bolt)."""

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
    LOGO_GRADIENT,
    ThemePalette,
    create_console,
    get_theme_palette,
    gradient_text,
    is_no_color,
)

LogoVariant = Literal["big", "slim", "line"]

# Exact 6-row block font (40 chars wide on every row, zero shadows or extra layers)
SPARK_BIG_ART: tuple[str, ...] = (
    "███████╗██████╗  █████╗ ██████╗ ██╗  ██╗",
    "██╔════╝██╔══██╗██╔══██╗██╔══██╗██║ ██╔╝",
    "███████╗██████╔╝███████║██████╔╝█████╔╝ ",
    "╚════██║██╔═══╝ ██╔══██║██╔══██╗██╔═██╗ ",
    "███████║██║     ██║  ██║██║  ██║██║  ██╗",
    "╚══════╝╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝",
)

SPARK_TITLE_ART: tuple[str, ...] = SPARK_BIG_ART

# Exact 3-row slim block font (15 chars wide on every row)
SPARK_SLIM_ART: tuple[str, ...] = (
    "╔═╗╔═╗╔═╗╦═╗╦╔═",
    "╚═╗╠═╝╠═╣╠╦╝╠╩╗",
    "╚═╝╩  ╩ ╩╩╚═╩ ╩",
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


def render_logo_block(
    variant: LogoVariant = "big",
    *,
    gradient: Sequence[str] = LOGO_GRADIENT,
    dim_color: str = "#7A7F8C",
    left_margin: str = "  ",
    no_color: Optional[bool] = None,
) -> Text:
    """Render clean horizontal-gradient SPARK logo variant ('big', 'slim', or 'line') without bolt.

    All rows within a multiline block share equal width and use identical per-column
    horizontal gradient stops across every row.
    """
    strip_colors = is_no_color() if no_color is None else no_color

    if variant == "line":
        t = Text()
        t.append(left_margin)
        if strip_colors:
            t.append("SPARK", style=Style(bold=True))
            t.append(f" v{__version__}")
        else:
            t.append_text(gradient_text(["SPARK"], gradient, bold=True))
            t.append(f" v{__version__}", style=Style(color=dim_color))
        return t

    art = SPARK_SLIM_ART if variant == "slim" else SPARK_BIG_ART
    if strip_colors:
        out = Text()
        for r_idx, row_str in enumerate(art):
            out.append(left_margin + row_str)
            if r_idx < len(art) - 1:
                out.append("\n")
        return out

    out = Text()
    colored = gradient_text(art, gradient, bold=False)
    lines_plain = colored.plain.splitlines()
    row_offsets: list[int] = []
    pos = 0
    for ln in lines_plain:
        row_offsets.append(pos)
        pos += len(ln) + 1

    spans_by_pos: dict[int, Any] = {}
    for sp in colored.spans:
        for idx in range(sp.start, sp.end):
            spans_by_pos[idx] = sp.style

    for r_idx, ln in enumerate(art):
        out.append(left_margin)
        row_start = row_offsets[r_idx]
        for c_idx, ch in enumerate(ln):
            st = spans_by_pos.get(row_start + c_idx)
            out.append(ch, style=st)
        if r_idx < len(art) - 1:
            out.append("\n")
    return out


def _resolve_logo_variant(
    cfg: Any,
    width: int,
    logo: Optional[str] = None,
    compact: Optional[bool] = None,
) -> LogoVariant:
    if width < 40:
        return "line"
    if logo is not None:
        cleaned = logo.strip().lower()
        if cleaned in ("big", "slim", "line"):
            return cleaned  # type: ignore[return-value]
    if width < 80 or compact is True:
        return "slim"
    raw = str(getattr(cfg, "logo", "big") or "big").strip().lower()
    if raw in ("big", "slim", "line"):
        return raw  # type: ignore[return-value]
    return "big"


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
            gradient=palette.logo_gradient,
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

    try:
        ws_raw = str(getattr(cfg, "workspace", "") or "~/Videos/spark")
        ws_root = Path(ws_raw).expanduser()
        if not (ws_root.is_dir() and (ws_root / "inbox").is_dir()):
            ws_hint = Text("  ")
            ws_hint.append(
                "Run /workspace init to create your Spark folder",
                style=None if strip_colors else Style(color=palette.dim_gray),
            )
            container.add_row(ws_hint)
    except Exception:
        pass

    container.add_row(Text(""))

    # 5. Three concise tips in dim gray (no duplicates)
    tip_style = None if strip_colors else Style(color=palette.dim_gray)
    container.add_row(Text("  Tips:", style=tip_style))
    container.add_row(Text("    • Paste a URL, describe a task, or @path to attach allowlisted files", style=tip_style))
    container.add_row(Text("    • Type / for commands · /shortcuts for keybindings · /logo big|slim|line", style=tip_style))
    container.add_row(Text("    • Shift+Enter or Alt+Enter for newline · Ctrl+D to exit", style=tip_style))

    return container


def render_logo_preview(
    console: Optional[Console] = None,
    config: Optional[Any] = None,
) -> None:
    """Print all three welcome logo variants (big, slim, line) for easy visual selection."""
    con = console or create_console()
    cfg = config or load_config_fast()
    pal = get_theme_palette(config=cfg)
    strip_colors = is_no_color() or con.no_color

    for idx, variant in enumerate(("big", "slim", "line")):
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
                gradient=pal.logo_gradient,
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
