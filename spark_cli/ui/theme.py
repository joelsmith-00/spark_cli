"""Color theme, console factory, and gradient text utilities for Spark CLI."""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from typing import Any, Optional, Sequence, TextIO, Union

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.style import Style
from rich.text import Text

# Spark CLI Visual Palette (Dark default)
CYAN = "#00E5FF"
BLUE = "#3D7BFF"
PURPLE = "#8A5CFF"
PINK = "#FF4FD8"
YELLOW = "#FFD500"
ORANGE = "#FF8A00"
GREEN = "#3DDC84"
RED = "#FF5252"
DIM_GRAY = "#7A7F8C"

TITLE_GRADIENT: tuple[str, ...] = (CYAN, BLUE, PURPLE, PINK)
LOGO_GRADIENT: tuple[str, ...] = (YELLOW, ORANGE)
BOLT_GRADIENT: tuple[str, ...] = (YELLOW, ORANGE)
LOGO_LETTER_COLORS: tuple[str, str, str, str, str] = (
    "#FFD500",
    "#FFC200",
    "#FFAE00",
    "#FF9A00",
    "#FF8A00",
)


@dataclass(frozen=True)
class ThemePalette:
    """Calibrated UI palette supporting dark, light, and mono terminals."""

    name: str
    cyan: str
    blue: str
    purple: str
    pink: str
    yellow: str
    orange: str
    green: str
    red: str
    dim_gray: str
    logo_gradient: tuple[str, ...]
    logo_letter_colors: tuple[str, str, str, str, str]
    logo_bolt_color: str
    title_gradient: tuple[str, ...]
    bolt_gradient: tuple[str, ...]
    menu_bg: str
    menu_fg: str
    toolbar_bg: str
    toolbar_fg: str


THEMES: dict[str, ThemePalette] = {
    "dark": ThemePalette(
        name="dark",
        cyan=CYAN,
        blue=BLUE,
        purple=PURPLE,
        pink=PINK,
        yellow=YELLOW,
        orange=ORANGE,
        green=GREEN,
        red=RED,
        dim_gray=DIM_GRAY,
        logo_gradient=(YELLOW, ORANGE),
        logo_letter_colors=LOGO_LETTER_COLORS,
        logo_bolt_color=YELLOW,
        title_gradient=(CYAN, BLUE, PURPLE, PINK),
        bolt_gradient=(YELLOW, ORANGE),
        menu_bg="#161822",
        menu_fg="#E6E8F0",
        toolbar_bg="#11131B",
        toolbar_fg="#CBD5E1",
    ),
    "light": ThemePalette(
        name="light",
        cyan="#0369A1",
        blue="#1D4ED8",
        purple="#6D28D9",
        pink="#BE185D",
        yellow="#CC6A00",
        orange="#CC6A00",
        green="#15803D",
        red="#B91C1C",
        dim_gray="#475569",
        logo_gradient=("#CC6A00", "#CC6A00"),
        logo_letter_colors=("#CC6A00", "#CC6A00", "#CC6A00", "#CC6A00", "#CC6A00"),
        logo_bolt_color="#CC6A00",
        title_gradient=("#0369A1", "#1D4ED8", "#6D28D9", "#BE185D"),
        bolt_gradient=("#CC6A00", "#CC6A00"),
        menu_bg="#F1F5F9",
        menu_fg="#0F172A",
        toolbar_bg="#E2E8F0",
        toolbar_fg="#1E293B",
    ),
    "mono": ThemePalette(
        name="mono",
        cyan="#E4E4E7",
        blue="#D4D4D8",
        purple="#A1A1AA",
        pink="#D4D4D8",
        yellow="#FFFFFF",
        orange="#D4D4D8",
        green="#E4E4E7",
        red="#FFFFFF",
        dim_gray="#71717A",
        logo_gradient=("#FFFFFF", "#D4D4D8"),
        logo_letter_colors=("#FFFFFF", "#E4E4E7", "#D4D4D8", "#E4E4E7", "#FFFFFF"),
        logo_bolt_color="#FFFFFF",
        title_gradient=("#FFFFFF", "#D4D4D8", "#A1A1AA"),
        bolt_gradient=("#FFFFFF", "#A1A1AA"),
        menu_bg="#18181B",
        menu_fg="#F4F4F5",
        toolbar_bg="#27272A",
        toolbar_fg="#E4E4E7",
    ),
}


def get_theme_name(config: Any = None) -> str:
    """Resolve active UI theme name ('dark', 'light', or 'mono') cleanly."""
    env_theme = os.environ.get("SPARK_THEME", "").strip().lower()
    if env_theme in THEMES:
        return env_theme
    if config is not None:
        val = str(getattr(config, "theme", "dark")).strip().lower()
        if val in THEMES:
            return val
    try:
        from spark_cli.config_fast import load_config_fast

        val = str(getattr(load_config_fast(), "theme", "dark")).strip().lower()
        if val in THEMES:
            return val
    except Exception:
        pass
    return "dark"


def get_theme_palette(theme_name: Optional[str] = None, config: Any = None) -> ThemePalette:
    """Return active ``ThemePalette`` for dark, light, or mono terminals."""
    name = (theme_name or get_theme_name(config=config)).strip().lower()
    return THEMES.get(name, THEMES["dark"])


def is_no_color() -> bool:
    """Return True only when NO_COLOR is explicitly set to a non-empty value."""
    return bool(os.environ.get("NO_COLOR"))


def is_truecolor() -> bool:
    """Return True if COLORTERM advertises truecolor / 24bit support."""
    colorterm = os.environ.get("COLORTERM", "").lower()
    return "truecolor" in colorterm or "24bit" in colorterm


def detect_color_system() -> Optional[str]:
    """Select 'truecolor' or '256' (or None if NO_COLOR is set)."""
    if is_no_color():
        return None
    return "truecolor" if is_truecolor() else "256"


def create_console(
    width: Optional[int] = None,
    file: Optional[TextIO] = None,
    force_terminal: Optional[bool] = None,
) -> Console:
    """Create a Rich Console with proper color system and TTY/FORCE_COLOR handling.

    Uses 'truecolor' when COLORTERM contains truecolor/24bit, otherwise '256'.
    Forces color output when stdout is a TTY or FORCE_COLOR is set, unless
    NO_COLOR is explicitly set.
    """
    no_color = is_no_color()
    color_system = None if no_color else detect_color_system()

    if force_terminal is None:
        if no_color:
            force_terminal = False
        elif os.environ.get("FORCE_COLOR") or (file is None and sys.stdout.isatty()):
            force_terminal = True

    return Console(
        color_system=color_system,
        no_color=no_color,
        force_terminal=force_terminal,
        width=width,
        file=file,
    )


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex string into (r, g, b) tuple."""
    cleaned = hex_color.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
    )


def interpolate_hex(colors: Sequence[str], t: float) -> str:
    """Smoothly interpolate between hex color stops for t in [0.0, 1.0]."""
    if not colors:
        return "#FFFFFF"
    if len(colors) == 1 or t <= 0.0:
        return colors[0]
    if t >= 1.0:
        return colors[-1]

    scaled = t * (len(colors) - 1)
    idx = int(scaled)
    frac = scaled - idx
    if idx >= len(colors) - 1:
        return colors[-1]

    r1, g1, b1 = _hex_to_rgb(colors[idx])
    r2, g2, b2 = _hex_to_rgb(colors[idx + 1])

    r = int(round(r1 + (r2 - r1) * frac))
    g = int(round(g1 + (g2 - g1) * frac))
    b = int(round(b1 + (b2 - b1) * frac))
    return f"#{r:02X}{g:02X}{b:02X}"


def gradient_text(
    lines: Union[str, Sequence[str]],
    colors: Sequence[str] = TITLE_GRADIENT,
    bold: bool = False,
) -> Text:
    """Color each character by its column position, interpolating across colors.

    Args:
        lines: Multiline string or sequence of line strings.
        colors: Sequence of '#RRGGBB' color stops left-to-right.
        bold: Whether to apply bold styling to each character.

    Returns:
        Rich Text instance with per-character gradient styles.
    """
    line_list = lines.splitlines() if isinstance(lines, str) else list(lines)
    if not line_list:
        return Text("")

    max_width = max((len(line) for line in line_list), default=1)
    text = Text()

    for row_idx, line in enumerate(line_list):
        for col_idx, ch in enumerate(line):
            if ch == " ":
                text.append(" ")
            else:
                t = col_idx / max(1, max_width - 1)
                color_hex = interpolate_hex(colors, t)
                text.append(ch, style=Style(color=color_hex, bold=bold))
        if row_idx < len(line_list) - 1:
            text.append("\n")

    return text


def write_redacted_error_log(
    exc: BaseException,
    *,
    context: str = "command",
    run_id: Optional[str] = None,
) -> "Path":
    """Write a redacted full exception report to ``~/.spark/logs/`` and return the log path."""
    from datetime import datetime, timezone
    from pathlib import Path
    import traceback

    from spark_cli.config import get_spark_home
    from spark_cli.safety.secrets import redact_secrets

    logs_dir = get_spark_home() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    log_path = logs_dir / f"error_{ts}.log"

    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    safe_body = redact_secrets(
        f"Context: {context}\nRun ID: {run_id or 'none'}\nError: {type(exc).__name__}: {exc}\n\n{tb}"
    )
    log_path.write_text(safe_body + "\n", encoding="utf-8")
    return log_path


def _latest_run_id_hint() -> Optional[str]:
    """Return most recent run ID directory name under ~/.spark/runs if any exist."""
    try:
        from spark_cli.config import get_spark_home

        runs_dir = get_spark_home() / "runs"
        if not runs_dir.is_dir():
            return None
        dirs = sorted((d for d in runs_dir.iterdir() if d.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
        return dirs[0].name if dirs else None
    except Exception:
        return None


def render_friendly_error(
    console: Console,
    exc: BaseException,
    *,
    run_id: Optional[str] = None,
    verbose: bool = False,
    context: str = "Command",
    config: Any = None,
) -> "Path":
    """Render a friendly redacted error panel, hiding raw tracebacks unless ``verbose`` is True."""
    from spark_cli.safety.secrets import redact_secrets

    palette = get_theme_palette(config=config)
    log_path = write_redacted_error_log(exc, context=context, run_id=run_id)
    effective_run = run_id or _latest_run_id_hint()
    safe_msg = redact_secrets(str(exc) or type(exc).__name__)
    if len(safe_msg) > 220:
        safe_msg = safe_msg[:217] + "..."

    lines = [
        f"[bold {palette.red}]✘ {context} failed:[/bold {palette.red}] {type(exc).__name__}: {safe_msg}",
        f"[{palette.dim_gray}]Logs:[/{palette.dim_gray}] {log_path}",
    ]
    if effective_run:
        lines.append(
            f"[{palette.dim_gray}]Details:[/{palette.dim_gray}] spark report {effective_run}"
        )
    else:
        lines.append(
            f"[{palette.dim_gray}]Tip:[/{palette.dim_gray}] run with `--verbose` for full traceback or `spark status`"
        )

    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {palette.red}]Spark Error[/]",
            box=box.ROUNDED,
            border_style=palette.red,
            padding=(0, 1),
        )
    )
    if verbose or os.environ.get("SPARK_VERBOSE", "").strip().lower() in ("1", "true", "yes"):
        console.print(redact_secrets(log_path.read_text(encoding="utf-8")), style=palette.dim_gray)
    return log_path
