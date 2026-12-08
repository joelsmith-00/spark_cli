"""Color theme, console factory, and gradient text utilities for Spark CLI."""

from __future__ import annotations

import os
import sys
from typing import Optional, Sequence, TextIO, Union

from rich.console import Console
from rich.style import Style
from rich.text import Text

# Spark CLI Visual Palette
CYAN = "#00E5FF"
BLUE = "#3D7BFF"
PURPLE = "#8A5CFF"
PINK = "#FF4FD8"
YELLOW = "#FFD500"
ORANGE = "#FF8A00"
SHADOW_ORANGE = "#B35F00"
GREEN = "#3DDC84"
RED = "#FF5252"
DIM_GRAY = "#7A7F8C"

TITLE_GRADIENT: tuple[str, ...] = (CYAN, BLUE, PURPLE, PINK)
LOGO_GRADIENT: tuple[str, ...] = (YELLOW, ORANGE)
BOLT_GRADIENT: tuple[str, ...] = (YELLOW, ORANGE)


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
