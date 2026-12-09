"""Tests for Stage 11D-1: solid pixel SPARK logo, exact flat-colored bolt, and running animation."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import time
from unittest.mock import patch

import pytest
from rich.console import Console

from spark_cli.config import SparkConfig, ensure_spark_home, load_config
from spark_cli.ui.anim import PULSE_COLORS, RunningAnimator, render_static_frame
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.session import InteractiveSession
from spark_cli.ui.welcome import (
    SPARK_BIG_ART,
    SPARK_SLIM_ART,
    SPARK_TITLE_ART,
    build_welcome_panel,
    render_logo_block,
    render_logo_preview,
)


def test_big_and_slim_logos_exact_art_and_equal_row_widths() -> None:
    """SPARK big (6 rows) and slim (3 rows) render exact block art without bolt and equal row widths."""
    expected_big = (
        "███████╗██████╗  █████╗ ██████╗ ██╗  ██╗",
        "██╔════╝██╔══██╗██╔══██╗██╔══██╗██║ ██╔╝",
        "███████╗██████╔╝███████║██████╔╝█████╔╝ ",
        "╚════██║██╔═══╝ ██╔══██║██╔══██╗██╔═██╗ ",
        "███████║██║     ██║  ██║██║  ██║██║  ██╗",
        "╚══════╝╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝",
    )
    expected_slim = (
        "╔═╗╔═╗╔═╗╦═╗╦╔═",
        "╚═╗╠═╝╠═╣╠╦╝╠╩╗",
        "╚═╝╩  ╩ ╩╩╚═╩ ╩",
    )
    assert SPARK_BIG_ART == expected_big
    assert SPARK_TITLE_ART == expected_big
    assert SPARK_SLIM_ART == expected_slim

    for variant in ("big", "slim", "line"):
        rendered = render_logo_block(variant, no_color=False)  # type: ignore[arg-type]
        assert "⚡" not in rendered.plain
        plain_lines = rendered.plain.splitlines()
        widths = {len(ln) for ln in plain_lines}
        assert len(widths) == 1, f"Logo rows unequal width for {variant}: {[len(x) for x in plain_lines]}"


def test_logo_horizontal_gradient_consistent_per_column() -> None:
    """Gradient runs smoothly #FFD500 (left) -> #FF8A00 (right), identical across columns on all rows."""
    for variant, expected_left, expected_right in (
        ("big", "#FFD500", "#FF8A00"),
        ("slim", "#FFD500", "#FF8A00"),
    ):
        rendered = render_logo_block(variant, no_color=False)  # type: ignore[arg-type]
        lines = rendered.plain.splitlines()
        col_to_colors: dict[int, set[str]] = {}
        for sp in rendered.spans:
            if not (sp.style and sp.style.color):
                continue
            color_hex = str(sp.style.color.name).upper()
            for pos in range(sp.start, sp.end):
                ch = rendered.plain[pos]
                if ch in ("\n", " "):
                    continue
                line_start = rendered.plain.rfind("\n", 0, pos) + 1
                col = pos - line_start
                col_to_colors.setdefault(col, set()).add(color_hex)

        # Every non-space character in column `c` must share the exact same color across all rows
        for col, hex_set in col_to_colors.items():
            assert len(hex_set) == 1, f"{variant} col {col} had inconsistent colors: {hex_set}"

        first_col = min(col_to_colors)
        last_col = max(col_to_colors)
        assert col_to_colors[first_col] == {expected_left}
        assert col_to_colors[last_col] == {expected_right}
        assert len(lines[0]) >= last_col


def test_logo_variants_preview_and_light_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preview prints big, slim, line without bolt; light theme uses #CC6A00 -> #B34700; NO_COLOR preserves shape."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    for variant in ("big", "slim", "line"):
        plain_shape = render_logo_block(variant, no_color=True).plain  # type: ignore[arg-type]
        colored_shape = render_logo_block(variant, no_color=False).plain  # type: ignore[arg-type]
        assert plain_shape == colored_shape
        assert "⚡" not in plain_shape

    buf = StringIO()
    con = Console(file=buf, width=100, no_color=True)
    render_logo_preview(console=con, config=SparkConfig())
    preview_txt = buf.getvalue()
    assert "[big]" in preview_txt
    assert "[slim]" in preview_txt
    assert "[line]" in preview_txt
    assert "⚡" not in preview_txt
    assert "███████╗" in preview_txt
    assert "╔═╗╔═╗╔═╗" in preview_txt
    assert "SPARK v" in preview_txt

    from spark_cli.ui.theme import get_theme_palette

    pal_light = get_theme_palette(config=SparkConfig(theme="light"))
    assert pal_light.logo_gradient == ("#CC6A00", "#B34700")
    light_logo = render_logo_block("big", gradient=pal_light.logo_gradient, no_color=False)
    light_hexes = [
        str(s.style.color.name).upper()
        for s in light_logo.spans
        if s.style and s.style.color is not None
    ]
    assert light_hexes[0] == "#CC6A00"
    assert light_hexes[-1] == "#B34700"


@pytest.mark.parametrize("width", [30, 40, 60, 80, 100, 120])
def test_welcome_renders_responsive_logos_without_bolt_across_widths(
    width: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Welcome selects line (<40), slim (40..79), big (>=80), always borderless and without bolt."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    con = Console(file=StringIO(), width=width, record=True, force_terminal=False)
    panel = build_welcome_panel(config=SparkConfig(), width=width, ollama_connected=True)
    con.print(panel)
    out = con.export_text()

    assert "⚡" not in out
    for ch in ("╭", "╮", "╰", "╯"):
        assert ch not in out

    if width < 40:
        assert "SPARK v" in out
        assert "╔═╗╔═╗╔═╗" not in out
        assert "███████╗" not in out
    elif width < 80:
        assert "╔═╗╔═╗╔═╗" in out
        assert "███████╗" not in out
    else:
        assert "███████╗██████╗" in out


def test_no_color_and_animation_off_yield_static_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NO_COLOR or animation=False disables timer thread and emits static indicator."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")

    anim = RunningAnimator(enabled=True, fps=6.0)
    assert anim.enabled is False
    anim.set_state("running")
    anim.start()
    assert anim.is_running is False
    frame = anim.frame(elapsed_s=2.0)
    assert frame.color is None
    assert "Working... 2s" in frame.label

    monkeypatch.delenv("NO_COLOR", raising=False)
    buf = StringIO()
    sess = InteractiveSession(console=Console(file=buf, width=100, no_color=True))
    assert sess.handle_line("/anim off") is True
    assert load_config().animation is False
    assert sess.handle_line("/anim on") is True
    assert load_config().animation is True


def test_running_animator_cycles_colors_and_stops_cleanly() -> None:
    """RunningAnimator cycles #FFD500 -> #FFFFFF -> #FF8A00 -> #FFD500 and stops daemon thread cleanly."""
    anim = RunningAnimator(enabled=True, fps=20.0)
    anim.set_state("running", reset_timer=True)

    observed = []
    for _ in range(4):
        observed.append(anim.step_frame().color)
    # After 4 steps starting from idx 0 -> steps 1, 2, 3, 4 hit indices 1,2,3,0
    assert set(observed) == set(PULSE_COLORS)

    anim.start()
    assert anim.is_running is True
    time.sleep(0.08)
    anim.stop()
    assert anim.is_running is False

    # Waiting / Done / Error states render exact steady icons & labels
    w = render_static_frame("waiting")
    assert w.symbol == "⚡" and w.label == "Waiting for you"
    d = render_static_frame("done")
    assert d.symbol == "✔"
    e = render_static_frame("error")
    assert e.symbol == "✘"


def test_dashboard_header_and_toolbar_running_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dashboard header and session toolbar display running/waiting/done/error badges cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    con = Console(file=StringIO(), width=100, record=True, force_terminal=False)
    dash = SparkDashboard(task="Demo Task", max_steps=5, model="qwen2.5:3b-instruct", console=con, animation=True)
    dash.begin_step(1, "Testing")
    con.print(dash.render())
    txt_run = con.export_text()
    assert "Working..." in txt_run

    dash.set_waiting("Please sign in")
    con2 = Console(file=StringIO(), width=100, record=True, force_terminal=False)
    con2.print(dash.render())
    assert "Waiting for you" in con2.export_text()
    dash.stop()

    sess = InteractiveSession(console=Console(file=StringIO(), width=110, no_color=True))
    sess._animator.set_state("waiting")
    plain_wait = "".join(t[1] for t in sess.render_bottom_toolbar(width=110))
    assert "Waiting for you" in plain_wait
    sess._animator.stop()
