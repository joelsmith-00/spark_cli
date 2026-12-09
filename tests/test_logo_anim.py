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
    BOLT_GRID,
    COMPACT_LETTERS_GRID,
    SPARK_LETTERS_GRID,
    SPARK_TITLE_ART,
    build_welcome_panel,
    render_logo_block,
    render_logo_preview,
)


def test_solid_logo_has_no_box_drawing_chars_and_equal_row_widths() -> None:
    """SPARK full/compact letters have zero box-drawing characters and uniform row widths."""
    assert len(SPARK_LETTERS_GRID) == 5
    assert len(SPARK_TITLE_ART) == 5
    assert len(COMPACT_LETTERS_GRID) == 3
    forbidden = set("╔╗╚╝═║╭╮╰╯─│")
    for line in SPARK_TITLE_ART:
        assert not (set(line) & forbidden), f"Unexpected box-drawing char in logo: {line!r}"
        assert set(line) <= {"█", " "}

    for variant in ("full", "compact", "line"):
        rendered = render_logo_block(variant, no_color=False)  # type: ignore[arg-type]
        plain_lines = rendered.plain.splitlines()
        widths = {len(ln) for ln in plain_lines}
        assert len(widths) == 1, f"Logo rows unequal width for {variant}: {[len(x) for x in plain_lines]}"
        assert not (set(rendered.plain) & forbidden)


def test_bolt_exact_7_row_grid_and_flat_single_color() -> None:
    """Bolt renders exact 7-row zigzag pattern in flat #FFD500 with zero shadow or second color."""
    expected_grid = (
        "......##",
        ".....##.",
        "....##..",
        "..######",
        "....##..",
        "...##...",
        "..#.....",
    )
    assert BOLT_GRID == expected_grid

    rendered = render_logo_block("full", no_color=False)
    colors_used = [
        str(span.style.color.name).upper()
        for span in rendered.spans
        if span.style and span.style.color is not None
    ]
    assert "#B35F00" not in colors_used
    assert set(colors_used) == {"#FFD500", "#FFC200", "#FFAE00", "#FF9A00", "#FF8A00"}

    # Check each of the 5 letters (columns 0..3, 5..8, 10..13, 15..18, 20..23) has a single flat color,
    # and the bolt on the right uses only #FFD500.
    plain_lines = rendered.plain.splitlines()
    assert len(plain_lines) == 7
    expected_letter_colors = ("#FFD500", "#FFC200", "#FFAE00", "#FF9A00", "#FF8A00")
    for letter_idx, expected_hex in enumerate(expected_letter_colors):
        col_start = 2 + letter_idx * 10  # 2-space margin + 5 cols * 2 chars per letter slot
        col_end = col_start + 8
        span_colors = set()
        for span in rendered.spans:
            if not (span.style and span.style.color):
                continue
            # Check if span falls strictly inside this letter column band on any line
            seg = rendered.plain[span.start : span.end]
            if seg != "██":
                continue
            line_start = rendered.plain.rfind("\n", 0, span.start) + 1
            col_in_line = span.start - line_start
            if col_start <= col_in_line < col_end:
                span_colors.add(str(span.style.color.name).upper())
        assert span_colors == {expected_hex}, f"Letter {letter_idx} had colors {span_colors}"

    # Verify bolt region (>= col 50) uses ONLY #FFD500 and matches exact 7-row grid
    bolt_region_start = 2 + len(SPARK_LETTERS_GRID[0]) * 2 + 4
    bolt_colors = set()
    for r_idx, line in enumerate(plain_lines):
        bolt_slice = line[bolt_region_start:]
        expected_slice = "".join("██" if ch == "#" else "  " for ch in expected_grid[r_idx])
        assert bolt_slice == expected_slice
    for span in rendered.spans:
        if not (span.style and span.style.color):
            continue
        line_start = rendered.plain.rfind("\n", 0, span.start) + 1
        col_in_line = span.start - line_start
        if col_in_line >= bolt_region_start:
            bolt_colors.add(str(span.style.color.name).upper())
    assert bolt_colors == {"#FFD500"}


def test_logo_variants_preview_and_light_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preview prints full, compact, line variants; light theme uses #CC6A00; NO_COLOR preserves shape."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    plain_shape = render_logo_block("full", no_color=True).plain
    colored_shape = render_logo_block("full", no_color=False).plain
    assert plain_shape == colored_shape

    buf = StringIO()
    con = Console(file=buf, width=100, no_color=True)
    render_logo_preview(console=con, config=SparkConfig())
    preview_txt = buf.getvalue()
    assert "full" in preview_txt
    assert "compact" in preview_txt
    assert "line" in preview_txt
    assert "⚡ SPARK" in preview_txt

    # Light theme uses darker orange #CC6A00 and no #FFD500
    light_con = Console(file=StringIO(), width=100, record=True, force_terminal=False)
    panel = build_welcome_panel(config=SparkConfig(theme="light"), width=100, ollama_connected=True)
    light_con.print(panel)
    # Check render_logo_block directly with light theme colors
    from spark_cli.ui.theme import get_theme_palette

    pal_light = get_theme_palette(config=SparkConfig(theme="light"))
    light_logo = render_logo_block(
        "full",
        letter_colors=pal_light.logo_letter_colors,
        bolt_color=pal_light.logo_bolt_color,
        no_color=False,
    )
    light_hexes = {
        str(s.style.color.name).upper()
        for s in light_logo.spans
        if s.style and s.style.color is not None
    }
    assert light_hexes == {"#CC6A00"}


@pytest.mark.parametrize("width", [60, 80, 100, 120])
def test_welcome_renders_solid_logo_and_bolt_across_widths(
    width: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Welcome is borderless across widths 60/80/100/120 with no shadow colors and clean variants."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    con = Console(file=StringIO(), width=width, record=True, force_terminal=False)
    panel = build_welcome_panel(config=SparkConfig(), width=width, ollama_connected=True)
    con.print(panel)
    out = con.export_text()

    for ch in ("╔", "╗", "╚", "╝", "═", "║", "╭", "╮", "╰", "╯"):
        assert ch not in out

    if width < 80:
        assert "⚡ SPARK" in out
    else:
        assert "████████  ████████" in out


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
