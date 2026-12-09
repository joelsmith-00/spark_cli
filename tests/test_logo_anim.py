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
    SPARK_LETTERS_GRID,
    SPARK_TITLE_ART,
    _render_header_with_bolt,
    build_welcome_panel,
)


def test_solid_logo_has_no_box_drawing_chars() -> None:
    """SPARK letters use a 5-row 2-wide solid pixel font with zero box-drawing characters."""
    assert len(SPARK_LETTERS_GRID) == 5
    assert len(SPARK_TITLE_ART) == 5
    forbidden = set("╔╗╚╝═║╭╮╰╯─│")
    for line in SPARK_TITLE_ART:
        assert not (set(line) & forbidden), f"Unexpected box-drawing char in logo: {line!r}"
        assert set(line) <= {"█", " "}


def test_bolt_exact_grid_and_flat_edge_colors() -> None:
    """Bolt renders exact 12-row zigzag pattern with flat #FFD500 face and #FF8A00 right/bottom edge."""
    expected_grid = (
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
    assert BOLT_GRID == expected_grid

    rendered = _render_header_with_bolt(
        bolt_colors=("#FFD500", "#FF8A00"),
        shadow_color="#B35F00",
        show_shadow=False,
    )
    colors_used = {
        str(span.style.color.name).upper()
        for span in rendered.spans
        if span.style and span.style.color is not None
    }
    assert "#FFD500" in colors_used
    assert "#FF8A00" in colors_used
    assert "#B35F00" not in colors_used

    with_shadow = _render_header_with_bolt(
        bolt_colors=("#FFD500", "#FF8A00"),
        shadow_color="#B35F00",
        show_shadow=True,
    )
    shadow_colors = {
        str(span.style.color.name).upper()
        for span in with_shadow.spans
        if span.style and span.style.color is not None
    }
    assert "#B35F00" in shadow_colors


@pytest.mark.parametrize("width", [60, 80, 100, 120])
def test_welcome_renders_solid_logo_and_bolt_across_widths(
    width: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Welcome renders compact under 80 cols, shadowless at 80, and shadowed at >= 100."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    con = Console(file=StringIO(), width=width, record=True, force_terminal=False)
    panel = build_welcome_panel(config=SparkConfig(), width=width, ollama_connected=True)
    con.print(panel)
    out = con.export_text()

    for ch in ("╔", "╗", "╚", "╝", "═", "║"):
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
