"""Tests for Stage 6 Rich Live Dashboard at widths 60, 100, and 140."""

from __future__ import annotations

import pytest
from rich.console import Console

from spark_cli.agent.planner import Plan
from spark_cli.ui.dashboard import SparkDashboard


@pytest.mark.parametrize("width", [60, 100, 140])
def test_dashboard_renders_all_widths_and_states(
    width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dashboard renders running, waiting, injection warning, and final panels cleanly."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    console = Console(record=True, width=width, force_terminal=False)
    dash = SparkDashboard(
        task="Fill form with name Joel, pick blue, and submit it",
        max_steps=40,
        model="qwen2.5:3b-instruct",
        safety_mode="normal",
        console=console,
        no_dashboard=False,
    )
    dash.set_url("https://example.com/form")
    plan = Plan(
        subgoals=["Fields filled", "Click Submit", "Finish"],
        completed={0},
        current_index=1,
    )
    dash.set_plan(plan)
    dash.add_tokens(640)
    dash.set_thought("Submit the completed form now")
    dash.finish_step(1, "Fast-path filled 4 fields", "ok", 1.2)
    dash.begin_step(2, "Clicking [5] 'Submit Form'")
    dash.set_injection_warning("Prompt injection stripped: ignore previous instructions")

    # Running frame
    console.print(dash.render(width=width))
    out_running = console.export_text()
    assert "SPARK" in out_running
    assert "PLAN" in out_running
    assert "ACTIONS" in out_running
    assert "THINKING:" in out_running
    assert "step 2/40" in out_running
    assert "Submit Form" in out_running

    # Waiting-for-human frame
    dash.set_waiting("Complete 2FA login")
    console.print(dash.render(width=width))
    raw_wait = console.export_text()
    for ch in "│╭╮╰╯─":
        raw_wait = raw_wait.replace(ch, " ")
    out_wait = " ".join(raw_wait.split())
    assert "WAITING FOR YOU: Complete 2FA login" in out_wait
    assert "Finish in the" in out_wait
    assert "press Enter" in out_wait

    # Final success and failure frames
    console.print(
        dash.render_final_panel(
            success=True,
            result_text="Submitted!",
            steps=3,
            duration_s=12.4,
            final_url="https://example.com/form",
            files=["downloads/receipt.pdf"],
            run_id="20261203_100000_abc123",
            run_dir="/tmp/runs/20261203_100000_abc123",
        )
    )
    console.print(
        dash.render_final_panel(
            success=False,
            result_text="Stopped by user",
            steps=1,
            duration_s=2.0,
        )
    )
    out_final = console.export_text()
    assert "Success" in out_final
    assert "Submitted!" in out_final
    assert "Failed" in out_final
    assert "receipt.pdf" in out_final


def test_dashboard_respects_no_color_and_non_tty_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NO_COLOR disables ANSI escape codes and non-TTY disables Live mode."""
    monkeypatch.setenv("NO_COLOR", "1")
    console = Console(record=True, width=100, force_terminal=False, no_color=True)
    dash = SparkDashboard(
        task="Read example.com",
        max_steps=10,
        model="qwen2.5:3b-instruct",
        safety_mode="strict",
        console=console,
        no_dashboard=False,
    )
    assert dash.use_live is False
    dash.set_plan(Plan(subgoals=["Read heading"]))
    console.print(dash.render(width=100))
    txt = console.export_text()
    assert "SPARK" in txt
    assert "\x1b[" not in txt
