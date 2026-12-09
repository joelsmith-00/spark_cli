"""UI tests for Spark CLI welcome screen and interactive prompt session."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from prompt_toolkit.document import Document
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import SparkConfig
from spark_cli.main import app
from spark_cli.ui.session import InteractiveSession, SlashCommandCompleter
from spark_cli.ui.theme import TITLE_GRADIENT, create_console, gradient_text
from spark_cli.ui.welcome import build_welcome_panel, check_ollama_connected, show_welcome

runner = CliRunner()


# ============================================================================
# 1. Welcome Screen Rendering & Width Adaptation Tests
# ============================================================================


@pytest.mark.parametrize("width", [60, 80, 120])
def test_welcome_renders_at_widths(
    width: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify welcome screen renders cleanly at widths 60, 80, and 120."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)

    buf = StringIO()
    console = Console(file=buf, width=width, force_terminal=False)
    cfg = SparkConfig(model="qwen2.5:3b-instruct", profile="default", safe_mode=True)

    with patch("spark_cli.ui.welcome.check_ollama_connected", return_value=True):
        show_welcome(console=console, no_anim=True, config=cfg)

    output = buf.getvalue()
    assert "Welcome to Spark" in output
    assert "Spark CLI v1.0.0" in output
    assert "Commit" in output
    assert "Describe a task or paste a URL" in output
    assert "check for mistakes." in output
    assert "Local brain: Ollama (qwen2.5:3b-instruct) connected" in output
    assert "Browser profile: default" in output
    assert "Safe mode: on" in output
    assert "Tip: paste a URL and describe what to do" in output

    if width < 80:
        # Compact banner drops the bolt and large pixel logo
        assert "⚡ SPARK" in output
        assert "████████  ████████" not in output
        assert "██████████████" not in output
    else:
        # Full layout shows solid 5-row block title and 2x-scaled lightning bolt (no box-drawing chars)
        assert "████████  ████████" in output
        assert "██████████████" in output
        assert "╗" not in output and "╔" not in output and "═" not in output


def test_welcome_forced_color_contains_ansi_and_no_color_strips_ansi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify forced color outputs ANSI escape codes and NO_COLOR=1 strips all ANSI codes."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    cfg = SparkConfig()

    # 1. Forced color emits ANSI color codes
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("COLORTERM", "truecolor")

    buf_color = StringIO()
    color_console = create_console(width=100, file=buf_color)
    with patch("spark_cli.ui.welcome.check_ollama_connected", return_value=True):
        show_welcome(console=color_console, no_anim=True, config=cfg)
    assert "\x1b[" in buf_color.getvalue()

    # 2. NO_COLOR=1 suppresses all ANSI escape codes
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")

    buf_plain = StringIO()
    plain_console = create_console(width=100, file=buf_plain)
    with patch("spark_cli.ui.welcome.check_ollama_connected", return_value=True):
        show_welcome(console=plain_console, no_anim=True, config=cfg)
    assert "\x1b[" not in buf_plain.getvalue()
    assert "Welcome to Spark" in buf_plain.getvalue()


def test_gradient_text_per_character_styles() -> None:
    """Verify gradient_text applies interpolated per-character styles."""
    text = gradient_text(["SPARK"], TITLE_GRADIENT)
    assert text.plain == "SPARK"
    assert len(text.spans) == 5


def test_welcome_cli_respects_no_color(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `spark welcome --no-anim` produces no ANSI escapes when NO_COLOR=1."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")

    with patch("spark_cli.ui.welcome.check_ollama_connected", return_value=False):
        result = runner.invoke(app, ["welcome", "--no-anim"])

    assert result.exit_code == 0
    assert "\x1b[" not in result.stdout
    assert "Welcome to Spark" in result.stdout
    assert "not running" in result.stdout


def test_welcome_ollama_down_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Ollama-down state is handled gracefully without crashing."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    with patch(
        "spark_cli.ui.welcome.httpx.get",
        side_effect=httpx.ConnectError("Connection refused"),
    ):
        assert check_ollama_connected("http://localhost:11434", timeout=1.0) is False

        buf = StringIO()
        console = Console(file=buf, width=100, force_terminal=False)
        show_welcome(console=console, no_anim=True, config=SparkConfig(safe_mode=False))

    output = buf.getvalue()
    assert "Welcome to Spark" in output
    assert "not running" in output
    assert "Safe mode: off" in output


# ============================================================================
# 2. Interactive Session: Completion, Slash Commands, URL/Task, Signals
# ============================================================================


def test_slash_completer_behavior() -> None:
    """Verify slash command and subcommand tab-completion."""
    completer = SlashCommandCompleter()

    # Typing "/" lists all slash commands
    comps = [c.text for c in completer.get_completions(Document("/"), None)]
    for expected in ("/help", "/doctor", "/models", "/config", "/rag", "/ask", "/clear", "/exit"):
        assert expected in comps

    # Prefix filtering
    comps_doc = [c.text for c in completer.get_completions(Document("/do"), None)]
    assert "/doctor" in comps_doc
    assert all(c.startswith("/do") for c in comps_doc)

    # Subcommands for /rag
    comps_rag = [c.text for c in completer.get_completions(Document("/rag "), None)]
    assert set(comps_rag) == {"add", "search", "list", "clear"}

    # Config keys for /config set
    comps_cfg = [c.text for c in completer.get_completions(Document("/config set "), None)]
    assert "provider" in comps_cfg
    assert "model" in comps_cfg

    # Non-slash task text produces no slash completions
    comps_task = list(completer.get_completions(Document("open google"), None))
    assert comps_task == []


def test_session_slash_commands_reuse_existing_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify slash commands reuse existing CLI command functions."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    buf = StringIO()
    console = Console(file=buf, width=100, no_color=True)
    session = InteractiveSession(console=console)

    # /help
    assert session.handle_line("/help") is True
    assert "Spark Interactive Commands" in buf.getvalue()

    # /doctor reuses doctor_cmd
    with patch("spark_cli.main.doctor_cmd") as mock_doctor:
        assert session.handle_line("/doctor") is True
        mock_doctor.assert_called_once()

    # /models reuses list_models_cmd
    with patch("spark_cli.main.list_models_cmd") as mock_models:
        assert session.handle_line("/models") is True
        mock_models.assert_called_once()

    # /config reuses show_config_callback and set_config_cmd
    with patch("spark_cli.main.show_config_callback") as mock_cfg:
        assert session.handle_line("/config") is True
        mock_cfg.assert_called_once()

    with patch("spark_cli.main.set_config_cmd") as mock_cfg_set:
        assert session.handle_line("/config set headless true") is True
        mock_cfg_set.assert_called_once_with(key="headless", value="true")

    # /rag subcommands reuse rag_*_cmd
    with patch("spark_cli.main.rag_list_cmd") as mock_rag_list:
        assert session.handle_line("/rag list") is True
        mock_rag_list.assert_called_once()

    with patch("spark_cli.main.rag_add_cmd") as mock_rag_add:
        assert session.handle_line("/rag add README.md") is True
        mock_rag_add.assert_called_once_with(path="README.md")

    with patch("spark_cli.main.rag_search_cmd") as mock_rag_search:
        assert session.handle_line('/rag search "install spark"') is True
        mock_rag_search.assert_called_once_with(query="install spark", k=4)

    # /ask reuses ask_cmd
    with patch("spark_cli.main.ask_cmd") as mock_ask:
        assert session.handle_line("/ask how do I install Spark?") is True
        mock_ask.assert_called_once_with(question="how do I install Spark?", k=4)

    # /clear
    with patch.object(console, "clear") as mock_clear:
        assert session.handle_line("/clear") is True
        mock_clear.assert_called_once()

    # /exit returns False to terminate loop
    assert session.handle_line("/exit") is False
    assert "Goodbye!" in buf.getvalue()


def test_session_url_and_task_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify non-slash input parses URL and task and dispatches to run_task."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    session = InteractiveSession(console=Console(file=StringIO(), no_color=True))

    with patch("spark_cli.main.run_task") as mock_run:
        assert session.handle_line('https://forms.google.com "make a quiz form"') is True
        mock_run.assert_called_once()
        kwargs = mock_run.call_args.kwargs
        assert kwargs["target_or_task"] == "https://forms.google.com"
        assert kwargs["extra_args"] == ["make a quiz form"]

    with patch("spark_cli.main.run_task") as mock_run:
        assert session.handle_line("search flights to Tokyo") is True
        kwargs = mock_run.call_args.kwargs
        assert kwargs["target_or_task"] == "search"
        assert kwargs["extra_args"] == ["flights", "to", "Tokyo"]


def test_session_ctrl_c_continues_and_ctrl_d_quits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Ctrl+C keeps the session running and Ctrl+D quits with goodbye."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    buf = StringIO()
    console = Console(file=buf, width=80, no_color=True)
    session = InteractiveSession(console=console)
    assert session.history_path == spark_dir.resolve() / "history.txt"

    events = iter([KeyboardInterrupt(), "/help", EOFError()])

    def fake_prompt() -> str:
        item = next(events)
        if isinstance(item, BaseException):
            raise item
        return item

    session.run(prompt_fn=fake_prompt)
    out = buf.getvalue()
    assert "Spark Interactive Commands" in out
    assert "Goodbye!" in out


def test_no_args_launches_welcome_and_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify running `spark` with no args triggers welcome + interactive session."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    with (
        patch("spark_cli.ui.welcome.show_welcome") as mock_welcome,
        patch("spark_cli.ui.session.run_interactive_session") as mock_session,
    ):
        result = runner.invoke(app, ["--no-anim"])

    assert result.exit_code == 0
    mock_welcome.assert_called_once_with(no_anim=True)
    mock_session.assert_called_once()
