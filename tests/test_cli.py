"""Tests for Spark CLI URL detection, configuration defaults, and commands."""

from __future__ import annotations

import os
from pathlib import Path
import pytest
from typer.testing import CliRunner

from spark_cli import __version__
from spark_cli.config import (
    SparkConfig,
    ensure_spark_home,
    get_config_path,
    get_spark_home,
    load_config,
    parse_and_cast_value,
    save_config,
    set_config_value,
)
from spark_cli.main import app, is_url, parse_task_input

runner = CliRunner()


# ============================================================================
# 1. URL Detection & Input Parsing Tests
# ============================================================================


@pytest.mark.parametrize(
    "candidate,expected",
    [
        ("https://forms.google.com", True),
        ("http://forms.google.com", True),
        ("https://localhost:3000", True),
        ("http://127.0.0.1:8080/path?query=val", True),
        ("https://sub.domain.co.uk/test#section", True),
        ("www.google.com", True),
        ("make a quiz form", False),
        ("search google for flights", False),
        ("open the settings modal", False),
        ("12345", False),
        ("", False),
        ("   ", False),
    ],
)
def test_is_url(candidate: str, expected: bool) -> None:
    """Verify is_url accurately discriminates URLs from natural language tasks."""
    assert is_url(candidate) is expected


def test_parse_task_input_with_url_and_quoted_task() -> None:
    """Verify parsing when URL is provided with a single quoted task argument."""
    url, task = parse_task_input("https://forms.google.com", ["make a quiz form"])
    assert url == "https://forms.google.com"
    assert task == "make a quiz form"


def test_parse_task_input_with_url_and_unquoted_words() -> None:
    """Verify parsing when URL is followed by separate words."""
    url, task = parse_task_input("https://example.org", ["fill", "out", "survey"])
    assert url == "https://example.org"
    assert task == "fill out survey"


def test_parse_task_input_task_only() -> None:
    """Verify parsing when only a task string is provided without a URL."""
    url, task = parse_task_input("search for cheap flights to Tokyo")
    assert url is None
    assert task == "search for cheap flights to Tokyo"


def test_parse_task_input_task_words_only() -> None:
    """Verify parsing when task words are provided without quotes."""
    url, task = parse_task_input("find", ["top", "trending", "repos"])
    assert url is None
    assert task == "find top trending repos"


# ============================================================================
# 2. Config Defaults & Directory Structure Tests
# ============================================================================


def test_config_model_defaults() -> None:
    """Verify SparkConfig default field values."""
    config = SparkConfig()
    assert config.provider == "ollama"
    assert config.model == "qwen2.5:7b-instruct"
    assert config.embed_model == "nomic-embed-text"
    assert config.ollama_host == "http://localhost:11434"
    assert config.headless is False
    assert config.max_steps == 40
    assert config.safe_mode is True
    assert config.profile == "default"


def test_ensure_spark_home_creates_subdirectories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ensure_spark_home creates ~/.spark and required subdirectories on first run."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    assert not spark_dir.exists()
    created_path = ensure_spark_home()
    assert created_path == spark_dir.resolve()
    assert spark_dir.is_dir()

    # Subfolders: runs, profiles, memory, plugins, rag
    for sub in ("runs", "profiles", "memory", "plugins", "rag"):
        sub_dir = spark_dir / sub
        assert sub_dir.is_dir(), f"Expected subdirectory {sub} was not created"

    # Default config.toml file
    config_file = spark_dir / "config.toml"
    assert config_file.is_file(), "Expected config.toml was not created"

    # Loaded defaults
    cfg = load_config()
    assert cfg.provider == "ollama"
    assert cfg.model == "qwen2.5:7b-instruct"
    assert cfg.embed_model == "nomic-embed-text"
    assert cfg.headless is False
    assert cfg.max_steps == 40


def test_parse_and_cast_value() -> None:
    """Verify type validation and casting for configuration keys."""
    # Boolean
    assert parse_and_cast_value("headless", "true") is True
    assert parse_and_cast_value("headless", "1") is True
    assert parse_and_cast_value("headless", "false") is False
    assert parse_and_cast_value("safe_mode", "no") is False

    with pytest.raises(ValueError, match="Invalid boolean value"):
        parse_and_cast_value("headless", "not-a-bool")

    # Integer
    assert parse_and_cast_value("max_steps", "25") == 25
    with pytest.raises(ValueError):
        parse_and_cast_value("max_steps", "-5")
    with pytest.raises(ValueError):
        parse_and_cast_value("max_steps", "abc")

    # Strings
    assert parse_and_cast_value("provider", "anthropic") == "anthropic"
    assert parse_and_cast_value("model", "claude-3-5-sonnet") == "claude-3-5-sonnet"

    # Unknown key
    with pytest.raises(KeyError, match="Unknown configuration key"):
        parse_and_cast_value("nonexistent_key", "val")


def test_set_config_value_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify set_config_value modifies and persists settings."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    updated, val = set_config_value("provider", "openai")
    assert updated.provider == "openai"
    assert val == "openai"

    reloaded = load_config()
    assert reloaded.provider == "openai"


# ============================================================================
# 3. CLI Invocations & Output Tests
# ============================================================================


def test_cli_version() -> None:
    """Verify `spark version` outputs version number and banner."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "SPARK" in result.stdout
    assert __version__ in result.stdout


def test_cli_help() -> None:
    """Verify `spark --help` shows usage and commands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "doctor" in result.stdout
    assert "config" in result.stdout
    assert "version" in result.stdout


def test_cli_config_show(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `spark config` displays current settings in a table."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "ollama" in result.stdout
    assert "qwen2.5:7b-instruct" in result.stdout
    assert "40" in result.stdout


def test_cli_config_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `spark config set <key> <value>` updates settings."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    result = runner.invoke(app, ["config", "set", "max_steps", "60"])
    assert result.exit_code == 0
    assert "Successfully updated" in result.stdout
    assert "60" in result.stdout

    reloaded = load_config()
    assert reloaded.max_steps == 60


def test_cli_config_set_invalid_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `spark config set` fails cleanly with an unknown key."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    result = runner.invoke(app, ["config", "set", "bad_setting", "123"])
    assert result.exit_code == 1
    assert "Unknown configuration key" in result.stdout


def test_cli_default_command_with_url_and_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default command parses URL and task and dispatches to the agent loop."""
    from unittest.mock import AsyncMock, patch
    from spark_cli.agent.loop import RunResult

    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    fake_res = RunResult(success=True, result_text="Done", steps=1)
    with patch("spark_cli.main.agent_run_task", new=AsyncMock(return_value=fake_res)) as mock_agent:
        result = runner.invoke(app, ["https://forms.google.com", "make a quiz form"])

    assert result.exit_code == 0
    mock_agent.assert_called_once()
    kwargs = mock_agent.call_args.kwargs
    assert kwargs["url"] == "https://forms.google.com"
    assert kwargs["task"] == "make a quiz form"


def test_cli_default_command_task_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default command parses task-only invocations correctly."""
    from unittest.mock import AsyncMock, patch
    from spark_cli.agent.loop import RunResult

    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    fake_res = RunResult(success=True, result_text="Done", steps=1)
    with patch("spark_cli.main.agent_run_task", new=AsyncMock(return_value=fake_res)) as mock_agent:
        result = runner.invoke(app, ["find cheap hotels in Seattle"])

    assert result.exit_code == 0
    mock_agent.assert_called_once()
    kwargs = mock_agent.call_args.kwargs
    assert kwargs["url"] is None
    assert kwargs["task"] == "find cheap hotels in Seattle"


def test_cli_default_command_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify global flags passed to default command are forwarded to agent_run_task."""
    from unittest.mock import AsyncMock, patch
    from spark_cli.agent.loop import RunResult

    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    fake_res = RunResult(success=True, result_text="Dry run", steps=0)
    with patch("spark_cli.main.agent_run_task", new=AsyncMock(return_value=fake_res)) as mock_agent:
        result = runner.invoke(
            app,
            [
                "https://news.ycombinator.com",
                "summarize top story",
                "--headless",
                "--provider",
                "anthropic",
                "--model",
                "claude-3-5-sonnet",
                "--max-steps",
                "10",
                "--yolo",
                "--verbose",
                "--dry-run",
            ],
        )

    assert result.exit_code == 0
    mock_agent.assert_called_once()
    kwargs = mock_agent.call_args.kwargs
    assert kwargs["url"] == "https://news.ycombinator.com"
    assert kwargs["task"] == "summarize top story"
    assert kwargs["headless"] is True
    assert kwargs["config"].provider == "anthropic"
    assert kwargs["config"].model == "claude-3-5-sonnet"
    assert kwargs["max_steps"] == 10
    assert kwargs["yolo"] is True
    assert kwargs["verbose"] is True
    assert kwargs["dry_run"] is True


def test_cli_doctor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `spark doctor` outputs diagnostic table and components."""
    spark_dir = tmp_path / ".spark"
    spark_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    result = runner.invoke(app, ["doctor"])
    assert "Python Version" in result.stdout
    assert "Playwright Package" in result.stdout
    assert "Chromium Browser" in result.stdout
    assert "~/.spark Directory" in result.stdout
    assert "Ollama Installed" in result.stdout
    assert "Ollama Server" in result.stdout
    assert "optional (cloud fallback)" in result.stdout
