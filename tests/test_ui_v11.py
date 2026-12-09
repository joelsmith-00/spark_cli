"""Tests for Stage 11A: v11 UI header, gradient logo, tips, Using line, @ completion, / registry, and cached toolbar."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import time
from unittest.mock import patch

from prompt_toolkit.document import Document
import pytest
from rich.console import Console

from spark_cli import __version__
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.safety.paths import add_allowed_root
from spark_cli.ui.session import (
    AtFileCompleter,
    InteractiveSession,
    SlashCommandCompleter,
    SparkCompleter,
    resolve_at_file_mentions,
)
from spark_cli.ui.theme import LOGO_GRADIENT, create_console, gradient_text
from spark_cli.ui.welcome import build_welcome_panel, get_git_status_summary


@pytest.mark.parametrize("width", [60, 80, 120])
def test_v11_header_logo_tips_and_using_at_widths(
    width: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify header, compact vs full logo, 3-line Tips, and Using line across widths 60, 80, 120."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    ensure_spark_home()

    work = tmp_path / "demo_proj"
    work.mkdir()
    cfg = SparkConfig(model="qwen2.5:3b-instruct", safety_mode="normal")

    rec_con = Console(file=StringIO(), width=width, record=True, force_terminal=False)
    with (
        patch("spark_cli.ui.welcome.check_ollama_connected", return_value=True),
        patch("spark_cli.ui.welcome.get_git_status_summary", return_value=("main", 2)),
    ):
        panel = build_welcome_panel(config=cfg, width=width, ollama_connected=True, cwd=work)
        rec_con.print(panel)

    out = rec_con.export_text()
    collapsed = " ".join(out.replace("│", " ").split())
    assert f"Spark v{__version__}" in collapsed
    assert "~/demo_proj" in collapsed
    assert "git:(main)" in collapsed
    assert "Local-first browser agent" in collapsed
    assert "Model:" in collapsed
    assert "qwen2.5:3b-instruct" in collapsed
    assert "Safety:" in collapsed
    assert "on (normal)" in collapsed
    assert "Profile:" in collapsed
    assert "Features:" in collapsed
    assert "Tips:" in collapsed
    assert "@path" in collapsed
    # Borderless welcome panel has no outer rounded box border characters
    for bch in ("╭", "╮", "╰", "╯"):
        assert bch not in out

    if width < 80:
        assert "⚡ SPARK" in out
        assert "████████  ████████" not in out
    else:
        assert "████████  ████████" in out
        assert "╗" not in out and "╔" not in out


def test_git_missing_and_no_repo_never_crash(tmp_path: Path) -> None:
    """Header omits git info cleanly outside a repo or when git binary is unavailable."""
    with patch("spark_cli.ui.welcome.subprocess.run", side_effect=FileNotFoundError("no git")):
        br, cnt = get_git_status_summary(tmp_path)
        assert br is None and cnt == 0

        con = Console(file=StringIO(), width=100, record=True, force_terminal=False)
        panel = build_welcome_panel(
            config=SparkConfig(),
            width=100,
            ollama_connected=False,
            cwd=tmp_path,
        )
        con.print(panel)
        text = con.export_text()
        assert "git:(" not in text


def test_color_gradient_truecolor_and_no_color(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forced truecolor emits RGB ANSI gradient stops (#FFD500 -> #FF8A00) and NO_COLOR strips ANSI."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    g = gradient_text(["SPARK"], LOGO_GRADIENT, bold=True)
    assert g.plain == "SPARK"
    assert len(g.spans) == 5
    # Verify yellow -> orange interpolation
    assert "#FFD500" in str(g.spans[0].style).upper() or "#ffd500" in str(g.spans[0].style).lower()

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("COLORTERM", "truecolor")
    c_buf = StringIO()
    c_con = create_console(width=100, file=c_buf)
    c_con.print(build_welcome_panel(config=SparkConfig(), width=100, ollama_connected=True))
    assert "\x1b[38;2;" in c_buf.getvalue()
    # Shadow hex #B35F00 (RGB 179;95;0) must never appear anywhere
    assert "179;95;0" not in c_buf.getvalue()

    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    p_buf = StringIO()
    p_con = create_console(width=100, file=p_buf)
    p_con.print(build_welcome_panel(config=SparkConfig(), width=100, ollama_connected=False))
    assert "\x1b[" not in p_buf.getvalue()


def test_at_file_completer_and_resolution_enforce_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`@` completion lists only allowlisted files (fuzzy matched) and refuses paths outside allowed roots."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    allowed_dir = tmp_path / "docs"
    allowed_dir.mkdir()
    secret_outside = tmp_path / "outside_secret.txt"
    secret_outside.write_text("do not leak", encoding="utf-8")

    target_file = allowed_dir / "quarterly_report.pdf"
    target_file.write_bytes(b"%PDF-1.4")
    hidden_file = allowed_dir / ".hidden_env"
    hidden_file.write_text("hidden", encoding="utf-8")

    add_allowed_root(str(allowed_dir))

    completer = SparkCompleter()
    comps = list(completer.get_completions(Document("summarize @qrep"), None))
    texts = [c.text for c in comps]
    assert f"@{target_file.resolve()}" in texts
    assert not any("outside_secret" in t for t in texts)
    assert not any(".hidden_env" in t for t in texts)
    assert any("~/docs" in str(c.display_meta) for c in comps)

    con_buf = StringIO()
    con = Console(file=con_buf, force_terminal=False, no_color=True)

    expanded, ok = resolve_at_file_mentions(f"summarize @{allowed_dir / 'quarterly_report.pdf'}", con)
    assert ok is True
    assert str(target_file.resolve()) in expanded

    _, ok_bad = resolve_at_file_mentions(f"read @{secret_outside}", con)
    assert ok_bad is False
    assert "spark access add" in con_buf.getvalue()


def test_slash_dropdown_includes_dynamic_cli_commands() -> None:
    """Slash completer exposes registry CLI commands with descriptions automatically (capped at 50)."""
    completer = SlashCommandCompleter()
    all_slash = list(completer.get_completions(Document("/"), None))
    assert len(all_slash) <= 50
    for cmd in ("/help", "/selftest", "/audit-repo", "/dataset", "/train", "/eval", "/mail", "/classroom", "/office"):
        comps = {c.text: str(c.display_meta) for c in completer.get_completions(Document(cmd[:4]), None)}
        assert cmd in comps, f"Missing {cmd} from slash completions"
        assert comps[cmd].strip() != ""


def test_bottom_toolbar_non_blocking_without_ollama_or_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Toolbar renders cleanly with Ollama/git absent and executes instantaneously from cached data."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.chdir(tmp_path)
    ensure_spark_home()

    session = InteractiveSession(
        console=Console(file=StringIO(), width=120, no_color=True),
        config=SparkConfig(model="qwen2.5:3b-instruct", profile="work", safety_mode="strict"),
    )

    with patch("spark_cli.ui.welcome.check_ollama_connected", side_effect=AssertionError("Must not block main thread!")):
        t0 = time.monotonic()
        bar = session.render_bottom_toolbar(width=120)
        elapsed = time.monotonic() - t0

    assert elapsed < 0.1
    plain = "".join(frag[1] for frag in bar)
    assert "safety: strict" in plain
    assert "ollama" in plain
    assert "qwen2.5:3b-instruct" in plain
    assert "profile work" in plain
    assert "queue 0" in plain
    assert "schedule 0" in plain


def test_themes_light_dark_mono_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/theme` persists dark/light/mono cleanly in config.toml with distinct palettes."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    from spark_cli.config import load_config
    from spark_cli.ui.theme import THEMES, get_theme_palette

    assert THEMES["light"].blue != THEMES["dark"].blue
    assert THEMES["mono"].logo_gradient != THEMES["dark"].logo_gradient

    buf = StringIO()
    sess = InteractiveSession(console=Console(file=buf, width=100, no_color=True))
    assert sess.handle_line("/theme light") is True
    assert load_config().theme == "light"
    assert get_theme_palette().name == "light"

    assert sess.handle_line("/theme mono") is True
    assert load_config().theme == "mono"

    assert sess.handle_line("/theme bogus") is True
    assert "Invalid theme" in buf.getvalue()


def test_help_grouped_searchable_shortcuts_compact_and_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grouped searchable /help, /shortcuts, /compact, /setup hint, and ollama serve hint render cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    # Deliberately do NOT create config.toml yet so first-run hint appears
    (tmp_path / ".spark").mkdir(parents=True, exist_ok=True)

    panel = build_welcome_panel(config=SparkConfig(), width=100, ollama_connected=False)
    rec = Console(file=StringIO(), width=100, record=True, force_terminal=False)
    rec.print(panel)
    txt = rec.export_text()
    assert "Run: ollama serve" in txt
    assert "Run /setup" in txt

    buf = StringIO()
    sess = InteractiveSession(console=Console(file=buf, width=100, no_color=True))
    assert sess.handle_line("/help") is True
    out = buf.getvalue()
    assert "Session & UI" in out
    assert "Files & Local Index" in out

    buf.truncate(0)
    buf.seek(0)
    assert sess.handle_line("/help status") is True
    assert "/status" in buf.getvalue()

    buf.truncate(0)
    buf.seek(0)
    assert sess.handle_line("/shortcuts") is True
    assert "Shift+Enter" in buf.getvalue()

    buf.truncate(0)
    buf.seek(0)
    assert sess.handle_line("/compact on") is True
    assert "▀▀" in buf.getvalue() or "██" in buf.getvalue()

    buf.truncate(0)
    buf.seek(0)
    assert sess.handle_line("/logo line") is True
    assert "⚡ SPARK" in buf.getvalue()

    buf.truncate(0)
    buf.seek(0)
    assert sess.handle_line("/logo full") is True
    assert "████████  ████████" in buf.getvalue()


def test_friendly_error_panel_redacts_secrets_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected errors show redacted panel + log path + run report hint without traceback unless verbose."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    fake_run_dir = tmp_path / ".spark" / "runs" / "20261208_120000_abcd"
    fake_run_dir.mkdir(parents=True, exist_ok=True)

    from spark_cli.ui.theme import render_friendly_error

    buf = StringIO()
    con = Console(file=buf, width=110, no_color=True)
    secret_tok = "ghp_" + "TopSecretTestToken9999999999"
    try:
        raise RuntimeError(f"boom with token {secret_tok}")
    except RuntimeError as exc:
        log_path = render_friendly_error(con, exc, verbose=False, context="Test")

    out = buf.getvalue()
    assert secret_tok not in out
    assert "Traceback (most recent call last)" not in out
    assert "spark report 20261208_120000_abcd" in out
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert secret_tok not in log_text
    assert "Traceback (most recent call last)" in log_text


def test_cli_lazy_imports_and_fast_startup() -> None:
    """CLI entrypoint must not load chromadb, playwright, or psutil during startup."""
    import subprocess
    import sys

    code = (
        "import sys, time, subprocess; "
        "import spark_cli.main; "
        "assert 'chromadb' not in sys.modules, 'chromadb loaded eagerly'; "
        "assert 'playwright' not in sys.modules, 'playwright loaded eagerly'; "
        "assert 'psutil' not in sys.modules, 'psutil loaded eagerly'"
    )
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert res.returncode == 0
    assert elapsed_ms < 1500

