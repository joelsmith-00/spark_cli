"""Tests for Stage 11D-3: error sweep across terminal variants, PTY commands, zombie browsers, and friendly errors."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

import psutil
import pytest
from rich.console import Console

from spark_cli.agent.loop import run_task
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.providers.base import BaseProvider
from spark_cli.ui.session import InteractiveSession
from spark_cli.ui.theme import render_friendly_error

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _find_spark_bin() -> str:
    cand = Path(sys.executable).parent / "spark"
    if cand.is_file():
        return str(cand)
    return sys.executable


def _spark_cmd(*args: str) -> list[str]:
    sp = _find_spark_bin()
    if sp == sys.executable:
        return [sys.executable, "-m", "spark_cli.main", *args]
    return [sp, *args]


@pytest.mark.parametrize(
    "label,extra_env",
    [
        ("TERM=dumb", {"TERM": "dumb"}),
        ("NO_COLOR=1", {"NO_COLOR": "1"}),
        ("COLS=60", {"COLUMNS": "60"}),
        ("COLS=200", {"COLUMNS": "200"}),
        ("MISSING_GIT", {"PATH": "/nonexistent_bin_dir"}),
    ],
)
def test_terminal_variants_never_crash(
    label: str,
    extra_env: dict[str, str],
    tmp_path: Path,
) -> None:
    """`spark welcome --no-anim` and `spark status` run cleanly across terminal variants and piped stdout."""
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["SPARK_HOME"] = str(tmp_path / ".spark")
    env.update(extra_env)

    p_wel = subprocess.run(
        _spark_cmd("welcome", "--no-anim"),
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )
    assert p_wel.returncode == 0, f"{label} welcome failed: {p_wel.stderr}"
    assert "Traceback" not in p_wel.stderr
    assert "Local-first browser agent" in _strip_ansi(p_wel.stdout)

    p_st = subprocess.run(
        _spark_cmd("status"),
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )
    assert p_st.returncode == 0, f"{label} status failed: {p_st.stderr}"
    assert "Traceback" not in p_st.stderr
    assert "Spark Feature Status" in _strip_ansi(p_st.stdout)


def test_pty_interactive_slash_commands_and_signals(tmp_path: Path) -> None:
    """Drive real `spark --no-anim` in a PTY over slash commands, completions, Ctrl+C, and Ctrl+D."""
    pty = pytest.importorskip("pty")
    termios = pytest.importorskip("termios")
    fcntl = pytest.importorskip("fcntl")

    spark_home = tmp_path / ".spark"
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "note.txt").write_text("sweep", encoding="utf-8")

    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["SPARK_HOME"] = str(spark_home)
    env["COLUMNS"] = "100"
    env["LINES"] = "30"
    env["TERM"] = "xterm-256color"

    master, slave = pty.openpty()

    def _setup_ctty() -> None:
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(
        _spark_cmd("--no-anim"),
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        preexec_fn=_setup_ctty,
        close_fds=True,
    )
    os.close(slave)

    chunks: list[str] = []

    def _wait_for(substr: str, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            r, _, _ = select.select([master], [], [], 0.05)
            if master in r:
                try:
                    data = os.read(master, 8192)
                    if not data:
                        break
                    chunks.append(data.decode("utf-8", errors="replace"))
                except OSError:
                    break
            if substr in _strip_ansi("".join(chunks)):
                return True
        return False

    try:
        assert _wait_for("Type your task", 6.0), "Prompt did not render"

        for cmd, marker in (
            ("/help\r", "Session & UI"),
            ("/help forms\r", "Description"),
            ("/status\r", "Spark Feature Status"),
            ("/theme light\r", "Theme set to 'light'"),
            ("/theme mono\r", "Theme set to 'mono'"),
            ("/theme dark\r", "Theme set to 'dark'"),
            ("/compact on\r", "╔═╗╔═╗╔═╗"),
            ("/logo line\r", "SPARK v"),
            ("/logo big\r", "Tips:"),
            ("/compact off\r", "Tips:"),
            ("/shortcuts\r", "Prompt Shortcuts"),
            ("/anim off\r", "Animation set to 'off'"),
            ("/anim on\r", "Animation set to 'on'"),
            ("/clear\r", ""),
        ):
            os.write(master, cmd.encode("utf-8"))
            if marker:
                assert _wait_for(marker, 5.0), f"Missing marker {marker!r} after {cmd!r}"
            else:
                time.sleep(0.25)

        # Trigger slash/at completion buffers, then clear with Ctrl+C and exit cleanly via Ctrl+D
        os.write(master, b"/he\x1b\x03")
        time.sleep(0.2)
        os.write(master, b"@no\x03")
        time.sleep(0.2)
        os.write(master, b"\x03\x04")
        assert _wait_for("Goodbye", 5.0), "Clean Ctrl+D exit message missing"
        rc = proc.wait(timeout=5)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        try:
            os.close(master)
        except OSError:
            pass

    clean = _strip_ansi("".join(chunks))
    assert "Traceback (most recent call last)" not in clean
    assert "Spark Error" not in clean


def test_mock_task_leaves_no_zombie_browser_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running a mock browser task leaves zero leftover chromium/chrome processes for the test profile."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    class _SweepFake(BaseProvider):
        def __init__(self) -> None:
            self.n = 0

        @property
        def name(self) -> str:
            return "fake-sweep"

        @property
        def supports_vision(self) -> bool:
            return False

        def embed(self, text: str) -> list[float]:
            return [0.0] * 8

        def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
            return "{}"

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            schema: Optional[dict[str, Any]] = None,
            temperature: float = 0.1,
            **_kwargs: Any,
        ) -> str:
            self.n += 1
            if self.n == 1:
                return json.dumps({"action": "extract", "what": "text"})
            return json.dumps({"action": "finish", "success": True, "result": "Done"})

    profile_tag = "__sweep_zombie_check__"
    with LocalTestServer() as srv:
        res = asyncio.run(
            run_task(
                task="Check mock form",
                url=f"{srv.base_url}/form",
                provider=_SweepFake(),
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                profile=profile_tag,
                out_dir=str(tmp_path / "runs"),
                fastpath=False,
                no_dashboard=True,
            )
        )
    assert res.success is True

    # Poll briefly to ensure browser child cleanup completed cleanly
    time.sleep(0.2)
    zombies: list[int] = []
    for p in psutil.process_iter(["pid", "cmdline", "name"]):
        try:
            cmdline = " ".join(p.info.get("cmdline") or [])
            if profile_tag in cmdline:
                zombies.append(p.info["pid"])
        except Exception:
            continue
    assert zombies == [], f"Leftover browser processes detected: {zombies}"


def test_friendly_error_hides_traceback_by_default_and_shows_with_verbose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Friendly error panel hides tracebacks by default, writes redacted logs, and reveals details only when verbose=True."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    # Non-verbose session slash error
    buf = StringIO()
    sess = InteractiveSession(console=Console(file=buf, width=100, no_color=True))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("spark_cli.main.doctor_cmd", lambda: (_ for _ in ()).throw(RuntimeError("probe boom")))
        assert sess.handle_line("/doctor") is True
    out = buf.getvalue()
    assert "Spark Error" in out
    assert "probe boom" in out
    assert "Traceback (most recent call last)" not in out

    # Verbose error prints redacted traceback too
    v_buf = StringIO()
    v_con = Console(file=v_buf, width=100, no_color=True)
    try:
        raise ValueError("verbose error test")
    except ValueError as exc:
        log_file = render_friendly_error(v_con, exc, verbose=True, context="Sweep")
    assert "Traceback (most recent call last)" in v_buf.getvalue()
    assert log_file.is_file()
