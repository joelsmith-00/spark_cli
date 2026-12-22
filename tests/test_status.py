"""Tests for Stage 11B: `spark status` / `/status` feature status screen and read-only live probes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.main import app
from spark_cli.status import (
    StatusReport,
    collect_offline_status,
    get_cached_status_summary,
    get_status_debug_dir,
    get_status_json_path,
    render_status_report,
    run_live_status_probes,
    save_cached_status_report,
)
from spark_cli.ui.session import InteractiveSession
from spark_cli.ui.welcome import build_welcome_panel


def test_offline_status_all_19_features_fast_and_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline status checks return all 19 features in <5s, with Gmail send marked manual."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    with patch("spark_cli.status._check_ollama_fast", return_value=("failing", "Ollama not running", "Run: ollama serve")):
        t0 = time.monotonic()
        rep = collect_offline_status(SparkConfig())
        elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert len(rep.features) == 20
    by_id = {f.id: f for f in rep.features}

    assert by_id["local-model"].state == "failing"
    assert "ollama serve" in by_id["local-model"].hint.lower()
    assert by_id["gmail-send"].summary == "manual: never auto-tested"
    assert by_id["gmail-send"].live_probeable is False
    assert "Canva live" in by_id["pptx-fill-template"].summary
    assert by_id["file-index"].state == "not_set_up"
    assert by_id["safety-system"].state == "ok"
    assert by_id["office-tools"].state == "ok"
    assert by_id["doc-from-reference"].state == "ok"
    assert by_id["guided-paper"].state in ("ok", "unverified")
    assert sum(rep.counts.values()) == 20

    # Render grouped Rich table without errors
    buf = StringIO()
    con = Console(file=buf, width=110, no_color=True)
    render_status_report(rep, console=con)
    rendered = buf.getvalue()
    assert "Spark Feature Status" in rendered
    assert "Gmail send" in rendered
    assert "manual: never auto-tested" in rendered


def test_status_json_merge_and_welcome_cached_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status.json live results merge into offline checks and render in welcome header with zero live calls."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    fresh_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    get_status_json_path().write_text(
        json.dumps(
            {
                "updated_at": fresh_ts,
                "last_summary": "11 OK · 7 unverified · 1 not set up · 0 failing",
                "live": {
                    "google-forms": {
                        "state": "ok",
                        "summary": "Live read-only check passed",
                        "hint": "",
                        "last_live_checked": fresh_ts,
                    },
                    "gmail-send": {
                        "state": "ok",
                        "summary": "should be ignored",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
        rep = collect_offline_status(SparkConfig())
    by_id = {f.id: f for f in rep.features}
    assert by_id["google-forms"].state == "ok"
    assert by_id["google-forms"].source == "cached_live"
    # Gmail send never gets overwritten by status.json cache
    assert by_id["gmail-send"].summary == "manual: never auto-tested"

    assert "11 OK" in get_cached_status_summary()

    con = Console(file=StringIO(), width=100, record=True, force_terminal=False)
    with patch("spark_cli.status.run_live_status_probes", side_effect=AssertionError("Must not probe live!")):
        panel = build_welcome_panel(config=SparkConfig(), width=100, ollama_connected=True)
        con.print(panel)
    out = con.export_text()
    assert "Features:" in out
    assert "11 OK" in out


def test_cli_status_json_and_interactive_slash_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark status --json` emits valid StatusReport JSON and `/status` works in InteractiveSession."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    runner = CliRunner()
    with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
        res = runner.invoke(app, ["status", "--json"])
    assert res.exit_code == 0, res.output
    parsed = StatusReport.model_validate_json(res.output)
    assert len(parsed.features) == 20
    assert get_status_json_path().is_file()

    # Confirmation refusal on `--live` does not launch browser
    with patch("spark_cli.status.run_live_status_probes", side_effect=AssertionError("Should not run!")):
        res_cancel = runner.invoke(app, ["status", "--live", "forms"], input="n\n")
    assert res_cancel.exit_code == 0
    assert "Live probe cancelled" in res_cancel.output

    buf = StringIO()
    sess = InteractiveSession(console=Console(file=buf, width=100, no_color=True))
    with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
        assert sess.handle_line("/status") is True
    assert "Spark Feature Status" in buf.getvalue()


def test_live_probes_mock_server_readonly_signin_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Headless live probes inspect mock Google pages read-only, stop at login, handle timeout, and save screenshots."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    # Slow HTTP server for timeout verification
    class _SlowHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            time.sleep(0.4)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<html><body>too slow</body></html>")

        def log_message(self, *_args: object) -> None:
            return

    slow_srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    slow_thread = threading.Thread(target=slow_srv.serve_forever, daemon=True)
    slow_thread.start()

    try:
        with LocalTestServer() as srv:
            probe_urls = {
                "google-forms": f"{srv.base_url}/forms/u/0?hl=en",
                "classroom-downloader": f"{srv.base_url}/classroom?hl=en",
                "gmail-read": f"{srv.base_url}/forms/signin",  # mock login redirect/page -> not_set_up
                "youtube-upload": f"{srv.base_url}/captcha",  # mock captcha -> not_set_up
            }

            with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
                rep = asyncio.run(
                    run_live_status_probes(
                        ["google-forms", "classroom-downloader", "gmail-read", "youtube-upload"],
                        cfg=SparkConfig(profile="__status_test__"),
                        probe_urls=probe_urls,
                        timeout_s=20.0,
                    )
                )

            by_id = {f.id: f for f in rep.features}
            assert by_id["google-forms"].state == "ok"
            assert by_id["google-forms"].source == "live"
            assert by_id["classroom-downloader"].state == "ok"
            assert by_id["gmail-read"].state == "not_set_up"
            assert "spark login google" in by_id["gmail-read"].hint
            assert by_id["youtube-upload"].state == "not_set_up"
            assert "spark login google" in by_id["youtube-upload"].hint

            # Screenshots created in ~/.spark/debug/status/
            dbg = get_status_debug_dir()
            assert (dbg / "google-forms.png").is_file()
            assert (dbg / "classroom-downloader.png").is_file()

            # Zero mutations occurred on mock server
            assert getattr(srv._server, "_mock_classroom_mutations", []) == []
            assert getattr(srv._server, "_mock_gmail_drafts", []) == []
            assert getattr(srv._server, "_mock_gmail_sent", []) == []

            # Timeout test on slow endpoint
            slow_port = slow_srv.server_address[1]
            with patch("spark_cli.status._check_ollama_fast", return_value=("ok", "Ollama reachable", "")):
                rep_to = asyncio.run(
                    run_live_status_probes(
                        ["google-docs"],
                        cfg=SparkConfig(profile="__status_test__"),
                        probe_urls={"google-docs": f"http://127.0.0.1:{slow_port}/slow"},
                        timeout_s=0.1,
                    )
                )
            by_id_to = {f.id: f for f in rep_to.features}
            assert by_id_to["google-docs"].state == "failing"
            assert "Timed out" in by_id_to["google-docs"].summary
    finally:
        slow_srv.shutdown()
        slow_srv.server_close()
