"""Tests for Spark CLI Browser Engine (Stage 3) using a local HTTP test server."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.browser import (
    BrowserSession,
    SparkBrowserError,
    detect_blocker,
    normalize_url,
    wait_for_human,
)
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, load_config, parse_viewport, set_config_value
from spark_cli.main import app
from spark_cli.ui.session import InteractiveSession

runner = CliRunner()


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    """Start a local HTTP test server for the module."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_normalize_url_and_viewport_parsing() -> None:
    """Verify URL normalization and viewport config parsing."""
    assert normalize_url("example.com") == "https://example.com"
    assert normalize_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080"
    assert normalize_url("https://forms.google.com") == "https://forms.google.com"
    with pytest.raises(SparkBrowserError):
        normalize_url("   ")

    assert parse_viewport("1280x800") == (1280, 800)
    with pytest.raises(ValueError):
        parse_viewport("invalid")


def test_browser_config_defaults_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Stage 3 config defaults and validation."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    cfg = load_config()
    assert cfg.browser_channel == "auto"
    assert cfg.viewport == "1280x800"
    assert cfg.lite_mode is False
    assert cfg.downloads_dir == "./downloads"
    assert cfg.screenshots_dir == "~/.spark/screenshots"

    updated, val = set_config_value("browser_channel", "chromium")
    assert updated.browser_channel == "chromium"
    assert val == "chromium"

    with pytest.raises(ValueError, match="Invalid browser_channel"):
        set_config_value("browser_channel", "safari")


def test_browser_helpers_end_to_end(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test goto, click, type, select, scroll, upload, download, screenshot, and page info."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    from spark_cli.safety.paths import add_allowed_root

    add_allowed_root(tmp_path)
    upload_file_path = tmp_path / "sample_upload.txt"
    upload_file_path.write_text("hello from spark upload", encoding="utf-8")
    dl_dir = tmp_path / "dl"
    shot_path = tmp_path / "shots" / "page.png"

    async def _run() -> None:
        async with BrowserSession(
            profile="test_e2e",
            headless=True,
            channel="chromium",
            downloads_dir=dl_dir,
        ) as browser:
            # 1. goto + page info
            final_url = await browser.goto(test_server.base_url)
            assert final_url.startswith(test_server.base_url)
            info = await browser.get_page_info()
            assert info["title"] == "Spark Browser Test Page"
            assert info["viewport"] == {"width": 1280, "height": 800}

            # 2. click + wait_for_stable
            await browser.click("#action-btn")
            await browser.wait_for_stable(quiet_ms=150, max_wait_ms=1500)
            assert await browser.page.inner_text("#btn-status") == "Clicked!"

            # 3. type_text + press_key
            await browser.type_text("#text-input", "Spark")
            await browser.press_key("!", selector="#text-input")
            assert await browser.page.input_value("#text-input") == "Spark!"

            # 4. select_option
            selected = await browser.select_option("#color-select", "green")
            assert selected == ["green"]

            # 5. scroll down, up, and to element
            await browser.scroll("down", amount=400)
            y1 = await browser.page.evaluate("() => window.scrollY")
            assert y1 > 0

            await browser.scroll("up", amount=200)
            y2 = await browser.page.evaluate("() => window.scrollY")
            assert y2 < y1

            await browser.scroll("to", selector="#bottom-target")
            y3 = await browser.page.evaluate("() => window.scrollY")
            assert y3 >= y1

            # 6. upload_file
            await browser.upload_file("#file-upload", upload_file_path)
            assert await browser.page.inner_text("#upload-status") == upload_file_path.name

            # 7. download
            saved_dl = await browser.download("#download-link", dest_dir=dl_dir)
            assert saved_dl.exists()
            assert saved_dl.parent == dl_dir
            assert saved_dl.read_text(encoding="utf-8") == "Spark Stage 3 download test payload\n"

            # 8. screenshot (bytes and file)
            png_bytes = await browser.screenshot()
            assert isinstance(png_bytes, bytes)
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

            saved_shot = await browser.screenshot(path=shot_path)
            assert isinstance(saved_shot, Path)
            assert saved_shot.exists() and saved_shot.stat().st_size > 0

    asyncio.run(_run())


def test_tab_management_and_popup_autofollow(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify new_tab, list_tabs, switch_tab, close_tab, and popup auto-following."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    async def _run() -> None:
        async with BrowserSession(
            profile="test_tabs",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(test_server.base_url)
            tabs0 = await browser.list_tabs()
            assert len(tabs0) == 1

            # Click target="_blank" link -> auto-follow popup/new tab
            async with browser.context.expect_page():
                await browser.click("#popup-link")
            await browser.page.wait_for_load_state("domcontentloaded")
            assert "/popup" in browser.page.url
            tabs1 = await browser.list_tabs()
            assert len(tabs1) == 2

            # Manual new_tab & switch_tab
            await browser.new_tab(f"{test_server.base_url}/login")
            tabs2 = await browser.list_tabs()
            assert len(tabs2) == 3

            await browser.switch_tab(0)
            assert browser.page.url.rstrip("/") == test_server.base_url.rstrip("/")

            await browser.close_tab(2)
            tabs3 = await browser.list_tabs()
            assert len(tabs3) == 2

    asyncio.run(_run())


def test_detect_blocker_and_headless_handoff(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify detect_blocker on fake login/2fa/captcha/consent pages and headless error."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    async def _run() -> None:
        async with BrowserSession(
            profile="test_handoff",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(test_server.base_url)
            assert await detect_blocker(browser.page) is None

            await browser.goto(f"{test_server.base_url}/login")
            assert await detect_blocker(browser.page) == "login"

            await browser.goto(f"{test_server.base_url}/2fa")
            assert await detect_blocker(browser.page) == "2fa"

            await browser.goto(f"{test_server.base_url}/captcha")
            assert await detect_blocker(browser.page) == "captcha"

            await browser.goto(f"{test_server.base_url}/consent")
            assert await detect_blocker(browser.page) == "consent"

            with pytest.raises(SparkBrowserError, match="--show"):
                await wait_for_human(browser, "login")

    asyncio.run(_run())


def test_clean_shutdown_leaves_no_live_lock_or_process(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BrowserSession closes cleanly on errors and leaves no live Chrome lock."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))
    profile_dir = spark_dir / "profiles" / "test_shutdown"

    async def _run() -> None:
        with pytest.raises(RuntimeError, match="boom"):
            async with BrowserSession(
                profile="test_shutdown",
                headless=True,
                channel="chromium",
                downloads_dir=tmp_path / "dl",
            ) as browser:
                await browser.goto(test_server.base_url)
                raise RuntimeError("boom")

    asyncio.run(_run())

    lock_file = profile_dir / "SingletonLock"
    if lock_file.is_symlink():
        target = os.readlink(lock_file)
        if "-" in target:
            pid_str = target.rsplit("-", 1)[-1]
            if pid_str.isdigit():
                with pytest.raises(ProcessLookupError):
                    os.kill(int(pid_str), 0)

    # Launching the same profile again must succeed cleanly
    async def _relaunch() -> None:
        async with BrowserSession(
            profile="test_shutdown",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(test_server.base_url)
            assert browser.page.url.startswith(test_server.base_url)

    asyncio.run(_relaunch())


def test_cli_browser_commands_and_slash_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify spark browser-test --headless, spark profiles, and interactive slash commands."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    # 1. spark browser-test --headless
    res_bt = runner.invoke(app, ["browser-test", "--headless"])
    assert res_bt.exit_code == 0
    assert "All browser engine checks passed" in res_bt.stdout

    # 2. spark profiles
    (spark_dir / "profiles" / "work").mkdir(parents=True, exist_ok=True)
    res_prof = runner.invoke(app, ["profiles"])
    assert res_prof.exit_code == 0
    assert "work" in res_prof.stdout

    # 3. Interactive session slash commands reuse CLI handlers
    session = InteractiveSession()
    with patch("spark_cli.main.list_profiles_cmd") as mock_profiles:
        assert session.handle_line("/profiles") is True
        mock_profiles.assert_called_once_with(ctx=None)

    with patch("spark_cli.main.browser_test_cmd") as mock_bt:
        assert session.handle_line("/browser-test --headless") is True
        mock_bt.assert_called_once_with(headless=True)

    with patch("spark_cli.main.login_cmd") as mock_login:
        assert session.handle_line("/login google --profile work") is True
        mock_login.assert_called_once_with(site="google", profile="work")

    with patch("spark_cli.main.open_cmd") as mock_open:
        assert session.handle_line("/open https://example.com --headless") is True
        mock_open.assert_called_once_with(
            url="https://example.com", profile=None, headless=True
        )
