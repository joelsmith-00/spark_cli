"""Tests for Stage 4 compact DOM snapshot engine."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest

from spark_cli.agent.snapshot import estimate_tokens, take_snapshot
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    """Start a local HTTP test server for snapshot tests."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_snapshot_ids_hidden_shadow_and_dedup(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unique IDs, DOM tagging, hidden exclusion, shadow DOM, and nested dedup."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    async def _run() -> None:
        async with BrowserSession(
            profile="snap_form",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(f"{test_server.base_url}/form")
            snap = await take_snapshot(browser.page)

            # Unique contiguous IDs 1..N
            ids = [el.id for el in snap.elements]
            assert ids == list(range(1, len(snap.elements) + 1))

            # Hidden and zero-size elements excluded
            labels = [el.label for el in snap.elements]
            assert "Hidden Button" not in labels
            assert "Zero" not in labels

            # Shadow DOM button captured
            assert any(el.label == "Shadow Button" and el.in_shadow for el in snap.elements)

            # Nested link+button deduplicated to a single entry
            nested_count = sum(1 for el in snap.elements if el.label == "Nested Action")
            assert nested_count == 1

            # DOM elements are tagged with data-spark-id
            tagged_count = await browser.page.locator("[data-spark-id]").count()
            assert tagged_count >= 1

            # Re-taking snapshot reassigns IDs cleanly
            snap2 = await take_snapshot(browser.page)
            assert [el.id for el in snap2.elements] == list(range(1, len(snap2.elements) + 1))

            # JSON dict output is serializable
            as_dict = snap.to_dict()
            assert as_dict["title"] == "Complex Form"
            assert isinstance(as_dict["elements"], list)

    asyncio.run(_run())


def test_snapshot_iframe_and_modal_headers(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify same-origin iframe elements and dialog/iframe headers appear in snapshot."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    async def _run() -> None:
        async with BrowserSession(
            profile="snap_iframe_modal",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(f"{test_server.base_url}/iframe-host")
            snap_iframe = await take_snapshot(browser.page)
            labels = [el.label for el in snap_iframe.elements]
            assert "Outer Button" in labels
            assert "Inner Button" in labels
            assert "Inner field" in labels
            assert len(snap_iframe.iframes) == 1
            prompt = snap_iframe.to_prompt()
            assert "IFRAMES:" in prompt

            await browser.goto(f"{test_server.base_url}/modal")
            snap_modal = await take_snapshot(browser.page)
            assert len(snap_modal.dialogs) >= 1
            assert "DIALOGS:" in snap_modal.to_prompt()

    asyncio.run(_run())


def test_snapshot_200_elements_trimming_and_token_budget(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 200-element page trims to max_elements and stays under 1500 tokens."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    async def _run() -> None:
        async with BrowserSession(
            profile="snap_long",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(f"{test_server.base_url}/long-list")
            snap = await take_snapshot(browser.page, max_elements=60, max_text_chars=1500)

            assert len(snap.elements) == 60
            assert snap.total_elements >= 200
            assert snap.truncated_count >= 140
            assert snap.more_below is True

            prompt = snap.to_prompt()
            assert f"... {snap.truncated_count} more below, scroll to see" in prompt
            assert "SCROLL:" in prompt
            assert estimate_tokens(prompt) < 1500

    asyncio.run(_run())


def test_snapshot_include_screenshot_downscaled_jpeg(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify include_screenshot captures JPEG bytes at most 1024px wide."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    async def _run() -> None:
        async with BrowserSession(
            profile="snap_shot",
            headless=True,
            channel="chromium",
            viewport=(1440, 900),
            downloads_dir=tmp_path / "dl",
        ) as browser:
            await browser.goto(f"{test_server.base_url}/form")
            snap = await take_snapshot(browser.page, include_screenshot=True)

            assert snap.screenshot_jpeg is not None
            with Image.open(BytesIO(snap.screenshot_jpeg)) as img:
                assert img.format == "JPEG"
                assert img.width <= 1024

    asyncio.run(_run())
