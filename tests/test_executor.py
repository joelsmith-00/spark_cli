"""Tests for Stage 4 action executor and CLI commands (inspect, act, playground, doctor)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from spark_cli.agent.actions import (
    AskUserAction,
    ClickAction,
    DownloadAction,
    ExtractAction,
    FinishAction,
    GoBackAction,
    GotoAction,
    NewTabAction,
    PressKeyAction,
    ScreenshotAction,
    ScrollAction,
    SelectAction,
    SwitchTabAction,
    TypeAction,
    UploadFileAction,
    WaitAction,
)
from spark_cli.agent.executor import execute
from spark_cli.agent.snapshot import take_snapshot
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.main import app

runner = CliRunner()


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    """Start local HTTP test server for executor tests."""
    server = LocalTestServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_execute_all_actions_and_overlay_fallback(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise every action type and verify overlay JS click fallback."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    upload_src = tmp_path / "doc.txt"
    upload_src.write_text("upload payload", encoding="utf-8")
    dl_dir = tmp_path / "dl"

    async def _run() -> None:
        async with BrowserSession(
            profile="exec_all",
            headless=True,
            channel="chromium",
            downloads_dir=dl_dir,
        ) as browser:
            # 1. goto
            snap0 = await take_snapshot(browser.page)
            res_goto = await execute(GotoAction(url=f"{test_server.base_url}/form"), browser, snap0)
            assert res_goto.ok and res_goto.changed

            snap = await take_snapshot(browser.page)
            by_label = {el.label: el.id for el in snap.elements}

            # 2. type (text input + contenteditable)
            res_type = await execute(
                TypeAction(id=by_label["Full Name"], text="Ada Lovelace"), browser, snap
            )
            assert res_type.ok and res_type.changed

            res_ce = await execute(
                TypeAction(id=by_label["Rich Notes"], text="Hello note"), browser, snap
            )
            assert res_ce.ok and res_ce.changed

            # 3. click checkbox & shadow button
            res_chk = await execute(ClickAction(id=by_label["Subscribe to newsletter"]), browser, snap)
            assert res_chk.ok

            res_sh = await execute(ClickAction(id=by_label["Shadow Button"]), browser, snap)
            assert res_sh.ok
            assert await browser.page.evaluate("() => window.__shadowClicked") is True

            # 4. select (<select>)
            color_id = next(el.id for el in snap.elements if el.role == "select")
            res_sel = await execute(SelectAction(id=color_id, option="blue"), browser, snap)
            assert res_sel.ok

            # 5. upload_file
            file_id = next(el.id for el in snap.elements if el.role == "file")
            res_up = await execute(
                UploadFileAction(id=file_id, path=str(upload_src)),
                browser,
                snap,
                allowed_upload_dirs=[tmp_path],
            )
            assert res_up.ok
            assert await browser.page.inner_text("#file-name") == "doc.txt"

            # 6. extract (table + text)
            res_tbl = await execute(ExtractAction(what="table"), browser, snap)
            assert res_tbl.ok and "Alice" in res_tbl.message

            res_txt = await execute(ExtractAction(what="text"), browser, snap)
            assert res_txt.ok and "Complex Form" in res_txt.message

            # 7. screenshot & wait & press_key
            res_shot = await execute(ScreenshotAction(), browser, snap)
            assert res_shot.ok and isinstance(res_shot.data, bytes)

            res_wait = await execute(WaitAction(seconds=0.1), browser, snap)
            assert res_wait.ok

            res_key = await execute(PressKeyAction(key="Tab"), browser, snap)
            assert res_key.ok

            # 8. Custom dropdown on /dropdown
            await execute(GotoAction(url=f"{test_server.base_url}/dropdown"), browser, snap)
            snap_dd = await take_snapshot(browser.page)
            combo_id = next(el.id for el in snap_dd.elements if el.role == "combobox")
            res_dd = await execute(SelectAction(id=combo_id, option="Mango"), browser, snap_dd)
            assert res_dd.ok
            assert await browser.page.inner_text("#chosen-fruit") == "Mango"

            # 9. go_back
            res_back = await execute(GoBackAction(), browser, snap_dd)
            assert res_back.ok and "/form" in (res_back.new_url or "")

            # 10. new_tab & switch_tab & download on /
            res_nt = await execute(NewTabAction(url=test_server.base_url), browser, snap)
            assert res_nt.ok and res_nt.changed
            snap_home = await take_snapshot(browser.page)
            home_map = {el.label: el.id for el in snap_home.elements}

            res_dl = await execute(DownloadAction(id=home_map["Download Test File"]), browser, snap_home)
            assert res_dl.ok and Path(res_dl.data).exists()

            res_scroll = await execute(ScrollAction(direction="down", amount=400), browser, snap_home)
            assert res_scroll.ok

            res_sw = await execute(SwitchTabAction(index=0), browser, snap_home)
            assert res_sw.ok and "/form" in (res_sw.new_url or "")

            # 11. Overlay fallback on /overlay
            await execute(GotoAction(url=f"{test_server.base_url}/overlay"), browser, snap)
            snap_ov = await take_snapshot(browser.page)
            cov_id = next(el.id for el in snap_ov.elements if el.label == "Covered Button")
            res_ov = await execute(ClickAction(id=cov_id), browser, snap_ov)
            assert res_ov.ok and "JS fallback" in res_ov.message
            assert await browser.page.inner_text("#overlay-res") == "Bypassed!"

            # 12. ask_user & finish & invalid ID (never raises!)
            res_ask = await execute(AskUserAction(question="Continue?"), browser, snap_ov)
            assert res_ask.ok

            res_fin = await execute(FinishAction(success=True, result="Done"), browser, snap_ov)
            assert res_fin.ok and res_fin.message == "Done"

            res_bad = await execute(ClickAction(id=999), browser, snap_ov)
            assert res_bad.ok is False and "does not exist" in res_bad.message

    asyncio.run(_run())


def test_cli_inspect_act_and_doctor_base_model(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify spark inspect, spark act, and doctor base-name chat model matching."""
    spark_dir = tmp_path / ".spark"
    monkeypatch.setenv("SPARK_HOME", str(spark_dir))

    # 1. spark inspect --headless --json
    res_insp = runner.invoke(
        app, ["inspect", f"{test_server.base_url}/form", "--headless", "--json"]
    )
    assert res_insp.exit_code == 0
    assert "Complex Form" in res_insp.stdout
    saved_snaps = list((spark_dir / "snapshots").glob("*.json"))
    assert len(saved_snaps) == 1
    snap_data = json.loads(saved_snaps[0].read_text(encoding="utf-8"))
    assert snap_data["title"] == "Complex Form"

    # 2. spark act --headless
    res_act = runner.invoke(
        app,
        ["act", test_server.base_url, '{"action": "click", "id": 1}', "--headless"],
    )
    assert res_act.exit_code == 0
    assert "OK" in res_act.stdout

    # 3. spark doctor matches base model name (e.g. qwen2.5:3b matches qwen2.5:3b-instruct)
    fake_tags = MagicMock()
    fake_tags.status_code = 200
    fake_tags.json.return_value = {
        "models": [
            {"name": "qwen2.5:3b"},
            {"name": "nomic-embed-text:latest"},
        ]
    }
    monkeypatch.setattr(
        "spark_cli.main.load_config",
        lambda: __import__("spark_cli.config", fromlist=["SparkConfig"]).SparkConfig(
            model="qwen2.5:3b-instruct", embed_model="nomic-embed-text"
        ),
    )
    monkeypatch.setenv("COLUMNS", "140")
    with (
        patch("spark_cli.main.httpx.get", return_value=fake_tags),
        patch("spark_cli.main.shutil.which", return_value="/usr/local/bin/ollama"),
    ):
        res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    import re
    clean_doc = re.sub(r"\x1b\[[0-9;]*m", "", res_doc.stdout)
    assert "Pulled (qwen2.5:3b)" in clean_doc
    assert "nomic-embed-text:latest" in clean_doc
