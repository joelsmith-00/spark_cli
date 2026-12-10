"""Tests for Stage 8D-2 Google Docs letter builder, mock server, downloads, and .docx verification."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig
from spark_cli.docs.letters.generator import LetterSpec, render_letter_text
from spark_cli.docs.letters.google_docs import (
    GoogleDocLetterRecipe,
    is_forbidden_share_action,
    resolve_letters_download_dir,
    sanitize_doc_filename,
    verify_docx_matches_text,
)
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.runner import run_recipe

cli_runner = CliRunner()


class DummyDocsProvider(BaseProvider):
    """Minimal offline provider for Docs builder tests."""

    @property
    def name(self) -> str:
        return "dummy-docs"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return "{}"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        return json.dumps({"action": "finish", "success": False, "result": "Fallback stop"})

    def embed(self, text: str) -> list[float]:
        return [0.0] * 8


def _sample_spec() -> LetterSpec:
    return LetterSpec(
        letter_type="leave",
        sender_name="Test Person",
        sender_designation="Analyst",
        sender_organization="Example Company",
        recipient_title="Manager",
        recipient_org="Example Company",
        date="07 December 2026",
        subject="Spark Test - Leave Letter",
        salutation="Dear Manager,",
        paragraphs=[
            "I am writing to respectfully request leave on 12 December 2026 for a family event.",
            "All pending deliverables have been documented for the team.",
        ],
        closing="Yours sincerely,",
        signature="Test Person\nAnalyst\nExample Company",
    )


def test_filename_sanitizing_allowlist_and_share_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downloads enforce allowlist & filename sanitization, and Share actions are blocked."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    assert sanitize_doc_filename("Leave: / * ? <Letter>", "docx") == "Leave Letter.docx"
    assert sanitize_doc_filename("!!!", ".pdf") == "Spark Document.pdf"
    assert is_forbidden_share_action("Open Share dialog") is True
    assert is_forbidden_share_action("Add collaborator") is True

    # Sensitive directory is ALWAYS blocked even with yes=True
    with pytest.raises(PermissionError):
        resolve_letters_download_dir("/etc/SparkLetters", yes=True)

    custom_dir = tmp_path / "my_letters"
    # Declining interactive prompt refuses access
    with pytest.raises(PermissionError):
        resolve_letters_download_dir(
            custom_dir,
            yes=False,
            console=Console(file=StringIO(), no_color=True),
            input_fn=lambda _: "n",
        )

    # Confirming adds root and allows write
    approved_dir = resolve_letters_download_dir(
        custom_dir,
        yes=False,
        console=Console(file=StringIO(), no_color=True),
        input_fn=lambda _: "y",
    )
    assert approved_dir == custom_dir.resolve()
    assert approved_dir.exists()


def test_google_doc_letter_recipe_full_mock_flow_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs full 9-step GoogleDocLetterRecipe against LocalTestServer: types, formats, downloads docx+pdf, verifies."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    copied_vals: list[str] = []
    opened_paths: list[str] = []
    monkeypatch.setattr(
        "spark_cli.docs.letters.google_docs.copy_to_clipboard",
        lambda val: (copied_vals.append(val), True)[1],
    )
    monkeypatch.setattr(
        "spark_cli.docs.letters.google_docs.open_path",
        lambda p: (opened_paths.append(str(p)), str(p))[1],
    )

    with LocalTestServer() as srv:
        dl_dir = tmp_path / "SparkLetters"
        spec = _sample_spec()
        recipe = GoogleDocLetterRecipe()

        res = asyncio.run(
            run_recipe(
                recipe,
                {
                    "request": "Spark Test - Leave Letter",
                    "url": f"{srv.base_url}/docs/new",
                    "format": "both",
                    "download_dir": str(dl_dir),
                    "copy": True,
                    "open_folder": True,
                    "yes": True,
                    "_preapproved_spec": spec,
                },
                provider=DummyDocsProvider(),
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )

        assert res.success is True
        assert res.outputs["docx_path"]
        assert res.outputs["pdf_path"]
        docx_p = Path(res.outputs["docx_path"])
        pdf_p = Path(res.outputs["pdf_path"])
        assert docx_p.exists() and docx_p.parent == dl_dir.resolve()
        assert pdf_p.exists() and pdf_p.parent == dl_dir.resolve()
        assert "hl=en" in res.outputs["doc_url"]
        assert copied_vals == [res.outputs["doc_url"]]
        assert opened_paths == [str(dl_dir.resolve())]

        # Verify Share dialog was never opened
        doc_state = getattr(srv._server, "_mock_doc_state", {})
        assert doc_state.get("share_opened") is False
        assert doc_state.get("bold_lines")
        assert doc_state.get("aligned") == "left"

        # Independent python-docx text verification check
        ok_ver, ver_msg = verify_docx_matches_text(docx_p, render_letter_text(spec))
        assert ok_ver is True, ver_msg


def test_google_doc_letter_verification_mismatch_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupted/mismatched downloaded .docx triggers clear verification failure."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    with LocalTestServer() as srv:
        assert srv._server is not None
        srv._server._mock_doc_mismatch = True  # type: ignore[attr-defined]
        dl_dir = tmp_path / "SparkLetters"
        spec = _sample_spec()
        recipe = GoogleDocLetterRecipe()

        res = asyncio.run(
            run_recipe(
                recipe,
                {
                    "request": "Spark Test - Leave Letter",
                    "url": f"{srv.base_url}/docs/new",
                    "format": "docx",
                    "download_dir": str(dl_dir),
                    "yes": True,
                    "_preapproved_spec": spec,
                },
                provider=DummyDocsProvider(),
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )

        assert res.success is False
        assert "mismatch" in res.message.lower()


def test_doc_letter_live_test_guard_requires_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark doc-letter --test` refuses to run live browser unless SPARK_LIVE_TEST=1."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    monkeypatch.delenv("SPARK_LIVE_TEST", raising=False)

    res = cli_runner.invoke(app, ["doc-letter", "--test"])
    assert res.exit_code == 1
    import re
    clean_out = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "SPARK_LIVE_TEST=1" in clean_out


def test_docs_export_opens_new_tab_closes_original_and_records_created_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export that opens a popup tab and closes the original page still downloads cleanly & records created_items."""
    from spark_cli.cleanup import list_created_items

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    with LocalTestServer() as srv:
        dl_dir = tmp_path / "SparkLetters"
        spec = _sample_spec()
        recipe = GoogleDocLetterRecipe()

        res = asyncio.run(
            run_recipe(
                recipe,
                {
                    "request": "Spark Test - Popup Export",
                    "url": f"{srv.base_url}/docs/document/d/mock-popup-doc-123/edit?hl=en",
                    "format": "docx",
                    "download_dir": str(dl_dir),
                    "yes": True,
                    "_preapproved_spec": spec,
                },
                provider=DummyDocsProvider(),
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )

        assert res.success is True, res.message
        docx_p = Path(str(res.outputs.get("docx_path") or ""))
        assert docx_p.is_file() and docx_p.stat().st_size > 100

        items = list_created_items(test_only=False)
        assert any(
            it["type"] == "google-doc" and it["item_id"] == "mock-popup-doc-123"
            for it in items
        )


def test_browser_session_closed_page_recovery_and_download_resume_without_retype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closed tab triggers current_page() recovery; download retry resumes without creating or retyping."""
    from unittest.mock import patch
    from spark_cli.docs.letters.google_docs import execute_google_docs_build
    from spark_cli.safety.paths import add_allowed_root

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))

    with LocalTestServer() as srv:
        dl_dir = tmp_path / "SparkLetters"
        dl_dir.mkdir(parents=True, exist_ok=True)
        add_allowed_root(str(dl_dir))

        spec = _sample_spec()
        full_text = render_letter_text(spec)

        # 1. Closed-page recovery on BrowserSession.current_page() + closed-page error during download
        async def _run_recovery() -> Any:
            async with BrowserSession(profile="docs_rec_1", headless=True, config=SparkConfig(headless=True)) as sess:
                edit_url = f"{srv.base_url}/docs/document/d/mock-doc-123/edit?hl=en"
                await sess.goto(edit_url)
                # Simulate all tabs closing unexpectedly
                for p in list(sess.pages):
                    await p.close()
                assert sess.pages == []
                recovered = await sess.current_page()
                assert "mock-doc-123" in recovered.url

                # Simulate closed-page error once on first download attempt inside execute_google_docs_build
                orig_dl = sess.expect_download_anywhere
                calls = 0

                async def _flaky_dl(trigger_fn: Any, *, timeout_ms: int = 20_000) -> Any:
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise RuntimeError("Target page, context or browser has been closed")
                    return await orig_dl(trigger_fn, timeout_ms=timeout_ms)

                with patch.object(sess, "expect_download_anywhere", side_effect=_flaky_dl):
                    res = await execute_google_docs_build(
                        recipe_name="verify-letter",
                        doc_title="Spark Test - Recovery Doc",
                        full_text=full_text,
                        bold_target="Subject:",
                        target_url=f"{srv.base_url}/docs/new",
                        fmt="docx",
                        download_dir=str(dl_dir),
                        yes=True,
                        copy=False,
                        open_folder=False,
                        session=sess,
                        ui=Console(file=StringIO(), no_color=True),
                        provider=DummyDocsProvider(),
                        config=SparkConfig(headless=True),
                        context={"yolo": True},
                    )
                assert calls >= 2
                return res

        res_rec = asyncio.run(_run_recovery())
        assert res_rec.success is True, res_rec.message

        # 2. resume_from_download=True downloads PDF cleanly without visiting /docs/new or retyping
        srv._server._request_paths.clear()  # type: ignore[union-attr]

        async def _run_resume_dl() -> Any:
            async with BrowserSession(profile="docs_rec_2", headless=True, config=SparkConfig(headless=True)) as sess:
                return await execute_google_docs_build(
                    recipe_name="verify-letter",
                    doc_title="Spark Test - Recovery Doc",
                    full_text=full_text,
                    bold_target="Subject:",
                    target_url=f"{srv.base_url}/docs/new",
                    fmt="both",
                    download_dir=str(dl_dir),
                    yes=True,
                    copy=False,
                    open_folder=False,
                    session=sess,
                    ui=Console(file=StringIO(), no_color=True),
                    provider=DummyDocsProvider(),
                    config=SparkConfig(headless=True),
                    context={"yolo": True},
                    resume_doc_url=f"{srv.base_url}/docs/document/d/mock-doc-123/edit?hl=en",
                    resume_from_download=True,
                    initial_state={"docx_path": str(res_rec.outputs.get("docx_path") or "")},
                )

        res_dl = asyncio.run(_run_resume_dl())
        assert res_dl.success is True, res_dl.message
        assert res_dl.steps_run == 4  # open, wait_editor, download (pdf only), verify
        req_paths = list(srv._server._request_paths)  # type: ignore[union-attr]
        assert not any("/docs/new" in p for p in req_paths), f"Must not create a second doc: {req_paths}"
        assert any("/docs/download/pdf" in p for p in req_paths)
        assert not any("/docs/download/docx" in p for p in req_paths)  # existing .docx was skipped!
