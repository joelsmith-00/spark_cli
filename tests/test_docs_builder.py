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
