"""Stage 16B tests: write paper in Google Docs from reference layout, resume, and Stage 15C+Drive fallback."""

from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path
from typing import Any

from docx import Document
from docx.oxml.ns import qn
import pymupdf
import pytest
from rich.console import Console

from spark_cli.agent.runlog import RunLogger
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.cleanup import list_created_items
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.paper.analyzer import analyze_paper_reference
from spark_cli.paper.collector import collect_paper_content
from spark_cli.paper.docs_writer import execute_google_docs_paper
from spark_cli.recipes.progress import load_progress
from spark_cli.recipes.registry import get_recipe_by_name
from spark_cli.safety.paths import add_allowed_root


def _make_fake_ieee_pdf(path: Path) -> tuple[Path, list[str]]:
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    ref_sents = [
        "Reference abstract describing sample benchmark baseline across private experiments.",
        "Reference introduction narrative explaining legacy workflow details that must not leak.",
        "Reference figure caption showing sample neural block diagram.",
        "Reference conclusion discussing hypothetical future datasets.",
    ]

    pg.insert_text(pymupdf.Point(125, 58), "Reference Two Column Paper Layout", fontsize=20, fontname="tibo")
    pg.insert_text(pymupdf.Point(190, 82), "Reference Author A, Reference Author B", fontsize=11, fontname="tiro")
    pg.insert_textbox(pymupdf.Rect(45, 112, 567, 146), f"Abstract—{ref_sents[0]}", fontsize=9.5, fontname="tibi")
    pg.insert_text(pymupdf.Point(45, 158), "Keywords—sample layout, fake study", fontsize=9.5, fontname="tiro")

    left_r = pymupdf.Rect(45, 182, 297, 730)
    right_r = pymupdf.Rect(315, 182, 567, 730)

    pg.insert_text(pymupdf.Point(left_r.x0 + 30, left_r.y0 + 12), "I. INTRODUCTION", fontsize=10.5, fontname="tibo")
    pg.insert_textbox(pymupdf.Rect(left_r.x0, left_r.y0 + 22, left_r.x1, left_r.y0 + 78), ref_sents[1], fontsize=9.5, fontname="tiro")

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 30), False)
    pix.set_rect(pix.irect, (90, 140, 210))
    pg.insert_image(pymupdf.Rect(left_r.x0 + 12, left_r.y0 + 88, left_r.x1 - 12, left_r.y0 + 150), pixmap=pix)
    pg.insert_text(pymupdf.Point(left_r.x0, left_r.y0 + 165), f"Fig. 1. {ref_sents[2]}", fontsize=8.5, fontname="tiro")

    pg.insert_text(pymupdf.Point(right_r.x0 + 30, right_r.y0 + 12), "II. CONCLUSION", fontsize=10.5, fontname="tibo")
    pg.insert_textbox(pymupdf.Rect(right_r.x0, right_r.y0 + 22, right_r.x1, right_r.y0 + 78), ref_sents[3], fontsize=9.5, fontname="tiro")

    pg.insert_text(pymupdf.Point(right_r.x0 + 40, right_r.y0 + 120), "REFERENCES", fontsize=10.5, fontname="tibo")
    pg.insert_text(pymupdf.Point(right_r.x0, right_r.y0 + 140), "[1] R. Reference, Fake Ref Entry.", fontsize=8.5, fontname="tiro")

    doc.save(str(path))
    doc.close()
    return path, ref_sents


def _collect_fake_project(ws: Path, ref_pdf: Path):
    def _ans(prompt: str) -> str:
        low = prompt.lower()
        if "title" in low:
            return "Spark Test - Guided Paper Build"
        if "authors" in low:
            return "Test Person, Example Company"
        if "abstract" in low:
            return "We evaluate a deterministic guided paper layout builder cleanly offline."
        if "keywords" in low:
            return "automation, local AI, formatting"
        if "introduction" in low:
            return "This introduction describes our clean user workflow without copied text."
        if "figure 1" in low:
            return "Clean user pipeline overview"
        if "conclusion" in low:
            return "skip"
        if "references" in low:
            return "[1] T. Person, 'Offline Docs Formatting,' Example Press."
        if "approve" in low:
            return "y"
        return "skip"

    return asyncio.run(
        collect_paper_content(
            ref_path=ref_pdf,
            console=Console(file=StringIO(), force_terminal=False, no_color=True),
            input_fn=_ans,
        )
    )


def _has_two_col_xml(docx_path: Path) -> bool:
    doc = Document(str(docx_path))
    for sec in doc.sections:
        cols_el = sec._sectPr.find(qn("w:cols"))
        if cols_el is not None:
            num = str(cols_el.get(qn("w:num")) or "")
            if num.isdigit() and int(num) >= 2:
                return True
    return False


def test_google_doc_paper_full_flow_mock_menus_verify_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recipe builds paper via Docs menus, creates 2-col .docx with empty figure & placeholders, never shares."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    ws = tmp_path / "ws"
    dl_dir = tmp_path / "DownloadsOut"
    ws.mkdir()
    dl_dir.mkdir()
    add_allowed_root(str(ws))
    add_allowed_root(str(dl_dir))

    assert get_recipe_by_name("google-doc-paper") is not None
    ref_pdf, ref_sents = _make_fake_ieee_pdf(ws / "conf_ref.pdf")
    project = _collect_fake_project(ws, ref_pdf)
    assert project.status == "approved"

    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)

    with LocalTestServer() as srv:
        async def _run() -> Any:
            async with BrowserSession(
                profile="test_docs_paper",
                headless=True,
                downloads_dir=str(dl_dir),
                config=cfg,
            ) as sess:
                return await execute_google_docs_paper(
                    project,
                    sess,
                    docs_url=f"{srv.base_url}/docs/new?hl=en",
                    dl_dir=dl_dir,
                    config=cfg,
                    ui=con,
                    yes=True,
                    allow_fallback_prompt=False,
                )

        res = asyncio.run(_run())
        assert res.success is True, buf.getvalue()
        assert srv._server is not None
        assert getattr(srv._server, "_mock_docs_new_count", 0) == 1
        doc_state = getattr(srv._server, "_mock_doc_state", {})
        assert doc_state.get("share_opened") is False
        assert doc_state.get("section_break") is True
        assert doc_state.get("columns", {}).get("num") == 2
        assert doc_state.get("page_setup", {}).get("paper_size") == "Letter"
        assert "Heading 1" in (doc_state.get("styles_updated") or [])
        assert doc_state.get("indentation", {}).get("special") == "Hanging"
        assert len(doc_state.get("tables") or []) >= 1
        assert doc_state.get("highlighted")

        docx_p = Path(str(res.outputs["docx_path"]))
        pdf_p = Path(str(res.outputs["pdf_path"]))
        assert docx_p.is_file() and pdf_p.is_file()
        assert _has_two_col_xml(docx_p) is True

        d = Document(str(docx_p))
        full_txt = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            c.text for t in d.tables for r in t.rows for c in r.cells
        )
        assert "I. INTRODUCTION" in full_txt
        assert "II. CONCLUSION" in full_txt
        assert "[Placeholder:" in full_txt
        assert "Insert Figure" in full_txt
        for s in ref_sents:
            assert s.lower() not in full_txt.lower()

        items = list_created_items()
        assert any(it.get("type") == "google-doc" and "Spark Test - Guided Paper Build" in str(it.get("title", "")) for it in items)


def test_google_doc_paper_resumes_without_second_doc_or_retyping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resuming a partial progress.json reopens the same doc_url and skips already-completed elements."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    ws = tmp_path / "ws_res"
    dl_dir = tmp_path / "DownloadsRes"
    ws.mkdir()
    dl_dir.mkdir()
    add_allowed_root(str(ws))
    add_allowed_root(str(dl_dir))

    ref_pdf, _ = _make_fake_ieee_pdf(ws / "conf_ref.pdf")
    project = _collect_fake_project(ws, ref_pdf)
    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)

    with LocalTestServer() as srv:
        doc_edit_url = f"{srv.base_url}/docs/document/d/mock-doc-123/edit?hl=en"
        # Pre-seed mock editor as if steps 0-4 already completed before interruption
        assert srv._server is not None
        srv._server._mock_doc_state = {  # type: ignore[attr-defined]
            "title": "Spark Test - Guided Paper Build",
            "text": "Spark Test - Guided Paper Build\nTest Person, Example Company\nAbstract— We evaluate cleanly.\nKeywords— automation",
            "bold_lines": [],
            "aligned": "center",
            "share_opened": False,
        }
        project.docs_url = doc_edit_url
        project.docs_id = "mock-doc-123"

        logger = RunLogger(
            task="resume paper docs test",
            url=doc_edit_url,
            provider_name="fake",
            model_name="fake",
        )
        # Mark steps 0..4 completed with title/authors/abstract/keywords already checkpointed
        from spark_cli.recipes.progress import RecipeProgress, save_progress

        prior = RecipeProgress(
            run_id=logger.run_id,
            recipe_name="google-doc-paper",
            completed_steps=[0, 1, 2, 3, 4],
            outputs={
                "doc_url": doc_edit_url,
                "doc_id": "mock-doc-123",
                "page_setup_done": True,
                "completed_elements": ["title", "authors", "abstract", "keywords"],
                "last_completed_element": "keywords",
            },
        )
        save_progress(logger.run_dir, prior)

        async def _run_resume() -> Any:
            async with BrowserSession(
                profile="test_docs_resume",
                headless=True,
                downloads_dir=str(dl_dir),
                config=cfg,
            ) as sess:
                return await execute_google_docs_paper(
                    project,
                    sess,
                    docs_url=f"{srv.base_url}/docs/new?hl=en",
                    dl_dir=dl_dir,
                    config=cfg,
                    ui=con,
                    logger=logger,
                    resume_progress=prior,
                    yes=True,
                    allow_fallback_prompt=False,
                )

        res = asyncio.run(_run_resume())
        assert res.success is True, buf.getvalue()
        # Must NEVER hit /docs/new when resuming with existing doc_url
        assert getattr(srv._server, "_mock_docs_new_count", 0) == 0
        final_text = str(getattr(srv._server, "_mock_doc_state", {}).get("text") or "")
        # Title must appear once (NOT retyped), while body section II. CONCLUSION WAS written cleanly
        assert final_text.count("Spark Test - Guided Paper Build") == 1
        assert "II. CONCLUSION" in final_text
        prog_saved = load_progress(logger.run_dir)
        assert prog_saved is not None and prog_saved.status == "completed"


def test_google_doc_paper_fallback_to_stage15c_local_and_drive_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Docs Columns menu fails twice, fallback builds 2-col local .docx (empty figs) & imports to Drive."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    ws = tmp_path / "ws_fb"
    dl_dir = tmp_path / "DownloadsFb"
    ws.mkdir()
    dl_dir.mkdir()
    add_allowed_root(str(ws))
    add_allowed_root(str(dl_dir))

    ref_pdf, ref_sents = _make_fake_ieee_pdf(ws / "conf_ref.pdf")
    project = _collect_fake_project(ws, ref_pdf)
    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)

    with LocalTestServer() as srv:
        assert srv._server is not None
        srv._server._mock_docs_fail_menu = "columns"  # type: ignore[attr-defined]

        fallback_prompts: list[str] = []

        def _pick_local_import(prompt: str) -> str:
            fallback_prompts.append(prompt)
            return "l"

        async def _run_fb() -> Any:
            async with BrowserSession(
                profile="test_docs_fallback",
                headless=True,
                downloads_dir=str(dl_dir),
                config=cfg,
            ) as sess:
                return await execute_google_docs_paper(
                    project,
                    sess,
                    docs_url=f"{srv.base_url}/docs/new?hl=en",
                    drive_url=f"{srv.base_url}/drive/u/0/my-drive?hl=en",
                    dl_dir=dl_dir,
                    config=cfg,
                    ui=con,
                    yes=True,
                    input_fn=_pick_local_import,
                )

        res = asyncio.run(_run_fb())
        assert res.success is True, f"ver={res.outputs.get('verification')} | {buf.getvalue()}"
        assert res.outputs["used_local_fallback"] is True
        assert res.outputs.get("failed_screenshot")
        assert any("[l]" in p for p in fallback_prompts)

        # Verify Drive received upload via set_input_files and imported doc is in cleanup list
        uploads = getattr(srv._server, "_mock_drive_uploads", [])
        assert len(uploads) == 1
        assert uploads[0]["filename"].endswith(".docx")
        assert "mock-doc-imported" in str(res.outputs["doc_url"])

        # Verify locally built .docx has 2-col w:cols XML, empty figure frames, and zero reference leakage
        local_docx = Path(str(res.outputs["docx_path"]))
        assert local_docx.is_file()
        assert _has_two_col_xml(local_docx) is True
        d = Document(str(local_docx))
        txt_all = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            c.text for t in d.tables for r in t.rows for c in r.cells
        )
        assert "Insert Figure 1 here" in txt_all
        for s in ref_sents:
            assert s.lower() not in txt_all.lower()

        items = list_created_items()
        assert any(it.get("item_id") == "mock-doc-imported" for it in items)
        assert res.outputs.get("route_used") == "local-build-and-import"


def test_google_doc_paper_dimension_picker_keyboard_never_clicks_squares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Docs dimension picker uses ArrowRight/Enter keyboard navigation, never clicks squares, and verifies table."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    ws = tmp_path / "ws_dp"
    dl_dir = tmp_path / "DownloadsDp"
    ws.mkdir()
    dl_dir.mkdir()
    add_allowed_root(str(ws))
    add_allowed_root(str(dl_dir))

    ref_pdf, _ = _make_fake_ieee_pdf(ws / "conf_ref.pdf")
    project = _collect_fake_project(ws, ref_pdf)
    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)

    with LocalTestServer() as srv:
        assert srv._server is not None
        srv._server._mock_docs_fail_menu = "dim_picker"  # type: ignore[attr-defined]

        async def _run() -> Any:
            async with BrowserSession(
                profile="test_docs_dimpicker",
                headless=True,
                downloads_dir=str(dl_dir),
                config=cfg,
            ) as sess:
                return await execute_google_docs_paper(
                    project,
                    sess,
                    docs_url=f"{srv.base_url}/docs/new?hl=en",
                    dl_dir=dl_dir,
                    config=cfg,
                    ui=con,
                    yes=True,
                    allow_fallback_prompt=False,
                )

        res = asyncio.run(_run())
        assert res.success is True, buf.getvalue()
        doc_state = getattr(srv._server, "_mock_doc_state", {})
        assert doc_state.get("picker_clicked") is not True
        assert len(doc_state.get("tables") or []) >= 1
        assert res.outputs.get("route_used") == "direct-google-docs"


def test_google_doc_paper_table_verify_fails_3_attempts_triggers_local_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When 1x1 table verification fails across all 3 attempts, fallback [l] builds locally and imports to Drive."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    ws = tmp_path / "ws_tv"
    dl_dir = tmp_path / "DownloadsTv"
    ws.mkdir()
    dl_dir.mkdir()
    add_allowed_root(str(ws))
    add_allowed_root(str(dl_dir))

    ref_pdf, _ = _make_fake_ieee_pdf(ws / "conf_ref.pdf")
    project = _collect_fake_project(ws, ref_pdf)
    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)

    with LocalTestServer() as srv:
        assert srv._server is not None
        srv._server._mock_docs_fail_menu = "table_verify"  # type: ignore[attr-defined]

        async def _run() -> Any:
            async with BrowserSession(
                profile="test_docs_tblfail",
                headless=True,
                downloads_dir=str(dl_dir),
                config=cfg,
            ) as sess:
                return await execute_google_docs_paper(
                    project,
                    sess,
                    docs_url=f"{srv.base_url}/docs/new?hl=en",
                    drive_url=f"{srv.base_url}/drive/u/0/my-drive?hl=en",
                    dl_dir=dl_dir,
                    config=cfg,
                    ui=con,
                    yes=True,
                    input_fn=lambda _p: "l",
                )

        res = asyncio.run(_run())
        assert res.success is True, buf.getvalue()
        assert res.outputs.get("used_local_fallback") is True
        assert res.outputs.get("route_used") == "local-build-and-import"
