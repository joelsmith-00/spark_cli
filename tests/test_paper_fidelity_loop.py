"""Stage 16C tests: Docs paper fidelity scoring, concrete suggestions, one-round refinement, status & doctor."""

from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path
import re
from typing import Any
from unittest.mock import patch

import pymupdf
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.main import app
from spark_cli.paper.collector import collect_paper_content
from spark_cli.paper.docs_writer import _click_menu_path
from spark_cli.paper.fidelity_loop import (
    HONEST_DOCS_MESSAGE,
    build_weak_aspect_suggestions,
    evaluate_and_refine_paper_docs,
)
from spark_cli.pdfx.fidelity import FidelityReport
from spark_cli.safety.paths import add_allowed_root
from spark_cli.status import collect_offline_status

cli_runner = CliRunner()


def _make_sample_two_col_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text(pymupdf.Point(130, 58), "Sample Conference Format Reference", fontsize=20, fontname="tibo")
    pg.insert_text(pymupdf.Point(200, 82), "Reference Author", fontsize=11, fontname="tiro")
    pg.insert_textbox(pymupdf.Rect(45, 112, 567, 146), "Abstract—Fake abstract summary line.", fontsize=9.5, fontname="tibi")
    pg.insert_text(pymupdf.Point(45, 188), "I. INTRODUCTION", fontsize=10.5, fontname="tibo")
    pg.insert_textbox(
        pymupdf.Rect(45, 200, 295, 265),
        "Left column line one fake content.\nLeft column line two fake content.\nLeft column line three fake content.",
        fontsize=9.5,
        fontname="tiro",
    )
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 30), False)
    pix.set_rect(pix.irect, (80, 120, 180))
    pg.insert_image(pymupdf.Rect(55, 270, 285, 340), pixmap=pix)
    pg.insert_text(pymupdf.Point(45, 355), "Fig. 1. Sample figure.", fontsize=8.5, fontname="tiro")
    pg.insert_text(pymupdf.Point(315, 188), "II. CONCLUSION", fontsize=10.5, fontname="tibo")
    pg.insert_textbox(
        pymupdf.Rect(315, 200, 567, 265),
        "Right column line one fake content.\nRight column line two fake content.\nRight column line three fake content.",
        fontsize=9.5,
        fontname="tiro",
    )
    pg.insert_text(pymupdf.Point(315, 290), "REFERENCES", fontsize=10.5, fontname="tibo")
    pg.insert_text(pymupdf.Point(315, 310), "[1] A. Test, Fake Ref.", fontsize=8.5, fontname="tiro")
    doc.save(str(path))
    doc.close()
    return path


def _make_weak_or_better_result_pdf(path: Path, *, good: bool) -> Path:
    if good:
        return _make_sample_two_col_pdf(path)
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_textbox(pymupdf.Rect(90, 90, 520, 220), "Single column unformatted draft.", fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


def test_fidelity_report_aspects_suggestions_honest_note_and_keep_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fidelity loop prints 5 aspects, suggestions, honest msg once, and keeps best across 1 refinement round."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    ws = tmp_path / "fid_ws"
    dl = tmp_path / "fid_dl"
    ws.mkdir()
    dl.mkdir()
    add_allowed_root(str(ws))
    add_allowed_root(str(dl))

    ref_pdf = _make_sample_two_col_pdf(ws / "ref.pdf")

    def _ans(p: str) -> str:
        low = p.lower()
        if "title" in low:
            return "Test Person Study"
        if "approve" in low:
            return "y"
        return "clean user text"

    project = asyncio.run(
        collect_paper_content(
            ref_path=ref_pdf,
            console=Console(file=StringIO(), force_terminal=False, no_color=True),
            input_fn=_ans,
        )
    )

    bad_pdf = _make_weak_or_better_result_pdf(dl / "initial.pdf", good=False)
    better_pdf = _make_weak_or_better_result_pdf(dl / "refined.pdf", good=True)
    dummy_docx = dl / "paper.docx"
    dummy_docx.write_bytes(b"INIT_DOCX")

    cfg = load_config()
    buf1 = StringIO()
    con1 = Console(file=buf1, force_terminal=False, no_color=True)

    with LocalTestServer() as srv:
        doc_url = f"{srv.base_url}/docs/document/d/mock-doc-123/edit?hl=en"

        async def _run_improve() -> dict[str, Any]:
            async with BrowserSession(
                profile="test_fid_improve",
                headless=True,
                downloads_dir=str(dl),
                config=cfg,
            ) as sess:
                await sess.goto(doc_url)

                async def _mock_redl(_d: Path) -> tuple[Path, Path]:
                    dummy_docx.write_bytes(b"REFINED_DOCX")
                    return dummy_docx, better_pdf

                return await evaluate_and_refine_paper_docs(
                    project,
                    session=sess,
                    docx_path=dummy_docx,
                    pdf_path=bad_pdf,
                    doc_url=doc_url,
                    dl_dir=dl,
                    click_menu_fn=_click_menu_path,
                    redownload_fn=_mock_redl,
                    console=con1,
                    auto_refine=True,
                )

        res1 = asyncio.run(_run_improve())
        assert res1["refined"] is True
        assert res1["kept"] == "refined"
        assert set(res1["aspect_scores"].keys()) == {"title_block", "columns", "headings", "figures", "margins"}
        assert Path(res1["side_by_side_path"]).is_file()
        assert srv._server is not None
        assert getattr(srv._server, "_mock_docs_new_count", 0) == 0

        rendered_flat = " ".join(buf1.getvalue().split())
        assert rendered_flat.count(HONEST_DOCS_MESSAGE) == 1
        assert "columns gap or width differs" in rendered_flat

    # Verify keep-best restores initial when refinement degrades fidelity score
    buf2 = StringIO()
    con2 = Console(file=buf2, force_terminal=False, no_color=True)
    dummy_docx.write_bytes(b"GOOD_INIT_DOCX")

    with LocalTestServer() as srv2:
        doc_url2 = f"{srv2.base_url}/docs/document/d/mock-doc-123/edit?hl=en"

        r_high = FidelityReport(
            ssim=0.85,
            bbox_iou=0.80,
            combined_score=0.83,
            sample_pages=1,
            result_pages=1,
            aspect_scores={"title_block": 0.9, "columns": 0.65, "headings": 0.9, "figures": 0.9, "margins": 0.9},
            weak_aspects=["columns"],
            side_by_side_path=str(tmp_path / "sbs0.png"),
        )
        r_low = FidelityReport(
            ssim=0.50,
            bbox_iou=0.40,
            combined_score=0.52,
            sample_pages=1,
            result_pages=1,
            aspect_scores={"title_block": 0.5, "columns": 0.5, "headings": 0.5, "figures": 0.5, "margins": 0.5},
            weak_aspects=["columns"],
            side_by_side_path=str(tmp_path / "sbs1.png"),
        )

        async def _run_revert() -> dict[str, Any]:
            async with BrowserSession(
                profile="test_fid_revert",
                headless=True,
                downloads_dir=str(dl),
                config=cfg,
            ) as sess:
                await sess.goto(doc_url2)

                async def _mock_redl(_d: Path) -> tuple[Path, Path]:
                    dummy_docx.write_bytes(b"WORSE_REFINED_DOCX")
                    return dummy_docx, bad_pdf

                with patch("spark_cli.paper.fidelity_loop.score_paper_result", side_effect=[r_high, r_low]):
                    return await evaluate_and_refine_paper_docs(
                        project,
                        session=sess,
                        docx_path=dummy_docx,
                        pdf_path=better_pdf,
                        doc_url=doc_url2,
                        dl_dir=dl,
                        click_menu_fn=_click_menu_path,
                        redownload_fn=_mock_redl,
                        console=con2,
                        auto_refine=True,
                    )

        res2 = asyncio.run(_run_revert())
        assert res2["refined"] is True
        assert res2["kept"] == "initial"
        assert res2["fidelity_score"] == pytest.approx(0.83)
        assert dummy_docx.read_bytes() == b"GOOD_INIT_DOCX"


def test_weak_aspect_suggestions_and_status_and_doctor_guided_paper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Suggestions map weak aspects concretely; /status and `spark doctor` report Guided Paper status."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    tips = build_weak_aspect_suggestions(["columns", "margins"])
    assert any("Format > Columns > More options" in t for t in tips)
    assert any("File > Page setup" in t for t in tips)

    rep = collect_offline_status(load_config())
    by_id = {f.id: f for f in rep.features}
    assert "guided-paper" in by_id
    assert by_id["guided-paper"].state in ("ok", "unverified")

    monkeypatch.setenv("COLUMNS", "140")
    with patch("spark_cli.main.console", Console(width=140, no_color=True)):
        res = cli_runner.invoke(app, ["doctor"])
    assert res.exit_code in (0, 1)
    plain_doc = " ".join(res.output.split())
    assert "Guided Paper Pipeline" in plain_doc
