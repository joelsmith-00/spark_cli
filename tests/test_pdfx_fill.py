"""Tests for Stage 15A: PDF analysis, AcroForm fill/verify, flat form fill, OCR stop, and routing."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz  # type: ignore
import pytest
from PIL import Image, ImageDraw
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.files.router import classify_local_route
from spark_cli.main import app
from spark_cli.pdfx.analyze import ScannedPdfError, analyze_pdf
from spark_cli.pdfx.fill import run_pdf_fill_workflow
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.paths import add_allowed_root
from spark_cli.ui.session import get_registered_slash_commands

cli_runner = CliRunner()


class FakePdfMapperProvider(BaseProvider):
    """Deterministic FAKE provider for slot matching and free-text extraction tests."""

    def __init__(self, json_replies: Optional[list[str]] = None) -> None:
        self._replies = list(json_replies or [])
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-pdf-mapper"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(self, messages, json_schema=None) -> str:
        self.calls.append({"messages": messages, "schema": json_schema})
        return self._replies.pop(0) if self._replies else "{}"

    def chat_json(self, messages, schema, temperature: float = 0.1) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        if self._replies:
            return self._replies.pop(0)
        return json.dumps({"mappings": []})

    def embed(self, text: str) -> list[float]:
        return [0.1] * 8


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_acroform_pdf(path: Path) -> Path:
    """Create a synthetic AcroForm PDF with 6 fields (5 text, 1 checkbox)."""
    doc = fitz.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(fitz.Point(54, 60), "Example Company - Candidate Form", fontsize=16, fontname="hebo")

    fields_spec = [
        ("full_name", "Full Name:", 110, fitz.PDF_WIDGET_TYPE_TEXT, ""),
        ("email", "Email Address:", 150, fitz.PDF_WIDGET_TYPE_TEXT, ""),
        ("phone", "Phone:", 190, fitz.PDF_WIDGET_TYPE_TEXT, ""),
        ("company_name", "Organization:", 230, fitz.PDF_WIDGET_TYPE_TEXT, ""),
        ("dept_code", "Division:", 270, fitz.PDF_WIDGET_TYPE_TEXT, ""),
        ("agree_terms", "Agree to Terms:", 315, fitz.PDF_WIDGET_TYPE_CHECKBOX, "No"),
    ]
    for name, label, y, wtype, init_v in fields_spec:
        pg.insert_text(fitz.Point(54, y), label, fontsize=11, fontname="helv")
        w = fitz.Widget()
        w.field_name = name
        w.field_label = label.rstrip(":")
        w.field_type = wtype
        if wtype == fitz.PDF_WIDGET_TYPE_CHECKBOX:
            w.rect = fitz.Rect(200, y - 12, 216, y + 4)
            w.field_value = False
        else:
            w.rect = fitz.Rect(200, y - 13, 460, y + 6)
            w.field_value = init_v
        w.border_color = (0.2, 0.2, 0.2)
        w.fill_color = (0.97, 0.97, 0.97)
        pg.add_widget(w)

    doc.save(str(path))
    doc.close()
    return path


def _make_flat_form_pdf(path: Path) -> Path:
    """Create a synthetic flat form with blank lines, dotted lines, empty rect, and checkboxes."""
    doc = fitz.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(fitz.Point(54, 60), "Example Company - Registration", fontsize=15, fontname="hebo")

    # 1. Label + drawn underline
    pg.insert_text(fitz.Point(54, 115), "Full Name:", fontsize=11, fontname="helv")
    pg.draw_line(fitz.Point(150, 118), fitz.Point(420, 118), color=(0, 0, 0), width=1.0)

    # 2. Inline dotted leader
    pg.insert_text(fitz.Point(54, 155), "Email Address: ........................................", fontsize=11, fontname="helv")

    # 3. Label + tight empty rect to trigger auto-fit shrinkage + collision guard test
    pg.insert_text(fitz.Point(54, 195), "Department:", fontsize=11, fontname="helv")
    pg.draw_rect(fitz.Rect(150, 182, 270, 200), color=(0, 0, 0), width=0.8)

    # 4. Separate nearby label + very tiny box for overflow warning check
    pg.insert_text(fitz.Point(54, 240), "Badge Code:", fontsize=11, fontname="helv")
    pg.draw_rect(fitz.Rect(150, 228, 178, 244), color=(0, 0, 0), width=0.8)

    # 5. Drawn square checkbox
    pg.draw_rect(fitz.Rect(54, 276, 68, 290), color=(0, 0, 0), width=1.0)
    pg.insert_text(fitz.Point(76, 287), "Accept Policy", fontsize=11, fontname="helv")

    # 6. Pre-existing non-blank text near bottom to ensure nothing overlaps it
    pg.insert_text(fitz.Point(54, 340), "Office Use Only - Do Not Cover", fontsize=10, fontname="helv")

    doc.save(str(path))
    doc.close()
    return path


def _make_scanned_image_pdf(path: Path) -> Path:
    """Create an image-only PDF simulating a scanned document with 0 extractable text."""
    im = Image.new("RGB", (400, 500), "white")
    draw = ImageDraw.Draw(im)
    draw.text((40, 40), "SCANNED IMAGE FORM", fill="black")
    buf = io.BytesIO()
    im.save(buf, format="PNG")

    doc = fitz.open()
    pg = doc.new_page(width=400, height=500)
    pg.insert_image(fitz.Rect(0, 0, 400, 500), stream=buf.getvalue())
    doc.save(str(path))
    doc.close()
    return path


def test_acroform_analyze_map_fill_readback_and_flatten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AcroForm 6 fields: classify, map (det + LLM), fill, read-back verify, flatten, original untouched."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "docs"
    work.mkdir()
    add_allowed_root(str(work))

    ref = _make_acroform_pdf(work / "sample_acro.pdf")
    orig_hash = _sha256(ref)

    an = analyze_pdf(ref)
    assert an.classification == "acroform"
    assert len(an.fields) == 6
    assert any(f.field_type == "checkbox" and f.name == "agree_terms" for f in an.fields)

    content_file = work / "applicant.txt"
    content_file.write_text(
        "\n".join(
            [
                "Full Name: Test Person",
                "Email: test.person@example.com",
                "Phone: 555-0100",
                "Organization: Example Company",
                "Unit: Engineering",
                "Agree to Terms: yes",
            ]
        ),
        encoding="utf-8",
    )

    # LLM maps unmatched "Division" (dept_code) -> slot 4 ("Unit: Engineering")
    prov = FakePdfMapperProvider(
        json_replies=[
            json.dumps({"mappings": [{"target_id": "acro_4:dept_code", "slot_index": 4}]})
        ]
    )

    out_pdf = work / "filled_acro.pdf"
    res = asyncio.run(
        run_pdf_fill_workflow(
            ref=ref,
            content=content_file,
            out=out_pdf,
            yes=True,
            preview=True,
            provider=prov,
            console=Console(file=io.StringIO(), no_color=True),
        )
    )
    assert res.mode == "acroform"
    assert res.filled_count == 6
    assert res.empty_count == 0
    assert res.read_back_verified is True
    assert len(res.read_back) == 6
    assert all(rb.matched for rb in res.read_back)
    assert len(res.preview_images) == 1
    assert Path(res.preview_images[0]).exists()
    assert _sha256(ref) == orig_hash

    # Flatten mode test: verify no interactive widgets remain and text is baked into page
    flat_out = work / "filled_flat_baked.pdf"
    prov2 = FakePdfMapperProvider(
        json_replies=[
            json.dumps({"mappings": [{"target_id": "acro_4:dept_code", "slot_index": 4}]})
        ]
    )
    res_flat = asyncio.run(
        run_pdf_fill_workflow(
            ref=ref,
            content=content_file,
            out=flat_out,
            flatten=True,
            yes=True,
            provider=prov2,
            console=Console(file=io.StringIO(), no_color=True),
        )
    )
    assert res_flat.read_back_verified is True
    baked_doc = fitz.open(str(flat_out))
    try:
        assert len(list(baked_doc[0].widgets() or [])) == 0
        txt_flat = baked_doc[0].get_text("text")
        assert "Test Person" in txt_flat
        assert "Example Company" in txt_flat
        assert "Engineering" in txt_flat
    finally:
        baked_doc.close()


def test_flat_form_auto_fit_checkbox_no_overlap_and_unfitted_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flat form fills blank lines, dotted lines, checkboxes, shrinks font cleanly, and avoids overlaps."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "flat"
    work.mkdir()
    add_allowed_root(str(work))

    ref = _make_flat_form_pdf(work / "sample_flat.pdf")
    an = analyze_pdf(ref)
    assert an.classification == "flat_form"
    assert len(an.regions) >= 3
    assert len(an.checkboxes) >= 1

    content_file = work / "data.md"
    content_file.write_text(
        "\n".join(
            [
                "| Field | Value |",
                "| --- | --- |",
                "| Full Name | Test Person |",
                "| Email Address | test.person@example.com |",
                "| Department | Applied Computational Research Division |",
                "| Badge Code | SUPER-LONG-CODE-THAT-CANNOT-FIT-28PT |",
                "| Accept Policy | yes |",
            ]
        ),
        encoding="utf-8",
    )

    out_pdf = work / "data-filled.pdf"
    res = asyncio.run(
        run_pdf_fill_workflow(
            ref=ref,
            content=content_file,
            out=out_pdf,
            yes=True,
            console=Console(file=io.StringIO(), no_color=True),
        )
    )
    assert res.mode == "flat_form"
    assert res.filled_count >= 4
    assert any("Badge Code" in s for s in res.unfitted_slots)

    # Confirm text was placed AND "Office Use Only - Do Not Cover" remains intact
    d = fitz.open(str(out_pdf))
    try:
        pg = d[0]
        full_txt = pg.get_text("text")
        assert "Test Person" in full_txt
        assert "test.person@example.com" in full_txt
        assert "Applied Computational Research Division" in full_txt
        assert "Office Use Only - Do Not Cover" in full_txt
        # Verify "Department:" label bbox never overlaps placed "Applied Computational Research Division" bbox
        spans = [
            (sp["bbox"], sp["text"])
            for b in pg.get_text("dict").get("blocks", [])
            for ln in b.get("lines", [])
            for sp in ln.get("spans", [])
        ]
        dept_lbl = [bx for bx, t in spans if "Department:" in t][0]
        dept_val = [bx for bx, t in spans if "Applied Computational" in t][0]
        assert dept_val[0] >= dept_lbl[2]
    finally:
        d.close()


def test_scanned_pdf_reports_tesseract_message_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Image-only scanned PDF classifies as 'scanned' and stops with clear tesseract message when missing."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "scan"
    work.mkdir()
    add_allowed_root(str(work))

    scan_pdf = _make_scanned_image_pdf(work / "scanned.pdf")
    monkeypatch.setattr("spark_cli.pdfx.analyze.shutil.which", lambda cmd: None)

    an = analyze_pdf(scan_pdf)
    assert an.classification == "scanned"
    assert any("scanned PDF: install tesseract for OCR" in n for n in an.notes)

    with pytest.raises(ScannedPdfError, match="scanned PDF: install tesseract for OCR"):
        asyncio.run(
            run_pdf_fill_workflow(
                ref=scan_pdf,
                text="Full Name: Test Person",
                yes=True,
                console=Console(file=io.StringIO(), no_color=True),
            )
        )


def test_missing_slots_prompt_even_with_yes_and_allowlist_overwrite_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing slots always prompt (never invented); allowlist and overwrite guards enforce safety."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "guards"
    work.mkdir()
    add_allowed_root(str(work))

    ref = _make_acroform_pdf(work / "sample.pdf")
    # Provide only 2 of 6 fields -> 4 missing slots!
    prompts_asked: list[str] = []

    def _fake_input(prompt: str) -> str:
        prompts_asked.append(prompt)
        if "Organization" in prompt:
            return "Example Company"
        if "write filled pdf" in prompt.lower():
            return "y"
        return ""

    res = asyncio.run(
        run_pdf_fill_workflow(
            ref=ref,
            text="Full Name: Test Person\nEmail: test@example.com",
            yes=True,
            input_fn=_fake_input,
            console=Console(file=io.StringIO(), no_color=True),
        )
    )
    assert any("Organization" in p for p in prompts_asked)
    assert any("Write filled PDF" in p for p in prompts_asked)
    assert Path(res.output_path).parent == work
    assert res.filled_count == 3  # Full Name + Email + user-supplied Organization
    assert res.empty_count == 3

    # Overwrite of original ref refused
    with pytest.raises(PermissionError, match="Refusing to overwrite original"):
        asyncio.run(
            run_pdf_fill_workflow(
                ref=ref,
                text="Full Name: Test Person",
                out=ref,
                yes=True,
                input_fn=lambda _: "OVERWRITE",
                console=Console(file=io.StringIO(), no_color=True),
            )
        )

    # Outside allowlist blocked
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(ref.read_bytes())
    with pytest.raises(PermissionError, match="Access denied"):
        analyze_pdf(outside)


def test_cli_slash_commands_and_nl_routing_with_typos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI commands, /fill-pdf /pdf-analyze registry, and fuzzy NL routing work."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    work = tmp_path / "cli"
    work.mkdir()
    add_allowed_root(str(work))

    ref = _make_acroform_pdf(work / "sample_cli.pdf")
    r_an = cli_runner.invoke(app, ["pdf-analyze", str(ref)])
    assert r_an.exit_code == 0
    assert "acroform" in r_an.stdout.lower()

    txt_in = work / "cli_vals.txt"
    txt_in.write_text(
        "Full Name: Test Person\nEmail: test@example.com\nPhone: 555-0100\nOrganization: Example Company\nDivision: R&D\nAgree to Terms: yes\n",
        encoding="utf-8",
    )
    r_fill = cli_runner.invoke(app, ["fill-pdf", "--ref", str(ref), "--content", str(txt_in), "--yes"])
    assert r_fill.exit_code == 0
    assert (work / "cli_vals-filled.pdf").exists()

    cmds = get_registered_slash_commands()
    assert "/fill-pdf" in cmds
    assert "/pdf-analyze" in cmds

    # Natural language routing with @path and minor typos
    r1 = classify_local_route(f"fill this content in the format of @{ref} with Full Name: Test Person")
    assert r1 is not None
    assert r1["route"] == "pdf_fill"
    assert r1["ref"] == str(ref)

    r2 = classify_local_route(f"use the smpl pdf at {ref} and put my contnt in it")
    assert r2 is not None
    assert r2["route"] == "pdf_fill"
    assert r2["ref"] == str(ref)

    r3 = classify_local_route(f"anlyze {ref}")
    assert r3 is not None
    assert r3["route"] == "pdf_analyze"
    assert r3["path"] == str(ref)
