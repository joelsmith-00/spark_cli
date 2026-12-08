"""Tests for Stage 8E-3: doc-from-reference recipe and `spark paper-from-template`."""

from __future__ import annotations

import asyncio
from io import BytesIO, StringIO
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch
import zipfile

from docx import Document
from docx.shared import Inches, Pt
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home, load_config
from spark_cli.main import app
from spark_cli.office.template_builder import (
    DocFromReferenceRecipe,
    extract_template_structure,
    load_user_content,
    map_content_to_template,
)
from spark_cli.office.word import read_docx
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.runner import run_recipe
from spark_cli.safety.paths import add_allowed_root

cli_runner = CliRunner()


def _make_ref_pdf_bytes(lines: list[str]) -> bytes:
    """Create a multi-line selectable-text PDF for template extraction testing."""
    stream_ops = ["BT /F1 12 Tf"]
    y = 740
    for ln in lines:
        escaped = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_ops.append(f"1 0 0 1 72 {y} Tm ({escaped}) Tj")
        y -= 18
    stream_ops.append("ET")
    stream = "\n".join(stream_ops).encode("latin1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xp = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xp}\n%%EOF\n".encode())
    return bytes(buf)


def _save_as_dotx(doc: Document, path: Path) -> None:
    """Save a python-docx Document as a genuine .dotx template content type."""
    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    with zipfile.ZipFile(buf, "r") as zin, zipfile.ZipFile(str(path), "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(
                    b"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
                    b"application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
                )
            zout.writestr(item, data)


class FakeTemplateProvider(BaseProvider):
    """Fake forced-JSON provider returning deterministic section mappings."""

    def __init__(self, payload: Optional[dict[str, Any]] = None) -> None:
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-template"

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
        temperature: float = 0.0,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        if self._payload is not None:
            return json.dumps(self._payload)
        return json.dumps(
            {
                "title": "Efficient Local Indexing",
                "authors": ["Alice Example"],
                "abstract": "We evaluate SQLite FTS5 indexing on consumer laptops.",
                "keywords": ["SQLite", "FTS5"],
                "sections": [
                    {
                        "heading": "1. Introduction",
                        "paragraphs": [
                            "Local file search reduces cloud dependencies.",
                            "This reference sample sentence must never leak into output.",
                        ],
                    },
                    {
                        "heading": "2. Methodology",
                        "paragraphs": ["We index chunks of 800 characters incrementally."],
                    },
                    {
                        "heading": "3. Results",
                        "paragraphs": [],
                    },
                ],
                "references": [],
            }
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


def _setup_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    ws = tmp_path / "papers"
    ws.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(ws))
    return ws, outside


def test_docx_and_dotx_structure_extraction_and_mapping_no_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DOCX/DOTX templates preserve styles, strip leaked reference sentences, and keep placeholders."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)

    # Create a .dotx reference template with custom styles and sample text
    tpl_dotx = ws / "journal_template.dotx"
    tpl_doc = Document()
    tpl_doc.styles["Normal"].font.name = "Georgia"
    tpl_doc.styles["Normal"].font.size = Pt(11)
    tpl_doc.add_paragraph("{{Paper Title}}", style="Title")
    tpl_doc.add_paragraph("[Author Name]", style="Subtitle")
    tpl_doc.add_heading("1. Introduction", level=1)
    tpl_doc.add_paragraph("This reference sample sentence must never leak into output.")
    tpl_doc.add_heading("2. Methodology", level=1)
    tpl_doc.add_paragraph("[Insert methodology here]")
    tpl_doc.add_heading("3. Results", level=1)
    tpl_doc.add_paragraph("Lorem ipsum sample placeholder text.")
    tpl_doc.add_heading("References", level=1)
    _save_as_dotx(tpl_doc, tpl_dotx)
    orig_bytes = tpl_dotx.read_bytes()

    structure = extract_template_structure(tpl_dotx)
    assert structure.source_kind == "dotx"
    assert structure.is_approximation is False
    assert structure.estimated_font == "Georgia"
    assert len(structure.placeholders) >= 3
    assert [s.heading for s in structure.sections] == [
        "1. Introduction",
        "2. Methodology",
        "3. Results",
        "References",
    ]

    # User content (.docx with a table and equation)
    content_docx = ws / "my_draft.docx"
    cd = Document()
    cd.add_paragraph("Local file search reduces cloud dependencies.")
    cd.add_paragraph("We index chunks of 800 characters incrementally.")
    cd.add_paragraph("$$E = mc^2$$")
    t = cd.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "Metric"
    t.cell(0, 1).text = "Value"
    t.cell(1, 0).text = "Latency"
    t.cell(1, 1).text = "12ms"
    cd.save(str(content_docx))

    bundle = load_user_content(content_docx)
    assert bundle.has_equations is True
    assert len(bundle.tables) == 1

    fake = FakeTemplateProvider()
    mapped = asyncio.run(map_content_to_template(structure, bundle, fake, max_pages=1))

    # Reference sentence stripped, user content preserved, missing section flagged
    intro_paras = mapped["sections"][0]["paragraphs"]
    assert "Local file search reduces cloud dependencies." in intro_paras
    assert "This reference sample sentence must never leak into output." not in intro_paras
    assert mapped["sections"][2]["paragraphs"] == []
    assert "PLACEHOLDER" in mapped["sections"][2]["placeholder"]
    assert any("Missing content" in w for w in mapped["warnings"])
    assert any("No references provided" in w for w in mapped["warnings"])
    assert any("Equations detected" in w for w in mapped["warnings"])

    # Run full recipe with approval
    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    res = asyncio.run(
        run_recipe(
            DocFromReferenceRecipe(),
            {
                "template": str(tpl_dotx),
                "content": str(content_docx),
                "yes": False,
                "_input_fn": lambda _p: "y",
                "_console": con,
            },
            provider=fake,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res.success is True
    assert tpl_dotx.read_bytes() == orig_bytes  # Original template untouched
    out_docx = Path(res.outputs["docx_path"])
    assert out_docx.exists()
    out_text = read_docx(out_docx)["text"]
    assert "Efficient Local Indexing" in out_text
    assert "Local file search reduces cloud dependencies." in out_text
    assert "This reference sample sentence must never leak into output." not in out_text
    assert "[PLACEHOLDER:" in out_text
    assert "Latency | 12ms" in out_text


def test_pdf_reference_structure_and_approximation_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PDF reference extracts layout/headings, warns plainly it is an approximation, and builds .docx."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    ref_pdf = ws / "ieee_ref.pdf"
    ref_pdf.write_bytes(
        _make_ref_pdf_bytes(
            [
                "Sample Reference Paper",
                "1. Introduction",
                "Reference background sentence that should not be copied into user paper.",
                "2. Methodology",
                "Fig. 1. Sample architecture caption.",
                "References",
            ]
        )
    )

    content_md = ws / "notes.md"
    content_md.write_text(
        "Title: My Paper\nWe built a fast local search tool.\n",
        encoding="utf-8",
    )

    struct = extract_template_structure(ref_pdf)
    assert struct.source_kind == "pdf"
    assert struct.is_approximation is True
    assert "approximated" in struct.approximation_notice.lower()
    assert ".docx" in struct.approximation_notice.lower()
    assert struct.caption_style == "Fig. {n}."
    assert struct.page_width_mm > 200

    cfg = load_config()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    fake = FakeTemplateProvider()
    res = asyncio.run(
        run_recipe(
            DocFromReferenceRecipe(),
            {
                "template": str(ref_pdf),
                "content": str(content_md),
                "_input_fn": lambda _p: "y",
                "_console": con,
            },
            provider=fake,
            config=cfg,
            ui=con,
            no_dashboard=True,
        )
    )
    assert res.success is True
    assert res.outputs["is_approximation"] is True
    assert "approximated" in buf.getvalue().lower()
    assert Path(res.outputs["docx_path"]).exists()


def test_approval_cancel_allowlist_and_cli_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Declining approval writes nothing; outside paths denied; `spark paper-from-template` CLI works."""
    ws, outside = _setup_ws(tmp_path, monkeypatch)
    tpl = ws / "ref.docx"
    d = Document()
    d.add_heading("1. Introduction", level=1)
    d.save(str(tpl))

    content_txt = ws / "content.txt"
    content_txt.write_text("Our experiment achieves 99% accuracy locally.", encoding="utf-8")

    # Outside template denied
    out_tpl = outside / "secret.docx"
    d.save(str(out_tpl))
    with pytest.raises(PermissionError):
        extract_template_structure(out_tpl)

    # Decline approval -> cancelled, no file written
    cfg = load_config()
    con = Console(file=StringIO(), force_terminal=False, no_color=True)
    with pytest.raises(ValueError, match="cancelled"):
        asyncio.run(
            DocFromReferenceRecipe().generate(
                {"template": str(tpl), "content": str(content_txt), "_input_fn": lambda _p: "n", "_console": con},
                FakeTemplateProvider(),
            )
        )
    assert not (ws / "content-formatted.docx").exists()

    # CLI alias `spark paper-from-template --template ... --content ... --yes`
    out_target = ws / "final_paper.docx"
    with patch("spark_cli.providers.factory.get_provider", return_value=FakeTemplateProvider()):
        r_cli = cli_runner.invoke(
            app,
            [
                "paper-from-template",
                "--template",
                str(tpl),
                "--content",
                str(content_txt),
                "--out",
                str(out_target),
                "--yes",
                "--no-dashboard",
            ],
        )
    assert r_cli.exit_code == 0, r_cli.output
    assert out_target.exists()
