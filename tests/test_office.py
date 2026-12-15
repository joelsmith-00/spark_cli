"""Tests for Stage 8E-1: local allowlisted Word, Excel, PowerPoint, and PDF tools."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
import openpyxl
from pypdf import PdfReader
import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home
from spark_cli.main import app
from spark_cli.office import (
    add_chart,
    add_formulas,
    append_docx_section,
    build_deck,
    clean_workbook,
    convert_office_file,
    csv_to_xlsx,
    docx_to_pdf,
    extract_notes,
    extract_pages,
    fill_docx_placeholders,
    from_rows,
    merge_docx,
    merge_pdfs,
    pdf_to_text,
    read_docx,
    read_pdf,
    read_pptx,
    read_workbook,
    replace_docx_text,
    rotate_pdf,
    split_pdf,
    summarize_workbook,
    watermark_pdf,
    xlsx_to_csv,
)
from spark_cli.safety.paths import add_allowed_root

cli_runner = CliRunner()


def _make_text_pdf_bytes(text: str) -> bytes:
    """Create a minimal single-page selectable-text PDF."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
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


def _setup_office_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    allowed = tmp_path / "office_docs"
    allowed.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(allowed))
    return allowed, outside


def test_word_tools_non_destructive_and_formatting_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Word replace, fill, append, merge (ordered), read, and PDF conversion keep originals untouched."""
    allowed, _ = _setup_office_workspace(tmp_path, monkeypatch)

    tpl = allowed / "template.docx"
    doc = Document()
    doc.add_heading("Project Letter", level=1)
    p = doc.add_paragraph()
    r1 = p.add_run("Hello ")
    r2 = p.add_run("{{name}}")
    r2.bold = True
    p.add_run(", welcome to OLD_ORG.")
    doc.save(str(tpl))
    orig_bytes = tpl.read_bytes()

    # Dry run creates no output
    dry = replace_docx_text(tpl, "OLD_ORG", "NEW_ORG", dry_run=True)
    assert dry["dry_run"] is True
    assert not Path(dry["output"]).exists()

    # Replace preserves bold run formatting & original untouched
    rep = replace_docx_text(tpl, "OLD_ORG", "Example Org")
    out_rep = Path(rep["output"])
    assert out_rep.exists()
    assert tpl.read_bytes() == orig_bytes
    rep_doc = Document(str(out_rep))
    assert "Example Org" in "\n".join(par.text for par in rep_doc.paragraphs)
    assert rep_doc.paragraphs[1].runs[1].bold is True

    # Fill {{placeholders}}
    filled = fill_docx_placeholders(out_rep, {"name": "Alex"})
    out_filled = Path(filled["output"])
    assert "Hello Alex, welcome to Example Org." in read_docx(out_filled)["text"]

    # Append section
    appended = append_docx_section(
        out_filled,
        "Next Steps",
        paragraphs=["Review attached schedule."],
        bullets=["Confirm attendance"],
    )
    app_text = read_docx(appended["output"])["text"]
    assert "Next Steps" in app_text
    assert "Confirm attendance" in app_text

    # Merge two .docx in exact order
    doc_a = allowed / "first.docx"
    doc_b = allowed / "second.docx"
    d1 = Document()
    d1.add_paragraph("FIRST_DOC_MARKER")
    d1.save(str(doc_a))
    d2 = Document()
    d2.add_paragraph("SECOND_DOC_MARKER")
    d2.save(str(doc_b))

    merged_res = merge_docx([doc_a, doc_b], out=allowed / "merged.docx")
    merged_text = read_docx(merged_res["output"])["text"]
    assert merged_text.index("FIRST_DOC_MARKER") < merged_text.index("SECOND_DOC_MARKER")

    # Convert to PDF
    pdf_res = docx_to_pdf(doc_a)
    pdf_out = Path(pdf_res["output"])
    assert pdf_out.exists()
    assert pdf_out.read_bytes().startswith(b"%PDF")


def test_excel_tools_preserve_formulas_and_clean_format_chart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Excel tools create, format, clean, add charts/formulas, convert csv<->xlsx, and preserve formulas."""
    allowed, _ = _setup_office_workspace(tmp_path, monkeypatch)

    # Create workbook with explicit formula + messy rows (spaces, empty row, duplicate row)
    wb_path = allowed / "budget.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Items"
    ws.append(["Item", "Qty", "Price", "Total"])
    ws.append(["  Widget A  ", 2, 10, "=B2*C2"])
    ws.append([None, None, None, None])
    ws.append(["  Widget A  ", 2, 10, "=B2*C2"])  # duplicate of row 2
    ws.append(["Widget B", 3, 20, "=B5*C5"])
    wb.save(str(wb_path))
    wb.close()
    orig_bytes = wb_path.read_bytes()

    # Clean data: trims spaces, drops empty row & duplicate row, preserves formulas
    clean_res = clean_workbook(wb_path)
    cleaned_path = Path(clean_res["output"])
    assert cleaned_path.exists()
    assert wb_path.read_bytes() == orig_bytes
    assert clean_res["empty_dropped"] == 1
    assert clean_res["dupes_dropped"] == 1

    wb_c = openpyxl.load_workbook(str(cleaned_path), data_only=False)
    ws_c = wb_c["Items"]
    assert ws_c["A2"].value == "Widget A"
    assert ws_c["D2"].value == "=B2*C2"
    assert ws_c.freeze_panes == "A2"
    wb_c.close()

    # Summarize & add SUM/AVERAGE/COUNT formulas while keeping existing =B2*C2 formula
    sum_res = summarize_workbook(cleaned_path)
    sum_path = Path(sum_res["output"])
    assert sum_path.exists()
    wb_s = openpyxl.load_workbook(str(sum_path), data_only=False)
    ws_s = wb_s["Items"]
    assert ws_s["D2"].value == "=B2*C2"
    formula_vals = [
        str(cell.value)
        for row in ws_s.iter_rows()
        for cell in row
        if isinstance(cell.value, str) and cell.value.startswith("=")
    ]
    assert any(v.startswith("=SUM(") for v in formula_vals)
    assert any(v.startswith("=AVERAGE(") for v in formula_vals)
    assert any(v.startswith("=COUNT(") for v in formula_vals)
    wb_s.close()

    # Add chart
    chart_res = add_chart(cleaned_path, title="Sales Chart")
    wb_ch = openpyxl.load_workbook(str(chart_res["output"]), data_only=False)
    assert len(wb_ch["Items"]._charts) == 1
    wb_ch.close()

    # CSV <-> XLSX roundtrip + from_rows
    csv_in = allowed / "scores.csv"
    csv_in.write_text("Name,Score\nAlice,92\nBob,88\n", encoding="utf-8")
    xlsx_conv = csv_to_xlsx(csv_in)
    assert Path(xlsx_conv["output"]).exists()
    info = read_workbook(xlsx_conv["output"])
    assert info["sheets"]["Sheet1"]["rows"][1] == ["Alice", 92]

    csv_back = xlsx_to_csv(xlsx_conv["output"], out=allowed / "scores-roundtrip.csv")
    assert "Alice,92" in Path(csv_back["output"]).read_text(encoding="utf-8")

    rows_out = from_rows([["Col1", "Col2"], ["X", 10]], out=allowed / "from_rows.xlsx")
    assert Path(rows_out["output"]).exists()


def test_pptx_build_read_and_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PowerPoint builder creates themed slides with speaker notes and reads them back."""
    allowed, _ = _setup_office_workspace(tmp_path, monkeypatch)
    outline_path = allowed / "outline.json"
    outline_path.write_text(
        json.dumps(
            {
                "title": "Quarterly Review",
                "subtitle": "Engineering Highlights",
                "slides": [
                    {
                        "title": "Milestones",
                        "bullets": ["Shipped v1.0", "Reduced latency by 30%"],
                        "notes": "Mention latency benchmark details.",
                    },
                    {
                        "title": "Next Quarter",
                        "bullets": ["Automate tests", "Expand docs"],
                        "notes": "Ask for reviewer feedback.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    built = build_deck(outline_path)
    pptx_path = Path(built["output"])
    assert pptx_path.exists()
    assert built["slide_count"] == 3

    read_info = read_pptx(pptx_path)
    assert read_info["slide_count"] == 3
    assert "Milestones" in read_info["slides"][1]["title"]
    notes = extract_notes(pptx_path)
    assert notes[1]["notes"] == "Mention latency benchmark details."
    assert notes[2]["notes"] == "Ask for reviewer feedback."


def test_pdf_tools_merge_order_split_ranges_rotate_watermark_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PDF merge preserves order, split ranges work accurately, extract/rotate/watermark/to-text keep original intact."""
    allowed, _ = _setup_office_workspace(tmp_path, monkeypatch)
    p1 = allowed / "p1.pdf"
    p2 = allowed / "p2.pdf"
    p3 = allowed / "p3.pdf"
    p1.write_bytes(_make_text_pdf_bytes("PAGE_ONE_ALPHA"))
    p2.write_bytes(_make_text_pdf_bytes("PAGE_TWO_BETA"))
    p3.write_bytes(_make_text_pdf_bytes("PAGE_THREE_GAMMA"))
    orig_p1 = p1.read_bytes()

    # Merge in exact order p1 -> p2 -> p3
    merged = merge_pdfs([p1, p2, p3], out=allowed / "combined.pdf")
    combined_path = Path(merged["output"])
    assert merged["total_pages"] == 3
    assert p1.read_bytes() == orig_p1
    combined_info = read_pdf(combined_path)
    assert [pg["text"] for pg in combined_info["pages"]] == [
        "PAGE_ONE_ALPHA",
        "PAGE_TWO_BETA",
        "PAGE_THREE_GAMMA",
    ]

    # Split with ranges '1-2,3'
    split_res = split_pdf(combined_path, ranges="1-2,3")
    assert split_res["parts"] == 2
    part1 = read_pdf(split_res["outputs"][0])
    part2 = read_pdf(split_res["outputs"][1])
    assert part1["page_count"] == 2
    assert "PAGE_ONE_ALPHA" in part1["pages"][0]["text"]
    assert "PAGE_TWO_BETA" in part1["pages"][1]["text"]
    assert part2["page_count"] == 1
    assert "PAGE_THREE_GAMMA" in part2["pages"][0]["text"]

    # Extract page 2 and 3 in reverse order '3,1'
    ext_res = extract_pages(combined_path, pages="3,1")
    ext_info = read_pdf(ext_res["output"])
    assert [pg["text"] for pg in ext_info["pages"]] == ["PAGE_THREE_GAMMA", "PAGE_ONE_ALPHA"]

    # Rotate page 1 by 90 degrees
    rot_res = rotate_pdf(combined_path, degrees=90, pages="1")
    rot_reader = PdfReader(str(rot_res["output"]))
    assert rot_reader.pages[0].get("/Rotate") == 90
    assert rot_reader.pages[1].get("/Rotate") in (None, 0)

    # Watermark
    wm_res = watermark_pdf(p1, text="CONFIDENTIAL")
    wm_info = read_pdf(wm_res["output"])
    assert "CONFIDENTIAL" in wm_info["text"]
    assert "PAGE_ONE_ALPHA" in wm_info["text"]

    # PDF to text
    txt_res = pdf_to_text(combined_path)
    txt_content = Path(txt_res["output"]).read_text(encoding="utf-8")
    assert "PAGE_ONE_ALPHA" in txt_content
    assert "PAGE_THREE_GAMMA" in txt_content


def test_office_allowlist_and_cli_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allowlist denies outside/protected paths and all `spark office` CLI commands work."""
    allowed, outside = _setup_office_workspace(tmp_path, monkeypatch)
    out_csv = outside / "secret.csv"
    out_csv.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        csv_to_xlsx(out_csv)

    res_denied = cli_runner.invoke(app, ["office", "excel", "from-csv", str(out_csv)])
    assert res_denied.exit_code != 0

    # Protected dir denied even if HOME is configured in access.toml
    from spark_cli.safety.paths import AccessPolicy, save_access_policy

    save_access_policy(AccessPolicy(allowed_roots=[str(tmp_path)]))
    ssh_file = tmp_path / ".ssh" / "key.txt"
    ssh_file.parent.mkdir(exist_ok=True)
    ssh_file.write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        convert_office_file(ssh_file, "docx")

    # Happy path CLI suite
    docx_a = allowed / "a.docx"
    docx_b = allowed / "b.docx"
    for p, txt in ((docx_a, "Hello {{who}} ALPHA"), (docx_b, "BETA")):
        d = Document()
        d.add_paragraph(txt)
        d.save(str(p))

    data_json = allowed / "data.json"
    data_json.write_text('{"who": "Spark"}', encoding="utf-8")

    assert cli_runner.invoke(app, ["office", "word", "replace", str(docx_a), "--find", "ALPHA", "--replace", "OMEGA"]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "word", "fill", str(docx_a), "--data", str(data_json)]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "word", "merge", str(docx_a), str(docx_b), "--out", str(allowed / "cli_merged.docx")]).exit_code == 0

    csv_ok = allowed / "items.csv"
    csv_ok.write_text("Item,Price\nPen,10\nBook,50\n", encoding="utf-8")
    assert cli_runner.invoke(app, ["office", "excel", "from-csv", str(csv_ok)]).exit_code == 0
    xlsx_ok = allowed / "items.xlsx"
    assert xlsx_ok.exists()
    assert cli_runner.invoke(app, ["office", "excel", "summarize", str(xlsx_ok)]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "excel", "clean", str(xlsx_ok)]).exit_code == 0

    outline = allowed / "deck.json"
    outline.write_text('{"title":"CLI Deck","slides":[{"title":"S1","bullets":["B1"]}]}', encoding="utf-8")
    assert cli_runner.invoke(app, ["office", "pptx", "build", str(outline)]).exit_code == 0
    assert (allowed / "deck.pptx").exists()

    pdf_a = allowed / "cli_a.pdf"
    pdf_b = allowed / "cli_b.pdf"
    pdf_a.write_bytes(_make_text_pdf_bytes("CLI_A"))
    pdf_b.write_bytes(_make_text_pdf_bytes("CLI_B"))
    assert cli_runner.invoke(app, ["office", "pdf", "merge", str(pdf_a), str(pdf_b), "--out", str(allowed / "cli_merged.pdf")]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "pdf", "split", str(allowed / "cli_merged.pdf"), "--ranges", "1,2"]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "pdf", "extract", str(allowed / "cli_merged.pdf"), "--pages", "2"]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "pdf", "rotate", str(pdf_a), "--degrees", "90"]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "pdf", "watermark", str(pdf_a), "--text", "DRAFT"]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "pdf", "to-text", str(pdf_a)]).exit_code == 0
    assert cli_runner.invoke(app, ["office", "convert", str(docx_a), "--to", "pdf"]).exit_code == 0
