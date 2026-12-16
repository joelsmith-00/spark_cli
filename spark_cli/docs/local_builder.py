"""Local A4 .docx and PDF document builder fallback for Spark CLI."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Mm, Pt
from rich.console import Console

from spark_cli.config import ensure_spark_home, get_outputs_dir, get_spark_home
from spark_cli.docs.letters.generator import LetterSpec, render_letter_text
from spark_cli.docs.letters.google_docs import (
    resolve_letters_download_dir,
    sanitize_doc_filename,
)
from spark_cli.docs.letters.templates import get_letter_template
from spark_cli.safety.paths import check_path
from spark_cli.ui.theme import CYAN, YELLOW, create_console


def _setup_a4_document() -> Document:
    """Configure an A4 python-docx Document with 1-inch margins, 11.5pt font, single spacing."""
    doc = Document()
    for section in doc.sections:
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11.5)
    pf = normal.paragraph_format
    pf.line_spacing = 1.0
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)
    return doc


def _add_clean_para(
    doc: Document,
    text: str,
    *,
    bold: bool = False,
    font_size: Optional[float] = None,
    space_after: float = 6.0,
    center: bool = False,
) -> Any:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Arial"
    if font_size is not None:
        run.font.size = Pt(font_size)
    else:
        run.font.size = Pt(11.5)
    return p


def build_local_docx_from_letter(spec: LetterSpec, out_path: Path) -> Path:
    """Write a formal ``LetterSpec`` to an A4 .docx file with 1-inch margins and single spacing."""
    safe_out = check_path(out_path, mode="write")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    doc = _setup_a4_document()
    if spec.sender_city:
        _add_clean_para(doc, spec.sender_city, space_after=0)
    _add_clean_para(doc, spec.date, space_after=10)

    _add_clean_para(doc, "To,", space_after=2)
    if spec.recipient_name:
        _add_clean_para(doc, spec.recipient_name, space_after=2)
    _add_clean_para(doc, spec.recipient_title, space_after=2)
    if spec.recipient_org:
        _add_clean_para(doc, spec.recipient_org, space_after=8)
    else:
        _add_clean_para(doc, "", space_after=6)

    _add_clean_para(doc, spec.salutation, space_after=8)
    _add_clean_para(doc, f"Subject: {spec.subject}", bold=True, space_after=8)

    for para in spec.paragraphs:
        _add_clean_para(doc, para, space_after=8)

    _add_clean_para(doc, spec.closing, space_after=14)
    sig_lines = spec.signature.splitlines()
    for idx, sl in enumerate(sig_lines):
        _add_clean_para(doc, sl, bold=(idx == 0), space_after=2)

    doc.save(str(safe_out))
    return safe_out


def build_local_docx_from_structured_doc(
    title: str,
    sections: list[dict[str, Any]],
    out_path: Path,
    *,
    subtitle: str = "",
    center_title: bool = False,
) -> Path:
    """Write structured document sections ({heading, paragraphs, bullets}) to A4 .docx."""
    safe_out = check_path(out_path, mode="write")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    doc = _setup_a4_document()
    _add_clean_para(doc, title, bold=True, font_size=14, space_after=6, center=center_title)
    if subtitle:
        _add_clean_para(doc, subtitle, space_after=10, center=center_title)

    for sec in sections:
        heading = str(sec.get("heading") or "").strip()
        if heading:
            _add_clean_para(doc, heading, bold=True, font_size=12, space_after=4)
        for ptxt in sec.get("paragraphs", []):
            if str(ptxt).strip():
                _add_clean_para(doc, str(ptxt).strip(), space_after=6)
        for btxt in sec.get("bullets", []):
            if str(btxt).strip():
                _add_clean_para(doc, f"• {str(btxt).strip()}", space_after=3)

    doc.save(str(safe_out))
    return safe_out


def convert_docx_to_pdf(
    docx_path: Path,
    out_dir: Optional[Path] = None,
) -> tuple[Optional[Path], str]:
    """Convert ``docx_path`` to PDF via LibreOffice headless (or reportlab/weasyprint if present)."""
    target_dir = check_path(out_dir or docx_path.parent, mode="write")
    target_dir.mkdir(parents=True, exist_ok=True)
    expected_pdf = target_dir / f"{docx_path.stem}.pdf"

    lo_exe = shutil.which("libreoffice") or shutil.which("soffice")
    if lo_exe:
        try:
            proc = subprocess.run(
                [
                    lo_exe,
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(target_dir),
                    str(docx_path),
                ],
                shell=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0 and expected_pdf.exists():
                return expected_pdf, "Converted to PDF via LibreOffice headless."
        except Exception:
            pass

    # Optional Python library fallbacks
    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore

        doc = Document(str(docx_path))
        c = canvas.Canvas(str(expected_pdf), pagesize=A4)
        y = 770
        for p in doc.paragraphs:
            txt = p.text.strip()
            if not txt:
                y -= 10
                continue
            c.drawString(56, y, txt[:95])
            y -= 16
            if y < 60:
                c.showPage()
                y = 770
        c.save()
        if expected_pdf.exists():
            return expected_pdf, "Converted to PDF via reportlab."
    except Exception:
        pass

    return None, "LibreOffice / reportlab not available for PDF; saved .docx only."


def save_output_mirror(file_path: Path, *, category: str = "letters") -> Path:
    """Copy a generated letter/document into workspace outputs/<category>/ (or ~/.spark/outputs/<category>/)."""
    ensure_spark_home()
    from spark_cli.workspace.manager import get_feature_outputs_dir

    dest_dir = get_feature_outputs_dir(category)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / file_path.name
    shutil.copy2(file_path, dest)
    return dest


def build_letter_locally(
    spec: LetterSpec,
    *,
    fmt: str = "both",
    download_dir: Optional[str | Path] = None,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Build a LetterSpec locally as A4 .docx and/or PDF without opening any browser."""
    out_console = console or create_console()
    dl_dir = resolve_letters_download_dir(
        download_dir,
        yes=yes,
        console=out_console,
        input_fn=input_fn,
    )
    template = get_letter_template(spec.letter_type)
    doc_title = f"{template.label} - {spec.date}"
    docx_name = sanitize_doc_filename(doc_title, "docx")
    docx_path = build_local_docx_from_letter(spec, dl_dir / docx_name)

    files_out: list[str] = []
    pdf_path: Optional[Path] = None
    note = ""

    fmt_clean = fmt.strip().lower()
    if fmt_clean in ("pdf", "both"):
        pdf_path, note = convert_docx_to_pdf(docx_path, dl_dir)
        if pdf_path is not None:
            files_out.append(str(pdf_path))
            save_output_mirror(pdf_path, category="letters")

    if fmt_clean in ("docx", "both") or pdf_path is None:
        files_out.insert(0, str(docx_path))
        save_output_mirror(docx_path, category="letters")
    else:
        # pdf-only requested and succeeded -> still keep outputs mirror clean without cluttering
        try:
            docx_path.unlink(missing_ok=True)
        except Exception:
            pass

    return {
        "title": doc_title,
        "docx_path": str(docx_path) if str(docx_path) in files_out else None,
        "pdf_path": str(pdf_path) if pdf_path else None,
        "files": files_out,
        "note": note,
        "text_preview": render_letter_text(spec),
    }


def _failure_state_path() -> Path:
    ensure_spark_home()
    return get_spark_home() / "docs_failures.json"


def record_docs_failure() -> int:
    """Increment consecutive Google Docs failure count and return new count."""
    p = _failure_state_path()
    count = 0
    try:
        if p.exists():
            count = int(json.loads(p.read_text(encoding="utf-8")).get("consecutive", 0))
    except Exception:
        count = 0
    count += 1
    try:
        p.write_text(json.dumps({"consecutive": count}), encoding="utf-8")
    except Exception:
        pass
    return count


def reset_docs_failures() -> None:
    """Reset consecutive Google Docs failure count after a successful Docs run."""
    p = _failure_state_path()
    try:
        if p.exists():
            p.unlink()
    except Exception:
        pass


def should_suggest_local_fallback() -> bool:
    """Return True when Docs steps have failed at least twice consecutively."""
    p = _failure_state_path()
    try:
        if p.exists():
            return int(json.loads(p.read_text(encoding="utf-8")).get("consecutive", 0)) >= 2
    except Exception:
        pass
    return False
