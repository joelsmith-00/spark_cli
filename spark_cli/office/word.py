"""Local Word (.docx) read, formatting-preserving replace, template fill, append, merge, and PDF export."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Sequence

from docx import Document

from spark_cli.office.common import (
    convert_with_libreoffice,
    resolve_office_input,
    resolve_office_output,
)
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path


def _iter_doc_paragraphs(doc: Document) -> list[Any]:
    """Collect all paragraphs across body, tables, headers, and footers."""
    paras: list[Any] = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paras.extend(cell.paragraphs)
    for section in doc.sections:
        for hdr_ftr in (section.header, section.footer):
            if hdr_ftr is not None:
                paras.extend(hdr_ftr.paragraphs)
                for table in hdr_ftr.tables:
                    for row in table.rows:
                        for cell in row.cells:
                            paras.extend(cell.paragraphs)
    return paras


def _replace_in_paragraph_runs(para: Any, find_text: str, replace_text: str) -> int:
    """Replace all occurrences of ``find_text`` in ``para`` while preserving run formatting."""
    if not find_text:
        return 0
    count = 0
    # Pass 1: direct single-run replacements (preserves exact per-run styles)
    for run in para.runs:
        if find_text in run.text:
            occ = run.text.count(find_text)
            run.text = run.text.replace(find_text, replace_text)
            count += occ

    # Pass 2: handle matches split across multiple runs while preserving first run's style
    while find_text in para.text:
        runs = list(para.runs)
        if not runs:
            break
        full = "".join(r.text for r in runs)
        idx = full.find(find_text)
        if idx == -1:
            break
        end_idx = idx + len(find_text)
        pos = 0
        placed = False
        for r in runs:
            r_len = len(r.text)
            r_start = pos
            r_end = pos + r_len
            pos = r_end
            if r_end <= idx or r_start >= end_idx:
                continue
            local_start = max(0, idx - r_start)
            local_end = min(r_len, end_idx - r_start)
            prefix = r.text[:local_start]
            suffix = r.text[local_end:]
            if not placed:
                r.text = prefix + replace_text + suffix
                placed = True
            else:
                r.text = prefix + suffix
        count += 1
        if not placed:
            break
    return count


def read_docx(path: str | Path) -> dict[str, Any]:
    """Read paragraphs, headings, tables, and combined text from a .docx file."""
    safe_in = resolve_office_input(path, action="word_read")
    doc = Document(str(safe_in))
    paragraphs: list[dict[str, str]] = []
    headings: list[str] = []
    text_lines: list[str] = []

    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if not txt:
            continue
        style_name = str(getattr(p.style, "name", "") or "")
        paragraphs.append({"style": style_name, "text": txt})
        text_lines.append(txt)
        if style_name.lower().startswith("heading"):
            headings.append(txt)

    tables_data: list[list[list[str]]] = []
    for table in doc.tables:
        t_rows: list[list[str]] = []
        for row in table.rows:
            cells = [(c.text or "").strip() for c in row.cells]
            t_rows.append(cells)
            non_empty = [c for c in cells if c]
            if non_empty:
                text_lines.append(" | ".join(non_empty))
        tables_data.append(t_rows)

    log_audit_event("office", f"word_read({safe_in})", "SAFE", "allowed", f"paragraphs={len(paragraphs)}")
    return {
        "path": str(safe_in),
        "paragraph_count": len(paragraphs),
        "headings": headings,
        "paragraphs": paragraphs,
        "tables": tables_data,
        "text": "\n".join(text_lines),
    }


def replace_docx_text(
    path: str | Path,
    find_text: str,
    replace_text: str,
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Find and replace text in a .docx copy while keeping run formatting where possible."""
    safe_in = resolve_office_input(path, action="word_replace")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-edited",
        overwrite=overwrite,
        action="word_replace",
    )
    doc = Document(str(safe_in))
    total_replacements = 0
    for para in _iter_doc_paragraphs(doc):
        total_replacements += _replace_in_paragraph_runs(para, find_text, replace_text)

    if dry_run:
        return {
            "dry_run": True,
            "action": "word_replace",
            "input": str(safe_in),
            "output": str(out_path),
            "find": find_text,
            "replace": replace_text,
            "replacements": total_replacements,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    log_audit_event(
        "office",
        f"word_replace({safe_in} -> {out_path})",
        "CAUTION",
        "allowed",
        f"replacements={total_replacements}",
    )
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "replacements": total_replacements,
    }


def fill_docx_placeholders(
    path: str | Path,
    data: dict[str, Any],
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Replace ``{{placeholder}}`` tokens in a .docx template into a NEW file."""
    safe_in = resolve_office_input(path, action="word_fill")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-filled",
        overwrite=overwrite,
        action="word_fill",
    )
    doc = Document(str(safe_in))
    filled_keys: dict[str, int] = {}
    paras = _iter_doc_paragraphs(doc)

    for key, raw_val in data.items():
        val_str = "" if raw_val is None else str(raw_val)
        key_str = str(key).strip()
        hits = 0
        for token in (f"{{{{{key_str}}}}}", f"{{{{ {key_str} }}}}"):
            for para in paras:
                hits += _replace_in_paragraph_runs(para, token, val_str)
        if hits:
            filled_keys[key_str] = hits

    if dry_run:
        return {
            "dry_run": True,
            "action": "word_fill",
            "input": str(safe_in),
            "output": str(out_path),
            "filled_keys": filled_keys,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    log_audit_event(
        "office",
        f"word_fill({safe_in} -> {out_path})",
        "CAUTION",
        "allowed",
        f"keys={len(filled_keys)}",
    )
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "filled_keys": filled_keys,
    }


def append_docx_section(
    path: str | Path,
    heading: str,
    paragraphs: Sequence[str] = (),
    bullets: Sequence[str] = (),
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Append a heading, paragraphs, and bullets to a .docx into a NEW copy."""
    safe_in = resolve_office_input(path, action="word_append")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-edited",
        overwrite=overwrite,
        action="word_append",
    )
    if dry_run:
        return {
            "dry_run": True,
            "action": "word_append",
            "input": str(safe_in),
            "output": str(out_path),
            "heading": heading,
            "paragraphs_to_add": len(paragraphs),
            "bullets_to_add": len(bullets),
        }

    doc = Document(str(safe_in))
    if heading.strip():
        doc.add_heading(heading.strip(), level=2)
    for p in paragraphs:
        if str(p).strip():
            doc.add_paragraph(str(p).strip())
    for b in bullets:
        if str(b).strip():
            try:
                doc.add_paragraph(str(b).strip(), style="List Bullet")
            except Exception:
                doc.add_paragraph(f"• {str(b).strip()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    log_audit_event("office", f"word_append({safe_in} -> {out_path})", "CAUTION", "allowed", heading[:60])
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "heading": heading,
    }


def merge_docx(
    paths: Sequence[str | Path],
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Merge multiple .docx files in exact order into a NEW .docx file."""
    if len(paths) < 2:
        raise ValueError("Provide at least 2 .docx files to merge.")
    safe_inputs = [resolve_office_input(p, action="word_merge") for p in paths]
    out_path = resolve_office_output(
        safe_inputs[0],
        out,
        default_suffix="-merged",
        overwrite=overwrite,
        action="word_merge",
    )
    if dry_run:
        return {
            "dry_run": True,
            "action": "word_merge",
            "inputs": [str(p) for p in safe_inputs],
            "output": str(out_path),
        }

    merged = Document(str(safe_inputs[0]))
    for extra_path in safe_inputs[1:]:
        merged.add_page_break()
        sub = Document(str(extra_path))
        for elem in sub.element.body:
            # Skip section properties so master document layout remains valid
            if elem.tag.endswith("sectPr"):
                continue
            merged.element.body.append(deepcopy(elem))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(out_path))
    log_audit_event(
        "office",
        f"word_merge({len(safe_inputs)} files -> {out_path})",
        "CAUTION",
        "allowed",
        f"inputs={len(safe_inputs)}",
    )
    return {
        "dry_run": False,
        "inputs": [str(p) for p in safe_inputs],
        "output": str(out_path),
    }


def docx_to_pdf(
    path: str | Path,
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a .docx file to PDF using LibreOffice headless (or reportlab fallback)."""
    safe_in = resolve_office_input(path, action="word_to_pdf")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="",
        new_ext=".pdf",
        overwrite=overwrite,
        action="word_to_pdf",
    )
    if dry_run:
        return {
            "dry_run": True,
            "action": "word_to_pdf",
            "input": str(safe_in),
            "output": str(out_path),
        }

    try:
        convert_with_libreoffice(safe_in, "pdf", out_path)
        method = "libreoffice"
    except FileNotFoundError:
        from spark_cli.docs.local_builder import convert_docx_to_pdf

        pdf_p, note = convert_docx_to_pdf(safe_in, out_path.parent)
        if pdf_p is None:
            raise RuntimeError(note)
        if pdf_p.resolve() != out_path.resolve():
            pdf_p.replace(out_path)
        method = "reportlab"

    check_path(out_path, mode="read")
    log_audit_event("office", f"word_to_pdf({safe_in} -> {out_path})", "CAUTION", "allowed", method)
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "method": method,
    }
