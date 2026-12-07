"""Local PDF read, merge, split, page extraction, rotation, text watermark, and text export."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional, Sequence

from pypdf import PdfReader, PdfWriter

from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path


def parse_page_selection(spec: str, total_pages: int) -> list[int]:
    """Parse 1-based page selection like '1,3-5' into ordered 0-based page indices."""
    if total_pages <= 0:
        return []
    indices: list[int] = []
    for token in (spec or "").split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start_p = int(start_s.strip())
            end_p = int(end_s.strip())
            if start_p < 1 or end_p > total_pages or start_p > end_p:
                raise ValueError(
                    f"Page range '{part}' out of bounds for PDF with {total_pages} page(s)."
                )
            indices.extend(range(start_p - 1, end_p))
        else:
            p_num = int(part)
            if p_num < 1 or p_num > total_pages:
                raise ValueError(
                    f"Page {p_num} out of bounds for PDF with {total_pages} page(s)."
                )
            indices.append(p_num - 1)
    if not indices:
        raise ValueError("No valid page numbers specified.")
    return indices


def parse_page_ranges(spec: str, total_pages: int) -> list[list[int]]:
    """Parse comma-separated split ranges like '1-2,3-4' into groups of 0-based indices."""
    groups: list[list[int]] = []
    for token in (spec or "").split(","):
        part = token.strip()
        if not part:
            continue
        groups.append(parse_page_selection(part, total_pages))
    if not groups:
        raise ValueError("No valid split ranges specified.")
    return groups


def read_pdf(path: str | Path) -> dict[str, Any]:
    """Read text and page count from a local allowlisted PDF."""
    safe_in = resolve_office_input(path, action="pdf_read")
    reader = PdfReader(str(safe_in))
    pages_out: list[dict[str, Any]] = []
    all_parts: list[str] = []
    for idx, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        pages_out.append({"page": idx, "text": txt})
        if txt:
            all_parts.append(txt)
    log_audit_event("office", f"pdf_read({safe_in})", "SAFE", "allowed", f"pages={len(pages_out)}")
    return {
        "path": str(safe_in),
        "page_count": len(pages_out),
        "pages": pages_out,
        "text": "\n\n".join(all_parts),
    }


def merge_pdfs(
    paths: Sequence[str | Path],
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Merge PDF files in exact input order into a NEW PDF file."""
    if len(paths) < 2:
        raise ValueError("Provide at least 2 PDF files to merge.")
    safe_inputs = [resolve_office_input(p, action="pdf_merge") for p in paths]
    out_path = resolve_office_output(
        safe_inputs[0],
        out,
        default_suffix="-merged",
        new_ext=".pdf",
        overwrite=overwrite,
        action="pdf_merge",
    )

    total_pages = 0
    writer = PdfWriter()
    for pdf_p in safe_inputs:
        reader = PdfReader(str(pdf_p))
        for page in reader.pages:
            writer.add_page(page)
            total_pages += 1

    if dry_run:
        return {
            "dry_run": True,
            "action": "pdf_merge",
            "inputs": [str(p) for p in safe_inputs],
            "output": str(out_path),
            "total_pages": total_pages,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)
    log_audit_event(
        "office",
        f"pdf_merge({len(safe_inputs)} files -> {out_path})",
        "CAUTION",
        "allowed",
        f"pages={total_pages}",
    )
    return {
        "dry_run": False,
        "inputs": [str(p) for p in safe_inputs],
        "output": str(out_path),
        "total_pages": total_pages,
    }


def split_pdf(
    path: str | Path,
    *,
    ranges: Optional[str] = None,
    out_dir: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Split a PDF by page ranges (e.g. '1-2,3-4') or into single-page PDFs."""
    safe_in = resolve_office_input(path, action="pdf_split")
    target_dir = check_path(out_dir or safe_in.parent, mode="write")
    reader = PdfReader(str(safe_in))
    total = len(reader.pages)
    if total == 0:
        raise ValueError(f"PDF '{safe_in}' has 0 pages.")

    groups = (
        parse_page_ranges(ranges, total)
        if ranges
        else [[i] for i in range(total)]
    )

    planned_outputs: list[Path] = []
    for idx in range(1, len(groups) + 1):
        out_p = resolve_office_output(
            safe_in,
            target_dir / f"{safe_in.stem}-part{idx}.pdf",
            overwrite=overwrite,
            action="pdf_split",
        )
        planned_outputs.append(out_p)

    if dry_run:
        return {
            "dry_run": True,
            "action": "pdf_split",
            "input": str(safe_in),
            "outputs": [str(p) for p in planned_outputs],
            "parts": len(groups),
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    for page_indices, out_p in zip(groups, planned_outputs):
        writer = PdfWriter()
        for pi in page_indices:
            writer.add_page(reader.pages[pi])
        with open(out_p, "wb") as f:
            writer.write(f)

    log_audit_event("office", f"pdf_split({safe_in})", "CAUTION", "allowed", f"parts={len(groups)}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "outputs": [str(p) for p in planned_outputs],
        "parts": len(groups),
    }


def extract_pages(
    path: str | Path,
    *,
    pages: str,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract selected 1-based pages (e.g. '1,3-5') into a NEW PDF."""
    safe_in = resolve_office_input(path, action="pdf_extract")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-extracted",
        new_ext=".pdf",
        overwrite=overwrite,
        action="pdf_extract",
    )
    reader = PdfReader(str(safe_in))
    indices = parse_page_selection(pages, len(reader.pages))

    if dry_run:
        return {
            "dry_run": True,
            "action": "pdf_extract",
            "input": str(safe_in),
            "output": str(out_path),
            "pages": [i + 1 for i in indices],
        }

    writer = PdfWriter()
    for pi in indices:
        writer.add_page(reader.pages[pi])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)
    log_audit_event("office", f"pdf_extract({safe_in} -> {out_path})", "CAUTION", "allowed", f"pages={len(indices)}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "pages": [i + 1 for i in indices],
    }


def rotate_pdf(
    path: str | Path,
    *,
    degrees: int = 90,
    pages: Optional[str] = None,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Rotate all or selected pages by 90/180/270 degrees into a NEW PDF."""
    if degrees % 90 != 0:
        raise ValueError("Rotation degrees must be a multiple of 90 (e.g. 90, 180, 270).")
    safe_in = resolve_office_input(path, action="pdf_rotate")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-rotated",
        new_ext=".pdf",
        overwrite=overwrite,
        action="pdf_rotate",
    )
    reader = PdfReader(str(safe_in))
    total = len(reader.pages)
    target_set = set(parse_page_selection(pages, total)) if pages else set(range(total))

    if dry_run:
        return {
            "dry_run": True,
            "action": "pdf_rotate",
            "input": str(safe_in),
            "output": str(out_path),
            "degrees": degrees,
            "pages_rotated": sorted(i + 1 for i in target_set),
        }

    writer = PdfWriter()
    for idx in range(total):
        writer.add_page(reader.pages[idx])
        if idx in target_set:
            writer.pages[idx].rotate(degrees)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)
    log_audit_event("office", f"pdf_rotate({safe_in} -> {out_path})", "CAUTION", "allowed", f"deg={degrees}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "degrees": degrees,
        "pages_rotated": sorted(i + 1 for i in target_set),
    }


def _make_watermark_pdf_bytes(text: str, width: float = 612.0, height: float = 792.0) -> bytes:
    """Create a minimal single-page PDF with centered gray watermark text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    x = max(36.0, width * 0.22)
    y = height * 0.5
    stream = f"BT /F1 34 Tf 0.72 g {x:.1f} {y:.1f} Td ({escaped}) Tj ET".encode("latin1", errors="replace")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.1f} {height:.1f}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n".encode(),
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


def watermark_pdf(
    path: str | Path,
    *,
    text: str,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Overlay a simple text watermark onto every page of a PDF into a NEW copy."""
    if not text.strip():
        raise ValueError("Watermark text cannot be empty.")
    safe_in = resolve_office_input(path, action="pdf_watermark")
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="-watermarked",
        new_ext=".pdf",
        overwrite=overwrite,
        action="pdf_watermark",
    )
    reader = PdfReader(str(safe_in))
    total = len(reader.pages)

    if dry_run:
        return {
            "dry_run": True,
            "action": "pdf_watermark",
            "input": str(safe_in),
            "output": str(out_path),
            "text": text,
            "page_count": total,
        }

    writer = PdfWriter()
    for idx, page in enumerate(reader.pages):
        w = float(page.mediabox.width)
        h = float(page.mediabox.height)
        wm_reader = PdfReader(io.BytesIO(_make_watermark_pdf_bytes(text, width=w, height=h)))
        writer.add_page(page)
        writer.pages[idx].merge_page(wm_reader.pages[0])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)
    log_audit_event("office", f"pdf_watermark({safe_in} -> {out_path})", "CAUTION", "allowed", f"pages={total}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "text": text,
        "page_count": total,
    }


def pdf_to_text(
    path: str | Path,
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract text from a PDF into a NEW .txt file."""
    info = read_pdf(path)
    safe_in = Path(info["path"])
    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="",
        new_ext=".txt",
        overwrite=overwrite,
        action="pdf_to_text",
    )
    if dry_run:
        return {
            "dry_run": True,
            "action": "pdf_to_text",
            "input": str(safe_in),
            "output": str(out_path),
            "page_count": info["page_count"],
            "chars": len(info["text"]),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(info["text"], encoding="utf-8")
    log_audit_event("office", f"pdf_to_text({safe_in} -> {out_path})", "CAUTION", "allowed", f"chars={len(info['text'])}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "page_count": info["page_count"],
        "chars": len(info["text"]),
    }
