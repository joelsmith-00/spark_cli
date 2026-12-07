"""Shared allowlist, non-destructive output naming, and conversion helpers for Office/PDF tools."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional

from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path


def resolve_office_input(
    path: str | Path,
    *,
    action: str = "office_read",
    run_id: str = "office",
) -> Path:
    """Validate an input file path against Stage 6 allowlist and existence checks."""
    try:
        safe = check_path(path, mode="read")
    except PermissionError as err:
        log_audit_event(run_id, f"{action}({path})", "BLOCKED", "blocked", str(err))
        raise
    if not safe.exists():
        raise FileNotFoundError(f"File not found: '{safe}'")
    if safe.is_dir():
        raise IsADirectoryError(f"Expected a file, got directory: '{safe}'")
    return safe


def resolve_office_output(
    input_path: Path,
    out: Optional[str | Path] = None,
    *,
    default_suffix: str = "-edited",
    new_ext: Optional[str] = None,
    overwrite: bool = False,
    action: str = "office_write",
    run_id: str = "office",
) -> Path:
    """Resolve an allowlisted NEW output file path without overwriting the original."""
    target_ext = (
        (new_ext if new_ext.startswith(".") else f".{new_ext}")
        if new_ext
        else input_path.suffix
    )

    if out is not None and str(out).strip():
        try:
            candidate = check_path(out, mode="write")
        except PermissionError as err:
            log_audit_event(run_id, f"{action}({out})", "BLOCKED", "blocked", str(err))
            raise
        if candidate.exists() and candidate.is_dir():
            candidate = check_path(
                candidate / f"{input_path.stem}{default_suffix}{target_ext}",
                mode="write",
            )
        if candidate.resolve() == input_path.resolve() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite original file '{input_path}'. "
                "Specify a different --out path or confirm overwrite."
            )
        if candidate.exists() and not overwrite:
            raise FileExistsError(
                f"Destination '{candidate}' already exists. Choose a new --out path or pass overwrite."
            )
        return candidate

    # Default: same folder as input with suffix (never overwrite existing files silently)
    base_name = f"{input_path.stem}{default_suffix}{target_ext}"
    candidate = check_path(input_path.parent / base_name, mode="write")
    if candidate.exists() and not overwrite:
        counter = 2
        while True:
            alt = check_path(
                input_path.parent / f"{input_path.stem}{default_suffix}-{counter}{target_ext}",
                mode="write",
            )
            if not alt.exists():
                candidate = alt
                break
            counter += 1
    return candidate


def convert_with_libreoffice(
    src_path: Path,
    target_fmt: str,
    out_path: Path,
) -> Path:
    """Convert a local office document using LibreOffice headless (shell=False)."""
    lo_bin = shutil.which("libreoffice") or shutil.which("soffice")
    if not lo_bin:
        raise FileNotFoundError(
            "LibreOffice (`libreoffice` / `soffice`) is not installed for document conversion."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            lo_bin,
            "--headless",
            "--convert-to",
            target_fmt,
            "--outdir",
            str(out_path.parent),
            str(src_path),
        ],
        shell=False,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"LibreOffice conversion failed: {proc.stderr or proc.stdout}")
    produced = out_path.parent / f"{src_path.stem}.{target_fmt}"
    if not produced.exists():
        raise RuntimeError(f"LibreOffice did not produce expected output '{produced}'.")
    if produced.resolve() != out_path.resolve():
        shutil.move(str(produced), str(out_path))
    return out_path


def convert_office_file(
    path: str | Path,
    to_fmt: str,
    *,
    out: Optional[str | Path] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert between supported office/PDF/CSV formats locally with allowlist enforcement."""
    safe_in = resolve_office_input(path, action="office_convert")
    target_fmt = to_fmt.strip().lower().lstrip(".")
    if target_fmt not in ("pdf", "docx", "xlsx", "csv", "txt"):
        raise ValueError(f"Unsupported target format '{to_fmt}'. Use pdf, docx, xlsx, csv, or txt.")

    src_ext = safe_in.suffix.lower().lstrip(".")
    if src_ext == target_fmt:
        raise ValueError(f"Input file is already '.{target_fmt}': '{safe_in}'.")

    out_path = resolve_office_output(
        safe_in,
        out,
        default_suffix="",
        new_ext=f".{target_fmt}",
        overwrite=overwrite,
        action="office_convert",
    )

    if dry_run:
        return {
            "dry_run": True,
            "action": "convert",
            "input": str(safe_in),
            "output": str(out_path),
            "from": src_ext,
            "to": target_fmt,
        }

    if src_ext == "csv" and target_fmt == "xlsx":
        from spark_cli.office.excel import csv_to_xlsx

        return csv_to_xlsx(safe_in, out=out_path, overwrite=overwrite)
    if src_ext == "xlsx" and target_fmt == "csv":
        from spark_cli.office.excel import xlsx_to_csv

        return xlsx_to_csv(safe_in, out=out_path, overwrite=overwrite)
    if src_ext == "pdf" and target_fmt == "txt":
        from spark_cli.office.pdf import pdf_to_text

        return pdf_to_text(safe_in, out=out_path, overwrite=overwrite)
    if src_ext == "docx" and target_fmt == "pdf":
        from spark_cli.office.word import docx_to_pdf

        return docx_to_pdf(safe_in, out=out_path, overwrite=overwrite)
    if src_ext in ("txt", "md") and target_fmt == "docx":
        from docx import Document

        doc = Document()
        for line in safe_in.read_text(encoding="utf-8", errors="replace").splitlines():
            doc.add_paragraph(line)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_path))
        log_audit_event("office", f"convert({safe_in} -> {out_path})", "CAUTION", "allowed", "txt->docx")
        return {"dry_run": False, "input": str(safe_in), "output": str(out_path), "from": src_ext, "to": target_fmt}

    convert_with_libreoffice(safe_in, target_fmt, out_path)
    log_audit_event("office", f"convert({safe_in} -> {out_path})", "CAUTION", "allowed", f"{src_ext}->{target_fmt}")
    return {
        "dry_run": False,
        "input": str(safe_in),
        "output": str(out_path),
        "from": src_ext,
        "to": target_fmt,
    }
