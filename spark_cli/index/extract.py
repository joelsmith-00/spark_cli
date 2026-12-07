"""Streaming text extraction, chunking, kind classification, and safety exclusions."""

from __future__ import annotations

import fnmatch
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional, Sequence

from pydantic import BaseModel

DEFAULT_MAX_TEXT_BYTES = 5 * 1024 * 1024  # 5 MB extracted text cap per file
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 80
PDF_MAX_PAGES = 200
XLSX_MAX_ROWS_PER_SHEET = 500

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".log",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".mjs",
        ".cjs",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".xml",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".sql",
        ".sh",
        ".bash",
        ".zsh",
        ".c",
        ".cpp",
        ".cc",
        ".h",
        ".hpp",
        ".java",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".r",
        ".tex",
    }
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".tiff", ".tif", ".heic"}
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".wmv"}
)

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
)

ARCHIVE_EXTENSIONS: frozenset[str] = frozenset(
    {".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".tgz"}
)

BUILTIN_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "browser_profiles",
    "chrome-profile",
    "google-chrome",
    "chromium",
    "firefox",
    "mozilla",
)

BUILTIN_EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "*.kdbx",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*password*",
    "*passwd*",
    "*secret*",
    "*credential*",
    "*apikey*",
    "*api_key*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "node_modules",
    ".git",
    ".venv",
    "__pycache__",
)


class ExtractionResult(BaseModel):
    """Result of metadata + optional text extraction for a single file."""

    text: str = ""
    content_indexed: bool = False
    duration_s: Optional[float] = None
    note: str = ""


def classify_kind(path: Path) -> str:
    """Classify a file into a coarse human-readable kind."""
    ext = path.suffix.lower()
    if ext in {".pdf", ".docx", ".doc", ".odt", ".rtf", ".txt", ".md", ".markdown", ".rst"}:
        return "document"
    if ext in {".xlsx", ".xls", ".csv", ".tsv", ".ods"}:
        return "spreadsheet"
    if ext in {".pptx", ".ppt", ".odp"}:
        return "presentation"
    if ext == ".log":
        return "log"
    if ext in TEXT_EXTENSIONS:
        return "code"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in ARCHIVE_EXTENSIONS:
        return "archive"
    return "other"


def is_hidden_relative(path: Path, root: Path) -> bool:
    """Return True if ``path`` or any intermediate segment under ``root`` is a dotfile/dotdir."""
    try:
        rel_parts = path.resolve().relative_to(root.resolve()).parts
    except ValueError:
        rel_parts = (path.name,)
    if not rel_parts:
        return path.name.startswith(".")
    return any(part.startswith(".") for part in rel_parts)


def is_excluded_dir(
    dir_path: Path,
    root: Path,
    user_patterns: Sequence[str] = (),
) -> bool:
    """Return True if a directory should be pruned during index traversal."""
    if is_hidden_relative(dir_path, root):
        return True
    name_low = dir_path.name.lower()
    if name_low in {d.lower() for d in BUILTIN_EXCLUDE_DIRS}:
        return True
    try:
        rel_str = dir_path.resolve().relative_to(root.resolve()).as_posix().lower()
    except ValueError:
        rel_str = name_low
    # Detect browser profile directories (e.g. Chrome/User Data/Default or Profile 1)
    if name_low in ("user data", "browser profiles") or fnmatch.fnmatch(name_low, "profile [0-9]*"):
        return True
    for pat in user_patterns:
        p_low = pat.strip().lower()
        if not p_low:
            continue
        if fnmatch.fnmatch(name_low, p_low) or fnmatch.fnmatch(rel_str, p_low):
            return True
    return False


def is_excluded_path(
    path: Path,
    root: Optional[Path] = None,
    user_patterns: Sequence[str] = (),
) -> tuple[bool, bool]:
    """Check exclusion status for a file.

    Returns:
        Tuple ``(is_excluded, is_hidden)``.
        - ``is_hidden=True`` -> never indexed at all.
        - ``is_excluded=True, is_hidden=False`` -> indexed by NAME ONLY (never read content).
    """
    if root is not None and is_hidden_relative(path, root):
        return True, True
    if path.name.startswith("."):
        return True, True

    name_low = path.name.lower()
    if root is not None:
        try:
            rel_parts = path.resolve().relative_to(root.resolve()).parts
            rel_str = "/".join(rel_parts).lower()
        except ValueError:
            rel_parts = (path.name,)
            rel_str = name_low
    else:
        rel_parts = (path.name,)
        rel_str = name_low

    excluded_dir_set = {d.lower() for d in BUILTIN_EXCLUDE_DIRS}
    if any(part.lower() in excluded_dir_set for part in rel_parts[:-1]):
        return True, False

    all_patterns = [*BUILTIN_EXCLUDE_PATTERNS, *user_patterns]
    for pat in all_patterns:
        p_low = str(pat).strip().lower()
        if not p_low:
            continue
        if fnmatch.fnmatch(name_low, p_low) or fnmatch.fnmatch(rel_str, p_low):
            return True, False
        if any(fnmatch.fnmatch(part.lower(), p_low) for part in rel_parts):
            return True, False

    return False, False


def probe_video_duration(path: Path) -> Optional[float]:
    """Query video duration in seconds via ffprobe if installed."""
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out:
            val = float(out)
            if val >= 0:
                return val
    except Exception:
        return None
    return None


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into ~800-character chunks on clean word/line boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if chunk_size < 100:
        chunk_size = 100
    overlap = max(0, min(overlap, chunk_size // 2))

    chunks: list[str] = []
    n = len(cleaned)
    start = 0

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer a newline or whitespace break inside the second half of the window
            min_break = start + chunk_size // 2
            split_at = cleaned.rfind("\n", min_break, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", min_break, end)
            if split_at != -1 and split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def _append_limited(parts: list[str], piece: str, state: dict[str, int], max_bytes: int) -> bool:
    """Append ``piece`` if within ``max_bytes`` budget; return False when limit is reached."""
    if not piece:
        return True
    remaining = max_bytes - state["bytes"]
    if remaining <= 0:
        return False
    encoded = piece.encode("utf-8", errors="replace")
    if len(encoded) > remaining:
        clipped = encoded[:remaining].decode("utf-8", errors="ignore")
        if clipped:
            parts.append(clipped)
        state["bytes"] = max_bytes
        return False
    parts.append(piece)
    state["bytes"] += len(encoded)
    return True


def _extract_plain_text(path: Path, max_bytes: int) -> str:
    """Stream text file up to ``max_bytes`` without loading huge files into RAM."""
    chunks: list[bytes] = []
    total = 0
    buf_size = 65536
    with open(path, "rb") as f:
        while total < max_bytes:
            to_read = min(buf_size, max_bytes - total)
            data = f.read(to_read)
            if not data:
                break
            if total == 0 and b"\x00" in data:
                return ""
            chunks.append(data)
            total += len(data)
    return b"".join(chunks).decode("utf-8", errors="replace")


def _extract_pdf_text(path: Path, max_bytes: int) -> str:
    """Extract text from up to the first 200 pages of a PDF using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    state = {"bytes": 0}
    for page in reader.pages[:PDF_MAX_PAGES]:
        txt = (page.extract_text() or "").strip()
        if txt:
            if not _append_limited(parts, txt + "\n", state, max_bytes):
                break
    return "".join(parts).strip()


def _extract_docx_text(path: Path, max_bytes: int) -> str:
    """Extract paragraph and table text from a .docx file using python-docx."""
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = []
    state = {"bytes": 0}
    for para in doc.paragraphs:
        txt = (para.text or "").strip()
        if txt:
            if not _append_limited(parts, txt + "\n", state, max_bytes):
                return "".join(parts).strip()
    for table in doc.tables:
        for row in table.rows:
            row_txt = " | ".join((cell.text or "").strip() for cell in row.cells if (cell.text or "").strip())
            if row_txt:
                if not _append_limited(parts, row_txt + "\n", state, max_bytes):
                    return "".join(parts).strip()
    return "".join(parts).strip()


def _extract_xlsx_text(path: Path, max_bytes: int) -> str:
    """Stream first rows per sheet from an .xlsx workbook via openpyxl read_only mode."""
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    parts: list[str] = []
    state = {"bytes": 0}
    try:
        for sheet_name in wb.sheetnames:
            if not _append_limited(parts, f"[Sheet: {sheet_name}]\n", state, max_bytes):
                break
            ws = wb[sheet_name]
            row_count = 0
            for row in ws.iter_rows(values_only=True):
                row_count += 1
                if row_count > XLSX_MAX_ROWS_PER_SHEET:
                    break
                cells = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if cells:
                    if not _append_limited(parts, " | ".join(cells) + "\n", state, max_bytes):
                        return "".join(parts).strip()
    finally:
        try:
            wb.close()
        except Exception:
            pass
    return "".join(parts).strip()


def _extract_pptx_text(path: Path, max_bytes: int) -> str:
    """Extract slide text and speaker notes from a .pptx deck using python-pptx."""
    from pptx import Presentation

    prs = Presentation(str(path))
    parts: list[str] = []
    state = {"bytes": 0}
    for idx, slide in enumerate(prs.slides, 1):
        slide_bits: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                txt = (shape.text_frame.text or "").strip()
                if txt:
                    slide_bits.append(txt)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    row_txt = " | ".join(
                        (cell.text or "").strip() for cell in row.cells if (cell.text or "").strip()
                    )
                    if row_txt:
                        slide_bits.append(row_txt)
        if getattr(slide, "has_notes_slide", False):
            try:
                notes_txt = (slide.notes_slide.notes_text_frame.text or "").strip()
                if notes_txt:
                    slide_bits.append(f"Notes: {notes_txt}")
            except Exception:
                pass
        if slide_bits:
            block = f"[Slide {idx}]\n" + "\n".join(slide_bits) + "\n"
            if not _append_limited(parts, block, state, max_bytes):
                break
    return "".join(parts).strip()


def extract_file_text(
    path: Path,
    *,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
) -> ExtractionResult:
    """Extract searchable text (capped at ``max_text_bytes``) or metadata only."""
    ext = path.suffix.lower()

    if ext in VIDEO_EXTENSIONS:
        dur = probe_video_duration(path)
        return ExtractionResult(text="", content_indexed=False, duration_s=dur, note="video metadata")

    if ext in IMAGE_EXTENSIONS or ext in AUDIO_EXTENSIONS or ext in ARCHIVE_EXTENSIONS:
        return ExtractionResult(text="", content_indexed=False, note="metadata only")

    try:
        if ext in TEXT_EXTENSIONS:
            txt = _extract_plain_text(path, max_text_bytes)
            return ExtractionResult(text=txt, content_indexed=bool(txt.strip()))
        if ext == ".pdf":
            txt = _extract_pdf_text(path, max_text_bytes)
            return ExtractionResult(
                text=txt,
                content_indexed=bool(txt.strip()),
                note="" if txt.strip() else "scanned or empty pdf (metadata only)",
            )
        if ext == ".docx":
            txt = _extract_docx_text(path, max_text_bytes)
            return ExtractionResult(text=txt, content_indexed=bool(txt.strip()))
        if ext == ".xlsx":
            txt = _extract_xlsx_text(path, max_text_bytes)
            return ExtractionResult(text=txt, content_indexed=bool(txt.strip()))
        if ext == ".pptx":
            txt = _extract_pptx_text(path, max_text_bytes)
            return ExtractionResult(text=txt, content_indexed=bool(txt.strip()))
    except Exception as exc:
        return ExtractionResult(text="", content_indexed=False, note=f"extract skipped: {exc}")

    return ExtractionResult(text="", content_indexed=False, note="metadata only")
