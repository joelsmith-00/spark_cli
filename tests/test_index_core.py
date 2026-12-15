"""Tests for Stage 8I-1: local SQLite FTS5 file index, incremental updates, exclusions, and extraction."""

from __future__ import annotations

from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace

from docx import Document
import openpyxl
from pptx import Presentation
from pypdf import PdfWriter
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home, load_config
from spark_cli.index.extract import chunk_text, extract_file_text
from spark_cli.index.scanner import build_index
from spark_cli.index.store import IndexStore
from spark_cli.main import app
from spark_cli.safety.paths import add_allowed_root
from spark_cli.ui.session import InteractiveSession

cli_runner = CliRunner()


def _make_text_pdf_bytes(text: str) -> bytes:
    """Create a valid single-page PDF containing selectable text without extra deps."""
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
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(buf)


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Isolate HOME/SPARK_HOME and register one allowlisted workspace root."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    allowed = tmp_path / "workspace"
    allowed.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(allowed))
    return allowed, outside


def test_chunk_text_boundaries() -> None:
    """Chunking splits long text into ~800-character pieces without dropping content."""
    words = [f"word{i:04d}" for i in range(400)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=800, overlap=80)
    assert len(chunks) >= 4
    for ch in chunks:
        assert 0 < len(ch) <= 800
    assert "word0000" in chunks[0]
    assert "word0399" in chunks[-1]


def test_extraction_for_all_supported_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text extraction handles txt/md/csv/json/log/py/js, pdf, docx, xlsx, pptx, scanned pdf, image, video."""
    allowed, _ = _setup_workspace(tmp_path, monkeypatch)

    # Plain text variants
    for fname, body in (
        ("notes.txt", "Plain text notes alpha"),
        ("readme.md", "# Markdown Heading beta"),
        ("data.csv", "col1,col2\nval1,val2"),
        ("info.json", json.dumps({"topic": "exam timetable"})),
        ("app.log", "2026-12-07 INFO started server"),
        ("script.py", "def greet():\n    return 'hello python'\n"),
        ("app.js", "export const msg = 'hello javascript';\n"),
    ):
        p = allowed / fname
        p.write_text(body, encoding="utf-8")
        res = extract_file_text(p)
        assert res.content_indexed is True
        assert body.splitlines()[0][:10] in res.text

    # Selectable text PDF
    pdf_path = allowed / "syllabus.pdf"
    pdf_path.write_bytes(_make_text_pdf_bytes("Semester Timetable 2026"))
    pdf_res = extract_file_text(pdf_path)
    assert pdf_res.content_indexed is True
    assert "Semester Timetable 2026" in pdf_res.text

    # Blank / scanned PDF (no text) -> metadata only
    blank_pdf = allowed / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(blank_pdf, "wb") as f:
        writer.write(f)
    blank_res = extract_file_text(blank_pdf)
    assert blank_res.content_indexed is False
    assert blank_res.text == ""

    # DOCX
    docx_path = allowed / "memo.docx"
    doc = Document()
    doc.add_paragraph("Quarterly budget memo")
    doc.save(str(docx_path))
    docx_res = extract_file_text(docx_path)
    assert docx_res.content_indexed is True
    assert "Quarterly budget memo" in docx_res.text

    # XLSX
    xlsx_path = allowed / "grades.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Scores"
    ws.append(["Student", "Score"])
    ws.append(["Alex", 95])
    wb.save(str(xlsx_path))
    xlsx_res = extract_file_text(xlsx_path)
    assert xlsx_res.content_indexed is True
    assert "Alex" in xlsx_res.text
    assert "Scores" in xlsx_res.text

    # PPTX with notes
    pptx_path = allowed / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Project Kickoff"
    slide.notes_slide.notes_text_frame.text = "Speaker note for kickoff"
    prs.save(str(pptx_path))
    pptx_res = extract_file_text(pptx_path)
    assert pptx_res.content_indexed is True
    assert "Project Kickoff" in pptx_res.text
    assert "Speaker note for kickoff" in pptx_res.text

    # Image -> metadata only
    img_path = allowed / "photo.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    img_res = extract_file_text(img_path)
    assert img_res.content_indexed is False

    # Video -> metadata only + ffprobe duration when available
    vid_path = allowed / "clip.mp4"
    vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    monkeypatch.setattr("spark_cli.index.extract.probe_video_duration", lambda _p: 42.5)
    vid_res = extract_file_text(vid_path)
    assert vid_res.content_indexed is False
    assert vid_res.duration_s == 42.5


def test_text_extraction_respects_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-file extraction caps text bytes instead of loading huge files unconstrained."""
    allowed, _ = _setup_workspace(tmp_path, monkeypatch)
    big_txt = allowed / "large.txt"
    big_txt.write_text("A" * 5000 + "TAILMARKER", encoding="utf-8")
    res = extract_file_text(big_txt, max_text_bytes=1024)
    assert res.content_indexed is True
    assert len(res.text.encode("utf-8")) <= 1024
    assert "TAILMARKER" not in res.text


def test_incremental_update_and_deleted_file_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Index skips unchanged files, updates modified files, and removes deleted files."""
    allowed, _ = _setup_workspace(tmp_path, monkeypatch)
    f1 = allowed / "alpha.txt"
    f2 = allowed / "beta.txt"
    f1.write_text("alpha initial content", encoding="utf-8")
    f2.write_text("beta unique keyword", encoding="utf-8")

    s1 = build_index([allowed], show_progress=False)
    assert s1.indexed_new == 2
    assert s1.skipped_unchanged == 0

    # Second run with no changes -> skips both
    s2 = build_index([allowed], show_progress=False)
    assert s2.indexed_new == 0
    assert s2.updated == 0
    assert s2.skipped_unchanged == 2

    # Modify f1 with new size + mtime
    f1.write_text("alpha updated longer content zzz", encoding="utf-8")
    os.utime(f1, (f1.stat().st_atime + 5, f1.stat().st_mtime + 5))
    # Delete f2
    f2.unlink()

    s3 = build_index([allowed], show_progress=False)
    assert s3.updated == 1
    assert s3.skipped_unchanged == 0
    assert s3.removed_deleted == 1

    with IndexStore() as store:
        assert store.get_file(str(f2.resolve())) is None
        assert store.get_chunks_for_path(str(f2.resolve())) == []
        chunks_f1 = store.get_chunks_for_path(str(f1.resolve()))
        assert len(chunks_f1) == 1
        assert "updated longer" in chunks_f1[0]["text"]
        assert store.get_file(str(f1.resolve()))["sha256"] is not None


def test_allowlist_and_protected_dirs_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scanning refuses outside roots, protected folders, and escaping symlinks."""
    allowed, outside = _setup_workspace(tmp_path, monkeypatch)
    out_file = outside / "outside.txt"
    out_file.write_text("outside secret", encoding="utf-8")

    with pytest.raises(PermissionError):
        build_index([outside], show_progress=False)

    # Symlink inside allowed root pointing outside is never indexed
    link_escape = allowed / "escape.txt"
    link_escape.symlink_to(out_file)
    ok_file = allowed / "ok.txt"
    ok_file.write_text("safe file content", encoding="utf-8")

    summary = build_index([allowed], show_progress=False)
    assert summary.indexed_new == 1
    with IndexStore() as store:
        assert store.get_file(str(out_file.resolve())) is None
        assert store.get_file(str(ok_file.resolve())) is not None

    # Even if HOME is configured in access.toml, protected dirs like ~/.ssh and ~/.aws are blocked
    from spark_cli.safety.paths import AccessPolicy, save_access_policy

    save_access_policy(AccessPolicy(allowed_roots=[str(tmp_path)]))
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir(exist_ok=True)
    (ssh_dir / "id_rsa").write_text("PRIVATE KEY DATA", encoding="utf-8")
    with pytest.raises(PermissionError):
        build_index([ssh_dir], show_progress=False)


def test_exclusions_never_index_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hidden files/dirs, keys, credential names, node_modules, .git, .venv, __pycache__, and config exclusions never index content."""
    allowed, _ = _setup_workspace(tmp_path, monkeypatch)

    # Hidden file and hidden dir
    (allowed / ".env").write_text("SECRET_ENV_VALUE_123", encoding="utf-8")
    (allowed / ".env.local").write_text("SECRET_ENV_LOCAL_456", encoding="utf-8")
    hidden_dir = allowed / ".git"
    hidden_dir.mkdir()
    (hidden_dir / "config").write_text("GIT_INTERNAL_SECRET", encoding="utf-8")

    # Non-hidden excluded dirs
    for dname in ("node_modules", "__pycache__", "browser_profiles"):
        d = allowed / dname
        d.mkdir()
        (d / "leak.js").write_text(f"SHOULD_NOT_INDEX_{dname}", encoding="utf-8")

    # Non-hidden excluded files -> indexed by NAME ONLY (no content)
    (allowed / "server.key").write_text("PRIVATE_KEY_MATERIAL_XYZ", encoding="utf-8")
    (allowed / "cert.pem").write_text("PEM_CERT_MATERIAL_XYZ", encoding="utf-8")
    (allowed / "id_rsa_backup").write_text("RSA_KEY_MATERIAL_XYZ", encoding="utf-8")
    (allowed / "vault.kdbx").write_text("KEEPASS_DATA_XYZ", encoding="utf-8")
    (allowed / "my_passwords.txt").write_text("USER_PASSWORD_XYZ", encoding="utf-8")
    (allowed / "credentials.json").write_text('{"secret":"CRED_JSON_XYZ"}', encoding="utf-8")

    # User-configured exclusion pattern via CLI
    res_add = cli_runner.invoke(app, ["index", "exclude", "add", "*.secret"])
    assert res_add.exit_code == 0
    (allowed / "notes.secret").write_text("CUSTOM_EXCLUDED_CONTENT_XYZ", encoding="utf-8")

    # Normal file
    (allowed / "normal.txt").write_text("normal searchable text", encoding="utf-8")

    summary = build_index([allowed], show_progress=False)
    assert summary.excluded_name_only >= 7

    with IndexStore() as store:
        # Hidden files/dirs not in files table at all
        assert store.get_file(str((allowed / ".env").resolve())) is None
        assert store.get_file(str((allowed / ".env.local").resolve())) is None
        assert store.get_file(str((hidden_dir / "config").resolve())) is None

        # Non-hidden excluded files ARE in files table by name, with 0 chunks and content_indexed=0
        for name in ("server.key", "cert.pem", "id_rsa_backup", "vault.kdbx", "my_passwords.txt", "credentials.json", "notes.secret"):
            fpath = str((allowed / name).resolve())
            row = store.get_file(fpath)
            assert row is not None, f"{name} should be indexed by metadata"
            assert row["content_indexed"] == 0
            assert store.get_chunks_for_path(fpath) == []

        # Confirm none of the secret markers ever entered chunks_fts
        conn = next(store.iter_connections())
        all_text = "\n".join(r[0] for r in conn.execute("SELECT text FROM chunks_fts").fetchall())
        for secret_marker in (
            "SECRET_ENV_VALUE_123",
            "SECRET_ENV_LOCAL_456",
            "GIT_INTERNAL_SECRET",
            "SHOULD_NOT_INDEX_",
            "PRIVATE_KEY_MATERIAL_XYZ",
            "PEM_CERT_MATERIAL_XYZ",
            "RSA_KEY_MATERIAL_XYZ",
            "KEEPASS_DATA_XYZ",
            "USER_PASSWORD_XYZ",
            "CRED_JSON_XYZ",
            "CUSTOM_EXCLUDED_CONTENT_XYZ",
        ):
            assert secret_marker not in all_text
        assert "normal searchable text" in all_text


def test_index_cli_and_slash_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `spark index build|status|clear|exclude` CLI commands and `/index` slash command."""
    allowed, _ = _setup_workspace(tmp_path, monkeypatch)
    (allowed / "study.txt").write_text("Algorithms and data structures", encoding="utf-8")

    r_build = cli_runner.invoke(app, ["index", "build", "--path", str(allowed), "--no-progress"])
    assert r_build.exit_code == 0, r_build.output
    assert "Local File Index Built" in r_build.output

    r_status = cli_runner.invoke(app, ["index", "status"])
    assert r_status.exit_code == 0, r_status.output
    assert "Local Index Status" in r_status.output
    assert "Files Indexed:" in r_status.output

    r_excl_add = cli_runner.invoke(app, ["index", "exclude", "add", "*.bak"])
    assert r_excl_add.exit_code == 0
    assert "*.bak" in load_config().index_exclude

    r_excl_list = cli_runner.invoke(app, ["index", "exclude", "list"])
    assert r_excl_list.exit_code == 0
    assert "*.bak" in r_excl_list.output

    # Slash command /index
    buf = StringIO()
    sess = InteractiveSession(console=Console(file=buf, force_terminal=False, no_color=True))
    assert sess.handle_line("/index status") is True
    assert sess.handle_line("/index exclude list") is True

    r_clear = cli_runner.invoke(app, ["index", "clear", "--yes"])
    assert r_clear.exit_code == 0
    assert "cleared" in r_clear.output.lower()
    with IndexStore() as store:
        assert store.stats()["is_empty"] is True
