"""Stage 17A tests: safer path prompts, pre-allowlist validation, forbidden roots, and zero RuntimeWarnings."""

from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path
import re
import warnings
from typing import Any

import pymupdf
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home
from spark_cli.main import app
from spark_cli.paper.collector import _prompt_line_async, collect_paper_content
from spark_cli.pdfx.fill import run_pdf_fill_workflow
from spark_cli.safety.paths import (
    AccessPolicy,
    OutsideAllowedRootsError,
    add_allowed_root,
    find_prunable_allowed_roots,
    list_allowed_roots,
    save_access_policy,
)
from spark_cli.ui.session import InteractiveSession

cli_runner = CliRunner()


def _make_sample_pdf(path: Path, title: str = "Sample Paper Title") -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(pymupdf.Point(72, 72), title, fontsize=18, fontname="hebo")
    pg.insert_text(pymupdf.Point(72, 110), "I. INTRODUCTION", fontsize=12, fontname="hebo")
    pg.insert_text(
        pymupdf.Point(72, 130),
        "Synthetic text inside generated sample document.",
        fontsize=10,
        fontname="helv",
    )
    doc.save(str(path))
    doc.close()
    return path


def test_paper_path_prompt_rejects_bad_inputs_before_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extension-only, empty, and nonexistent paths never reach the allowlist prompt."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    outside = tmp_path / "OutsidePapers"
    outside.mkdir()
    sample_pdf = _make_sample_pdf(outside / "ref.pdf")

    prompts: list[str] = []
    # Bad inputs: ".pdf", "", missing path -> all happen within a 3-attempt run? Wait: let's test 3 invalid raises, then valid + bad before allowlist.
    bad_answers = iter([".pdf", ".docx", str(outside / "does_not_exist.pdf")])
    out_buf = StringIO()
    con = Console(file=out_buf, force_terminal=False, no_color=True)

    with pytest.raises(FileNotFoundError, match="That path does not exist"):
        asyncio.run(
            collect_paper_content(
                console=con,
                input_fn=lambda p: (prompts.append(p), next(bad_answers))[1],
            )
        )

    assert len(prompts) == 3
    assert "Reference paper path (PDF or Word file)" in prompts[0]
    assert "browse" in prompts[0]
    assert not any("is not allowed yet" in p for p in prompts)
    out_txt = out_buf.getvalue()
    assert "only a file extension" in out_txt
    assert "That path does not exist" in out_txt
    assert "Type the full path of the file." in out_txt
    assert str(outside.resolve()) not in list_allowed_roots()
    assert not any(r.endswith((".pdf", ".docx")) for r in list_allowed_roots())

    # Empty string + bad + existing valid outside file -> [y/n] asks ONLY for PARENT folder
    prompts2: list[str] = []
    out_buf2 = StringIO()
    con2 = Console(file=out_buf2, force_terminal=False, no_color=True)
    ans2 = iter(["", "pdf", str(sample_pdf), "y", "My Title", "Test Person", "skip", "skip", "skip", "skip", "y"])

    proj = asyncio.run(
        collect_paper_content(
            console=con2,
            input_fn=lambda p: (prompts2.append(p), next(ans2, "skip"))[1],
            yes=True,
        )
    )
    assert proj.status == "approved"
    yn_prompts = [p for p in prompts2 if "is not allowed yet. Add it now? [y/n]" in p]
    assert len(yn_prompts) == 1
    assert str(outside.resolve()) in yn_prompts[0]
    assert str(sample_pdf.resolve()) not in yn_prompts[0]
    flat_out2 = out_buf2.getvalue().replace("\n", "")
    assert f"Parent folder to allow: {outside.resolve()}" in flat_out2 or "Parent folder to allow:" in out_buf2.getvalue()
    assert str(outside.resolve()) in list_allowed_roots()


def test_paper_path_inside_allowed_folder_skips_yn_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid file inside an already-allowed folder never triggers the [y/n] allowlist prompt."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    allowed = tmp_path / "Papers"
    allowed.mkdir()
    add_allowed_root(str(allowed))
    sample_pdf = _make_sample_pdf(allowed / "allowed_ref.pdf")

    prompts: list[str] = []
    ans = iter([str(sample_pdf), "Title", "Test Person", "skip", "skip", "skip", "skip"])
    proj = asyncio.run(
        collect_paper_content(
            console=Console(file=StringIO(), no_color=True),
            input_fn=lambda p: (prompts.append(p), next(ans, "skip"))[1],
            yes=True,
        )
    )
    assert proj.status == "approved"
    assert not any("is not allowed yet" in p for p in prompts)


def test_fill_pdf_prompts_validate_before_allowlist_and_accept_browse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fill-pdf validates ref/content paths BEFORE allowlist and supports 'browse'."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    allowed = tmp_path / "Allowed"
    allowed.mkdir()
    add_allowed_root(str(allowed))
    ref_pdf = _make_sample_pdf(allowed / "form.pdf", title="Form Title")
    content_txt = allowed / "notes.txt"
    content_txt.write_text("Name: Test Person\n", encoding="utf-8")

    # 3 extension-only answers -> raises FileNotFoundError and never alters allowlist
    seen: list[str] = []
    bad = iter([".pdf", "", str(tmp_path / "missing.pdf")])
    with pytest.raises(FileNotFoundError, match="That path does not exist"):
        asyncio.run(
            run_pdf_fill_workflow(
                ref=None,
                content=None,
                yes=True,
                console=Console(file=StringIO(), no_color=True),
                input_fn=lambda p: (seen.append(p), next(bad))[1],
            )
        )
    assert "Sample PDF path (.pdf file)" in seen[0]
    assert "browse" in seen[0]
    assert not any("is not allowed yet" in p for p in seen)

    # Rejects extension-only content input (".docx") too, and shows Content file path wording
    seen2: list[str] = []
    bad_c = iter([str(ref_pdf), ".docx", "docx", ""])
    with pytest.raises(FileNotFoundError):
        asyncio.run(
            run_pdf_fill_workflow(
                ref=None,
                content=None,
                yes=True,
                console=Console(file=StringIO(), no_color=True),
                input_fn=lambda p: (seen2.append(p), next(bad_c))[1],
            )
        )
    assert "Content file path" in seen2[1]
    assert "browse" in seen2[1]


def test_forbidden_allowlist_roots_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """add_allowed_root blocks /, HOME, protected dirs, spark_cli source, dot-names, extensions."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    hidden_dir = tmp_path / ".hidden_dir"
    hidden_dir.mkdir()
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    spark_pkg_dir = Path(__file__).resolve().parents[1] / "spark_cli"
    spark_repo_dir = Path(__file__).resolve().parents[1]

    forbidden = [
        "/",
        str(tmp_path),
        str(ssh_dir),
        str(hidden_dir),
        str(spark_pkg_dir),
        str(spark_repo_dir),
        ".pdf",
        ".docx",
        "pdf",
        str(spark_repo_dir / ".docx"),
        "/etc",
    ]
    for target in forbidden:
        with pytest.raises(PermissionError):
            add_allowed_root(target)


def test_access_prune_removes_extension_only_and_missing_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spark access prune removes missing and extension-only entries like /.docx."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    keep = Path(__file__).resolve().parent
    ext_junk = tmp_path / ".docx"
    ext_junk.mkdir()  # Even if an accidental .docx directory existed!
    missing = tmp_path / "DoesNotExist"

    save_access_policy(AccessPolicy(allowed_roots=[str(keep), str(ext_junk), str(missing), ".pdf"]))
    prunable = find_prunable_allowed_roots()
    assert len(prunable) == 3
    assert any(reason == "extension-only name" for _, reason in prunable)

    res = cli_runner.invoke(app, ["access", "prune", "--yes"])
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "Before: 4 -> After: 1" in plain
    assert list_allowed_roots() == [str(keep.resolve())]


def test_prompt_line_async_emits_no_runtime_warning_under_asyncio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Async prompting in paper collector uses prompt_async and never leaks unawaited coroutines."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    async def _exercise_patched_input() -> str:
        return await _prompt_line_async("Test prompt: ")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        monkeypatch.setattr("builtins.input", lambda _p="": "patched answer")
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        res = asyncio.run(_exercise_patched_input())
    assert res == "patched answer"
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # InteractiveSession @extension fails cleanly without offering allowlist [y/n]
    prompts_seen: list[str] = []
    out_buf = StringIO()
    sess = InteractiveSession(
        console=Console(file=out_buf, no_color=True),
        input_fn=lambda p: (prompts_seen.append(p), "y")[1],
    )
    sess.handle_line("summarize @.docx")
    assert prompts_seen == []
    assert "only a file extension" in out_buf.getvalue()
