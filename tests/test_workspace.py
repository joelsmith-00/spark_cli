"""Stage 17B tests: Spark workspace folder (init, sort, undo, watch, status, resolution, destinations)."""

from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path
import re
import time
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import SparkConfig, ensure_spark_home, load_config
from spark_cli.index.store import IndexStore
from spark_cli.main import app
from spark_cli.recipes.youtube_upload import YouTubeUploadRecipe
from spark_cli.safety.paths import (
    add_allowed_root,
    discover_browsable_files,
    list_allowed_roots,
    prompt_for_validated_file_sync,
)
from spark_cli.status import collect_offline_status, render_status_report
from spark_cli.ui.session import InteractiveSession, get_registered_slash_commands
from spark_cli.ui.welcome import build_welcome_panel
from spark_cli.workspace import (
    WORKSPACE_SUBFOLDERS,
    WorkspaceWatcher,
    apply_workspace_sort,
    get_classroom_default_dest,
    get_downloads_default_dest,
    get_feature_outputs_dir,
    get_mail_default_dest,
    get_workspace_status,
    init_workspace,
    plan_workspace_sort,
    resolve_spark_file,
    undo_last_sort,
)

cli_runner = CliRunner()


def _make_plain_pdf(path: Path, line: str = "General test handout.") -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(pymupdf.Point(72, 90), line, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


def _make_two_col_paper_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(pymupdf.Point(160, 60), "Fake Two-Column Article", fontsize=18, fontname="hebo")
    # Left column blocks
    pg.insert_text(pymupdf.Point(40, 140), "I. INTRODUCTION\nLeft column paragraph alpha.", fontsize=10, fontname="helv")
    pg.insert_text(pymupdf.Point(40, 220), "More left column prose inside body.", fontsize=10, fontname="helv")
    # Right column blocks
    pg.insert_text(pymupdf.Point(315, 140), "II. METHODOLOGY\nRight column paragraph beta.", fontsize=10, fontname="helv")
    pg.insert_text(pymupdf.Point(315, 220), "More right column prose inside body.", fontsize=10, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


def test_workspace_init_idempotent_allowlists_only_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """init_workspace creates all 14 subfolders + README.txt, allowlists ONLY the root, and is idempotent."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    ws_root = tmp_path / "Videos" / "spark"
    buf = StringIO()
    con = Console(file=buf, no_color=True)

    res1 = init_workspace(ws_root, yes=True, console=con)
    assert res1.root == ws_root.resolve()
    assert res1.allowed_added is True
    assert set(res1.created_dirs) >= set(WORKSPACE_SUBFOLDERS.keys())

    for sub in WORKSPACE_SUBFOLDERS:
        sub_dir = ws_root / sub
        assert sub_dir.is_dir()
        assert (sub_dir / "README.txt").is_file()

    # Allowlist contains ONLY the workspace root, NOT individual subfolders
    roots = list_allowed_roots()
    assert str(ws_root.resolve()) in roots
    for sub in WORKSPACE_SUBFOLDERS:
        assert str((ws_root / sub).resolve()) not in roots

    # Config persisted
    assert load_config().workspace == str(ws_root.resolve())

    # Customize one README and add a file; second init must keep everything intact
    custom_readme = ws_root / "papers" / "README.txt"
    custom_readme.write_text("Custom user note\n", encoding="utf-8")
    keep_file = ws_root / "notes" / "keep.txt"
    keep_file.write_text("important notes", encoding="utf-8")

    res2 = init_workspace(ws_root, yes=True, console=con)
    assert res2.created_dirs == []
    assert res2.created_readmes == []
    assert res2.allowed_added is False
    assert custom_readme.read_text(encoding="utf-8") == "Custom user note\n"
    assert keep_file.read_text(encoding="utf-8") == "important notes"


def test_workspace_sort_classification_clash_renaming_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """inbox/ files are classified cleanly (2-col PDF -> papers, plain PDF -> pdf, etc.), renamed on clash, logged & undone."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    ws_root = tmp_path / "Videos" / "spark"
    init_workspace(ws_root, yes=True, console=Console(file=StringIO(), no_color=True))

    inbox = ws_root / "inbox"
    _make_two_col_paper_pdf(inbox / "conf_article.pdf")
    _make_plain_pdf(inbox / "handout.pdf")
    (inbox / "clip.mp4").write_bytes(b"FAKEVIDEO")
    (inbox / "budget.csv").write_text("item,cost\npaper,10\n", encoding="utf-8")

    # Existing clash target in pdf/
    _make_plain_pdf(ws_root / "pdf" / "handout.pdf", "Existing original PDF")

    plan = plan_workspace_sort(ws_root)
    by_name = {m.src.name: m for m in plan}
    assert by_name["conf_article.pdf"].target_folder == "papers"
    assert by_name["handout.pdf"].target_folder == "pdf"
    assert by_name["handout.pdf"].dst.name == "handout-1.pdf"
    assert by_name["clip.mp4"].target_folder == "videos"
    assert by_name["budget.csv"].target_folder == "sheets"

    buf = StringIO()
    con = Console(file=buf, no_color=True)
    # Declining confirmation moves nothing
    cancelled = apply_workspace_sort(plan, workspace_root=ws_root, input_fn=lambda _: "n", console=con)
    assert cancelled.cancelled is True
    assert (inbox / "conf_article.pdf").exists()

    # Confirming moves everything cleanly without overwriting original handout.pdf
    done = apply_workspace_sort(plan, workspace_root=ws_root, yes=True, console=con)
    assert len(done.moves) == 4
    assert (ws_root / "papers" / "conf_article.pdf").is_file()
    assert (ws_root / "pdf" / "handout.pdf").is_file()
    assert (ws_root / "pdf" / "handout-1.pdf").is_file()
    assert (ws_root / "videos" / "clip.mp4").is_file()
    assert (ws_root / "sheets" / "budget.csv").is_file()
    assert not (inbox / "conf_article.pdf").exists()
    assert (ws_root / ".spark-moves.log").is_file()

    st = get_workspace_status(ws_root)
    assert st.inbox_count == 0
    assert st.total_files == 5  # 4 sorted + original handout.pdf in pdf/

    # Undo restores the 4 moved files back to inbox/ without touching the pre-existing pdf/handout.pdf
    undo_res = undo_last_sort(ws_root, console=con)
    assert len(undo_res.restored) == 4
    assert (inbox / "conf_article.pdf").is_file()
    assert (inbox / "handout.pdf").is_file()
    assert (inbox / "clip.mp4").is_file()
    assert (inbox / "budget.csv").is_file()
    assert (ws_root / "pdf" / "handout.pdf").is_file()
    assert not (ws_root / "pdf" / "handout-1.pdf").exists()


def test_resolution_order_and_browse_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolution checks explicit path -> workspace (with disambiguation) -> file index; 'browse' lists papers/."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    ws_root = tmp_path / "Videos" / "spark"
    init_workspace(ws_root, yes=True, console=Console(file=StringIO(), no_color=True))

    p_paper = _make_two_col_paper_pdf(ws_root / "papers" / "ieee_sample.pdf")
    p_other = _make_plain_pdf(ws_root / "pdf" / "brochure.pdf")

    # Separate allowlisted folder outside workspace, indexed only
    extra_dir = tmp_path / "ArchiveDocs"
    extra_dir.mkdir()
    add_allowed_root(str(extra_dir))
    idx_only = _make_plain_pdf(extra_dir / "indexed_only_memo.pdf")
    from spark_cli.index.scanner import build_index

    build_index([extra_dir], show_progress=False)

    # 1. Explicit path beats everything
    r_exp = resolve_spark_file(str(p_other), console=Console(file=StringIO(), no_color=True))
    assert r_exp.source == "explicit" and r_exp.path == p_other

    # 2. Workspace lookup finds by stem or filename
    r_ws = resolve_spark_file(
        "ieee_sample",
        preferred_subfolders=("papers", "pdf"),
        extensions=(".pdf",),
        console=Console(file=StringIO(), no_color=True),
    )
    assert r_ws.source == "workspace" and r_ws.path == p_paper

    # 3. File index fallback finds file outside workspace
    r_idx = resolve_spark_file(
        "indexed_only_memo",
        extensions=(".pdf",),
        console=Console(file=StringIO(), no_color=True),
    )
    assert r_idx.source == "index" and r_idx.path is not None and r_idx.path.name == idx_only.name

    # 4. browse prioritizes preferred_subfolders ('papers/') and numbered picker selects it
    browsed = discover_browsable_files(extensions=(".pdf",), preferred_subfolders=("papers",))
    assert browsed[0] == p_paper

    answers = iter(["browse", "1"])
    seen_out: list[str] = []
    picked, _ = prompt_for_validated_file_sync(
        "Reference paper path: ",
        extensions=(".pdf",),
        preferred_subfolders=("papers",),
        prompt_fn=lambda _p: next(answers),
        print_fn=seen_out.append,
    )
    assert picked == p_paper
    assert any("[1]" in line and "ieee_sample.pdf" in line for line in seen_out)


def test_default_destinations_and_watch_and_safety_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default destinations use workspace once initialized; watch only indexes; drops never trigger upload/send."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    # Before workspace init: preserve historical defaults
    assert get_classroom_default_dest() == (tmp_path / "Documents" / "Classroom").resolve()
    assert get_mail_default_dest() == (tmp_path / "Documents" / "MailAttachments").resolve()

    # Welcome hint when workspace doesn't exist
    w_con = Console(file=StringIO(), width=100, record=True)
    w_con.print(build_welcome_panel(config=SparkConfig(), width=100, ollama_connected=False, non_blocking=True))
    assert "Run /workspace init to create your Spark folder" in w_con.export_text()

    # After init: defaults switch cleanly to workspace subfolders
    ws_root = tmp_path / "Videos" / "spark"
    init_workspace(ws_root, yes=True, console=Console(file=StringIO(), no_color=True))
    assert get_classroom_default_dest() == (ws_root / "notes").resolve()
    assert get_mail_default_dest() == (ws_root / "mail").resolve()
    assert get_downloads_default_dest() == (ws_root / "downloads").resolve()
    assert get_feature_outputs_dir("letters") == (ws_root / "outputs" / "letters").resolve()

    # /workspace slash command + /status + spark doctor lines
    assert "/workspace" in get_registered_slash_commands()
    rep = collect_offline_status(load_config())
    assert len(rep.features) == 20  # Preserves Stage 11B feature table structure
    assert "Spark folder:" in rep.workspace_summary
    s_buf = StringIO()
    render_status_report(rep, console=Console(file=s_buf, width=110, no_color=True))
    assert f"Spark folder: {ws_root.resolve()}" in s_buf.getvalue()

    # Interactive @filename expansion resolves file from Spark workspace
    _make_plain_pdf(ws_root / "pdf" / "quarterly_note.pdf")
    seen_tasks: list[str] = []
    monkeypatch.setattr(
        "spark_cli.ui.session.InteractiveSession.handle_task_input",
        lambda self, cmd: (seen_tasks.append(cmd), True)[1],
    )
    sess = InteractiveSession(console=Console(file=StringIO(), no_color=True), input_fn=lambda _: "n")
    sess.handle_line("summarize @quarterly_note.pdf")
    assert seen_tasks and str((ws_root / "pdf" / "quarterly_note.pdf").resolve()) in seen_tasks[0]

    # Watch only indexes locally — NEVER touches network/browser/upload/send
    notices: list[str] = []
    with patch("spark_cli.browser.session.BrowserSession", side_effect=AssertionError("Must not open browser!")):
        watcher = WorkspaceWatcher(ws_root, poll_interval_s=0.1, on_notice=notices.append)
        watcher._seen_snapshot = watcher._scan_snapshot()
        dropped = _make_plain_pdf(ws_root / "pdf" / "watched_doc.pdf", "Indexed by watch only")
        # Sensitive file follows index exclusion (name-only metadata, never content indexed)
        (ws_root / "docs" / ".env").write_text("SECRET_API_TOKEN=should_never_index", encoding="utf-8")
        fired = watcher.poll_once()
        assert fired == ["1 new file in pdf/"]
        assert notices == ["1 new file in pdf/"]

    with IndexStore() as store:
        assert store.get_file(str(dropped.resolve())) is not None
        rows = store._conn.execute("SELECT text FROM chunks_fts WHERE text LIKE '%SECRET_API_TOKEN%'").fetchall()
        assert rows == []

    # NL routing resolves "the paper in my spark folder", "use my pdf", and "upload the videos in my spark folder"
    from spark_cli.files.router import classify_local_route

    _make_two_col_paper_pdf(ws_root / "papers" / "my_conf_paper.pdf")
    r_p = classify_local_route("write my paper using the paper in my spark folder")
    assert r_p is not None and r_p["route"] == "paper_guided"
    assert "my_conf_paper.pdf" in str(r_p["ref"])

    r_u = classify_local_route("upload the videos in my spark folder")
    assert r_u is not None and r_u["route"] == "youtube_workspace_upload"

    # Dropping a video in videos/ never triggers auto-upload and still requires --made-for-kids + confirmation
    (ws_root / "videos" / "demo_clip.mp4").write_bytes(b"FAKE_MP4")
    yt = YouTubeUploadRecipe()
    with pytest.raises(ValueError, match="made-for-kids"):
        asyncio.run(yt.generate({"folder": "", "visibility": "private"}, provider=SimpleNamespace()))  # type: ignore[arg-type]

    # CLI status & init idempotency end-to-end
    res_init_cli = cli_runner.invoke(app, ["workspace", "init", "--path", str(ws_root), "--yes"])
    assert res_init_cli.exit_code == 0, res_init_cli.output
    assert "Created folders:" in res_init_cli.output
    res_status = cli_runner.invoke(app, ["workspace", "status"])
    assert res_status.exit_code == 0
    assert "papers/" in res_status.output
