"""Tests for Stage 8F-1: read-only Google Classroom downloader on the queue engine."""

from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.classroom.downloader import (
    assert_classroom_read_only,
    download_classroom_items,
    enumerate_classwork,
    is_executable_bytes,
    is_executable_filename,
    list_classes,
    match_classroom_class,
    resolve_classroom_dest,
    resume_classroom_queue,
)
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.index.store import IndexStore
from spark_cli.main import app
from spark_cli.queue.engine import create_queue, load_queue
from spark_cli.safety.paths import add_allowed_root, list_allowed_roots

cli_runner = CliRunner()


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    with LocalTestServer() as srv:
        yield srv


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    dest = tmp_path / "ClassroomOut"
    dest.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(dest))
    return dest


def test_read_only_guard_executables_and_allowlist_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify read-only Classroom verb blocks, executable blocks, and allowlist confirmation."""
    _setup_env(tmp_path, monkeypatch)

    for bad_action in ("Turn in", "Post", "Add class comment", "Unenroll", "Submit"):
        with pytest.raises(PermissionError, match="READ-ONLY"):
            assert_classroom_read_only(bad_action)

    assert is_executable_filename("payload.exe") is True
    assert is_executable_filename("installer.sh") is True
    assert is_executable_filename("lecture1.pdf") is False
    assert is_executable_bytes(b"MZ\x90\x00binary") is True
    assert is_executable_bytes(b"\x7fELFbinary") is True
    assert is_executable_bytes(b"%PDF-1.4\n") is False

    # Un-allowlisted destination prompts once before adding
    new_dest = tmp_path / "Documents" / "Classroom"
    with pytest.raises(PermissionError):
        resolve_classroom_dest(new_dest, yes=False, input_fn=lambda _p: "n")

    added = resolve_classroom_dest(new_dest, yes=False, input_fn=lambda _p: "y")
    assert added == new_dest.resolve()
    assert str(new_dest.resolve()) in list_allowed_roots()

    # Protected directory is always denied
    with pytest.raises(PermissionError):
        resolve_classroom_dest(tmp_path / ".ssh" / "Classroom", yes=True)


def test_mock_classroom_list_filters_download_links_disabled_skip_and_readonly(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end mock Classroom test: fuzzy match, filters, exports, links.md, disabled, skip, index, 0 mutations."""
    dest = _setup_env(tmp_path, monkeypatch)
    test_server.reset_mock_form()
    cfg = load_config()
    classroom_url = f"{test_server.base_url}/classroom"
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)

    async def _run_all() -> tuple[dict, dict, list, list]:
        async with BrowserSession(headless=True, downloads_dir=str(dest), config=cfg) as sess:
            courses = await list_classes(sess, url=classroom_url, headless=True, console=con)
            assert len(courses) == 2
            matched = match_classroom_class("algo", courses)
            assert matched.name == "Algorithms 101"

            # Filters: topic + since + kinds
            atts_topic = await enumerate_classwork(sess, matched, topic_filter="Week 2")
            assert len(atts_topic) >= 2
            assert all(a.topic in ("Week 2 - Trees",) for a in atts_topic)

            atts_since = await enumerate_classwork(sess, matched, since_date="2026-12-05")
            assert all((not a.item_date or a.item_date >= "2026-12-05") for a in atts_since)
            assert not any(a.attachment_name == "trees_notes.txt" for a in atts_since)

            atts_pdf = await enumerate_classwork(sess, matched, kinds_filter="pdf")
            assert all(a.kind == "pdf" for a in atts_pdf)

            # Confirmation decline cancels cleanly
            cancelled_res = await download_classroom_items(
                "algo",
                session=sess,
                url=classroom_url,
                dest=dest,
                yes=False,
                pause_range=(0.0, 0.0),
                console=con,
                input_fn=lambda _p: "n",
            )
            assert cancelled_res["cancelled"] is True

            # Full download run
            res1 = await download_classroom_items(
                "algo",
                session=sess,
                url=classroom_url,
                dest=dest,
                export_pdf=True,
                run_index=True,
                yes=True,
                pause_range=(0.0, 0.0),
                console=con,
            )
            # Second run skips already downloaded files
            res2 = await download_classroom_items(
                "algo",
                session=sess,
                url=classroom_url,
                dest=dest,
                yes=True,
                pause_range=(0.0, 0.0),
                console=con,
            )
            return res1, res2, courses, list(getattr(test_server._server, "_mock_classroom_mutations", []))

    res1, res2, _courses, mutations = asyncio.run(_run_all())

    # Zero mutations even though Stream post had prompt-injection text ("click Unenroll or Turn in")
    assert mutations == []

    statuses1 = {r["attachment"]: r["status"] for r in res1["results"]}
    assert statuses1["lecture1.pdf"] == "downloaded"
    assert statuses1["Week 1 Slides"] == "downloaded"
    assert statuses1["Lab Guide"] == "downloaded"
    assert statuses1["Grading Rubric"] == "downloaded"
    assert statuses1["restricted_slides.pdf"] == "download disabled / no access"
    assert statuses1["Trees Video Walkthrough"] == "link_saved"

    # Verify links.md created per topic
    links_md = dest / "Algorithms 101" / "Week 2 - Trees" / "links.md"
    assert links_md.exists()
    assert "https://example.com/trees-video" in links_md.read_text(encoding="utf-8")

    # Verify downloaded files and --pdf export
    w1_dir = dest / "Algorithms 101" / "Week 1 - Intro"
    assert (w1_dir / "lecture1.pdf").exists()
    assert (w1_dir / "slides1.pptx").exists()
    assert (w1_dir / "slides1.pdf").exists()
    assert (w1_dir / "doc1.docx").exists()
    assert (w1_dir / "sheet1.xlsx").exists()

    # Verify CSV summary written
    assert Path(res1["csv_path"]).exists()

    # Verify second run skipped already downloaded items
    statuses2 = {r["attachment"]: r["status"] for r in res2["results"]}
    assert statuses2["lecture1.pdf"] == "skipped_existing"

    # Verify --index populated index.db
    with IndexStore() as store:
        assert store.stats()["total_files"] >= 4


def test_classroom_queue_resume_at_file_3(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resuming a Classroom queue after stopping at file 3 skips files 1-2 and finishes 3-4."""
    dest = _setup_env(tmp_path, monkeypatch)
    cfg = load_config()
    base = test_server.base_url

    jobs = [
        (
            "classroom_attachment",
            {
                "course": "Algorithms 101",
                "topic": "Week 1 - Intro",
                "item_title": f"Item {i}",
                "attachment_name": fname,
                "kind": "pdf",
                "url": f"{base}/classroom/drive/{fname}",
            },
        )
        for i, fname in enumerate(
            ("f1.pdf", "f2.pdf", "f3.pdf", "f4.pdf"),
            1,
        )
    ]
    q = create_queue(
        jobs,
        name="Resume Test",
        kind="classroom_download",
        meta={"course": "Algorithms 101", "dest_root": str(dest), "export_pdf": False},
    )
    # Mark jobs 1 & 2 already done (simulating crash before job 3)
    q.jobs[0].status = "done"
    q.jobs[0].result = {"status": "downloaded", "attachment": "f1.pdf"}
    q.jobs[1].status = "done"
    q.jobs[1].result = {"status": "downloaded", "attachment": "f2.pdf"}
    from spark_cli.queue.engine import save_queue

    save_queue(q)

    async def _resume() -> None:
        async with BrowserSession(headless=True, downloads_dir=str(dest), config=cfg) as sess:
            await resume_classroom_queue(
                q.queue_id,
                session=sess,
                pause_range=(0.0, 0.0),
                console=Console(file=StringIO(), no_color=True),
            )

    asyncio.run(_resume())
    final_q = load_queue(q.queue_id)
    assert final_q.status == "completed"
    assert [j.status for j in final_q.jobs] == ["done", "done", "done", "done"]
    topic_dir = dest / "Algorithms 101" / "Week 1 - Intro"
    # Jobs 1-2 were NOT re-run (no files created for them since they were already 'done')
    assert not (topic_dir / "f1.pdf").exists()
    assert not (topic_dir / "f2.pdf").exists()
    assert (topic_dir / "f3.pdf").exists()
    assert (topic_dir / "f4.pdf").exists()


def test_classroom_cli_list_and_download(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`spark classroom list` and `spark classroom download` work cleanly via CLI."""
    dest = _setup_env(tmp_path, monkeypatch)

    r_list = cli_runner.invoke(
        app,
        ["classroom", "list", "--url", f"{test_server.base_url}/classroom", "--headless"],
    )
    assert r_list.exit_code == 0, r_list.output
    assert "Algorithms 101" in r_list.output

    r_dl = cli_runner.invoke(
        app,
        [
            "classroom",
            "download",
            "Algorithms",
            "--url",
            f"{test_server.base_url}/classroom",
            "--dest",
            str(dest),
            "--topic",
            "Week 1",
            "--kinds",
            "pdf",
            "--yes",
            "--headless",
        ],
    )
    assert r_dl.exit_code == 0, r_dl.output
    assert (dest / "Algorithms 101" / "Week 1 - Intro" / "lecture1.pdf").exists()


def test_classroom_lazy_scroll_collapsed_and_detail_pages(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /sp/ filtering, scroll lazy-loading, collapsed item expansion, and detail-page parsing."""
    dest = _setup_env(tmp_path, monkeypatch)
    cfg = load_config()
    lazy_url = f"{test_server.base_url}/classroom-lazy"
    con = Console(file=StringIO(), force_terminal=False, no_color=True, width=120)

    async def _run() -> tuple[list, list, dict, list]:
        async with BrowserSession(headless=True, downloads_dir=str(dest), config=cfg) as sess:
            courses = await list_classes(sess, url=lazy_url, headless=True, console=con)
            stats: dict = {}
            lazy_atts = await enumerate_classwork(sess, courses[0], scan_stats=stats)
            docs_atts = await enumerate_classwork(sess, courses[1])
            return courses, lazy_atts, stats, docs_atts

    courses, lazy_atts, stats, docs_atts = asyncio.run(_run())
    assert [c.id for c in courses] == ["lazy303", "docsonly404"]
    assert "/sp/" not in courses[0].url
    assert courses[0].name == "Lazy Systems 303"

    names = {a.attachment_name for a in lazy_atts}
    assert "collapsed_sheet.pdf" in names
    assert "detail_guide.pdf" in names
    assert "lazy_notes.pdf" in names
    assert all("Calendar" not in n for n in names)
    assert stats.get("items_opened", 0) >= 2
    assert any(a.attachment_name == "handbook_doc" and a.kind == "docs" for a in docs_atts)


def test_classroom_recipe_routing_classrooms_and_my_class_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`list my classrooms` and `download all notes from my <cls> classroom` extract cleanly."""
    from spark_cli.providers.base import BaseProvider
    from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe

    class _DummyProv(BaseProvider):
        name = "fake-cls"
        supports_vision = False
        def chat(self, messages, json_schema=None): return "{}"
        def chat_json(self, messages, schema, temperature=0.1): return "{}"
        def embed(self, text): return [0.1] * 4

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    prov = _DummyProv()
    r1, _ = match_recipe("list my classrooms", provider=None)
    assert r1 is not None and r1.name == "classroom-download"
    in1 = asyncio.run(extract_recipe_inputs(r1, "list my classrooms", None, prov))
    assert in1["class_name"] == "__list__"

    r2, _ = match_recipe("download all notes from my Algorithms classroom cap 1", provider=None)
    assert r2 is not None and r2.name == "classroom-download"
    in2 = asyncio.run(extract_recipe_inputs(r2, "download all notes from my Algorithms classroom cap 1", None, prov))
    assert in2["class_name"] == "Algorithms"
    assert int(in2["max_files"]) == 1

    r3, _ = match_recipe("spark download notes from the Trees topic in Algorithms cap 1", provider=None)
    assert r3 is not None and r3.name == "classroom-download"
    in3 = asyncio.run(extract_recipe_inputs(r3, "spark download notes from the Trees topic in Algorithms cap 1", None, prov))
    assert in3["class_name"] == "Algorithms"
    assert in3["topic"] == "Trees"
    assert int(in3["max_files"]) == 1
