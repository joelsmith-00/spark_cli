"""Tests for Stage 8I-2: search, ranking, filters, duplicates, folder summary, routing, and explain."""

from __future__ import annotations

import asyncio
from io import StringIO
import os
from pathlib import Path
import time
from typing import Any, Optional
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.session import BrowserSession
from spark_cli.chat.manager import ChatRunner
from spark_cli.chat.store import create_chat_state
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.files.router import classify_local_route, execute_local_route
from spark_cli.index.query import (
    SearchFilters,
    answer_file_question,
    check_index_health,
    explain_file,
    find_duplicates,
    folder_summary,
    recent_files,
    render_file_results,
    search,
)
from spark_cli.index.scanner import build_index
from spark_cli.index.store import IndexStore
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.paths import add_allowed_root
from spark_cli.ui.session import InteractiveSession

cli_runner = CliRunner()


class FakeQueryProvider(BaseProvider):
    """Deterministic fake provider for testing explain, ask-files, folder-summary, and top-20 embed rerank."""

    def __init__(self, reply: str = "Fake explanation citing the file.") -> None:
        self._reply = reply
        self.chat_calls: list[list[dict[str, Any]]] = []
        self.embed_calls: list[list[str]] = []

    @property
    def name(self) -> str:
        return "fake-query"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        self.chat_calls.append(messages)
        return self._reply

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        # Give deterministic vectors; second item slightly higher similarity if it mentions 'resume'
        vecs: list[list[float]] = []
        for idx, t in enumerate(texts):
            if idx == 0:
                vecs.append([1.0, 0.0, 0.0])
            elif "resume" in t.lower():
                vecs.append([0.95, 0.05, 0.0])
            else:
                vecs.append([0.2, 0.8, 0.0])
        return vecs


def _setup_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a small fake corpus inside an allowlisted directory and build the index."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()

    root = tmp_path / "files"
    docs = root / "Docs"
    vids = root / "Videos"
    docs.mkdir(parents=True, exist_ok=True)
    vids.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(root))

    (docs / "my_resume_2026.txt").write_text(
        "Curriculum vitae and work experience summary for software projects.",
        encoding="utf-8",
    )
    (docs / "semester_schedule.txt").write_text(
        "The exam timetable for Monday starts at 09:00 in Hall B.",
        encoding="utf-8",
    )
    (docs / "notes.md").write_text(
        "General study notes covering linear algebra and calculus.",
        encoding="utf-8",
    )

    # Duplicate pair with identical content
    dup_payload = b"DUPLICATE_BINARY_PAYLOAD_SAMPLE_12345" * 10
    (docs / "copy_one.bin").write_bytes(dup_payload)
    (vids / "copy_two.bin").write_bytes(dup_payload)

    # Videos of different sizes
    (vids / "small_clip.mp4").write_bytes(b"\x00" * 100)
    (vids / "big_lecture.mp4").write_bytes(b"\x00" * 5000)

    # Make notes.md older (20 days ago)
    old_ts = time.time() - (20 * 86400)
    os.utime(docs / "notes.md", (old_ts, old_ts))

    build_index([root], show_progress=False)
    return root


def test_ranking_sanity_and_top20_embed_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Search ranks filename/FTS5 hits sanely and only passes top-20 candidates to embedder."""
    root = _setup_corpus(tmp_path, monkeypatch)

    hits = search("resume")
    assert hits
    assert hits[0]["name"] == "my_resume_2026.txt"
    assert Path(hits[0]["path"]).is_absolute()

    content_hits = search("exam timetable")
    assert content_hits
    assert content_hits[0]["name"] == "semester_schedule.txt"
    assert "exam" in content_hits[0]["snippet"].lower()

    # Add 25 matching files so we can verify embed() receives <= 1 query + 20 candidates = 21 items
    bulk = root / "Bulk"
    bulk.mkdir(exist_ok=True)
    for i in range(25):
        (bulk / f"report_{i:02d}.txt").write_text(f"Project status report item {i}", encoding="utf-8")
    build_index([root], show_progress=False)

    fake_provider = FakeQueryProvider()
    reranked = search("report", SearchFilters(limit=25), provider=fake_provider, rerank=True)
    assert len(reranked) == 25
    assert len(fake_provider.embed_calls) == 1
    assert len(fake_provider.embed_calls[0]) == 21  # 1 query + top 20 candidates only


def test_date_size_filters_and_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify date filter, size sort/filter, kind/ext filter, and SHA-256 duplicate grouping."""
    root = _setup_corpus(tmp_path, monkeypatch)

    rec = recent_files(days=7)
    names_recent = {r["name"] for r in rec}
    assert "my_resume_2026.txt" in names_recent
    assert "notes.md" not in names_recent

    big_vids = search("", SearchFilters(kind="video", sort_by="size_desc"))
    assert len(big_vids) == 2
    assert big_vids[0]["name"] == "big_lecture.mp4"
    assert big_vids[0]["size"] > big_vids[1]["size"]

    min_filtered = search("", SearchFilters(min_size="1KB"))
    assert all(r["size"] >= 1024 for r in min_filtered)

    dups = find_duplicates()
    assert len(dups) == 1
    assert dups[0]["count"] == 2
    dup_names = {f["name"] for f in dups[0]["files"]}
    assert dup_names == {"copy_one.bin", "copy_two.bin"}

    # Scoped duplicate check inside Docs only finds 1 copy -> 0 duplicate groups
    assert find_duplicates(root / "Docs") == []


def test_folder_summary_and_missing_file_never_guesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Folder summary returns counts/sizes/newest/LLM description; missing file returns not found."""
    root = _setup_corpus(tmp_path, monkeypatch)
    fake = FakeQueryProvider(reply="Contains 2 video files and 1 binary copy.")

    summary = folder_summary(root / "Videos", provider=fake)
    assert summary["total_files"] == 3
    assert summary["counts_by_kind"]["video"] == 2
    assert summary["total_bytes"] > 5000
    assert len(summary["newest_files"]) == 3
    assert "video files" in summary["description"]

    ans = answer_file_question("nonexistent quantum unicorn blueprint xyz", provider=fake)
    assert ans["found"] is False
    assert ans["hits"] == []
    assert "no matching files" in ans["answer"].lower()
    assert "spark index build" in ans["answer"].lower()


def test_empty_and_stale_index_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty or >7-day-old index emits a clear warning suggesting `spark index build`."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    with IndexStore() as store:
        msg_empty = check_index_health(store)
        assert msg_empty is not None and "spark index build" in msg_empty

        # Insert a file and backdate last_built_at by 10 days
        store.upsert_file(
            path=str(tmp_path / "old.txt"),
            name="old.txt",
            ext=".txt",
            kind="document",
            size=10,
            created=100.0,
            modified=100.0,
            sha256="abc",
            indexed_at=time.time() - (10 * 86400),
            chunks=["hello"],
        )
        store.set_meta("last_built_at", str(time.time() - (10 * 86400)))
        msg_stale = check_index_health(store)
        assert msg_stale is not None and "older than 7 days" in msg_stale


def test_natural_language_routing_table_and_explain_fake_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All natural-language file questions route deterministically and explain cites full path."""
    root = _setup_corpus(tmp_path, monkeypatch)
    schedule_path = (root / "Docs" / "semester_schedule.txt").resolve()

    assert classify_local_route("where is my resume")["route"] == "index_where"
    assert classify_local_route("which file mentions exam timetable")["route"] == "index_ask"
    assert classify_local_route("what did I download today") == {
        "route": "index_recent",
        "days": 1,
        "ext": None,
        "folder": None,
    }
    assert classify_local_route("files changed this week")["days"] == 7
    assert classify_local_route("biggest videos")["kind"] == "video"
    assert classify_local_route("find duplicates")["route"] == "index_duplicates"
    assert classify_local_route(f"what's in {root / 'Docs'}")["route"] == "index_folder_summary"
    assert classify_local_route(f"explain {schedule_path}") == {
        "route": "index_explain",
        "target": str(schedule_path),
        "is_path": True,
    }

    fake = FakeQueryProvider(reply=f"This schedule lists exam times in Hall B ({schedule_path}).")
    buf = StringIO()
    out_console = Console(file=buf, force_terminal=False, no_color=True, width=140)

    res = explain_file(schedule_path, provider=fake)
    assert res["path"] == str(schedule_path)
    assert res["chunks_used"] == 1
    assert str(schedule_path) in res["explanation"]
    assert len(fake.chat_calls) == 1

    # Route execution with mocked open_path confirmation [y/n]
    opened_paths: list[Path] = []
    with patch("spark_cli.index.query.open_path", side_effect=lambda p: opened_paths.append(Path(p)) or Path(p)):
        ok = asyncio.run(
            execute_local_route(
                classify_local_route("where is my resume"),
                console=out_console,
                provider=fake,
                input_fn=lambda _prompt: "y",
            )
        )
    assert ok is True
    out_text = buf.getvalue()
    assert str((root / "Docs" / "my_resume_2026.txt").resolve()) in out_text
    assert opened_paths == [(root / "Docs").resolve()]


def test_cli_interactive_and_chat_where_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI commands, interactive session slash commands, and chat /where all print full paths."""
    root = _setup_corpus(tmp_path, monkeypatch)
    resume_path = str((root / "Docs" / "my_resume_2026.txt").resolve())
    schedule_path = str((root / "Docs" / "semester_schedule.txt").resolve())

    r_where = cli_runner.invoke(app, ["where", "resume"])
    assert r_where.exit_code == 0, r_where.output
    assert resume_path in r_where.output

    r_recent = cli_runner.invoke(app, ["recent", "--days", "7", "--ext", "txt"])
    assert r_recent.exit_code == 0, r_recent.output
    assert schedule_path in r_recent.output

    r_dup = cli_runner.invoke(app, ["duplicates"])
    assert r_dup.exit_code == 0, r_dup.output
    assert "copy_one.bin" in r_dup.output

    r_fsum = cli_runner.invoke(app, ["folder-summary", str(root / "Docs")])
    assert r_fsum.exit_code == 0, r_fsum.output
    assert "Folder Summary" in r_fsum.output

    # Interactive session slash command
    s_buf = StringIO()
    sess = InteractiveSession(console=Console(file=s_buf, force_terminal=False, no_color=True, width=140))
    assert sess.handle_line("/where resume") is True
    assert sess.handle_line("/recent --days 7") is True
    assert sess.handle_line("/duplicates") is True

    # Chat mode /where
    c_buf = StringIO()
    c_console = Console(file=c_buf, force_terminal=False, no_color=True, width=140)
    chat_runner = ChatRunner(
        state=create_chat_state(profile="default"),
        session=BrowserSession(config=SparkConfig()),
        provider=FakeQueryProvider(),
        config=SparkConfig(),
        console=c_console,
    )
    assert asyncio.run(chat_runner.handle_slash_command("/where resume")) is True
    assert resume_path in c_buf.getvalue()
