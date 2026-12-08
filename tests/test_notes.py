"""Tests for Stage 8F-2: class notes knowledge base (`add`, `ask`, `summarize`, `quiz`, `list`, `remove`)."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

from pptx import Presentation
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.classroom.notes import (
    CLASS_NOTES_COLLECTION,
    add_class_notes,
    ask_class_notes,
    list_class_notes,
    quiz_from_class_notes,
    remove_class_notes,
    summarize_notes,
)
from spark_cli.config import ensure_spark_home
from spark_cli.index.store import IndexStore
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.store import RAGStore
from spark_cli.safety.paths import add_allowed_root

cli_runner = CliRunner()


def _make_text_pdf_bytes(text: str) -> bytes:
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
    xp = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xp}\n%%EOF\n".encode())
    return bytes(buf)


class FakeNotesProvider(BaseProvider):
    """Deterministic fake provider for class_notes embeddings, Q&A, summary, and quiz JSON."""

    @property
    def name(self) -> str:
        return "fake-notes"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        user_msg = "\n".join(str(m.get("content", "")) for m in messages)
        if "dijkstra" in user_msg.lower():
            return "Dijkstra's algorithm finds shortest paths in weighted graphs with non-negative edges (cited from notes)."
        if "paging" in user_msg.lower():
            return "Virtual memory uses page tables for address translation (cited from OS notes)."
        return "Not in your notes."

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "key_points" in props:
            return json.dumps(
                {
                    "title": "Revision Summary: Graphs",
                    "overview": "Covers shortest path algorithms from class slides.",
                    "key_points": ["Dijkstra uses a priority queue", "Non-negative edge weights required"],
                    "takeaways": ["Review O(E log V) complexity"],
                }
            )
        if "questions" in props:
            return json.dumps(
                {
                    "title": "Graphs Quiz",
                    "description": "Quiz grounded in class notes",
                    "questions": [
                        {
                            "text": "Which constraint applies to Dijkstra's algorithm?",
                            "type": "multiple_choice",
                            "options": ["Non-negative edge weights", "Only trees", "Negative cycles", "No weights"],
                            "correct_answers": ["Non-negative edge weights"],
                            "points": 2,
                        },
                        {
                            "text": "What data structure accelerates Dijkstra?",
                            "type": "multiple_choice",
                            "options": ["Priority queue", "Stack", "Linked list", "Matrix"],
                            "correct_answers": ["Priority queue"],
                            "points": 2,
                        },
                    ],
                }
            )
        return "{}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "dijkstra" in low or "graph" in low or "shortest" in low:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif "paging" in low or "virtual memory" in low or "os" in low:
                vecs.append([0.0, 1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 1.0])
        return vecs


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    with LocalTestServer() as srv:
        yield srv


def _setup_notes_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()

    algo_dir = tmp_path / "Notes" / "Algorithms"
    os_dir = tmp_path / "Notes" / "OS"
    algo_dir.mkdir(parents=True, exist_ok=True)
    os_dir.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(tmp_path / "Notes"))

    (algo_dir / "graphs_lecture.pdf").write_bytes(
        _make_text_pdf_bytes("Dijkstra algorithm finds shortest paths using a priority queue on non-negative weights.")
    )

    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Virtual Memory & Paging"
    s1.notes_slide.notes_text_frame.text = "Paging maps virtual pages to physical frames."
    prs.save(str(os_dir / "memory_slides.pptx"))

    return algo_dir, os_dir


def test_notes_add_citations_not_in_notes_class_filter_and_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify confirmation before ingest, citations (path + page/slide), not-in-notes, class filter, and removal."""
    algo_dir, os_dir = _setup_notes_dirs(tmp_path, monkeypatch)
    fake = FakeNotesProvider()
    rag_store = RAGStore()

    # Declining confirmation cancels without ingesting
    declined = add_class_notes(algo_dir, class_name="Algorithms", yes=False, provider=fake, store=rag_store, input_fn=lambda _p: "n")
    assert declined["cancelled"] is True
    assert list_class_notes(store=rag_store) == []

    # Confirm ingest for two classes
    r_algo = add_class_notes(algo_dir, class_name="Algorithms", yes=True, provider=fake, store=rag_store)
    r_os = add_class_notes(os_dir, class_name="OS", yes=True, provider=fake, store=rag_store)
    assert r_algo["files"] == 1 and r_algo["chunks"] >= 1
    assert r_os["files"] == 1 and r_os["chunks"] >= 1

    # Stage 8I index was also updated
    with IndexStore() as idx:
        assert idx.stats()["total_files"] >= 2

    listed = {item["class_name"]: item for item in list_class_notes(store=rag_store)}
    assert set(listed.keys()) == {"Algorithms", "OS"}

    # Ask with citations (file path + page)
    ans_algo = ask_class_notes("How does Dijkstra find shortest paths?", class_name="Algorithms", provider=fake, store=rag_store)
    assert ans_algo["found"] is True
    assert "dijkstra" in ans_algo["answer"].lower()
    assert ans_algo["citations"][0]["source"].endswith("graphs_lecture.pdf")
    assert ans_algo["citations"][0]["location"] == "page 1"

    # Ask about slide content with OS class filter
    ans_os = ask_class_notes("Explain virtual memory paging", class_name="OS", provider=fake, store=rag_store)
    assert ans_os["found"] is True
    assert ans_os["citations"][0]["location"] == "slide 1"

    # Cross-class filter blocks unrelated class notes
    ans_wrong_class = ask_class_notes("How does Dijkstra find shortest paths?", class_name="OS", provider=fake, store=rag_store)
    assert ans_wrong_class["found"] is False
    assert "not in your notes" in ans_wrong_class["answer"].lower()

    # Unknown topic refuses to answer
    ans_missing = ask_class_notes("Explain quantum thermodynamics", provider=fake, store=rag_store)
    assert ans_missing["found"] is False
    assert "not in your notes" in ans_missing["answer"].lower()
    assert ans_missing["citations"] == []

    # Remove really deletes RAG entries for Algorithms while keeping OS
    deleted_cnt = remove_class_notes("Algorithms", store=rag_store)
    assert deleted_cnt >= 1
    remaining = [r["class_name"] for r in list_class_notes(store=rag_store)]
    assert remaining == ["OS"]
    col = rag_store.get_collection(CLASS_NOTES_COLLECTION)
    metas = col.get(include=["metadatas"])["metadatas"]
    assert all(m.get("class_name") != "Algorithms" for m in metas)


def test_notes_summarize_and_quiz_chaining_and_cli(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`notes summarize` writes .md/.docx; `notes quiz` chains into GoogleFormRecipe; CLI works."""
    algo_dir, _ = _setup_notes_dirs(tmp_path, monkeypatch)
    fake = FakeNotesProvider()
    rag_store = RAGStore()
    add_class_notes(algo_dir, class_name="Algorithms", yes=True, provider=fake, store=rag_store)

    # Summarize topic to .md and .docx
    sum_md = summarize_notes("Dijkstra", fmt="md", provider=fake, store=rag_store)
    assert Path(sum_md["output"]).exists()
    assert "priority queue" in Path(sum_md["output"]).read_text(encoding="utf-8").lower()

    sum_docx = summarize_notes(str(algo_dir / "graphs_lecture.pdf"), fmt="docx", provider=fake, store=rag_store)
    assert Path(sum_docx["output"]).exists()

    # Quiz chaining into GoogleFormRecipe on LocalTestServer
    test_server.reset_mock_form()
    quiz_res = asyncio.run(
        quiz_from_class_notes(
            "Dijkstra",
            questions=2,
            class_name="Algorithms",
            forms_url=f"{test_server.base_url}/forms/u/0/?hl=en",
            yes=True,
            yolo=True,
            headless=True,
            provider=fake,
            store=rag_store,
            console=Console(file=StringIO(), no_color=True),
        )
    )
    assert quiz_res["success"] is True, quiz_res.get("message")
    assert quiz_res["questions"] == 2
    assert any(p.endswith("graphs_lecture.pdf") for p in quiz_res["selected_files"])

    # CLI commands with mocked provider
    with patch("spark_cli.classroom.notes.get_provider", return_value=fake):
        r_list = cli_runner.invoke(app, ["notes", "list"])
        assert r_list.exit_code == 0
        assert "Algorithms" in r_list.output

        r_ask = cli_runner.invoke(app, ["notes", "ask", "How does Dijkstra work?"])
        assert r_ask.exit_code == 0
        assert "graphs_lecture.pdf" in r_ask.output

        r_rm = cli_runner.invoke(app, ["notes", "remove", "Algorithms"])
        assert r_rm.exit_code == 0
        assert "Removed" in r_rm.output
