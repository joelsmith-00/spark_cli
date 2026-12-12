"""Grounded analysis, map-reduce, citations, self-check pruning, and timeout tests (Stage 14C)."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator, Optional

import pytest
from rich.console import Console

from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.classroom.notes import add_class_notes, ask_class_notes, summarize_notes
from spark_cli.config import SparkConfig, ensure_spark_home, load_config
from spark_cli.index.scanner import build_index
from spark_cli.index.store import IndexStore
from spark_cli.index.query import answer_file_question, explain_file
from spark_cli.mail.reader import open_and_explain_mail
from spark_cli.office.recipes import SummarizeDocumentRecipe
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.grounded import (
    GroundedSource,
    analyze_grounded_qa,
    analyze_grounded_summary,
)
from spark_cli.rag.store import RAGStore
from spark_cli.recipes.page_summarizer import PageSummarizerRecipe
from spark_cli.safety.paths import add_allowed_root


class LyingAndFastProvider(BaseProvider):
    """Fake provider that injects both planted facts and fabricated hallucinations to test pruning."""

    def __init__(
        self,
        *,
        role_label: str = "main",
        qa_answer: str = "",
        summary_bullets: Optional[list[str]] = None,
        summary_overview: str = "",
        unsupported_from_self_check: Optional[list[str]] = None,
        sleep_s: float = 0.0,
    ) -> None:
        self._role_label = role_label
        self._qa_answer = qa_answer
        self._summary_bullets = list(summary_bullets or [])
        self._summary_overview = summary_overview
        self._unsupported = list(unsupported_from_self_check or [])
        self._sleep_s = sleep_s
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return f"scripted-{self._role_label}"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        if self._sleep_s > 0:
            time.sleep(self._sleep_s)
        self.calls.append({"messages": messages, "schema": json_schema})
        if json_schema:
            return self.chat_json(messages, json_schema)
        return self._qa_answer

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        if self._sleep_s > 0:
            time.sleep(self._sleep_s)
        self.calls.append({"messages": messages, "schema": schema, "temperature": temperature})
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}

        # Self-check schema
        if "supported" in props and "unsupported" in props:
            return json.dumps({"supported": [], "unsupported": self._unsupported})

        # Map schema
        if "facts" in props and "not_relevant" in props:
            user_txt = messages[-1]["content"]
            first_line = user_txt.splitlines()[-1][:140]
            return json.dumps({"facts": [first_line], "not_relevant": False})

        # Summary schema (grounded module & office recipe)
        if "overview" in props and ("bullets" in props or "key_points" in props):
            return json.dumps(
                {
                    "title": "Grounded Summary",
                    "overview": self._summary_overview or "Overview based on source.",
                    "bullets": self._summary_bullets,
                    "key_points": self._summary_bullets,
                    "takeaways": [],
                    "citations": [],
                }
            )

        # PageSummarizer schema
        if "bullets" in props and "takeaway" in props:
            return json.dumps(
                {
                    "bullets": self._summary_bullets,
                    "takeaway": self._summary_overview or "Planted takeaway.",
                }
            )

        # Email explain schema
        if "what_it_says" in props:
            return json.dumps(
                {
                    "what_it_says": self._qa_answer,
                    "required_from_user": [],
                    "deadlines": [],
                }
            )

        # QA schema
        if "answer" in props:
            return json.dumps({"answer": self._qa_answer, "citations": []})

        return "{}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.01] * 8
            low = t.lower()
            v[0] = 0.9 if ("cobalt" in low or "turbine" in low or "exam" in low) else 0.1
            out.append(v)
        return out


@pytest.fixture
def test_server() -> Iterator[LocalTestServer]:
    with LocalTestServer() as srv:
        yield srv


def test_grounded_engine_map_reduce_self_check_refusal_and_timeout() -> None:
    """Verify map-reduce on fast_provider, self-check claim removal, refusal, and timeout fallback."""
    long_text = (
        ("Cobalt Reactor 7 outputs 420 kilowatts at Site Alpha. " * 45)
        + "\n"
        + ("Maintenance window occurs every Friday at 18:00 UTC. " * 20)
    )
    src = GroundedSource(label="reactor_spec.txt", location="chunked", text=long_text)
    main_p = LyingAndFastProvider(
        role_label="main",
        qa_answer=(
            "Cobalt Reactor 7 outputs 420 kilowatts at Site Alpha. "
            "ZetaCorp funded $99 million for Mars Operations."
        ),
    )
    fast_p = LyingAndFastProvider(role_label="fast")
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)

    res = analyze_grounded_qa(
        "What is Cobalt Reactor 7's output?",
        [src],
        main_provider=main_p,
        fast_provider=fast_p,
        chunk_size=600,
        console=con,
        run_llm_self_check=True,
    )
    assert res.grounded is True
    assert "420 kilowatts" in res.answer
    assert "ZetaCorp" not in res.answer
    assert "99 million" not in res.answer
    assert any("ZetaCorp" in c for c in res.removed_claims)
    assert "[reactor_spec.txt (chunked)]" in res.citations
    assert len(fast_p.calls) >= 2  # map + self-check ran on fast provider
    assert any(t["step"].startswith("map_") for t in res.step_timings)
    assert "[Map " in buf.getvalue()

    # Refusal when model ONLY produces unsupported claims
    all_fake_p = LyingAndFastProvider(
        role_label="main",
        qa_answer="ZetaCorp signed a $500 million contract on Mercury.",
    )
    res_refused = analyze_grounded_qa(
        "Who signed the Mercury contract?",
        [src],
        main_provider=all_fake_p,
        fast_provider=fast_p,
        chunk_size=12000,
        run_llm_self_check=False,
    )
    assert res_refused.grounded is False
    assert "not found in the source" in res_refused.answer.lower()

    # Timeout gracefully returns partial result instead of hanging
    slow_fast = LyingAndFastProvider(role_label="fast", sleep_s=0.35)
    res_timeout = analyze_grounded_summary(
        [src],
        title="Reactor Summary",
        main_provider=main_p,
        fast_provider=slow_fast,
        chunk_size=600,
        chunk_timeout_s=0.05,
        console=con,
    )
    assert res_timeout.partial is True
    assert any(t["status"] == "timeout" for t in res_timeout.step_timings)


def test_all_six_analysis_features_grounded_with_planted_facts(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test page-summarizer, summarize-document, gmail explain, explain_file, ask_files, and notes."""
    monkeypatch.setenv(
        "PLAYWRIGHT_BROWSERS_PATH",
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or str(Path.home() / ".cache" / "ms-playwright"),
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    docs_dir = (tmp_path / "docs").resolve()
    docs_dir.mkdir(parents=True, exist_ok=True)
    add_allowed_root(docs_dir)

    planted_file = docs_dir / "cobalt_handbook.txt"
    planted_file.write_text(
        "Cobalt Turbine Model B9 operates at 315 Kelvin under Test Person supervision.\n"
        "Emergency shutoff valve Code 774 is located in Bay West.\n",
        encoding="utf-8",
    )

    # 1 & 2: index explain_file + answer_file_question
    store = IndexStore(db_path=tmp_path / ".spark" / "index.db")
    try:
        build_index([docs_dir], store=store)
        lying_main = LyingAndFastProvider(
            role_label="main",
            qa_answer=(
                f"Cobalt Turbine Model B9 operates at 315 Kelvin ({planted_file}). "
                "Orion Labs added $88 million in funding."
            ),
        )
        exp = explain_file(
            planted_file,
            provider=lying_main,
            fast_provider=LyingAndFastProvider(role_label="fast"),
            store=store,
        )
        assert exp["grounded"] is True
        assert "315 Kelvin" in exp["explanation"]
        assert "Orion Labs" not in exp["explanation"]
        assert str(planted_file) in exp["explanation"]

        qa = answer_file_question(
            "What temperature does Cobalt Turbine Model B9 run at?",
            provider=lying_main,
            fast_provider=LyingAndFastProvider(role_label="fast"),
            store=store,
        )
        assert qa["found"] is True
        assert "315 Kelvin" in qa["answer"]
        assert "Orion Labs" not in qa["answer"]
        assert qa["citations"]

        # Question whose answer is hallucinated only -> refused
        all_hallucinated = LyingAndFastProvider(
            role_label="main",
            qa_answer="Hyperion Dynamics built 99 towers in Atlantis.",
        )
        qa_missing = answer_file_question(
            "Cobalt Turbine",
            provider=all_hallucinated,
            fast_provider=LyingAndFastProvider(role_label="fast"),
            store=store,
        )
        assert qa_missing["grounded"] is False
        assert "not found in the source" in qa_missing["answer"].lower()
    finally:
        store.close()

    # 3: SummarizeDocumentRecipe
    rec = SummarizeDocumentRecipe()
    doc_prov = LyingAndFastProvider(
        role_label="main",
        summary_overview="Cobalt Turbine Model B9 runs at 315 Kelvin.",
        summary_bullets=[
            "Emergency shutoff valve Code 774 sits in Bay West.",
            "ZetaCorp built 500 helicopters in Antarctica.",
        ],
    )
    out_summary = docs_dir / "cobalt-sum.md"
    spec = asyncio.run(
        rec.generate(
            {
                "file": str(planted_file),
                "format": "md",
                "out": str(out_summary),
                "yes": True,
                "_confirm_resolved": False,
            },
            doc_prov,
        )
    )
    assert "315 Kelvin" in spec["overview"]
    assert any("Code 774" in kp for kp in spec["key_points"])
    assert not any("ZetaCorp" in kp for kp in spec["key_points"])
    assert "cobalt_handbook.txt" in spec["markdown"]

    # 4 & 5: Class notes ask & summarize
    notes_dir = docs_dir / "CS101"
    notes_dir.mkdir(parents=True, exist_ok=True)
    add_allowed_root(notes_dir)
    note_file = notes_dir / "lecture_notes.txt"
    note_file.write_text(
        "Lecture 4 covers Binary Heaps with O(log n) insertion complexity and array index 1 root.\n",
        encoding="utf-8",
    )
    rag_store = RAGStore()
    notes_prov = LyingAndFastProvider(
        role_label="main",
        qa_answer=(
            f"Binary Heaps support insertion complexity O(log n) ({note_file.name}). "
            "Professor Phantom invented 999 qubits in Berlin."
        ),
        summary_overview="Binary Heaps use array index 1 root.",
        summary_bullets=[
            "Binary Heaps maintain O(log n) insertion.",
            "Dracula Industries paid $400 for nothing.",
        ],
    )
    add_class_notes(notes_dir, class_name="CS101", provider=notes_prov, store=rag_store, yes=True)
    notes_ans = ask_class_notes(
        "What is the insertion complexity of Binary Heaps?",
        class_name="CS101",
        provider=notes_prov,
        fast_provider=LyingAndFastProvider(role_label="fast"),
        store=rag_store,
    )
    assert notes_ans["found"] is True
    assert "Binary Heaps" in notes_ans["answer"]
    assert "Professor Phantom" not in notes_ans["answer"]
    assert notes_ans["citations"]

    bad_notes_prov = LyingAndFastProvider(
        role_label="main",
        qa_answer="Mars Station operates 88 shuttles under Admiral Nova.",
    )
    notes_refused = ask_class_notes(
        "Binary Heaps",
        class_name="CS101",
        provider=bad_notes_prov,
        fast_provider=LyingAndFastProvider(role_label="fast"),
        store=rag_store,
    )
    assert notes_refused["found"] is False
    assert "not in your notes" in notes_refused["answer"].lower()

    sum_res = summarize_notes(
        str(note_file),
        fmt="md",
        out=str(docs_dir / "notes-rev.md"),
        provider=notes_prov,
        fast_provider=LyingAndFastProvider(role_label="fast"),
        store=rag_store,
    )
    md_notes = Path(sum_res["output"]).read_text(encoding="utf-8")
    assert "Binary Heaps" in md_notes
    assert "Dracula Industries" not in md_notes

    # 6 & 7: Browser-backed PageSummarizerRecipe + open_and_explain_mail
    cfg = SparkConfig(headless=True, safe_mode=True)
    page_prov = LyingAndFastProvider(
        role_label="main",
        summary_overview="Spark CLI local test portal renders test controls cleanly.",
        summary_bullets=[
            "Local test page provides interactive form controls.",
            "CyberMoon Corp launched 777 satellites on Jupiter.",
        ],
    )
    mail_prov = LyingAndFastProvider(
        role_label="main",
        qa_answer=(
            "The Academic Office published the exam timetable due 10 December 2026. "
            "ZetaCorp wired $750 to Tokyo."
        ),
    )

    async def _run_browser_checks() -> tuple[Any, dict[str, Any]]:
        async with BrowserSession(profile="ground_t", headless=True, channel="chromium") as sess:
            await sess.start()
            ps = PageSummarizerRecipe()
            ps_res = await ps.execute(
                {"url": f"{test_server.base_url}/"},
                sess,
                Console(file=StringIO(), no_color=True),
                provider=page_prov,
                config=cfg,
                context={"yolo": True},
            )
            mail_exp = await open_and_explain_mail(
                sess,
                1,
                url=f"{test_server.base_url}/mail",
                provider=mail_prov,
                fast_provider=LyingAndFastProvider(role_label="fast"),
                headless=True,
                console=Console(file=StringIO(), no_color=True),
            )
            return ps_res, mail_exp

    ps_res, mail_exp = asyncio.run(_run_browser_checks())
    assert ps_res.success is True
    ps_md = Path(ps_res.files[0]).read_text(encoding="utf-8")
    assert "CyberMoon Corp" not in ps_md
    assert "Citation:" in ps_md

    assert "exam timetable" in mail_exp["what_it_says"].lower()
    assert "ZetaCorp" not in mail_exp["what_it_says"]
    assert mail_exp["citations"] == ["[Mail #1]"]


@pytest.mark.live
def test_live_grounded_analysis_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real Ollama smoke test ensuring grounded analysis extracts planted facts without inventing claims."""
    if os.environ.get("SPARK_LIVE_TEST", "").strip() != "1":
        pytest.skip("Set SPARK_LIVE_TEST=1 to run live Ollama grounded smoke test")

    from spark_cli.providers.factory import get_provider

    cfg = load_config()
    provider = get_provider(cfg)
    src = GroundedSource(
        label="policy_memo.txt",
        location="page 1",
        text=(
            "Facility Gate 9 opens at 06:30 UTC daily and closes at 21:00 UTC.\n"
            "Badge color Indigo is required for visitors in Building Cedar.\n"
        ),
    )
    res = analyze_grounded_qa(
        "When does Facility Gate 9 open and what badge color is required?",
        [src],
        main_provider=provider,
        chunk_timeout_s=60.0,
    )
    assert res.grounded is True
    assert "06:30" in res.answer or "indigo" in res.answer.lower()
