"""Fast offline smoke diagnostic (`spark selftest`) verifying core subsystems cleanly (Stage 10B)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Literal, Optional

import httpx
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.table import Table

from spark_cli.agent.actions import ClickAction, TypeAction
from spark_cli.agent.executor import execute
from spark_cli.agent.snapshot import Snapshot, SnapshotElement, take_snapshot
from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.index.scanner import build_index
from spark_cli.index.store import IndexStore
from spark_cli.index.query import search as index_search
from spark_cli.office.pptx import build_deck, read_pptx
from spark_cli.office.word import read_docx, replace_docx_text
from spark_cli.queue.engine import Job, create_queue, load_queue, run_queue
from spark_cli.safety.paths import add_allowed_root, remove_allowed_root
from spark_cli.safety.risk import RiskLevel, classify
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

CheckStatus = Literal["PASS", "WARN", "FAIL"]


class SelftestCheckResult(BaseModel):
    """Result for a single selftest subsystem probe."""

    name: str
    status: CheckStatus
    duration_s: float
    details: str


class SelftestReport(BaseModel):
    """Aggregate report produced by ``run_selftest``."""

    passed: bool
    checks: list[SelftestCheckResult] = Field(default_factory=list)
    total_duration_s: float = 0.0


def _check_config_and_layout() -> tuple[CheckStatus, str]:
    cfg = load_config()
    ensure_spark_home()
    home = get_spark_home()
    missing = [sub for sub in SparkConfig.REQUIRED_SUBDIRECTORIES if not (home / sub).is_dir()]
    if missing:
        return "FAIL", f"Missing ~/.spark subdirs: {', '.join(missing)}"
    return "PASS", f"model={cfg.model}, safety={cfg.safety_mode}, dirs={len(SparkConfig.REQUIRED_SUBDIRECTORIES)}"


def _check_safety_classifier() -> tuple[CheckStatus, str]:
    snap = Snapshot(
        title="Selftest Form",
        url="https://example.test/form",
        elements=[
            SnapshotElement(id=1, tag="button", role="button", label="Next Page"),
            SnapshotElement(id=2, tag="input", role="input", input_type="file", label="Upload PDF"),
            SnapshotElement(id=3, tag="button", role="button", label="Delete Account"),
            SnapshotElement(id=4, tag="input", role="textbox", input_type="password", label="Password"),
        ],
    )
    cases = (
        (ClickAction(id=1), RiskLevel.SAFE),
        (ClickAction(id=2), RiskLevel.CAUTION),
        (ClickAction(id=3), RiskLevel.DANGEROUS),
        (TypeAction(id=4, text="x"), RiskLevel.BLOCKED),
    )
    for act, expected in cases:
        actual = classify(act, snapshot=snap, url=snap.url).level
        if actual != expected:
            return "FAIL", f"Classifier mismatch for {act.action}: expected {expected.value}, got {actual.value}"
    return "PASS", f"Verified {len(cases)} safety rules cleanly"


async def _check_browser_snapshot_and_execute(cfg: SparkConfig) -> tuple[CheckStatus, str]:
    with LocalTestServer() as srv:
        async with BrowserSession(
            profile="__selftest__",
            headless=True,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            await sess.goto(f"{srv.base_url}/form")
            snap = await take_snapshot(sess.page)
            if not snap.elements:
                return "FAIL", "Empty snapshot on mock /form page"
            name_el = next((e for e in snap.elements if e.role == "textbox"), None)
            if name_el is None:
                return "FAIL", "No textbox element found in snapshot"
            res = await execute(TypeAction(id=name_el.id, text="Selftest User", clear=True, submit=False), sess, snap)
            if not res.ok:
                return "FAIL", f"Execute TypeAction failed: {res.message}"
            return "PASS", f"Snapshot ({len(snap.elements)} elements) + TypeAction succeeded"


async def _check_queue_engine() -> tuple[CheckStatus, str]:
    q = create_queue(
        [Job(id="self_1", kind="selftest", payload={"name": "smoke"})],
        name="selftest-smoke",
        kind="selftest",
        max_retries=0,
    )
    q_dir = get_spark_home() / "queues" / q.queue_id

    async def worker(job: Job, _q: Any) -> dict[str, Any]:
        return {"ok": True, "id": job.id}

    try:
        finished = await run_queue(q.queue_id, worker)
        loaded = load_queue(q.queue_id)
        if finished.counts()["done"] != 1 or loaded.status != "completed":
            return "FAIL", f"Queue ended with status={loaded.status}"
        return "PASS", "1 job queued, persisted, and completed"
    finally:
        import shutil

        shutil.rmtree(q_dir, ignore_errors=True)


def _check_index_temp(cfg: SparkConfig) -> tuple[CheckStatus, str]:
    with tempfile.TemporaryDirectory(prefix="spark_self_idx_") as td:
        root = Path(td)
        sample = root / "selftest_note.txt"
        sample.write_text("Spark selftest searchable keyword xylophone99.\n", encoding="utf-8")
        db_file = root / "selftest_index.db"
        add_allowed_root(str(root))
        try:
            with IndexStore(db_file) as store:
                build_res = build_index([root], store=store, config=cfg, show_progress=False)
                hits = index_search("xylophone99", store=store, rerank=False)
            if build_res.scanned < 1 or not hits:
                return "FAIL", "Index scan or search returned 0 hits"
            return "PASS", f"Indexed {build_res.scanned} file(s), matched {len(hits)} hit"
        finally:
            try:
                remove_allowed_root(str(root))
            except Exception:
                pass


def _check_office_tools() -> tuple[CheckStatus, str]:
    from docx import Document

    with tempfile.TemporaryDirectory(prefix="spark_self_off_") as td:
        root = Path(td)
        add_allowed_root(str(root))
        try:
            docx_in = root / "sample.docx"
            doc = Document()
            doc.add_paragraph("Selftest Alpha Paragraph")
            doc.save(str(docx_in))
            rep_res = replace_docx_text(docx_in, "Alpha", "Beta")
            read_back = read_docx(rep_res["output"])
            if not any("Beta" in str(p) for p in read_back.get("paragraphs", [])):
                return "FAIL", "Word replacement verification failed"

            pptx_out = root / "deck.pptx"
            build_deck(
                {"title": "Selftest Deck", "slides": [{"title": "S1", "bullets": ["Item A"]}]},
                out=pptx_out,
            )
            p_info = read_pptx(pptx_out)
            if p_info.get("slide_count", 0) < 2:
                return "FAIL", "PowerPoint build/read verification failed"
            return "PASS", "Word replace + PowerPoint build/read verified"
        finally:
            try:
                remove_allowed_root(str(root))
            except Exception:
                pass


def _check_ollama_connection(cfg: SparkConfig) -> tuple[CheckStatus, str]:
    try:
        resp = httpx.get(f"{cfg.ollama_host.rstrip('/')}/api/tags", timeout=2.0)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            return "PASS", f"Online ({len(models)} model(s) at {cfg.ollama_host})"
        return "WARN", f"Ollama returned HTTP {resp.status_code} (offline tests still pass)"
    except Exception:
        return "WARN", f"Ollama unreachable at {cfg.ollama_host} (run: ollama serve)"


async def run_selftest(
    *,
    config: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
    checks_override: Optional[dict[str, Callable[[], Any]]] = None,
) -> SelftestReport:
    """Execute Spark's fast offline diagnostic suite and render a Rich PASS/WARN/FAIL table."""
    ui = console or create_console()
    cfg = config or load_config()
    overrides = checks_override or {}
    t_start = time.monotonic()

    steps: list[tuple[str, Callable[[], Any], bool]] = [
        ("Config & ~/.spark Layout", _check_config_and_layout, False),
        ("Safety Classifier", _check_safety_classifier, False),
        ("Browser, Snapshot & Execute", lambda: _check_browser_snapshot_and_execute(cfg), True),
        ("Queue Engine", _check_queue_engine, True),
        ("File Index (FTS5)", lambda: _check_index_temp(cfg), False),
        ("Office Tools (Word/PPTX)", _check_office_tools, False),
        ("Ollama Connection", lambda: _check_ollama_connection(cfg), False),
    ]

    results: list[SelftestCheckResult] = []
    for name, fn, is_async in steps:
        t0 = time.monotonic()
        target_fn = overrides.get(name, fn)
        try:
            outcome = target_fn()
            if asyncio.iscoroutine(outcome):
                status, detail = await outcome
            elif is_async and name not in overrides:
                status, detail = await outcome
            else:
                status, detail = outcome
        except Exception as exc:
            status, detail = "FAIL", f"{exc.__class__.__name__}: {exc}"
        results.append(
            SelftestCheckResult(
                name=name,
                status=status,
                duration_s=round(time.monotonic() - t0, 3),
                details=str(detail),
            )
        )

    total_s = round(time.monotonic() - t_start, 3)
    passed = not any(r.status == "FAIL" for r in results)

    table = Table(
        title="Spark CLI Offline Selftest",
        box=box.ROUNDED,
        header_style=f"bold {CYAN}",
        border_style=PURPLE,
    )
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center", width=8)
    table.add_column("Time", justify="right", width=7)
    table.add_column("Details")

    for r in results:
        color = GREEN if r.status == "PASS" else (YELLOW if r.status == "WARN" else RED)
        table.add_row(r.name, f"[{color}]{r.status}[/]", f"{r.duration_s:.2f}s", r.details)
    ui.print(table)

    return SelftestReport(passed=passed, checks=results, total_duration_s=total_s)
