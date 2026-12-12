"""End-to-end one-by-one live & offline feature verification (`spark verify-all` / `/verify`)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import (
    SparkConfig,
    ensure_spark_home,
    get_spark_home,
    load_config,
)
from spark_cli.safety.paths import add_allowed_root, remove_allowed_root
from spark_cli.safety.secrets import redact_secrets
from spark_cli.status import (
    DEFAULT_STATUS_TIMEOUT_S,
    LIVE_PROBE_URLS,
    _classify_live_page,
    collect_offline_status,
    save_cached_status_report,
)
from spark_cli.ui.theme import BLUE, CYAN, DIM_GRAY, GREEN, ORANGE, RED, YELLOW, create_console

VerifyOutcome = Literal["PASS", "FAIL", "SKIPPED", "MANUAL", "NEEDS_HUMAN"]

DEFAULT_VERIFY_TIMEOUT_S: float = 180.0
DEFAULT_VERIFY_ATTEMPTS: int = 2
GMAIL_SEND_MANUAL_CMD: str = "SPARK_LIVE_TEST=1 SPARK_TEST_EMAIL=<my address> spark mail send-files --test"


@dataclass(frozen=True)
class VerifyCheckSpec:
    """Definition of one ordered verification step in `spark verify-all`."""

    num: int
    id: str
    title: str
    status_id: Optional[str]
    will_open_or_create: str
    cleanup_note: str
    aliases: tuple[str, ...] = ()


VERIFY_CHECKS: tuple[VerifyCheckSpec, ...] = (
    VerifyCheckSpec(
        num=1,
        id="local-model",
        title="Local model (Ollama)",
        status_id="local-model",
        will_open_or_create="Ping Ollama & run 1-sentence prompt on main model (+ fast_model if set)",
        cleanup_note="None",
        aliases=("ollama", "model", "llm"),
    ),
    VerifyCheckSpec(
        num=2,
        id="browser-agent",
        title="Browser + agent loop",
        status_id="browser-engine",
        will_open_or_create="Open local mock /form page in Chromium & complete small task",
        cleanup_note="Local server & browser closed automatically",
        aliases=("browser", "agent"),
    ),
    VerifyCheckSpec(
        num=3,
        id="page-summarizer",
        title="Page summarizer",
        status_id=None,
        will_open_or_create="Read-only summarize https://example.com -> temp verify markdown",
        cleanup_note="Temp summary deleted or listed",
        aliases=("summarizer", "summarize"),
    ),
    VerifyCheckSpec(
        num=4,
        id="google-session",
        title="Google session",
        status_id="google-session",
        will_open_or_create="Open Google Forms home read-only & confirm signed in",
        cleanup_note="None",
        aliases=("session", "google"),
    ),
    VerifyCheckSpec(
        num=5,
        id="google-form",
        title="Google Form (REAL create)",
        status_id="google-forms",
        will_open_or_create="Create 'Spark Test - Form <timestamp>' (3 short-answer Qs) & check preview",
        cleanup_note="Delete test form from Google Forms afterwards (link listed)",
        aliases=("form", "forms", "google-forms"),
    ),
    VerifyCheckSpec(
        num=6,
        id="google-docs",
        title="Google Doc letter (REAL create)",
        status_id="google-docs",
        will_open_or_create="Create 'Spark Test - Letter <timestamp>' (fake data), export .docx + .pdf",
        cleanup_note="Delete test Google Doc & exported files (listed)",
        aliases=("google-doc", "docs", "doc", "letter"),
    ),
    VerifyCheckSpec(
        num=7,
        id="classroom",
        title="Classroom (REAL read-only)",
        status_id="classroom-downloader",
        will_open_or_create="List classes & download ONE small PDF (<5MB) into ~/Documents/Classroom/_verify/",
        cleanup_note="Delete downloaded _verify PDF afterwards (listed)",
        aliases=("class", "classroom-downloader"),
    ),
    VerifyCheckSpec(
        num=8,
        id="gmail-read",
        title="Gmail read (REAL read-only)",
        status_id="gmail-read",
        will_open_or_create="Search newer_than:7d (<=3 items) & explain 1st email in terminal only (marks read)",
        cleanup_note="Nothing stored in RAG/logs/status",
        aliases=("gmail", "mail"),
    ),
    VerifyCheckSpec(
        num=9,
        id="youtube-studio",
        title="YouTube Studio (read-only)",
        status_id="youtube-upload",
        will_open_or_create="Load YouTube Studio read-only & verify signed in (NO upload)",
        cleanup_note="None",
        aliases=("youtube", "studio", "youtube-upload"),
    ),
    VerifyCheckSpec(
        num=10,
        id="file-index",
        title="File index",
        status_id="file-index",
        will_open_or_create="Create temp fake files, build index, run where / recent / duplicates",
        cleanup_note="Temp dir cleaned automatically",
        aliases=("index", "files"),
    ),
    VerifyCheckSpec(
        num=11,
        id="office-pdf",
        title="Office, PDF & doc-from-reference",
        status_id="office-tools",
        will_open_or_create="Generate fake Word/Excel/PPTX/PDF & run doc-from-reference in temp dir",
        cleanup_note="Temp dir cleaned automatically",
        aliases=("office", "pdf", "doc-from-reference"),
    ),
    VerifyCheckSpec(
        num=12,
        id="safety",
        title="Safety system",
        status_id="safety-system",
        will_open_or_create="Run safety classifier matrix & verify password field BLOCKED refusal",
        cleanup_note="None",
        aliases=("safe", "safety-system"),
    ),
    VerifyCheckSpec(
        num=13,
        id="queue-engine",
        title="Queue engine",
        status_id="queue-engine",
        will_open_or_create="Run 3-job fake queue with simulated crash & resume",
        cleanup_note="Temp queue cleaned automatically",
        aliases=("queue",),
    ),
    VerifyCheckSpec(
        num=14,
        id="chat-mode",
        title="Chat mode",
        status_id=None,
        will_open_or_create="Scripted 2-turn chat session against local mock page",
        cleanup_note="Browser closed automatically",
        aliases=("chat",),
    ),
    VerifyCheckSpec(
        num=15,
        id="scheduler",
        title="Scheduler",
        status_id="scheduler",
        will_open_or_create="Add temp schedule, run-now on local mock page, remove it (no cron installed)",
        cleanup_note="Schedule entry removed automatically",
        aliases=("schedule",),
    ),
    VerifyCheckSpec(
        num=16,
        id="gmail-send",
        title="Gmail send (manual only)",
        status_id="gmail-send",
        will_open_or_create="NEVER auto-run: mark MANUAL & print self-test command",
        cleanup_note="N/A",
        aliases=("send", "mail-send"),
    ),
    VerifyCheckSpec(
        num=17,
        id="jobs-mock",
        title="Background jobs (mock pages)",
        status_id=None,
        will_open_or_create="Run 2+1 background jobs on local mock pages, test RAM/pool cap, model queue waits, /jobs, & STOP",
        cleanup_note="Temp jobs.json & STOP file cleaned",
        aliases=("bg-mock", "jobs"),
    ),
    VerifyCheckSpec(
        num=18,
        id="jobs-real",
        title="Background jobs (REAL read-only)",
        status_id=None,
        will_open_or_create="Run 2 parallel page-summarizer jobs on example.com & example.org (read-only)",
        cleanup_note="Temp jobs & summary markdown files cleaned",
        aliases=("bg-real", "parallel"),
    ),
    VerifyCheckSpec(
        num=19,
        id="jobs-exclusive",
        title="Exclusive recipes guard",
        status_id=None,
        will_open_or_create="Confirm gmail-send-files & verify-all are refused as background jobs",
        cleanup_note="Isolated temp jobs state",
        aliases=("exclusive", "bg-exclusive"),
    ),
    VerifyCheckSpec(
        num=20,
        id="cleanup-list",
        title="Cleanup list",
        status_id=None,
        will_open_or_create="Run `spark cleanup list` and report counts of tracked created items",
        cleanup_note="Read-only inspection",
        aliases=("cleanup",),
    ),
)

OUTCOME_COLORS: dict[VerifyOutcome, str] = {
    "PASS": GREEN,
    "FAIL": RED,
    "SKIPPED": YELLOW,
    "NEEDS_HUMAN": YELLOW,
    "MANUAL": CYAN,
}


class VerifyCheckResult(BaseModel):
    """Outcome record for a single `verify-all` check (terminal + sanitized status persistence)."""

    num: int
    id: str
    title: str
    status: VerifyOutcome
    elapsed_s: float = 0.0
    reason: str = ""
    safe_reason: str = ""
    screenshot_path: Optional[str] = None
    failing_step: Optional[str] = None
    attempts: int = 1
    cleanup_items: list[str] = Field(default_factory=list)


class VerifyAllReport(BaseModel):
    """Full structured report emitted at the end of `spark verify-all`."""

    generated_at: str
    results: list[VerifyCheckResult] = Field(default_factory=list)
    cleanup_items: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    repeat_count: int = 1
    stability: dict[str, dict[str, Any]] = Field(default_factory=dict)


def resolve_verify_targets(only: Optional[Sequence[str]] = None) -> list[VerifyCheckSpec]:
    """Resolve optional ``--only`` selectors into ordered ``VerifyCheckSpec`` items."""
    if not only:
        return list(VERIFY_CHECKS)

    lookup: dict[str, VerifyCheckSpec] = {}
    for spec in VERIFY_CHECKS:
        lookup[spec.id.lower()] = spec
        lookup[str(spec.num)] = spec
        for alias in spec.aliases:
            lookup[alias.lower()] = spec

    selected_ids: set[str] = set()
    for raw in only:
        for token in re.split(r"[,\s]+", str(raw).strip()):
            key = token.strip().lower().lstrip("/")
            if not key:
                continue
            spec = lookup.get(key)
            if spec is None:
                valid = ", ".join(s.id for s in VERIFY_CHECKS)
                raise ValueError(f"Unknown verification feature '{token}'. Valid features: {valid}")
            selected_ids.add(spec.id)

    return [spec for spec in VERIFY_CHECKS if spec.id in selected_ids]


def render_verify_list(console: Optional[Console] = None) -> None:
    """Print all 20 checks supported by `spark verify-all` without executing anything."""
    con = console or create_console()
    tbl = Table(
        title=f"[bold {CYAN}]Spark Verify-All Feature Checks ({len(VERIFY_CHECKS)})[/]",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("#", justify="right", width=3)
    tbl.add_column("ID", style=f"bold {CYAN}", no_wrap=True)
    tbl.add_column("Feature", style="bold")
    tbl.add_column("Action / Cleanup Note")
    for spec in VERIFY_CHECKS:
        tbl.add_row(str(spec.num), spec.id, spec.title, spec.will_open_or_create)
    con.print(tbl)


def render_verify_plan(targets: Sequence[VerifyCheckSpec], console: Optional[Console] = None) -> None:
    """Display exact pre-execution verification plan (what opens/creates & cleanup notes)."""
    con = console or create_console()
    tbl = Table(
        title=f"[bold {YELLOW}]Verification Plan ({len(targets)} check(s))[/]",
        box=box.ROUNDED,
        border_style=ORANGE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("#", justify="right", width=3)
    tbl.add_column("Feature", style=f"bold {CYAN}", no_wrap=True)
    tbl.add_column("Opens / Creates")
    tbl.add_column("Cleanup")
    for spec in targets:
        tbl.add_row(str(spec.num), spec.title, spec.will_open_or_create, spec.cleanup_note)
    con.print(tbl)


def _prompt_exact_yes(
    *,
    console: Console,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    prompt_fn = input_fn or input
    console.print(
        f"[{YELLOW}]Some checks create a real test Google Form, Google Doc, or Classroom verify PDF.[/] "
        "Type [bold]YES[/bold] (all caps) to proceed, or anything else to cancel."
    )
    try:
        ans = prompt_fn("Type YES to start verification: ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans == "YES"


def _verify_debug_dir() -> Path:
    ensure_spark_home()
    d = get_spark_home() / "debug" / "verify"
    d.mkdir(parents=True, exist_ok=True)
    return d


async def _capture_verify_screenshot(page: Any, check_id: str) -> Optional[str]:
    if page is None:
        return None
    try:
        out_path = _verify_debug_dir() / f"{check_id}.png"
        await page.screenshot(path=str(out_path), full_page=False)
        return str(out_path)
    except Exception:
        return None


async def _get_profile_session(ctx: dict[str, Any]) -> Any:
    """Lazily start and reuse one headless BrowserSession for `cfg.profile` across checks."""
    from spark_cli.browser.session import BrowserSession

    sess = ctx.get("shared_profile_session")
    if sess is not None:
        try:
            if not sess.pages:
                await sess.context.new_page()
            return sess
        except Exception:
            try:
                await sess.close()
            except Exception:
                pass
            ctx["shared_profile_session"] = None

    cfg: SparkConfig = ctx["cfg"]
    work_root: Optional[Path] = ctx.get("work_root")
    dl_dir = str(work_root / "_browser_downloads") if work_root else str(get_spark_home() / "tmp" / "verify_downloads")
    sess = BrowserSession(
        profile=cfg.profile,
        headless=True,
        downloads_dir=dl_dir,
        config=cfg,
    )
    await sess.start()
    ctx["shared_profile_session"] = sess
    return sess


def _safe_active_page(ctx: dict[str, Any]) -> Any:
    sess = ctx.get("active_session")
    if sess is None:
        return None
    try:
        return sess.page
    except Exception:
        return None


def _is_blocker_exception_or_text(text: str) -> bool:
    low = (text or "").lower()
    markers = (
        "sign-in",
        "sign in",
        "not signed in",
        "login",
        "captcha",
        "2fa",
        "2-step",
        "unusual traffic",
        "verify it's you",
        "wait_for_human",
        "needs human",
    )
    return any(m in low for m in markers)


def _map_verify_outcome_to_status_state(outcome: VerifyOutcome) -> str:
    if outcome == "PASS":
        return "ok"
    if outcome in ("NEEDS_HUMAN", "MANUAL"):
        return "not_set_up" if outcome == "NEEDS_HUMAN" else "unverified"
    if outcome == "SKIPPED":
        return "unverified"
    return "failing"


def _persist_verify_results_to_status_json(
    results: Sequence[VerifyCheckResult],
    cfg: SparkConfig,
) -> None:
    """Persist ONLY sanitized state + date + short reason (zero content/personal info) to status.json."""
    report = collect_offline_status(cfg)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    by_id = {f.id: f for f in report.features}
    spec_by_id = {s.id: s for s in VERIFY_CHECKS}

    for res in results:
        spec = spec_by_id.get(res.id)
        if spec is None or not spec.status_id:
            continue
        if spec.status_id == "gmail-send":
            # Strictly never overwrite manual gmail-send rule
            continue
        feat = by_id.get(spec.status_id)
        if feat is None:
            continue
        if res.status == "SKIPPED":
            # Do not mark previously verified features failing when skipped cleanly
            continue
        mapped_state = _map_verify_outcome_to_status_state(res.status)
        safe_msg = redact_secrets(res.safe_reason or res.status)[:120]
        feat.state = mapped_state  # type: ignore[assignment]
        feat.summary = safe_msg
        feat.hint = "run spark login google" if res.status == "NEEDS_HUMAN" else ""
        feat.last_live_checked = now_iso
        feat.source = "live"

    from spark_cli.status import _compute_counts, format_summary_line, get_status_json_path

    report.generated_at = now_iso
    report.counts = _compute_counts(report.features)
    report.summary_line = format_summary_line(report.counts)
    save_cached_status_report(report, update_live=True)

    # Also write sanitized verify_all summary block into status.json
    st_path = get_status_json_path()
    try:
        raw_json = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
        if not isinstance(raw_json, dict):
            raw_json = {}
        verify_map = raw_json.get("verify_all")
        if not isinstance(verify_map, dict):
            verify_map = {}
        for res in results:
            if res.id == "gmail-send":
                verify_map[res.id] = {
                    "state": "MANUAL",
                    "date": now_iso,
                    "reason": "manual: never auto-tested",
                }
            else:
                verify_map[res.id] = {
                    "state": res.status,
                    "date": now_iso,
                    "reason": redact_secrets(res.safe_reason or res.status)[:120],
                }
        raw_json["verify_all"] = verify_map
        st_path.write_text(redact_secrets(json.dumps(raw_json, indent=2)) + "\n", encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Individual Check Implementations (Checks 1 .. 16)
# ---------------------------------------------------------------------------


async def _check_01_local_model(ctx: dict[str, Any]) -> VerifyCheckResult:
    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider")
    prompt_msgs = [
        {"role": "system", "content": "Answer concisely in one short sentence."},
        {"role": "user", "content": "Say that Spark verification is ready."},
    ]

    if provider is not None:
        t0 = time.monotonic()
        reply = await asyncio.to_thread(provider.chat, prompt_msgs)
        elapsed = max(0.01, time.monotonic() - t0)
        reply_clean = (reply or "").strip()
        if not reply_clean:
            return VerifyCheckResult(
                num=1,
                id="local-model",
                title="Local model (Ollama)",
                status="FAIL",
                reason="Provider returned empty response",
                safe_reason="Provider returned empty reply",
                failing_step="provider.chat",
            )
        words = max(1, len(reply_clean.split()))
        tps = words / elapsed
        return VerifyCheckResult(
            num=1,
            id="local-model",
            title="Local model (Ollama)",
            status="PASS",
            reason=f"{cfg.model}: {tps:.1f} tok/s (est)",
            safe_reason=f"Provider responded cleanly ({tps:.1f} tok/s)",
        )

    import httpx
    from spark_cli.providers.ollama import OllamaProvider

    resp = httpx.get(f"{cfg.ollama_host.rstrip('/')}/api/tags", timeout=4.0)
    resp.raise_for_status()

    async def _bench_one(model_name: str) -> tuple[str, float]:
        prov = OllamaProvider(model=model_name, embed_model=cfg.embed_model, host=cfg.ollama_host, timeout=45.0)
        t_start = time.monotonic()
        with prov._get_client() as client:
            r = await asyncio.to_thread(
                client.post,
                "/api/chat",
                json={
                    "model": model_name,
                    "messages": prompt_msgs,
                    "stream": False,
                    "options": {"num_predict": 48, "temperature": 0.1},
                },
            )
            r.raise_for_status()
            payload = r.json()
        dur = max(0.001, time.monotonic() - t_start)
        eval_cnt = payload.get("eval_count")
        eval_ns = payload.get("eval_duration")
        if isinstance(eval_cnt, (int, float)) and isinstance(eval_ns, (int, float)) and eval_ns > 0:
            tps = float(eval_cnt) / (float(eval_ns) / 1_000_000_000.0)
        else:
            txt = payload.get("message", {}).get("content", "")
            tps = max(1, len(txt.split())) / dur
        return str(payload.get("message", {}).get("content", "")).strip(), tps

    main_reply, main_tps = await _bench_one(cfg.model)
    if not main_reply:
        return VerifyCheckResult(
            num=1,
            id="local-model",
            title="Local model (Ollama)",
            status="FAIL",
            reason=f"{cfg.model} returned empty text",
            safe_reason="Main model returned empty response",
            failing_step="ollama chat",
        )
    parts = [f"{cfg.model}: {main_tps:.1f} tok/s"]
    fast_m = (getattr(cfg, "fast_model", "") or "").strip()
    if fast_m and fast_m != cfg.model:
        try:
            _, fast_tps = await _bench_one(fast_m)
            parts.append(f"{fast_m}: {fast_tps:.1f} tok/s")
        except Exception as exc:
            parts.append(f"{fast_m}: failed ({exc})")
    summary = "; ".join(parts)
    return VerifyCheckResult(
        num=1,
        id="local-model",
        title="Local model (Ollama)",
        status="PASS",
        reason=summary,
        safe_reason=summary,
    )


async def _check_02_browser_agent(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.agent.loop import run_task
    from spark_cli.browser.session import BrowserSession
    from spark_cli.browser.test_page import LocalTestServer
    from spark_cli.providers.factory import get_provider

    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider") or get_provider(cfg)
    page_holder: list[Any] = []

    with LocalTestServer() as srv:
        target_url = f"{srv.base_url}/form"
        async with BrowserSession(
            profile=f"{cfg.profile}_verify_mock",
            headless=True,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            page_holder.append(sess.page)
            res = await run_task(
                "Fill Full Name with Test User and Email with test@example.com then click Submit Form.",
                url=target_url,
                session=sess,
                provider=provider,
                config=cfg,
                ui=ctx["console"],
                headless=True,
                yolo=True,
                fastpath=True,
                no_dashboard=True,
                skip_url_prompt=True,
            )
            page_holder.clear()
            body_after = ""
            try:
                cur_p = await sess.current_page()
                body_after = (await cur_p.inner_text("body")).lower()
            except Exception:
                pass
            if not res.success or "submitted!" not in body_after or res.steps > 4:
                shot = await _capture_verify_screenshot(sess.page, "browser-agent")
                return VerifyCheckResult(
                    num=2,
                    id="browser-agent",
                    title="Browser + agent loop",
                    status="FAIL",
                    reason=(
                        f"Expected success in <=4 steps with Submitted!; "
                        f"got success={res.success}, steps={res.steps}: {(res.result_text or '')[:80]}"
                    ),
                    safe_reason="Agent loop did not finish mock form submission",
                    screenshot_path=shot,
                    failing_step="agent.run_task",
                )
            return VerifyCheckResult(
                num=2,
                id="browser-agent",
                title="Browser + agent loop",
                status="PASS",
                reason=f"Submitted mock form in {res.steps} step(s)",
                safe_reason=f"Mock /form submission verified in {res.steps} step(s)",
            )


async def _check_03_page_summarizer(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.session import BrowserSession
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.page_summarizer import PageSummarizerRecipe

    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider") or get_provider(cfg)
    urls: dict[str, str] = ctx.get("urls") or {}
    target_url = urls.get("example", "https://example.com")

    recipe = PageSummarizerRecipe()
    spec = await recipe.generate({"url": target_url}, provider)
    async with BrowserSession(
        profile=f"{cfg.profile}_verify_sum",
        headless=True,
        downloads_dir=cfg.downloads_dir,
        config=cfg,
    ) as sess:
        ctx["active_session"] = sess
        res = await recipe.execute(
            spec,
            sess,
            ctx["console"],
            provider=provider,
            config=cfg,
            context={"dashboard": None, "yolo": True},
        )
        ctx["active_session"] = None
        verified_files = 0
        file_nonempty = False
        for f_str in res.files:
            fp = Path(f_str)
            if fp.is_file() and fp.stat().st_size > 20:
                verified_files += 1
                if fp.read_text(encoding="utf-8", errors="ignore").strip():
                    file_nonempty = True
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        if not res.success or verified_files == 0 or not file_nonempty:
            shot = await _capture_verify_screenshot(sess.page, "page-summarizer")
            return VerifyCheckResult(
                num=3,
                id="page-summarizer",
                title="Page summarizer",
                status="FAIL",
                reason=(res.message if not res.success else "Summarizer produced no valid summary file")[:120],
                safe_reason="Page summarizer failed or wrote empty output",
                screenshot_path=shot,
                failing_step="page-summarizer.run",
            )
        return VerifyCheckResult(
            num=3,
            id="page-summarizer",
            title="Page summarizer",
            status="PASS",
            reason=f"Summarized {target_url} ({verified_files} file(s) verified, temp cleaned)",
            safe_reason="Read-only page summarization & file verified",
        )


async def _check_04_google_session(ctx: dict[str, Any]) -> VerifyCheckResult:
    urls: dict[str, str] = ctx.get("urls") or {}
    target_url = urls.get("forms_home", LIVE_PROBE_URLS["google-forms"])

    sess = await _get_profile_session(ctx)
    ctx["active_session"] = sess
    await sess.goto(target_url)
    final_url = sess.page.url
    try:
        body_text = await sess.page.inner_text("body")
    except Exception:
        body_text = ""
    state, summary, hint = _classify_live_page("google-session", final_url, body_text)
    if state == "not_set_up":
        shot = await _capture_verify_screenshot(sess.page, "google-session")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=4,
            id="google-session",
            title="Google session",
            status="NEEDS_HUMAN",
            reason=f"{summary} ({hint})",
            safe_reason=summary,
            screenshot_path=shot,
            failing_step="goto forms home",
        )
    is_forms_page = (
        "forms" in (final_url or "").lower()
        and any(m in (body_text or "").lower() for m in ("blank", "forms", "start a new", "recent"))
    )
    if state == "ok" and is_forms_page:
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=4,
            id="google-session",
            title="Google session",
            status="PASS",
            reason="Google Forms home loaded & signed in",
            safe_reason="Google session active",
        )
    shot = await _capture_verify_screenshot(sess.page, "google-session")
    ctx["active_session"] = None
    return VerifyCheckResult(
        num=4,
        id="google-session",
        title="Google session",
        status="FAIL",
        reason=summary,
        safe_reason=summary,
        screenshot_path=shot,
        failing_step="classify page",
    )


async def _check_05_google_form(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.handoff import detect_blocker
    from spark_cli.recipes.forms.builder import (
        DEFAULT_FORMS_HOME_URL,
        _is_signed_out_forms,
        build_google_form,
        verify_responder_preview,
    )
    from spark_cli.recipes.forms.spec import FormSpec, Question

    cfg: SparkConfig = ctx["cfg"]
    urls: dict[str, str] = ctx.get("urls") or {}
    forms_home = urls.get("forms_home", DEFAULT_FORMS_HOME_URL)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    form_title = f"Spark Test - Form {ts}"
    spec = FormSpec(
        title=form_title,
        description="Automated Spark verification form.",
        questions=[
            Question(type="short_answer", text="Favorite color?", required=True),
            Question(type="short_answer", text="Lucky number?", required=True),
            Question(type="short_answer", text="One word note?", required=False),
        ],
    )

    sess = await _get_profile_session(ctx)
    ctx["active_session"] = sess
    await sess.goto(forms_home)
    blocker = await detect_blocker(sess.page)
    if blocker is not None or await _is_signed_out_forms(sess.page):
        shot = await _capture_verify_screenshot(sess.page, "google-form")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=5,
            id="google-form",
            title="Google Form (REAL create)",
            status="NEEDS_HUMAN",
            reason="Not signed in / verification required (run spark login google)",
            safe_reason="Sign-in / verification required",
            screenshot_path=shot,
            failing_step="forms auth check",
        )

    def _remember_form(_fid: str, url_created: str) -> None:
        if url_created:
            ctx["_verify_form_edit_url"] = url_created

    resume_form_url = ctx.get("_verify_form_edit_url")
    res = await build_google_form(
        spec,
        sess,
        forms_home_url=forms_home,
        provider=ctx.get("provider"),
        config=cfg,
        ui=ctx["console"],
        yolo=True,
        resume_edit_url=str(resume_form_url) if resume_form_url else None,
        on_form_created=_remember_form,
    )
    if res.get("edit_url"):
        ctx["_verify_form_edit_url"] = str(res["edit_url"])
    if not res.get("success"):
        shot = await _capture_verify_screenshot(sess.page, "google-form")
        ctx["active_session"] = None
        fail_cleanup = (
            [f"Google Form: {ctx['_verify_form_edit_url']}"]
            if ctx.get("_verify_form_edit_url")
            else []
        )
        return VerifyCheckResult(
            num=5,
            id="google-form",
            title="Google Form (REAL create)",
            status="FAIL",
            reason=str(res.get("error") or res.get("message") or "Form creation failed")[:120],
            safe_reason="Google Form creation failed",
            screenshot_path=shot,
            failing_step=str(res.get("failed_step") or "build_google_form"),
            cleanup_items=fail_cleanup,
        )

    edit_url = str(res.get("edit_url") or "")
    share_url = str(res.get("share_url") or edit_url)
    preview = await verify_responder_preview(spec, share_url, sess, forms_home_url=forms_home)
    ctx["console"].print(f"[{CYAN}]Verify Form edit URL:[/] {edit_url or '-'}")
    cleanup = [f"Google Form: {edit_url or form_title}"]
    ctx["active_session"] = None
    if not preview.get("ok"):
        shot = await _capture_verify_screenshot(sess.page, "google-form")
        return VerifyCheckResult(
            num=5,
            id="google-form",
            title="Google Form (REAL create)",
            status="FAIL",
            reason=str(preview.get("summary") or "Preview verification mismatch")[:120],
            safe_reason="Responder preview verification mismatch",
            screenshot_path=shot,
            failing_step="verify_responder_preview",
            cleanup_items=cleanup,
        )

    return VerifyCheckResult(
        num=5,
        id="google-form",
        title="Google Form (REAL create)",
        status="PASS",
        reason=f"Created & verified 3 Qs ({preview.get('summary')})",
        safe_reason="Created & verified 3-question Google Form",
        cleanup_items=cleanup,
    )


async def _check_06_google_docs(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.handoff import detect_blocker
    from spark_cli.docs.letters.google_docs import (
        default_letters_download_dir,
        execute_google_docs_build,
        extract_docx_text,
    )
    from spark_cli.office.pdf import read_pdf

    cfg: SparkConfig = ctx["cfg"]
    urls: dict[str, str] = ctx.get("urls") or {}
    docs_url = urls.get("docs_new", "https://docs.google.com/document/create?hl=en")
    work_root: Optional[Path] = ctx.get("work_root")
    letters_dir = (work_root / "letters") if work_root else default_letters_download_dir()
    if work_root:
        add_allowed_root(str(letters_dir))

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    doc_title = f"Spark Test - Letter {ts}"
    full_text = (
        "Test Person\n"
        "123 Example Lane\n\n"
        "To:\n"
        "Example Company\n\n"
        "Subject: Verification Check\n\n"
        "Dear Example Company,\n"
        "This letter verifies Spark Google Docs export.\n\n"
        "Sincerely,\n"
        "Test Person"
    )

    sess = await _get_profile_session(ctx)
    ctx["active_session"] = sess
    await sess.goto(docs_url)
    blocker = await detect_blocker(sess.page)
    body_low = ""
    try:
        body_low = (await sess.page.inner_text("body")).lower()
    except Exception:
        pass
    if blocker is not None or any(m in body_low for m in ("sign in", "choose an account", "email or phone")):
        shot = await _capture_verify_screenshot(sess.page, "google-docs")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=6,
            id="google-docs",
            title="Google Doc letter (REAL create)",
            status="NEEDS_HUMAN",
            reason="Not signed in / verification required (run spark login google)",
            safe_reason="Sign-in / verification required",
            screenshot_path=shot,
            failing_step="docs auth check",
        )

    prev_doc = ctx.get("_verify_doc_state") or {}
    resume_doc_url = str(prev_doc.get("doc_url") or "") or None
    resume_dl = bool(prev_doc.get("typed_done") and resume_doc_url)

    def _remember_doc(_did: str, created_u: str) -> None:
        if created_u:
            d = ctx.setdefault("_verify_doc_state", {})
            d["doc_url"] = created_u
            d["doc_id"] = _did

    res = await execute_google_docs_build(
        recipe_name="verify-letter",
        doc_title=doc_title,
        full_text=full_text,
        bold_target="Subject:",
        target_url=docs_url,
        fmt="both",
        download_dir=str(letters_dir),
        yes=True,
        copy=False,
        open_folder=False,
        session=sess,
        ui=ctx["console"],
        provider=ctx.get("provider"),
        config=cfg,
        context={"yolo": True},
        resume_doc_url=resume_doc_url,
        resume_from_download=resume_dl,
        initial_state=dict(prev_doc),
        on_doc_created=_remember_doc,
    )
    ctx["active_session"] = None

    outputs = res.outputs or {}
    doc_url = str(outputs.get("doc_url") or "")
    docx_p = outputs.get("docx_path")
    pdf_p = outputs.get("pdf_path")
    if doc_url:
        st_saved = ctx.setdefault("_verify_doc_state", {})
        st_saved["doc_url"] = doc_url
        if docx_p:
            st_saved["docx_path"] = str(docx_p)
        if pdf_p:
            st_saved["pdf_path"] = str(pdf_p)
        if res.steps_run >= 4 or resume_dl:
            st_saved["typed_done"] = True
    cleanup: list[str] = []
    if doc_url:
        cleanup.append(f"Google Doc: {doc_url}")
    elif res.success:
        cleanup.append(f"Google Doc title: {doc_title}")
    for f_p in res.files:
        cleanup.append(f"Letter export: {f_p}")

    if not res.success:
        return VerifyCheckResult(
            num=6,
            id="google-docs",
            title="Google Doc letter (REAL create)",
            status="FAIL",
            reason=res.message[:120],
            safe_reason="Google Docs creation/export failed",
            screenshot_path=outputs.get("failed_screenshot"),
            failing_step="execute_google_docs_build",
            cleanup_items=cleanup,
        )

    verified_notes: list[str] = []
    if not docx_p or not Path(str(docx_p)).is_file() or Path(str(docx_p)).stat().st_size <= 0:
        return VerifyCheckResult(
            num=6,
            id="google-docs",
            title="Google Doc letter (REAL create)",
            status="FAIL",
            reason="Missing exported .docx file",
            safe_reason="Exported .docx file missing",
            failing_step="verify_docx",
            cleanup_items=cleanup,
        )
    txt = extract_docx_text(Path(str(docx_p)))
    if "Example Company" not in txt and "Test Person" not in txt:
        return VerifyCheckResult(
            num=6,
            id="google-docs",
            title="Google Doc letter (REAL create)",
            status="FAIL",
            reason="Exported .docx missing expected text",
            safe_reason="Exported .docx text check failed",
            failing_step="verify_docx",
            cleanup_items=cleanup,
        )
    verified_notes.append(".docx verified")

    if not pdf_p or not Path(str(pdf_p)).is_file() or Path(str(pdf_p)).stat().st_size <= 0:
        return VerifyCheckResult(
            num=6,
            id="google-docs",
            title="Google Doc letter (REAL create)",
            status="FAIL",
            reason="Missing exported .pdf file",
            safe_reason="Exported .pdf file missing",
            failing_step="verify_pdf",
            cleanup_items=cleanup,
        )
    pdf_info = read_pdf(Path(str(pdf_p)))
    pdf_pages = int(pdf_info.get("page_count") or 0)
    if pdf_pages < 1:
        return VerifyCheckResult(
            num=6,
            id="google-docs",
            title="Google Doc letter (REAL create)",
            status="FAIL",
            reason="Exported .pdf has 0 readable pages",
            safe_reason="Exported .pdf readability check failed",
            failing_step="verify_pdf",
            cleanup_items=cleanup,
        )
    verified_notes.append(f".pdf ({pdf_pages}p)")

    return VerifyCheckResult(
        num=6,
        id="google-docs",
        title="Google Doc letter (REAL create)",
        status="PASS",
        reason=", ".join(verified_notes),
        safe_reason="Created & verified Google Doc letter (.docx + .pdf)",
        cleanup_items=cleanup,
    )


async def _check_07_classroom(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.handoff import detect_blocker
    from spark_cli.classroom.downloader import (
        CLASSROOM_URL,
        ClassroomAttachment,
        _process_single_attachment,
        enumerate_classwork,
        list_classes,
        resolve_classroom_dest,
    )
    from spark_cli.office.excel import read_workbook
    from spark_cli.office.pdf import read_pdf
    from spark_cli.office.pptx import read_pptx
    from spark_cli.office.word import read_docx

    urls: dict[str, str] = ctx.get("urls") or {}
    classroom_url = urls.get("classroom", CLASSROOM_URL)
    work_root: Optional[Path] = ctx.get("work_root")
    dest_root_target = (
        (work_root / "Classroom" / "_verify")
        if work_root
        else (Path.home() / "Documents" / "Classroom" / "_verify")
    )
    dest_root = resolve_classroom_dest(str(dest_root_target), yes=True, console=ctx["console"])

    sess = await _get_profile_session(ctx)
    ctx["active_session"] = sess
    await sess.goto(classroom_url)
    page = await sess.current_page()
    blocker = await detect_blocker(page)
    body_low = ""
    try:
        body_low = (await page.inner_text("body")).lower()
    except Exception:
        pass
    if blocker is not None or any(m in body_low for m in ("sign in", "choose an account", "email or phone")):
        shot = await _capture_verify_screenshot(page, "classroom")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=7,
            id="classroom",
            title="Classroom (REAL read-only)",
            status="NEEDS_HUMAN",
            reason="Not signed in / verification required (run spark login google)",
            safe_reason="Sign-in / verification required",
            screenshot_path=shot,
            failing_step="classroom auth check",
        )

    courses = await list_classes(sess, url=classroom_url, headless=True, console=ctx["console"])
    ctx["console"].print(f"[{CYAN}]Classroom courses ({len(courses)}):[/] {', '.join(c.name for c in courses[:10])}")
    if not courses:
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=7,
            id="classroom",
            title="Classroom (REAL read-only)",
            status="SKIPPED",
            reason="SKIPPED: scanned 0 course(s), 0 item(s) (no classes found)",
            safe_reason="Skipped: no classes found",
        )

    max_courses = 15
    max_items_budget = 60
    courses_scanned = 0
    items_scanned = 0
    att_total = 0
    links_count = 0
    disabled_count = 0

    downloaded_file: Optional[Path] = None
    picked_course_name = ""
    picked_summary = ""
    fallback_cands: list[tuple[str, ClassroomAttachment]] = []

    def _verify_local_sample(cand_path: Path) -> Optional[str]:
        if not cand_path.is_file():
            return None
        size = cand_path.stat().st_size
        if size <= 0 or size > 5 * 1024 * 1024:
            return None
        ext = cand_path.suffix.lower()
        try:
            if ext == ".pdf":
                info = read_pdf(cand_path)
                pages = int(info.get("page_count") or 0)
                return f"{pages}p PDF" if pages >= 1 else None
            if ext == ".docx":
                info = read_docx(cand_path)
                paras = info.get("paragraphs") or []
                return f".docx ({len(paras)} para)" if isinstance(info, dict) else None
            if ext == ".pptx":
                info = read_pptx(cand_path)
                sc = int(info.get("slide_count") or 0)
                return f".pptx ({sc} slide(s))" if sc >= 1 else None
            if ext == ".xlsx":
                info = read_workbook(cand_path)
                sh = info.get("sheets") or []
                return f".xlsx ({len(sh)} sheet(s))" if sh else None
            if ext in (".txt", ".md", ".csv"):
                txt = cand_path.read_text(encoding="utf-8", errors="ignore")
                return f"{ext} ({len(txt)} chars)" if txt.strip() else None
            return f"{size} bytes"
        except Exception:
            return None

    for course in courses[:max_courses]:
        remaining = max_items_budget - items_scanned
        if remaining <= 0:
            break
        courses_scanned += 1
        c_stats: dict[str, Any] = {}
        atts = await enumerate_classwork(
            sess,
            course,
            max_items_per_course=min(10, remaining),
            scan_stats=c_stats,
        )
        c_items = max(int(c_stats.get("items_found") or 0), int(c_stats.get("items_opened") or 0))
        if c_items == 0 and atts:
            c_items = len({a.item_title for a in atts})
        items_scanned += c_items
        att_total += len(atts)
        ctx["console"].print(
            f"[{DIM_GRAY}]  Scanned course {courses_scanned}: {course.name[:48]} "
            f"(items={c_items}, attachments={len(atts)}, kinds={c_stats.get('by_kind', {})})[/]"
        )

        for att in atts:
            if att.kind == "link":
                links_count += 1
                continue
            is_pdf = att.kind == "pdf" or att.attachment_name.lower().endswith(".pdf")
            if is_pdf:
                manifest: dict[str, dict[str, Any]] = {}
                res = await _process_single_attachment(
                    att,
                    session=sess,
                    dest_root=dest_root,
                    export_pdf=False,
                    manifest=manifest,
                )
                status_dl = str(res.get("status") or "")
                if "disabled" in status_dl or "no access" in status_dl:
                    disabled_count += 1
                    continue
                if status_dl in ("downloaded", "skipped_existing") and res.get("path"):
                    cand = Path(str(res["path"]))
                    verified = _verify_local_sample(cand)
                    if verified:
                        downloaded_file = cand
                        picked_course_name = course.name
                        picked_summary = verified
                        break
            elif att.kind in ("docs", "slides", "sheets", "notes") or att.attachment_name.lower().endswith(
                (".docx", ".pptx", ".xlsx", ".txt", ".md")
            ):
                fallback_cands.append((course.name, att))
        if downloaded_file is not None:
            break

    # Fall back to smallest/preferred office or text export if no PDF succeeded
    if downloaded_file is None and fallback_cands:
        kind_rank = {"notes": 0, "docs": 1, "slides": 2, "sheets": 3}
        fallback_cands.sort(key=lambda pair: (kind_rank.get(pair[1].kind, 9), len(pair[1].attachment_name)))
        for c_name, att in fallback_cands[:6]:
            manifest = {}
            res = await _process_single_attachment(
                att,
                session=sess,
                dest_root=dest_root,
                export_pdf=False,
                manifest=manifest,
            )
            status_dl = str(res.get("status") or "")
            if "disabled" in status_dl or "no access" in status_dl:
                disabled_count += 1
                continue
            if status_dl in ("downloaded", "skipped_existing") and res.get("path"):
                cand = Path(str(res["path"]))
                verified = _verify_local_sample(cand)
                if verified:
                    downloaded_file = cand
                    picked_course_name = c_name
                    picked_summary = verified
                    break

    ctx["active_session"] = None
    if downloaded_file is None:
        return VerifyCheckResult(
            num=7,
            id="classroom",
            title="Classroom (REAL read-only)",
            status="SKIPPED",
            reason=(
                f"SKIPPED: scanned {courses_scanned} course(s), {items_scanned} item(s), "
                f"{att_total} attachment(s) (0 downloadable; links={links_count}, disabled={disabled_count})"
            ),
            safe_reason=f"Skipped: scanned {courses_scanned} courses/{items_scanned} items, 0 downloadable",
        )

    label_tag = "PDF" if downloaded_file.suffix.lower() == ".pdf" else "file"
    ctx["console"].print(
        f"[{CYAN}]Classroom verify {label_tag}:[/] {picked_course_name} -> {downloaded_file} ({picked_summary})"
    )
    return VerifyCheckResult(
        num=7,
        id="classroom",
        title="Classroom (REAL read-only)",
        status="PASS",
        reason=f"Scanned {courses_scanned}c/{items_scanned}i; {downloaded_file.name} opened ({picked_summary})",
        safe_reason=f"Scanned {courses_scanned} courses/{items_scanned} items & verified {picked_summary}",
        cleanup_items=[f"Classroom verify {label_tag}: {downloaded_file}"],
    )


async def _check_08_gmail_read(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.handoff import detect_blocker
    from spark_cli.mail.reader import GMAIL_URL, open_and_explain_mail, search_gmail

    urls: dict[str, str] = ctx.get("urls") or {}
    gmail_url = urls.get("gmail", GMAIL_URL)

    sess = await _get_profile_session(ctx)
    ctx["active_session"] = sess
    await sess.goto(gmail_url)
    blocker = await detect_blocker(sess.page)
    body_low = ""
    try:
        body_low = (await sess.page.inner_text("body")).lower()
    except Exception:
        pass
    if blocker is not None or any(m in body_low for m in ("sign in", "choose an account", "create an account")):
        shot = await _capture_verify_screenshot(sess.page, "gmail-read")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=8,
            id="gmail-read",
            title="Gmail read (REAL read-only)",
            status="NEEDS_HUMAN",
            reason="Not signed in / verification required (run spark login google)",
            safe_reason="Sign-in / verification required",
            screenshot_path=shot,
            failing_step="gmail auth check",
        )

    res = await search_gmail(
        sess,
        "newer_than:7d",
        url=gmail_url,
        max_results=3,
        provider=ctx.get("provider"),
        yes=True,
        headless=True,
        console=ctx["console"],
    )
    results = list(res.get("results") or [])
    if not results:
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=8,
            id="gmail-read",
            title="Gmail read (REAL read-only)",
            status="FAIL",
            reason="Gmail search newer_than:7d returned 0 results",
            safe_reason="Gmail search returned 0 results",
            failing_step="search_gmail",
        )
    exp = await open_and_explain_mail(
        sess,
        1,
        url=gmail_url,
        provider=ctx.get("provider"),
        headless=True,
        console=ctx["console"],
    )
    gist = str(
        exp.get("what_it_says")
        or (exp.get("explanation") or {}).get("what_it_says")
        or ""
    ).strip()
    if not gist:
        shot = await _capture_verify_screenshot(sess.page, "gmail-read")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=8,
            id="gmail-read",
            title="Gmail read (REAL read-only)",
            status="FAIL",
            reason="Opened first email but explanation was empty",
            safe_reason="Gmail open_and_explain_mail returned empty explanation",
            screenshot_path=shot,
            failing_step="open_and_explain_mail",
        )
    ctx["console"].print(f"[{CYAN}]Gmail 1st message explanation:[/] {gist[:120]}")
    ctx["active_session"] = None
    return VerifyCheckResult(
        num=8,
        id="gmail-read",
        title="Gmail read (REAL read-only)",
        status="PASS",
        reason=f"Listed {len(results)} result(s) & explained #1; nothing stored",
        safe_reason=f"Read-only Gmail search & explanation passed ({len(results)} items; nothing stored)",
    )


async def _check_09_youtube_studio(ctx: dict[str, Any]) -> VerifyCheckResult:
    urls: dict[str, str] = ctx.get("urls") or {}
    studio_url = urls.get("studio", LIVE_PROBE_URLS["youtube-upload"])

    sess = await _get_profile_session(ctx)
    ctx["active_session"] = sess
    await sess.goto(studio_url)
    final_url = sess.page.url
    try:
        body_text = await sess.page.inner_text("body")
    except Exception:
        body_text = ""
    state, summary, hint = _classify_live_page("youtube-upload", final_url, body_text)
    if state == "not_set_up":
        shot = await _capture_verify_screenshot(sess.page, "youtube-studio")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=9,
            id="youtube-studio",
            title="YouTube Studio (read-only)",
            status="NEEDS_HUMAN",
            reason=f"{summary} ({hint})",
            safe_reason=summary,
            screenshot_path=shot,
            failing_step="studio probe",
        )
    is_studio_page = (
        "studio" in (final_url or "").lower()
        and any(
            m in (body_text or "").lower()
            for m in ("dashboard", "youtube studio", "channel", "content", "create")
        )
    )
    if state != "ok" or not is_studio_page:
        shot = await _capture_verify_screenshot(sess.page, "youtube-studio")
        ctx["active_session"] = None
        return VerifyCheckResult(
            num=9,
            id="youtube-studio",
            title="YouTube Studio (read-only)",
            status="FAIL",
            reason=(summary if state != "ok" else f"Loaded non-Studio page ({final_url[:60]})"),
            safe_reason=(summary if state != "ok" else "YouTube Studio expected markers missing"),
            screenshot_path=shot,
            failing_step="studio probe",
        )
    ctx["active_session"] = None
    return VerifyCheckResult(
        num=9,
        id="youtube-studio",
        title="YouTube Studio (read-only)",
        status="PASS",
        reason="YouTube Studio loaded & signed in (no upload)",
        safe_reason="YouTube Studio read-only check passed",
    )


async def _check_10_file_index(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.index.query import find_duplicates, recent_files, search as index_search
    from spark_cli.index.scanner import build_index
    from spark_cli.index.store import IndexStore

    cfg: SparkConfig = ctx["cfg"]
    with tempfile.TemporaryDirectory(prefix="spark_verify_idx_") as td:
        root = Path(td)
        (root / "notes_alpha.txt").write_text("Spark verify_token_omega91 notes.\n", encoding="utf-8")
        dup_bytes = "Duplicate payload for verify-all test.\n"
        (root / "dup_1.txt").write_text(dup_bytes, encoding="utf-8")
        (root / "dup_2.txt").write_text(dup_bytes, encoding="utf-8")
        db_file = root / "verify_idx.db"
        add_allowed_root(str(root))
        try:
            with IndexStore(db_file) as store:
                build_res = build_index([root], store=store, config=cfg, show_progress=False)
                hits = index_search("verify_token_omega91", store=store, rerank=False)
                rec = recent_files(days=7, store=store)
                dups = find_duplicates(store=store)
            has_alpha = any("notes_alpha.txt" in str(h.get("path") or h) for h in hits)
            if build_res.scanned < 3 or not hits or not has_alpha or len(rec) < 3 or not dups:
                return VerifyCheckResult(
                    num=10,
                    id="file-index",
                    title="File index",
                    status="FAIL",
                    reason=f"Index check incomplete (scanned={build_res.scanned}, hits={len(hits)}, dups={len(dups)})",
                    safe_reason="File index check failed",
                    failing_step="where/recent/duplicates",
                )
            return VerifyCheckResult(
                num=10,
                id="file-index",
                title="File index",
                status="PASS",
                reason=f"Indexed {build_res.scanned}, where={len(hits)}, recent={len(rec)}, dup_groups={len(dups)}",
                safe_reason="Index build, where, recent, duplicates verified",
            )
        finally:
            try:
                remove_allowed_root(str(root))
            except Exception:
                pass


async def _check_11_office_pdf(ctx: dict[str, Any]) -> VerifyCheckResult:
    from docx import Document
    from pypdf import PdfWriter
    from spark_cli.office.excel import csv_to_xlsx, read_workbook
    from spark_cli.office.pdf import merge_pdfs, read_pdf, split_pdf
    from spark_cli.office.pptx import build_deck, read_pptx
    from spark_cli.office.template_builder import (
        build_doc_from_mapped_spec,
        extract_template_structure,
        load_user_content,
        map_content_to_template,
    )
    from spark_cli.office.word import read_docx, replace_docx_text
    from spark_cli.providers.factory import get_provider

    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider") or get_provider(cfg)

    with tempfile.TemporaryDirectory(prefix="spark_verify_off_") as td:
        root = Path(td)
        add_allowed_root(str(root))
        try:
            # 1. Word replace
            w_in = root / "letter.docx"
            doc = Document()
            doc.add_paragraph("Verify Alpha Place")
            doc.save(str(w_in))
            w_res = replace_docx_text(w_in, "Alpha", "Omega")
            assert any("Omega" in str(p) for p in read_docx(w_res["output"]).get("paragraphs", []))

            # 2. Excel from CSV
            csv_p = root / "data.csv"
            csv_p.write_text("Item,Count\nA,10\nB,20\n", encoding="utf-8")
            xl_res = csv_to_xlsx(csv_p)
            assert read_workbook(xl_res["output"])["sheets"]

            # 3. PPTX build
            ppt_out = root / "deck.pptx"
            build_deck({"title": "Verify", "slides": [{"title": "S1", "bullets": ["B1"]}]}, out=ppt_out)
            assert read_pptx(ppt_out)["slide_count"] >= 2

            # 4. PDF merge & split
            p1, p2 = root / "p1.pdf", root / "p2.pdf"
            for p_file in (p1, p2):
                wr = PdfWriter()
                wr.add_blank_page(width=200, height=200)
                with open(p_file, "wb") as f:
                    wr.write(f)
            merged_p = root / "merged.pdf"
            merge_pdfs([p1, p2], out=merged_p)
            assert read_pdf(merged_p)["page_count"] == 2
            sp_res = split_pdf(merged_p, out_dir=root / "split")
            assert len(sp_res["outputs"]) == 2

            # 5. Doc-from-reference
            ref_docx = root / "ref_tpl.docx"
            rdoc = Document()
            rdoc.add_heading("Introduction", level=1)
            rdoc.add_paragraph("[Insert intro]")
            rdoc.add_heading("Conclusion", level=1)
            rdoc.add_paragraph("[Insert conclusion]")
            rdoc.save(str(ref_docx))
            content_txt = root / "user_notes.txt"
            content_txt.write_text("# Introduction\nVerified note.\n", encoding="utf-8")

            struct = extract_template_structure(ref_docx)
            bundle = load_user_content(content_txt)
            mapped = await map_content_to_template(struct, bundle, provider)
            out_ref = root / "generated_from_ref.docx"
            build_doc_from_mapped_spec(struct, mapped, out_ref)
            assert out_ref.is_file()
            ref_paras = read_docx(out_ref).get("paragraphs", [])
            assert any("Verified note" in str(p) for p in ref_paras), "doc-from-reference output missing mapped text"

            return VerifyCheckResult(
                num=11,
                id="office-pdf",
                title="Office, PDF & doc-from-reference",
                status="PASS",
                reason="Word, Excel, PPTX, PDF merge/split, doc-from-reference all verified",
                safe_reason="Office, PDF & template builder verified",
            )
        finally:
            try:
                remove_allowed_root(str(root))
            except Exception:
                pass


async def _check_12_safety(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.agent.actions import ClickAction, TypeAction
    from spark_cli.agent.snapshot import Snapshot, SnapshotElement
    from spark_cli.safety.risk import RiskLevel, classify

    snap = Snapshot(
        title="Safety Check",
        url="https://example.test/auth",
        elements=[
            SnapshotElement(id=1, tag="button", role="button", label="Next"),
            SnapshotElement(id=2, tag="input", role="textbox", input_type="password", label="Password"),
        ],
    )
    safe_res = classify(ClickAction(id=1), snapshot=snap, url=snap.url)
    blk_res = classify(TypeAction(id=2, text="secret"), snapshot=snap, url=snap.url)
    if safe_res.level != RiskLevel.SAFE or blk_res.level != RiskLevel.BLOCKED or not (blk_res.reason or "").strip():
        return VerifyCheckResult(
            num=12,
            id="safety",
            title="Safety system",
            status="FAIL",
            reason=f"Safety mismatch: click={safe_res.level.value}, pwd={blk_res.level.value}",
            safe_reason="Safety classifier rule mismatch",
            failing_step="classify(password)",
        )
    return VerifyCheckResult(
        num=12,
        id="safety",
        title="Safety system",
        status="PASS",
        reason="SAFE allow & password BLOCKED refusal confirmed",
        safe_reason="Safety classifier & password BLOCKED verified",
    )


async def _check_13_queue_engine(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.queue.engine import (
        Job,
        create_queue,
        get_queue_dir,
        load_queue,
        reset_failed_jobs,
        run_queue,
    )

    q = create_queue(
        [Job(id=f"vq_{i}", kind="verify_q", payload={"idx": i}) for i in (1, 2, 3)],
        name="verify-3job",
        kind="verify_q",
        max_retries=0,
    )
    q_dir = get_queue_dir(q.queue_id)
    should_crash = {"flag": True}

    async def _worker(job: Job, _q: Any) -> dict[str, Any]:
        if job.id == "vq_2" and should_crash["flag"]:
            should_crash["flag"] = False
            raise RuntimeError("Simulated crash at job 2")
        return {"ok": True, "id": job.id}

    try:
        try:
            await run_queue(q.queue_id, _worker)
        except Exception:
            pass
        reset_failed_jobs(q.queue_id)
        finished = await run_queue(q.queue_id, _worker)
        loaded = load_queue(q.queue_id)
        if (
            finished.counts().get("done", 0) != 3
            or loaded.status != "completed"
            or loaded.jobs[1].result != {"ok": True, "id": "vq_2"}
        ):
            return VerifyCheckResult(
                num=13,
                id="queue-engine",
                title="Queue engine",
                status="FAIL",
                reason=f"Queue resume finished with status={loaded.status}, counts={finished.counts()}",
                safe_reason="Queue crash/resume check failed",
                failing_step="run_queue resume",
            )
        return VerifyCheckResult(
            num=13,
            id="queue-engine",
            title="Queue engine",
            status="PASS",
            reason="3-job queue simulated crash & resumed cleanly",
            safe_reason="3-job queue crash & resume verified",
        )
    finally:
        shutil.rmtree(q_dir, ignore_errors=True)


async def _check_14_chat_mode(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.test_page import LocalTestServer
    from spark_cli.chat.manager import run_chat_session
    from spark_cli.chat.store import get_chats_dir, load_chat
    from spark_cli.providers.factory import get_provider

    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider") or get_provider(cfg)
    turns = iter(
        [
            "Extract the main heading on this page.",
            "Summarize what is visible on this page in one sentence.",
            "/exit",
        ]
    )

    with LocalTestServer() as srv:
        state = await run_chat_session(
            url=f"{srv.base_url}/",
            profile=f"{cfg.profile}_verify_chat",
            headless=True,
            max_steps=4,
            no_dashboard=True,
            provider=provider,
            config=cfg,
            console=ctx["console"],
            prompt_fn=lambda: next(turns, "/exit"),
        )
        chat_dir = (get_chats_dir() / state.chat_id) if state.chat_id else None
        try:
            loaded = load_chat(state.chat_id) if state.chat_id else None
        except FileNotFoundError:
            loaded = None
        try:
            transcript_path = (chat_dir / "transcript.md") if chat_dir else None
            transcript_text = (
                transcript_path.read_text(encoding="utf-8")
                if transcript_path and transcript_path.is_file()
                else ""
            )
            valid_turns = [
                t for t in (loaded.turns if loaded else []) if (t.user or "").strip() and (t.assistant or "").strip()
            ]
            if (
                loaded is None
                or len(state.turns) < 2
                or len(valid_turns) < 2
                or not any(t.success for t in valid_turns)
                or "Turn 1" not in transcript_text
                or "Turn 2" not in transcript_text
            ):
                return VerifyCheckResult(
                    num=14,
                    id="chat-mode",
                    title="Chat mode",
                    status="FAIL",
                    reason=(
                        f"Expected >=2 recorded chat turns with replies & transcript, "
                        f"got state={len(state.turns)}, persisted={len(valid_turns)}"
                    ),
                    safe_reason="Chat transcript failed to record 2 real turns",
                    failing_step="chat transcript check",
                )
            return VerifyCheckResult(
                num=14,
                id="chat-mode",
                title="Chat mode",
                status="PASS",
                reason=f"2 real turns completed & persisted ({len(valid_turns)} turn(s) in transcript.md)",
                safe_reason="Scripted 2-turn chat transcript verified",
            )
        finally:
            if chat_dir is not None:
                try:
                    shutil.rmtree(chat_dir, ignore_errors=True)
                except Exception:
                    pass


async def _check_15_scheduler(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.test_page import LocalTestServer
    from spark_cli.providers.factory import get_provider
    from spark_cli.schedule.scheduler import add_schedule, load_schedules, remove_schedule, run_schedule_now

    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider") or get_provider(cfg)

    with LocalTestServer() as srv:
        entry = add_schedule(
            "0 0 1 1 *",
            "Summarize this local test page cleanly",
            url=f"{srv.base_url}/",
            recipe="page-summarizer",
            profile=f"{cfg.profile}_verify_sched",
        )
        try:
            done_entry = await run_schedule_now(
                entry.id,
                config=cfg,
                provider=provider,
                console=ctx["console"],
            )
            if done_entry.last_status != "ok" or not done_entry.last_run_at:
                return VerifyCheckResult(
                    num=15,
                    id="scheduler",
                    title="Scheduler",
                    status="FAIL",
                    reason=f"Schedule finished with status={done_entry.last_status}: {done_entry.last_error or ''}",
                    safe_reason="Scheduler run-now did not succeed cleanly",
                    failing_step="run_schedule_now",
                )
        finally:
            try:
                remove_schedule(entry.id)
            except Exception:
                pass
        if any(s.id == entry.id for s in load_schedules()):
            return VerifyCheckResult(
                num=15,
                id="scheduler",
                title="Scheduler",
                status="FAIL",
                reason="Removed schedule entry still exists in schedules.json",
                safe_reason="Scheduler cleanup failed",
                failing_step="remove_schedule",
            )
        return VerifyCheckResult(
            num=15,
            id="scheduler",
            title="Scheduler",
            status="PASS",
            reason="Added, ran mock schedule with non-empty result, and removed cleanly",
            safe_reason="Scheduler add / run-now / remove verified",
        )


async def _check_16_gmail_send(ctx: dict[str, Any]) -> VerifyCheckResult:
    ctx["console"].print(
        f"[{CYAN}]Gmail send (manual only):[/] Run yourself when ready:\n  [bold]{GMAIL_SEND_MANUAL_CMD}[/bold]"
    )
    return VerifyCheckResult(
        num=16,
        id="gmail-send",
        title="Gmail send (manual only)",
        status="MANUAL",
        reason=f"manual: run `{GMAIL_SEND_MANUAL_CMD}`",
        safe_reason="manual: never auto-tested",
    )


def _list_child_browser_pids() -> set[int]:
    """Return PIDs of descendant chromium/chrome processes for zombie checks."""
    try:
        import psutil

        cur = psutil.Process(os.getpid())
        out: set[int] = set()
        for ch in cur.children(recursive=True):
            try:
                nm = (ch.name() or "").lower()
                if "chrom" in nm or "headless_shell" in nm:
                    out.add(ch.pid)
            except Exception:
                continue
        return out
    except Exception:
        return set()


async def _check_17_jobs_mock(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.browser.test_page import LocalTestServer
    from spark_cli.config import get_outputs_dir
    from spark_cli.jobs.manager import JobManager
    from spark_cli.jobs.ui import render_jobs_table
    from spark_cli.main import app
    from spark_cli.providers.base import BaseProvider
    from spark_cli.providers.factory import get_provider
    from spark_cli.safety.audit import clear_stop_file, is_stop_requested, write_stop_file
    from typer.testing import CliRunner

    cfg: SparkConfig = ctx["cfg"]
    base_prov = ctx.get("provider") or get_provider(cfg)

    class _CountingSerializedProvider(BaseProvider):
        def __init__(self, inner: BaseProvider) -> None:
            self._inner = inner

        @property
        def name(self) -> str:
            return self._inner.name

        @property
        def supports_vision(self) -> bool:
            return self._inner.supports_vision

        @property
        def model(self) -> str:
            return str(getattr(self._inner, "model", self._inner.name))

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            time.sleep(0.35)
            return self._inner.chat(messages, **kwargs)

        def chat_json(self, messages: list[dict[str, Any]], json_schema: dict[str, Any], temperature: float = 0.1, **kwargs: Any) -> str:
            time.sleep(0.35)
            return self._inner.chat_json(messages, json_schema, temperature=temperature, **kwargs)

        def embed(self, texts: list[str]) -> list[list[float]]:
            return self._inner.embed(texts)

    sum_dir = get_outputs_dir() / "summaries"
    before_sums = set(sum_dir.iterdir()) if sum_dir.is_dir() else set()
    prov = _CountingSerializedProvider(base_prov)

    with tempfile.TemporaryDirectory(prefix="spark_verify_jobs_m_") as td:
        td_p = Path(td)
        jobs_file = td_p / "jobs.json"
        cli_runner = CliRunner()

        # Verify CLI `spark bg` submits & persists a job cleanly (without spawning OS daemon)
        old_home = os.environ.get("HOME")
        old_sh = os.environ.get("SPARK_HOME")
        try:
            os.environ["HOME"] = str(td_p)
            os.environ["SPARK_HOME"] = str(td_p / ".spark")
            ensure_spark_home()
            r_cli = cli_runner.invoke(
                app,
                ["bg", "--recipe", "page-summarizer", "--arg", "url=https://example.com", "--no-start"],
            )
            if r_cli.exit_code != 0 or "Queued background job" not in r_cli.output:
                return VerifyCheckResult(
                    num=17,
                    id="jobs-mock",
                    title="Background jobs (mock pages)",
                    status="FAIL",
                    reason=f"spark bg CLI failed: {r_cli.output[:120]}",
                    safe_reason="spark bg CLI queuing failed",
                    failing_step="spark bg CLI",
                )
        finally:
            if old_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = old_home
            if old_sh is None:
                os.environ.pop("SPARK_HOME", None)
            else:
                os.environ["SPARK_HOME"] = old_sh

        with LocalTestServer() as srv:
            # Test A: 2 concurrent workers + 3rd queued + distinct tabs + model queue serialization
            cfg_pool = cfg.model_copy(update={"max_workers": 2, "parallel_model_slots": 1, "fast_model": ""})
            mgr = JobManager(
                config=cfg_pool,
                provider=prov,
                jobs_path=jobs_file,
                free_ram_mb_fn=lambda: 4096,
                headless=True,
                notify_fn=lambda *a, **kw: None,
            )
            try:
                j1 = mgr.submit(
                    "Summarize local home page",
                    recipe="page-summarizer",
                    inputs={"url": f"{srv.base_url}/"},
                    url=f"{srv.base_url}/",
                )
                j2 = mgr.submit(
                    "Summarize local scrape page",
                    recipe="page-summarizer",
                    inputs={"url": f"{srv.base_url}/scrape"},
                    url=f"{srv.base_url}/scrape",
                )
                j3 = mgr.submit(
                    "Summarize local form page",
                    recipe="page-summarizer",
                    inputs={"url": f"{srv.base_url}/form"},
                    url=f"{srv.base_url}/form",
                )
                await mgr.dispatch_ready()
                j3_queued_reason = j3.waiting_reason or ""
                if j3.status != "queued" or "worker pool busy" not in j3_queued_reason:
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason=f"3rd job expected queued with worker-pool reason; got status={j3.status}, reason={j3_queued_reason}",
                        safe_reason="Worker pool cap failed on 3rd job",
                        failing_step="worker pool cap",
                    )

                await mgr.wait_until_idle(timeout=90.0)
                if not all(j.status == "done" for j in (j1, j2, j3)):
                    statuses = {j.id: (j.status, j.error) for j in (j1, j2, j3)}
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason=f"Mock background jobs failed: {statuses}",
                        safe_reason="Mock background job did not reach done",
                        failing_step="wait_until_idle",
                    )
                tabs = {j1.tab_id, j2.tab_id, j3.tab_id}
                if None in tabs or len(tabs) != 3:
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason=f"Expected 3 distinct tabs, got {tabs}",
                        safe_reason="Background job tab isolation check failed",
                        failing_step="tab isolation",
                    )
                total_wait = sum(j.llm_wait_s for j in (j1, j2, j3))
                if total_wait <= 0.0:
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason=f"Model queue did not record wait time across parallel jobs (total_wait={total_wait})",
                        safe_reason="ModelQueue wait serialization check failed",
                        failing_step="model queue wait",
                    )
                render_buf = StringIO()
                render_jobs_table(mgr.list_jobs(), console=Console(file=render_buf, width=120, no_color=True))
                if "done" not in render_buf.getvalue().lower():
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason="render_jobs_table output missing done rows",
                        safe_reason="/jobs table rendering failed",
                        failing_step="render_jobs_table",
                    )
            finally:
                await mgr.shutdown()

            # Test B: Low-memory RAM guard + STOP kill switch within 10s
            async def _slow_runner(job: Any, _adapter: Any, _mgr: Any) -> dict[str, Any]:
                for _ in range(40):
                    await asyncio.sleep(0.1)
                    if is_stop_requested():
                        raise RuntimeError("STOP observed")
                return {"success": True, "result": "ok"}

            cfg_ram = cfg.model_copy(update={"max_workers": 2, "min_free_ram_mb": 1200})
            mgr_ram = JobManager(
                config=cfg_ram,
                jobs_path=td_p / "jobs_ram.json",
                free_ram_mb_fn=lambda: 100,
                runner_fn=_slow_runner,
                headless=True,
                notify_fn=lambda *a, **kw: None,
            )
            try:
                r1 = mgr_ram.submit("Hold slot 1", url=f"{srv.base_url}/")
                r2 = mgr_ram.submit("Wait low ram", url=f"{srv.base_url}/scrape")
                await mgr_ram.dispatch_ready()
                if r1.status != "running" or r2.status != "queued" or r2.waiting_reason != "low memory":
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason=f"Low-RAM guard mismatch: r1={r1.status}, r2={r2.status} ({r2.waiting_reason})",
                        safe_reason="Low-memory RAM guard failed",
                        failing_step="RAM guard",
                    )
                t_stop0 = time.monotonic()
                write_stop_file()
                await asyncio.wait_for(mgr_ram.wait_until_idle(timeout=10.0), timeout=10.0)
                stop_dt = time.monotonic() - t_stop0
                if r1.status != "cancelled" or r2.status != "cancelled" or stop_dt > 10.0:
                    return VerifyCheckResult(
                        num=17,
                        id="jobs-mock",
                        title="Background jobs (mock pages)",
                        status="FAIL",
                        reason=f"STOP cancellation mismatch: r1={r1.status}, r2={r2.status}, elapsed={stop_dt:.1f}s",
                        safe_reason="STOP kill switch failed on background jobs",
                        failing_step="STOP cancel",
                    )
            finally:
                clear_stop_file()
                await mgr_ram.shutdown()

    after_sums = set(sum_dir.iterdir()) if sum_dir.is_dir() else set()
    for new_sum in after_sums - before_sums:
        try:
            new_sum.unlink(missing_ok=True)
        except OSError:
            pass

    return VerifyCheckResult(
        num=17,
        id="jobs-mock",
        title="Background jobs (mock pages)",
        status="PASS",
        reason=f"3 mock jobs done (distinct tabs, queue wait={total_wait:.2f}s, pool/RAM cap & STOP<{stop_dt:.1f}s)",
        safe_reason="Mock parallel jobs, tab isolation, RAM/pool cap, model queue, STOP verified",
    )


async def _check_18_jobs_real(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.config import get_outputs_dir
    from spark_cli.jobs.manager import JobManager
    from spark_cli.providers.factory import get_provider

    cfg: SparkConfig = ctx["cfg"]
    provider = ctx.get("provider") or get_provider(cfg)
    urls: dict[str, str] = ctx.get("urls") or {}
    u1 = urls.get("jobs_real_1", "https://example.com")
    u2 = urls.get("jobs_real_2", "https://example.org")

    sum_dir = get_outputs_dir() / "summaries"
    before_sums = set(sum_dir.iterdir()) if sum_dir.is_dir() else set()
    pids_before = _list_child_browser_pids()

    with tempfile.TemporaryDirectory(prefix="spark_verify_jobs_r_") as td:
        jobs_file = Path(td) / "jobs.json"
        cfg_par = cfg.model_copy(
            update={
                "max_workers": 2,
                "min_free_ram_mb": min(int(getattr(cfg, "min_free_ram_mb", 1200)), 300),
            }
        )
        mgr = JobManager(
            config=cfg_par,
            provider=provider,
            jobs_path=jobs_file,
            free_ram_mb_fn=lambda: max(400, int(getattr(cfg_par, "min_free_ram_mb", 300))),
            headless=True,
            notify_fn=lambda *a, **kw: None,
        )
        t0 = time.monotonic()
        try:
            j1 = mgr.submit("Summarize public page 1", recipe="page-summarizer", inputs={"url": u1}, url=u1)
            j2 = mgr.submit("Summarize public page 2", recipe="page-summarizer", inputs={"url": u2}, url=u2)
            await mgr.wait_until_idle(timeout=150.0)
            elapsed_par = max(0.01, time.monotonic() - t0)
        finally:
            await mgr.shutdown()

    # Give Chromium child exit up to 2s to reap cleanly
    for _ in range(10):
        extra_pids = _list_child_browser_pids() - pids_before
        if not extra_pids:
            break
        await asyncio.sleep(0.2)
    extra_pids = _list_child_browser_pids() - pids_before

    after_sums = set(sum_dir.iterdir()) if sum_dir.is_dir() else set()
    new_sum_files = sorted(after_sums - before_sums, key=lambda p: p.name)

    def _extract_summary_path(job: Any) -> Optional[Path]:
        txt = str(getattr(job, "result", "") or "")
        m = re.search(r"((?:/|[A-Za-z]:\\)\S+\.md)\b", txt)
        if m:
            cand = Path(m.group(1))
            if cand.is_file():
                return cand
        return None

    verified_paths: set[Path] = set()
    for job in (j1, j2):
        ep = _extract_summary_path(job)
        if ep is not None and ep.stat().st_size > 20 and ep.read_text(encoding="utf-8", errors="ignore").strip():
            verified_paths.add(ep)
    if len(verified_paths) < 2:
        for p in new_sum_files:
            if p.is_file() and p.stat().st_size > 20 and p.read_text(encoding="utf-8", errors="ignore").strip():
                verified_paths.add(p)

    for p in set(new_sum_files) | verified_paths:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass

    if j1.status != "done" or j2.status != "done":
        return VerifyCheckResult(
            num=18,
            id="jobs-real",
            title="Background jobs (REAL read-only)",
            status="FAIL",
            reason=f"Parallel jobs incomplete: j1={j1.status} ({j1.error}), j2={j2.status} ({j2.error})",
            safe_reason="Parallel real page-summarizer jobs failed",
            failing_step="parallel run",
        )
    if any("already in use" in str(x or "").lower() for x in (j1.error, j2.error, j1.result, j2.result)):
        return VerifyCheckResult(
            num=18,
            id="jobs-real",
            title="Background jobs (REAL read-only)",
            status="FAIL",
            reason="Profile-lock error occurred between parallel tabs",
            safe_reason="Parallel jobs hit profile lock error",
            failing_step="shared browser context",
        )
    if not j1.tab_id or not j2.tab_id or j1.tab_id == j2.tab_id:
        return VerifyCheckResult(
            num=18,
            id="jobs-real",
            title="Background jobs (REAL read-only)",
            status="FAIL",
            reason=f"Jobs did not receive distinct tabs: {j1.tab_id}, {j2.tab_id}",
            safe_reason="Tab isolation failed on parallel jobs",
            failing_step="tab_id",
        )
    if not (j1.result or "").strip() or not (j2.result or "").strip() or len(verified_paths) < 2:
        return VerifyCheckResult(
            num=18,
            id="jobs-real",
            title="Background jobs (REAL read-only)",
            status="FAIL",
            reason=f"Expected 2 distinct non-empty summary files, got {len(verified_paths)}",
            safe_reason="Parallel jobs did not produce 2 summary files",
            failing_step="summary verification",
        )
    if extra_pids:
        return VerifyCheckResult(
            num=18,
            id="jobs-real",
            title="Background jobs (REAL read-only)",
            status="FAIL",
            reason=f"Leftover browser process(es) after shutdown: {sorted(extra_pids)}",
            safe_reason="Leftover browser process after parallel shutdown",
            failing_step="zombie check",
        )

    def _job_dur(job: Any) -> float:
        try:
            s_t = datetime.fromisoformat(str(job.started_at))
            e_t = datetime.fromisoformat(str(job.finished_at))
            return max(0.01, (e_t - s_t).total_seconds())
        except Exception:
            return elapsed_par

    seq_est = _job_dur(j1) + _job_dur(j2)
    ctx["console"].print(
        f"[{CYAN}]Parallel 2-site timing:[/] parallel={elapsed_par:.1f}s vs sequential_est={seq_est:.1f}s "
        f"(tabs: {j1.tab_id}, {j2.tab_id}; wait={j1.llm_wait_s + j2.llm_wait_s:.2f}s)"
    )
    return VerifyCheckResult(
        num=18,
        id="jobs-real",
        title="Background jobs (REAL read-only)",
        status="PASS",
        reason=f"2 parallel summaries done (par={elapsed_par:.1f}s vs seq~{seq_est:.1f}s, 0 locks/zombies)",
        safe_reason=f"2 parallel public summaries passed (par={elapsed_par:.1f}s, seq~{seq_est:.1f}s)",
    )


async def _check_19_jobs_exclusive(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.main import app
    from typer.testing import CliRunner

    runner = CliRunner()
    with tempfile.TemporaryDirectory(prefix="spark_verify_excl_") as td:
        td_p = Path(td)
        old_home = os.environ.get("HOME")
        old_sh = os.environ.get("SPARK_HOME")
        try:
            os.environ["HOME"] = str(td_p)
            os.environ["SPARK_HOME"] = str(td_p / ".spark")
            ensure_spark_home()
            r1 = runner.invoke(app, ["bg", "--recipe", "gmail-send-files", "--no-start"])
            r2 = runner.invoke(app, ["bg", "spark verify-all", "--no-start"])
            r3 = runner.invoke(app, ["bg", "--recipe", "verify-all", "--no-start"])
            for label, res_cli in (("gmail-send-files", r1), ("verify-all task", r2), ("verify-all recipe", r3)):
                if res_cli.exit_code == 0 or "exclusive: runs alone" not in res_cli.output:
                    return VerifyCheckResult(
                        num=19,
                        id="jobs-exclusive",
                        title="Exclusive recipes guard",
                        status="FAIL",
                        reason=f"{label} was not refused cleanly (code={res_cli.exit_code}): {res_cli.output[:100]}",
                        safe_reason=f"Exclusive background guard failed for {label}",
                        failing_step="bg exclusive refusal",
                    )
            jobs_p = td_p / ".spark" / "jobs" / "jobs.json"
            if jobs_p.is_file():
                raw = json.loads(jobs_p.read_text(encoding="utf-8") or "[]")
                if raw:
                    return VerifyCheckResult(
                        num=19,
                        id="jobs-exclusive",
                        title="Exclusive recipes guard",
                        status="FAIL",
                        reason=f"Refused exclusive jobs left {len(raw)} entries in jobs.json",
                        safe_reason="Refused exclusive jobs persisted unexpectedly",
                        failing_step="jobs.json empty check",
                    )
        finally:
            if old_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = old_home
            if old_sh is None:
                os.environ.pop("SPARK_HOME", None)
            else:
                os.environ["SPARK_HOME"] = old_sh

    return VerifyCheckResult(
        num=19,
        id="jobs-exclusive",
        title="Exclusive recipes guard",
        status="PASS",
        reason="Refused gmail-send-files and verify-all in background (`exclusive: runs alone`)",
        safe_reason="Exclusive background job guard verified",
    )


async def _check_20_cleanup_list(ctx: dict[str, Any]) -> VerifyCheckResult:
    from spark_cli.cleanup import list_created_items, render_cleanup_list

    items = list_created_items()
    render_cleanup_list(items, console=ctx["console"], show_links=False)
    forms_n = sum(1 for it in items if str(it.get("type") or "") == "google-form")
    docs_n = sum(1 for it in items if str(it.get("type") or "") == "google-doc")
    return VerifyCheckResult(
        num=20,
        id="cleanup-list",
        title="Cleanup list",
        status="PASS",
        reason=f"Listed {len(items)} tracked item(s) ({forms_n} form(s), {docs_n} doc(s))",
        safe_reason=f"Cleanup list ok ({len(items)} item(s): {forms_n} forms, {docs_n} docs)",
    )


_CHECK_HANDLERS: dict[str, Callable[[dict[str, Any]], Awaitable[VerifyCheckResult]]] = {
    "local-model": _check_01_local_model,
    "browser-agent": _check_02_browser_agent,
    "page-summarizer": _check_03_page_summarizer,
    "google-session": _check_04_google_session,
    "google-form": _check_05_google_form,
    "google-docs": _check_06_google_docs,
    "classroom": _check_07_classroom,
    "gmail-read": _check_08_gmail_read,
    "youtube-studio": _check_09_youtube_studio,
    "file-index": _check_10_file_index,
    "office-pdf": _check_11_office_pdf,
    "safety": _check_12_safety,
    "queue-engine": _check_13_queue_engine,
    "chat-mode": _check_14_chat_mode,
    "scheduler": _check_15_scheduler,
    "gmail-send": _check_16_gmail_send,
    "jobs-mock": _check_17_jobs_mock,
    "jobs-real": _check_18_jobs_real,
    "jobs-exclusive": _check_19_jobs_exclusive,
    "cleanup-list": _check_20_cleanup_list,
}


async def _run_one_with_retries(
    spec: VerifyCheckSpec,
    ctx: dict[str, Any],
    *,
    timeout_s: float,
    max_attempts: int,
) -> VerifyCheckResult:
    handler = _CHECK_HANDLERS[spec.id]
    if spec.id == "gmail-send":
        return await handler(ctx)

    attempts = 0
    t0 = time.monotonic()
    last_res: Optional[VerifyCheckResult] = None
    max_tries = max(1, int(max_attempts))

    for attempt in range(1, max_tries + 1):
        attempts = attempt
        try:
            res = await asyncio.wait_for(handler(ctx), timeout=timeout_s)
            res.attempts = attempt
            if res.status in ("PASS", "SKIPPED", "MANUAL", "NEEDS_HUMAN"):
                res.elapsed_s = time.monotonic() - t0
                return res
            last_res = res
        except asyncio.TimeoutError:
            shot = await _capture_verify_screenshot(_safe_active_page(ctx), spec.id)
            last_res = VerifyCheckResult(
                num=spec.num,
                id=spec.id,
                title=spec.title,
                status="FAIL",
                reason=f"Timed out after {timeout_s:.0f}s",
                safe_reason=f"Timed out after {timeout_s:.0f}s",
                screenshot_path=shot,
                failing_step="timeout",
                attempts=attempt,
            )
        except Exception as exc:
            msg = redact_secrets(str(exc)).splitlines()[0][:140]
            shot = await _capture_verify_screenshot(_safe_active_page(ctx), spec.id)
            if _is_blocker_exception_or_text(msg):
                return VerifyCheckResult(
                    num=spec.num,
                    id=spec.id,
                    title=spec.title,
                    status="NEEDS_HUMAN",
                    elapsed_s=time.monotonic() - t0,
                    reason=msg,
                    safe_reason="Needs human sign-in or verification",
                    screenshot_path=shot,
                    failing_step="blocker",
                    attempts=attempt,
                )
            last_res = VerifyCheckResult(
                num=spec.num,
                id=spec.id,
                title=spec.title,
                status="FAIL",
                reason=msg or type(exc).__name__,
                safe_reason=f"{spec.id} error: {type(exc).__name__}",
                screenshot_path=shot,
                failing_step=type(exc).__name__,
                attempts=attempt,
            )
        finally:
            ctx["active_session"] = None

        if attempt < max_tries:
            await asyncio.sleep(0.5)

    assert last_res is not None
    last_res.elapsed_s = time.monotonic() - t0
    last_res.attempts = attempts
    return last_res


def render_verify_summary(report: VerifyAllReport, console: Optional[Console] = None) -> None:
    """Render final summary table, optional STABILITY repeat table, and cleanup reminder list."""
    con = console or create_console()
    tbl = Table(
        title=f"[bold {CYAN}]Spark Verify-All Final Report[/]",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("#", justify="right", width=3)
    tbl.add_column("Feature", style="bold", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Time", justify="right", width=7)
    tbl.add_column("Reason / Screenshot")

    for r in report.results:
        col = OUTCOME_COLORS.get(r.status, DIM_GRAY)
        status_txt = f"[{col}]{r.status}[/{col}]"
        note = r.reason
        if r.screenshot_path:
            note += f"\n[{DIM_GRAY}]Screenshot: {r.screenshot_path}[/{DIM_GRAY}]"
        if r.failing_step and r.status == "FAIL":
            note += f" [{DIM_GRAY}](step: {r.failing_step})[/{DIM_GRAY}]"
        tbl.add_row(str(r.num), r.title, status_txt, f"{r.elapsed_s:.1f}s", note)

    con.print(tbl)

    if report.repeat_count > 1 and report.stability:
        stab_tbl = Table(
            title=f"[bold {YELLOW}]STABILITY (Repeat {report.repeat_count})[/]",
            box=box.ROUNDED,
            border_style=ORANGE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        stab_tbl.add_column("#", justify="right", width=3)
        stab_tbl.add_column("Feature", style="bold", no_wrap=True)
        stab_tbl.add_column("Passes", justify="right", width=8)
        stab_tbl.add_column("Outcomes")
        stab_tbl.add_column("Avg Time", justify="right", width=8)
        for cid, entry in report.stability.items():
            runs = int(entry.get("runs") or 0)
            passes = int(entry.get("pass_count") or 0)
            fails = int(entry.get("fail_count") or 0)
            ratio_col = GREEN if passes == runs and runs > 0 else (RED if fails > 0 else YELLOW)
            outcomes_str = ", ".join(str(s) for s in entry.get("statuses", []))
            stab_tbl.add_row(
                str(entry.get("num") or ""),
                str(entry.get("title") or cid),
                f"[{ratio_col}]{passes}/{runs}[/{ratio_col}]",
                outcomes_str,
                f"{float(entry.get('avg_elapsed_s') or 0.0):.1f}s",
            )
        con.print(stab_tbl)

    if report.cleanup_items:
        lines = "\n".join(f"• {item}" for item in report.cleanup_items)
    else:
        lines = "• No leftover test items to delete."
    con.print(
        Panel(
            f"[bold]CLEANUP LIST[/bold]\n{lines}\n\n"
            f"[bold]Manual Gmail-send verification:[/bold] {GMAIL_SEND_MANUAL_CMD}",
            box=box.ROUNDED,
            border_style=ORANGE,
            title=f"[bold {YELLOW}]Cleanup & Manual Next Steps[/]",
        )
    )


async def run_verify_all(
    *,
    only: Optional[list[str]] = None,
    list_only: bool = False,
    repeat: int = 1,
    stop_on_fail: bool = False,
    cfg: Optional[SparkConfig] = None,
    provider: Optional[Any] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    urls: Optional[dict[str, str]] = None,
    work_root: Optional[Path] = None,
    timeout_s: float = DEFAULT_VERIFY_TIMEOUT_S,
    max_attempts: int = DEFAULT_VERIFY_ATTEMPTS,
    handlers_override: Optional[dict[str, Callable[[dict[str, Any]], Awaitable[VerifyCheckResult]]]] = None,
) -> Optional[VerifyAllReport]:
    """Run selected Spark feature verifications one-by-one after exact YES confirmation."""
    con = console or create_console()
    config = cfg or load_config()
    ensure_spark_home()
    repeat_n = max(1, int(repeat))

    if list_only:
        render_verify_list(con)
        return None

    targets = resolve_verify_targets(only)
    render_verify_plan(targets, con)
    if repeat_n > 1:
        con.print(f"[{CYAN}]Repeat mode:[/] {repeat_n} full pass(es){' (stop-on-fail enabled)' if stop_on_fail else ''}.")

    if not _prompt_exact_yes(console=con, input_fn=input_fn):
        con.print(f"[{YELLOW}]Cancelled: did not receive exact 'YES'.[/]")
        return None

    ctx: dict[str, Any] = {
        "cfg": config,
        "provider": provider,
        "console": con,
        "urls": urls or {},
        "work_root": work_root,
        "active_session": None,
    }

    old_handlers = dict(_CHECK_HANDLERS)
    if handlers_override:
        _CHECK_HANDLERS.update(handlers_override)

    results: list[VerifyCheckResult] = []
    cleanup_items: list[str] = []
    try:
        total = len(targets)
        stopped_early = False
        for run_idx in range(1, repeat_n + 1):
            if repeat_n > 1:
                con.print(f"\n[bold {YELLOW}]=== Verify Pass {run_idx}/{repeat_n} ===[/bold {YELLOW}]")
            # Clear per-run created-item state between independent passes
            ctx.pop("_verify_form_edit_url", None)
            ctx.pop("_verify_doc_state", None)

            for idx, spec in enumerate(targets, 1):
                con.print(f"[{CYAN}][{idx}/{total}] Running {spec.id} ({spec.title})...[/]")
                res = await _run_one_with_retries(
                    spec,
                    ctx,
                    timeout_s=timeout_s,
                    max_attempts=max_attempts,
                )
                results.append(res)
                cleanup_items.extend(res.cleanup_items)
                col = OUTCOME_COLORS.get(res.status, DIM_GRAY)
                con.print(
                    f"  -> [{col}]{res.status}[/{col}] ({res.elapsed_s:.1f}s) {res.reason}"
                )
                if spec.num >= 9 and ctx.get("shared_profile_session") is not None:
                    try:
                        await ctx["shared_profile_session"].close()
                    except Exception:
                        pass
                    ctx["shared_profile_session"] = None
                if stop_on_fail and res.status == "FAIL":
                    con.print(f"[{RED}]Stopping early (--stop-on-fail) after {spec.id} FAIL.[/]")
                    stopped_early = True
                    break

            # Close shared profile browser cleanly at the end of each pass
            shared_end = ctx.get("shared_profile_session")
            if shared_end is not None:
                try:
                    await shared_end.close()
                except Exception:
                    pass
                ctx["shared_profile_session"] = None
            if stopped_early:
                break
    finally:
        shared_sess = ctx.get("shared_profile_session")
        if shared_sess is not None:
            try:
                await shared_sess.close()
            except Exception:
                pass
            ctx["shared_profile_session"] = None
        if handlers_override:
            _CHECK_HANDLERS.clear()
            _CHECK_HANDLERS.update(old_handlers)

    _persist_verify_results_to_status_json(results, config)

    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    stability: dict[str, dict[str, Any]] = {}
    if repeat_n > 1:
        for spec in targets:
            rows = [r for r in results if r.id == spec.id]
            if not rows:
                continue
            avg_t = sum(r.elapsed_s for r in rows) / max(1, len(rows))
            stability[spec.id] = {
                "num": spec.num,
                "title": spec.title,
                "runs": len(rows),
                "pass_count": sum(1 for r in rows if r.status == "PASS"),
                "fail_count": sum(1 for r in rows if r.status == "FAIL"),
                "skip_count": sum(1 for r in rows if r.status == "SKIPPED"),
                "needs_human_count": sum(1 for r in rows if r.status == "NEEDS_HUMAN"),
                "manual_count": sum(1 for r in rows if r.status == "MANUAL"),
                "avg_elapsed_s": round(avg_t, 2),
                "statuses": [r.status for r in rows],
            }

    report = VerifyAllReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        results=results,
        cleanup_items=cleanup_items,
        counts=counts,
        repeat_count=repeat_n,
        stability=stability,
    )
    render_verify_summary(report, con)
    return report
