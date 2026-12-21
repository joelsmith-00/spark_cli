"""Deterministic YouTube Studio bulk upload recipe built on Stage 7.5B JobQueue."""

from __future__ import annotations

import asyncio
import builtins
import csv
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urlparse

from playwright.async_api import Page
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import ClickAction
from spark_cli.agent.snapshot import take_snapshot
from spark_cli.browser import BrowserSession, SparkBrowserError, detect_blocker, wait_for_human
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.files.tools import file_info, find, format_duration, format_size
from spark_cli.providers.base import BaseProvider
from spark_cli.queue import (
    Job,
    JobQueue,
    QueueFatalError,
    create_queue,
    list_queues,
    load_queue,
    register_queue_handler,
    run_queue,
)
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.locators import force_english_url
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.confirm import ask_action_confirmation
from spark_cli.safety.paths import check_path
from spark_cli.safety.policy import load_domain_policy, resolve_effective_mode
from spark_cli.safety.risk import Risk, RiskLevel
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

DEFAULT_STUDIO_URL = "https://studio.youtube.com/?hl=en"
VALID_VISIBILITIES = ("private", "unlisted", "public")
MAX_YT_TITLE_LEN = 100
MAX_YT_DESC_LEN = 5000

_VIDEO_URL_RE = re.compile(
    r"https?://(?:youtu\.be/[A-Za-z0-9_-]+|(?:www\.)?youtube\.com/(?:watch\?v=[A-Za-z0-9_-]+|shorts/[A-Za-z0-9_-]+))",
    re.I,
)


def clean_youtube_title(raw: str, max_len: int = MAX_YT_TITLE_LEN) -> str:
    """Sanitize a filename stem or template title to comply with YouTube limits."""
    cleaned = (raw or "").replace("_", " ")
    cleaned = re.sub(r"[<>]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = "Untitled Video"
    return cleaned[:max_len].rstrip()


def build_youtube_description(
    template: Optional[str],
    *,
    title: str,
    filename_stem: str,
    max_len: int = MAX_YT_DESC_LEN,
) -> str:
    """Format optional description template without inventing unprovided claims."""
    if not template or not template.strip():
        return ""
    rendered = template.replace("{title}", title).replace("{filename}", filename_stem).replace("{stem}", filename_stem)
    rendered = rendered.replace("<", "").replace(">", "").strip()
    return rendered[:max_len]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest using bounded chunk reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_uploaded_video_hashes() -> dict[str, dict[str, str]]:
    """Scan saved youtube-upload queues for previously uploaded file SHA-256 hashes."""
    seen: dict[str, dict[str, str]] = {}
    for q in list_queues():
        if q.kind != "youtube-upload":
            continue
        for job in q.jobs:
            if job.status != "done":
                continue
            sha = str(job.payload.get("sha256") or "").strip()
            if sha:
                url = ""
                if isinstance(job.result, dict):
                    url = str(job.result.get("url") or "")
                seen[sha] = {
                    "queue_id": q.queue_id,
                    "title": str(job.payload.get("title") or ""),
                    "url": url,
                }
    return seen


def prompt_made_for_kids(
    input_fn: Optional[Callable[[str], str]] = None,
    console: Optional[Console] = None,
) -> str:
    """Require explicit user choice ('yes' or 'no') for YouTube's Made for Kids flag."""
    out = console or create_console()
    reader = input_fn or builtins.input
    while True:
        out.print(f"[{YELLOW}]Required by YouTube:[/] Is this upload Made for Kids? (no automatic default)")
        try:
            from spark_cli.ui.dashboard import paused_active_dashboard

            with paused_active_dashboard():
                ans = (reader("Made for kids? [yes/no]: ") or "").strip().lower()
        except (EOFError, KeyboardInterrupt) as exc:
            raise ValueError("Upload cancelled: '--made-for-kids yes|no' is required.") from exc
        if ans in ("yes", "y"):
            return "yes"
        if ans in ("no", "n"):
            return "no"
        out.print(f"[{RED}]Please answer 'yes' or 'no'.[/]")


def normalize_made_for_kids(val: Any) -> str:
    """Validate explicit yes/no value for made_for_kids; raise if missing."""
    if val is None or str(val).strip() == "":
        raise ValueError("Missing required parameter '--made-for-kids yes|no'.")
    low = str(val).strip().lower()
    if low in ("yes", "y", "true", "1"):
        return "yes"
    if low in ("no", "n", "false", "0"):
        return "no"
    raise ValueError(f"Invalid --made-for-kids value '{val}': expected 'yes' or 'no'.")


def _studio_content_url(studio_url: str, current_url: str = "") -> str:
    """Build the YouTube Studio Content list URL preserving channel ID or mock host roots."""
    parsed = urlparse(studio_url)
    base = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else "https://studio.youtube.com"
    if "youtube.com" in parsed.netloc.lower():
        m = re.search(r"/channel/([^/?#]+)", current_url or "")
        if m:
            return force_english_url(f"{base}/channel/{m.group(1)}/videos/upload")
        return force_english_url(f"{base}/videos/upload")
    return force_english_url(f"{base}/studio/content")


def _render_upload_preview(
    items: Sequence[dict[str, Any]],
    console: Console,
) -> None:
    """Render Stage 2.5 preview table of planned YouTube video uploads."""
    table = Table(
        title=f"[bold {YELLOW}]⚡ YouTube Upload Preview ({len(items)} videos)[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("File", style=f"bold {CYAN}")
    table.add_column("Size", justify="right", width=10)
    table.add_column("Duration", justify="right", width=9)
    table.add_column("Proposed Title")
    table.add_column("Visibility", width=10)
    table.add_column("Note", style="dim")

    for idx, it in enumerate(items, 1):
        note = "SKIP (already uploaded)" if it.get("already_uploaded") else "pending"
        table.add_row(
            str(idx),
            str(it.get("filename") or ""),
            format_size(int(it.get("size_bytes") or 0)),
            str(it.get("duration_human") or "—"),
            str(it.get("title") or ""),
            str(it.get("visibility") or "private"),
            note,
        )
    console.print(table)


def write_youtube_results_csv(rows: Sequence[dict[str, Any]], output_dir: Optional[Path] = None) -> Path:
    """Write upload results table (file, title, visibility, URL, status) to ~/.spark/outputs/youtube/<date>.csv."""
    ensure_spark_home()
    out_dir = output_dir or (get_spark_home() / "outputs" / "youtube")
    out_dir.mkdir(parents=True, exist_ok=True)
    date_slug = datetime.now().strftime("%Y-%m-%d")
    csv_path = out_dir / f"{date_slug}.csv"

    fieldnames = ["file", "title", "visibility", "url", "status"]
    existing_rows: list[dict[str, str]] = []
    if csv_path.exists():
        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                existing_rows = list(csv.DictReader(f))
        except Exception:
            existing_rows = []

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for prev in existing_rows:
            writer.writerow({k: prev.get(k, "") for k in fieldnames})
        for row in rows:
            writer.writerow({k: str(row.get(k, "") or "") for k in fieldnames})
    return csv_path


def render_youtube_results_panel(rows: Sequence[dict[str, Any]], csv_path: Path, console: Console) -> None:
    """Render final YouTube upload results panel in Stage 2.5 palette."""
    table = Table(
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("File", style=f"bold {CYAN}")
    table.add_column("Title")
    table.add_column("Visibility", width=10)
    table.add_column("URL")
    table.add_column("Status", width=10)
    for row in rows:
        st = str(row.get("status") or "")
        st_color = GREEN if st == "done" else (YELLOW if st == "skipped" else RED)
        table.add_row(
            str(row.get("file") or ""),
            str(row.get("title") or ""),
            str(row.get("visibility") or ""),
            str(row.get("url") or "—"),
            f"[{st_color}]{st}[/]",
        )
    console.print(
        Panel(
            table,
            title=f"[bold {YELLOW}]⚡ YouTube Upload Results[/] [dim]({csv_path})[/dim]",
            border_style=PURPLE,
            padding=(0, 1),
        )
    )


async def _capture_studio_debug(page: Page, slug: str) -> Optional[Path]:
    """Save failure screenshot and snapshot in ~/.spark/debug/7.5e/ (never committed to repo)."""
    try:
        dbg_dir = get_spark_home() / "debug" / "7.5e"
        dbg_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^a-z0-9_-]+", "_", slug.lower()).strip("_") or "studio"
        path = dbg_dir / f"{safe}.png"
        await page.screenshot(path=str(path))
        try:
            import json

            snap = await take_snapshot(page, include_screenshot=False)
            (dbg_dir / f"{safe}.json").write_text(
                json.dumps(
                    {"url": page.url, "title": snap.title, "prompt": snap.to_prompt()},
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        return path
    except Exception:
        return None


async def _detect_studio_stop_condition(page: Page) -> Optional[tuple[str, str]]:
    """Inspect current Studio page for login/2FA, captcha, daily limit, phone verify, policy/copyright, or upload failed."""
    cur_url = (page.url or "").lower()
    if any(k in cur_url for k in ("accounts.google.com", "/signin", "servicelogin")):
        return ("auth_login", "YouTube Studio requires Google sign-in.")

    blocker = await detect_blocker(page)
    if blocker == "login":
        return ("auth_login", "Sign-in screen detected.")
    if blocker == "2fa":
        return ("auth_2fa", "2-Step verification prompt detected.")
    if blocker == "captcha":
        return ("captcha", "CAPTCHA challenge detected; automated solving is blocked.")

    try:
        body_text = (await page.inner_text("body") or "").lower()
    except Exception:
        body_text = ""

    if any(p in body_text for p in ("daily upload limit reached", "upload limit reached", "exceeded the number of videos you can upload")):
        return ("daily_limit", "YouTube daily upload limit reached; stopping queue.")
    if any(p in body_text for p in ("verify your phone", "phone verification", "verify your channel", "get access to intermediate features")):
        return ("verification_required", "YouTube channel/phone verification is required before uploading.")
    if any(p in body_text for p in ("copyright strike", "copyright claim", "copyright block", "policy block", "violates youtube", "community guidelines strike", "removed for policy")):
        return ("policy_block", "Policy or copyright block detected in YouTube Studio.")
    if any(p in body_text for p in ("upload failed", "processing abandoned")):
        return ("upload_failed", "YouTube reported 'Upload failed'.")
    return None


async def _ensure_studio_ready(
    session: BrowserSession,
    studio_url: str,
    *,
    console: Console,
    dashboard: Optional[SparkDashboard] = None,
) -> None:
    """Open Studio URL with hl=en and handle login/2FA via wait_for_human or stop on hard blocks."""
    target = force_english_url(studio_url)
    await session.goto(target)
    await asyncio.sleep(0.5)

    # Wait briefly for Studio SPA hydration (Create button or known blocker/stop text)
    for _ in range(12):
        cond = await _detect_studio_stop_condition(session.page)
        if cond is not None:
            break
        create_btn = session.page.get_by_role("button", name=re.compile(r"^\s*Create\s*$", re.I)).first
        if await create_btn.count() > 0 and await create_btn.is_visible():
            return
        await asyncio.sleep(0.35)

    for _ in range(3):
        cond = await _detect_studio_stop_condition(session.page)
        if cond is None:
            return
        kind, msg = cond
        if kind in ("auth_login", "auth_2fa"):
            if dashboard is not None:
                dashboard.set_waiting(msg)
                dashboard.pause()
            try:
                await wait_for_human(
                    session,
                    "login" if kind == "auth_login" else "2fa",
                    console=console,
                )
            finally:
                if dashboard is not None:
                    dashboard.set_waiting(None)
                    dashboard.resume()
            await asyncio.sleep(0.5)
            continue
        await _capture_studio_debug(session.page, f"stop_{kind}")
        raise QueueFatalError(msg)


async def _find_first_visible(page: Page, factories: Sequence[tuple[str, Callable[[], Any]]], timeout_ms: int = 5000):
    """Return first visible locator matching any candidate factory."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while True:
        for desc, factory in factories:
            try:
                loc = factory()
                cnt = min(await loc.count(), 5)
                for i in range(cnt):
                    cand = loc.nth(i)
                    if await cand.is_visible():
                        return cand, desc
            except Exception:
                continue
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.15)
    tried = " | ".join(d for d, _ in factories)
    raise SparkBrowserError(f"Locator not visible after {timeout_ms}ms: [{tried}]")


async def _open_upload_dialog_and_attach(page: Page, file_path: Path) -> None:
    """Click Create -> Upload videos cleanly and attach file via Playwright (no OS file dialog)."""
    # Click Create -> Upload videos unless an upload dialog / Select files control is already open
    file_inp = page.locator('input[type="file"]').first
    select_vis = page.get_by_role("button", name=re.compile(r"Select files", re.I)).first
    dialog_already_open = (
        (await file_inp.count() > 0 and await file_inp.is_visible())
        or (await select_vis.count() > 0 and await select_vis.is_visible())
    )
    if not dialog_already_open:
        create_btn, _ = await _find_first_visible(
            page,
            [
                ('role=button name~"Create"', lambda: page.get_by_role("button", name=re.compile(r"^\s*Create\s*$", re.I))),
                ('[aria-label="Create" i]', lambda: page.locator('[aria-label="Create" i], #create-icon')),
            ],
            timeout_ms=6000,
        )
        await create_btn.click()
        await asyncio.sleep(0.25)

        upload_item, _ = await _find_first_visible(
            page,
            [
                ('role=menuitem name~"Upload videos"', lambda: page.get_by_role("menuitem", name=re.compile(r"Upload videos", re.I))),
                ('role=button name~"Upload videos"', lambda: page.get_by_role("button", name=re.compile(r"Upload videos", re.I))),
                ('text~"Upload videos"', lambda: page.get_by_text(re.compile(r"Upload videos", re.I))),
            ],
            timeout_ms=5000,
        )
        await upload_item.click()
        await asyncio.sleep(0.3)

    # Prefer direct set_input_files on <input type="file"> when mounted; fall back to filechooser on Select files
    file_inp = page.locator('input[type="file"]').first
    if await file_inp.count() > 0:
        await file_inp.set_input_files(str(file_path))
        await asyncio.sleep(0.35)
        return

    select_btn, _ = await _find_first_visible(
        page,
        [
            ('role=button name~"Select files"', lambda: page.get_by_role("button", name=re.compile(r"Select files", re.I))),
            ('#select-files-button', lambda: page.locator("#select-files-button")),
        ],
        timeout_ms=5000,
    )
    async with page.expect_file_chooser(timeout=5000) as fc_info:
        await select_btn.click()
    chooser = await fc_info.value
    await chooser.set_files(str(file_path))
    await asyncio.sleep(0.35)


async def _fill_studio_textbox(loc: Any, text: str) -> None:
    """Fill YouTube Studio textboxes supporting both input/textarea and contenteditable."""
    await loc.scroll_into_view_if_needed()
    await loc.click()
    is_ce = await loc.evaluate("el => Boolean(el.isContentEditable)")
    if is_ce:
        await loc.press("Control+a")
        await loc.press("Backspace")
        if text:
            await loc.type(text, delay=8)
    else:
        await loc.fill(text)


async def _extract_video_url_from_page(page: Page) -> str:
    """Extract youtu.be or youtube.com/watch URL displayed in the Studio upload dialog (piercing Shadow DOM)."""
    hrefs = await page.evaluate(
        """() => {
            const results = [];
            const visit = (root) => {
                if (!root) return;
                root.querySelectorAll('a[href], [aria-label*="Video link" i], input[readonly]').forEach(el => {
                    const val = el.getAttribute('href') || el.value || el.innerText || '';
                    if (val) results.push(val);
                });
                root.querySelectorAll('*').forEach(el => {
                    if (el.shadowRoot) visit(el.shadowRoot);
                });
            };
            visit(document);
            return results;
        }"""
    )
    for item in hrefs:
        m = _VIDEO_URL_RE.search(str(item))
        if m:
            return m.group(0)
        m_edit = re.search(r"/video/([A-Za-z0-9_-]{6,})/edit", str(item))
        if m_edit:
            return f"https://youtu.be/{m_edit.group(1)}"
    try:
        body = await page.inner_text("body")
        m = _VIDEO_URL_RE.search(body or "")
        if m:
            return m.group(0)
    except Exception:
        pass
    return ""


async def _verify_video_in_studio_content(
    page: Page,
    studio_url: str,
    expected_title: str,
    expected_visibility: str,
) -> tuple[bool, str]:
    """Navigate to Studio Content (via Content menuitem or direct URL) and verify title + visibility."""
    cur_url = (page.url or "").lower()
    if "/videos/upload" not in cur_url and "/studio/content" not in cur_url:
        navigated = False
        for loc_fn in (
            lambda: page.get_by_role("menuitem", name=re.compile(r"^\s*Content\s*$", re.I)).first,
            lambda: page.get_by_role("link", name=re.compile(r"^\s*Content\s*$", re.I)).first,
        ):
            try:
                loc = loc_fn()
                if await loc.count() > 0 and await loc.is_visible():
                    await loc.click()
                    await asyncio.sleep(1.2)
                    navigated = True
                    break
            except Exception:
                continue
        if not navigated:
            content_url = _studio_content_url(studio_url, page.url or "")
            await page.goto(content_url, wait_until="domcontentloaded", timeout=15000)
            await asyncio.sleep(0.8)

    cond = await _detect_studio_stop_condition(page)
    if cond is not None:
        return False, cond[1]

    for _ in range(16):
        found = await page.evaluate(
            """({title, vis}) => {
                const tLow = title.toLowerCase();
                const vLow = vis.toLowerCase();
                const rows = [];
                const collectRows = (root) => {
                    if (!root) return;
                    root.querySelectorAll('[role="row"], tr, ytcp-video-row').forEach(r => rows.push(r));
                    root.querySelectorAll('*').forEach(el => {
                        if (el.shadowRoot) collectRows(el.shadowRoot);
                    });
                };
                collectRows(document);
                for (const row of rows) {
                    const txt = (row.innerText || '').toLowerCase();
                    if (txt.includes(tLow) && txt.includes(vLow)) {
                        const anchors = Array.from(row.querySelectorAll('a[href]'));
                        for (const a of anchors) {
                            const href = a.getAttribute('href') || a.href || '';
                            if (href.includes('youtu.be/') || href.includes('/watch?v=')) {
                                return { ok: true, href: a.href || href };
                            }
                            const m = href.match(/\\/video\\/([A-Za-z0-9_-]{6,})\\/edit/);
                            if (m) {
                                return { ok: true, href: 'https://youtu.be/' + m[1] };
                            }
                        }
                        return { ok: true, href: '' };
                    }
                }
                const full = (document.body.innerText || '').toLowerCase();
                if (full.includes(tLow) && full.includes(vLow)) {
                    return { ok: true, href: '' };
                }
                return { ok: false, href: '' };
            }""",
            {"title": expected_title, "vis": expected_visibility},
        )
        if found and found.get("ok"):
            return True, str(found.get("href") or "")
        await asyncio.sleep(0.5)

    return False, f"Video '{expected_title}' with visibility '{expected_visibility}' not found in Studio Content."


async def upload_single_video_in_studio(
    job: Job,
    queue: JobQueue,
    *,
    session: BrowserSession,
    console: Console,
    dashboard: Optional[SparkDashboard] = None,
) -> dict[str, Any]:
    """Upload one video job through YouTube Studio dialog and verify it in Studio Content."""
    studio_url = str(queue.meta.get("studio_url") or DEFAULT_STUDIO_URL)
    file_path = Path(str(job.payload["file_path"]))
    title = str(job.payload["title"])
    description = str(job.payload.get("description") or "")
    visibility = str(job.payload.get("visibility") or "private").lower()
    made_for_kids = str(job.payload["made_for_kids"]).lower()
    playlist = job.payload.get("playlist")
    size_bytes = int(job.payload.get("size_bytes") or 0)

    # Guard fail-twice on 'Upload failed'
    upload_fail_count = int(job.payload.get("_upload_failed_count") or 0)

    try:
        await _ensure_studio_ready(session, studio_url, console=console, dashboard=dashboard)
        page = session.page

        await _open_upload_dialog_and_attach(page, file_path)

        # Check immediate stop conditions (daily limit / verification / captcha)
        cond = await _detect_studio_stop_condition(page)
        if cond is not None:
            kind, msg = cond
            await _capture_studio_debug(page, f"{job.id}_{kind}")
            if kind == "upload_failed":
                upload_fail_count += 1
                job.payload["_upload_failed_count"] = upload_fail_count
                if upload_fail_count >= 2:
                    raise QueueFatalError(f"YouTube reported 'Upload failed' twice for '{file_path.name}'; stopping queue.")
                raise RuntimeError(msg)
            raise QueueFatalError(msg)

        # Step 1: Details (Title, Description, optional Playlist, Made for Kids)
        title_box, _ = await _find_first_visible(
            page,
            [
                ('role=textbox name~"Title"', lambda: page.get_by_role("textbox", name=re.compile(r"title", re.I))),
                ('[aria-label*="Add a title" i]', lambda: page.locator('[aria-label*="Add a title" i]')),
                ('#title-textarea [contenteditable="true"], #title-textarea input', lambda: page.locator('#title-textarea [contenteditable="true"], #title-textarea input')),
            ],
            timeout_ms=8000,
        )
        await _fill_studio_textbox(title_box, title)

        if description:
            desc_box, _ = await _find_first_visible(
                page,
                [
                    ('role=textbox name~"Description"', lambda: page.get_by_role("textbox", name=re.compile(r"description|tell viewers", re.I))),
                    ('[aria-label*="Tell viewers" i]', lambda: page.locator('[aria-label*="Tell viewers" i]')),
                    ('#description-textarea [contenteditable="true"], #description-textarea textarea', lambda: page.locator('#description-textarea [contenteditable="true"], #description-textarea textarea')),
                ],
                timeout_ms=5000,
            )
            await _fill_studio_textbox(desc_box, description)

        if playlist:
            try:
                pl_ctrl = page.get_by_role("combobox", name=re.compile(r"playlist", re.I)).first
                if await pl_ctrl.count() > 0 and await pl_ctrl.is_visible():
                    await pl_ctrl.click()
                    opt = page.get_by_role("checkbox", name=re.compile(re.escape(str(playlist)), re.I)).first
                    if await opt.count() > 0:
                        await opt.click()
                    done_pl = page.get_by_role("button", name=re.compile(r"^\s*Done\s*$", re.I)).first
                    if await done_pl.count() > 0 and await done_pl.is_visible():
                        await done_pl.click()
            except Exception:
                pass

        # Required Made for Kids radio (never guessed!)
        mfk_pattern = (
            r"Yes, it'?s made for kids"
            if made_for_kids == "yes"
            else r"No, it'?s not made for kids"
        )
        mfk_radio, _ = await _find_first_visible(
            page,
            [
                (f'role=radio "{mfk_pattern}"', lambda: page.get_by_role("radio", name=re.compile(mfk_pattern, re.I))),
                ('name=VIDEO_MADE_FOR_KIDS', lambda: page.locator(f'[name="{"VIDEO_MADE_FOR_KIDS_MFK" if made_for_kids == "yes" else "VIDEO_MADE_FOR_KIDS_NOT_MFK"}"]')),
            ],
            timeout_ms=6000,
        )
        await mfk_radio.click()

        # Advance through Details -> Video elements -> Checks -> Visibility
        for _ in range(3):
            cond = await _detect_studio_stop_condition(page)
            if cond is not None:
                kind, msg = cond
                await _capture_studio_debug(page, f"{job.id}_{kind}")
                if kind == "upload_failed":
                    upload_fail_count += 1
                    job.payload["_upload_failed_count"] = upload_fail_count
                    if upload_fail_count >= 2:
                        raise QueueFatalError(f"YouTube reported 'Upload failed' twice for '{file_path.name}'; stopping queue.")
                    raise RuntimeError(msg)
                raise QueueFatalError(msg)

            vis_target = page.get_by_role("radio", name=re.compile(rf"^\s*{visibility}\b", re.I)).first
            if await vis_target.count() > 0 and await vis_target.is_visible():
                break

            next_btn, _ = await _find_first_visible(
                page,
                [
                    ('role=button exact "Next"', lambda: page.get_by_role("button", name=re.compile(r"^\s*Next\s*$", re.I))),
                    ('#next-button', lambda: page.locator("#next-button")),
                ],
                timeout_ms=5000,
            )
            await next_btn.click()
            await asyncio.sleep(0.25)

        # Select Visibility radio (default private; unlisted/public only when passed)
        vis_radio, _ = await _find_first_visible(
            page,
            [
                (f'role=radio "{visibility}"', lambda: page.get_by_role("radio", name=re.compile(rf"^\s*{visibility}\b", re.I))),
                (f'[name="{visibility.upper()}"]', lambda: page.locator(f'[name="{visibility.upper()}" i]')),
            ],
            timeout_ms=6000,
        )
        await vis_radio.click()

        # Wait for upload completion with heartbeat scaled to file size (minimum 30s in fast mocks, 180s+ for real files)
        size_mb = size_bytes / (1024 * 1024)
        poll_budget_s = max(60.0, min(queue.job_timeout_s - 20.0, 120.0 + size_mb * 10.0))
        deadline = time.monotonic() + poll_budget_s
        while True:
            cond = await _detect_studio_stop_condition(page)
            if cond is not None:
                kind, msg = cond
                await _capture_studio_debug(page, f"{job.id}_{kind}")
                if kind == "upload_failed":
                    upload_fail_count += 1
                    job.payload["_upload_failed_count"] = upload_fail_count
                    if upload_fail_count >= 2:
                        raise QueueFatalError(f"YouTube reported 'Upload failed' twice for '{file_path.name}'; stopping queue.")
                    raise RuntimeError(msg)
                raise QueueFatalError(msg)

            status_info = await page.evaluate(
                """() => {
                    const text = (document.body.innerText || '').toLowerCase();
                    const doneDone = text.includes('upload complete') || text.includes('checks complete') || text.includes('finished processing') || text.includes('100% uploaded');
                    const uploadingPct = text.match(/uploading\\s+(\\d+%)/i);
                    return { doneDone, pct: uploadingPct ? uploadingPct[1] : '' };
                }"""
            )
            if dashboard is not None:
                pct = status_info.get("pct") or ("ready" if status_info.get("doneDone") else "uploading")
                dashboard.set_notice(f"{file_path.name}: {pct}")

            save_btn = page.get_by_role("button", name=re.compile(r"^\s*(Save|Publish)\s*$", re.I)).first
            save_ready = False
            if await save_btn.count() > 0 and await save_btn.is_visible():
                try:
                    save_ready = await save_btn.is_enabled()
                except Exception:
                    save_ready = True

            if status_info.get("doneDone") and save_ready:
                break
            # If no upload progress indicator exists on tiny local files and Save is already enabled
            if not status_info.get("pct") and save_ready and (time.monotonic() + poll_budget_s - deadline) > 0.4:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for YouTube upload completion for '{file_path.name}'.")
            await asyncio.sleep(0.35)

        video_url = await _extract_video_url_from_page(page)

        save_btn, _ = await _find_first_visible(
            page,
            [
                ('role=button "Save|Publish"', lambda: page.get_by_role("button", name=re.compile(r"^\s*(Save|Publish)\s*$", re.I))),
                ('#done-button', lambda: page.locator("#done-button")),
            ],
            timeout_ms=6000,
        )
        await save_btn.click()
        await asyncio.sleep(0.4)

        if not video_url:
            video_url = await _extract_video_url_from_page(page)

        # Close published modal if displayed
        close_btn = page.get_by_role("button", name=re.compile(r"^\s*Close\s*$", re.I)).first
        if await close_btn.count() > 0 and await close_btn.is_visible():
            try:
                await close_btn.click()
                await asyncio.sleep(0.2)
            except Exception:
                pass

        # Verify in Studio Content table with right title + visibility before marking done
        verified, verif_info = await _verify_video_in_studio_content(
            page, studio_url, title, visibility
        )
        if not verified:
            await _capture_studio_debug(page, f"{job.id}_verify_fail")
            raise RuntimeError(f"Post-upload verification failed: {verif_info}")
        if not video_url and verif_info.startswith("http"):
            video_url = verif_info

        return {
            "file": file_path.name,
            "file_path": str(file_path),
            "title": title,
            "visibility": visibility,
            "url": video_url,
            "status": "done",
        }
    except QueueFatalError:
        raise
    except Exception:
        await _capture_studio_debug(session.page, f"{job.id}_error")
        raise


async def _run_youtube_upload_queue(
    queue_id: str,
    *,
    session: Optional[BrowserSession] = None,
    config: Optional[SparkConfig] = None,
    headless: Optional[bool] = None,
    profile: Optional[str] = None,
    no_dashboard: bool = False,
    yolo: bool = False,
    ui: Optional[Console] = None,
) -> JobQueue:
    """Execute or resume a persisted youtube-upload JobQueue inside a single BrowserSession."""
    cfg = config or load_config()
    out_console = ui or create_console()
    q = load_queue(queue_id)

    vis_vals = {str(j.payload.get("visibility") or "private").lower() for j in q.jobs if j.status in ("pending", "running")}
    if "public" in vis_vals:
        domain_pol = load_domain_policy()
        eff_mode = resolve_effective_mode(cfg, domain_pol, yolo=yolo)
        risk = Risk(
            level=RiskLevel.DANGEROUS,
            kind="youtube_public_upload",
            reason="Publishing YouTube videos as PUBLIC makes them immediately visible to everyone.",
            element_label=f"queue:{q.queue_id} (PUBLIC)",
        )
        if eff_mode == "yolo":
            decision = "approved_always"
        else:
            choice = ask_action_confirmation(
                risk,
                ClickAction(id=1, thought=f"Publish YouTube batch {q.queue_id} publicly"),
                task=f"Publish YouTube upload queue '{q.queue_id}' with visibility=PUBLIC",
                url=str(q.meta.get("studio_url") or DEFAULT_STUDIO_URL),
                console=out_console,
            )
            decision = "approved_once" if choice in ("y", "a") else "denied"
        log_audit_event(q.queue_id, "youtube_public_confirm", risk.level.value, decision, risk.reason)
        if decision not in ("approved_once", "approved_always"):
            raise PermissionError("Public YouTube upload cancelled at DANGEROUS safety confirmation.")

    dashboard = SparkDashboard(
        task=f"youtube-upload ({q.queue_id})",
        max_steps=max(1, len(q.jobs)),
        model=cfg.model,
        safety_mode=cfg.safety_mode,
        console=out_console,
        no_dashboard=no_dashboard,
    )
    owns_session = session is None
    active_session = session or BrowserSession(
        headless=cfg.headless if headless is None else headless,
        profile=profile or cfg.profile,
        config=cfg,
    )
    if owns_session:
        await active_session.start()

    dashboard.start()
    try:
        async def _worker(job: Job, cur_q: JobQueue) -> dict[str, Any]:
            return await upload_single_video_in_studio(
                job,
                cur_q,
                session=active_session,
                console=out_console,
                dashboard=dashboard,
            )

        final_q = await run_queue(q.queue_id, _worker, dashboard=dashboard)
        return final_q
    finally:
        dashboard.stop()
        if owns_session:
            await active_session.close()


register_queue_handler("youtube-upload", _run_youtube_upload_queue)


class YouTubeUploadRecipe(Recipe):
    """Deterministic bulk YouTube Studio video upload recipe built on JobQueue."""

    name = "youtube-upload"
    description = "Scan an allowlisted folder for videos, preview queue, and upload to YouTube Studio one by one."
    keywords = [
        "youtube",
        "upload",
        "upload video",
        "upload videos",
        "youtube upload",
        "youtube-upload",
        "studio.youtube.com",
    ]
    inputs = [
        RecipeInput(name="folder", type="path", description="Allowlisted folder containing videos to upload (defaults to workspace/videos if initialized)", default="", required=False),
        RecipeInput(name="ext", type="str", description="Comma-separated video extensions", default="mp4,mov,mkv,webm", required=False),
        RecipeInput(name="visibility", type="str", description="Video visibility (private default; unlisted/public explicit only)", default="private", required=False),
        RecipeInput(name="made_for_kids", type="str", description="REQUIRED: 'yes' or 'no' (no default; agent never guesses)", default=None, required=False),
        RecipeInput(name="title_mode", type="str", description="Title source: filename or template", default="filename", required=False),
        RecipeInput(name="title_template", type="str", description="Optional title template using {stem}", default="{stem}", required=False),
        RecipeInput(name="description_template", type="str", description="Optional description template using {title} or {stem}", default="", required=False),
        RecipeInput(name="playlist", type="str", description="Optional playlist name", default=None, required=False),
        RecipeInput(name="limit", type="int", description="Optional maximum number of videos to queue", default=None, required=False),
        RecipeInput(name="studio_url", type="str", description="YouTube Studio URL", default=DEFAULT_STUDIO_URL, required=False),
        RecipeInput(name="dry_run", type="bool", description="Preview upload queue only without uploading", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Resolve typed inputs, validating folder allowlist and visibility cleanly."""
        resolved = super().resolve_inputs(raw_inputs)
        vis = str(resolved.get("visibility") or "private").strip().lower()
        if vis not in VALID_VISIBILITIES:
            raise ValueError(f"Invalid visibility '{vis}'. Must be one of: private, unlisted, public.")
        resolved["visibility"] = vis

        tmode = str(resolved.get("title_mode") or "filename").strip().lower()
        if tmode not in ("filename", "template"):
            raise ValueError(f"Invalid title_mode '{tmode}'. Use 'filename' or 'template'.")
        resolved["title_mode"] = tmode

        # Keep yes pass-through / internal test hooks if provided
        if "yes" in raw_inputs:
            resolved["yes"] = bool(raw_inputs["yes"])
        if "queue_id" in raw_inputs:
            resolved["queue_id"] = raw_inputs["queue_id"]
        if "backoff_base_s" in raw_inputs:
            resolved["backoff_base_s"] = raw_inputs["backoff_base_s"]
        return resolved

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        """Scan allowlisted folder deterministically (never invents claims or made_for_kids)."""
        folder_raw = str(inputs.get("folder") or "").strip()
        if not folder_raw or folder_raw.lower() in ("spark", "videos", "spark folder", "my spark folder"):
            from spark_cli.workspace.manager import get_workspace_root, is_workspace_initialized

            if is_workspace_initialized():
                folder_raw = str(get_workspace_root() / "videos")
            elif not folder_raw:
                raise ValueError("Provide a video folder or initialize the Spark workspace first (`spark workspace init`).")
        resolved_folder = check_path(folder_raw, mode="read")
        if not resolved_folder.exists() or not resolved_folder.is_dir():
            raise FileNotFoundError(f"Video folder not found: '{resolved_folder}'")

        # Ensure required made_for_kids was explicitly supplied (never guessed!)
        mfk = normalize_made_for_kids(inputs.get("made_for_kids"))
        ext_filter = str(inputs.get("ext") or "mp4,mov,mkv,webm")
        visibility = str(inputs.get("visibility") or "private").lower()
        title_mode = str(inputs.get("title_mode") or "filename").lower()
        title_template = str(inputs.get("title_template") or "{stem}")
        desc_template = str(inputs.get("description_template") or "")
        playlist = inputs.get("playlist")
        limit = inputs.get("limit")

        found_entries = await find(resolved_folder, ext=ext_filter, recursive=False, run_id="youtube-upload")
        if limit is not None and int(limit) > 0:
            found_entries = found_entries[: int(limit)]

        uploaded_hashes = load_uploaded_video_hashes()
        items: list[dict[str, Any]] = []
        for entry in found_entries:
            fpath = Path(entry.path)
            vinfo = await file_info(fpath, run_id="youtube-upload")
            sha = compute_file_sha256(fpath)
            raw_title = (
                title_template.replace("{stem}", fpath.stem)
                if title_mode == "template"
                else fpath.stem
            )
            title = clean_youtube_title(raw_title)
            desc = build_youtube_description(desc_template, title=title, filename_stem=fpath.stem)
            prev = uploaded_hashes.get(sha)
            items.append(
                {
                    "filename": fpath.name,
                    "file_path": str(fpath),
                    "size_bytes": vinfo.size_bytes,
                    "duration_s": vinfo.duration_s,
                    "duration_human": vinfo.duration_human or format_duration(vinfo.duration_s) or "—",
                    "sha256": sha,
                    "title": title,
                    "description": desc,
                    "visibility": visibility,
                    "made_for_kids": mfk,
                    "playlist": playlist,
                    "already_uploaded": prev is not None,
                    "previous_url": prev.get("url", "") if prev else "",
                }
            )

        return {
            "folder": str(resolved_folder),
            "visibility": visibility,
            "made_for_kids": mfk,
            "studio_url": str(inputs.get("studio_url") or DEFAULT_STUDIO_URL),
            "items": items,
            "yes": bool(inputs.get("yes", False)),
            "queue_id": inputs.get("queue_id"),
            "backoff_base_s": float(inputs.get("backoff_base_s", 1.5)),
            "dry_run": bool(inputs.get("dry_run", False)),
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        """Preview upload batch, confirm, execute resumable JobQueue, and write CSV report."""
        ctx = context or {}
        cfg = config or load_config()
        items: list[dict[str, Any]] = list(spec.get("items") or [])
        if not items:
            return RecipeResult(
                success=False,
                recipe_name=self.name,
                message=f"No matching video files found in '{spec.get('folder')}'.",
                outputs={"folder": spec.get("folder")},
            )

        _render_upload_preview(items, ui)
        if bool(spec.get("dry_run")):
            ui.print(
                f"[{YELLOW}]Preview / dry-run mode:[/] queued {len(items)} item(s) "
                f"(visibility={spec.get('visibility', 'private')}, made_for_kids={spec.get('made_for_kids')}). No upload executed."
            )
            return RecipeResult(
                success=True,
                recipe_name=self.name,
                message=f"YouTube upload preview ready ({len(items)} item(s), visibility={spec.get('visibility', 'private')}, no upload).",
                outputs={
                    "preview_only": True,
                    "visibility": spec.get("visibility", "private"),
                    "made_for_kids": spec.get("made_for_kids"),
                    "queue_count": len(items),
                    "items": items,
                },
            )
        auto_yes = bool(spec.get("yes") or ctx.get("yolo"))
        confirm_fn = ctx.get("confirm_fn")
        if not auto_yes:
            approved = False
            if confirm_fn is not None:
                approved = bool(confirm_fn(items))
            elif os.environ.get("SPARK_NON_INTERACTIVE") != "1":
                try:
                    from spark_cli.ui.dashboard import paused_active_dashboard

                    with paused_active_dashboard():
                        ans = (builtins.input("Start YouTube upload queue? [y/n]: ") or "n").strip().lower()
                    approved = ans in ("y", "yes")
                except (EOFError, KeyboardInterrupt):
                    approved = False
            if not approved:
                return RecipeResult(
                    success=True,
                    recipe_name=self.name,
                    message="YouTube upload cancelled before starting.",
                    outputs={"cancelled": True},
                )

        # Build queue skipping already-uploaded files as 'skipped' with cached URLs
        job_objs: list[Job] = []
        max_size_mb = 1.0
        for idx, it in enumerate(items, 1):
            size_mb = float(it.get("size_bytes") or 0) / (1024 * 1024)
            max_size_mb = max(max_size_mb, size_mb)
            if it.get("already_uploaded"):
                job_objs.append(
                    Job(
                        id=f"job_{idx:03d}",
                        kind="youtube-upload",
                        payload=it,
                        status="skipped",
                        result={
                            "file": it["filename"],
                            "title": it["title"],
                            "visibility": it["visibility"],
                            "url": it.get("previous_url") or "",
                            "status": "skipped",
                        },
                    )
                )
            else:
                job_objs.append(Job(id=f"job_{idx:03d}", kind="youtube-upload", payload=it))

        timeout_s = max(120.0, min(7200.0, 180.0 + max_size_mb * 15.0))
        q = create_queue(
            job_objs,
            name=f"YouTube Upload ({Path(str(spec['folder'])).name})",
            kind="youtube-upload",
            queue_id=spec.get("queue_id"),
            max_retries=1,  # allows up to 2 attempts per video (stops if 'Upload failed' twice)
            backoff_base_s=float(spec.get("backoff_base_s", 1.5)),
            job_timeout_s=timeout_s,
            stop_after_consecutive_failures=3,
            meta={
                "item_label": "video",
                "active_phase": "uploading",
                "studio_url": spec.get("studio_url") or DEFAULT_STUDIO_URL,
                "folder": spec.get("folder"),
            },
        )

        try:
            final_q = await _run_youtube_upload_queue(
                q.queue_id,
                session=session,
                config=cfg,
                headless=cfg.headless,
                yolo=bool(ctx.get("yolo", False)),
                no_dashboard=bool(ctx.get("no_dashboard", True)),
                ui=ui,
            )
        except PermissionError as err:
            return RecipeResult(
                success=False,
                recipe_name=self.name,
                message=str(err),
                outputs={"queue_id": q.queue_id, "cancelled": True},
            )

        rows: list[dict[str, Any]] = []
        for j in final_q.jobs:
            res = j.result if isinstance(j.result, dict) else {}
            rows.append(
                {
                    "file": res.get("file") or j.payload.get("filename") or "",
                    "title": res.get("title") or j.payload.get("title") or "",
                    "visibility": res.get("visibility") or j.payload.get("visibility") or "",
                    "url": res.get("url") or j.payload.get("previous_url") or "",
                    "status": j.status,
                }
            )

        csv_path = write_youtube_results_csv(rows)
        render_youtube_results_panel(rows, csv_path, ui)

        counts = final_q.counts()
        ok = final_q.status == "completed" and counts["failed"] == 0
        msg = (
            f"YouTube upload queue '{final_q.queue_id}': "
            f"{counts['done']} uploaded, {counts['skipped']} skipped, {counts['failed']} failed."
        )
        if final_q.stop_reason:
            msg += f" Reason: {final_q.stop_reason}"

        return RecipeResult(
            success=ok,
            recipe_name=self.name,
            message=msg,
            outputs={
                "queue_id": final_q.queue_id,
                "status": final_q.status,
                "stop_reason": final_q.stop_reason,
                "results": rows,
                "csv_path": str(csv_path),
            },
            files=[str(csv_path)],
            steps_run=counts["done"] + counts["failed"],
        )
