"""Read-only Google Classroom lister, classwork enumerator, and resumable downloader (Stage 8F-1)."""

from __future__ import annotations

import asyncio
import builtins
import csv
from datetime import datetime
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.browser.handoff import detect_blocker, wait_for_human
from spark_cli.browser.session import BrowserSession, save_download_safely
from spark_cli.config import SparkConfig, ensure_spark_home, get_outputs_dir, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.queue.engine import (
    Job,
    JobQueue,
    create_queue,
    load_queue,
    register_queue_handler,
    run_queue,
)
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.injection import detect_and_strip_injection
from spark_cli.safety.paths import add_allowed_root, check_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

CLASSROOM_URL = "https://classroom.google.com/?hl=en"
_ORIG_INPUT = builtins.input

_FORBIDDEN_CLASSROOM_ACTIONS = (
    "post",
    "comment",
    "turn in",
    "mark as done",
    "submit",
    "unenroll",
    "delete",
    "create",
    "edit",
    "reply",
    "archive",
    "hand in",
)

_BLOCKED_EXEC_EXTS: frozenset[str] = frozenset(
    {
        ".exe",
        ".msi",
        ".bat",
        ".cmd",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".bin",
        ".appimage",
        ".deb",
        ".rpm",
        ".apk",
        ".jar",
        ".scr",
        ".com",
        ".dll",
        ".so",
    }
)

_KIND_MAP: dict[str, set[str]] = {
    "notes": {"notes", "pdf", "docs", "txt", "md"},
    "slides": {"slides", "pptx"},
    "pdf": {"pdf"},
    "docs": {"docs", "docx"},
    "sheets": {"sheets", "xlsx"},
    "link": {"link"},
}


class ClassroomCourse(BaseModel):
    """Single Google Classroom course entry."""

    id: str = ""
    name: str
    section: str = ""
    url: str


class ClassroomAttachment(BaseModel):
    """Enumerated attachment or link item in a Classroom course."""

    course: str
    topic: str = "General"
    item_title: str
    item_date: str = ""
    attachment_name: str
    kind: str = "pdf"  # pdf | docs | slides | sheets | notes | link
    url: str
    item_type: str = "material"  # material | assignment | announcement


def assert_classroom_read_only(action_label: str) -> None:
    """Block any mutating Classroom UI interaction (post, comment, turn in, unenroll, etc.)."""
    low = (action_label or "").strip().lower()
    for verb in _FORBIDDEN_CLASSROOM_ACTIONS:
        if re.search(rf"\b{re.escape(verb)}\b", low):
            log_audit_event(
                "classroom",
                f"classroom_read_only({action_label})",
                "BLOCKED",
                "blocked",
                f"Blocked mutating Classroom action '{verb}' (read-only mode).",
            )
            raise PermissionError(
                f"Blocked Classroom action '{action_label}': Classroom downloader is strictly READ-ONLY."
            )


def is_executable_filename(name: str) -> bool:
    """Return True if filename has a potentially executable extension."""
    return Path(name or "").suffix.lower() in _BLOCKED_EXEC_EXTS


def is_executable_bytes(payload: bytes) -> bool:
    """Detect PE (MZ), ELF, or shebang script headers in downloaded payloads."""
    if not payload:
        return False
    return payload.startswith((b"MZ", b"\x7fELF", b"#!"))


def _clean_segment(text: str, fallback: str = "Untitled") -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return (cleaned[:80] or fallback)


def _prompt_yes_no(
    prompt: str,
    *,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    if yes:
        return True
    reader = input_fn
    if reader is None:
        if builtins.input is not _ORIG_INPUT:
            reader = builtins.input
        elif os.environ.get("SPARK_NON_INTERACTIVE") == "1":
            return False
        elif sys.stdin is not None and sys.stdin.isatty():
            reader = builtins.input
        else:
            return False
    try:
        from spark_cli.ui.dashboard import paused_active_dashboard

        with paused_active_dashboard():
            ans = (reader(prompt) or "n").strip().lower()
        return ans in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def resolve_classroom_dest(
    dest: Optional[str | Path] = None,
    *,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Path:
    """Ensure Classroom download root is allowlisted (asking once before adding ~/Documents/Classroom)."""
    out = console or create_console()
    if dest:
        target = Path(dest).expanduser().resolve()
    else:
        from spark_cli.workspace.manager import get_classroom_default_dest

        target = get_classroom_default_dest()
    try:
        safe = check_path(target, mode="write")
    except PermissionError as err:
        if "protected directory" in str(err).lower():
            raise
        out.print(f"[{YELLOW}]Folder '{target}' is not yet in Spark's allowlist (~/.spark/access.toml).[/]")
        if not _prompt_yes_no(
            f"Allow Spark to download Classroom files into '{target}'? [y/n]: ",
            yes=yes,
            input_fn=input_fn,
        ):
            raise PermissionError(f"Download destination '{target}' was not added to allowlist.") from err
        add_allowed_root(str(target))
        safe = check_path(target, mode="write")
    safe.mkdir(parents=True, exist_ok=True)
    return safe


def _get_manifest_path() -> Path:
    ensure_spark_home()
    out_dir = get_outputs_dir() / "classroom"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "manifest.json"


def _load_download_manifest() -> dict[str, dict[str, Any]]:
    mp = _get_manifest_path()
    if not mp.exists():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_download_manifest(data: dict[str, dict[str, Any]]) -> None:
    mp = _get_manifest_path()
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, mp)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    except OSError:
        return None


async def _ensure_logged_in(
    session: BrowserSession,
    target_url: str,
    *,
    headless: Optional[bool] = None,
    console: Optional[Console] = None,
) -> None:
    await session.goto(target_url)
    blocker = await detect_blocker(session.page)
    if blocker in ("login", "2fa", "captcha", "consent"):
        await wait_for_human(session, blocker, headless=headless, console=console)
        await session.goto(target_url)


async def list_classes(
    session: BrowserSession,
    *,
    url: str = CLASSROOM_URL,
    headless: Optional[bool] = None,
    console: Optional[Console] = None,
) -> list[ClassroomCourse]:
    """Open Classroom read-only and extract enrolled class names, sections, and URLs."""
    await _ensure_logged_in(session, url, headless=headless, console=console)
    page = await session.current_page()
    base = page.url or url

    raw_items: list[dict[str, str]] = await page.evaluate(
        r"""() => {
            const out = [];
            const seenCid = new Set();
            const extractCid = (href) => {
                const m = (href || '').match(/\/c\/([^\/?#]+)/);
                return m ? m[1] : '';
            };
            const isCleanCourseLink = (link) => {
                const href = link.getAttribute('href') || '';
                const aria = (link.getAttribute('aria-label') || '').toLowerCase();
                if (!href.includes('/c/')) return false;
                if (href.includes('/sp/') || href.includes('/a/') || href.includes('/m/') || href.includes('/w/') || href.includes('/p/')) {
                    return false;
                }
                if (aria.startsWith('open your work')) return false;
                return true;
            };
            const getLinkLabel = (link) => (
                (link.innerText || '').trim() ||
                (link.getAttribute('aria-label') || '').trim()
            );
            // 1. Mock or semantic listitem cards (keep DOM order = most recently active first)
            const cards = document.querySelectorAll('[data-class-card], [role="listitem"], li');
            for (const card of cards) {
                const cleanLinks = Array.from(card.querySelectorAll('a[href*="/c/"]')).filter(isCleanCourseLink);
                if (!cleanLinks.length) continue;
                const link = cleanLinks.find((l) => getLinkLabel(l).length > 0) || cleanLinks[0];
                const href = link.getAttribute('href') || '';
                const cid = extractCid(href);
                if (!href || (cid && seenCid.has(cid))) continue;
                const heading = card.querySelector('h2, h3, [role="heading"]');
                const name = getLinkLabel(link) || (heading ? (heading.innerText || '').trim() : '');
                if (!name) continue;
                if (cid) seenCid.add(cid);
                const secEl = card.querySelector('[data-section], .section, [class*="section"]');
                const section = secEl ? (secEl.innerText || '').trim() : '';
                out.push({href, cid, name, section});
            }
            // 2. Fallback: clean /c/<id> course links anywhere on Classroom home
            if (out.length === 0) {
                const links = Array.from(document.querySelectorAll('a[href*="/c/"]'));
                for (const link of links) {
                    if (!isCleanCourseLink(link)) continue;
                    const href = link.getAttribute('href') || '';
                    const cid = extractCid(href);
                    if (!href || (cid && seenCid.has(cid))) continue;
                    const name = (link.getAttribute('aria-label') || link.innerText || '').trim();
                    if (!name) continue;
                    if (cid) seenCid.add(cid);
                    out.push({href, cid, name, section: ''});
                }
            }
            return out;
        }"""
    )

    courses: list[ClassroomCourse] = []
    seen_ids: set[str] = set()
    for item in raw_items:
        _, _, clean_name = detect_and_strip_injection(str(item.get("name") or ""))
        _, _, clean_sec = detect_and_strip_injection(str(item.get("section") or ""))
        lines = [ln.strip() for ln in clean_name.splitlines() if ln.strip()]
        name_final = lines[0] if lines else clean_name.strip()
        name_final = re.sub(r"^Open your work for\s+", "", name_final, flags=re.I).strip("\"' ")
        sec_final = clean_sec.strip() or (lines[1] if len(lines) > 1 else "")
        full_url = urljoin(base, str(item.get("href") or ""))
        cid = str(item.get("cid") or "").strip()
        if not cid and "/c/" in full_url:
            cid = full_url.rstrip("/").split("/c/")[-1].split("?")[0].split("/")[0]
        if cid and cid in seen_ids:
            continue
        if cid:
            seen_ids.add(cid)
        courses.append(
            ClassroomCourse(
                id=cid,
                name=name_final,
                section=sec_final,
                url=full_url,
            )
        )
    log_audit_event("classroom", f"classroom_list({len(courses)})", "SAFE", "allowed", "Read-only class list")
    return courses


def match_classroom_class(query: str, courses: Sequence[ClassroomCourse]) -> ClassroomCourse:
    """Fuzzy-match a natural-language class name against enumerated courses."""
    if not courses:
        raise ValueError("No classes found in Google Classroom.")
    q_low = (query or "").strip().lower()
    if not q_low:
        return courses[0]

    best: Optional[ClassroomCourse] = None
    best_score = -1.0
    q_tokens = set(re.findall(r"[a-z0-9]+", q_low))

    for c in courses:
        c_low = f"{c.name} {c.section}".strip().lower()
        if q_low == c.name.lower():
            return c
        score = SequenceMatcher(None, q_low, c.name.lower()).ratio()
        if q_low in c_low:
            score = max(score, 0.85)
        c_tokens = set(re.findall(r"[a-z0-9]+", c_low))
        if q_tokens and c_tokens:
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            score = max(score, overlap * 0.82)
        if score > best_score:
            best_score = score
            best = c

    if best is None or best_score < 0.25:
        available = ", ".join(c.name for c in courses)
        raise ValueError(f"Could not match class '{query}'. Available classes: {available}")
    return best


def _infer_kind(
    url: str,
    label: str,
    explicit_kind: str = "",
    aria_label: str = "",
) -> str:
    if explicit_kind:
        ek = explicit_kind.strip().lower()
        if ek in ("pdf", "docs", "slides", "sheets", "notes", "link"):
            return ek
    low_u = (url or "").lower()
    low_l = (label or "").lower()
    low_a = (aria_label or "").lower()

    if "attachment: youtube" in low_a or "attachment: link to" in low_a:
        return "link"
    if "youtube.com" in low_u or "youtu.be" in low_u:
        return "link"
    if "attachment: pdf:" in low_a:
        return "pdf"
    if any(k in low_a for k in ("google slides", "microsoft powerpoint", "powerpoint", "slides:")):
        return "slides"
    if any(k in low_a for k in ("google sheets", "microsoft excel", "excel", "sheets:")):
        return "sheets"
    if any(k in low_a for k in ("google docs", "microsoft word", "word:")):
        return "docs"

    if "docs.google.com/presentation" in low_u or "slides" in low_u or low_l.endswith((".pptx", ".ppt")):
        return "slides"
    if "docs.google.com/spreadsheets" in low_u or "sheet" in low_u or low_l.endswith((".xlsx", ".xls")):
        return "sheets"
    if "docs.google.com/document" in low_u or "/docs/doc" in low_u or low_l.endswith((".docx", ".doc")):
        return "docs"
    if low_l.endswith((".txt", ".md")):
        return "notes"
    if low_l.endswith(".pdf") or ".pdf" in low_u or "drive.google.com/file" in low_u or "drive" in low_u:
        return "pdf"
    if low_u.startswith(("http://", "https://")) and "/classroom/" not in low_u and "classroom.google.com" not in low_u:
        return "link"
    return "notes"


def _clean_attachment_name(raw_name: str, aria_label: str, href: str) -> str:
    """Extract a clean human-readable filename from Classroom attachment aria/text."""
    aria = (aria_label or "").strip()
    if aria.lower().startswith("attachment:"):
        tail = aria.split(":", 1)[1].strip()
        # Strip leading type token e.g. "PDF: Foo.pdf" or "Microsoft Word: Bar.docx"
        m = re.match(
            r"^(?:PDF|Google\s+Docs?|Google\s+Slides?|Google\s+Sheets?|Microsoft\s+Word|Microsoft\s+PowerPoint|Microsoft\s+Excel|Word|PowerPoint|Excel|Text|Video|File)\s*:\s*(.+)$",
            tail,
            re.I,
        )
        if m and m.group(1).strip():
            return m.group(1).strip()
        if tail.lower().startswith("link to "):
            return tail[8:].strip() or raw_name
        if tail:
            return tail

    txt = (raw_name or "").strip()
    # Clean duplicated type suffix from Classroom spans e.g. "foo.pdfPDF"
    txt = re.sub(r"(\.[a-z0-9]{2,5})(?:PDF|Word|Slides|Sheets|PowerPoint|Excel)$", r"\1", txt, flags=re.I)
    if txt:
        return txt
    return href or "attachment"


def _canonical_attachment_key(full_url: str) -> str:
    """Normalize Drive/Docs URLs for dedup without collapsing distinct files."""
    m = re.search(r"(?:drive|docs)\.google\.com/(?:file|document|presentation|spreadsheets)/d/([a-zA-Z0-9_-]+)", full_url)
    if m:
        return f"gdrive:{m.group(1)}"
    return full_url.split("#")[0].rstrip("/")


def _matches_kinds_filter(kind: str, kinds_filter: Optional[str]) -> bool:
    if not kinds_filter:
        return True
    allowed: set[str] = set()
    for raw in re.split(r"[,\s]+", kinds_filter.strip().lower()):
        if not raw:
            continue
        allowed |= _KIND_MAP.get(raw, {raw})
    return kind.lower() in allowed


def _parse_date_only(value: str) -> Optional[datetime]:
    cleaned = (value or "").strip()
    if not cleaned:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%b %d, %Y", "%d %b %Y"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(cleaned[:10])
    except Exception:
        return None


async def _scroll_classwork_to_bottom(page: Any, max_scrolls: int = 6) -> None:
    """Scroll Classwork page incrementally to trigger lazy-loaded topics/cards."""
    prev_h = -1
    for _ in range(max_scrolls):
        try:
            cur_h = int(
                await page.evaluate(
                    """() => {
                        window.scrollTo(0, document.body.scrollHeight);
                        return document.body.scrollHeight || 0;
                    }"""
                )
                or 0
            )
        except Exception:
            break
        await page.wait_for_timeout(250)
        if cur_h <= prev_h:
            break
        prev_h = cur_h


async def _expand_collapsed_classwork(page: Any, max_clicks: int = 12) -> int:
    """Safely expand collapsed topics/items inside Classwork main area, avoiding fixed-header clicks."""
    opened = 0
    for _pass in range(2):
        try:
            candidates: list[dict[str, str]] = await page.evaluate(
                """() => {
                    const root = document.querySelector('[role="main"], main') || document.body;
                    const btns = Array.from(root.querySelectorAll('[aria-expanded="false"]'));
                    const out = [];
                    for (const el of btns) {
                        const aria = (el.getAttribute('aria-label') || '').trim();
                        const text = (el.innerText || '').trim().replace(/\\s+/g, ' ');
                        const comb = (aria + ' ' + text).toLowerCase();
                        if (!comb) continue;
                        if (
                            comb.includes('options for') ||
                            comb.includes('more options') ||
                            comb.includes('more_vert') ||
                            comb.includes('google apps') ||
                            comb.includes('google account') ||
                            comb.includes('menu')
                        ) {
                            continue;
                        }
                        out.push({aria, text});
                    }
                    return out;
                }"""
            )
        except Exception:
            break
        if not candidates:
            break
        remaining = max(0, max_clicks - opened)
        if remaining <= 0:
            break
        clicked_this_pass = 0
        for item in candidates[:remaining]:
            label_chk = (item.get("aria") or item.get("text") or "").strip()
            try:
                assert_classroom_read_only(label_chk)
            except PermissionError:
                continue
            try:
                ok = await page.evaluate(
                    """(targetLabel) => {
                        const root = document.querySelector('[role="main"], main') || document.body;
                        for (const el of root.querySelectorAll('[aria-expanded="false"]')) {
                            const aria = (el.getAttribute('aria-label') || '').trim();
                            const text = (el.innerText || '').trim().replace(/\\s+/g, ' ');
                            if (aria === targetLabel || text === targetLabel) {
                                el.scrollIntoView({block: 'center'});
                                el.click();
                                return true;
                            }
                        }
                        return false;
                    }""",
                    label_chk,
                )
                if ok:
                    opened += 1
                    clicked_this_pass += 1
                    await page.wait_for_timeout(200)
            except Exception:
                continue
        if clicked_this_pass == 0:
            break
    return opened


async def enumerate_classwork(
    session: BrowserSession,
    course: ClassroomCourse,
    *,
    topic_filter: Optional[str] = None,
    since_date: Optional[str] = None,
    kinds_filter: Optional[str] = None,
    max_items_per_course: int = 10,
    scan_stats: Optional[dict[str, Any]] = None,
) -> list[ClassroomAttachment]:
    """Open Stream + Classwork tabs read-only, expand cards/details, and enumerate attachments/links."""
    page = await session.current_page()
    since_dt = _parse_date_only(since_date) if since_date else None
    collected: list[ClassroomAttachment] = []
    seen_keys: set[str] = set()

    # 1. Stream announcements (optional attachments)
    await session.goto(course.url)
    page = await session.current_page()
    stream_base = page.url or course.url
    stream_items: list[dict[str, Any]] = await page.evaluate(
        """() => {
            const rows = [];
            const posts = document.querySelectorAll('[data-announcement], [role="article"], article');
            for (const p of posts) {
                const titleEl = p.querySelector('h2, h3, [role="heading"]');
                const title = titleEl ? (titleEl.innerText || '').trim() : 'Announcement';
                const dateStr = p.getAttribute('data-date') || '';
                const links = p.querySelectorAll('a[href]');
                for (const a of links) {
                    const href = a.getAttribute('href') || '';
                    if (!href || href.includes('/c/')) continue;
                    rows.push({
                        topic: 'Announcements',
                        item_title: title,
                        item_date: dateStr,
                        attachment_name: (a.innerText || a.getAttribute('aria-label') || href).trim(),
                        aria_label: a.getAttribute('aria-label') || '',
                        kind: a.getAttribute('data-attachment-kind') || '',
                        href: href,
                        item_type: 'announcement',
                    });
                }
            }
            return rows;
        }"""
    )

    # 2. Switch cleanly to Classwork tab (or /w/<cid>/t/all on real Classroom)
    cw_tab = page.get_by_role("tab", name=re.compile("classwork", re.I)).first
    if await cw_tab.count() > 0:
        await cw_tab.click()
        await page.wait_for_load_state("domcontentloaded")
    else:
        cw_link = page.get_by_role("link", name=re.compile("classwork", re.I)).first
        if await cw_link.count() > 0:
            await cw_link.click()
            await page.wait_for_load_state("domcontentloaded")
        elif "classroom.google.com" in (page.url or "") and course.id:
            await session.goto(f"https://classroom.google.com/w/{course.id}/t/all?hl=en")
            page = await session.current_page()

    if "classroom.google.com" in (page.url or ""):
        try:
            await page.wait_for_selector(
                '[role="main"] [aria-expanded], [role="main"] [role="listitem"], [data-topic]',
                timeout=5000,
            )
        except Exception:
            pass
        await page.wait_for_timeout(400)
    else:
        await page.wait_for_timeout(120)

    # Scroll to load lazy items, then safely expand collapsed topics and item cards
    await _scroll_classwork_to_bottom(page)
    items_opened = await _expand_collapsed_classwork(page, max_clicks=max(4, max_items_per_course + 4))

    cw_base = page.url or course.url
    cw_extract: dict[str, Any] = await page.evaluate(
        """() => {
            const rows = [];
            const detailUrls = [];
            const seenDet = new Set();
            let itemsFound = 0;

            const isChromeHref = (href, aria) => {
                const low = (href || '').toLowerCase();
                const alow = (aria || '').toLowerCase();
                if (!low || low.startsWith('#') || low.startsWith('javascript:')) return true;
                if (low.includes('/a/not-turned-in') || low.includes('/h?') || low === '/h') return true;
                if (low.includes('accounts.google.com') || low.includes('policies.google.com') || low.includes('support.google.com')) return true;
                if (low.includes('calendar.google.com') || low.includes('/drive/folders/')) return true;
                if (alow === 'class drive folder' || alow === 'google calendar' || alow === 'google apps') return true;
                if (/\\/c\\/[^\\/]+\\/?(?:\\?.*)?$/.test(low) || low.includes('/w/') || /\\/w$/.test(low)) return true;
                return false;
            };

            const isDetailHref = (href, aria) => {
                const low = (href || '').toLowerCase();
                const alow = (aria || '').toLowerCase();
                if (low.includes('/details') && (low.includes('/m/') || low.includes('/a/') || low.includes('/p/'))) return true;
                if (alow.includes('view material') || alow.includes('view instructions') || alow.includes('view assignment')) return true;
                return false;
            };

            const sections = document.querySelectorAll('[data-topic], section');
            const rootList = sections.length ? sections : [document.querySelector('[role="main"], main') || document.body];
            for (const sec of rootList) {
                const topicAttr = sec.getAttribute ? (sec.getAttribute('data-topic') || '') : '';
                const topicHdr = sec.querySelector ? sec.querySelector('h2') : null;
                const topicName = (topicAttr || (topicHdr ? topicHdr.innerText : '') || 'General').trim();
                const items = sec.querySelectorAll ? sec.querySelectorAll('[data-item], [role="listitem"], li') : [];
                const itemList = items.length ? items : [sec];
                if (items.length) itemsFound += items.length;
                for (const it of itemList) {
                    const itTitleEl = it.querySelector ? it.querySelector('h3, h4, [data-item-title]') : null;
                    const expBtn = it.querySelector ? it.querySelector('[aria-expanded][aria-label]') : null;
                    const rawBtnAria = expBtn ? (expBtn.getAttribute('aria-label') || '').trim() : '';
                    const itemTitle = (
                        (itTitleEl ? itTitleEl.innerText : '') ||
                        (rawBtnAria && !rawBtnAria.toLowerCase().includes('options') ? rawBtnAria : '') ||
                        topicName
                    ).trim();
                    const itemDate = (it.getAttribute ? (it.getAttribute('data-date') || '') : '').trim();
                    const links = it.querySelectorAll ? it.querySelectorAll('a[href]') : [];
                    let itemInlineCount = 0;
                    for (const a of links) {
                        const href = a.getAttribute('href') || '';
                        const aria = a.getAttribute('aria-label') || '';
                        if (a.getAttribute('role') === 'tab') continue;
                        if (isDetailHref(href, aria)) {
                            if (!seenDet.has(href)) {
                                seenDet.add(href);
                                detailUrls.push({
                                    href,
                                    topic: topicName,
                                    item_title: itemTitle,
                                    item_date: itemDate,
                                    has_inline: itemInlineCount > 0,
                                });
                            }
                            continue;
                        }
                        if (isChromeHref(href, aria)) continue;
                        itemInlineCount += 1;
                        rows.push({
                            topic: topicName,
                            item_title: itemTitle,
                            item_date: itemDate,
                            attachment_name: (a.innerText || aria || href).trim(),
                            aria_label: aria,
                            kind: a.getAttribute('data-attachment-kind') || '',
                            href: href,
                            item_type: 'material',
                        });
                    }
                }
            }
            return {rows, detailUrls, itemsFound};
        }"""
    )

    cw_items: list[dict[str, Any]] = list(cw_extract.get("rows") or [])
    detail_entries: list[dict[str, Any]] = list(cw_extract.get("detailUrls") or [])
    items_found = max(int(cw_extract.get("itemsFound") or 0), len(detail_entries))

    # Open item detail pages cleanly (prioritizing items without inline links, capped)
    detail_entries_sorted = sorted(detail_entries, key=lambda d: bool(d.get("has_inline")))
    detail_rows_with_base: list[tuple[str, list[dict[str, Any]]]] = []
    for det in detail_entries_sorted[:max_items_per_course]:
        det_url = urljoin(cw_base, str(det.get("href") or ""))
        if not det_url:
            continue
        try:
            await session.goto(det_url)
            page = await session.current_page()
            await page.wait_for_timeout(450 if "classroom.google.com" in det_url else 80)
            items_opened += 1
            det_rows: list[dict[str, Any]] = await page.evaluate(
                """(meta) => {
                    const rows = [];
                    const root = document.querySelector('[role="main"], main') || document.body;
                    const h1 = root.querySelector('h1, h2, [role="heading"]');
                    const detTitle = (h1 ? (h1.innerText || '').trim() : '') || meta.item_title || 'Item';
                    for (const a of root.querySelectorAll('a[href]')) {
                        const href = a.getAttribute('href') || '';
                        const aria = a.getAttribute('aria-label') || '';
                        const low = href.toLowerCase();
                        const alow = aria.toLowerCase();
                        if (!href || low.startsWith('#') || low.startsWith('javascript:')) continue;
                        if (a.getAttribute('role') === 'tab') continue;
                        if (low.includes('/a/not-turned-in') || low.includes('/h?') || low === '/h' || low.includes('/details')) continue;
                        if (low.includes('accounts.google.com') || low.includes('policies.google.com') || low.includes('support.google.com') || low.includes('calendar.google.com') || low.includes('/drive/folders/')) continue;
                        if (alow === 'class drive folder' || alow === 'google calendar' || alow === 'google apps') continue;
                        if (/\\/c\\/[^\\/]+\\/?(?:\\?.*)?$/.test(low) || low.includes('/w/')) continue;
                        if (low.includes('classroom.google.com') && !low.includes('drive.google') && !low.includes('docs.google')) continue;
                        rows.push({
                            topic: meta.topic || 'General',
                            item_title: detTitle,
                            item_date: meta.item_date || '',
                            attachment_name: (a.innerText || aria || href).trim(),
                            aria_label: aria,
                            kind: a.getAttribute('data-attachment-kind') || '',
                            href: href,
                            item_type: 'material',
                        });
                    }
                    return rows;
                }""",
                {
                    "topic": det.get("topic") or "General",
                    "item_title": det.get("item_title") or "Item",
                    "item_date": det.get("item_date") or "",
                },
            )
            detail_rows_with_base.append((page.url or det_url, det_rows))
        except Exception:
            continue

    all_batches: list[tuple[str, list[dict[str, Any]]]] = [
        (stream_base, stream_items),
        (cw_base, cw_items),
        *detail_rows_with_base,
    ]

    by_kind: dict[str, int] = {}
    for base_url, raw_list in all_batches:
        for raw in raw_list:
            _, _, topic_clean = detect_and_strip_injection(str(raw.get("topic") or "General"))
            _, _, title_clean = detect_and_strip_injection(str(raw.get("item_title") or "Item"))
            aria_clean = str(raw.get("aria_label") or "")
            raw_att_name = _clean_attachment_name(
                str(raw.get("attachment_name") or ""),
                aria_clean,
                str(raw.get("href") or ""),
            )
            _, _, att_clean = detect_and_strip_injection(raw_att_name)
            full_url = urljoin(base_url, str(raw.get("href") or ""))
            if not full_url:
                continue
            canon_key = _canonical_attachment_key(full_url)
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)

            if topic_filter and topic_filter.strip().lower() not in topic_clean.lower():
                continue

            item_dt_str = str(raw.get("item_date") or "").strip()
            if since_dt is not None and item_dt_str:
                parsed_dt = _parse_date_only(item_dt_str)
                if parsed_dt is not None and parsed_dt < since_dt:
                    continue

            inferred_kind = _infer_kind(
                full_url,
                att_clean,
                str(raw.get("kind") or ""),
                aria_clean,
            )
            by_kind[inferred_kind] = by_kind.get(inferred_kind, 0) + 1
            if not _matches_kinds_filter(inferred_kind, kinds_filter):
                continue

            collected.append(
                ClassroomAttachment(
                    course=course.name,
                    topic=topic_clean or "General",
                    item_title=title_clean or "Item",
                    item_date=item_dt_str,
                    attachment_name=att_clean or "attachment",
                    kind=inferred_kind,
                    url=full_url,
                    item_type=str(raw.get("item_type") or "material"),
                )
            )

    if scan_stats is not None:
        scan_stats["items_found"] = int(scan_stats.get("items_found", 0)) + items_found
        scan_stats["items_opened"] = int(scan_stats.get("items_opened", 0)) + items_opened
        scan_stats["attachments_found"] = int(scan_stats.get("attachments_found", 0)) + len(collected)
        agg_kinds = scan_stats.setdefault("by_kind", {})
        for k, v in by_kind.items():
            agg_kinds[k] = int(agg_kinds.get(k, 0)) + v

    return collected


def _google_export_url(url: str, target_fmt: str) -> Optional[str]:
    m = re.search(r"docs\.google\.com/(document|presentation|spreadsheets)/d/([a-zA-Z0-9_-]+)", url)
    if not m:
        return None
    kind_seg, doc_id = m.group(1), m.group(2)
    return f"https://docs.google.com/{kind_seg}/d/{doc_id}/export?format={target_fmt}"


def _append_link_markdown(topic_dir: Path, item_title: str, att_name: str, url: str) -> Path:
    topic_dir.mkdir(parents=True, exist_ok=True)
    links_file = check_path(topic_dir / "links.md", mode="write")
    line = f"- [{_clean_segment(item_title)} — {att_name}]({url})\n"
    existing = links_file.read_text(encoding="utf-8") if links_file.exists() else "# Links\n\n"
    if url not in existing:
        links_file.write_text(existing + line, encoding="utf-8")
    return links_file


async def _process_single_attachment(
    att: ClassroomAttachment,
    *,
    session: BrowserSession,
    dest_root: Path,
    export_pdf: bool = False,
    manifest: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Download or record one Classroom attachment safely in read-only mode."""
    course_dir = check_path(dest_root / _clean_segment(att.course), mode="write")
    topic_dir = check_path(course_dir / _clean_segment(att.topic, "General"), mode="write")
    topic_dir.mkdir(parents=True, exist_ok=True)

    # Link-only items -> links.md
    if att.kind == "link":
        lp = _append_link_markdown(topic_dir, att.item_title, att.attachment_name, att.url)
        return {"status": "link_saved", "path": str(lp), "sha256": ""}

    if is_executable_filename(att.attachment_name):
        log_audit_event("classroom", f"blocked_exec({att.attachment_name})", "BLOCKED", "blocked", "Executable blocked")
        return {"status": "blocked_executable", "path": "", "sha256": ""}

    # Skip if already downloaded with matching recorded file + sha256
    manifest_key = f"{att.course}::{att.topic}::{att.attachment_name}::{att.url}"
    prev_rec = manifest.get(manifest_key)
    if prev_rec:
        prev_path = Path(str(prev_rec.get("path") or ""))
        if prev_path.exists() and _sha256_file(prev_path) == prev_rec.get("sha256"):
            return {"status": "skipped_existing", "path": str(prev_path), "sha256": prev_rec.get("sha256", "")}

    page = await session.current_page()
    await session.goto(att.url)
    page = await session.current_page()
    if "drive.google.com" in (page.url or "") or "docs.google.com" in (page.url or ""):
        try:
            await page.wait_for_selector('[aria-label="Download" i], [role="alert"], button', timeout=4000)
        except Exception:
            pass
        await page.wait_for_timeout(600)
    body_low = ""
    try:
        body_low = (await page.inner_text("body")).lower()
    except Exception:
        pass

    if any(cue in body_low for cue in ("download disabled", "you need access", "access denied", "request access")):
        return {"status": "download disabled / no access", "path": "", "sha256": ""}

    async def _save_via_download_locator(locator: Any, default_name: str) -> tuple[str, str, str]:
        if await locator.count() == 0:
            return "download disabled / no access", "", ""
        if await locator.is_disabled():
            return "download disabled / no access", "", ""
        aria_dis = (await locator.get_attribute("aria-disabled") or "").strip().lower()
        if aria_dis == "true":
            return "download disabled / no access", "", ""
        label = (await locator.get_attribute("aria-label") or await locator.inner_text() or "download").strip()
        assert_classroom_read_only(label)
        dl = await session.expect_download_anywhere(lambda: locator.click(), timeout_ms=20000)
        suggested = _clean_segment(dl.suggested_filename or default_name)
        if is_executable_filename(suggested):
            log_audit_event("classroom", f"blocked_exec({suggested})", "BLOCKED", "blocked", "Executable download blocked")
            return "blocked_executable", "", ""
        import tempfile as _tmp

        with _tmp.NamedTemporaryFile(dir=str(topic_dir), prefix=".dl_", delete=False) as tf:
            tmp_dl_path = Path(tf.name)
        try:
            await save_download_safely(dl, tmp_dl_path)
            raw_bytes = tmp_dl_path.read_bytes()
        except Exception:
            return "download failed", "", ""
        finally:
            tmp_dl_path.unlink(missing_ok=True)
        if is_executable_bytes(raw_bytes):
            log_audit_event("classroom", f"blocked_exec_bytes({suggested})", "BLOCKED", "blocked", "Executable magic bytes blocked")
            return "blocked_executable", "", ""
        digest = _sha256_bytes(raw_bytes)
        out_file = check_path(topic_dir / suggested, mode="write")
        if out_file.exists() and _sha256_file(out_file) == digest:
            manifest[manifest_key] = {"name": suggested, "path": str(out_file), "sha256": digest}
            _save_download_manifest(manifest)
            return "skipped_existing", str(out_file), digest
        out_file.write_bytes(raw_bytes)
        manifest[manifest_key] = {"name": suggested, "path": str(out_file), "sha256": digest}
        _save_download_manifest(manifest)
        return "downloaded", str(out_file), digest

    # Google Docs/Slides/Sheets export URL when on real docs.google.com
    ext_map = {"docs": "docx", "slides": "pptx", "sheets": "xlsx"}
    if att.kind in ext_map and "docs.google.com/" in att.url:
        fmt = ext_map[att.kind]
        exp_url = _google_export_url(att.url, fmt)
        if exp_url:
            resp = await page.context.request.get(exp_url)
            if resp.status == 200:
                payload = await resp.body()
                if is_executable_bytes(payload):
                    return {"status": "blocked_executable", "path": "", "sha256": ""}
                fname = _clean_segment(att.attachment_name)
                if not fname.lower().endswith(f".{fmt}"):
                    fname = f"{fname}.{fmt}"
                digest = _sha256_bytes(payload)
                out_file = check_path(topic_dir / fname, mode="write")
                if out_file.exists() and _sha256_file(out_file) == digest:
                    return {"status": "skipped_existing", "path": str(out_file), "sha256": digest}
                out_file.write_bytes(payload)
                manifest[manifest_key] = {"name": fname, "path": str(out_file), "sha256": digest}
                _save_download_manifest(manifest)
                if export_pdf:
                    pdf_url = _google_export_url(att.url, "pdf")
                    if pdf_url:
                        pdf_resp = await page.context.request.get(pdf_url)
                        if pdf_resp.status == 200:
                            pdf_name = Path(fname).with_suffix(".pdf").name
                            check_path(topic_dir / pdf_name, mode="write").write_bytes(await pdf_resp.body())
                return {"status": "downloaded", "path": str(out_file), "sha256": digest}
            return {"status": "download disabled / no access", "path": "", "sha256": ""}

    # Google Drive file viewer: verify visible Download button is enabled, then fetch via authenticated
    # uc?export=download endpoint to avoid persistent-context Chromium download bubble crashes.
    m_drive = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", att.url)
    if m_drive:
        file_id = m_drive.group(1)
        vis_btn = page.locator('[aria-label="Download" i]:visible, [data-tooltip="Download" i]:visible').first
        if await vis_btn.count() == 0:
            return {"status": "download disabled / no access", "path": "", "sha256": ""}
        if await vis_btn.is_disabled() or (await vis_btn.get_attribute("aria-disabled") or "").strip().lower() == "true":
            return {"status": "download disabled / no access", "path": "", "sha256": ""}
        assert_classroom_read_only(
            (await vis_btn.get_attribute("aria-label") or await vis_btn.inner_text() or "download").strip()
        )
        uc_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        resp = await page.context.request.get(uc_url)
        if resp.status == 200:
            ct = (resp.headers.get("content-type") or "").lower()
            cd = resp.headers.get("content-disposition") or ""
            payload = await resp.body()
            if payload and "text/html" not in ct:
                suggested = ""
                m_fn = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd, re.I)
                if m_fn:
                    suggested = _clean_segment(m_fn.group(1))
                if not suggested:
                    suggested = _clean_segment(att.attachment_name)
                if is_executable_filename(suggested) or is_executable_bytes(payload):
                    log_audit_event("classroom", f"blocked_exec({suggested})", "BLOCKED", "blocked", "Executable blocked")
                    return {"status": "blocked_executable", "path": "", "sha256": ""}
                digest = _sha256_bytes(payload)
                out_file = check_path(topic_dir / suggested, mode="write")
                if out_file.exists() and _sha256_file(out_file) == digest:
                    manifest[manifest_key] = {"name": suggested, "path": str(out_file), "sha256": digest}
                    _save_download_manifest(manifest)
                    return {"status": "skipped_existing", "path": str(out_file), "sha256": digest}
                out_file.write_bytes(payload)
                manifest[manifest_key] = {"name": suggested, "path": str(out_file), "sha256": digest}
                _save_download_manifest(manifest)
                return {"status": "downloaded", "path": str(out_file), "sha256": digest}
        return {"status": "download disabled / no access", "path": "", "sha256": ""}

    # Viewer button download (mock Classroom / Drive viewers)
    dl_btn = page.locator('[aria-label="Download" i]:visible, [aria-label="Download" i], button:has-text("Download"), a:has-text("Download")').first
    status, saved_p, sha = await _save_via_download_locator(dl_btn, att.attachment_name)
    if status == "downloaded" and export_pdf and att.kind in ("docs", "slides", "sheets"):
        pdf_btn = page.locator('[aria-label="Download PDF" i], a:has-text("Download PDF")').first
        if await pdf_btn.count() > 0:
            await _save_via_download_locator(pdf_btn, Path(att.attachment_name).with_suffix(".pdf").name)
    return {"status": status, "path": saved_p, "sha256": sha}


def _render_preview_table(attachments: Sequence[ClassroomAttachment], console: Console) -> None:
    table = Table(
        title=f"[bold {YELLOW}]⚡ Classroom Download Queue Preview ({len(attachments)} item(s))[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Topic", style=f"bold {CYAN}")
    table.add_column("Item")
    table.add_column("Attachment")
    table.add_column("Type", width=8)
    for idx, att in enumerate(attachments, 1):
        table.add_row(str(idx), att.topic, att.item_title, att.attachment_name, att.kind)
    console.print(table)


def _write_classroom_csv(course_name: str, rows: list[dict[str, Any]]) -> Path:
    ensure_spark_home()
    out_dir = get_outputs_dir() / "classroom"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{datetime.now().strftime('%Y-%m-%d')}.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["course", "topic", "item", "attachment", "type", "status", "path", "sha256"])
        for r in rows:
            writer.writerow(
                [
                    course_name,
                    r.get("topic", ""),
                    r.get("item", ""),
                    r.get("attachment", ""),
                    r.get("type", ""),
                    r.get("status", ""),
                    r.get("path", ""),
                    r.get("sha256", ""),
                ]
            )
    return csv_path


async def _execute_classroom_queue(
    queue: JobQueue,
    *,
    session: BrowserSession,
    dest_root: Path,
    export_pdf: bool = False,
    pause_range: tuple[float, float] = (1.0, 3.0),
    console: Optional[Console] = None,
) -> JobQueue:
    manifest = _load_download_manifest()

    async def _worker(job: Job, _q: JobQueue) -> dict[str, Any]:
        att = ClassroomAttachment(**job.payload)
        res = await _process_single_attachment(
            att,
            session=session,
            dest_root=dest_root,
            export_pdf=export_pdf,
            manifest=manifest,
        )
        if res["status"] == "downloaded" and pause_range[1] > 0:
            await asyncio.sleep(random.uniform(pause_range[0], pause_range[1]))
        return {
            "topic": att.topic,
            "item": att.item_title,
            "attachment": att.attachment_name,
            "type": att.kind,
            **res,
        }

    return await run_queue(
        queue.queue_id,
        _worker,
    )


async def download_classroom_items(
    class_query: str,
    *,
    session: BrowserSession,
    url: str = CLASSROOM_URL,
    topic: Optional[str] = None,
    since: Optional[str] = None,
    kinds: Optional[str] = None,
    dest: Optional[str | Path] = None,
    export_pdf: bool = False,
    run_index: bool = False,
    yes: bool = False,
    headless: Optional[bool] = None,
    pause_range: tuple[float, float] = (1.0, 3.0),
    max_files: Optional[int] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Read-only Classroom download workflow: match class, preview queue, download via Stage 7.5B queue."""
    out = console or create_console()
    courses = await list_classes(session, url=url, headless=headless, console=out)
    matched = match_classroom_class(class_query, courses)

    out.print(
        f"[{CYAN}]Matched class:[/] [bold]{matched.name}[/]"
        + (f" ({matched.section})" if matched.section else "")
    )
    if not _prompt_yes_no(
        f"Inspect Classwork for '{matched.name}'? [y/n]: ",
        yes=yes,
        input_fn=input_fn,
    ):
        return {"cancelled": True, "course": matched.name, "results": []}

    attachments = await enumerate_classwork(
        session,
        matched,
        topic_filter=topic,
        since_date=since,
        kinds_filter=kinds,
    )
    if not attachments:
        out.print(f"[{YELLOW}]No matching Classroom attachments found.[/]")
        return {"cancelled": False, "course": matched.name, "results": []}

    if max_files is not None and max_files > 0 and len(attachments) > max_files:
        attachments = attachments[:max_files]

    _render_preview_table(attachments, out)
    if not _prompt_yes_no(
        f"Download {len(attachments)} item(s) to Classroom folder? [y/n]: ",
        yes=yes,
        input_fn=input_fn,
    ):
        return {"cancelled": True, "course": matched.name, "results": []}

    dest_root = resolve_classroom_dest(dest, yes=yes, console=out, input_fn=input_fn)
    jobs = [("classroom_attachment", att.model_dump()) for att in attachments]
    queue = create_queue(
        jobs,
        name=f"Classroom: {matched.name}",
        kind="classroom_download",
        max_retries=1,
        backoff_base_s=0.1,
        meta={
            "course": matched.name,
            "dest_root": str(dest_root),
            "export_pdf": export_pdf,
        },
    )

    final_q = await _execute_classroom_queue(
        queue,
        session=session,
        dest_root=dest_root,
        export_pdf=export_pdf,
        pause_range=pause_range,
        console=out,
    )

    rows = [dict(j.result) for j in final_q.jobs if isinstance(j.result, dict)]
    csv_path = _write_classroom_csv(matched.name, rows)

    # Summary table
    sum_tbl = Table(
        title=f"[bold {YELLOW}]⚡ Classroom Download Summary ({matched.name})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    sum_tbl.add_column("Topic", style=f"bold {CYAN}")
    sum_tbl.add_column("Attachment")
    sum_tbl.add_column("Status")
    sum_tbl.add_column("Saved Path", style=DIM_GRAY)
    for r in rows:
        st = str(r.get("status", ""))
        st_fmt = f"[{GREEN}]{st}[/]" if st in ("downloaded", "link_saved") else f"[{YELLOW}]{st}[/]"
        sum_tbl.add_row(str(r.get("topic", "")), str(r.get("attachment", "")), st_fmt, str(r.get("path", "")))
    out.print(sum_tbl)
    out.print(f"[{CYAN}]CSV summary saved:[/] {csv_path}")

    if run_index:
        from spark_cli.index.scanner import build_index

        add_allowed_root(str(dest_root))
        build_index([dest_root], show_progress=False, console=out)

    log_audit_event(
        "classroom",
        f"classroom_download({matched.name})",
        "SAFE",
        "allowed",
        f"queue={final_q.queue_id}, items={len(rows)}",
    )
    return {
        "cancelled": False,
        "course": matched.name,
        "queue_id": final_q.queue_id,
        "dest_root": str(dest_root),
        "csv_path": str(csv_path),
        "results": rows,
    }


async def resume_classroom_queue(
    queue_id: str,
    *,
    session: BrowserSession,
    pause_range: tuple[float, float] = (1.0, 3.0),
    console: Optional[Console] = None,
) -> JobQueue:
    """Resume an interrupted Classroom download queue without re-downloading completed jobs."""
    q = load_queue(queue_id)
    dest_root = resolve_classroom_dest(q.meta.get("dest_root"), yes=True, console=console)
    export_pdf = bool(q.meta.get("export_pdf", False))
    return await _execute_classroom_queue(
        q,
        session=session,
        dest_root=dest_root,
        export_pdf=export_pdf,
        pause_range=pause_range,
        console=console,
    )


async def _resume_classroom_handler(
    queue: JobQueue,
    *,
    console: Optional[Console] = None,
    headless: Optional[bool] = None,
    **_kwargs: Any,
) -> JobQueue:
    cfg = load_config()
    async with BrowserSession(
        profile=cfg.profile,
        headless=cfg.headless if headless is None else headless,
        downloads_dir=cfg.downloads_dir,
        config=cfg,
    ) as sess:
        return await resume_classroom_queue(queue.queue_id, session=sess, console=console)


register_queue_handler("classroom_download", _resume_classroom_handler)


class ClassroomDownloadRecipe(Recipe):
    """Read-only Google Classroom attachment downloader built on the Stage 7.5B queue engine."""

    name = "classroom-download"
    description = "List or download Google Classroom materials/attachments read-only via queue"
    keywords = [
        "classroom",
        "classrooms",
        "google classroom",
        "download classroom",
        "classwork",
        "download class notes",
        "list my classes",
        "list my classrooms",
        "show my classes",
        "show my classrooms",
        "my classes",
        "my classrooms",
        "download all pdf notes",
        "download all notes",
        "download pdf notes",
        "download notes from",
        "fetch slides",
    ]
    inputs = [
        RecipeInput(name="class_name", type="str", description="Class name (fuzzy matched)", required=True),
        RecipeInput(name="topic", type="str", description="Optional topic filter", default="", required=False),
        RecipeInput(name="since", type="str", description="Optional YYYY-MM-DD cutoff", default="", required=False),
        RecipeInput(name="kinds", type="str", description="notes,slides,pdf,docs,sheets", default="", required=False),
        RecipeInput(name="dest", type="str", description="Destination folder (default ~/Documents/Classroom)", default="", required=False),
        RecipeInput(name="pdf", type="bool", description="Also export PDF for Docs/Slides/Sheets", default=False, required=False),
        RecipeInput(name="index", type="bool", description="Index downloaded folder afterwards", default=False, required=False),
        RecipeInput(name="url", type="str", description="Classroom URL override", default=CLASSROOM_URL, required=False),
        RecipeInput(name="yes", type="bool", description="Auto-confirm preview prompts", default=False, required=False),
        RecipeInput(name="max_files", type="int", description="Optional cap on downloaded files", default=0, required=False),
    ]

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        return dict(inputs)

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
        if str(spec.get("class_name") or "").strip() == "__list__":
            courses = await list_classes(
                session,
                url=str(spec.get("url") or CLASSROOM_URL),
                console=ui,
            )
            return RecipeResult(
                success=True,
                recipe_name=self.name,
                message=f"Found {len(courses)} Classroom course(s).",
                steps_run=1,
                outputs={"courses": courses, "count": len(courses)},
            )
        max_f = int(spec.get("max_files") or 0) or None
        res = await download_classroom_items(
            str(spec["class_name"]),
            session=session,
            url=str(spec.get("url") or CLASSROOM_URL),
            topic=str(spec.get("topic") or "") or None,
            since=str(spec.get("since") or "") or None,
            kinds=str(spec.get("kinds") or "") or None,
            dest=str(spec.get("dest") or "") or None,
            export_pdf=bool(spec.get("pdf")),
            run_index=bool(spec.get("index")),
            yes=bool(spec.get("yes")),
            max_files=max_f,
            console=ui,
        )
        files_out = [r["path"] for r in res.get("results", []) if r.get("path")]
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Classroom download complete ({len(files_out)} file(s)).",
            files=files_out,
            steps_run=len(res.get("results", [])),
            outputs=res,
        )
