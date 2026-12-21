"""Deterministic Google Docs letter builder recipe (`google-doc-letter`)."""

from __future__ import annotations

import asyncio
from datetime import datetime
import os
from pathlib import Path
import re
from typing import Any, Callable, Optional

from docx import Document
from rich import box
from rich.console import Console
from rich.panel import Panel

from spark_cli.agent.snapshot import take_snapshot
from spark_cli.browser import BrowserSession, detect_blocker, is_closed_page_error, save_download_safely, wait_for_human
from spark_cli.cleanup import record_created_item
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.docs.letters.generator import (
    LetterSpec,
    approve_letter_spec,
    generate_letter_spec,
    render_letter_text,
)
from spark_cli.docs.letters.templates import get_letter_template
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.diagnose import record_locator_attempt
from spark_cli.recipes.forms.builder import copy_to_clipboard, dismiss_overlays
from spark_cli.recipes.progress import load_progress
from spark_cli.recipes.locators import force_english_url
from spark_cli.recipes.steps import NonRetryableStepError, Step, execute_recipe_steps
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import add_allowed_root, check_path, list_allowed_roots
from spark_cli.safety.risk import Risk, RiskLevel
from spark_cli.system.apps import open_path
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console


def default_letters_download_dir() -> Path:
    """Return default letter download directory (~/Documents/SparkLetters)."""
    return (Path.home() / "Documents" / "SparkLetters").expanduser().resolve()


def sanitize_doc_filename(raw_name: str, ext: str) -> str:
    """Allow only ASCII letters, digits, spaces, '.', '_', and '-' cleanly."""
    ext_clean = "." + ext.lstrip(".").lower()
    cleaned = re.sub(r"[^A-Za-z0-9 ._-]+", "", (raw_name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    if not cleaned:
        cleaned = "Spark Document"
    if cleaned.lower().endswith(ext_clean):
        cleaned = cleaned[: -len(ext_clean)].strip(" ._-")
    return f"{cleaned[:96]}{ext_clean}"


def resolve_letters_download_dir(
    custom_dir: Optional[str | Path] = None,
    *,
    yes: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Path:
    """Ensure the letter download folder is inside ~/.spark/access.toml allowlist."""
    out_console = console or create_console()
    target = (
        Path(custom_dir).expanduser().resolve()
        if custom_dir
        else default_letters_download_dir()
    )

    try:
        verified = check_path(target, mode="write")
        verified.mkdir(parents=True, exist_ok=True)
        return verified
    except PermissionError as err:
        # Sensitive folders (~/.ssh, /etc, ~/.spark/profiles) must ALWAYS remain denied
        msg_low = str(err).lower()
        if "protected directory" in msg_low:
            raise

    allowed = [Path(r).resolve() for r in list_allowed_roots()]
    already_allowed = any(target == r or r in target.parents for r in allowed)
    if not already_allowed:
        if not yes:
            prompt_call = input_fn or input
            out_console.print(
                f"[{YELLOW}]Allow Spark to add download folder to allowlist?[/] [bold {CYAN}]{target}[/]"
            )
            try:
                ans = prompt_call("Allow folder access? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans not in ("y", "yes"):
                raise PermissionError(
                    f"Download folder '{target}' was not approved for allowlist access."
                )
        add_allowed_root(str(target))

    verified = check_path(target, mode="write")
    verified.mkdir(parents=True, exist_ok=True)
    return verified


def extract_docx_text(docx_path: Path) -> str:
    """Read normalized paragraph & table text from a .docx file using python-docx."""
    doc = Document(str(docx_path))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for tbl in doc.tables:
        for row in tbl.rows:
            row_txt = " ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_txt:
                parts.append(row_txt)
    return "\n".join(parts)


def verify_docx_matches_text(docx_path: Path, expected_text: str) -> tuple[bool, str]:
    """Compare downloaded .docx text (normalized whitespace) against approved LetterSpec text."""
    if not docx_path.exists():
        return False, f"Downloaded .docx missing at {docx_path}"

    actual_raw = extract_docx_text(docx_path)
    norm_actual = re.sub(r"\s+", " ", actual_raw).strip()
    norm_expected = re.sub(r"\s+", " ", expected_text).strip()

    if not norm_actual:
        return False, "Downloaded .docx contains no readable text."

    if norm_actual == norm_expected:
        return True, "Exact match (normalized whitespace)."

    # Check word-level containment and coverage to tolerate minor Docs soft line wrapping
    exp_lines = [re.sub(r"\s+", " ", ln).strip() for ln in expected_text.splitlines() if ln.strip()]
    missing_lines = [ln for ln in exp_lines if ln not in norm_actual]
    if not missing_lines:
        return True, "Verified all letter lines present in downloaded .docx."

    ratio = 1.0 - (len(missing_lines) / max(1, len(exp_lines)))
    preview = "; ".join(m[:50] for m in missing_lines[:3])
    return False, (
        f"Verification mismatch ({len(missing_lines)}/{len(exp_lines)} lines missing, "
        f"match={ratio:.0%}): {preview}"
    )


def _save_debug_screenshot(page: Any, step_slug: str) -> Optional[str]:
    """Capture debug PNG to ~/.spark/debug/8d2/ if possible."""
    try:
        ensure_spark_home()
        dbg_dir = get_spark_home() / "debug" / "8d2"
        dbg_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_p = dbg_dir / f"{stamp}_{step_slug}.png"
        # Caller calls async screenshot separately; helper returns path
        return str(out_p)
    except Exception:
        return None


async def _is_editor_focused(page: Any) -> bool:
    """Return True if browser focus is currently inside Docs editor (excluding Rename/Gemini)."""
    try:
        return bool(
            await page.evaluate(
                """() => {
                    const a = document.activeElement;
                    if (!a || a === document.body) return false;
                    const aria = (a.getAttribute('aria-label') || '').toLowerCase();
                    if (aria.includes('rename') || aria.includes('gemini')) return false;
                    if (a.tagName === 'IFRAME' && (a.className || '').includes('docs-texteventtarget')) return true;
                    return a.getAttribute('role') === 'textbox' || a.isContentEditable;
                }"""
            )
        )
    except Exception:
        return False


async def _focus_docs_editor(page: Any) -> bool:
    """Locate and focus Google Docs editor surface via ARIA role/label or document canvas."""
    if await _is_editor_focused(page):
        return True

    semantic_locators = [
        page.get_by_role("textbox", name=re.compile(r"document|editor|content", re.I)).first,
        page.locator('[role="textbox"][aria-label*="Document" i]').first,
        page.locator('[contenteditable="true"]:not([role="combobox"])').first,
        page.locator('[aria-label*="Document content" i]').first,
    ]
    for loc in semantic_locators:
        try:
            if await loc.count() > 0 and await loc.is_visible():
                await loc.click(timeout=4000)
                await asyncio.sleep(0.15)
                if await _is_editor_focused(page):
                    return True
        except Exception:
            continue

    # Modern Google Docs renders document pages on <canvas> and captures typing in docs-texteventtarget-iframe
    try:
        can = page.locator("canvas.kix-canvas-tile-content, .kix-appview-editor canvas, canvas").first
        if await can.count() > 0 and await can.is_visible():
            box = await can.bounding_box()
            if box and box["width"] > 100 and box["height"] > 100:
                await page.mouse.click(box["x"] + box["width"] / 2, box["y"] + min(140, box["height"] / 3))
                await asyncio.sleep(0.25)
                if await _is_editor_focused(page):
                    return True
    except Exception:
        pass
    return False


async def _find_title_input(
    page: Any,
    state: Optional[dict[str, Any]] = None,
) -> Any:
    """Find Google Docs Rename / Document title field via ARIA locators or toolbar label."""
    editable_candidates = [
        ('role=textbox name=/rename|document title|untitled document|document name/i', "aria_role", lambda: page.get_by_role("textbox", name=re.compile(r"rename|document title|untitled document|document name", re.I)).first),
        ('input[aria-label*="Rename" i]', "aria_label", lambda: page.locator('input[aria-label*="Rename" i]').first),
        ('input[aria-label*="Document title" i]', "aria_label", lambda: page.locator('input[aria-label*="Document title" i]').first),
        ('input[aria-label*="title" i]', "aria_label", lambda: page.locator('input[aria-label*="title" i]').first),
        ('[contenteditable="true"][aria-label*="Rename" i]', "aria_label", lambda: page.locator('[contenteditable="true"][aria-label*="Rename" i]').first),
    ]
    for desc, strat, make_loc in editable_candidates:
        record_locator_attempt(state, desc, strat)
        try:
            loc = make_loc()
            if await loc.count() > 0 and await loc.is_visible():
                return loc
        except Exception:
            continue

    click_candidates = [
        ('role=button name=/rename|document title|untitled document/i', "aria_role_button", lambda: page.get_by_role("button", name=re.compile(r"rename|document title|untitled document", re.I)).first),
        ('[aria-label*="Rename" i]', "aria_label_any", lambda: page.locator('[aria-label*="Rename" i]').first),
        ('[aria-label*="Document title" i]', "aria_label_any", lambda: page.locator('[aria-label*="Document title" i]').first),
        ('text="Untitled document" (topbar)', "visible_text", lambda: page.get_by_text(re.compile(r"^\s*Untitled document\s*$", re.I)).first),
    ]
    for desc, strat, make_loc in click_candidates:
        record_locator_attempt(state, desc, strat)
        try:
            loc = make_loc()
            if await loc.count() > 0 and await loc.is_visible():
                if strat == "visible_text":
                    box_rect = await loc.bounding_box()
                    if box_rect and box_rect.get("y", 999) > 160:
                        continue
                return loc
        except Exception:
            continue
    return None


async def _try_file_rename(
    page: Any,
    doc_title: str,
    state: Optional[dict[str, Any]] = None,
) -> bool:
    """Fallback: rename the document via File > Rename menu item."""
    record_locator_attempt(state, 'role=menuitem name="File" -> role=menuitem name="Rename"', "menu_file_rename")
    try:
        await dismiss_overlays(page)
        file_btn = page.get_by_role("menuitem", name=re.compile(r"^File$", re.I)).first
        if await file_btn.count() == 0 or not await file_btn.is_visible():
            file_btn = page.get_by_role("button", name=re.compile(r"^File$", re.I)).first
        if await file_btn.count() == 0 or not await file_btn.is_visible():
            return False
        await file_btn.click(timeout=3000)
        await asyncio.sleep(0.2)

        rename_item = page.get_by_role("menuitem", name=re.compile(r"^Rename", re.I)).first
        if await rename_item.count() == 0 or not await rename_item.is_visible():
            rename_item = page.get_by_text(re.compile(r"^\s*Rename\s*$", re.I)).first
        if await rename_item.count() == 0 or not await rename_item.is_visible():
            await page.keyboard.press("Escape")
            return False
        await rename_item.click(timeout=3000)
        await asyncio.sleep(0.25)

        title_loc = await _find_title_input(page, state=state)
        if title_loc is not None:
            try:
                is_input = bool(
                    await title_loc.evaluate(
                        "el => el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable"
                    )
                )
            except Exception:
                is_input = False
            if is_input:
                await title_loc.click(timeout=3000)
                await title_loc.fill(doc_title, timeout=3000)
                await title_loc.press("Enter", timeout=3000)
            else:
                await title_loc.click(timeout=3000)
                await asyncio.sleep(0.15)
                await page.keyboard.press("Control+a")
                await page.keyboard.type(doc_title, delay=10)
                await page.keyboard.press("Enter")
        else:
            active_ok = False
            try:
                active_ok = bool(
                    await page.evaluate(
                        "() => { const a = document.activeElement; return Boolean(a && (a.tagName === 'INPUT' || a.tagName === 'TEXTAREA' || a.isContentEditable)); }"
                    )
                )
            except Exception:
                active_ok = False
            if not active_ok:
                return False
            await page.keyboard.press("Control+a")
            await page.keyboard.type(doc_title, delay=10)
            await page.keyboard.press("Enter")

        ok_btn = page.get_by_role("button", name=re.compile(r"^\s*(OK|Rename|Save)\s*$", re.I)).first
        try:
            if await ok_btn.count() > 0 and await ok_btn.is_visible():
                await ok_btn.click(timeout=2000)
        except Exception:
            pass
        await asyncio.sleep(0.2)
        return True
    except Exception:
        try:
            await page.keyboard.press("Escape")
        except Exception:
            pass
        return False


def is_forbidden_share_action(action_label: str) -> bool:
    """Block any sharing, invite, or collaborator dialog attempt in Docs recipes."""
    low = (action_label or "").lower()
    return any(tok in low for tok in ("share", "collaborator", "invite", "anyone with the link"))


def extract_doc_id_from_url(url: str) -> str:
    """Extract canonical Google Docs document id from edit or mock URL."""
    raw = (url or "").strip()
    if not raw:
        return ""
    m = re.search(r"/document/d/([^/?#]+)", raw)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"[?&](?:doc_id|id)=([^&#]+)", raw)
    if m2:
        return m2.group(1).strip()
    return ""


async def execute_google_docs_build(
    *,
    recipe_name: str,
    doc_title: str,
    full_text: str,
    bold_target: str,
    target_url: str,
    fmt: str,
    download_dir: Optional[str],
    yes: bool,
    copy: bool,
    open_folder: bool,
    session: BrowserSession,
    ui: Console,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    context: Optional[dict[str, Any]] = None,
    resume_doc_url: Optional[str] = None,
    resume_from_download: bool = False,
    initial_state: Optional[dict[str, Any]] = None,
    on_doc_created: Optional[Callable[[str, str], Any]] = None,
) -> RecipeResult:
    """Shared deterministic 9-step Google Docs creator, exporter, and verifier (resumable)."""
    from spark_cli.docs.local_builder import (
        record_docs_failure,
        reset_docs_failures,
        save_output_mirror,
        should_suggest_local_fallback,
    )

    ctx = context or {}
    dashboard = ctx.get("dashboard")
    logger = ctx.get("logger")
    yolo = bool(ctx.get("yolo", False))
    cfg = config or load_config()
    run_id = logger.run_id if logger else datetime.now().strftime("%Y%m%d_%H%M%S")

    dl_dir = resolve_letters_download_dir(
        download_dir or None,
        yes=yes,
        console=ui,
    )

    docs_risk = Risk(
        level=RiskLevel.CAUTION,
        kind="create_edit",
        reason=f"Create and type '{doc_title}' in Google Docs (no sharing/collaborators).",
        element_label=doc_title,
    )

    def _record_doc(url_val: str, state_dict: dict[str, Any]) -> str:
        did = extract_doc_id_from_url(url_val)
        if url_val:
            state_dict["doc_url"] = url_val
        if did:
            state_dict["doc_id"] = did
        if did or ("/document/" in (url_val or "")):
            try:
                record_created_item(
                    title=doc_title,
                    item_type="google-doc",
                    edit_url=url_val,
                    item_id=did,
                    run_id=run_id,
                )
            except Exception:
                pass
            if on_doc_created is not None:
                try:
                    on_doc_created(did, url_val)
                except Exception:
                    pass
        return did

    async def _step_open(sess: BrowserSession, state: dict[str, Any]) -> str:
        existing_doc_url = str(state.get("doc_url") or resume_doc_url or "")
        if existing_doc_url and extract_doc_id_from_url(existing_doc_url):
            landed = await sess.goto(existing_doc_url)
            page = await sess.current_page(fallback_url=existing_doc_url)
            await dismiss_overlays(page)
            _record_doc(landed, state)
            return f"Reopened existing doc {landed}"

        if is_forbidden_share_action(target_url):
            raise NonRetryableStepError("Refused: Docs sharing URLs are blocked.")
        landed = await sess.goto(target_url)
        if "docs.new" in target_url and "/document/" not in landed:
            landed = await sess.goto("https://docs.google.com/document/create?hl=en")
        page = await sess.current_page(fallback_url=landed or target_url)
        blocker = await detect_blocker(page)
        if blocker is not None:
            ui.print(
                f"[{YELLOW}]Sign-in/verification required ({blocker}). "
                "Run `spark login google` or sign in now.[/]"
            )
            await wait_for_human(sess, blocker, console=ui)
            page = await sess.current_page(fallback_url=landed or target_url)
            landed = page.url
        await dismiss_overlays(page)
        _record_doc(landed, state)
        return f"Opened {landed}"

    async def _check_open(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        return await detect_blocker(page) is None

    async def _step_wait_editor(sess: BrowserSession, state: dict[str, Any]) -> str:
        for _ in range(25):
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            await dismiss_overlays(page)
            title_loc = await _find_title_input(page, state=state)
            focused_ok = await _focus_docs_editor(page)
            if title_loc is not None or focused_ok:
                _record_doc(page.url, state)
                return "Google Docs editor ready."
            await asyncio.sleep(0.35)
        raise RuntimeError("Google Docs editor surface or title box did not appear.")

    async def _read_title_text(loc: Any) -> str:
        if loc is None:
            return ""
        try:
            return str(await loc.input_value(timeout=1500)).strip()
        except Exception:
            pass
        try:
            return str(await loc.inner_text(timeout=1500)).strip()
        except Exception:
            return ""

    async def _step_set_title(sess: BrowserSession, state: dict[str, Any]) -> str:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        await dismiss_overlays(page)
        title_loc = await _find_title_input(page, state=state)
        if title_loc is not None:
            await dismiss_overlays(page, target_locator=title_loc)
            try:
                is_input = bool(
                    await title_loc.evaluate(
                        "el => el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable"
                    )
                )
            except Exception:
                is_input = False
            try:
                await title_loc.click(timeout=3000)
                if is_input:
                    await title_loc.fill(doc_title, timeout=3000)
                    await title_loc.press("Enter", timeout=3000)
                else:
                    await asyncio.sleep(0.2)
                    revealed = await _find_title_input(page, state=state)
                    rev_is_input = False
                    if revealed is not None:
                        try:
                            rev_is_input = bool(
                                await revealed.evaluate(
                                    "el => el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable"
                                )
                            )
                        except Exception:
                            rev_is_input = False
                    if revealed is not None and rev_is_input:
                        await revealed.fill(doc_title, timeout=3000)
                        await revealed.press("Enter", timeout=3000)
                    else:
                        active_editable = await page.evaluate(
                            "() => { const a = document.activeElement; return Boolean(a && (a.tagName === 'INPUT' || a.tagName === 'TEXTAREA' || a.isContentEditable)); }"
                        )
                        if active_editable:
                            await page.keyboard.press("Control+a")
                            await page.keyboard.type(doc_title, delay=10)
                            await page.keyboard.press("Enter")
                await asyncio.sleep(0.2)
                after_loc = await _find_title_input(page, state=state)
                after_val = await _read_title_text(after_loc)
                if doc_title[:10].lower() in after_val.lower() or after_val.strip() == doc_title:
                    state["title"] = doc_title
                    state["title_deferred"] = False
                    _record_doc(page.url, state)
                    return f"Set title '{doc_title}'."
            except Exception:
                pass

        if await _try_file_rename(page, doc_title, state=state):
            state["title"] = doc_title
            state["title_via_menu"] = True
            state["title_deferred"] = False
            _record_doc(page.url, state)
            return f"Set title via File > Rename: '{doc_title}'."

        state["title"] = doc_title
        state["title_deferred"] = True
        state["title_warning"] = (
            "Title field could not be edited before body; deferred to File > Rename after autosave."
        )
        ui.print(f"[{YELLOW}]⚠ {state['title_warning']}[/]")
        _record_doc(page.url, state)
        return "Skipped titling for now (deferred to end)."

    async def _check_title(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        if state.get("title_deferred") or state.get("title_via_menu"):
            return True
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        title_loc = await _find_title_input(page, state=state)
        val = await _read_title_text(title_loc)
        return bool(val) and (doc_title[:10].lower() in val.lower() or val.strip() == doc_title)

    async def _step_type_content(sess: BrowserSession, state: dict[str, Any]) -> str:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        await dismiss_overlays(page)
        focused = await _focus_docs_editor(page)
        if not focused:
            raise RuntimeError("Could not focus Google Docs editor surface via ARIA role/label.")

        lines = full_text.splitlines()
        typed_chars = 0
        for idx, ln in enumerate(lines):
            if ln:
                for offset in range(0, len(ln), 120):
                    chunk = ln[offset : offset + 120]
                    await page.keyboard.type(chunk, delay=4)
                    typed_chars += len(chunk)
            if idx < len(lines) - 1:
                await page.keyboard.press("Enter")

        await asyncio.sleep(0.25)
        state["typed_chars"] = typed_chars
        return f"Typed {len(lines)} lines ({typed_chars} chars) into editor."

    async def _check_type(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        try:
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            snap = await take_snapshot(page, include_screenshot=False)
            vis = (snap.visible_text or "").lower()
            if bold_target.lower()[:20] in vis:
                return True
            txt_len = await page.evaluate(
                "() => { const ed = document.querySelector('[role=\"textbox\"][aria-label*=\"Document\" i],[contenteditable=\"true\"]:not([role=\"combobox\"])'); return ed ? (ed.innerText || '').trim().length : 0; }"
            )
            if int(txt_len) >= max(20, len(bold_target)):
                return True
            if await _is_editor_focused(page) and int(state.get("typed_chars") or 0) >= max(20, len(bold_target)):
                return True
            return False
        except Exception:
            return False

    async def _step_format(sess: BrowserSession, state: dict[str, Any]) -> str:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        focused = await _is_editor_focused(page) or await _focus_docs_editor(page)
        if not focused:
            raise RuntimeError("Cannot apply formatting: editor unfocused.")
        await page.keyboard.press("Control+Home")
        lines = full_text.splitlines()
        subj_idx = next((i for i, l in enumerate(lines) if bold_target and bold_target in l), 0)
        for _ in range(subj_idx):
            await page.keyboard.press("ArrowDown")
        await page.keyboard.press("Home")
        await page.keyboard.press("Shift+End")
        await page.keyboard.press("Control+b")
        await page.keyboard.press("Control+Shift+l")
        await asyncio.sleep(0.15)
        return "Applied minimal keyboard-only formatting (bold line, left-align)."

    async def _step_wait_autosave(sess: BrowserSession, state: dict[str, Any]) -> str:
        for _ in range(25):
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            for txt in ("Saved to Drive", "All changes saved in Drive", "Document status: Saved"):
                loc = page.get_by_text(txt, exact=False).first
                try:
                    if await loc.count() > 0 and await loc.is_visible():
                        _record_doc(page.url, state)
                        return f"Autosave confirmed: '{txt}'."
                except Exception:
                    pass
                aria_loc = page.locator(f'[aria-label*="{txt}" i]').first
                try:
                    if await aria_loc.count() > 0:
                        _record_doc(page.url, state)
                        return f"Autosave confirmed: '{txt}'."
                except Exception:
                    pass
            await asyncio.sleep(0.35)
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        saving_loc = page.get_by_text("Saving...", exact=False).first
        if await saving_loc.count() > 0 and await saving_loc.is_visible():
            raise RuntimeError("Google Docs autosave stayed stuck in 'Saving...'.")
        _record_doc(page.url, state)
        return "Autosave check completed."

    async def _step_capture_url(sess: BrowserSession, state: dict[str, Any]) -> str:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        cur_url = page.url
        _record_doc(cur_url, state)
        return f"Docs URL: {cur_url}"

    async def _step_download(sess: BrowserSession, state: dict[str, Any]) -> str:
        downloaded: list[str] = []
        want_docx = fmt in ("docx", "both")
        want_pdf = fmt in ("pdf", "both")
        recovery_url = str(state.get("doc_url") or resume_doc_url or target_url)

        if state.get("title_deferred"):
            cur_p = await sess.current_page(fallback_url=recovery_url)
            if await _try_file_rename(cur_p, doc_title, state=state):
                state["title_deferred"] = False
                state["title"] = doc_title
                state["title_warning"] = ""
            else:
                state["title_warning"] = (
                    f"Google Docs title could not be set via Rename or File > Rename; "
                    f"local exports saved as '{doc_title}'."
                )
                ui.print(f"[{YELLOW}]⚠ {state['title_warning']}[/]")

        async def _attempt_menu_download(item_regex: str, ext: str) -> Path:
            page = await sess.current_page(fallback_url=recovery_url)
            if recovery_url.startswith(("http://", "https://")) and extract_doc_id_from_url(recovery_url):
                if extract_doc_id_from_url(page.url) != extract_doc_id_from_url(recovery_url):
                    await sess.goto(recovery_url)
                    page = await sess.current_page(fallback_url=recovery_url)
            await dismiss_overlays(page)

            opt = page.get_by_role("menuitem", name=re.compile(item_regex, re.I)).first
            if await opt.count() == 0:
                opt = page.get_by_text(re.compile(item_regex, re.I)).first

            already_open = False
            try:
                already_open = await opt.count() > 0 and await opt.is_visible()
            except Exception:
                already_open = False

            if not already_open:
                dl_menu = page.get_by_role("menuitem", name=re.compile(r"Download", re.I)).first
                dl_open = False
                try:
                    dl_open = await dl_menu.count() > 0 and await dl_menu.is_visible()
                except Exception:
                    dl_open = False

                if not dl_open:
                    file_btn = page.get_by_role("menuitem", name=re.compile(r"^File$", re.I)).first
                    if await file_btn.count() == 0:
                        file_btn = page.get_by_role("button", name=re.compile(r"^File$", re.I)).first
                    await file_btn.click(timeout=4000)

                await dl_menu.hover(timeout=3000)
                try:
                    if not (await opt.count() > 0 and await opt.is_visible()):
                        await dl_menu.click(timeout=2000)
                except Exception:
                    pass

                opt = page.get_by_role("menuitem", name=re.compile(item_regex, re.I)).first
                if await opt.count() == 0:
                    opt = page.get_by_text(re.compile(item_regex, re.I)).first

            # Listen context-wide across all pages/popups BEFORE clicking export menu item
            download = await sess.expect_download_anywhere(
                lambda: opt.click(timeout=4000),
                timeout_ms=20_000,
            )
            clean_name = sanitize_doc_filename(doc_title, ext)
            out_path = check_path(dl_dir / clean_name, mode="write")
            await save_download_safely(download, out_path)
            # After popup/tab download closes, ensure a live tab stays on the doc editor
            try:
                await sess.current_page(fallback_url=recovery_url)
            except Exception:
                pass
            try:
                save_output_mirror(out_path, category="documents")
            except Exception:
                pass
            return out_path

        async def _export_via_context_request(ext: str) -> Optional[Path]:
            from urllib.parse import urlparse

            doc_id = str(state.get("doc_id") or "") or extract_doc_id_from_url(recovery_url)
            parsed_u = urlparse(recovery_url)
            if not doc_id or "docs.google.com" not in (parsed_u.netloc or "").lower():
                return None
            rec_page = await sess.current_page(fallback_url=recovery_url)
            if recovery_url.startswith(("http://", "https://")) and "docs.google.com" not in (rec_page.url or ""):
                await sess.goto(recovery_url)
            base_origin = f"{parsed_u.scheme or 'https'}://{parsed_u.netloc}"
            export_url = f"{base_origin}/document/d/{doc_id}/export?format={ext}"
            resp = await sess.context.request.get(export_url)
            if not resp.ok:
                return None
            body = await resp.body()
            if ext == "docx" and not body.startswith(b"PK"):
                return None
            if ext == "pdf" and not body.startswith(b"%PDF"):
                return None
            clean_name = sanitize_doc_filename(doc_title, ext)
            out_path = check_path(dl_dir / clean_name, mode="write")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(body)
            try:
                save_output_mirror(out_path, category="documents")
            except Exception:
                pass
            return out_path

        async def _trigger_menu_download(item_regex: str, ext: str) -> Path:
            # On real Google Docs, authenticated context export avoids Chrome 152 download UI crashes on repeat runs
            exported_direct = await _export_via_context_request(ext)
            if exported_direct is not None:
                return exported_direct
            try:
                return await _attempt_menu_download(item_regex, ext)
            except Exception as exc:
                if not is_closed_page_error(exc):
                    raise
                # Automatic single closed-page recovery: restore tab/context to doc_url and redo download only
                rec_page = await sess.current_page(fallback_url=recovery_url)
                if recovery_url.startswith(("http://", "https://")) and extract_doc_id_from_url(recovery_url):
                    if extract_doc_id_from_url(rec_page.url) != extract_doc_id_from_url(recovery_url):
                        await sess.goto(recovery_url)
                        rec_page = await sess.current_page(fallback_url=recovery_url)
                for _ in range(10):
                    if await _find_title_input(rec_page) is not None:
                        break
                    await asyncio.sleep(0.25)
                try:
                    return await _attempt_menu_download(item_regex, ext)
                except Exception as exc2:
                    if is_closed_page_error(exc2):
                        exported = await _export_via_context_request(ext)
                        if exported is not None:
                            return exported
                    raise

        if want_docx:
            existing_docx = Path(str(state["docx_path"])) if state.get("docx_path") else None
            if existing_docx is not None and existing_docx.is_file() and existing_docx.stat().st_size > 0:
                p_docx = existing_docx
            else:
                p_docx = await _trigger_menu_download(r"Microsoft Word|\.docx", "docx")
                state["docx_path"] = str(p_docx)
            downloaded.append(str(p_docx))

        if want_pdf:
            existing_pdf = Path(str(state["pdf_path"])) if state.get("pdf_path") else None
            if existing_pdf is not None and existing_pdf.is_file() and existing_pdf.stat().st_size > 0:
                p_pdf = existing_pdf
            else:
                p_pdf = await _trigger_menu_download(r"PDF Document|\.pdf", "pdf")
                state["pdf_path"] = str(p_pdf)
            downloaded.append(str(p_pdf))

        state["downloaded_files"] = downloaded
        log_audit_event(
            run_id,
            f"docs_download {fmt}",
            RiskLevel.CAUTION.value,
            "executed",
            f"Downloaded {', '.join(downloaded)}",
            url=state.get("doc_url", recovery_url),
        )
        return f"Downloaded: {', '.join(downloaded)}"

    async def _step_verify_docx(_sess: BrowserSession, state: dict[str, Any]) -> str:
        docx_raw = state.get("docx_path")
        if not docx_raw:
            return "Skipped .docx check (PDF-only mode)."
        ok, msg = verify_docx_matches_text(Path(docx_raw), full_text)
        state["verification"] = msg
        if not ok:
            raise NonRetryableStepError(
                f"{msg}. Suggest retrying 'Type document content' or run with --local fallback."
            )
        return msg

    async def _check_wait_editor(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        return (await _find_title_input(page, state=state)) is not None or await _focus_docs_editor(page)

    async def _check_format(_sess: BrowserSession, _state: dict[str, Any], res: Any) -> bool:
        return bool(res)

    async def _check_autosave(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        saving_loc = page.get_by_text("Saving...", exact=False).first
        if await saving_loc.count() > 0 and await saving_loc.is_visible():
            return False
        return bool(page.url) and not page.url.startswith("about:blank")

    async def _check_capture_url(_sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        return bool(str(state.get("doc_url") or "").strip())

    async def _check_download(_sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        files = state.get("downloaded_files") or []
        if not files:
            return False
        return all(Path(f).is_file() and Path(f).stat().st_size > 0 for f in files)

    async def _check_verify_docx(_sess: BrowserSession, state: dict[str, Any], res: Any) -> bool:
        if "mismatch" in str(res or "").lower():
            return False
        docx_raw = state.get("docx_path")
        if docx_raw:
            p = Path(str(docx_raw))
            return p.is_file() and p.stat().st_size > 0
        return True

    if resume_from_download and resume_doc_url:
        steps = [
            Step(
                name="Open existing Google Doc for download",
                action_fn=_step_open,
                check_fn=_check_open,
                max_retries=2,
                allow_fallback=False,
            ),
            Step(
                name="Wait for editor ready",
                action_fn=_step_wait_editor,
                check_fn=_check_wait_editor,
                max_retries=2,
                allow_fallback=False,
            ),
            Step(
                name="Download Word (.docx) & PDF",
                action_fn=_step_download,
                check_fn=_check_download,
                max_retries=2,
                fallback_goal="Open File > Download and download Microsoft Word (.docx) / PDF",
            ),
            Step(
                name="Verify downloaded .docx",
                action_fn=_step_verify_docx,
                check_fn=_check_verify_docx,
                max_retries=0,
            ),
        ]
    else:
        steps = [
            Step(
                name="Open Google Docs",
                action_fn=_step_open,
                check_fn=_check_open,
                max_retries=2,
                fallback_goal=f"Open {target_url} and resolve any prompt safely (do NOT click Share)",
            ),
            Step(
                name="Wait for editor ready",
                action_fn=_step_wait_editor,
                check_fn=_check_wait_editor,
                max_retries=2,
                fallback_goal="Wait until the Google Docs document editor and title box are visible",
            ),
            Step(
                name="Set document title",
                action_fn=_step_set_title,
                check_fn=_check_title,
                max_retries=1,
                fallback_goal=f"Set the document title input ('Rename') to '{doc_title}'",
                risk_hint=docs_risk,
                allow_fallback=False,
                optional=True,
            ),
            Step(
                name="Type document content",
                action_fn=_step_type_content,
                check_fn=_check_type,
                max_retries=2,
                fallback_goal="Focus the document editor textbox and type the approved document content",
            ),
            Step(
                name="Apply minimal formatting",
                action_fn=_step_format,
                check_fn=_check_format,
                max_retries=1,
                fallback_goal="Ensure left alignment and bold formatting on the Subject/Heading line",
                optional=True,
            ),
            Step(
                name="Wait for autosave",
                action_fn=_step_wait_autosave,
                check_fn=_check_autosave,
                max_retries=2,
                fallback_goal="Wait until 'Saved to Drive' appears in the Docs header",
            ),
            Step(
                name="Capture Google Docs URL",
                action_fn=_step_capture_url,
                check_fn=_check_capture_url,
                max_retries=2,
                fallback_goal="Read the active browser URL (do not open Share dialog)",
            ),
            Step(
                name="Download Word (.docx) & PDF",
                action_fn=_step_download,
                check_fn=_check_download,
                max_retries=2,
                fallback_goal="Open File > Download and download Microsoft Word (.docx) / PDF",
            ),
            Step(
                name="Verify downloaded .docx",
                action_fn=_step_verify_docx,
                check_fn=_check_verify_docx,
                max_retries=0,
            ),
        ]

    state: dict[str, Any] = dict(initial_state or {})
    if resume_doc_url and not state.get("doc_url"):
        state["doc_url"] = resume_doc_url
        did = extract_doc_id_from_url(resume_doc_url)
        if did:
            state["doc_id"] = did
    preapproved_kinds = {"create_edit"} if (ctx.get("caution_preapproved") or yes) else None
    all_ok, progress, final_state, step_results = await execute_recipe_steps(
        recipe_name,
        steps,
        {"url": target_url, "doc_title": doc_title, "format": fmt},
        session,
        provider=provider,
        config=cfg,
        ui=ui,
        dashboard=dashboard,
        logger=logger,
        state=state,
        yolo=yolo,
        resume_progress=ctx.get("resume_progress"),
        preapproved_caution_kinds=preapproved_kinds,
        allow_recovery_menu=bool(ctx.get("allow_recovery_menu", True)),
    )

    failed_shot: Optional[str] = None
    success = bool(all_ok and progress.status == "completed")
    if success:
        reset_docs_failures()
    else:
        record_docs_failure()
        shot_page = session.pages[-1] if session.pages else None
        shot_path = _save_debug_screenshot(shot_page, "failed_step") if shot_page is not None else None
        if shot_path:
            try:
                raw_png = await session.screenshot(full_page=False)
                Path(shot_path).write_bytes(raw_png)
                failed_shot = shot_path
            except Exception:
                failed_shot = None

    doc_url = str(final_state.get("doc_url") or "")
    doc_id = str(final_state.get("doc_id") or extract_doc_id_from_url(doc_url))
    if doc_url:
        try:
            record_created_item(
                title=doc_title,
                item_type="google-doc",
                edit_url=doc_url,
                item_id=doc_id,
                run_id=run_id,
            )
        except Exception:
            pass
    dl_files = list(final_state.get("downloaded_files") or [])
    copied = copy and bool(doc_url) and copy_to_clipboard(doc_url)

    if open_folder and dl_dir.exists():
        try:
            open_path(str(dl_dir))
        except Exception:
            pass

    failed_step_msg = next((s.message for s in reversed(step_results) if not s.ok), "")
    summary_lines = [
        f"[bold {CYAN}]Title:[/] {doc_title}",
        f"[bold {CYAN}]Docs URL:[/] {doc_url or '-'}"
        + (" [dim](copied)[/dim]" if copied else ""),
        f"[bold {CYAN}]Downloads:[/] {', '.join(dl_files) if dl_files else str(dl_dir)}",
        f"[bold {CYAN}]Verification:[/] {final_state.get('verification', 'not run')}",
    ]
    if failed_shot:
        summary_lines.append(f"[bold {RED}]Debug Screenshot:[/] {failed_shot}")
    if final_state.get("title_warning"):
        summary_lines.append(f"[bold {YELLOW}]Title Note:[/] {final_state['title_warning']}")
    if not success and should_suggest_local_fallback():
        summary_lines.append(
            f"[{YELLOW}]Suggestion: Google Docs failed repeatedly — re-run with --local to build A4 .docx and PDF locally.[/]"
        )
    ui.print(
        Panel(
            "\n".join(summary_lines),
            title=f"[bold {YELLOW}]⚡ Google Docs Result[/]",
            box=box.ROUNDED,
            border_style=GREEN if success else RED,
        )
    )

    return RecipeResult(
        success=success,
        recipe_name=recipe_name,
        message=(
            f"Created & verified '{doc_title}' in Google Docs."
            if success
            else f"Google Docs step failed: {failed_step_msg}"
        ),
        files=dl_files,
        steps_run=len(step_results),
        outputs={
            "title": doc_title,
            "doc_id": doc_id,
            "doc_url": doc_url,
            "downloaded_files": dl_files,
            "docx_path": final_state.get("docx_path"),
            "pdf_path": final_state.get("pdf_path"),
            "verification": final_state.get("verification"),
            "copied_to_clipboard": copied,
            "failed_screenshot": failed_shot,
            "suggest_local": (not success and should_suggest_local_fallback()),
        },
    )


class GoogleDocLetterRecipe(Recipe):
    """Built-in deterministic Google Docs letter builder with download and .docx verification."""

    name = "google-doc-letter"
    description = "Write a formal letter in Google Docs (or --local .docx/PDF) and verify content"
    keywords = [
        "google doc letter",
        "google docs letter",
        "write a leave letter",
        "write leave letter",
        "write a permission letter",
        "write a resignation letter",
        "permission letter",
        "resignation letter",
        "complaint letter",
        "bonafide letter",
        "bonafide certificate",
        "recommendation letter",
        "write a letter",
        "formal letter",
        "leave letter",
    ]
    inputs = [
        RecipeInput(name="request", type="str", description="Natural-language letter request", required=True),
        RecipeInput(name="url", type="str", description="Google Docs URL", default="https://docs.new", required=False),
        RecipeInput(name="length", type="str", description="short | normal | long", default="normal", required=False),
        RecipeInput(name="tone", type="str", description="formal | respectful | firm", default="formal", required=False),
        RecipeInput(name="language", type="str", description="Letter language", default="English", required=False),
        RecipeInput(name="format", type="str", description="docx | pdf | both", default="both", required=False),
        RecipeInput(name="local", type="bool", description="Build locally as A4 .docx/.pdf without Google Docs", default=False, required=False),
        RecipeInput(name="download_dir", type="str", description="Allowlisted download directory", default="", required=False),
        RecipeInput(name="copy", type="bool", description="Copy Google Docs URL to clipboard", default=False, required=False),
        RecipeInput(name="open_folder", type="bool", description="Open download folder afterwards", default=False, required=False),
        RecipeInput(name="yes", type="bool", description="Skip low-risk confirmation when allowed", default=False, required=False),
    ]

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        if spec and spec.get("local"):
            return ["Build A4 .docx locally", "Convert to PDF", "Verify .docx"]
        return [
            "Open Google Docs",
            "Wait for editor ready",
            "Set document title",
            "Type letter content",
            "Apply minimal formatting",
            "Wait for autosave",
            "Capture Google Docs URL",
            "Download Word (.docx) & PDF",
            "Verify downloaded .docx",
        ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        resolved = super().resolve_inputs(raw_inputs)
        if "_preapproved_spec" in raw_inputs and raw_inputs["_preapproved_spec"] is not None:
            resolved["_preapproved_spec"] = raw_inputs["_preapproved_spec"]
        if "_non_interactive" in raw_inputs:
            resolved["_non_interactive"] = bool(raw_inputs["_non_interactive"])
        return resolved

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        preapproved = inputs.get("_preapproved_spec")
        if isinstance(preapproved, LetterSpec):
            letter_spec = preapproved
        elif isinstance(preapproved, dict):
            letter_spec = LetterSpec(**preapproved)
        else:
            req = str(inputs.get("request") or "").strip()
            gen = await generate_letter_spec(
                req,
                provider=provider,
                length=str(inputs.get("length") or "normal"),  # type: ignore[arg-type]
                tone=str(inputs.get("tone") or "formal"),  # type: ignore[arg-type]
                language=str(inputs.get("language") or "English"),
                ask_missing=not bool(inputs.get("_non_interactive")),
                persist_profile=not bool(inputs.get("_non_interactive")),
            )
            ok, approved_spec = await approve_letter_spec(
                gen.spec,
                provider=provider,
                yes=bool(inputs.get("yes")),
                had_missing_fields=gen.had_missing_fields,
            )
            if not ok:
                raise ValueError("Letter creation cancelled at approval screen.")
            letter_spec = approved_spec

        template = get_letter_template(letter_spec.letter_type)
        explicit_title = str(inputs.get("doc_title") or inputs.get("title") or "").strip()
        event_date = ""
        for dk in ("start_date", "last_working_day", "event_date", "incident_date", "deadline"):
            dv = str(letter_spec.fields.get(dk) or "").strip()
            if dv and not dv.startswith("[MISSING:"):
                event_date = dv
                end_dv = str(letter_spec.fields.get("end_date") or "").strip() if dk == "start_date" else ""
                if end_dv and end_dv != dv and not end_dv.startswith("[MISSING:"):
                    event_date = f"{dv} to {end_dv}"
                break
        doc_title = explicit_title or f"{template.label} - {event_date or letter_spec.date}"
        if os.environ.get("SPARK_LIVE_TEST") == "1" and not doc_title.lower().startswith("spark test"):
            doc_title = f"Spark Test - {doc_title}"
        target_url = force_english_url(str(inputs.get("url") or "https://docs.new"))
        fmt = str(inputs.get("format") or "both").strip().lower()
        if fmt not in ("docx", "pdf", "both"):
            fmt = "both"

        return {
            "url": target_url,
            "doc_title": doc_title,
            "letter_spec": letter_spec.model_dump(),
            "letter_text": render_letter_text(letter_spec),
            "format": fmt,
            "local": bool(inputs.get("local")),
            "download_dir": str(inputs.get("download_dir") or ""),
            "copy": bool(inputs.get("copy")),
            "open_folder": bool(inputs.get("open_folder")),
            "yes": bool(inputs.get("yes")),
            "_caution_preapproved": True,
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
        letter_spec = LetterSpec(**spec["letter_spec"])
        full_text = str(spec["letter_text"])
        doc_title = str(spec["doc_title"])
        fmt = str(spec.get("format") or "both")
        yes = bool(spec.get("yes", False))

        if spec.get("local"):
            from spark_cli.docs.local_builder import build_letter_locally

            out = build_letter_locally(
                letter_spec,
                fmt=fmt,
                download_dir=spec.get("download_dir") or None,
                yes=yes,
                console=ui,
            )
            files_list = list(out.get("files") or [])
            if spec.get("open_folder") and files_list:
                try:
                    open_path(str(Path(files_list[0]).parent))
                except Exception:
                    pass
            ui.print(
                Panel(
                    f"[bold {CYAN}]Title:[/] {doc_title}\n"
                    f"[bold {CYAN}]Local Files:[/] {', '.join(files_list)}"
                    + (f"\n[dim]{out.get('note')}[/dim]" if out.get("note") else ""),
                    title=f"[bold {YELLOW}]⚡ Local Letter Result[/]",
                    box=box.ROUNDED,
                    border_style=GREEN,
                )
            )
            return RecipeResult(
                success=True,
                recipe_name=self.name,
                message=f"Built local letter '{doc_title}' cleanly.",
                files=files_list,
                steps_run=len(files_list),
                outputs=out,
            )

        exec_ctx = dict(context or {})
        if spec.get("_caution_preapproved"):
            exec_ctx.setdefault("caution_preapproved", True)
        return await execute_google_docs_build(
            recipe_name=self.name,
            doc_title=doc_title,
            full_text=full_text,
            bold_target=f"Subject: {letter_spec.subject}",
            target_url=str(spec["url"]),
            fmt=fmt,
            download_dir=spec.get("download_dir") or None,
            yes=yes,
            copy=bool(spec.get("copy")),
            open_folder=bool(spec.get("open_folder")),
            session=session,
            ui=ui,
            provider=provider,
            config=config,
            context=exec_ctx,
        )
