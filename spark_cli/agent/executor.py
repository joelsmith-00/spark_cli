"""Action executor for Spark CLI.

Executes validated ``SparkAction`` objects against ``BrowserSession`` using
``data-spark-id`` element lookups, overlay click fallbacks, custom dropdown
support, post-action stability waits, popup switching, and change detection.
Never raises out of ``execute()`` — always returns an ``ActionResult``.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any, Optional, Sequence

from playwright.async_api import Locator, Page

from spark_cli.agent.actions import (
    ActionResult,
    ActionValidationError,
    AskUserAction,
    ClickAction,
    DownloadAction,
    ExtractAction,
    FinishAction,
    FsCopyAction,
    FsFindAction,
    FsListAction,
    FsMoveAction,
    FsReadAction,
    FsTrashAction,
    GoBackAction,
    GotoAction,
    NewTabAction,
    PressKeyAction,
    ScreenshotAction,
    ScrollAction,
    SelectAction,
    SparkAction,
    SwitchTabAction,
    TypeAction,
    UploadFileAction,
    WaitAction,
    validate_action,
)
from spark_cli.agent.snapshot import Snapshot
from spark_cli.browser import BrowserSession, SparkBrowserError, helpers


async def _locate_by_spark_id(page: Page, element_id: int) -> Locator:
    """Locate an element tagged with data-spark-id across main frame and same-origin iframes."""
    selector = f'[data-spark-id="{element_id}"]'
    main_loc = page.locator(selector).first
    if await main_loc.count() > 0:
        return main_loc

    for frame in page.frames:
        if frame == page.main_frame:
            continue
        try:
            frame_loc = frame.locator(selector).first
            if await frame_loc.count() > 0:
                return frame_loc
        except Exception:
            continue

    raise SparkBrowserError(
        f"Element [{element_id}] was not found in DOM (page may have updated; take a fresh snapshot)."
    )


async def _click_with_overlay_fallback(locator: Locator, element_id: int) -> str:
    """Click an element; if covered by an overlay, try scroll-into-view then JS click fallback."""
    try:
        await locator.wait_for(state="visible", timeout=2500)
        await locator.scroll_into_view_if_needed(timeout=2000)
        await locator.click(timeout=2000)
        return f"Clicked element [{element_id}]."
    except Exception as first_err:
        # Retry once after explicit scroll-into-view
        try:
            await locator.scroll_into_view_if_needed(timeout=1500)
            await locator.click(timeout=1500)
            return f"Clicked element [{element_id}] after scrolling into view."
        except Exception as second_err:
            # Check if element is genuinely disabled before attempting JS fallback
            try:
                is_disabled = await locator.evaluate(
                    "el => Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true')"
                )
                if is_disabled:
                    raise SparkBrowserError(
                        f"Element [{element_id}] is disabled and cannot be clicked."
                    )
            except SparkBrowserError:
                raise
            except Exception:
                pass

            # JS click fallback for overlay-covered elements
            try:
                await locator.evaluate("el => el.click()")
                return f"Clicked element [{element_id}] via JS fallback (overlay bypassed)."
            except Exception as js_err:
                raise SparkBrowserError(
                    f"Element [{element_id}] could not be clicked (covered or detached): {second_err or first_err}; JS fallback failed: {js_err}"
                ) from js_err


async def _click_custom_dropdown_option(page: Page, option_text: str) -> str:
    """Find and click an open custom dropdown option by visible text."""
    target = option_text.strip()
    target_lower = target.lower()

    option_selectors = (
        '[role="option"]',
        '[role="menuitem"]',
        '[role="listbox"] li',
        '.dropdown-menu li',
        '.dropdown-item',
        'ul li',
    )

    # First pass: exact visible match; second pass: case-insensitive substring match
    for exact in (True, False):
        for sel in option_selectors:
            loc = page.locator(sel)
            count = await loc.count()
            for idx in range(min(count, 80)):
                item = loc.nth(idx)
                try:
                    if not await item.is_visible():
                        continue
                    txt = (await item.inner_text()).strip()
                    txt_lower = txt.lower()
                    matched = (
                        txt_lower == target_lower
                        if exact
                        else target_lower in txt_lower
                    )
                    if matched:
                        await item.scroll_into_view_if_needed(timeout=1500)
                        await item.click(timeout=2000)
                        return txt
                except Exception:
                    continue

    raise SparkBrowserError(
        f"Custom dropdown option '{option_text}' not found or not visible."
    )


async def _extract_from_page(page: Page, what: str) -> tuple[str, Any]:
    """Extract tables, titles/headings, links, or visible text from the current page."""
    low = (what or "").lower()
    if "title" in low or "heading" in low:
        info = await page.evaluate(
            """() => {
                const h = document.querySelector('h1, h2');
                const heading = h ? (h.innerText || '').replace(/\\s+/g, ' ').trim() : '';
                return { title: document.title || '', heading };
            }"""
        )
        title = str(info.get("title", "")).strip()
        heading = str(info.get("heading", "")).strip()
        if heading and title and heading != title:
            out = f"Title: {title} | Heading: {heading}"
        else:
            out = f"Heading/Title: {heading or title or '(empty)'}"
        return out, info

    if "link" in low or "href" in low:
        links = await page.evaluate(
            """() => Array.from(document.querySelectorAll('a[href]'))
                .slice(0, 40)
                .map(a => ({
                    text: (a.innerText || a.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim(),
                    href: a.href || a.getAttribute('href') || ''
                }))"""
        )
        if not links:
            return "No links found on page.", []
        lines = [f"{item['text'] or '(no text)'} -> {item['href']}" for item in links[:20]]
        return "\n".join(lines), links

    if "table" in low:
        tables = await page.evaluate(
            """() => {
                const results = [];
                for (const tbl of document.querySelectorAll('table')) {
                    const rows = [];
                    for (const tr of tbl.querySelectorAll('tr')) {
                        const cells = Array.from(tr.querySelectorAll('th,td'))
                            .map(c => (c.innerText || '').replace(/\\s+/g, ' ').trim());
                        if (cells.length) rows.push(cells);
                    }
                    if (rows.length) results.push(rows);
                }
                return results;
            }"""
        )
        if not tables:
            return "No tables found on page.", []
        summary_lines = []
        for row in tables[0][:20]:
            summary_lines.append(" | ".join(row))
        return "\n".join(summary_lines), tables

    raw_text = await page.evaluate(
        "() => document.body ? (document.body.innerText || '').replace(/\\s+/g, ' ').trim() : ''"
    )
    trimmed = raw_text[:3000] + ("..." if len(raw_text) > 3000 else "")
    return trimmed, trimmed


async def _compute_page_state_hash(page: Page) -> str:
    """Compute a quick deterministic hash of URL, title, and key DOM values/text."""
    try:
        payload = await page.evaluate(
            """() => {
                const body = document.body ? (document.body.innerText || '') : '';
                const vals = Array.from(document.querySelectorAll('input,textarea,select'))
                    .slice(0, 60)
                    .map(el => `${el.type}:${el.value}:${el.checked}`)
                    .join('|');
                return `${document.title}\\n${body.slice(0, 4000)}\\n${vals}`;
            }"""
        )
    except Exception:
        payload = ""
    h = hashlib.sha256()
    h.update((page.url or "").encode("utf-8", errors="replace"))
    h.update(str(payload).encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


async def execute(
    action: SparkAction,
    session: BrowserSession,
    snapshot: Snapshot,
    allowed_upload_dirs: Optional[Sequence[Path]] = None,
) -> ActionResult:
    """Execute a validated SparkAction on the active BrowserSession.

    Never raises exceptions — returns ``ActionResult(ok=False, ...)`` with a
    clear error message on failure.
    """
    current_url: Optional[str] = None
    try:
        current_url = session.page.url
    except Exception:
        pass

    try:
        validate_action(action, snapshot, allowed_upload_dirs=allowed_upload_dirs)
    except ActionValidationError as exc:
        return ActionResult(
            ok=False,
            message=str(exc),
            new_url=current_url,
            changed=False,
        )
    except Exception as exc:
        return ActionResult(
            ok=False,
            message=f"Validation error: {exc}",
            new_url=current_url,
            changed=False,
        )

    try:
        page = session.page
        before_url = page.url
        before_title = await page.title()
        before_hash = await _compute_page_state_hash(page)
        before_pages = set(session.pages)

        msg = ""
        data: Any = None
        should_wait_stable = True

        if isinstance(action, GotoAction):
            final_url = await session.goto(action.url)
            msg = f"Navigated to {final_url}."

        elif isinstance(action, ClickAction):
            locator = await _locate_by_spark_id(page, action.id)
            clk_el = snapshot.get_element(action.id)
            looks_like_dl = bool(
                clk_el is not None
                and clk_el.tag == "a"
                and clk_el.href
                and (
                    "/download" in clk_el.href.lower()
                    or "download" in (clk_el.label or "").lower()
                )
            )
            if looks_like_dl:
                try:
                    saved_path = await helpers.download(
                        session, locator, dest_dir=session.downloads_dir, timeout=5000
                    )
                    data = str(saved_path)
                    msg = f"Clicked [{action.id}] and downloaded {saved_path}."
                except Exception:
                    msg = await _click_with_overlay_fallback(locator, action.id)
            else:
                msg = await _click_with_overlay_fallback(locator, action.id)

        elif isinstance(action, TypeAction):
            locator = await _locate_by_spark_id(page, action.id)
            is_ce = await locator.evaluate("el => Boolean(el.isContentEditable)")
            if is_ce:
                await locator.scroll_into_view_if_needed(timeout=3000)
                await locator.click(timeout=3000)
                if action.clear:
                    await page.keyboard.press("Control+a")
                    await page.keyboard.press("Backspace")
                await page.keyboard.type(action.text)
            else:
                await helpers.type_text(
                    page,
                    locator,
                    action.text,
                    clear=action.clear,
                    timeout=5000,
                    retries=2,
                )
            if action.submit:
                await locator.press("Enter", timeout=3000)
            msg = f'Typed text into element [{action.id}]' + (" and submitted." if action.submit else ".")

        elif isinstance(action, SelectAction):
            locator = await _locate_by_spark_id(page, action.id)
            tag = await locator.evaluate("el => el.tagName.toLowerCase()")
            if tag == "select":
                await helpers.select_option(
                    page, locator, action.option, timeout=5000, retries=2
                )
                msg = f'Selected "{action.option}" on element [{action.id}].'
            else:
                await _click_with_overlay_fallback(locator, action.id)
                await asyncio.sleep(0.25)
                picked = await _click_custom_dropdown_option(page, action.option)
                msg = f'Selected custom option "{picked}" from element [{action.id}].'

        elif isinstance(action, PressKeyAction):
            await session.press_key(action.key)
            msg = f"Pressed key '{action.key}'."

        elif isinstance(action, ScrollAction):
            await session.scroll(direction=action.direction, amount=action.amount)
            msg = f"Scrolled {action.direction}."

        elif isinstance(action, WaitAction):
            should_wait_stable = False
            await asyncio.sleep(action.seconds)
            msg = f"Waited {action.seconds:.1f}s."

        elif isinstance(action, GoBackAction):
            await page.go_back(wait_until="domcontentloaded", timeout=15000)
            msg = f"Navigated back to {page.url}."

        elif isinstance(action, NewTabAction):
            new_page = await session.new_tab(action.url)
            msg = f"Opened new tab ({new_page.url})."

        elif isinstance(action, SwitchTabAction):
            switched = await session.switch_tab(action.index)
            msg = f"Switched to tab {action.index} ({switched.url})."

        elif isinstance(action, ExtractAction):
            should_wait_stable = False
            extracted_str, raw_data = await _extract_from_page(page, action.what)
            data = raw_data
            msg = extracted_str

        elif isinstance(action, DownloadAction):
            locator = await _locate_by_spark_id(page, action.id)
            saved_path = await helpers.download(
                session, locator, dest_dir=session.downloads_dir
            )
            data = str(saved_path)
            msg = f"Downloaded file to {saved_path}."

        elif isinstance(action, UploadFileAction):
            locator = await _locate_by_spark_id(page, action.id)
            uploaded_path = await helpers.upload_file(
                session, locator, action.path, allowed_roots=allowed_upload_dirs
            )
            data = str(uploaded_path)
            msg = f"Uploaded file '{uploaded_path.name}' to element [{action.id}]."

        elif isinstance(action, ScreenshotAction):
            should_wait_stable = False
            png_bytes = await session.screenshot()
            data = png_bytes
            msg = f"Captured screenshot ({len(png_bytes)} bytes)."

        elif isinstance(action, AskUserAction):
            should_wait_stable = False
            data = action.question
            msg = f"User input requested: {action.question}"

        elif isinstance(action, FsListAction):
            should_wait_stable = False
            from spark_cli.files import tools as file_tools

            entries = await file_tools.list_dir(action.path)
            data = [e.model_dump() for e in entries]
            names = ", ".join(e.name + ("/" if e.is_dir else "") for e in entries[:25])
            msg = f"Listed {len(entries)} entries in '{action.path}': {names or '(empty)'}"

        elif isinstance(action, FsFindAction):
            should_wait_stable = False
            from spark_cli.files import tools as file_tools

            matches = await file_tools.find(
                action.path,
                glob=action.glob,
                ext=action.ext,
                min_size=action.min_size,
            )
            data = [m.model_dump() for m in matches]
            paths = ", ".join(m.path for m in matches[:20])
            msg = f"Found {len(matches)} matching files in '{action.path}': {paths or '(none)'}"

        elif isinstance(action, FsReadAction):
            should_wait_stable = False
            from spark_cli.files import tools as file_tools

            text = await file_tools.read_text(action.path, max_bytes=action.max_bytes)
            data = text
            msg = text

        elif isinstance(action, FsCopyAction):
            should_wait_stable = False
            from spark_cli.files import tools as file_tools

            dest = await file_tools.copy(
                action.src,
                action.dst,
                overwrite=True if action.overwrite else False,
            )
            data = str(dest)
            msg = f"Copied '{action.src}' to '{dest}'."

        elif isinstance(action, FsMoveAction):
            should_wait_stable = False
            from spark_cli.files import tools as file_tools

            dest = await file_tools.move(
                action.src,
                action.dst,
                overwrite=True if action.overwrite else False,
            )
            data = str(dest)
            msg = f"Moved '{action.src}' to '{dest}'."

        elif isinstance(action, FsTrashAction):
            should_wait_stable = False
            from spark_cli.files import tools as file_tools

            trashed = await file_tools.trash(action.path)
            data = trashed.model_dump()
            msg = f"Moved '{action.path}' to Trash (id={trashed.id})."

        elif isinstance(action, FinishAction):
            return ActionResult(
                ok=action.success,
                message=action.result,
                new_url=page.url,
                changed=False,
                data=action.result,
            )

        # Post-action: detect new tabs/popups and wait for stability
        new_pages = [p for p in session.pages if p not in before_pages and not p.is_closed()]
        if new_pages:
            newest = new_pages[-1]
            await session.switch_tab(newest)
            try:
                await newest.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:
                pass

        active_page = session.page
        if should_wait_stable:
            try:
                await helpers.wait_for_stable(active_page, quiet_ms=300, max_wait_ms=2500)
            except Exception:
                pass

        after_url = active_page.url
        try:
            after_title = await active_page.title()
        except Exception:
            after_title = ""
        after_hash = await _compute_page_state_hash(active_page)

        changed = bool(
            new_pages
            or after_url != before_url
            or after_title != before_title
            or after_hash != before_hash
        )

        return ActionResult(
            ok=True,
            message=msg,
            new_url=after_url,
            changed=changed,
            data=data,
        )

    except Exception as exc:
        safe_url = current_url
        try:
            safe_url = session.page.url
        except Exception:
            pass
        return ActionResult(
            ok=False,
            message=f"Action '{action.action}' failed: {exc}",
            new_url=safe_url,
            changed=False,
        )
