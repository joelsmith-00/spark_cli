"""Deterministic Google Forms browser builder using semantic ARIA/text locators."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

from playwright.async_api import Locator, Page
from rich import box
from rich.console import Console
from rich.panel import Panel

from spark_cli.agent.actions import ClickAction
from spark_cli.agent.snapshot import Snapshot, SnapshotElement, take_snapshot
from spark_cli.browser.errors import SparkBrowserError
from spark_cli.browser.handoff import detect_blocker, wait_for_human
from spark_cli.browser.session import BrowserSession
from spark_cli.cleanup import record_created_item
from spark_cli.config import (
    SparkConfig,
    get_outputs_dir,
    get_screenshots_dir,
    get_spark_home,
    load_config,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.forms.spec import CHOICE_QUESTION_TYPES, FormSpec, Question
from spark_cli.recipes.locators import force_english_url
from spark_cli.recipes.steps import NonRetryableStepError, Step, execute_recipe_steps
from spark_cli.safety import Risk, RiskLevel, classify
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

DEFAULT_FORMS_HOME_URL = "https://docs.google.com/forms/u/0/?hl=en"

GOOGLE_TYPE_LABELS: dict[str, str] = {
    "short_answer": "Short answer",
    "paragraph": "Paragraph",
    "multiple_choice": "Multiple choice",
    "checkboxes": "Checkboxes",
    "dropdown": "Dropdown",
    "linear_scale": "Linear scale",
    "date": "Date",
    "time": "Time",
}


def copy_to_clipboard(text: str) -> bool:
    """Copy ``text`` to system clipboard using xclip, xsel, wl-copy, or pyperclip."""
    if not text:
        return False
    for cmd in (
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
    ):
        if shutil.which(cmd[0]):
            try:
                proc = subprocess.run(cmd, input=text.encode("utf-8"), check=False, timeout=3)
                if proc.returncode == 0:
                    return True
            except Exception:
                continue
    try:
        import pyperclip  # type: ignore[import-not-found]

        pyperclip.copy(text)
        return True
    except Exception:
        return False


def paste_from_clipboard() -> str:
    """Read text from system clipboard checking X11 (xclip/xsel), Wayland (wl-paste), and pyperclip."""
    import os

    if os.environ.get("DISPLAY"):
        cmds = (
            ["xclip", "-o", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--output"],
            ["wl-paste", "-n"],
        )
    else:
        cmds = (
            ["wl-paste", "-n"],
            ["xclip", "-o", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--output"],
        )
    for cmd in cmds:
        if shutil.which(cmd[0]):
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, check=False, timeout=3
                )
                if proc.returncode == 0 and (proc.stdout or "").strip():
                    return proc.stdout.strip()
            except Exception:
                continue
    try:
        import pyperclip  # type: ignore[import-not-found]

        return str(pyperclip.paste() or "").strip()
    except Exception:
        return ""


def assert_action_not_sharing(label: str, url: str = "") -> None:
    """Enforce recipe rule: NEVER change sharing permissions, add collaborators, or send invites."""
    snap = Snapshot(
        url=url,
        elements=[SnapshotElement(id=1, tag="button", role="button", label=label)],
    )
    risk = classify(ClickAction(action="click", id=1), snap, task="google form", url=url, in_recipe=True)
    if risk.level == RiskLevel.BLOCKED:
        raise SparkBrowserError(f"Blocked by recipe safety policy: {risk.reason}")


async def _capture_failure_screenshot(
    page: Page,
    step_name: str,
    locator_desc: str,
    state: dict[str, Any],
    run_dir: Optional[Path] = None,
) -> Optional[str]:
    """Save failure screenshot + snapshot JSON to run_dir and ~/.spark/debug/7g/."""
    state["failed_step"] = step_name
    state["failed_locator"] = locator_desc
    safe_slug = re.sub(r"[^a-z0-9]+", "_", step_name.lower()).strip("_")[:40] or "step"
    try:
        debug_dir = get_spark_home() / "debug" / "7g"
        debug_dir.mkdir(parents=True, exist_ok=True)
        dbg_shot = debug_dir / f"{safe_slug}.png"
        await page.screenshot(path=str(dbg_shot))
        try:
            snap = await take_snapshot(page, include_screenshot=False)
            dbg_json = debug_dir / f"{safe_slug}.json"
            dbg_json.write_text(
                json.dumps(
                    {
                        "step": step_name,
                        "locator": locator_desc,
                        "url": page.url,
                        "title": snap.title,
                        "prompt": snap.to_prompt(),
                        "elements": [el.model_dump() for el in snap.elements],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
    except Exception:
        pass

    try:
        base_dir = run_dir or get_screenshots_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        shot_path = base_dir / f"failure_{safe_slug}_{int(time.time())}.png"
        await page.screenshot(path=str(shot_path))
        state["failed_screenshot"] = str(shot_path)
        return str(shot_path)
    except Exception:
        return None


async def _is_signed_out_forms(page: Page) -> bool:
    """Detect whether Google Forms redirected to sign-in or shows signed-out prompt."""
    blocker = await detect_blocker(page)
    if blocker == "login":
        return True
    try:
        cur = (page.url or "").lower()
        if "accounts.google.com" in cur or "/signin" in cur or "servicelogin" in cur:
            return True
        sign_in_btn = page.get_by_role("link", name=re.compile(r"^Sign in$", re.I)).first
        if await sign_in_btn.count() > 0 and await sign_in_btn.is_visible():
            return True
    except Exception:
        pass
    return False


_OVERLAY_CLOSE_NAME_RE = re.compile(
    r"^\s*(Close|Dismiss|Got it|No thanks|Not now|Skip|Maybe later|Cancel|Accept all|Reject all|Done|✕|×|X)\s*$",
    re.I,
)
_OVERLAY_CONTAINER_SELECTORS = (
    '[role="dialog"]',
    '[role="alertdialog"]',
    '[role="tooltip"]',
    '[role="complementary"]',
    'aside',
    '[aria-modal="true"]',
    '[aria-label*="Gemini" i]',
    '[aria-label*="Help me create" i]',
    '[aria-label*="Help me write" i]',
    '[aria-label*="Getting started" i]',
    '[aria-label*="Get started" i]',
    '[aria-label*="Try the new" i]',
    '[aria-label*="Template gallery" i]',
)


def extract_form_id_from_url(url: str) -> str:
    """Extract canonical Google Form id from an edit/responder or mock URL."""
    raw = (url or "").strip()
    if not raw:
        return ""
    m = re.search(r"/forms/d/([^/?#]+)", raw)
    if m:
        fid = m.group(1).strip()
        if fid and fid.lower() != "e":
            return fid
    m_mock = re.search(r"[?&](?:id|form_id)=([^&#]+)", raw)
    if m_mock:
        return m_mock.group(1).strip()
    return ""


async def _is_element_uncovered(loc: Locator) -> bool:
    """Return True if the center of ``loc`` hits ``loc`` itself via ``document.elementFromPoint``."""
    try:
        if await loc.count() == 0 or not await loc.first.is_visible():
            return False
        return bool(
            await loc.first.evaluate(
                """el => {
                    if (!el) return false;
                    const r = el.getBoundingClientRect();
                    if (!r || r.width <= 0 || r.height <= 0) return false;
                    const cx = Math.max(0, Math.min(window.innerWidth - 1, r.left + r.width / 2));
                    const cy = Math.max(0, Math.min(window.innerHeight - 1, r.top + r.height / 2));
                    const top = document.elementFromPoint(cx, cy);
                    if (!top) return false;
                    return top === el || el.contains(top) || top.contains(el);
                }"""
            )
        )
    except Exception:
        return False


async def _click_close_inside(container: Locator) -> bool:
    """Click the first visible dismiss/close button inside ``container`` by ARIA role/name."""
    try:
        close_btn = container.get_by_role("button", name=_OVERLAY_CLOSE_NAME_RE).first
        if await close_btn.count() > 0 and await close_btn.is_visible():
            await close_btn.click()
            return True
    except Exception:
        pass
    try:
        aria_close = container.locator(
            'button[aria-label*="Close" i], button[aria-label*="Dismiss" i], '
            '[role="button"][aria-label*="Close" i], [role="button"][aria-label*="Dismiss" i], '
            '[role="button"][aria-label*="Got it" i], [role="button"][aria-label*="No thanks" i]'
        ).first
        if await aria_close.count() > 0 and await aria_close.is_visible():
            await aria_close.click()
            return True
    except Exception:
        pass
    return False


async def dismiss_overlays(
    page: Page,
    *,
    target_locator: Optional[Locator] = None,
    max_passes: int = 3,
) -> int:
    """Close blocking dialogs, side panels, tooltips, and banners by ARIA role/name (up to 3 passes).

    Also checks ``document.elementFromPoint`` on the target editor field (defaulting to
    ``Form title`` if present) and closes any container covering its center.
    """
    closed_count = 0
    try:
        for _ in range(max(1, max_passes)):
            dismissed_pass = False

            # 1. Close visible dialogs, alertdialogs, tooltips, side panels, and Gemini panels
            for sel in _OVERLAY_CONTAINER_SELECTORS:
                containers = page.locator(sel)
                try:
                    cnt = min(await containers.count(), 6)
                except Exception:
                    cnt = 0
                for i in range(cnt):
                    cont = containers.nth(i)
                    try:
                        if not await cont.is_visible():
                            continue
                    except Exception:
                        continue
                    if await _click_close_inside(cont):
                        closed_count += 1
                        dismissed_pass = True
                        await asyncio.sleep(0.25)

            # 2. Global dismiss buttons (for floating popovers/Gemini panels outside role=dialog)
            gemini_or_callout = page.locator(
                '[role="combobox"][aria-label*="Enter a prompt here" i], '
                '[aria-label*="Help me create" i], '
                '[aria-label*="Help me write" i], '
                '[aria-label*="Get started" i], '
                'button:has-text("Got it"), button:has-text("No thanks"), '
                '[role="button"]:has-text("Got it"), [role="button"]:has-text("No thanks")'
            ).first
            try:
                has_floating = await gemini_or_callout.count() > 0 and await gemini_or_callout.is_visible()
            except Exception:
                has_floating = False
            if has_floating:
                for pat in (
                    re.compile(r"^\s*(Got it|No thanks|Not now|Skip|Dismiss|Close)\s*$", re.I),
                ):
                    gbtn = page.get_by_role("button", name=pat).first
                    try:
                        if await gbtn.count() > 0 and await gbtn.is_visible():
                            await gbtn.click()
                            closed_count += 1
                            dismissed_pass = True
                            await asyncio.sleep(0.25)
                            break
                    except Exception:
                        pass

            # 3. Verify title field (or explicit target_locator) is clickable and not covered
            probe = target_locator
            if probe is None:
                cand_title = page.get_by_role("textbox", name=re.compile(r"Form title", re.I)).first
                try:
                    if await cand_title.count() > 0 and await cand_title.is_visible():
                        probe = cand_title
                except Exception:
                    probe = None

            if probe is not None:
                uncovered = await _is_element_uncovered(probe)
                if uncovered:
                    if not dismissed_pass:
                        break
                    continue

                # Find the covering element via elementFromPoint and dismiss its overlay container
                try:
                    did_mark = await probe.evaluate(
                        """el => {
                            document.querySelectorAll('[data-spark-covering]').forEach(n => n.removeAttribute('data-spark-covering'));
                            const r = el.getBoundingClientRect();
                            if (!r || r.width <= 0 || r.height <= 0) return false;
                            const cx = Math.max(0, Math.min(window.innerWidth - 1, r.left + r.width / 2));
                            const cy = Math.max(0, Math.min(window.innerHeight - 1, r.top + r.height / 2));
                            const top = document.elementFromPoint(cx, cy);
                            if (!top || top === el || el.contains(top) || top.contains(el)) return false;
                            const ov = top.closest('[role="dialog"],[role="alertdialog"],[role="complementary"],[role="tooltip"],aside,[aria-modal="true"]') || top.parentElement || top;
                            ov.setAttribute('data-spark-covering', '1');
                            return true;
                        }"""
                    )
                except Exception:
                    did_mark = False

                if did_mark:
                    covering = page.locator('[data-spark-covering="1"]').first
                    if await _click_close_inside(covering):
                        closed_count += 1
                        dismissed_pass = True
                        await asyncio.sleep(0.25)
                    else:
                        await page.keyboard.press("Escape")
                        closed_count += 1
                        dismissed_pass = True
                        await asyncio.sleep(0.25)

            if not dismissed_pass:
                break
    except Exception:
        pass
    return closed_count


async def _dismiss_onboarding_dialogs(page: Page) -> None:
    """Backwards-compatible alias delegating to ``dismiss_overlays``."""
    await dismiss_overlays(page)


async def _find_first_visible(
    root: Any,
    candidates: list[tuple[str, Callable[[], Locator]]],
    timeout_ms: int = 3000,
) -> tuple[Locator, str]:
    """Return the first visible Locator across candidates (scanning multiple matches if first is hidden)."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while True:
        for desc, factory in candidates:
            try:
                loc = factory()
                cnt = min(await loc.count(), 5)
                for idx in range(cnt):
                    cand = loc.nth(idx)
                    if await cand.is_visible():
                        return cand, desc
            except Exception:
                continue
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.15)
    tried = " | ".join(d for d, _ in candidates)
    raise SparkBrowserError(f"Locator not visible after {timeout_ms}ms: [{tried}]")


async def _read_textbox_val(loc: Locator) -> str:
    """Read current text from an input/textarea or contenteditable textbox."""
    try:
        has_val = await loc.evaluate("el => 'value' in el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')")
        if has_val:
            return (await loc.input_value() or "").strip()
        return (await loc.inner_text() or "").strip()
    except Exception:
        return ""


async def _get_question_cards(page: Page) -> Locator:
    """Return Locator matching question cards in both mock and real Google Forms."""
    mock_cards = page.locator("[data-question-card]")
    if await mock_cards.count() > 0:
        return mock_cards
    # Tag real Google Forms question cards semantically by resolving aria-label OR aria-labelledby
    # for each Question textbox and climbing up to its full card container (before >1 questions or Form title).
    await page.evaluate(
        """() => {
            document.querySelectorAll('[data-spark-qcard]').forEach(el => el.removeAttribute('data-spark-qcard'));
            const getAccName = (el) => {
                const al = (el.getAttribute('aria-label') || '').trim();
                if (al) return al;
                const lb = el.getAttribute('aria-labelledby');
                if (lb) {
                    return lb.split(/\\s+/).map(id => {
                        const ref = document.getElementById(id);
                        return ref ? (ref.innerText || ref.textContent || '') : '';
                    }).join(' ').trim();
                }
                return '';
            };
            const isQuestionBox = (el) => {
                return getAccName(el).toLowerCase() === 'question';
            };
            const isFormTitleBox = (el) => {
                return getAccName(el).toLowerCase() === 'form title';
            };
            const allTextboxes = Array.from(document.querySelectorAll('[role="textbox"], textarea, input'));
            const qBoxes = allTextboxes.filter(el => isQuestionBox(el) && el.getClientRects().length > 0);
            const assigned = new Set();
            let cardIdx = 0;
            for (const qb of qBoxes) {
                let cur = qb.parentElement;
                let chosen = qb.parentElement;
                while (cur && cur !== document.body) {
                    const innerTbs = Array.from(cur.querySelectorAll('[role="textbox"], textarea, input'));
                    const qInside = innerTbs.filter(el => isQuestionBox(el) && el.getClientRects().length > 0).length;
                    const hasFormTitle = innerTbs.some(el => isFormTitleBox(el));
                    if (qInside > 1 || hasFormTitle) break;
                    chosen = cur;
                    if (cur.querySelector('[aria-label="Delete question" i], [aria-label="Duplicate question" i], [aria-label="Required" i]')) {
                        chosen = cur;
                        break;
                    }
                    cur = cur.parentElement;
                }
                if (chosen && !assigned.has(chosen)) {
                    assigned.add(chosen);
                    cardIdx += 1;
                    chosen.setAttribute('data-spark-qcard', String(cardIdx));
                }
            }
        }"""
    )
    return page.locator("[data-spark-qcard]")


async def _fill_textbox(loc: Locator, value: str) -> None:
    """Fill inputs, textareas, or contenteditable Google Forms textboxes firing real key events."""
    await loc.scroll_into_view_if_needed()
    await loc.click()
    try:
        is_google = "docs.google.com" in (loc.page.url or "")
    except Exception:
        is_google = False

    if is_google:
        await loc.press("Control+a")
        await loc.press("Backspace")
        if value:
            await loc.type(value, delay=5)
        return

    try:
        await loc.fill(value)
    except Exception:
        await loc.press("Control+a")
        await loc.press("Backspace")
        if value:
            await loc.type(value, delay=10)


async def _set_question_type(page: Page, card: Locator, q: Question, state: dict[str, Any]) -> None:
    """Select the target question type in the card's dropdown using ARIA role + option text."""
    target_label = GOOGLE_TYPE_LABELS[q.type]
    type_btn, _ = await _find_first_visible(
        card,
        [
            ('role=combobox name~"Question type"', lambda: card.get_by_role("combobox", name=re.compile(r"Question type", re.I))),
            ('role=listbox name~"Question type"', lambda: card.get_by_role("listbox", name=re.compile(r"Question type", re.I))),
            ('[aria-label*="Question type" i] selected option', lambda: card.locator('[aria-label*="Question type" i] [role="option"][aria-selected="true"]')),
            ('[aria-label*="Question type" i]', lambda: card.locator('[aria-label*="Question type" i]')),
            ('card role=listbox', lambda: card.get_by_role("listbox")),
            ('card selected option', lambda: card.locator('[role="option"][aria-selected="true"]')),
        ],
        timeout_ms=4000,
    )
    selected_inside = type_btn.locator('[role="option"][aria-selected="true"]').first
    if await selected_inside.count() > 0:
        raw_lbl = await selected_inside.inner_text() or ""
    else:
        raw_lbl = await type_btn.inner_text() or ""
    current_label = re.sub(r"\s+", " ", raw_lbl.replace("\xa0", " ")).strip()
    if current_label.lower() == target_label.lower():
        return

    await type_btn.click()
    await asyncio.sleep(0.2)
    opt_pat = re.compile(rf"^\s*{re.escape(target_label)}\s*$", re.I)
    opt_loc, _ = await _find_first_visible(
        page,
        [
            (f'card role=option name="{target_label}"', lambda: card.get_by_role("option", name=opt_pat)),
            (f'page role=option name="{target_label}"', lambda: page.get_by_role("option", name=opt_pat)),
            (f'menuitem/text="{target_label}"', lambda: page.locator('[role="option"], [role="menuitem"]').filter(has_text=opt_pat)),
        ],
        timeout_ms=4000,
    )
    await opt_loc.click()
    await asyncio.sleep(0.35)


async def _fill_choice_options(card: Locator, options: list[str]) -> None:
    """Populate 2-8 choice options inside a question card."""
    opt_selector = (
        '.options-list input[type="text"], '
        'input[aria-label="option value" i], '
        '[role="textbox"][aria-label="option value" i], '
        'input[aria-label^="Option " i]'
    )
    for idx, opt_text in enumerate(options):
        existing = card.locator(opt_selector)
        count = await existing.count()
        if idx < count:
            target_inp = existing.nth(idx)
        else:
            add_btn = None
            try:
                add_btn, _ = await _find_first_visible(
                    card,
                    [
                        ('input[aria-label="Add option"]', lambda: card.locator('input[aria-label="Add option" i], input[placeholder*="Add option" i]')),
                        ('role=textbox exact "Add option"', lambda: card.get_by_role("textbox", name=re.compile(r"^\s*Add option\s*$", re.I))),
                        ('role=button exact "Add option"', lambda: card.get_by_role("button", name=re.compile(r"^\s*Add option\s*$", re.I))),
                    ],
                    timeout_ms=1500,
                )
            except SparkBrowserError:
                add_btn, _ = await _find_first_visible(
                    card,
                    [
                        ('text exact "Add option"', lambda: card.locator(':not([aria-hidden="true"])').get_by_text(re.compile(r"^\s*Add option\s*$", re.I))),
                    ],
                    timeout_ms=2000,
                )
            await add_btn.click()
            await asyncio.sleep(0.2)
            existing = card.locator(opt_selector)
            new_count = await existing.count()
            if new_count <= idx:
                raise SparkBrowserError(
                    f"Clicking 'Add option' did not create option input #{idx + 1}."
                )
            target_inp = existing.nth(new_count - 1)
        await _fill_textbox(target_inp, opt_text)
        try:
            await target_inp.press("Tab")
        except Exception:
            pass
        await asyncio.sleep(0.12)

    # Blur and re-verify all option slots after DOM/Closure settles (Google Forms can asynchronously revert 'Option 2'/'Option 3')
    await asyncio.sleep(0.3)
    for _pass in range(2):
        fixed_any = False
        existing = card.locator(opt_selector)
        cnt = await existing.count()
        for idx, opt_text in enumerate(options):
            if idx >= cnt:
                break
            target_inp = existing.nth(idx)
            if await _read_textbox_val(target_inp) != opt_text.strip():
                await target_inp.scroll_into_view_if_needed()
                await target_inp.click()
                await target_inp.press("Control+a")
                await target_inp.press("Backspace")
                await target_inp.type(opt_text, delay=10)
                await target_inp.press("Tab")
                await asyncio.sleep(0.15)
                fixed_any = True
        if not fixed_any:
            break
        await asyncio.sleep(0.25)


async def _set_required_toggle(card: Locator, desired: bool) -> None:
    """Toggle the Required checkbox/switch to match ``desired``."""
    try:
        req_loc, _ = await _find_first_visible(
            card,
            [
                ('role=checkbox name="Required"', lambda: card.get_by_role("checkbox", name=re.compile(r"^\s*Required\s*$", re.I))),
                ('role=switch name="Required"', lambda: card.get_by_role("switch", name=re.compile(r"Required", re.I))),
                ('[aria-label="Required" i]', lambda: card.locator('[aria-label="Required" i]')),
            ],
            timeout_ms=2500,
        )
    except SparkBrowserError:
        return
    aria_checked = (await req_loc.get_attribute("aria-checked") or "").lower()
    is_checked = aria_checked == "true"
    if not aria_checked:
        try:
            is_checked = await req_loc.is_checked()
        except Exception:
            is_checked = False
    if is_checked != desired:
        await req_loc.click()


async def _is_switch_checked(loc: Locator) -> bool:
    """Inspect aria-checked or DOM checked state cleanly."""
    aria = (await loc.get_attribute("aria-checked") or "").lower()
    if aria in ("true", "false"):
        return aria == "true"
    try:
        return bool(await loc.is_checked())
    except Exception:
        return False


async def _configure_settings_and_email(sess: BrowserSession, spec: FormSpec) -> None:
    """Open Settings tab to toggle quiz mode & email collection, then return to Questions."""
    page = sess.page
    settings_tab, _ = await _find_first_visible(
        page,
        [
            ('role=tab name="Settings"', lambda: page.get_by_role("tab", name=re.compile(r"^\s*Settings\s*$", re.I))),
            ('text="Settings"', lambda: page.get_by_text(re.compile(r"^\s*Settings\s*$", re.I))),
        ],
        timeout_ms=4000,
    )
    await settings_tab.click()
    await asyncio.sleep(0.15)

    if spec.quiz_mode:
        quiz_sw, _ = await _find_first_visible(
            page,
            [
                ('role=checkbox name~"Make this a quiz"', lambda: page.get_by_role("checkbox", name=re.compile(r"Make this a quiz", re.I))),
                ('role=switch name~"Make this a quiz"', lambda: page.get_by_role("switch", name=re.compile(r"Make this a quiz", re.I))),
                ('[aria-label*="Make this a quiz" i]', lambda: page.locator('[aria-label*="Make this a quiz" i]')),
            ],
            timeout_ms=4000,
        )
        if not await _is_switch_checked(quiz_sw):
            await quiz_sw.click()
            await asyncio.sleep(0.25)

    if spec.collect_email:
        # Expand Settings -> Responses section if collapsed ("View responses settings" on real Google Forms)
        for expand_fn in (
            lambda: page.get_by_role("button", name=re.compile(r"View responses settings", re.I)),
            lambda: page.locator('#tab-settings button:has-text("Responses"), [aria-label*="Responses" i][aria-expanded="false"]'),
        ):
            try:
                eb = expand_fn().first
                if await eb.count() > 0 and await eb.is_visible():
                    exp = (await eb.get_attribute("aria-expanded") or "").lower()
                    if exp in ("false", ""):
                        await eb.click()
                        await asyncio.sleep(0.3)
                        break
            except Exception:
                continue

        email_ctrl, _ = await _find_first_visible(
            page,
            [
                ('role=listbox name~"collect responder emails"', lambda: page.get_by_role("listbox", name=re.compile(r"collect responder emails|collect email", re.I))),
                ('role=option "Do not collect"', lambda: page.get_by_role("option", name=re.compile(r"^\s*Do not collect\s*$", re.I))),
                ('[aria-label*="Collect email addresses" i]', lambda: page.locator('[aria-label*="Collect email addresses" i]')),
                ('role=combobox name~"Collect email"', lambda: page.get_by_role("combobox", name=re.compile(r"Collect email", re.I))),
                ('role=switch name~"Collect email"', lambda: page.get_by_role("switch", name=re.compile(r"Collect email", re.I))),
            ],
            timeout_ms=4000,
        )

        tag = (await email_ctrl.evaluate("el => el.tagName.toLowerCase()")) or ""
        role = (await email_ctrl.get_attribute("role") or "").lower()
        if tag == "select":
            for opt_choice in ("Responder input", "Verified"):
                try:
                    await email_ctrl.select_option(label=opt_choice)
                    break
                except Exception:
                    continue
        elif role in ("combobox", "listbox", "option"):
            await email_ctrl.click()
            await asyncio.sleep(0.25)
            opt, _ = await _find_first_visible(
                page,
                [
                    ('option "Responder input"', lambda: page.get_by_role("option", name=re.compile(r"^\s*Responder input\s*$", re.I))),
                    ('option "Verified"', lambda: page.get_by_role("option", name=re.compile(r"^\s*Verified\s*$", re.I))),
                    ('option~"Responder input|Verified"', lambda: page.get_by_role("option", name=re.compile(r"Responder input|Verified", re.I))),
                ],
                timeout_ms=3000,
            )
            await opt.click()
            await asyncio.sleep(0.25)
        else:
            if not await _is_switch_checked(email_ctrl):
                await email_ctrl.click()
                await asyncio.sleep(0.2)

    questions_tab, _ = await _find_first_visible(
        page,
        [
            ('role=tab name="Questions"', lambda: page.get_by_role("tab", name=re.compile(r"^\s*Questions\s*$", re.I))),
            ('text="Questions"', lambda: page.get_by_text(re.compile(r"^\s*Questions\s*$", re.I))),
        ],
        timeout_ms=4000,
    )
    await questions_tab.click()
    await asyncio.sleep(0.15)


async def _configure_answer_key(page: Page, card: Locator, q: Question) -> None:
    """Open Answer key for ``card``, select correct answers, points, feedback, and Done."""
    ak_btn, _ = await _find_first_visible(
        card,
        [
            ('role=button name="Answer key"', lambda: card.get_by_role("button", name=re.compile(r"Answer key", re.I))),
            ('[aria-label*="Answer key" i]', lambda: card.locator('[aria-label*="Answer key" i]')),
        ],
        timeout_ms=4000,
    )
    await ak_btn.click()
    await asyncio.sleep(0.75)

    # Google Forms may mount the Answer Key view outside the original [data-spark-qcard] wrapper.
    # Use `card` when Done lives inside it (mock server); otherwise tag the active Answer Key panel.
    ak_scope: Locator = card
    card_done = card.get_by_role("button", name=re.compile(r"^\s*Done\s*$", re.I)).first
    if not (await card_done.count() > 0 and await card_done.is_visible()):
        found_ak = await page.evaluate(
            """() => {
                document.querySelectorAll('[data-spark-akcard]').forEach(el => el.removeAttribute('data-spark-akcard'));
                const done = Array.from(document.querySelectorAll('[role="button"], button'))
                    .find(el => /^\\s*done\\s*$/i.test((el.innerText || el.getAttribute('aria-label') || '').trim()) && el.getClientRects().length > 0);
                if (!done) return false;
                let cur = done.parentElement;
                let chosen = null;
                while (cur && cur !== document.body) {
                    const hasPtsOrChk = !!(cur.querySelector('input[aria-label="points" i], [role="checkbox"]'));
                    const txt = (cur.innerText || '').toLowerCase();
                    if (hasPtsOrChk && txt.includes('choose correct answers')) {
                        chosen = cur;
                        break;
                    }
                    if (hasPtsOrChk) chosen = cur;
                    cur = cur.parentElement;
                }
                if (chosen) {
                    chosen.setAttribute('data-spark-akcard', '1');
                    return true;
                }
                return false;
            }"""
        )
        if found_ak:
            ak_scope = page.locator('[data-spark-akcard="1"]').first

    # Set points (Google Forms uses <input type="number"> -> role="spinbutton" and needs input/change + blur)
    try:
        pts_inp, _ = await _find_first_visible(
            ak_scope,
            [
                ('role=spinbutton name="points"', lambda: ak_scope.get_by_role("spinbutton", name=re.compile(r"points", re.I))),
                ('role=textbox name="points"', lambda: ak_scope.get_by_role("textbox", name=re.compile(r"points", re.I))),
                ('[aria-label*="Points" i]', lambda: ak_scope.locator('[aria-label*="Points" i]')),
            ],
            timeout_ms=2500,
        )
        await pts_inp.scroll_into_view_if_needed()
        await pts_inp.click()
        is_google = "docs.google.com" in (page.url or "")
        if is_google:
            await pts_inp.press("Control+a")
            await pts_inp.press("Backspace")
            await pts_inp.type(str(q.points), delay=30)
            await pts_inp.evaluate(
                """el => {
                    el.dispatchEvent(new Event('input', { bubbles: true }));
                    el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )
            await asyncio.sleep(0.2)
            await pts_inp.press("Enter")
            await asyncio.sleep(0.25)
            await pts_inp.press("Tab")
        else:
            try:
                await pts_inp.fill(str(q.points))
            except Exception:
                await pts_inp.press("Control+a")
                await pts_inp.press("Backspace")
                await pts_inp.type(str(q.points), delay=20)
            await pts_inp.evaluate(
                """el => {
                    el.dispatchEvent(new Event('input', { bubbles: true }));
                    el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )
            try:
                await pts_inp.press("Tab")
            except Exception:
                pass
        await asyncio.sleep(0.35)
    except SparkBrowserError:
        pass

    # Select each correct answer option
    for ans in q.correct_answers:
        ans_pat = re.compile(rf"^\s*{re.escape(ans)}\s*$", re.I)
        opt_btn, _ = await _find_first_visible(
            ak_scope,
            [
                (f'ak checkbox "{ans}"', lambda p=ans_pat: ak_scope.locator('.ak-options [role="checkbox"], .answer-key-panel [role="checkbox"]').filter(has_text=p)),
                (f'ak option "{ans}"', lambda p=ans_pat: ak_scope.locator('.answer-key-panel [role="option"], .answer-key-panel label').filter(has_text=p)),
                (f'card answer text "{ans}"', lambda p=ans_pat: ak_scope.get_by_role("checkbox", name=p)),
            ],
            timeout_ms=3000,
        )
        if not await _is_switch_checked(opt_btn):
            await opt_btn.click()
            await asyncio.sleep(0.15)

    # Optional answer feedback (real Google Forms opens page-level dialog "Add feedback")
    if q.explanation:
        fb_btn = ak_scope.get_by_role("button", name=re.compile(r"Add answer feedback", re.I)).first
        if await fb_btn.count() == 0:
            fb_btn = ak_scope.locator('.add-feedback-btn, button:has-text("Add answer feedback")').first
        if await fb_btn.count() > 0 and await fb_btn.is_visible():
            await fb_btn.click()
            await asyncio.sleep(0.3)

        # Check inline inside card first (mock), then page dialog (real Google Forms)
        inline_fb = ak_scope.locator('[aria-label*="Answer feedback" i], [aria-label*="feedback" i], textarea[placeholder*="feedback" i]').first
        if await inline_fb.count() > 0 and await inline_fb.is_visible():
            await _fill_textbox(inline_fb, q.explanation)
        else:
            try:
                fb_dlg, _ = await _find_first_visible(
                    page,
                    [
                        ('role=dialog name~"Add feedback"', lambda: page.get_by_role("dialog", name=re.compile(r"Add feedback|feedback", re.I))),
                        ('visible role=dialog', lambda: page.get_by_role("dialog")),
                    ],
                    timeout_ms=2500,
                )
                fb_tb, _ = await _find_first_visible(
                    fb_dlg,
                    [
                        ('role=textbox name~"Enter feedback"', lambda: fb_dlg.get_by_role("textbox", name=re.compile(r"feedback", re.I))),
                        ('[aria-label*="feedback" i]', lambda: fb_dlg.locator('[aria-label*="feedback" i]')),
                    ],
                    timeout_ms=2500,
                )
                await _fill_textbox(fb_tb, q.explanation)
                save_btn = fb_dlg.get_by_role("button", name=re.compile(r"^\s*Save\s*$", re.I)).first
                if await save_btn.count() > 0 and await save_btn.is_visible():
                    await save_btn.click()
                    await asyncio.sleep(0.25)
            except SparkBrowserError:
                pass

    done_btn, _ = await _find_first_visible(
        ak_scope,
        [
            ('role=button exact "Done"', lambda: ak_scope.get_by_role("button", name=re.compile(r"^\s*Done\s*$", re.I))),
            ('.ak-done-btn', lambda: ak_scope.locator('.ak-done-btn')),
        ],
        timeout_ms=3000,
    )
    await done_btn.click()
    await asyncio.sleep(0.25)


def _normalize_compare(text: str) -> str:
    """Normalize rendered question headings (strip trailing points/asterisk) for comparison."""
    cleaned = re.sub(r"\(\s*\d+\s*points?\s*\)\s*$", "", (text or "").strip(), flags=re.I)
    cleaned = cleaned.rstrip("* ").strip()
    return re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()


def _resolve_preview_url(share_url: str, forms_home_url: str = "") -> str:
    """Resolve local mock forms.gle shortcut back to the active LocalTestServer /viewform URL."""
    if share_url == "https://forms.gle/mockShort123" and forms_home_url:
        parsed = urlparse(forms_home_url)
        if parsed.hostname in ("127.0.0.1", "localhost"):
            return f"{parsed.scheme}://{parsed.netloc}/forms/d/e/mock-view-123/viewform"
    return share_url


async def verify_responder_preview(
    spec: FormSpec,
    share_url: str,
    session: BrowserSession,
    *,
    forms_home_url: str = "",
) -> dict[str, Any]:
    """Open responder link in a new preview-only tab (never submit) and verify count + titles."""
    preview_url = _resolve_preview_url(share_url, forms_home_url)
    preview_page = await session.context.new_page()
    try:
        await preview_page.goto(preview_url, wait_until="domcontentloaded", timeout=15000)
        await asyncio.sleep(1.0)

        raw_titles = await preview_page.evaluate(
            """() => {
                const nodes = Array.from(document.querySelectorAll('.view-question h3, [role="listitem"] [role="heading"], [role="listitem"] h3'));
                const out = [];
                for (const el of nodes) {
                    const listItem = el.closest('[role="listitem"]');
                    if (listItem && (listItem.classList.contains('email-block') || /your email/i.test(listItem.getAttribute('aria-label') || ''))) {
                        continue;
                    }
                    const txt = (el.textContent || '').trim();
                    const low = txt.replace(/\\*+$/, '').trim().toLowerCase();
                    if (txt && low !== 'email' && low !== 'your email') out.push(txt);
                }
                return out;
            }"""
        )
        rendered_titles = [str(t).strip() for t in (raw_titles or []) if str(t).strip()]
        if len(rendered_titles) != len(spec.questions):
            try:
                debug_dir = get_spark_home() / "debug" / "7g"
                debug_dir.mkdir(parents=True, exist_ok=True)
                await preview_page.screenshot(path=str(debug_dir / "verify_preview.png"))
                snap_v = await take_snapshot(preview_page, include_screenshot=False)
                (debug_dir / "verify_preview.json").write_text(
                    json.dumps(
                        {"url": preview_page.url, "rendered_titles": rendered_titles, "prompt": snap_v.to_prompt()},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
    finally:
        await preview_page.close()

    expected_titles = [q.text for q in spec.questions]
    mismatches: list[str] = []
    if len(rendered_titles) != len(expected_titles):
        mismatches.append(
            f"Question count mismatch: expected {len(expected_titles)}, found {len(rendered_titles)}."
        )

    for idx, exp in enumerate(expected_titles):
        if idx >= len(rendered_titles):
            mismatches.append(f"Missing question #{idx + 1}: '{exp}'")
            continue
        exp_norm = _normalize_compare(exp)
        got_norm = _normalize_compare(rendered_titles[idx])
        if exp_norm != got_norm and exp_norm not in got_norm and got_norm not in exp_norm:
            mismatches.append(
                f"Question #{idx + 1} mismatch: expected '{exp}', got '{rendered_titles[idx]}'"
            )

    ok = len(mismatches) == 0
    summary = (
        f"Verified {len(rendered_titles)}/{len(expected_titles)} questions in responder preview."
        if ok
        else "; ".join(mismatches)
    )
    return {
        "ok": ok,
        "preview_url": preview_url,
        "expected_count": len(expected_titles),
        "actual_count": len(rendered_titles),
        "rendered_titles": rendered_titles,
        "mismatches": mismatches,
        "summary": summary,
    }


def _step_failure_handler(step_name: str, state: dict[str, Any], run_dir: Optional[Path] = None):
    """Wrap locator operations so step name, locator string, and screenshot path are preserved on error."""
    async def _capture(page: Page, locator_desc: str) -> None:
        await _capture_failure_screenshot(page, step_name, locator_desc, state, run_dir=run_dir)
    return _capture


async def build_google_form(
    spec: FormSpec,
    session: BrowserSession,
    *,
    forms_home_url: str = DEFAULT_FORMS_HOME_URL,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    dashboard: Optional[Any] = None,
    logger: Optional[Any] = None,
    yolo: bool = False,
    start_question_index: int = 0,
    resume_edit_url: Optional[str] = None,
    on_question_done: Optional[Callable[[int, str], Awaitable[None]]] = None,
    on_form_created: Optional[Callable[[str, str], Any]] = None,
) -> dict[str, Any]:
    """Deterministically build a Google Form from ``spec`` with idempotent creation & overlay handling."""
    cfg = config or load_config()
    out_console = ui or create_console()
    target_home = force_english_url(forms_home_url)
    run_dir = logger.run_dir if logger is not None else None
    run_id_str = logger.run_id if logger is not None else ""
    total_q = len(spec.questions)
    initial_form_id = extract_form_id_from_url(resume_edit_url or "")

    shared_state: dict[str, Any] = {
        "title": spec.title,
        "question_count": total_q,
        "form_spec": spec.model_dump(),
        "form_id": initial_form_id,
        "edit_url": resume_edit_url or "",
        "share_url": "",
        "signed_out": False,
        "completed_questions": start_question_index,
        "run_dir": str(run_dir) if run_dir else "",
    }

    async def _record_created_form(
        edit_url: str,
        target_state: Optional[dict[str, Any]] = None,
    ) -> str:
        fid = extract_form_id_from_url(edit_url)
        shared_state["edit_url"] = edit_url
        if target_state is not None:
            target_state["edit_url"] = edit_url
        if fid:
            shared_state["form_id"] = fid
            if target_state is not None:
                target_state["form_id"] = fid
        try:
            record_created_item(
                title=spec.title,
                item_type="google-form",
                edit_url=edit_url,
                item_id=fid,
                run_id=run_id_str,
            )
        except Exception:
            pass
        if on_form_created is not None:
            try:
                cb_res = on_form_created(fid, edit_url)
                if asyncio.iscoroutine(cb_res):
                    await cb_res
            except Exception:
                pass
        return fid

    steps: list[Step] = []

    if resume_edit_url:
        async def _open_resume_url(sess: BrowserSession, state: dict[str, Any]) -> str:
            url = force_english_url(resume_edit_url)
            await sess.goto(url)
            if await _is_signed_out_forms(sess.page):
                state["signed_out"] = True
                await wait_for_human(sess, "Run `spark login google` or sign in now", console=out_console)
            await dismiss_overlays(sess.page)
            state["edit_url"] = sess.page.url
            await _record_created_form(state["edit_url"], state)
            return state["edit_url"]

        async def _verify_resume_open(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
            if await _is_signed_out_forms(sess.page):
                return False
            return bool(str(state.get("edit_url") or sess.page.url or "").strip())

        steps.append(
            Step(
                name="Open existing form draft for resume",
                action_fn=_open_resume_url,
                check_fn=_verify_resume_open,
                allow_fallback=False,
                risk_hint=Risk(
                    level=RiskLevel.CAUTION,
                    kind="create_edit",
                    reason="Resume editing Google Form",
                ),
            )
        )

        if start_question_index == 0:
            async def _ensure_resumed_title(sess: BrowserSession, state: dict[str, Any]) -> str:
                await dismiss_overlays(sess.page)
                title_loc, _ = await _find_first_visible(
                    sess.page,
                    [
                        ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                        ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                    ],
                    timeout_ms=6000,
                )
                await dismiss_overlays(sess.page, target_locator=title_loc)
                cur_t = await _read_textbox_val(title_loc)
                if spec.title.lower() not in cur_t.lower():
                    await _fill_textbox(title_loc, spec.title)
                if spec.description:
                    desc_loc, _ = await _find_first_visible(
                        sess.page,
                        [
                            ('role=textbox name="Form description"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form description", re.I))),
                            ('[aria-label="Form description" i]', lambda: sess.page.locator('[aria-label="Form description" i]')),
                        ],
                        timeout_ms=4000,
                    )
                    await _fill_textbox(desc_loc, spec.description)
                await sess.page.keyboard.press("Tab")
                return spec.title

            async def _verify_resumed_title(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
                try:
                    title_loc, _ = await _find_first_visible(
                        sess.page,
                        [
                            ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                            ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                        ],
                        timeout_ms=3000,
                    )
                    return spec.title.lower() in (await _read_textbox_val(title_loc)).lower()
                except Exception:
                    return False

            steps.append(
                Step(
                    name="Set form title and description",
                    action_fn=_ensure_resumed_title,
                    check_fn=_verify_resumed_title,
                    allow_fallback=False,
                )
            )
    else:
        async def _open_forms_home(sess: BrowserSession, state: dict[str, Any]) -> str:
            await sess.goto(target_home)
            await dismiss_overlays(sess.page)
            if await _is_signed_out_forms(sess.page):
                state["signed_out"] = True
                out_console.print(f"[{YELLOW}]Google sign-in required: Run `spark login google` or sign in now[/]")
                try:
                    await wait_for_human(
                        sess,
                        "Run `spark login google` or sign in now",
                        console=out_console,
                    )
                except Exception as exc:
                    await _capture_failure_screenshot(
                        sess.page,
                        "Open Google Forms home",
                        "Google Sign-In / accounts.google.com",
                        state,
                        run_dir=run_dir,
                    )
                    raise NonRetryableStepError(
                        f"Google sign-in required (Run `spark login google` or sign in now): {exc}"
                    ) from exc
                if await _is_signed_out_forms(sess.page):
                    await _capture_failure_screenshot(
                        sess.page,
                        "Open Google Forms home",
                        "Google Sign-In / accounts.google.com",
                        state,
                        run_dir=run_dir,
                    )
                    raise NonRetryableStepError(
                        "Still on Google sign-in page. Run `spark login google` and retry."
                    )
            return sess.page.url

        async def _verify_forms_home(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
            return not await _is_signed_out_forms(sess.page)

        steps.append(
            Step(
                name="Open Google Forms home",
                action_fn=_open_forms_home,
                check_fn=_verify_forms_home,
                fallback_goal="Open Google Forms home page and ensure user is signed in",
            )
        )

        async def _start_blank_form(sess: BrowserSession, state: dict[str, Any]) -> str:
            loc_desc = 'role=option name="Blank form"'
            try:
                # Strict idempotency: never create a second form if one was already created in this run
                already_url = str(state.get("edit_url") or "")
                already_id = str(state.get("form_id") or "") or extract_form_id_from_url(already_url)
                if already_id and already_url:
                    await sess.goto(force_english_url(already_url))
                    await dismiss_overlays(sess.page)
                    title_loc, loc_desc = await _find_first_visible(
                        sess.page,
                        [
                            ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                            ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                        ],
                        timeout_ms=10000,
                    )
                    await dismiss_overlays(sess.page, target_locator=title_loc)
                    cur_t = await _read_textbox_val(title_loc)
                    if not cur_t or "untitled" in cur_t.lower():
                        await _fill_textbox(title_loc, spec.title)
                    return already_url

                if extract_form_id_from_url(sess.page.url or ""):
                    await dismiss_overlays(sess.page)
                    title_loc, loc_desc = await _find_first_visible(
                        sess.page,
                        [
                            ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                            ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                        ],
                        timeout_ms=10000,
                    )
                    await dismiss_overlays(sess.page, target_locator=title_loc)
                    await _record_created_form(sess.page.url, state)
                    cur_t = await _read_textbox_val(title_loc)
                    if not cur_t or "untitled" in cur_t.lower():
                        await _fill_textbox(title_loc, spec.title)
                    return state["edit_url"]

                await dismiss_overlays(sess.page)
                blank_btn, loc_desc = await _find_first_visible(
                    sess.page,
                    [
                        ('role=option name="Blank form"', lambda: sess.page.get_by_role("option", name=re.compile(r"Blank form", re.I))),
                        ('role=button name="Blank form"', lambda: sess.page.get_by_role("button", name=re.compile(r"Blank form", re.I))),
                        ('[aria-label*="Blank form" i]', lambda: sess.page.locator('[aria-label*="Blank form" i]')),
                        ('text="Blank form"', lambda: sess.page.get_by_text(re.compile(r"^\s*Blank form\s*$", re.I))),
                    ],
                    timeout_ms=8000,
                )
                await blank_btn.click()
                loc_desc = 'editor role=textbox name="Form title"'
                title_loc, loc_desc = await _find_first_visible(
                    sess.page,
                    [
                        ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                        ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                    ],
                    timeout_ms=15000,
                )
                await asyncio.sleep(0.8)
                await dismiss_overlays(sess.page, target_locator=title_loc)
                await _record_created_form(sess.page.url, state)
                # Very first edit after creation: immediately replace "Untitled form" with real title
                await _fill_textbox(title_loc, spec.title)
                await sess.page.keyboard.press("Tab")
                return state["edit_url"]
            except Exception:
                await _capture_failure_screenshot(
                    sess.page, "Start Blank form", loc_desc, state, run_dir=run_dir
                )
                raise

        async def _verify_blank_form(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
            try:
                await dismiss_overlays(sess.page)
                await _find_first_visible(
                    sess.page,
                    [
                        ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                        ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                    ],
                    timeout_ms=3000,
                )
                return True
            except Exception:
                return False

        steps.append(
            Step(
                name="Start Blank form",
                action_fn=_start_blank_form,
                check_fn=_verify_blank_form,
                fallback_goal=None,
                allow_fallback=False,
                risk_hint=Risk(
                    level=RiskLevel.CAUTION,
                    kind="create_edit",
                    reason="Create a new Google Form on docs.google.com",
                ),
            )
        )

        async def _set_title_description(sess: BrowserSession, state: dict[str, Any]) -> str:
            loc_desc = 'role=textbox name="Form title"'
            try:
                await dismiss_overlays(sess.page)
                title_loc, loc_desc = await _find_first_visible(
                    sess.page,
                    [
                        ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                        ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                    ],
                    timeout_ms=6000,
                )
                await dismiss_overlays(sess.page, target_locator=title_loc)
                cur_t = await _read_textbox_val(title_loc)
                if spec.title.lower() not in cur_t.lower():
                    await _fill_textbox(title_loc, spec.title)
                if spec.description:
                    desc_loc, loc_desc = await _find_first_visible(
                        sess.page,
                        [
                            ('role=textbox name="Form description"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form description", re.I))),
                            ('[aria-label="Form description" i]', lambda: sess.page.locator('[aria-label="Form description" i]')),
                        ],
                        timeout_ms=4000,
                    )
                    await dismiss_overlays(sess.page, target_locator=desc_loc)
                    await _fill_textbox(desc_loc, spec.description)
                await sess.page.keyboard.press("Tab")
                state["edit_url"] = sess.page.url
                return spec.title
            except Exception:
                await _capture_failure_screenshot(
                    sess.page, "Set title and description", loc_desc, state, run_dir=run_dir
                )
                raise

        async def _verify_title(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
            try:
                await dismiss_overlays(sess.page)
                title_loc, _ = await _find_first_visible(
                    sess.page,
                    [
                        ('role=textbox name="Form title"', lambda: sess.page.get_by_role("textbox", name=re.compile(r"Form title", re.I))),
                        ('[aria-label="Form title" i]', lambda: sess.page.locator('[aria-label="Form title" i]')),
                    ],
                    timeout_ms=3000,
                )
                val = await _read_textbox_val(title_loc)
                return spec.title.lower() in val.lower()
            except Exception:
                return False

        steps.append(
            Step(
                name="Set form title and description",
                action_fn=_set_title_description,
                check_fn=_verify_title,
                allow_fallback=False,
            )
        )

        if spec.quiz_mode or spec.collect_email:
            async def _apply_quiz_email_settings(sess: BrowserSession, state: dict[str, Any]) -> str:
                try:
                    await dismiss_overlays(sess.page)
                    await _configure_settings_and_email(sess, spec)
                    return "configured"
                except Exception:
                    await _capture_failure_screenshot(
                        sess.page,
                        "Configure quiz and email settings",
                        "Settings / Responses / Collect email / Make this a quiz",
                        state,
                        run_dir=run_dir,
                    )
                    raise

            async def _verify_quiz_email_settings(_sess: BrowserSession, _state: dict[str, Any], res: Any) -> bool:
                return str(res or "") == "configured"

            steps.append(
                Step(
                    name="Configure quiz and email settings",
                    action_fn=_apply_quiz_email_settings,
                    check_fn=_verify_quiz_email_settings,
                    fallback_goal=(
                        "Open Settings tab, enable Make this a quiz if needed, "
                        "enable Collect email addresses under Responses if needed, then switch back to Questions tab"
                    ),
                )
            )

    # Question steps (with "question i/N" progress label for dashboard)
    for q_idx in range(start_question_index, total_q):
        q = spec.questions[q_idx]
        q_num = q_idx + 1
        step_label = f"Add question {q_num}/{total_q}: {q.text[:35]}"

        async def _add_single_question(
            sess: BrowserSession,
            state: dict[str, Any],
            _q: Question = q,
            _q_idx: int = q_idx,
            _q_num: int = q_num,
            _step_label: str = step_label,
        ) -> str:
            loc_desc = f"question {_q_num}/{total_q}"
            try:
                if dashboard is not None:
                    dashboard.set_notice(f"question {_q_num}/{total_q}")
                await dismiss_overlays(sess.page)

                # Ensure any lingering Answer Key editor from a prior retry is closed first
                stale_done = sess.page.get_by_role("button", name=re.compile(r"^\s*Done\s*$", re.I)).first
                if await stale_done.count() > 0 and await stale_done.is_visible():
                    try:
                        await stale_done.click()
                        await asyncio.sleep(0.25)
                    except Exception:
                        pass

                cards = await _get_question_cards(sess.page)
                count = await cards.count()

                use_existing_card = False
                if count > _q_idx:
                    cand_card = cards.nth(_q_idx)
                    q_inp = cand_card.get_by_role("textbox", name=re.compile(r"^Question", re.I)).first
                    if await q_inp.count() == 0:
                        q_inp = cand_card.locator('[aria-label="Question" i]').first
                    existing_val = await _read_textbox_val(q_inp) if await q_inp.count() > 0 else ""
                    if existing_val in ("", "Question", "Untitled Question") or existing_val.lower() == _q.text.lower():
                        use_existing_card = True

                if use_existing_card:
                    card = cards.nth(_q_idx)
                    # Click card (prefer option/header padding) so active card controls expand cleanly
                    try:
                        await card.scroll_into_view_if_needed()
                        opt_poke = card.locator('[aria-label="option value" i]').first
                        if await opt_poke.count() > 0 and await opt_poke.is_visible():
                            await opt_poke.click()
                        else:
                            await card.click(position={"x": 40, "y": 24})
                        await asyncio.sleep(0.25)
                    except Exception:
                        pass
                else:
                    # Focus the preceding card first so 'Add question' appends directly after it (important on resume)
                    if _q_idx > 0 and count >= _q_idx:
                        try:
                            prev_card = cards.nth(_q_idx - 1)
                            await prev_card.scroll_into_view_if_needed()
                            prev_q = prev_card.get_by_role("textbox", name=re.compile(r"^Question", re.I)).first
                            if await prev_q.count() > 0 and await prev_q.is_visible():
                                await prev_q.click()
                            else:
                                await prev_card.click(position={"x": 40, "y": 24})
                            await asyncio.sleep(0.2)
                        except Exception:
                            pass
                    loc_desc = 'role=button name="Add question"'
                    add_btn, loc_desc = await _find_first_visible(
                        sess.page,
                        [
                            ('role=button name="Add question"', lambda: sess.page.get_by_role("button", name=re.compile(r"Add question", re.I))),
                            ('[aria-label="Add question" i]', lambda: sess.page.locator('[aria-label="Add question" i]')),
                        ],
                        timeout_ms=5000,
                    )
                    prev_count = await cards.count()
                    await add_btn.click()
                    # Wait briefly for new question card to mount
                    for _ in range(25):
                        cards = await _get_question_cards(sess.page)
                        if await cards.count() > prev_count:
                            break
                        await asyncio.sleep(0.15)
                    card = cards.nth(_q_idx if await cards.count() > _q_idx else (await cards.count() - 1))

                loc_desc = f'card[{_q_idx}] role=textbox name="Question"'
                q_inp, loc_desc = await _find_first_visible(
                    card,
                    [
                        ('role=textbox name="Question"', lambda: card.get_by_role("textbox", name=re.compile(r"^Question", re.I))),
                        ('[aria-label="Question" i]', lambda: card.locator('[aria-label="Question" i]')),
                    ],
                    timeout_ms=4000,
                )
                await _fill_textbox(q_inp, _q.text)
                # Google Forms smart type-detection (e.g. "How would you rate..." -> Linear scale) fires asynchronously after typing
                await asyncio.sleep(0.45)

                loc_desc = f'card[{_q_idx}] type={_q.type}'
                await _set_question_type(sess.page, card, _q, state)

                if _q.type in CHOICE_QUESTION_TYPES and _q.options:
                    opt_probe = card.locator(
                        '.options-list input[type="text"], '
                        'input[aria-label="option value" i], '
                        '[role="textbox"][aria-label="option value" i], '
                        'input[aria-label^="Option " i]'
                    )
                    if await opt_probe.count() == 0:
                        await asyncio.sleep(0.35)
                        await _set_question_type(sess.page, card, _q, state)
                    loc_desc = f'card[{_q_idx}] options ({len(_q.options)})'
                    await _fill_choice_options(card, _q.options)

                loc_desc = f'card[{_q_idx}] switch Required'
                await _set_required_toggle(card, _q.required)

                if spec.quiz_mode and (_q.correct_answers or _q.points or _q.explanation):
                    loc_desc = f'card[{_q_idx}] Answer key'
                    await _configure_answer_key(sess.page, card, _q)

                state["completed_questions"] = _q_num
                state["edit_url"] = sess.page.url
                if on_question_done is not None:
                    await on_question_done(_q_num, sess.page.url)
                return _q.text
            except Exception:
                await _capture_failure_screenshot(
                    sess.page, _step_label, loc_desc, state, run_dir=run_dir
                )
                raise

        async def _verify_single_question(
            sess: BrowserSession,
            state: dict[str, Any],
            _res: Any,
            _q: Question = q,
        ) -> bool:
            cards = await _get_question_cards(sess.page)
            count = await cards.count()
            for c_i in range(count):
                c = cards.nth(c_i)
                inp = c.get_by_role("textbox", name=re.compile(r"^Question", re.I)).first
                if await inp.count() == 0:
                    inp = c.locator('[aria-label="Question" i]').first
                if await inp.count() == 0:
                    continue
                val = await _read_textbox_val(inp)
                if _q.text.lower() in val.lower():
                    return True
            return False

        steps.append(
            Step(
                name=step_label,
                action_fn=_add_single_question,
                check_fn=_verify_single_question,
                fallback_goal=f"Add form question #{q_num}: '{q.text}' ({q.type})",
            )
        )

    # Autosave check & read edit URL
    async def _wait_autosave(sess: BrowserSession, state: dict[str, Any]) -> str:
        loc_desc = 'text~"Saved" | All changes saved'
        try:
            await dismiss_overlays(sess.page)
            await asyncio.sleep(0.3)
            # Wait briefly if "Saving..." is visible
            for _ in range(25):
                saving = sess.page.get_by_text(re.compile(r"^Saving", re.I)).first
                if await saving.count() > 0 and await saving.is_visible():
                    await asyncio.sleep(0.25)
                else:
                    break
            saved_pat = re.compile(r"All changes saved|^\s*Saved\s*$", re.I)
            try:
                await _find_first_visible(
                    sess.page,
                    [
                        ('text~"Saved"', lambda: sess.page.get_by_text(saved_pat)),
                        ('[aria-label*="All changes saved" i]', lambda: sess.page.locator('[aria-label*="All changes saved" i]')),
                    ],
                    timeout_ms=3500,
                )
            except SparkBrowserError:
                # 2025/2026 Google Forms UI hides static "Saved" text once idle on /forms/d/.../edit
                if "/forms/d/" not in (sess.page.url or ""):
                    raise
                await asyncio.sleep(0.8)
            state["edit_url"] = sess.page.url
            return state["edit_url"]
        except Exception:
            await _capture_failure_screenshot(
                sess.page, "Wait for autosave", loc_desc, state, run_dir=run_dir
            )
            raise

    async def _verify_autosave(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        saving = sess.page.get_by_text(re.compile(r"^Saving", re.I)).first
        if await saving.count() > 0 and await saving.is_visible():
            return False
        return bool(str(state.get("edit_url") or sess.page.url or "").strip())

    steps.append(
        Step(
            name="Wait for autosave & read edit URL",
            action_fn=_wait_autosave,
            check_fn=_verify_autosave,
            fallback_goal="Wait until Google Forms shows Saved and record the current edit URL",
        )
    )

    # Open Send dialog OR 2026 Publish + Copy responder link (NO sharing changes)
    async def _extract_share_link(sess: BrowserSession, state: dict[str, Any]) -> str:
        assert_action_not_sharing("Send", sess.page.url)
        loc_desc = 'role=button name="Send" | Publish | Copy responder link'
        try:
            await dismiss_overlays(sess.page)
            # Path 1: Classic "Send" dialog (also used by mock server)
            has_send = False
            try:
                send_btn, loc_desc = await _find_first_visible(
                    sess.page,
                    [
                        ('role=button exact "Send"', lambda: sess.page.get_by_role("button", name=re.compile(r"^\s*Send\s*$", re.I))),
                        ('[aria-label="Send" i]', lambda: sess.page.locator('[aria-label="Send" i]')),
                    ],
                    timeout_ms=2000,
                )
                has_send = True
            except SparkBrowserError:
                has_send = False

            if has_send:
                await send_btn.click()
                loc_desc = 'role=dialog "Send form"'
                dlg, loc_desc = await _find_first_visible(
                    sess.page,
                    [('role=dialog', lambda: sess.page.get_by_role("dialog"))],
                    timeout_ms=5000,
                )
                link_tabs = dlg.locator('[role="tab"][aria-label*="Link" i], button[aria-label*="Link" i], [role="tab"]:has-text("Link")')
                if await link_tabs.count() > 0:
                    await link_tabs.first.click()
                elif await dlg.locator('[role="tab"]').count() >= 2:
                    await dlg.locator('[role="tab"]').nth(1).click()

                shorten_cb = dlg.locator('[role="checkbox"][aria-label*="Shorten" i], input[type="checkbox"][aria-label*="Shorten" i]')
                if await shorten_cb.count() > 0 and await shorten_cb.first.is_visible():
                    try:
                        checked = await shorten_cb.first.is_checked()
                    except Exception:
                        checked = (await shorten_cb.first.get_attribute("aria-checked") or "").lower() == "true"
                    if not checked:
                        await shorten_cb.first.click()
                        await asyncio.sleep(0.25)

                loc_desc = 'dialog responder link input'
                link_inp, loc_desc = await _find_first_visible(
                    dlg,
                    [
                        ('dialog input[aria-label*="Link" i]', lambda: dlg.locator('input[aria-label*="Link" i]')),
                        ('dialog input[readonly]', lambda: dlg.locator('input[readonly]')),
                        ('dialog input[type="text"]', lambda: dlg.locator('input[type="text"]')),
                    ],
                    timeout_ms=4000,
                )
                share_url = (await link_inp.input_value()).strip()
                if not share_url.startswith(("http://", "https://")):
                    raise SparkBrowserError(f"Extracted responder link is not an HTTP URL: {share_url!r}")
                state["share_url"] = share_url

                close_btn = dlg.locator('button[aria-label*="Close" i], button[aria-label*="Cancel" i], button:has-text("Close")')
                if await close_btn.count() > 0 and await close_btn.first.is_visible():
                    await close_btn.first.click()
                else:
                    await sess.page.keyboard.press("Escape")
                return share_url

            # Path 2: Modern 2025/2026 Google Forms UI ("Publish" + "Copy responder link")
            pub_btns = sess.page.get_by_role("button", name=re.compile(r"^\s*Publish\s*$", re.I))
            if await pub_btns.count() > 0 and await pub_btns.first.is_visible():
                loc_desc = 'role=button exact "Publish"'
                await pub_btns.first.click()
                loc_desc = 'role=dialog "Publish form"'
                dlg_pub, loc_desc = await _find_first_visible(
                    sess.page,
                    [
                        ('role=dialog name~"Publish"', lambda: sess.page.get_by_role("dialog", name=re.compile(r"Publish", re.I))),
                        ('visible role=dialog', lambda: sess.page.get_by_role("dialog")),
                    ],
                    timeout_ms=5000,
                )
                # Confirm Publish in dialog (never touch "Manage" sharing settings)
                confirm_pub, loc_desc = await _find_first_visible(
                    dlg_pub,
                    [('dialog role=button exact "Publish"', lambda: dlg_pub.get_by_role("button", name=re.compile(r"^\s*Publish\s*$", re.I)))],
                    timeout_ms=4000,
                )
                await confirm_pub.click()
                # Wait until top bar switches from "Publish" to "Open published form settings" ("Published")
                await _find_first_visible(
                    sess.page,
                    [
                        ('role=button name~"Open published form settings"', lambda: sess.page.get_by_role("button", name=re.compile(r"Open published form settings|Published", re.I))),
                    ],
                    timeout_ms=8000,
                )

            loc_desc = 'role=button name="Copy responder link" | Link for sharing input'
            share_url = ""
            # Only read Google Forms' sharing input AFTER Publish has completed
            share_inp = sess.page.locator(
                'input[aria-label*="Link for sharing" i], input[aria-label*="responder link" i]'
            ).first
            if await share_inp.count() > 0:
                cand_val = (await share_inp.input_value() or "").strip()
                if cand_val.startswith(("http://", "https://")) and "/viewform" in cand_val:
                    share_url = cand_val

            if not share_url:
                copy_btn, loc_desc = await _find_first_visible(
                    sess.page,
                    [
                        ('role=button name="Copy responder link"', lambda: sess.page.get_by_role("button", name=re.compile(r"Copy responder link", re.I))),
                        ('[aria-label*="Copy responder link" i]', lambda: sess.page.locator('[aria-label*="Copy responder link" i]')),
                    ],
                    timeout_ms=5000,
                )
                copy_to_clipboard("")
                await copy_btn.click()
                await asyncio.sleep(0.6)

                # Re-check hidden sharing input & any link dialog opened after clicking Copy responder link
                if await share_inp.count() > 0:
                    cand_val = (await share_inp.input_value() or "").strip()
                    if cand_val.startswith(("http://", "https://")):
                        share_url = cand_val

                dlg_link = sess.page.get_by_role("dialog").first
                if await dlg_link.count() > 0 and await dlg_link.is_visible():
                    inp = dlg_link.locator('input[type="text"], input[readonly]').first
                    if await inp.count() > 0 and not share_url:
                        share_url = (await inp.input_value()).strip()
                    close_btn = dlg_link.locator('button[aria-label*="Close" i], button:has-text("Close"), button:has-text("Done")').first
                    if await close_btn.count() > 0 and await close_btn.is_visible():
                        await close_btn.click()
                    else:
                        await sess.page.keyboard.press("Escape")

                if not share_url.startswith(("http://", "https://")):
                    clip_val = paste_from_clipboard()
                    if clip_val.startswith(("http://", "https://")):
                        share_url = clip_val

            if not share_url.startswith(("http://", "https://")):
                raise SparkBrowserError(f"Could not extract responder link via Publish/Copy responder link (got {share_url!r}).")

            state["share_url"] = share_url
            return share_url
        except Exception:
            await _capture_failure_screenshot(
                sess.page, "Extract responder share link", loc_desc, state, run_dir=run_dir
            )
            raise

    async def _verify_share_link(_sess: BrowserSession, state: dict[str, Any], res: Any) -> bool:
        val = str(res or state.get("share_url") or "").strip()
        return val.startswith("http")

    steps.append(
        Step(
            name="Extract responder link via Send dialog",
            action_fn=_extract_share_link,
            check_fn=_verify_share_link,
            fallback_goal="Open Send dialog, switch to Link tab, copy the responder URL, and close dialog",
        )
    )

    async def _verify_preview_step(sess: BrowserSession, state: dict[str, Any]) -> dict[str, Any]:
        share_url = str(state.get("share_url") or "")
        v_res = await verify_responder_preview(
            spec,
            share_url,
            sess,
            forms_home_url=target_home,
        )
        state["verification"] = v_res
        if not v_res["ok"]:
            state["failed_step"] = "Verify responder preview in new tab"
            state["failed_locator"] = "responder viewform question headings"
            raise NonRetryableStepError(f"Responder verification mismatch: {v_res['summary']}")
        return v_res

    async def _verify_preview_check(_sess: BrowserSession, state: dict[str, Any], res: Any) -> bool:
        return isinstance(res, dict) and bool(res.get("ok"))

    steps.append(
        Step(
            name="Verify responder preview in new tab",
            action_fn=_verify_preview_step,
            check_fn=_verify_preview_check,
            max_retries=1,
        )
    )

    all_ok, progress, final_state, step_results = await execute_recipe_steps(
        recipe_name="google-form",
        steps=steps,
        inputs={"title": spec.title, "questions": total_q, "url": target_home},
        session=session,
        provider=provider,
        config=cfg,
        ui=out_console,
        dashboard=dashboard,
        logger=logger,
        state=shared_state,
        yolo=yolo,
    )

    failed_step = final_state.get("failed_step")
    failed_locator = final_state.get("failed_locator")
    failed_screenshot = final_state.get("failed_screenshot")
    if not all_ok and not failed_step:
        for sr, st in zip(step_results, steps):
            if not sr.ok:
                failed_step = st.name
                break

    created_edit_url = str(final_state.get("edit_url") or "")
    created_form_id = str(final_state.get("form_id") or extract_form_id_from_url(created_edit_url))
    if created_edit_url:
        try:
            record_created_item(
                title=spec.title,
                item_type="google-form",
                edit_url=created_edit_url,
                item_id=created_form_id,
                run_id=run_id_str,
            )
        except Exception:
            pass
    if not all_ok and created_edit_url:
        out_console.print(
            f"[{YELLOW}]⚠ Google Form '{spec.title}' was already created before the failure and still exists:[/] "
            f"{created_edit_url} (see `spark cleanup list --links`)"
        )

    return {
        "success": all_ok,
        "title": spec.title,
        "questions": total_q,
        "form_id": created_form_id,
        "edit_url": created_edit_url,
        "share_url": final_state.get("share_url") or "",
        "verification": final_state.get("verification"),
        "steps_run": len(step_results),
        "progress": progress,
        "failed_step": failed_step,
        "failed_locator": failed_locator,
        "failed_screenshot": failed_screenshot,
        "error": step_results[-1].message if (not all_ok and step_results) else "",
    }


def save_form_result_files(
    result_payload: dict[str, Any],
    *,
    run_dir: Optional[Path] = None,
    outputs_dir: Optional[Path] = None,
) -> list[str]:
    """Save Google Form build result.json to run folder and ~/.spark/outputs/forms/."""
    saved: list[str] = []
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        run_file = run_dir / "result.json"
        run_file.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        saved.append(str(run_file))

    forms_dir = (outputs_dir or get_outputs_dir()) / "forms"
    forms_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", str(result_payload.get("title") or "form").lower()).strip("-")[:40] or "form"
    date_str = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_file = forms_dir / f"{slug}_{date_str}.json"
    out_file.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    saved.append(str(out_file))
    return saved


def render_form_result_panel(
    result_payload: dict[str, Any],
    console: Optional[Console] = None,
    *,
    copied: bool = False,
) -> None:
    """Print Stage 2.5 styled Google Form Result Panel with TITLE, questions, EDIT LINK, SHARE LINK."""
    out_console = console or create_console()
    ok = bool(result_payload.get("success"))
    lines = [
        f"[bold]TITLE:[/bold] [{CYAN}]{result_payload.get('title', '')}[/]",
        f"[bold]QUESTIONS:[/bold] {result_payload.get('questions', 0)}",
        f"[bold]EDIT LINK:[/bold] {result_payload.get('edit_url') or '(none)'}",
        f"[bold]SHARE LINK:[/bold] [{GREEN}]{result_payload.get('share_url') or '(none)'}[/]",
    ]
    if result_payload.get("verification"):
        ver = result_payload["verification"]
        if ver.get("ok"):
            lines.append(f"[bold]VERIFIED:[/bold] [{GREEN}]✔ {ver.get('summary', 'Matched')}[/]")
        else:
            lines.append(f"[bold]VERIFIED:[/bold] [{RED}]✘ {ver.get('summary', 'Mismatch')}[/]")
    if copied:
        lines.append(f"[{YELLOW}]📋 Share link copied to clipboard.[/]")
    if not ok:
        if result_payload.get("failed_step"):
            lines.append(f"[{RED}]FAILING STEP:[/] {result_payload['failed_step']}")
        if result_payload.get("failed_locator"):
            lines.append(f"[{RED}]FAILED LOCATOR:[/] {result_payload['failed_locator']}")
        if result_payload.get("failed_screenshot"):
            lines.append(f"[{RED}]SCREENSHOT:[/] {result_payload['failed_screenshot']}")

    out_console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {YELLOW}]⚡ Google Form Result[/]",
            border_style=PURPLE if ok else RED,
            padding=(0, 2),
        )
    )
