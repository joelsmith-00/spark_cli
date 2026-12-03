"""Compact DOM snapshot engine for small local LLM agents.

Captures interactive elements (including open shadow DOM and same-origin iframes),
tags them in the DOM with ``data-spark-id`` attributes, ranks viewport elements
first, and renders a token-budgeted prompt representation.
"""

from __future__ import annotations

import asyncio
import hashlib
from io import BytesIO
from typing import Any, Optional

from PIL import Image
from playwright.async_api import Page
from pydantic import BaseModel, Field

SNAPSHOT_JS = r"""
({ maxElements, maxTextChars }) => {
    const INTERACTIVE_SELECTOR = [
        'a',
        'button',
        'input',
        'textarea',
        'select',
        '[role="button"]',
        '[role="link"]',
        '[role="checkbox"]',
        '[role="radio"]',
        '[role="tab"]',
        '[role="menuitem"]',
        '[role="option"]',
        '[role="textbox"]',
        '[role="combobox"]',
        '[role="switch"]',
        '[contenteditable]',
        '[onclick]',
        'label'
    ].join(',');

    function collectDocs(doc, offsetX, offsetY, inIframe, outDocs) {
        outDocs.push({ doc, offsetX, offsetY, inIframe });
        const iframes = doc.querySelectorAll('iframe');
        for (const frame of iframes) {
            try {
                const fDoc = frame.contentDocument;
                if (fDoc && fDoc.documentElement) {
                    const rect = frame.getBoundingClientRect();
                    collectDocs(fDoc, offsetX + rect.left, offsetY + rect.top, true, outDocs);
                }
            } catch (e) {
                // Cross-origin iframe: cannot inspect DOM
            }
        }
    }

    function clearOldSparkIds(root) {
        if (!root || !root.querySelectorAll) return;
        const tagged = root.querySelectorAll('[data-spark-id]');
        for (const el of tagged) {
            el.removeAttribute('data-spark-id');
        }
        const all = root.querySelectorAll('*');
        for (const el of all) {
            if (el.shadowRoot) {
                clearOldSparkIds(el.shadowRoot);
            }
        }
    }

    const docs = [];
    collectDocs(document, 0, 0, false, docs);
    for (const d of docs) {
        clearOldSparkIds(d.doc);
    }

    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    const docHeight = Math.max(
        document.documentElement ? document.documentElement.scrollHeight : 0,
        document.body ? document.body.scrollHeight : 0,
        vh
    );

    function getDeepActiveElement(doc) {
        let active = doc.activeElement;
        while (active) {
            if (active.shadowRoot && active.shadowRoot.activeElement) {
                active = active.shadowRoot.activeElement;
            } else if (active.tagName === 'IFRAME') {
                try {
                    if (active.contentDocument && active.contentDocument.activeElement) {
                        active = active.contentDocument.activeElement;
                        continue;
                    }
                } catch (e) {}
                break;
            } else {
                break;
            }
        }
        return active;
    }

    const deepActive = getDeepActiveElement(document);

    function cleanStr(s, maxLen = 80) {
        if (!s) return '';
        const collapsed = String(s).replace(/\s+/g, ' ').trim();
        if (collapsed.length <= maxLen) return collapsed;
        return collapsed.slice(0, maxLen - 3) + '...';
    }

    function shortenHref(href) {
        if (!href) return null;
        const trimmed = href.trim();
        if (!trimmed || trimmed.toLowerCase().startsWith('javascript:')) return null;
        if (trimmed.length <= 50) return trimmed;
        return trimmed.slice(0, 47) + '...';
    }

    function isDisabled(el) {
        return Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
    }

    function getRole(el) {
        const explicitRole = (el.getAttribute('role') || '').trim().toLowerCase();
        if (explicitRole) return explicitRole;
        const tag = el.tagName.toLowerCase();
        if (tag === 'a') return 'link';
        if (tag === 'button') return 'button';
        if (tag === 'select') return 'select';
        if (tag === 'textarea') return 'textbox';
        if (tag === 'label') return 'label';
        if (tag === 'input') {
            const t = (el.getAttribute('type') || 'text').toLowerCase();
            if (t === 'checkbox') return 'checkbox';
            if (t === 'radio') return 'radio';
            if (t === 'submit' || t === 'button' || t === 'reset') return 'button';
            if (t === 'file') return 'file';
            return 'textbox';
        }
        if (el.isContentEditable) return 'textbox';
        return 'button';
    }

    function getLabel(el, ownerDoc, role) {
        const aria = el.getAttribute('aria-label');
        if (aria && aria.trim()) return cleanStr(aria);

        const labelledBy = el.getAttribute('aria-labelledby');
        if (labelledBy && ownerDoc) {
            const parts = labelledBy.split(/\s+/).map(id => {
                const ref = ownerDoc.getElementById(id);
                return ref ? ref.innerText || ref.textContent : '';
            }).filter(Boolean).join(' ');
            if (parts.trim()) return cleanStr(parts);
        }

        const tag = el.tagName.toLowerCase();
        if ((tag === 'input' || tag === 'textarea' || tag === 'select') && el.id && ownerDoc) {
            try {
                const lbl = ownerDoc.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                if (lbl && lbl.innerText) return cleanStr(lbl.innerText);
            } catch (e) {}
        }

        const parentLabel = el.closest ? el.closest('label') : null;
        if (parentLabel && parentLabel !== el) {
            const clone = parentLabel.cloneNode(true);
            const inputs = clone.querySelectorAll('input, select, textarea');
            inputs.forEach(n => n.remove());
            if (clone.textContent && clone.textContent.trim()) {
                return cleanStr(clone.textContent);
            }
        }

        const placeholder = el.getAttribute('placeholder');
        if (placeholder && placeholder.trim()) return cleanStr(placeholder);

        const title = el.getAttribute('title');
        if (title && title.trim()) return cleanStr(title);

        if (tag === 'input' && (role === 'button')) {
            if (el.value) return cleanStr(el.value);
        }

        const img = el.querySelector ? el.querySelector('img[alt]') : null;
        if (img && img.getAttribute('alt')) return cleanStr(img.getAttribute('alt'));

        if (tag !== 'select' && tag !== 'input' && tag !== 'textarea') {
            const txt = el.innerText || el.textContent;
            if (txt && txt.trim()) return cleanStr(txt);
        }

        if (tag === 'select' && el.options && el.selectedIndex >= 0) {
            const opt = el.options[el.selectedIndex];
            if (opt && opt.text) return cleanStr(opt.text);
        }

        return cleanStr(el.getAttribute('name') || el.id || '');
    }

    function walkElements(root, ownerDoc, offsetX, offsetY, inIframe, inShadow, seenSet, outList) {
        if (!root) return;
        const win = ownerDoc.defaultView || window;
        let nodes = [];
        try {
            nodes = Array.from(root.querySelectorAll(INTERACTIVE_SELECTOR));
        } catch (e) {
            nodes = [];
        }

        for (const el of nodes) {
            if (seenSet.has(el)) continue;
            seenSet.add(el);

            const tag = el.tagName.toLowerCase();
            if (tag === 'input' && (el.type || '').toLowerCase() === 'hidden') continue;
            if (el.hasAttribute('contenteditable') && el.getAttribute('contenteditable') === 'false') {
                if (!el.matches('a,button,input,textarea,select,[role],[onclick],label')) continue;
            }

            // Skip <label> if it wraps an interactive control (its text is captured on the control)
            if (tag === 'label') {
                const wrappedControl = el.querySelector('input, select, textarea, button');
                if (wrappedControl) continue;
                if (el.getAttribute('for')) {
                    const targetId = el.getAttribute('for');
                    if (ownerDoc.getElementById(targetId)) continue;
                }
            }

            const style = win.getComputedStyle(el);
            if (!style) continue;
            if (style.display === 'none' || style.visibility === 'hidden') continue;
            if (el.hidden || el.getAttribute('aria-hidden') === 'true') continue;

            const rect = el.getBoundingClientRect();
            if (rect.width <= 0 || rect.height <= 0) continue;

            const absLeft = rect.left + offsetX;
            const absRight = rect.right + offsetX;
            const absTop = rect.top + offsetY;
            const absBottom = rect.bottom + offsetY;

            // Skip off-screen-by-far elements (e.g. left: -9999px sr-only patterns)
            if (absRight < -200 || absLeft > vw + 500 || absBottom < -2000 || absTop > Math.max(20000, docHeight + 1000)) {
                continue;
            }

            const inViewport = (
                absBottom > 0 &&
                absTop < vh &&
                absRight > 0 &&
                absLeft < vw
            );

            const disabled = isDisabled(el);
            const opacity = parseFloat(style.opacity || '1');
            if (disabled && (opacity === 0 || !inViewport)) continue;
            if (opacity === 0 && tag !== 'input') continue;

            const role = getRole(el);
            const label = getLabel(el, ownerDoc, role);
            const href = tag === 'a' ? shortenHref(el.getAttribute('href')) : null;

            let value = null;
            let selectedLabel = null;
            let options = [];
            if (tag === 'input' || tag === 'textarea') {
                const t = (el.type || 'text').toLowerCase();
                if (t === 'password') {
                    value = el.value ? '***' : '';
                } else if (t !== 'checkbox' && t !== 'radio' && t !== 'submit' && t !== 'button') {
                    value = cleanStr(el.value || '', 60);
                }
            } else if (tag === 'select') {
                value = cleanStr(el.value || '', 60);
                if (el.options) {
                    if (el.selectedIndex >= 0 && el.options[el.selectedIndex]) {
                        selectedLabel = cleanStr(el.options[el.selectedIndex].text || '', 60);
                    }
                    for (const opt of Array.from(el.options).slice(0, 20)) {
                        const ov = (opt.value || '').trim();
                        const ot = cleanStr(opt.text || '', 40);
                        if (!ov && (!ot || ot.startsWith('--'))) continue;
                        options.push(ot || ov);
                    }
                }
            } else if (el.isContentEditable) {
                value = cleanStr(el.innerText || '', 60);
            }

            let checked = null;
            if (role === 'checkbox' || role === 'radio' || role === 'switch') {
                if (typeof el.checked === 'boolean') {
                    checked = el.checked;
                } else if (el.hasAttribute('aria-checked')) {
                    checked = el.getAttribute('aria-checked') === 'true';
                }
            }

            let selected = null;
            if (el.getAttribute('aria-selected') === 'true' || el.selected === true) {
                selected = true;
            }

            const required = Boolean(el.required || el.getAttribute('aria-required') === 'true');
            const autocomplete = cleanStr(el.getAttribute('autocomplete') || '', 40) || null;
            const inputType = tag === 'input'
                ? (el.getAttribute('type') || 'text').toLowerCase()
                : (tag === 'select' || tag === 'textarea' ? tag : null);
            const inForm = Boolean(el.closest && el.closest('form'));
            const buttonType = (tag === 'button' || (tag === 'input' && role === 'button'))
                ? (el.getAttribute('type') || '').toLowerCase() || (tag === 'button' && inForm ? 'submit' : '')
                : null;

            outList.push({
                el,
                tag,
                role,
                label,
                value,
                selected_label: selectedLabel,
                options,
                checked,
                selected,
                required,
                autocomplete,
                input_type: inputType,
                in_form: inForm,
                button_type: buttonType,
                disabled,
                in_viewport: inViewport,
                href,
                focused: el === deepActive,
                in_iframe: inIframe,
                in_shadow: inShadow,
                absTop,
                absLeft,
                area: rect.width * rect.height
            });
        }

        // Traverse open shadow roots
        const allNodes = root.querySelectorAll('*');
        for (const node of allNodes) {
            if (node.shadowRoot) {
                walkElements(node.shadowRoot, ownerDoc, offsetX, offsetY, inIframe, true, seenSet, outList);
            }
        }
    }

    const candidates = [];
    const seen = new Set();
    for (const d of docs) {
        walkElements(d.doc, d.doc, d.offsetX, d.offsetY, d.inIframe, false, seen, candidates);
    }

    // Deduplicate identical nested elements (e.g. a link wrapping a button with same label/area)
    const deduped = [];
    for (let i = 0; i < candidates.length; i++) {
        const cur = candidates[i];
        let shadowedByChild = false;
        for (let j = 0; j < candidates.length; j++) {
            if (i === j) continue;
            const other = candidates[j];
            if (cur.el.contains(other.el) && cur.el !== other.el) {
                if (cur.label && other.label && cur.label === other.label) {
                    shadowedByChild = true;
                    break;
                }
            }
        }
        if (!shadowedByChild) {
            deduped.push(cur);
        }
    }

    // Rank: viewport elements first, then nearby elements by top coordinate
    deduped.sort((a, b) => {
        if (a.in_viewport !== b.in_viewport) {
            return a.in_viewport ? -1 : 1;
        }
        const distA = a.in_viewport ? a.absTop : Math.abs(a.absTop);
        const distB = b.in_viewport ? b.absTop : Math.abs(b.absTop);
        if (Math.abs(distA - distB) > 4) return distA - distB;
        return a.absLeft - b.absLeft;
    });

    const totalCount = deduped.length;
    const kept = deduped.slice(0, maxElements);
    const truncatedCount = Math.max(0, totalCount - kept.length);

    const elements = [];
    let focusId = null;
    for (let idx = 0; idx < kept.length; idx++) {
        const item = kept[idx];
        const id = idx + 1;
        item.el.setAttribute('data-spark-id', String(id));
        if (item.focused) focusId = id;
        elements.push({
            id,
            tag: item.tag,
            role: item.role,
            label: item.label,
            value: item.value,
            selected_label: item.selected_label,
            options: item.options,
            checked: item.checked,
            selected: item.selected,
            required: item.required,
            autocomplete: item.autocomplete,
            input_type: item.input_type,
            in_form: item.in_form,
            button_type: item.button_type,
            disabled: item.disabled,
            in_viewport: item.in_viewport,
            href: item.href,
            focused: item.focused,
            in_iframe: item.in_iframe,
            in_shadow: item.in_shadow
        });
    }

    // Detect open dialogs/modals
    const dialogs = [];
    const dialogNodes = document.querySelectorAll('dialog[open], [role="dialog"], [role="alertdialog"], [aria-modal="true"]');
    for (const dlg of dialogNodes) {
        const st = window.getComputedStyle(dlg);
        const r = dlg.getBoundingClientRect();
        if (st && st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0) {
            const heading = dlg.querySelector('h1,h2,h3,[role="heading"]');
            const label = cleanStr(
                dlg.getAttribute('aria-label') ||
                (heading ? heading.innerText : '') ||
                dlg.innerText ||
                'Modal dialog',
                60
            );
            dialogs.push(label);
        }
    }

    // Detect open dropdown menus / listboxes
    const openMenus = [];
    const menuNodes = document.querySelectorAll('[role="menu"], [role="listbox"], [aria-expanded="true"]');
    for (const m of menuNodes) {
        const st = window.getComputedStyle(m);
        const r = m.getBoundingClientRect();
        if (st && st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0) {
            const lbl = cleanStr(m.getAttribute('aria-label') || m.innerText || 'Open menu', 50);
            if (lbl) openMenus.push(lbl);
        }
    }

    // Detect iframes
    const iframes = [];
    const iframeNodes = document.querySelectorAll('iframe');
    for (const f of iframeNodes) {
        const r = f.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) {
            const label = cleanStr(f.getAttribute('title') || f.getAttribute('name') || f.getAttribute('src') || 'iframe', 60);
            iframes.push(label);
        }
    }

    // Scroll status
    const maxScroll = Math.max(0, docHeight - vh);
    const scrollY = window.scrollY || window.pageYOffset || 0;
    const scrollPercent = maxScroll > 0 ? Math.min(100, Math.round((scrollY / maxScroll) * 100)) : 0;
    const moreBelow = maxScroll > 0 && (scrollY + vh) < (docHeight - 10);

    // Visible text summary
    let rawText = document.body ? (document.body.innerText || '') : '';
    rawText = rawText.replace(/\s+/g, ' ').trim();
    if (rawText.length > maxTextChars) {
        rawText = rawText.slice(0, maxTextChars - 3) + '...';
    }

    return {
        title: document.title || '',
        url: window.location.href || '',
        focus_id: focusId,
        elements,
        total_elements: totalCount,
        truncated_count: truncatedCount,
        dialogs,
        open_menus: openMenus,
        iframes,
        visible_text: rawText,
        scroll_percent: scrollPercent,
        more_below: moreBelow
    };
}
"""


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count (~4 characters per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class SnapshotElement(BaseModel):
    """Metadata for a single interactive element discovered in a snapshot."""

    id: int
    tag: str
    role: str
    label: str = ""
    value: Optional[str] = None
    selected_label: Optional[str] = None
    options: list[str] = Field(default_factory=list)
    checked: Optional[bool] = None
    selected: Optional[bool] = None
    required: bool = False
    autocomplete: Optional[str] = None
    input_type: Optional[str] = None
    in_form: bool = False
    button_type: Optional[str] = None
    disabled: bool = False
    in_viewport: bool = True
    href: Optional[str] = None
    focused: bool = False
    in_iframe: bool = False
    in_shadow: bool = False


class Snapshot(BaseModel):
    """Structured compact representation of the current browser page state."""

    title: str = ""
    url: str = ""
    focus_id: Optional[int] = None
    elements: list[SnapshotElement] = Field(default_factory=list)
    total_elements: int = 0
    truncated_count: int = 0
    dialogs: list[str] = Field(default_factory=list)
    open_menus: list[str] = Field(default_factory=list)
    iframes: list[str] = Field(default_factory=list)
    visible_text: str = ""
    scroll_percent: int = 0
    more_below: bool = False
    screenshot_jpeg: Optional[bytes] = Field(default=None, exclude=True)

    @property
    def element_ids(self) -> set[int]:
        """Return the set of valid interactive element IDs in this snapshot."""
        return {el.id for el in self.elements}

    @property
    def content_hash(self) -> str:
        """Compute a short deterministic hash of page URL, title, elements, and text."""
        h = hashlib.sha256()
        h.update(self.url.encode("utf-8", errors="replace"))
        h.update(self.title.encode("utf-8", errors="replace"))
        h.update(self.visible_text.encode("utf-8", errors="replace"))
        for el in self.elements:
            h.update(f"{el.id}:{el.role}:{el.label}:{el.value}:{el.checked}".encode("utf-8"))
        return h.hexdigest()[:16]

    def get_element(self, element_id: int) -> Optional[SnapshotElement]:
        """Lookup a SnapshotElement by its numeric ID."""
        for el in self.elements:
            if el.id == element_id:
                return el
        return None

    def get_form_fields(self) -> list[SnapshotElement]:
        """Return interactive form field elements, preferring elements inside a <form>."""
        field_roles = ("textbox", "select", "combobox", "checkbox", "radio", "switch")
        in_form_fields = [
            el for el in self.elements if el.in_form and el.role in field_roles
        ]
        if in_form_fields:
            return in_form_fields
        return [el for el in self.elements if el.role in field_roles]

    @staticmethod
    def is_element_filled(el: SnapshotElement) -> bool:
        """Return True when a form field currently has a non-empty or checked value."""
        if el.role in ("checkbox", "radio", "switch"):
            return el.checked is True
        if el.role in ("textbox", "select", "combobox"):
            return bool((el.value or "").strip())
        return False

    def find_submit_button(self) -> Optional[SnapshotElement]:
        """Find the most likely submit button in the form or page."""
        for el in self.elements:
            if el.in_form and (el.button_type == "submit" or "submit" in el.label.lower()):
                return el
        for el in self.elements:
            if el.role == "button" and (
                el.button_type == "submit" or "submit" in el.label.lower()
            ):
                return el
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the snapshot."""
        return self.model_dump()

    def to_prompt(self, max_prompt_chars: int = 5600) -> str:
        """Render a compact, token-budgeted text prompt for small local models."""
        lines: list[str] = []
        title_part = self.title.strip() or "(untitled)"
        lines.append(f"PAGE: {title_part} | {self.url}")

        if self.dialogs:
            lines.append("DIALOGS: " + " | ".join(self.dialogs[:3]))
        if self.open_menus:
            lines.append("MENUS: " + " | ".join(self.open_menus[:3]))
        if self.iframes:
            lines.append("IFRAMES: " + " | ".join(self.iframes[:3]))

        if self.focus_id is not None:
            focused_el = self.get_element(self.focus_id)
            if focused_el is not None:
                lines.append(
                    f'FOCUS: [{focused_el.id}] {focused_el.role} "{focused_el.label}"'
                )

        form_fields = self.get_form_fields()
        if form_fields and (any(el.in_form for el in form_fields) or len(form_fields) >= 2):
            filled_count = sum(1 for el in form_fields if self.is_element_filled(el))
            submit_btn = self.find_submit_button()
            status_line = f"FORM STATUS: {filled_count} of {len(form_fields)} fields filled"
            if submit_btn is not None:
                status_line += f"; submit button is [{submit_btn.id}]"
            lines.append(status_line)

        lines.append("ELEMENTS:")
        if not self.elements:
            lines.append("(none)")
        else:
            for el in self.elements:
                parts = [f"[{el.id}]", el.role]
                if el.label:
                    parts.append(f'"{el.label}"')
                if el.value is not None and el.role in ("textbox", "select", "combobox"):
                    parts.append(f'value="{el.value}"')
                if el.options and len(el.options) <= 8:
                    parts.append("options=[" + ", ".join(el.options) + "]")
                if el.checked is not None:
                    parts.append(f"checked={'true' if el.checked else 'false'}")
                if el.selected:
                    parts.append("selected=true")
                if el.disabled:
                    parts.append("disabled")
                if el.href:
                    parts.append(f"href={el.href}")
                if self.is_element_filled(el):
                    parts.append("✓filled")
                elif el.required and el.role in ("textbox", "select", "combobox", "checkbox"):
                    parts.append("⚠empty")
                lines.append(" ".join(parts))

        if self.truncated_count > 0:
            lines.append(f"... {self.truncated_count} more below, scroll to see")

        scroll_note = " (more content below)" if self.more_below else ""
        scroll_line = f"SCROLL: {self.scroll_percent}%{scroll_note}"

        # Fit visible_text inside max_prompt_chars budget (< ~1500 tokens), wrapped in <page> delimiters
        header_and_elements = "\n".join(lines)
        remaining = max_prompt_chars - len(header_and_elements) - len(scroll_line) - 32
        if self.visible_text and remaining > 40:
            trimmed_text = self.visible_text
            if len(trimmed_text) > remaining:
                trimmed_text = trimmed_text[: remaining - 3] + "..."
            lines.append(f"<page>\nTEXT: {trimmed_text}\n</page>")

        lines.append(scroll_line)
        return "\n".join(lines)


def _downscale_png_to_jpeg(png_bytes: bytes, max_width: int = 1024) -> bytes:
    """Convert PNG screenshot bytes to a JPEG downscaled to at most max_width pixels wide."""
    with Image.open(BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            ratio = max_width / float(rgb.width)
            new_height = max(1, int(round(rgb.height * ratio)))
            rgb = rgb.resize((max_width, new_height), Image.Resampling.LANCZOS)
        out = BytesIO()
        rgb.save(out, format="JPEG", quality=80, optimize=True)
        return out.getvalue()


async def take_snapshot(
    page: Page,
    max_elements: int = 60,
    max_text_chars: int = 1500,
    include_screenshot: bool = False,
) -> Snapshot:
    """Capture a compact, ID-tagged DOM snapshot of the current Playwright page.

    Args:
        page: Active Playwright Page.
        max_elements: Maximum interactive elements to retain (viewport-first).
        max_text_chars: Maximum characters of visible page text summary.
        include_screenshot: If True, also capture a downscaled <=1024px wide JPEG.

    Returns:
        Populated Snapshot instance.
    """
    try:
        raw_data = await page.evaluate(
            SNAPSHOT_JS,
            {"maxElements": max_elements, "maxTextChars": max_text_chars},
        )
    except Exception as exc:
        if "execution context was destroyed" not in str(exc).lower():
            raise
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        await asyncio.sleep(0.25)
        raw_data = await page.evaluate(
            SNAPSHOT_JS,
            {"maxElements": max_elements, "maxTextChars": max_text_chars},
        )

    elements = [SnapshotElement(**item) for item in raw_data.get("elements", [])]
    jpeg_bytes: Optional[bytes] = None
    if include_screenshot:
        png_bytes = await page.screenshot(type="png", full_page=False)
        jpeg_bytes = _downscale_png_to_jpeg(png_bytes, max_width=1024)

    return Snapshot(
        title=raw_data.get("title", ""),
        url=raw_data.get("url", page.url),
        focus_id=raw_data.get("focus_id"),
        elements=elements,
        total_elements=raw_data.get("total_elements", len(elements)),
        truncated_count=raw_data.get("truncated_count", 0),
        dialogs=raw_data.get("dialogs", []),
        open_menus=raw_data.get("open_menus", []),
        iframes=raw_data.get("iframes", []),
        visible_text=raw_data.get("visible_text", ""),
        scroll_percent=raw_data.get("scroll_percent", 0),
        more_below=raw_data.get("more_below", False),
        screenshot_jpeg=jpeg_bytes,
    )
