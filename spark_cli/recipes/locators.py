"""Resilient semantic locator helpers for deterministic recipe execution."""

from __future__ import annotations

import re
from typing import Any, Optional, Union
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from playwright.async_api import Locator, Page

from spark_cli.browser.errors import SparkBrowserError


def force_english_url(url: str) -> str:
    """Append or set ``hl=en`` on Google URLs so UI labels stay English; pass others through."""
    cleaned = (url or "").strip()
    if not cleaned:
        return cleaned
    try:
        parsed = urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if host == "google.com" or host.endswith(".google.com") or ".google." in host:
            pairs = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k.lower() != "hl"]
            pairs.append(("hl", "en"))
            return urlunparse(parsed._replace(query=urlencode(pairs)))
    except Exception:
        pass
    return cleaned


def _ci_pattern(value: str, exact: bool = False) -> re.Pattern[str]:
    """Build a case-insensitive regex pattern for Playwright semantic locators."""
    escaped = re.escape(value.strip())
    if exact:
        return re.compile(rf"^\s*{escaped}\s*$", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


async def find_by_role_and_name(
    page: Page,
    role: str,
    name: str,
    exact: bool = False,
) -> Locator:
    """Find a visible element matching ARIA role and accessible name (case-insensitive)."""
    pat = _ci_pattern(name, exact=exact)
    loc = page.get_by_role(role, name=pat).first  # type: ignore[arg-type]
    if await loc.count() > 0:
        return loc
    for frame in page.frames:
        if frame == page.main_frame:
            continue
        floc = frame.get_by_role(role, name=pat).first  # type: ignore[arg-type]
        if await floc.count() > 0:
            return floc
    raise SparkBrowserError(f"Element not found by role={role!r}, name={name!r}.")


async def find_by_text(
    page: Page,
    text: str,
    exact: bool = False,
) -> Locator:
    """Find an element by visible text (case-insensitive)."""
    pat = _ci_pattern(text, exact=exact)
    loc = page.get_by_text(pat).first
    if await loc.count() > 0:
        return loc
    for frame in page.frames:
        if frame == page.main_frame:
            continue
        floc = frame.get_by_text(pat).first
        if await floc.count() > 0:
            return floc
    raise SparkBrowserError(f"Element not found by text={text!r}.")


async def find_by_placeholder(
    page: Page,
    placeholder: str,
    exact: bool = False,
) -> Locator:
    """Find an input/textarea by placeholder text (case-insensitive)."""
    pat = _ci_pattern(placeholder, exact=exact)
    loc = page.get_by_placeholder(pat).first
    if await loc.count() > 0:
        return loc
    for frame in page.frames:
        if frame == page.main_frame:
            continue
        floc = frame.get_by_placeholder(pat).first
        if await floc.count() > 0:
            return floc
    raise SparkBrowserError(f"Element not found by placeholder={placeholder!r}.")


async def find_by_label(
    page: Page,
    label: str,
    exact: bool = False,
) -> Locator:
    """Find an element by <label> association or aria-label attribute (case-insensitive)."""
    pat = _ci_pattern(label, exact=exact)
    loc = page.get_by_label(pat).first
    if await loc.count() > 0:
        return loc

    # Fallback: match aria-label directly across frames
    candidates = await page.locator("[aria-label]").all()
    for cand in candidates:
        try:
            aria = (await cand.get_attribute("aria-label")) or ""
            if pat.search(aria):
                return cand
        except Exception:
            continue

    for frame in page.frames:
        if frame == page.main_frame:
            continue
        floc = frame.get_by_label(pat).first
        if await floc.count() > 0:
            return floc

    raise SparkBrowserError(f"Element not found by label/aria-label={label!r}.")


async def resolve_locator(
    page: Page,
    spec: Union[str, dict[str, Any]],
) -> Locator:
    """Resolve a declarative semantic locator dict or string without auto-generated classes.

    Accepted dict keys: ``role`` + ``name``, ``label``, ``placeholder``, ``text``,
    or explicit semantic ``selector`` (e.g. ``input[name=email]``).
    """
    if isinstance(spec, str):
        cleaned = spec.strip()
        # Try explicit non-class CSS selectors like [aria-label=...] or #id first if clearly selector syntax
        if cleaned.startswith(("#", "[")):
            direct = page.locator(cleaned).first
            if await direct.count() > 0:
                return direct
        for finder in (find_by_label, find_by_placeholder, find_by_text):
            try:
                return await finder(page, cleaned)
            except SparkBrowserError:
                continue
        direct = page.locator(cleaned).first
        if await direct.count() > 0:
            return direct
        raise SparkBrowserError(f"Could not locate element for '{cleaned}'.")

    role: Optional[str] = spec.get("role")
    name: Optional[str] = spec.get("name")
    label: Optional[str] = spec.get("label")
    placeholder: Optional[str] = spec.get("placeholder")
    text: Optional[str] = spec.get("text")
    selector: Optional[str] = spec.get("selector")
    exact: bool = bool(spec.get("exact", False))

    if role and name:
        return await find_by_role_and_name(page, role, name, exact=exact)
    if label:
        return await find_by_label(page, label, exact=exact)
    if placeholder:
        return await find_by_placeholder(page, placeholder, exact=exact)
    if text:
        return await find_by_text(page, text, exact=exact)
    if role:
        loc = page.get_by_role(role).first  # type: ignore[arg-type]
        if await loc.count() > 0:
            return loc
        raise SparkBrowserError(f"Element not found for role={role!r}.")
    if selector:
        loc = page.locator(selector).first
        if await loc.count() > 0:
            return loc
        raise SparkBrowserError(f"Element not found for selector={selector!r}.")

    raise SparkBrowserError(f"Empty or unsupported locator spec: {spec!r}")
