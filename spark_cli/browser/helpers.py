"""Reliable browser interaction helpers for Spark CLI.

Provides URL-normalized navigation, retrying element actions with automatic
scroll-into-view, DOM stability waiting, screenshots, downloads, uploads,
and page metadata retrieval. Every helper raises ``SparkBrowserError`` with
a human-readable message on failure.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional, Sequence, TypeVar, Union

from playwright.async_api import Locator, Page, TimeoutError as PlaywrightTimeoutError

from spark_cli.browser.errors import SparkBrowserError

if TYPE_CHECKING:
    from spark_cli.browser.session import BrowserSession

T = TypeVar("T")
BrowserTarget = Union["BrowserSession", Page]


def _resolve_page_and_downloads(
    target: BrowserTarget,
) -> tuple[Page, Path]:
    """Extract the active Playwright Page and default downloads directory."""
    if hasattr(target, "page") and hasattr(target, "downloads_dir"):
        return target.page, Path(target.downloads_dir)  # type: ignore[union-attr]
    return target, Path("./downloads")  # type: ignore[return-value]


def _resolve_locator(page: Page, selector_or_locator: Union[str, Locator]) -> Locator:
    """Return a Playwright Locator from a selector string or existing Locator."""
    if isinstance(selector_or_locator, str):
        return page.locator(selector_or_locator).first
    return selector_or_locator


def normalize_url(url: str) -> str:
    """Normalize a URL by prepending 'https://' if no scheme is present."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise SparkBrowserError("URL cannot be empty.")
    if cleaned.startswith(("http://", "https://", "file://", "about:", "data:")):
        return cleaned
    return f"https://{cleaned}"


async def _with_retry(
    action_desc: str,
    fn: Callable[[], Awaitable[T]],
    retries: int = 3,
    delay: float = 0.35,
) -> T:
    """Execute an async browser action up to ``retries`` times before raising SparkBrowserError."""
    attempts = max(1, retries)
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except SparkBrowserError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                await asyncio.sleep(delay)

    raise SparkBrowserError(
        f"{action_desc} failed after {attempts} attempt(s): {last_exc}"
    ) from last_exc


async def goto(target: BrowserTarget, url: str, timeout: int = 30_000) -> str:
    """Navigate to ``url`` with normalization, 30s timeout, and smart waiting.

    Waits for ``domcontentloaded`` first, then performs a short bounded
    ``networkidle`` wait (up to 3s) that never blocks forever on streaming pages.
    """
    if hasattr(target, "current_page"):
        page = await target.current_page(navigate_fallback=False)  # type: ignore[union-attr]
    else:
        page, _ = _resolve_page_and_downloads(target)
    normalized = normalize_url(url)
    try:
        await page.goto(normalized, wait_until="domcontentloaded", timeout=timeout)
        try:
            await page.wait_for_load_state("networkidle", timeout=3_000)
        except PlaywrightTimeoutError:
            pass
        if hasattr(target, "_last_known_url") and (page.url or "").startswith(("http://", "https://")):
            setattr(target, "_last_known_url", page.url)
        return page.url
    except Exception as exc:
        raise SparkBrowserError(
            f"Could not navigate to '{normalized}': {exc}"
        ) from exc


async def click(
    target: BrowserTarget,
    selector: Union[str, Locator],
    timeout: int = 10_000,
    retries: int = 3,
) -> None:
    """Scroll an element into view and click it with up to 3 retries."""
    page, _ = _resolve_page_and_downloads(target)

    async def _do_click() -> None:
        locator = _resolve_locator(page, selector)
        await locator.wait_for(state="visible", timeout=timeout)
        await locator.scroll_into_view_if_needed(timeout=timeout)
        await locator.click(timeout=timeout)

    await _with_retry(f"Click on '{selector}'", _do_click, retries=retries)


async def type_text(
    target: BrowserTarget,
    selector: Union[str, Locator],
    text: str,
    clear: bool = True,
    timeout: int = 10_000,
    retries: int = 3,
) -> None:
    """Scroll an input element into view and enter text with up to 3 retries."""
    page, _ = _resolve_page_and_downloads(target)

    async def _do_type() -> None:
        locator = _resolve_locator(page, selector)
        await locator.wait_for(state="visible", timeout=timeout)
        await locator.scroll_into_view_if_needed(timeout=timeout)
        if clear:
            await locator.fill(text, timeout=timeout)
        else:
            await locator.click(timeout=timeout)
            await locator.press_sequentially(text, timeout=timeout)

    await _with_retry(f"Type text into '{selector}'", _do_type, retries=retries)


async def select_option(
    target: BrowserTarget,
    selector: Union[str, Locator],
    value: Union[str, list[str]],
    timeout: int = 10_000,
    retries: int = 3,
) -> list[str]:
    """Scroll a <select> element into view and select by value or label."""
    page, _ = _resolve_page_and_downloads(target)

    async def _do_select() -> list[str]:
        locator = _resolve_locator(page, selector)
        await locator.wait_for(state="attached", timeout=timeout)
        await locator.scroll_into_view_if_needed(timeout=timeout)
        try:
            selected = await locator.select_option(value, timeout=timeout)
            if selected:
                return selected
        except Exception:
            if not isinstance(value, str):
                raise
        if isinstance(value, str):
            selected = await locator.select_option(label=value, timeout=timeout)
            if selected:
                return selected
        raise SparkBrowserError(
            f"Option '{value}' was not found in select element '{selector}'."
        )

    return await _with_retry(
        f"Select '{value}' on '{selector}'", _do_select, retries=retries
    )


async def press_key(
    target: BrowserTarget,
    key: str,
    selector: Optional[Union[str, Locator]] = None,
    timeout: int = 10_000,
    retries: int = 3,
) -> None:
    """Press a keyboard key globally or on a specific element."""
    page, _ = _resolve_page_and_downloads(target)

    async def _do_press() -> None:
        if selector is not None:
            locator = _resolve_locator(page, selector)
            await locator.wait_for(state="visible", timeout=timeout)
            await locator.scroll_into_view_if_needed(timeout=timeout)
            await locator.press(key, timeout=timeout)
        else:
            await page.keyboard.press(key)

    await _with_retry(f"Press key '{key}'", _do_press, retries=retries)


async def scroll(
    target: BrowserTarget,
    direction: str = "down",
    amount: int = 500,
    selector: Optional[Union[str, Locator]] = None,
    timeout: int = 10_000,
    retries: int = 3,
) -> None:
    """Scroll the page up, down, top, bottom, or to a specific element."""
    page, _ = _resolve_page_and_downloads(target)
    dir_lower = direction.strip().lower()

    async def _do_scroll() -> None:
        if selector is not None or dir_lower == "to":
            if selector is None:
                raise SparkBrowserError("scroll(direction='to') requires a selector.")
            locator = _resolve_locator(page, selector)
            await locator.wait_for(state="attached", timeout=timeout)
            await locator.scroll_into_view_if_needed(timeout=timeout)
            return

        if dir_lower == "up":
            await page.evaluate("(dy) => window.scrollBy(0, -dy)", abs(amount))
        elif dir_lower == "down":
            await page.evaluate("(dy) => window.scrollBy(0, dy)", abs(amount))
        elif dir_lower == "top":
            await page.evaluate("() => window.scrollTo(0, 0)")
        elif dir_lower == "bottom":
            await page.evaluate(
                "() => window.scrollTo(0, document.documentElement.scrollHeight)"
            )
        else:
            raise SparkBrowserError(
                f"Invalid scroll direction '{direction}'. "
                "Use 'up', 'down', 'top', 'bottom', or pass a selector."
            )

    await _with_retry(f"Scroll ({direction})", _do_scroll, retries=retries)


async def wait_for_stable(
    target: BrowserTarget,
    quiet_ms: int = 500,
    max_wait_ms: int = 5_000,
) -> None:
    """Wait until DOM stops mutating for ``quiet_ms`` (bounded by ``max_wait_ms``)."""
    page, _ = _resolve_page_and_downloads(target)
    script = """
    ({ quietMs, maxWaitMs }) => new Promise((resolve) => {
        const root = document.documentElement || document.body;
        if (!root) {
            resolve();
            return;
        }
        let quietTimer = null;
        let maxTimer = null;
        const finish = () => {
            if (quietTimer) clearTimeout(quietTimer);
            if (maxTimer) clearTimeout(maxTimer);
            observer.disconnect();
            resolve();
        };
        const resetQuiet = () => {
            if (quietTimer) clearTimeout(quietTimer);
            quietTimer = setTimeout(finish, quietMs);
        };
        const observer = new MutationObserver(resetQuiet);
        observer.observe(root, {
            childList: true,
            subtree: true,
            attributes: true,
            characterData: true
        });
        maxTimer = setTimeout(finish, maxWaitMs);
        resetQuiet();
    })
    """
    try:
        await page.evaluate(script, {"quietMs": quiet_ms, "maxWaitMs": max_wait_ms})
    except Exception as exc:
        raise SparkBrowserError(f"Failed while waiting for DOM stability: {exc}") from exc


async def screenshot(
    target: BrowserTarget,
    path: Optional[Union[Path, str]] = None,
    full_page: bool = False,
) -> Union[bytes, Path]:
    """Capture a screenshot to a file Path (if ``path`` given) or return PNG bytes."""
    page, _ = _resolve_page_and_downloads(target)
    try:
        if path is not None:
            dest = Path(path).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(dest), full_page=full_page)
            return dest
        return await page.screenshot(full_page=full_page)
    except Exception as exc:
        raise SparkBrowserError(f"Failed to capture screenshot: {exc}") from exc


async def download(
    target: BrowserTarget,
    selector_or_action: Union[str, Locator, Callable[[Page], Awaitable[Any]]],
    dest_dir: Optional[Union[Path, str]] = None,
    timeout: int = 30_000,
    allowed_roots: Optional[Sequence[Union[Path, str]]] = None,
) -> Path:
    """Trigger a file download, save it to ``dest_dir`` (default ./downloads), and return path."""
    from spark_cli.safety.paths import check_path

    page, default_dir = _resolve_page_and_downloads(target)
    target_dir = Path(dest_dir).expanduser() if dest_dir is not None else default_dir
    extra_roots: list[Union[Path, str]] = list(allowed_roots or ())
    if dest_dir is None or Path(dest_dir).expanduser().resolve() == default_dir.expanduser().resolve():
        extra_roots.append(default_dir)

    try:
        safe_dir = check_path(target_dir, mode="write", extra_allowed_roots=extra_roots)
    except PermissionError as exc:
        raise SparkBrowserError(str(exc)) from exc

    safe_dir.mkdir(parents=True, exist_ok=True)

    # Fast-path safe HTTP download for explicit <a href="..." download="..."> links
    # avoids headless system Chrome closing the persistent context on UI downloads.
    if not callable(selector_or_action):
        try:
            locator = _resolve_locator(page, selector_or_action)
            meta = await locator.evaluate(
                """el => el ? {
                    tag: (el.tagName || '').toLowerCase(),
                    href: el.getAttribute('href') || '',
                    dl: el.getAttribute('download')
                } : null"""
            )
            href = str((meta or {}).get("href") or "").strip()
            dl_attr = (meta or {}).get("dl")
            if (
                meta
                and meta.get("tag") == "a"
                and href
                and not href.lower().startswith(("javascript:", "mailto:", "tel:", "#"))
                and (dl_attr is not None or "/download" in href.lower())
            ):
                from urllib.parse import urljoin, urlparse
                import re as _re
                from spark_cli.classroom.downloader import is_executable_bytes, is_executable_filename

                abs_url = urljoin(page.url or "", href)
                resp = await page.context.request.get(abs_url)
                if resp.ok:
                    body = await resp.body()
                    cd_hdr = resp.headers.get("content-disposition") or ""
                    m_cd = _re.search(r'filename="?([^";\n]+)"?', cd_hdr, _re.I)
                    raw_name = (
                        (m_cd.group(1).strip() if m_cd else "")
                        or (str(dl_attr).strip() if dl_attr else "")
                        or Path(urlparse(abs_url).path).name
                        or "download.bin"
                    )
                    filename = Path(raw_name).name
                    if is_executable_filename(filename) or is_executable_bytes(body):
                        raise SparkBrowserError(f"Blocked executable download: {filename}")
                    dest_path = check_path(
                        safe_dir / filename,
                        mode="write",
                        extra_allowed_roots=extra_roots,
                    )
                    dest_path.write_bytes(body)
                    return dest_path
        except SparkBrowserError:
            raise
        except Exception:
            pass

    try:
        async with page.expect_download(timeout=timeout) as dl_info:
            if callable(selector_or_action):
                await selector_or_action(page)
            else:
                locator = _resolve_locator(page, selector_or_action)
                await locator.wait_for(state="visible", timeout=timeout)
                await locator.scroll_into_view_if_needed(timeout=timeout)
                await locator.click(timeout=timeout)

        dl = await dl_info.value
        filename = Path(dl.suggested_filename or "download.bin").name
        dest_path = check_path(
            safe_dir / filename,
            mode="write",
            extra_allowed_roots=extra_roots,
        )
        from spark_cli.browser.session import save_download_safely

        await save_download_safely(dl, dest_path)
        return dest_path
    except Exception as exc:
        raise SparkBrowserError(f"Download failed: {exc}") from exc


async def upload_file(
    target: BrowserTarget,
    selector: Union[str, Locator],
    file_path: Union[Path, str],
    timeout: int = 10_000,
    allowed_roots: Optional[Sequence[Union[Path, str]]] = None,
) -> Path:
    """Upload a local file to a file <input> element after enforcing path allowlist checks."""
    from spark_cli.safety.paths import check_path

    page, _ = _resolve_page_and_downloads(target)
    try:
        resolved = check_path(file_path, mode="read", extra_allowed_roots=allowed_roots)
    except PermissionError as exc:
        raise SparkBrowserError(str(exc)) from exc

    if not resolved.exists() or not resolved.is_file():
        raise SparkBrowserError(f"Upload file does not exist: {file_path}")

    try:
        locator = _resolve_locator(page, selector)
        await locator.wait_for(state="attached", timeout=timeout)
        await locator.scroll_into_view_if_needed(timeout=timeout)
        await locator.set_input_files(str(resolved), timeout=timeout)
        return resolved
    except Exception as exc:
        raise SparkBrowserError(
            f"Failed to upload file '{resolved}' to '{selector}': {exc}"
        ) from exc


async def get_page_info(target: BrowserTarget) -> dict[str, Any]:
    """Return a dict containing current URL, title, and viewport size."""
    page, _ = _resolve_page_and_downloads(target)
    try:
        title = await page.title()
        return {
            "url": page.url,
            "title": title,
            "viewport": page.viewport_size,
        }
    except Exception as exc:
        raise SparkBrowserError(f"Failed to inspect page info: {exc}") from exc
