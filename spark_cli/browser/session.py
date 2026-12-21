"""Async Playwright browser session management for Spark CLI.

Provides ``BrowserSession`` with persistent named profiles, system Chrome /
bundled Chromium selection, lightweight flags for 6 GB RAM systems, automatic
popup/tab following, and clean shutdown.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Union

from playwright.async_api import (
    BrowserContext,
    Download,
    Error as PlaywrightError,
    Page,
    Playwright,
    Route,
    async_playwright,
)

from spark_cli.browser.errors import SparkBrowserError
from spark_cli.config import (
    SparkConfig,
    ensure_spark_home,
    get_spark_home,
    load_config,
    parse_viewport,
)

LIGHTWEIGHT_ARGS: tuple[str, ...] = (
    "--disable-extensions",
    "--disable-background-networking",
    "--no-first-run",
)

HEAVY_RESOURCE_TYPES: frozenset[str] = frozenset({"image", "media", "font"})


def is_closed_page_error(exc: Exception) -> bool:
    """Return True when an exception reflects a closed/replaced Playwright tab or context."""
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "no open browser tab",
            "target page, context or browser has been closed",
            "page has been closed",
            "context or browser has been closed",
            "execution context was destroyed",
            "frame was detached",
        )
    )


async def save_download_safely(download: Any, dest_path: Path) -> Path:
    """Save a Playwright Download cleanly via ``download.path()`` first to avoid persistent-context save_as crashes."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        src_raw = await download.path()
        if src_raw:
            src = Path(str(src_raw))
            if src.is_file() and src.stat().st_size > 0:
                if src.resolve() != dest_path.resolve():
                    shutil.copy2(src, dest_path)
                    try:
                        src.unlink()
                    except OSError:
                        pass
                return dest_path
    except Exception:
        pass
    await download.save_as(str(dest_path))
    return dest_path


def find_system_chrome() -> Optional[str]:
    """Return the path to an installed Google Chrome binary, or None if not found."""
    for candidate in ("google-chrome", "google-chrome-stable"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    for static_path in (
        "/usr/bin/google-chrome",
        "/opt/google/chrome/chrome",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if Path(static_path).exists():
            return static_path

    return None


def is_system_chrome_installed() -> bool:
    """Return True if Google Chrome is installed on the host."""
    return find_system_chrome() is not None


def _check_profile_lock(profile_dir: Path, profile_name: str) -> None:
    """Raise SparkBrowserError if an active Chrome process holds SingletonLock."""
    lock_path = profile_dir / "SingletonLock"
    if not lock_path.is_symlink():
        return
    try:
        target = os.readlink(lock_path)
    except OSError:
        return

    if "-" in target:
        pid_part = target.rsplit("-", 1)[-1]
        if pid_part.isdigit():
            pid = int(pid_part)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                pass
            raise SparkBrowserError(
                f"Browser profile '{profile_name}' is already in use (PID {pid}). "
                f"Close the other browser window or run with '--profile <other_name>'."
            )


class BrowserSession:
    """Async Playwright browser session with persistent profile and tab tracking.

    Example:
        async with BrowserSession(profile="default", headless=False) as b:
            await b.goto("https://example.com")
    """

    def __init__(
        self,
        profile: Optional[str] = None,
        headless: Optional[bool] = None,
        channel: Optional[str] = None,
        viewport: Optional[tuple[int, int]] = None,
        lite: Optional[bool] = None,
        downloads_dir: Optional[Union[Path, str]] = None,
        config: Optional[SparkConfig] = None,
    ) -> None:
        """Configure a BrowserSession instance.

        Args:
            profile: Named profile under ~/.spark/profiles/<profile>/.
            headless: Override headless mode (defaults to config.headless).
            channel: Browser channel ('auto', 'chrome', 'chromium').
            viewport: Tuple (width, height). Defaults to config.viewport (1280x800).
            lite: Block heavy media (images, fonts, media) when True.
            downloads_dir: Directory to store downloaded files (defaults to ./downloads).
            config: Optional pre-loaded SparkConfig.
        """
        self.config = config or load_config()
        ensure_spark_home()

        self.profile = profile or self.config.profile
        self.headless = self.config.headless if headless is None else headless
        self.channel = (channel or self.config.browser_channel or "auto").lower()
        self.viewport = viewport or parse_viewport(self.config.viewport)
        self.lite = self.config.lite_mode if lite is None else lite
        self.downloads_dir = Path(
            downloads_dir if downloads_dir is not None else self.config.downloads_dir
        ).expanduser()

        self.profile_dir = get_spark_home() / "profiles" / self.profile
        self._playwright: Optional[Playwright] = None
        self._context: Optional[BrowserContext] = None
        self._current_page: Optional[Page] = None
        self._last_known_url: Optional[str] = None
        self._download_waiters: list[asyncio.Future[Download]] = []
        self._pending_downloads: list[Download] = []
        self._closing: bool = False

    @property
    def context(self) -> BrowserContext:
        """Return the active Playwright BrowserContext."""
        if self._context is None:
            raise SparkBrowserError(
                "BrowserSession is not started. Use 'async with BrowserSession(...) as b:'."
            )
        return self._context

    @property
    def pages(self) -> list[Page]:
        """Return all open pages in the context."""
        if self._context is None:
            return []
        return [p for p in self._context.pages if not p.is_closed()]

    @property
    def page(self) -> Page:
        """Return the current active Page, falling back to any open tab."""
        if self._current_page is not None and not self._current_page.is_closed():
            return self._current_page
        open_pages = self.pages
        if open_pages:
            self._current_page = open_pages[-1]
            return self._current_page
        raise SparkBrowserError("No open browser tab is available.")

    async def current_page(
        self,
        fallback_url: Optional[str] = None,
        *,
        navigate_fallback: bool = True,
    ) -> Page:
        """Always resolve a live non-closed Page, bringing it to front or reopening the last URL."""
        if self._context is None:
            raise SparkBrowserError(
                "BrowserSession is not started. Use 'async with BrowserSession(...) as b:'."
            )
        if self._current_page is not None and not self._current_page.is_closed():
            cur_u = self._current_page.url or ""
            if cur_u.startswith(("http://", "https://")):
                self._last_known_url = cur_u
            return self._current_page

        open_pages = self.pages
        if open_pages:
            chosen = open_pages[-1]
            self._current_page = chosen
            try:
                await chosen.bring_to_front()
            except Exception:
                pass
            cur_u = chosen.url or ""
            if cur_u.startswith(("http://", "https://")):
                self._last_known_url = cur_u
            return chosen

        # All tabs closed (e.g., download popup replaced/closed tab) -> open fresh tab & restore URL
        try:
            fresh = await self._context.new_page()
        except Exception as exc:
            if not is_closed_page_error(exc) or self._closing:
                raise
            saved_url = self._last_known_url
            try:
                await self.close()
            except Exception:
                pass
            self._closing = False
            await self.start()
            self._last_known_url = saved_url
            open_now = self.pages
            fresh = open_now[-1] if open_now else await self._context.new_page()  # type: ignore[union-attr]
        self._attach_page_listeners(fresh)
        self._current_page = fresh
        restore_url = (fallback_url or self._last_known_url or "").strip()
        if navigate_fallback and restore_url.startswith(("http://", "https://")):
            await fresh.goto(restore_url, wait_until="domcontentloaded", timeout=30_000)
            self._last_known_url = fresh.url or restore_url
        try:
            await fresh.bring_to_front()
        except Exception:
            pass
        return fresh

    async def expect_download_anywhere(
        self,
        trigger_fn: Callable[[], Awaitable[Any]],
        *,
        timeout_ms: int = 20_000,
    ) -> Download:
        """Listen across all context pages and popups for a Download triggered by ``trigger_fn``."""
        loop = asyncio.get_running_loop()
        dl_fut: asyncio.Future[Download] = loop.create_future()
        self._pending_downloads.clear()
        self._download_waiters.append(dl_fut)
        watchers: list[asyncio.Task[None]] = []

        def _watch_page(pg: Page) -> None:
            async def _wait_dl() -> None:
                try:
                    dl_ev = await pg.wait_for_event("download", timeout=timeout_ms)
                    if not dl_fut.done():
                        dl_fut.set_result(dl_ev)
                except Exception:
                    pass

            try:
                watchers.append(asyncio.create_task(_wait_dl()))
            except Exception:
                pass

        for existing_pg in self.pages:
            _watch_page(existing_pg)
        if self._context is not None:
            self._context.on("page", _watch_page)

        try:
            await trigger_fn()
            if not dl_fut.done() and self._pending_downloads:
                dl_fut.set_result(self._pending_downloads.pop(0))
            return await asyncio.wait_for(dl_fut, timeout=max(1.0, timeout_ms / 1000.0))
        finally:
            if self._context is not None:
                try:
                    self._context.remove_listener("page", _watch_page)
                except Exception:
                    pass
            for w in watchers:
                if not w.done():
                    w.cancel()
            if dl_fut in self._download_waiters:
                self._download_waiters.remove(dl_fut)

    async def __aenter__(self) -> "BrowserSession":
        """Start Playwright and launch the persistent browser context."""
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Ensure browser context and Playwright shut down cleanly on exit or error."""
        await self.close()

    def _on_download(self, download: Download) -> None:
        """Deliver context-level download events to any active waiter."""
        for waiter in list(self._download_waiters):
            if not waiter.done():
                waiter.set_result(download)
                return
        self._pending_downloads.append(download)

    def _attach_page_listeners(self, page: Page) -> None:
        """Attach close, navigation URL, and download tracking to a page."""
        if getattr(page, "_spark_listeners_attached", False):
            return
        try:
            setattr(page, "_spark_listeners_attached", True)
        except Exception:
            pass
        page.on("close", lambda _p=page: self._on_page_closed(_p))
        page.on("download", self._on_download)
        page.on("framenavigated", lambda frame, p=page: self._on_frame_navigated(p, frame))

    def _on_frame_navigated(self, page: Page, frame: Any) -> None:
        """Track the latest valid HTTP(S) URL seen on any main frame."""
        try:
            if frame is page.main_frame:
                u = (frame.url or "").strip()
                if u.startswith(("http://", "https://")):
                    self._last_known_url = u
        except Exception:
            pass

    def _on_new_page(self, page: Page) -> None:
        """Automatically follow newly opened tabs or popups."""
        self._attach_page_listeners(page)
        self._current_page = page

    def _on_page_closed(self, page: Page) -> None:
        """Update current page pointer when a tab closes."""
        if self._closing:
            return
        if self._current_page is page:
            open_pages = self.pages
            self._current_page = open_pages[-1] if open_pages else None

    async def _handle_lite_route(self, route: Route) -> None:
        """Abort heavy media requests when lite_mode is enabled."""
        if route.request.resource_type in HEAVY_RESOURCE_TYPES:
            await route.abort()
        else:
            await route.continue_()

    def _resolve_launch_channel(self) -> Optional[str]:
        """Determine the Playwright channel argument ('chrome' or None for Chromium)."""
        env_ch = os.environ.get("SPARK_BROWSER_CHANNEL", "").strip().lower()
        if env_ch == "chromium":
            return None
        if env_ch == "chrome":
            return "chrome"
        if self.channel == "chrome":
            return "chrome"
        if self.channel == "chromium":
            return None
        if os.environ.get("SPARK_LIVE_TEST") == "0":
            return None
        return "chrome" if is_system_chrome_installed() else None

    async def start(self) -> None:
        """Launch the persistent browser context and initialize the active page."""
        if self._context is not None:
            return

        self._closing = False
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        _check_profile_lock(self.profile_dir, self.profile)

        self._playwright = await async_playwright().start()
        launch_channel = self._resolve_launch_channel()
        vw, vh = self.viewport

        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.headless,
            "args": list(LIGHTWEIGHT_ARGS),
            "viewport": {"width": vw, "height": vh},
            "accept_downloads": True,
            "downloads_path": str(self.downloads_dir.resolve()),
        }
        if launch_channel:
            launch_kwargs["channel"] = launch_channel

        try:
            self._context = await self._playwright.chromium.launch_persistent_context(
                **launch_kwargs
            )
        except PlaywrightError as exc:
            msg = str(exc)
            lowered = msg.lower()
            if any(
                hint in lowered
                for hint in (
                    "processsingleton",
                    "singletonlock",
                    "already in use",
                    "existing browser session",
                    "profile directory",
                )
            ):
                await self.close()
                raise SparkBrowserError(
                    f"Browser profile '{self.profile}' is already in use by another browser process. "
                    f"Close the other window or pass '--profile <other_name>'."
                ) from exc

            if self.channel == "auto" and launch_channel == "chrome":
                launch_kwargs.pop("channel", None)
                try:
                    self._context = (
                        await self._playwright.chromium.launch_persistent_context(
                            **launch_kwargs
                        )
                    )
                except Exception as fallback_exc:
                    await self.close()
                    raise SparkBrowserError(
                        f"Failed to launch browser for profile '{self.profile}': {fallback_exc}"
                    ) from fallback_exc
            else:
                await self.close()
                raise SparkBrowserError(
                    f"Failed to launch browser for profile '{self.profile}': {msg}"
                ) from exc
        except Exception as exc:
            await self.close()
            raise SparkBrowserError(
                f"Unexpected error launching browser: {exc}"
            ) from exc

        self._context.on("page", self._on_new_page)

        if self.lite:
            await self._context.route("**/*", self._handle_lite_route)

        existing = self.pages
        if existing:
            for p in existing:
                self._attach_page_listeners(p)
            self._current_page = existing[0]
        else:
            page = await self._context.new_page()
            self._attach_page_listeners(page)
            self._current_page = page

    async def close(self) -> None:
        """Close the browser context and stop Playwright cleanly."""
        self._closing = True
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                pass
            finally:
                self._context = None
                self._current_page = None

        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            finally:
                self._playwright = None

    async def list_tabs(self) -> list[dict[str, Any]]:
        """List all open tabs with index, URL, title, and active status."""
        open_pages = self.pages
        active = self._current_page
        tabs: list[dict[str, Any]] = []
        for idx, p in enumerate(open_pages):
            try:
                title = await p.title()
            except Exception:
                title = ""
            tabs.append(
                {
                    "index": idx,
                    "url": p.url,
                    "title": title,
                    "active": p is active,
                }
            )
        return tabs

    async def new_tab(self, url: Optional[str] = None) -> Page:
        """Open a new browser tab, make it current, and optionally navigate to URL."""
        page = await self.context.new_page()
        self._attach_page_listeners(page)
        self._current_page = page
        if url:
            await self.goto(url)
        return page

    async def switch_tab(self, target: Union[int, Page]) -> Page:
        """Switch the active tab by zero-based index or Page instance."""
        open_pages = self.pages
        if isinstance(target, int):
            if target < 0 or target >= len(open_pages):
                raise SparkBrowserError(
                    f"Tab index {target} out of range (0..{max(0, len(open_pages) - 1)})."
                )
            chosen = open_pages[target]
        else:
            if target.is_closed() or target not in open_pages:
                raise SparkBrowserError("Target tab is no longer open.")
            chosen = target

        self._current_page = chosen
        try:
            await chosen.bring_to_front()
        except Exception:
            pass
        return chosen

    async def close_tab(self, target: Optional[Union[int, Page]] = None) -> None:
        """Close a tab (current tab by default) and keep an active page available."""
        open_pages = self.pages
        if not open_pages:
            return

        if target is None:
            to_close = self.page
        elif isinstance(target, int):
            if target < 0 or target >= len(open_pages):
                raise SparkBrowserError(
                    f"Tab index {target} out of range (0..{max(0, len(open_pages) - 1)})."
                )
            to_close = open_pages[target]
        else:
            to_close = target

        await to_close.close()

        remaining = self.pages
        if remaining:
            if self._current_page is None or self._current_page.is_closed():
                self._current_page = remaining[-1]
        elif not self._closing:
            fresh = await self.context.new_page()
            self._attach_page_listeners(fresh)
            self._current_page = fresh

    async def goto(self, url: str, timeout: int = 30_000) -> str:
        """Navigate current tab to URL."""
        from spark_cli.browser import helpers

        return await helpers.goto(self, url, timeout=timeout)

    async def click(
        self, selector: str, timeout: int = 10_000, retries: int = 3
    ) -> None:
        """Click an element on the current tab with retries."""
        from spark_cli.browser import helpers

        await helpers.click(self, selector, timeout=timeout, retries=retries)

    async def type_text(
        self,
        selector: str,
        text: str,
        clear: bool = True,
        timeout: int = 10_000,
        retries: int = 3,
    ) -> None:
        """Type text into an input on the current tab with retries."""
        from spark_cli.browser import helpers

        await helpers.type_text(
            self, selector, text, clear=clear, timeout=timeout, retries=retries
        )

    async def select_option(
        self,
        selector: str,
        value: Union[str, list[str]],
        timeout: int = 10_000,
        retries: int = 3,
    ) -> list[str]:
        """Select option(s) in a <select> element on the current tab."""
        from spark_cli.browser import helpers

        return await helpers.select_option(
            self, selector, value, timeout=timeout, retries=retries
        )

    async def press_key(
        self,
        key: str,
        selector: Optional[str] = None,
        timeout: int = 10_000,
        retries: int = 3,
    ) -> None:
        """Press a keyboard key globally or focused on a selector."""
        from spark_cli.browser import helpers

        await helpers.press_key(
            self, key, selector=selector, timeout=timeout, retries=retries
        )

    async def scroll(
        self,
        direction: str = "down",
        amount: int = 500,
        selector: Optional[str] = None,
        timeout: int = 10_000,
        retries: int = 3,
    ) -> None:
        """Scroll up, down, top, bottom, or to a specific element."""
        from spark_cli.browser import helpers

        await helpers.scroll(
            self,
            direction=direction,
            amount=amount,
            selector=selector,
            timeout=timeout,
            retries=retries,
        )

    async def wait_for_stable(
        self, quiet_ms: int = 500, max_wait_ms: int = 5_000
    ) -> None:
        """Wait until DOM mutations settle."""
        from spark_cli.browser import helpers

        await helpers.wait_for_stable(
            self, quiet_ms=quiet_ms, max_wait_ms=max_wait_ms
        )

    async def screenshot(
        self,
        path: Optional[Union[Path, str]] = None,
        full_page: bool = False,
    ) -> Union[bytes, Path]:
        """Take a screenshot of the current tab."""
        from spark_cli.browser import helpers

        return await helpers.screenshot(self, path=path, full_page=full_page)

    async def download(
        self,
        selector_or_action: Union[str, Callable[[Page], Any]],
        dest_dir: Optional[Union[Path, str]] = None,
        timeout: int = 30_000,
    ) -> Path:
        """Trigger and save a file download from the current tab."""
        from spark_cli.browser import helpers

        resolved_dir = dest_dir if dest_dir is not None else self.downloads_dir
        return await helpers.download(
            self, selector_or_action, dest_dir=resolved_dir, timeout=timeout
        )

    async def upload_file(
        self,
        selector: str,
        file_path: Union[Path, str],
        timeout: int = 10_000,
    ) -> Path:
        """Attach a local file to a file input element."""
        from spark_cli.browser import helpers

        return await helpers.upload_file(
            self, selector, file_path, timeout=timeout
        )

    async def get_page_info(self) -> dict[str, Any]:
        """Return URL, title, and viewport of the current tab."""
        from spark_cli.browser import helpers

        return await helpers.get_page_info(self)
