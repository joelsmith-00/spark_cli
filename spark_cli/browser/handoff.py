"""Human-in-the-loop blocker detection and terminal handoff for Spark CLI.

Detects login screens, CAPTCHAs, 2FA prompts, and consent banners using
honest heuristics, and pauses in visible browser mode for user completion.
"""

from __future__ import annotations

import asyncio
import contextvars
from typing import TYPE_CHECKING, Awaitable, Callable, Optional, Union

from playwright.async_api import Page
from rich.console import Console
from rich.panel import Panel

from spark_cli.browser.errors import SparkBrowserError
from spark_cli.ui.theme import PURPLE, YELLOW, create_console

_JOB_HANDOFF_HOOK: contextvars.ContextVar[Optional[Callable[[str], Awaitable[None]]]] = (
    contextvars.ContextVar("spark_job_handoff_hook", default=None)
)


def set_job_handoff_hook(
    hook: Optional[Callable[[str], Awaitable[None]]],
) -> contextvars.Token[Optional[Callable[[str], Awaitable[None]]]]:
    """Bind a background-job pause/notify handoff handler in the current context."""
    return _JOB_HANDOFF_HOOK.set(hook)


def reset_job_handoff_hook(
    token: contextvars.Token[Optional[Callable[[str], Awaitable[None]]]],
) -> None:
    """Restore previous job handoff hook."""
    _JOB_HANDOFF_HOOK.reset(token)

if TYPE_CHECKING:
    from spark_cli.browser.session import BrowserSession

CAPTCHA_IFRAME_SELECTORS = (
    'iframe[src*="recaptcha"]',
    'iframe[src*="hcaptcha"]',
    'iframe[src*="challenges.cloudflare.com"]',
    'iframe[src*="turnstile"]',
    'iframe[src*="arkoselabs"]',
)

CAPTCHA_ELEMENT_SELECTORS = (
    ".g-recaptcha",
    ".h-captcha",
    "#cf-turnstile",
    "[data-sitekey]",
)

CAPTCHA_TEXT_CUES = (
    "verify you are human",
    "i'm not a robot",
    "i am not a robot",
    "complete the captcha",
    "checking your browser before accessing",
    "attention required! | cloudflare",
)

TWO_FA_URL_CUES = (
    "/two-factor",
    "/2fa",
    "/mfa",
    "/otp",
    "/challenge/",
    "signin/v2/challenge",
)

TWO_FA_INPUT_SELECTORS = (
    'input[autocomplete="one-time-code"]',
    'input[name*="otp" i]',
    'input[name*="totp" i]',
    'input[id*="otp" i]',
    'input[placeholder*="6-digit" i]',
    'input[placeholder*="verification code" i]',
)

TWO_FA_TEXT_CUES = (
    "verify it's you",
    "verify it\u2019s you",
    "two-factor authentication",
    "2-step verification",
    "enter the verification code",
    "one-time password",
    "authenticator app",
)

LOGIN_URL_CUES = (
    "accounts.google.com",
    "/login",
    "/signin",
    "/sign-in",
    "/auth/",
)

CONSENT_URL_CUES = (
    "consent.google.com",
    "consent.youtube.com",
    "/consent",
)

CONSENT_TEXT_CUES = (
    "before you continue to google",
    "accept all cookies",
    "we use cookies to",
    "authorize this application",
    "wants to access your google account",
)


async def _has_visible_selector(page: Page, selectors: tuple[str, ...]) -> bool:
    """Return True if any selector matches at least one attached/visible element."""
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if await loc.count() > 0 and await loc.is_visible():
                return True
        except Exception:
            continue
    return False


async def _has_attached_selector(page: Page, selectors: tuple[str, ...]) -> bool:
    """Return True if any selector is present in the DOM."""
    for sel in selectors:
        try:
            if await page.locator(sel).count() > 0:
                return True
        except Exception:
            continue
    return False


async def detect_blocker(page: Page) -> Optional[str]:
    """Detect whether the page is blocked by login, captcha, 2fa, or consent.

    Args:
        page: Active Playwright Page.

    Returns:
        One of ``"captcha"``, ``"2fa"``, ``"login"``, ``"consent"``, or ``None``.
    """
    try:
        url_lower = (page.url or "").lower()
    except Exception:
        url_lower = ""

    try:
        body_text = (await page.inner_text("body")).lower()
    except Exception:
        body_text = ""

    # 1. CAPTCHA checks
    if await _has_attached_selector(page, CAPTCHA_IFRAME_SELECTORS):
        return "captcha"
    if await _has_attached_selector(page, CAPTCHA_ELEMENT_SELECTORS):
        return "captcha"
    if any(cue in body_text for cue in CAPTCHA_TEXT_CUES):
        return "captcha"

    # 2. 2FA / OTP checks
    if any(cue in url_lower for cue in TWO_FA_URL_CUES):
        return "2fa"
    if await _has_visible_selector(page, TWO_FA_INPUT_SELECTORS):
        return "2fa"
    if any(cue in body_text for cue in TWO_FA_TEXT_CUES):
        return "2fa"

    # 3. Login checks
    if any(cue in url_lower for cue in LOGIN_URL_CUES):
        return "login"
    if await _has_visible_selector(page, ('input[type="password"]',)):
        return "login"

    # 4. Consent / OAuth / Cookie wall checks
    if any(cue in url_lower for cue in CONSENT_URL_CUES):
        return "consent"
    if any(cue in body_text for cue in CONSENT_TEXT_CUES):
        return "consent"

    return None


async def wait_for_human(
    target: Union["BrowserSession", Page],
    reason: str,
    headless: Optional[bool] = None,
    console: Optional[Console] = None,
) -> None:
    """Pause execution and ask the user to complete an action in the visible browser.

    Args:
        target: BrowserSession or Playwright Page.
        reason: Human-readable reason (e.g. 'login', 'captcha', '2fa', 'consent').
        headless: Override headless state detection.
        console: Optional Rich Console instance.

    Raises:
        SparkBrowserError: If running in headless mode where user cannot interact.
    """
    if hasattr(target, "page") and hasattr(target, "headless"):
        page: Page = target.page  # type: ignore[union-attr]
        is_headless = target.headless if headless is None else headless  # type: ignore[union-attr]
    else:
        page = target  # type: ignore[assignment]
        is_headless = bool(headless)

    hook = _JOB_HANDOFF_HOOK.get()
    if hook is not None:
        await hook(reason)
        return

    if is_headless:
        raise SparkBrowserError(
            f"Human handoff required ({reason}), but the browser is running in headless mode. "
            "Rerun with '--show' so you can complete it in a visible browser window."
        )

    out_console = console or create_console()

    try:
        await page.bring_to_front()
    except Exception:
        pass

    from spark_cli.ui.dashboard import paused_active_dashboard

    with paused_active_dashboard():
        out_console.print(
            Panel(
                f"[bold]Action required:[/bold] Please complete the [bold {YELLOW}]{reason}[/] "
                "in the browser window, then press [bold cyan]Enter[/bold cyan] in this terminal to continue.",
                title=f"[bold {YELLOW}]⚡ Human Handoff ({reason})[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )

        await asyncio.to_thread(input, "")
