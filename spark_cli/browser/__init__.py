"""Spark CLI Browser Engine (Stage 3)."""

from spark_cli.browser.errors import SparkBrowserError
from spark_cli.browser.handoff import detect_blocker, wait_for_human
from spark_cli.browser.helpers import (
    click,
    download,
    get_page_info,
    goto,
    normalize_url,
    press_key,
    screenshot,
    scroll,
    select_option,
    type_text,
    upload_file,
    wait_for_stable,
)
from spark_cli.browser.session import (
    BrowserSession,
    find_system_chrome,
    is_closed_page_error,
    is_system_chrome_installed,
    save_download_safely,
)

__all__ = [
    "BrowserSession",
    "SparkBrowserError",
    "click",
    "detect_blocker",
    "download",
    "find_system_chrome",
    "get_page_info",
    "goto",
    "is_closed_page_error",
    "is_system_chrome_installed",
    "normalize_url",
    "press_key",
    "save_download_safely",
    "screenshot",
    "scroll",
    "select_option",
    "type_text",
    "upload_file",
    "wait_for_human",
    "wait_for_stable",
]
