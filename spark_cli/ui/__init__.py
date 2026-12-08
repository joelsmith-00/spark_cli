"""UI components for Spark CLI: lazy exports for fast CLI startup."""

from __future__ import annotations

from typing import Any

__all__ = [
    "InteractiveSession",
    "build_welcome_panel",
    "create_console",
    "gradient_text",
    "run_interactive_session",
    "show_welcome",
]


def __getattr__(name: str) -> Any:
    if name in ("InteractiveSession", "run_interactive_session"):
        from spark_cli.ui import session

        return getattr(session, name)
    if name in ("build_welcome_panel", "show_welcome"):
        from spark_cli.ui import welcome

        return getattr(welcome, name)
    if name in ("create_console", "gradient_text"):
        from spark_cli.ui import theme

        return getattr(theme, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
