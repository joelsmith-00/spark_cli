"""UI components for Spark CLI: theme, welcome screen, and interactive session."""

from spark_cli.ui.session import InteractiveSession, run_interactive_session
from spark_cli.ui.theme import create_console, gradient_text
from spark_cli.ui.welcome import build_welcome_panel, show_welcome

__all__ = [
    "InteractiveSession",
    "build_welcome_panel",
    "create_console",
    "gradient_text",
    "run_interactive_session",
    "show_welcome",
]
