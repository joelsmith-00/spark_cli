"""Minimal safety gate for sensitive browser actions (Stage 5)."""

from __future__ import annotations

import re
from typing import Optional

from rich.console import Console
from rich.panel import Panel
import typer

from spark_cli.agent.actions import (
    ClickAction,
    PressKeyAction,
    SparkAction,
    TypeAction,
    UploadFileAction,
)
from spark_cli.agent.snapshot import Snapshot
from spark_cli.ui.theme import PURPLE, YELLOW, create_console

SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "submit",
    "send",
    "pay",
    "buy",
    "purchase",
    "delete",
    "remove",
    "confirm order",
    "post",
    "publish",
    "transfer",
)

_SENSITIVE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in SENSITIVE_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)


def _label_is_sensitive(label: str) -> Optional[str]:
    """Return the matched sensitive keyword if label contains one, else None."""
    if not label:
        return None
    m = _SENSITIVE_PATTERN.search(label)
    return m.group(1).lower() if m else None


def needs_confirmation(action: SparkAction, snapshot: Snapshot) -> tuple[bool, str]:
    """Return (True, reason) when an action targets a sensitive operation.

    Triggers on:
    - ``upload_file``
    - ``click`` on elements matching submit/send/pay/buy/purchase/delete/remove/
      confirm order/post/publish/transfer
    - ``type(..., submit=True)`` or ``press_key("Enter")`` when focused element
      matches a sensitive label (or submitting a form via Enter).
    """
    if isinstance(action, UploadFileAction):
        el = snapshot.get_element(action.id)
        target_desc = el.label if el and el.label else f"element [{action.id}]"
        return True, f"Upload file '{action.path}' to {target_desc}"

    if isinstance(action, ClickAction):
        el = snapshot.get_element(action.id)
        if el is not None:
            kw = _label_is_sensitive(el.label)
            if kw:
                return True, f'Click [{el.id}] "{el.label}" (matched "{kw}")'

    if isinstance(action, TypeAction) and action.submit:
        el = snapshot.get_element(action.id)
        if el is not None:
            kw = _label_is_sensitive(el.label)
            if kw:
                return True, f'Submit text on [{el.id}] "{el.label}" (matched "{kw}")'

    if isinstance(action, PressKeyAction) and action.key.strip().lower() == "enter":
        if snapshot.focus_id is not None:
            el = snapshot.get_element(snapshot.focus_id)
            if el is not None:
                kw = _label_is_sensitive(el.label)
                if kw:
                    return True, f'Press Enter on [{el.id}] "{el.label}" (matched "{kw}")'

    return False, ""


def ask_confirmation(reason: str, console: Optional[Console] = None) -> bool:
    """Prompt the user in the terminal to approve or refuse a sensitive action."""
    out_console = console or create_console()
    out_console.print(
        Panel(
            f"[bold]Sensitive action requested:[/bold] {reason}",
            title=f"[bold {YELLOW}]⚡ Safety Gate[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )
    try:
        return bool(typer.confirm("Allow this action?", default=False))
    except Exception:
        return False
