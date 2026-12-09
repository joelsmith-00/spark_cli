"""Rich confirmation prompt UI for Spark CLI Stage 6 safety gates."""

from __future__ import annotations

import builtins
import contextvars
import os
import select
import sys
from typing import TYPE_CHECKING, Callable, Literal, Optional

from rich.console import Console
from rich.panel import Panel
import typer

from spark_cli.providers.base import BaseProvider
from spark_cli.safety.risk import Risk, RiskLevel
from spark_cli.ui.theme import CYAN, ORANGE, PURPLE, RED, YELLOW, create_console

if TYPE_CHECKING:
    from spark_cli.agent.actions import SparkAction
    from spark_cli.agent.snapshot import Snapshot

ConfirmChoice = Literal["y", "a", "n", "s"]

_ORIG_INPUT = builtins.input
_ORIG_TYPER_CONFIRM = typer.confirm


class UnattendedApprovalRequired(RuntimeError):
    """Raised in unattended strict mode when an action exceeds pre-approved low-risk scope."""


_UNATTENDED_APPROVED_KINDS: contextvars.ContextVar[Optional[frozenset[str]]] = (
    contextvars.ContextVar("spark_unattended_approved_kinds", default=None)
)


def set_unattended_guard(
    approved_low_risk: Optional[list[str] | set[str] | frozenset[str]],
) -> contextvars.Token[Optional[frozenset[str]]]:
    """Activate strict unattended confirmation guard for the current context."""
    if approved_low_risk is None:
        return _UNATTENDED_APPROVED_KINDS.set(None)
    return _UNATTENDED_APPROVED_KINDS.set(frozenset(str(x) for x in approved_low_risk))


def reset_unattended_guard(token: contextvars.Token[Optional[frozenset[str]]]) -> None:
    """Restore previous unattended confirmation guard state."""
    _UNATTENDED_APPROVED_KINDS.reset(token)


_JOB_CONFIRM_HOOK: contextvars.ContextVar[Optional[Callable[..., ConfirmChoice]]] = (
    contextvars.ContextVar("spark_job_confirm_hook", default=None)
)


def set_job_confirm_hook(
    hook: Optional[Callable[..., ConfirmChoice]],
) -> contextvars.Token[Optional[Callable[..., ConfirmChoice]]]:
    """Attach a background-job ConfirmationQueue router for the current execution context."""
    return _JOB_CONFIRM_HOOK.set(hook)


def reset_job_confirm_hook(
    token: contextvars.Token[Optional[Callable[..., ConfirmChoice]]],
) -> None:
    """Restore previous job confirmation hook."""
    _JOB_CONFIRM_HOOK.reset(token)


def _describe_plain_action(action: SparkAction, snapshot: Optional[Snapshot]) -> str:
    """Return a concise plain-English summary of what Spark wants to do."""
    from spark_cli.agent.actions import (
        ClickAction,
        DownloadAction,
        FsCopyAction,
        FsFindAction,
        FsListAction,
        FsMoveAction,
        FsReadAction,
        FsTrashAction,
        GotoAction,
        NewTabAction,
        PressKeyAction,
        SelectAction,
        TypeAction,
        UploadFileAction,
    )

    el_label = ""
    if snapshot is not None and hasattr(action, "id"):
        el = snapshot.get_element(getattr(action, "id"))
        if el is not None and el.label:
            el_label = el.label

    if isinstance(action, ClickAction):
        target = f'"{el_label}"' if el_label else f"element [{action.id}]"
        return f"Click {target}"
    if isinstance(action, TypeAction):
        target = f'"{el_label}"' if el_label else f"element [{action.id}]"
        return f"Type into {target}" + (" and submit" if action.submit else "")
    if isinstance(action, SelectAction):
        target = f'"{el_label}"' if el_label else f"element [{action.id}]"
        return f'Select "{action.option}" in {target}'
    if isinstance(action, UploadFileAction):
        target = f'"{el_label}"' if el_label else f"element [{action.id}]"
        return f'Upload file "{action.path}" to {target}'
    if isinstance(action, DownloadAction):
        target = f'"{el_label}"' if el_label else f"element [{action.id}]"
        return f"Download file via {target}"
    if isinstance(action, PressKeyAction):
        return f"Press key '{action.key}'"
    if isinstance(action, GotoAction):
        return f"Navigate to {action.url}"
    if isinstance(action, NewTabAction):
        return f"Open new tab ({action.url or 'blank'})"
    if isinstance(action, FsListAction):
        return f"List folder '{action.path}'"
    if isinstance(action, FsFindAction):
        return f"Find files in '{action.path}'"
    if isinstance(action, FsReadAction):
        return f"Read file '{action.path}'"
    if isinstance(action, FsCopyAction):
        return f"Copy '{action.src}' to '{action.dst}'"
    if isinstance(action, FsMoveAction):
        return f"Move '{action.src}' to '{action.dst}'"
    if isinstance(action, FsTrashAction):
        return f"Move '{action.path}' to Trash"
    return action.action


def _explain_action(
    action_desc: str,
    task: str,
    url: str,
    risk: Risk,
    provider: Optional[BaseProvider],
) -> str:
    """Ask the local model for a 2-sentence explanation of why it wants this action."""
    if provider is None:
        return f"{action_desc} on {url} to advance the task '{task[:80]}' ({risk.reason})."

    messages = [
        {
            "role": "system",
            "content": "Explain in at most 2 short sentences why the browser agent wants to take this action.",
        },
        {
            "role": "user",
            "content": (
                f"Task: {task}\n"
                f"URL: {url}\n"
                f"Action: {action_desc}\n"
                f"Risk note: {risk.reason}"
            ),
        },
    ]
    try:
        reply = provider.chat(messages)
        clean = (reply or "").strip()
        return clean[:320] if clean else risk.reason
    except Exception as exc:
        return f"Could not generate explanation ({exc}). Risk reason: {risk.reason}"


def _read_choice_with_timeout(
    prompt_str: str,
    timeout_s: float = 60.0,
    input_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """Read confirmation choice with a 60s default-NO timeout; auto-deny in non-TTY."""
    if input_fn is not None:
        return input_fn(prompt_str)

    if builtins.input is not _ORIG_INPUT:
        return builtins.input(prompt_str)

    if typer.confirm is not _ORIG_TYPER_CONFIRM:
        return "y" if typer.confirm("Allow this action?", default=False) else "n"

    if os.environ.get("SPARK_NON_INTERACTIVE") == "1":
        return "n"

    try:
        is_tty = sys.stdin.isatty()
    except Exception:
        is_tty = False

    if not is_tty:
        # Non-interactive mode (no TTY): deny everything above SAFE immediately
        return "n"

    sys.stdout.write(prompt_str)
    sys.stdout.flush()
    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
    except Exception:
        ready = []

    if not ready:
        sys.stdout.write("\n")
        sys.stdout.flush()
        return "n"

    try:
        line = sys.stdin.readline()
    except Exception:
        return "n"
    if not line:
        return "n"
    return line.strip()


def ask_action_confirmation(
    risk: Risk,
    action: SparkAction,
    snapshot: Optional[Snapshot] = None,
    *,
    task: str = "",
    url: Optional[str] = None,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
    timeout_s: float = 60.0,
    input_fn: Optional[Callable[[str], str]] = None,
    job_label: Optional[str] = None,
) -> ConfirmChoice:
    """Display a colored Risk panel and prompt [y/a/n/s/e], defaulting to 'n'."""
    approved_kinds = _UNATTENDED_APPROVED_KINDS.get()
    if approved_kinds is not None:
        if risk.level == RiskLevel.CAUTION and risk.kind in approved_kinds:
            return "y"
        raise UnattendedApprovalRequired(
            f"Needs human confirmation in unattended strict mode ({risk.level.value}: {risk.reason})."
        )

    hook = _JOB_CONFIRM_HOOK.get()
    if hook is not None and job_label is None:
        return hook(
            risk,
            action,
            snapshot,
            task=task,
            url=url,
            provider=provider,
            console=console,
            timeout_s=timeout_s,
            input_fn=input_fn,
        )

    out_console = console or create_console()
    page_url = url or (snapshot.url if snapshot is not None else "") or "(unknown)"
    action_desc = _describe_plain_action(action, snapshot)
    el_label = risk.element_label or "(none)"

    if risk.level == RiskLevel.DANGEROUS:
        risk_color = RED
    elif risk.level == RiskLevel.CAUTION:
        risk_color = YELLOW
    else:
        risk_color = CYAN

    while True:
        header_lines = [f"[bold]Job:[/bold] [{CYAN}]{job_label}[/]"] if job_label else []
        body = "\n".join(
            [
                *header_lines,
                f"[bold]Action:[/bold] {action_desc}",
                f"[bold]Element:[/bold] {el_label}",
                f"[bold]Page URL:[/bold] [{CYAN}]{page_url}[/]",
                f"[bold]Risk:[/bold] [bold {risk_color}]{risk.level.value}[/] — {risk.reason}",
                "",
                "[dim]Options: [bold]\\[y][/bold] yes once  "
                "[bold]\\[a][/bold] yes for this kind this run  "
                "[bold]\\[n][/bold] no (default)  "
                "[bold]\\[s][/bold] stop the task  "
                "[bold]\\[e][/bold] explain[/dim]",
            ]
        )
        title_prefix = f"[{job_label}] " if job_label else ""
        out_console.print(
            Panel(
                body,
                title=f"[bold {risk_color}]{title_prefix}⚡ Safety Gate ({risk.level.value})[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )

        raw = _read_choice_with_timeout(
            "Choice [y/a/n/s/e] (default n, 60s timeout): ",
            timeout_s=timeout_s,
            input_fn=input_fn,
        )
        choice = (raw or "n").strip().lower()
        if choice in ("e", "explain"):
            explanation = _explain_action(action_desc, task, page_url, risk, provider)
            out_console.print(
                Panel(
                    explanation,
                    title=f"[bold {ORANGE}]⚡ Why Spark Wants This[/]",
                    border_style=CYAN,
                    padding=(0, 2),
                )
            )
            continue
        if choice in ("y", "yes"):
            return "y"
        if choice in ("a", "always"):
            return "a"
        if choice in ("s", "stop"):
            return "s"
        return "n"
