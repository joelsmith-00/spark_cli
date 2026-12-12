"""Two-phase form fast-path for reliable form filling with small local models."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Optional

from rich.console import Console

from spark_cli.agent.actions import (
    ActionResult,
    ClickAction,
    SelectAction,
    TypeAction,
    _parse_dict_tolerantly,
    _strip_markdown_fences,
)
from spark_cli.agent.executor import execute
from spark_cli.agent.guard import AgentGuard, _call_chat_json
from spark_cli.agent.memory import is_credential_input_field, is_sensitive_input_field
from spark_cli.agent.snapshot import Snapshot, SnapshotElement
from spark_cli.browser.session import BrowserSession
from spark_cli.providers.base import BaseProvider
from spark_cli.ui.theme import CYAN, GREEN, RED, YELLOW

_FORM_TASK_RE = re.compile(
    r"\b(fill|enter|type|register|signup|sign\s+up|apply|pick|tick|select|choose|check|subscribe)\b",
    re.IGNORECASE,
)


def should_run_form_fastpath(task: str, snapshot: Snapshot) -> bool:
    """Return True when page has 2+ form inputs and task asks to fill/submit data."""
    if not _FORM_TASK_RE.search(task or ""):
        return False
    fields = snapshot.get_form_fields()
    if len(fields) < 2:
        return False
    return any(not snapshot.is_element_filled(f) for f in fields)


def build_form_fill_schema(fields: list[SnapshotElement]) -> dict[str, Any]:
    """Build a strict JSON schema mapping stringified field IDs to typed values or null."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for field in fields:
        fid = str(field.id)
        required.append(fid)
        if field.role in ("checkbox", "radio", "switch"):
            properties[fid] = {"type": ["boolean", "null"]}
        else:
            properties[fid] = {"type": ["string", "null"]}

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _describe_fields_for_prompt(fields: list[SnapshotElement]) -> str:
    """Format concise field metadata lines for the fast-path Phase 1 LLM call."""
    lines: list[str] = []
    for f in fields:
        ftype = f.input_type or f.role
        label = f.label or f"field {f.id}"
        line = f'id="{f.id}" | label="{label}" | type={ftype}'
        if f.options:
            line += " | options=[" + ", ".join(f.options[:12]) + "]"
        lines.append(line)
    return "\n".join(lines)


def _parse_field_mapping(raw: str, fields: list[SnapshotElement]) -> dict[int, Any]:
    """Parse Phase 1 JSON mapping into {int_field_id: value}, dropping nulls/unknowns."""
    cleaned = _strip_markdown_fences(raw or "")
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = _parse_dict_tolerantly(cleaned[start : end + 1])
    except Exception:
        return {}

    if isinstance(data.get("fields"), dict) and not any(
        str(f.id) in data for f in fields
    ):
        data = data["fields"]
    elif isinstance(data.get("values"), dict) and not any(
        str(f.id) in data for f in fields
    ):
        data = data["values"]

    valid_ids = {f.id for f in fields}
    parsed: dict[int, Any] = {}
    for raw_key, val in data.items():
        try:
            fid = int(str(raw_key).strip())
        except ValueError:
            continue
        if fid not in valid_ids:
            continue
        if val is None:
            continue
        if isinstance(val, str) and val.strip().lower() in ("", "null", "none", "n/a"):
            continue
        parsed[fid] = val
    return parsed


def _redact_fastpath_mapping(
    mapping: dict[int, Any],
    fields_by_id: dict[int, SnapshotElement],
    raw_output: str,
) -> str:
    """Redact any secret typed values from raw fast-path JSON before run logging."""
    masked = raw_output
    for fid, val in mapping.items():
        el = fields_by_id.get(fid)
        if el is not None and is_sensitive_input_field(el.label, el.value):
            if isinstance(val, str) and val:
                masked = masked.replace(val, "[REDACTED]")
    return masked


async def _verify_dom_text_value(
    session: BrowserSession, field_id: int, expected: str
) -> bool:
    """Verify via DOM that typed text actually landed inside the target element."""
    try:
        actual = await session.page.locator(f'[data-spark-id="{field_id}"]').first.evaluate(
            "el => el.isContentEditable ? (el.innerText || '').trim() : (el.value || '').trim()"
        )
        return str(actual or "").strip() == expected.strip()
    except Exception:
        return False


def _coerce_bool(val: Any) -> Optional[bool]:
    """Convert JSON bool or string boolean representation into bool or None."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1", "on", "checked", "tick"):
            return True
        if low in ("false", "no", "0", "off", "unchecked"):
            return False
    return None


async def run_form_fastpath(
    task: str,
    snapshot: Snapshot,
    session: BrowserSession,
    provider: BaseProvider,
    guard: AgentGuard,
    out_console: Console,
    verbose: bool = False,
    quiet: bool = False,
) -> tuple[bool, ActionResult, str, list[str]]:
    """Run two-phase form fill: 1 LLM call to map fields, then code-only execution.

    Returns:
        Tuple of ``(executed_any, summary_result, redacted_raw_output, action_logs)``.
    """
    fields = snapshot.get_form_fields()
    if not fields:
        res = ActionResult(ok=False, message="No form fields detected.", new_url=snapshot.url)
        return False, res, "", []

    schema = build_form_fill_schema(fields)
    fields_desc = _describe_fields_for_prompt(fields)
    messages = [
        {
            "role": "system",
            "content": (
                "Extract values from the user task for each form field id. "
                "Return JSON mapping every field id string to its exact value (string or boolean for checkboxes), "
                "or null for ANY field not explicitly given a value in the Task. "
                "Do NOT invent emails, names, choices, or defaults not stated in the Task."
            ),
        },
        {
            "role": "user",
            "content": f"Task: {task}\n\nForm fields:\n{fields_desc}",
        },
    ]

    raw_output = await asyncio.to_thread(
        _call_chat_json,
        provider,
        messages,
        schema,
        0.0,
    )
    if verbose and not quiet:
        out_console.print(f"[dim]fastpath raw: {raw_output}[/dim]")

    mapping = _parse_field_mapping(raw_output, fields)
    if not mapping:
        res = ActionResult(
            ok=False,
            message="Fast-path mapped no fields; falling back to loop.",
            new_url=snapshot.url,
            changed=False,
        )
        return False, res, raw_output, []

    fields_by_id = {f.id: f for f in fields}
    redacted_raw = _redact_fastpath_mapping(mapping, fields_by_id, raw_output)
    filled_summaries: list[str] = []
    action_logs: list[str] = []
    any_changed = False

    if not quiet:
        out_console.print(f"[{CYAN}]⚡ Fast-path form fill ({len(mapping)} field(s))...[/]")

    for field in fields:
        if field.id not in mapping:
            continue
        raw_val = mapping[field.id]
        is_secret = is_sensitive_input_field(field.label, field.value)
        is_cred = is_credential_input_field(field.label, field.value)

        if field.role in ("textbox", "combobox"):
            text_val = str(raw_val).strip()
            if not text_val or (field.value or "").strip() == text_val:
                if (field.value or "").strip() == text_val and text_val:
                    shown_prompt = "✓filled" if is_cred else f'"{text_val[:30]}"'
                    guard.mark_field_done(field.id, field.label, shown_prompt)
                continue

            action = TypeAction(id=field.id, text=text_val, clear=True, submit=False)
            res = await execute(action, session, snapshot)
            if res.ok and not await _verify_dom_text_value(session, field.id, text_val):
                # Re-verify retry once in code without extra LLM calls
                res = await execute(action, session, snapshot)

            shown = "[REDACTED]" if is_secret else text_val[:30]
            prompt_shown = "[REDACTED]" if is_cred else text_val[:30]
            badge = f"[{GREEN}]✔[/]" if res.ok else f"[{RED}]✘[/]"
            if not quiet:
                out_console.print(f'  [{CYAN}]⌨[/] [{field.id}] "{field.label}" <- "{shown}" {badge}')
            if res.ok:
                any_changed = True
                guard.mark_field_done(
                    field.id,
                    field.label,
                    "✓filled" if is_cred else f'"{text_val[:30]}"',
                )
                summary = f'{field.label or field.id}="{shown}"'
                filled_summaries.append(summary)
                action_logs.append(f'Typed "{prompt_shown}" into [{field.id}] "{field.label}" -> ok, page changed')

        elif field.role == "select":
            opt_val = str(raw_val).strip()
            if not opt_val:
                continue
            action_sel = SelectAction(id=field.id, option=opt_val)
            res_sel = await execute(action_sel, session, snapshot)
            badge = f"[{GREEN}]✔[/]" if res_sel.ok else f"[{RED}]✘[/]"
            if not quiet:
                out_console.print(f'  [{CYAN}]▾[/] [{field.id}] "{field.label}" <- "{opt_val}" {badge}')
            if res_sel.ok:
                any_changed = True
                guard.mark_field_done(field.id, field.label, f'"{opt_val}"')
                filled_summaries.append(f'{field.label or field.id}="{opt_val}"')
                action_logs.append(f'Selected "{opt_val}" on [{field.id}] -> ok, page changed')

        elif field.role in ("checkbox", "radio", "switch"):
            desired = _coerce_bool(raw_val)
            if desired is None:
                continue
            current_checked = bool(field.checked)
            if desired == current_checked:
                if desired:
                    guard.mark_field_done(field.id, field.label, "checked")
                continue
            if field.role == "radio" and not desired:
                continue
            action_chk = ClickAction(id=field.id)
            res_chk = await execute(action_chk, session, snapshot)
            badge = f"[{YELLOW}]✔[/]" if res_chk.ok else f"[{RED}]✘[/]"
            if not quiet:
                out_console.print(f'  [{YELLOW}]☑[/] [{field.id}] "{field.label}" -> {desired} {badge}')
            if res_chk.ok:
                any_changed = True
                guard.mark_field_done(field.id, field.label, str(desired).lower())
                filled_summaries.append(f"{field.label or field.id}={desired}")
                action_logs.append(f'Clicked [{field.id}] "{field.label}" -> ok, page changed')

    if not filled_summaries:
        res = ActionResult(
            ok=False,
            message="Fast-path made no field changes.",
            new_url=snapshot.url,
            changed=False,
        )
        return False, res, redacted_raw, action_logs

    summary_res = ActionResult(
        ok=True,
        message="Fast-path filled: " + ", ".join(filled_summaries),
        new_url=session.page.url,
        changed=any_changed,
    )
    return True, summary_res, redacted_raw, action_logs
