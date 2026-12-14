"""Reliability guardrails for weak local LLM browser agents."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

from spark_cli.agent.actions import (
    ActionResult,
    ClickAction,
    GotoAction,
    PressKeyAction,
    ScrollAction,
    SelectAction,
    SparkAction,
    TypeAction,
    _parse_dict_tolerantly,
    _strip_markdown_fences,
)
from spark_cli.agent.memory import is_sensitive_input_field
from spark_cli.agent.snapshot import Snapshot
from spark_cli.browser.helpers import normalize_url
from spark_cli.providers.base import BaseProvider

VERIFY_FINISH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["done", "reason"],
    "additionalProperties": False,
}

REPEAT_HINT_MESSAGE = (
    "You are repeating yourself. Try a different element, scroll, go back, or call finish if you already have the answer."
)

VERIFY_SUBGOAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
    },
    "required": ["done"],
    "additionalProperties": False,
}


def _call_chat_json(
    provider: BaseProvider,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    temperature: float = 0.1,
    max_tokens: Optional[int] = None,
) -> str:
    """Call provider.chat_json safely, passing max_tokens only if supported."""
    if max_tokens is not None:
        try:
            sig = inspect.signature(provider.chat_json)
            if "max_tokens" in sig.parameters:
                return provider.chat_json(
                    messages, schema, temperature=temperature, max_tokens=max_tokens
                )
        except Exception:
            pass
    return provider.chat_json(messages, schema, temperature=temperature)


def _urls_match(candidate_url: str, current_url: str) -> bool:
    """Compare two HTTP URLs normalized for scheme, host casing, and trailing slash."""
    try:
        cand_raw = (candidate_url or "").strip()
        norm_b = (current_url or "").strip()
        pb = urlparse(norm_b)
        if "://" not in cand_raw and pb.scheme:
            norm_a = f"{pb.scheme}://{cand_raw.lstrip('/')}"
        else:
            norm_a = normalize_url(cand_raw).strip()
        pa = urlparse(norm_a)
        if not pa.netloc or not pb.netloc:
            return norm_a.rstrip("/") == norm_b.rstrip("/")
        return (
            pa.scheme.lower() == pb.scheme.lower()
            and pa.netloc.lower() == pb.netloc.lower()
            and (pa.path.rstrip("/") or "/") == (pb.path.rstrip("/") or "/")
            and pa.query == pb.query
        )
    except Exception:
        return candidate_url.strip().rstrip("/") == (current_url or "").strip().rstrip("/")


def detect_noop(
    action: SparkAction,
    snapshot: Snapshot,
    task: str = "",
    completed_ids: Optional[set[int]] = None,
) -> Optional[ActionResult]:
    """Detect redundant actions whose target is already in the desired state.

    Returns an ``ActionResult(ok=True, changed=False, ...)`` without touching
    the browser when executing the action would be a no-op, or ``None`` if it
    should execute normally.
    """
    if isinstance(action, GotoAction):
        if _urls_match(action.url, snapshot.url):
            return ActionResult(
                ok=True,
                changed=False,
                message=(
                    f"Already on {snapshot.url} - do not repeat goto. "
                    "Act on the next element or call finish."
                ),
                new_url=snapshot.url,
            )
        return None

    if isinstance(action, TypeAction):
        el = snapshot.get_element(action.id)
        if el is None or action.submit or not action.clear:
            return None
        cur_val = (el.value or "").strip()
        target_val = action.text.strip()
        if (
            cur_val
            and cur_val == target_val
            and not (cur_val == "***" and is_sensitive_input_field(el.label, el.value))
        ):
            return ActionResult(
                ok=True,
                changed=False,
                message=(
                    f"[{action.id}] already contains '{action.text}' - this field is DONE. "
                    "Move to the next field or step."
                ),
                new_url=snapshot.url,
            )
        return None

    if isinstance(action, SelectAction):
        el = snapshot.get_element(action.id)
        if el is None:
            return None
        opt_low = action.option.strip().lower()
        val_low = (el.value or "").strip().lower()
        lbl_low = (el.selected_label or "").strip().lower()
        if opt_low and (opt_low == val_low or opt_low == lbl_low):
            return ActionResult(
                ok=True,
                changed=False,
                message=(
                    f"[{action.id}] already has '{action.option}' selected - this field is DONE. "
                    "Move to the next field or step."
                ),
                new_url=snapshot.url,
            )
        return None

    if isinstance(action, ClickAction):
        el = snapshot.get_element(action.id)
        if el is None:
            return None
        if el.role == "radio" and el.checked is True:
            return ActionResult(
                ok=True,
                changed=False,
                message=(
                    f"[{action.id}] radio option is already selected - this field is DONE. "
                    "Move to the next field or step."
                ),
                new_url=snapshot.url,
            )
        if el.role == "checkbox" and el.checked is True:
            task_low = (task or "").lower()
            uncheck_cues = ("uncheck", "untick", "deselect", "turn off")
            explicit_uncheck = any(cue in task_low for cue in uncheck_cues)
            if (completed_ids and action.id in completed_ids) or not explicit_uncheck:
                return ActionResult(
                    ok=True,
                    changed=False,
                    message=(
                        f"[{action.id}] checkbox is already checked - this field is DONE. "
                        "Move to the next field or step."
                    ),
                    new_url=snapshot.url,
                )
        return None

    return None


def action_signature(action: SparkAction) -> str:
    """Compute a normalized signature string for repeat detection."""
    if isinstance(action, ClickAction):
        return f"click:{action.id}"
    if isinstance(action, TypeAction):
        return f"type:{action.id}:{action.text}"
    if isinstance(action, SelectAction):
        return f"select:{action.id}:{action.option}"
    if isinstance(action, GotoAction):
        return f"goto:{action.url}"
    if isinstance(action, ScrollAction):
        return f"scroll:{action.direction}:{action.amount}"
    if isinstance(action, PressKeyAction):
        return f"press_key:{action.key}"
    return action.action


def page_signature(snapshot: Snapshot) -> str:
    """Compute page signature from URL and snapshot content hash."""
    return f"{snapshot.url}|{snapshot.content_hash}"


class AgentGuard:
    """Tracks repeat actions, unchanged pages, completed fields, and stuck hints."""

    def __init__(self) -> None:
        self._last_action_sig: Optional[str] = None
        self._repeat_action_count: int = 0
        self._last_page_sig: Optional[str] = None
        self._unchanged_page_count: int = 0
        self.consecutive_corrective_hints: int = 0
        self.finish_rejections: int = 0
        self.completed_fields: dict[int, str] = {}
        self.completed_actions: list[str] = []
        self.visited_urls: list[str] = []
        self.completed_state_actions: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.latest_completion_snippet: str = ""
        self._last_click_changed_id: Optional[int] = None
        self._last_click_changed_sig: Optional[str] = None

    @staticmethod
    def _state_action_key(action: SparkAction, snapshot: Snapshot) -> Optional[tuple[str, str, str]]:
        """Normalized key ``(action_type, label, role)`` for state-changing actions."""
        if isinstance(action, ClickAction):
            el = snapshot.get_element(action.id)
            if el is None:
                return None
            return ("click", (el.label or f"#{action.id}").strip().lower(), (el.role or "").strip().lower())
        if isinstance(action, TypeAction) and action.submit:
            el = snapshot.get_element(action.id)
            lbl = (el.label if el else f"#{action.id}").strip().lower()
            role = (el.role if el else "textbox").strip().lower()
            return ("type_submit", lbl, role)
        if isinstance(action, PressKeyAction) and action.key.strip().lower() == "enter":
            return ("press_key", "enter", "key")
        return None

    def record_successful_state_action(
        self,
        action: SparkAction,
        snapshot: Snapshot,
        after_sig: str,
        *,
        completed: bool = False,
        snippet: str = "",
    ) -> None:
        """Record an earlier successful state-changing action for the repeat-success guard."""
        key = self._state_action_key(action, snapshot)
        if key is None:
            return
        self.completed_state_actions[key] = {
            "sig": after_sig,
            "completed": bool(completed),
            "snippet": (snippet or "").strip(),
            "repeat_count": 0,
        }
        if snippet:
            self.latest_completion_snippet = snippet.strip()

    def check_repeat_success(
        self,
        action: SparkAction,
        snapshot: Snapshot,
        current_sig: str,
        *,
        completion_signal_present: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Intercept repeats of an already-succeeded state-changing action before safety/exec."""
        key = self._state_action_key(action, snapshot)
        if key is None:
            return None
        rec = self.completed_state_actions.get(key)
        if rec is None:
            return None
        has_signal = bool(completion_signal_present or rec.get("completed"))
        if current_sig != rec.get("sig") and not has_signal:
            return None
        rec["repeat_count"] = int(rec.get("repeat_count") or 0) + 1
        repeat_n = rec["repeat_count"]
        return {
            "intercepted": True,
            "repeat_attempt": repeat_n,
            "auto_finish": repeat_n >= 2 and has_signal,
            "snippet": rec.get("snippet") or self.latest_completion_snippet or "Task completed.",
            "message": "This action already succeeded and the task looks complete. Call finish.",
        }

    def mark_field_done(self, element_id: int, label: str, value_desc: str) -> None:
        """Record a completed field entry for 'DONE SO FAR' tracking."""
        clean_lbl = (label or f"field {element_id}").strip()
        self.completed_fields[element_id] = f"{clean_lbl}={value_desc}"

    def mark_action_done(self, summary: str) -> None:
        """Record a completed non-field UI milestone (e.g. clicked Submit)."""
        clean = (summary or "").strip()
        if clean and clean not in self.completed_actions:
            self.completed_actions.append(clean)

    def mark_url_visited(self, url: Optional[str]) -> None:
        """Record a visited URL (deduplicated preserving order)."""
        clean = (url or "").strip()
        if clean and clean not in self.visited_urls:
            self.visited_urls.append(clean)

    def done_so_far_items(self) -> list[str]:
        """Return formatted 'DONE SO FAR' summary items for the prompt."""
        items: list[str] = []
        if self.completed_fields:
            items.append("Fields filled: " + ", ".join(self.completed_fields.values()))
        if self.completed_actions:
            items.append("Actions completed: " + ", ".join(self.completed_actions[-3:]))
        if self.visited_urls:
            items.append("Pages visited: " + ", ".join(self.visited_urls[-3:]))
        return items

    def evaluate_step(
        self,
        action: SparkAction,
        before_page_sig: str,
        after_page_sig: str,
    ) -> tuple[Optional[str], bool]:
        """Record a completed step and return (corrective_hint, raise_temp).

        Triggers a corrective hint when:
        - The same action is chosen 3 times in a row, OR
        - The page signature has not changed for 4 steps.
        """
        self._last_click_changed_id = (
            action.id
            if isinstance(action, ClickAction) and after_page_sig != before_page_sig
            else None
        )
        self._last_click_changed_sig = (
            after_page_sig
            if isinstance(action, ClickAction) and after_page_sig != before_page_sig
            else None
        )

        act_sig = action_signature(action)
        if act_sig == self._last_action_sig:
            self._repeat_action_count += 1
        else:
            self._last_action_sig = act_sig
            self._repeat_action_count = 1

        if after_page_sig == before_page_sig:
            if self._last_page_sig == after_page_sig:
                self._unchanged_page_count += 1
            else:
                self._last_page_sig = after_page_sig
                self._unchanged_page_count = 2
        else:
            self._last_page_sig = after_page_sig
            self._unchanged_page_count = 0

        if self._repeat_action_count >= 3 or self._unchanged_page_count >= 4:
            self.consecutive_corrective_hints += 1
            if action.action == "extract":
                return (
                    "Stop calling extract. All needed details are already in PAGE, ELEMENTS, TEXT, and LAST ACTIONS; call finish now.",
                    True,
                )
            if action.action == "type":
                return (
                    "Stop repeating type—the field is already filled. Advance to the next step (select, click submit, or call ask_user/finish).",
                    True,
                )
            return REPEAT_HINT_MESSAGE, True

        if after_page_sig != before_page_sig:
            self.consecutive_corrective_hints = 0

        return None, False

    def needs_stuck_escalation(self) -> bool:
        """Return True after 3 corrective hints in a row without progress."""
        return self.consecutive_corrective_hints >= 3

    def reset_stuck(self) -> None:
        """Reset counters after user intervention."""
        self.consecutive_corrective_hints = 0
        self._repeat_action_count = 0
        self._unchanged_page_count = 0


def is_error_page(url: str, title: str, visible_text: str) -> bool:
    """Detect browser error pages (404, 500, about:blank, chrome-error://)."""
    url_low = (url or "").strip().lower()
    if url_low.startswith("chrome-error://") or url_low == "about:blank":
        return True

    title_low = (title or "").strip().lower()
    text_low = (visible_text or "")[:500].lower()

    error_cues = (
        "404 not found",
        "404 error",
        "page not found",
        "500 internal server error",
        "this site can’t be reached",
        "this site can't be reached",
        "err_name_not_resolved",
        "err_connection_refused",
    )
    return any(cue in title_low or cue in text_low for cue in error_cues)


async def verify_subgoal(
    subgoal: str,
    snapshot: Snapshot,
    provider: BaseProvider,
    done_so_far: Sequence[str] = (),
) -> bool:
    """Run a tiny yes/no verification call (max 60 tokens, temp 0) for the active sub-goal."""
    done_block = (
        "\nDone so far:\n" + "\n".join(f"- {d}" for d in done_so_far)
        if done_so_far
        else ""
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Decide if the current sub-goal is satisfied by ELEMENTS/PAGE/TEXT or Done so far. "
                "Any field marked ✓filled or action in Done so far / Submitted! in TEXT is DONE. "
                'Reply JSON only: {"done": true} or {"done": false}.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Sub-goal: {subgoal}{done_block}\n\n"
                f"Snapshot:\n{snapshot.to_prompt(max_prompt_chars=2400)}"
            ),
        },
    ]

    try:
        raw = await asyncio.to_thread(
            _call_chat_json,
            provider,
            messages,
            VERIFY_SUBGOAL_SCHEMA,
            0.0,
            60,
        )
        cleaned = _strip_markdown_fences(raw)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            data = _parse_dict_tolerantly(cleaned[start : end + 1])
            if isinstance(data.get("done"), bool):
                return bool(data["done"])
    except Exception:
        pass
    return False


async def verify_finish(
    task: str,
    snapshot: Snapshot,
    proposed_result: str,
    provider: BaseProvider,
    done_so_far: Sequence[str] = (),
) -> tuple[bool, str]:
    """Verify with a quick LLM check whether the goal is genuinely complete."""
    done_block = (
        "\nDone so far:\n" + "\n".join(f"- {d}" for d in done_so_far)
        if done_so_far
        else ""
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Verify if the browser task is fully finished given the final page snapshot and actions done. "
                "If Done so far shows requested fields/clicks completed and snapshot TEXT shows confirmation "
                "(such as Submitted! / Success), or if read-only task answers from snapshot facts, return done=true. "
                'Reply JSON only: {"done": true/false, "reason": "short explanation"}.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task: {task}\n"
                f"Agent proposed result: {proposed_result}{done_block}\n\n"
                f"Current snapshot:\n{snapshot.to_prompt(max_prompt_chars=2400)}"
            ),
        },
    ]

    try:
        raw = await asyncio.to_thread(
            provider.chat_json,
            messages,
            VERIFY_FINISH_SCHEMA,
            0.0,
        )
        cleaned = _strip_markdown_fences(raw)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            data = _parse_dict_tolerantly(cleaned[start : end + 1])
            if isinstance(data.get("done"), bool):
                return data["done"], str(data.get("reason", ""))
    except Exception:
        pass

    # If verification call fails or returns unparseable output, do not block finish
    return True, ""
