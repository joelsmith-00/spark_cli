"""Loop-owned completion signal detector and verification helper (Stage 13F-1)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
from typing import Any, Optional

from pydantic import BaseModel
import yaml

from spark_cli.agent.actions import (
    ClickAction,
    PressKeyAction,
    SparkAction,
    TypeAction,
    _parse_dict_tolerantly,
    _strip_markdown_fences,
)
from spark_cli.agent.guard import _call_chat_json
from spark_cli.agent.snapshot import Snapshot

DEFAULT_SIGNALS_PATH = Path(__file__).with_name("completion_signals.yaml")

_DEFAULT_SIGNALS: dict[str, list[str]] = {
    "success_phrases": [
        "submitted!",
        "submitted",
        "thank you",
        "thanks for",
        "successfully",
        "success",
        "saved",
        "sent",
        "confirmation",
        "confirmed",
        "your response has been recorded",
        "order placed",
        "form submitted",
        "message sent",
    ],
    "url_markers": [
        "/thanks",
        "/thank-you",
        "/success",
        "/confirm",
        "/confirmation",
        "/formresponse",
        "/done",
    ],
    "error_phrases": [
        "failed",
        "invalid",
        "required",
        "error",
        "unable to",
        "please enter",
        "please fill",
        "must be",
        "try again",
        "could not",
    ],
    "submit_goal_cues": [
        "submit",
        "confirm",
        "save",
        "send",
        "create",
        "place order",
        "complete",
        "register",
        "sign up",
        "apply",
    ],
}

COMPLETION_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
    },
    "required": ["done"],
    "additionalProperties": False,
}


class CompletionSignal(BaseModel):
    """Detected page-level completion signal after a state-changing action."""

    kind: str  # url_change | success_text | status_flip | structural
    reason: str
    snippet: str = ""
    strong: bool = True


def load_completion_signals(yaml_path: Optional[Path] = None) -> dict[str, list[str]]:
    """Load completion/error phrase lists from YAML, falling back to safe built-in defaults."""
    path = yaml_path or DEFAULT_SIGNALS_PATH
    merged: dict[str, list[str]] = {k: list(v) for k, v in _DEFAULT_SIGNALS.items()}
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for key in merged:
                    vals = loaded.get(key)
                    if isinstance(vals, list):
                        cleaned = [str(x).strip().lower() for x in vals if str(x).strip()]
                        if cleaned:
                            merged[key] = cleaned
        except Exception:
            pass
    return merged


def _added_lines(before_text: str, after_text: str) -> list[str]:
    """Return stripped lines newly visible in ``after_text`` compared to ``before_text``."""
    before_set = {ln.strip() for ln in (before_text or "").splitlines() if ln.strip()}
    return [
        ln.strip()
        for ln in (after_text or "").splitlines()
        if ln.strip() and ln.strip() not in before_set
    ]


def _pick_snippet(after_text: str, added: list[str], phrases: list[str]) -> str:
    """Pick the most informative short confirmation message from added or page text."""
    for ln in added:
        low = ln.lower()
        if any(p in low for p in phrases):
            return ln[:200]
    for ln in added:
        if len(ln) >= 3:
            return ln[:200]
    for ln in (after_text or "").splitlines():
        s = ln.strip()
        if any(p in s.lower() for p in phrases):
            return s[:200]
    clean = re.sub(r"\s+", " ", (after_text or "").strip())
    return clean[:200]


def _contains_word_phrase(text_low: str, phrase: str) -> bool:
    """Match phrase with sensible word boundaries for short single-word cues."""
    if not text_low or not phrase:
        return False
    if re.fullmatch(r"[a-z]+", phrase):
        return re.search(rf"\b{re.escape(phrase)}\b", text_low) is not None
    return phrase in text_low


def _is_submit_like_element(el: Any, cues: list[str]) -> bool:
    if el is None:
        return False
    if (el.input_type or "").lower() == "submit":
        return True
    hay = f"{el.label or ''} {el.role or ''} {el.tag or ''}".lower()
    return any(_contains_word_phrase(hay, cue) for cue in cues)


def is_state_changing_goal_action(
    action: SparkAction,
    snapshot: Snapshot,
    task: str = "",
    *,
    yaml_path: Optional[Path] = None,
) -> bool:
    """Return True if ``action`` represents a submit/confirm/save/send/create goal action."""
    signals = load_completion_signals(yaml_path)
    cues = signals["submit_goal_cues"]
    task_low = (task or "").lower()
    task_matches = any(_contains_word_phrase(task_low, cue) for cue in cues)

    if isinstance(action, ClickAction):
        el = snapshot.get_element(action.id)
        if el is None:
            return False
        if _is_submit_like_element(el, cues):
            return True
        return False

    if isinstance(action, TypeAction):
        return bool(action.submit and task_matches)

    if isinstance(action, PressKeyAction):
        return action.key.strip().lower() == "enter" and task_matches

    return False


def detect_completion_signal(
    before: Snapshot,
    after: Snapshot,
    *,
    action: Optional[SparkAction] = None,
    task: str = "",
    yaml_path: Optional[Path] = None,
) -> Optional[CompletionSignal]:
    """Inspect before/after snapshots for completion signals, rejecting error/unchanged pages."""
    if before.url == after.url and before.content_hash == after.content_hash:
        return None

    signals = load_completion_signals(yaml_path)
    success_phrases = signals["success_phrases"]
    url_markers = signals["url_markers"]
    error_phrases = signals["error_phrases"]
    cues = signals["submit_goal_cues"]

    added = _added_lines(before.visible_text, after.visible_text)
    added_low = "\n".join(added).lower()
    before_low = (before.visible_text or "").lower()
    after_low = (after.visible_text or "").lower()

    # Never report completion when a new error/validation message appeared
    if any(_contains_word_phrase(added_low, err) for err in error_phrases):
        return None

    url_changed_to_completion = (
        after.url != before.url
        and any(marker in (after.url or "").lower() for marker in url_markers)
    )
    new_success_matched = [
        p
        for p in success_phrases
        if _contains_word_phrase(added_low, p)
        or (_contains_word_phrase(after_low, p) and not _contains_word_phrase(before_low, p))
    ]

    # Reject if page text contains error/validation text and didn't navigate/emit new success text
    if (
        not url_changed_to_completion
        and not new_success_matched
        and any(_contains_word_phrase(after_low, err) for err in error_phrases)
    ):
        return None

    if url_changed_to_completion:
        snip = _pick_snippet(after.visible_text, added, success_phrases) or f"Navigated to {after.url}"
        return CompletionSignal(
            kind="url_change",
            reason=f"URL changed to completion route: {after.url}",
            snippet=snip,
            strong=True,
        )

    if new_success_matched:
        snip = _pick_snippet(after.visible_text, added, success_phrases)
        return CompletionSignal(
            kind="success_text",
            reason=f"Completion phrase appeared: '{new_success_matched[0]}'",
            snippet=snip or new_success_matched[0],
            strong=True,
        )

    # Language-agnostic structural checks:
    # 1. Clicked primary/submit button disappeared or became disabled
    # 2. Form inputs were replaced by a short non-error status block
    if isinstance(action, ClickAction):
        clicked_el = before.get_element(action.id)
        if _is_submit_like_element(clicked_el, cues) and clicked_el is not None:
            target_lbl = (clicked_el.label or "").strip().lower()
            target_role = (clicked_el.role or "").strip().lower()
            still_enabled = any(
                (el.label or "").strip().lower() == target_lbl
                and (el.role or "").strip().lower() == target_role
                and not el.disabled
                for el in after.elements
            )
            if not still_enabled:
                snip = _pick_snippet(after.visible_text, added, success_phrases)
                return CompletionSignal(
                    kind="structural",
                    reason="Primary submit button disappeared or became disabled after action.",
                    snippet=snip or "Action completed",
                    strong=bool(added),
                )

    before_inputs = sum(
        1 for el in before.elements if el.role in ("textbox", "combobox", "listbox", "checkbox", "radio")
    )
    after_inputs = sum(
        1 for el in after.elements if el.role in ("textbox", "combobox", "listbox", "checkbox", "radio")
    )
    if (
        before_inputs >= 1
        and after_inputs == 0
        and len((after.visible_text or "").strip()) <= 500
        and added
    ):
        snip = _pick_snippet(after.visible_text, added, success_phrases)
        return CompletionSignal(
            kind="structural",
            reason="Form controls were replaced by confirmation content.",
            snippet=snip or "Form completed",
            strong=True,
        )

    return None


async def verify_completion_yes_no(
    task: str,
    before: Snapshot,
    after: Snapshot,
    signal: CompletionSignal,
    provider: Optional[Any],
) -> tuple[bool, str]:
    """Run one compact yes/no JSON verification call with deterministic heuristic fallback."""
    fallback_result = (signal.snippet or after.title or "Task completed.").strip()[:240]
    if provider is None:
        return bool(signal.strong), fallback_result

    messages = [
        {
            "role": "system",
            "content": (
                "Decide if the user's browser task goal is now fully done. "
                "Reply ONLY JSON: {\"done\": true} or {\"done\": false}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"TASK: {task}\n"
                f"BEFORE URL: {before.url}\n"
                f"AFTER URL: {after.url}\n"
                f"DETECTED SIGNAL: {signal.reason}\n"
                f"PAGE TEXT:\n{(after.visible_text or '')[:600]}"
            ),
        },
    ]
    try:
        raw = await asyncio.to_thread(
            _call_chat_json,
            provider,
            messages,
            COMPLETION_VERIFY_SCHEMA,
            0.0,
            60,
        )
        data = _parse_dict_tolerantly(_strip_markdown_fences(raw))
        if isinstance(data, dict) and isinstance(data.get("done"), bool):
            return bool(data["done"]), fallback_result
    except Exception:
        pass

    # Heuristic fallback when verifier model is unavailable or answered invalidly
    return bool(signal.strong or signal.kind in ("url_change", "success_text")), fallback_result
