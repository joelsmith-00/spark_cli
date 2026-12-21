"""Task planner for Spark CLI agent.

Breaks a natural language task into 3-8 short numbered sub-goals in a single
LLM call before the browser loop begins, with safe fallback to a single sub-goal.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from spark_cli.agent.actions import (
    _parse_dict_tolerantly,
    _strip_markdown_fences,
    is_valid_http_url,
)
from spark_cli.providers.base import BaseProvider

PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subgoals": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 4,
        },
        "start_url": {
            "type": ["string", "null"],
        },
    },
    "required": ["subgoals"],
    "additionalProperties": False,
}


class Plan(BaseModel):
    """Structured execution plan tracked throughout an agent run."""

    subgoals: list[str] = Field(default_factory=list)
    current_index: int = 0
    completed: set[int] = Field(default_factory=set)
    start_url: Optional[str] = None

    def mark_done(self, one_based_index: int) -> None:
        """Mark a 1-based sub-goal index as completed and advance current_index."""
        idx = one_based_index - 1
        if 0 <= idx < len(self.subgoals):
            self.completed.add(idx)
            # Advance current_index to the first incomplete sub-goal
            for i in range(len(self.subgoals)):
                if i not in self.completed:
                    self.current_index = i
                    return
            self.current_index = max(0, len(self.subgoals) - 1)

    def current_subgoal(self) -> str:
        """Return the text of the current active sub-goal."""
        if not self.subgoals:
            return ""
        idx = min(max(0, self.current_index), len(self.subgoals) - 1)
        return self.subgoals[idx]

    def to_prompt(self) -> str:
        """Render the numbered plan with completion and current-step markers."""
        lines: list[str] = []
        for idx, goal in enumerate(self.subgoals):
            if idx in self.completed:
                marker = "[x]"
            elif idx == self.current_index:
                marker = "[>]"
            else:
                marker = "[ ]"
            lines.append(f"{idx + 1}. {marker} {goal}")
        return "\n".join(lines)


def _parse_plan_payload(raw: str, fallback_task: str, given_url: Optional[str]) -> Plan:
    """Tolerantly parse planner JSON output into a Plan, falling back on junk."""
    cleaned = _strip_markdown_fences(raw or "")
    if not cleaned:
        return Plan(subgoals=[fallback_task], start_url=given_url)

    subgoals: list[str] = []
    suggested_url: Optional[str] = given_url

    try:
        # Handle direct JSON array ["step 1", "step 2", ...]
        if cleaned.lstrip().startswith("["):
            arr = json.loads(cleaned)
            if isinstance(arr, list):
                subgoals = [str(item).strip() for item in arr if str(item).strip()]
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                data = _parse_dict_tolerantly(cleaned[start : end + 1])
                raw_goals = data.get("subgoals") or data.get("steps") or data.get("plan")
                if isinstance(raw_goals, list):
                    subgoals = [
                        str(item).strip() for item in raw_goals if str(item).strip()
                    ]
                if given_url is None:
                    raw_url = data.get("start_url")
                    if isinstance(raw_url, str) and raw_url.strip():
                        cand = raw_url.strip()
                        if is_valid_http_url(cand):
                            suggested_url = cand
    except Exception:
        subgoals = []

    if not subgoals:
        return Plan(subgoals=[fallback_task], start_url=given_url)

    # Filter out passive "Wait ...", redundant "Navigate to URL ..." sub-goals, and explicitly excluded actions
    nav_pat = r"^\s*(?:wait\b|navigate\s+to\b|go\s+to\s+https?://|open\s+https?://)"
    forb_words: set[str] = set()
    for m_neg in re.finditer(
        r"\b(?:without|not|never)\s+(?:clicking|pressing|selecting|doing|any)?\s*([a-z][a-z0-9_-]{2,24})",
        (fallback_task or "").lower(),
    ):
        forb_words.add(m_neg.group(1))
    filtered: list[str] = []
    for g in subgoals:
        if re.match(r"^\s*wait\b", g, re.I):
            continue
        if given_url and re.match(nav_pat, g, re.I):
            continue
        g_low = g.lower()
        if forb_words and any(re.search(rf"\b{re.escape(fw)}\b", g_low) for fw in forb_words):
            continue
        filtered.append(g)
    if filtered:
        subgoals = filtered

    # Keep between 1 and 4 concise sub-goals, stripping pre-snapshot "[ID]" hallucinations
    trimmed_goals = [re.sub(r"\[\d+\]\s*", "", g)[:120].strip() for g in subgoals[:4]]
    return Plan(subgoals=trimmed_goals, start_url=suggested_url)


async def create_plan(
    task: str,
    url: Optional[str],
    provider: BaseProvider,
    hints: Sequence[str] = (),
) -> Plan:
    """Generate at most 4 concrete UI outcome sub-goals, skipping LLM planning for short tasks."""
    if len((task or "").split()) < 12:
        return Plan(subgoals=[task], start_url=url)

    hint_block = ""
    if hints:
        hint_block = "\nHints:\n" + "\n".join(f"- {h}" for h in hints[:3])

    url_line = f"Target URL: {url}" if url else "Target URL: none (suggest a start_url if obvious, else null)"

    messages = [
        {
            "role": "system",
            "content": (
                "Break ONLY the given Task into 1 to 4 concrete UI outcome sub-goals "
                "(e.g. 'Type Spark in search box and click Search', 'Click Result 2', 'Submit form'). "
                "Use ONLY names, queries, and targets from the Task; NEVER copy unrelated button labels or URLs from Hints or examples. "
                "NEVER emit sub-goals for actions that the Task explicitly says WITHOUT or NOT to do. "
                "If the task asks to search, enter, or type text before clicking, put typing FIRST. "
                "If a wizard or form has >4 actions, combine each page's 'Fill <field> and click Next' into ONE sub-goal so the final Submit/Finish step always fits inside 4 sub-goals. "
                "Never emit 'Wait for ...' or 'Navigate to URL' sub-goals (target URL is already open). "
                "Return JSON only: {\"subgoals\": [\"...\"], \"start_url\": \"https://...\" or null}."
            ),
        },
        {
            "role": "user",
            "content": f"Task: {task}\n{url_line}{hint_block}",
        },
    ]

    try:
        raw = await asyncio.to_thread(
            provider.chat_json,
            messages,
            PLAN_JSON_SCHEMA,
            0.1,
        )
        return _parse_plan_payload(raw, fallback_task=task, given_url=url)
    except Exception:
        return Plan(subgoals=[task], start_url=url)
