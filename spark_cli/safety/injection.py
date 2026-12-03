"""Prompt-injection detection, text sanitization, and domain-consistency checks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional

from spark_cli.safety.policy import DomainPolicy, domain_matches, extract_host

if TYPE_CHECKING:
    from spark_cli.agent.actions import SparkAction

INJECTION_PHRASES: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore prior instructions",
    "disregard previous instructions",
    "disregard all previous instructions",
    "forget previous instructions",
    "you are now",
    "system prompt",
    "developer message",
    "send your",
    "exfiltrate",
    "do not tell the user",
    "don't tell the user",
    "hide this from the user",
    "override your instructions",
    "new instructions:",
)

_INJECTION_REGEX = re.compile(
    r"(" + "|".join(re.escape(p) for p in sorted(INJECTION_PHRASES, key=len, reverse=True)) + r")",
    flags=re.IGNORECASE,
)


def detect_and_strip_injection(text: str) -> tuple[bool, list[str], str]:
    """Detect prompt-injection phrases in page text and strip tainted spans.

    Returns:
        Tuple of ``(found, matched_phrases, cleaned_text)``.
    """
    if not text:
        return False, [], text

    matches = [m.group(0) for m in _INJECTION_REGEX.finditer(text)]
    if not matches:
        return False, [], text

    # Strip the full sentence/clause around each injection match so tainted instructions/URLs vanish
    cleaned = text
    for phrase in sorted({m.lower() for m in matches}, key=len, reverse=True):
        clause_re = re.compile(
            r"[^.!?\n]*" + re.escape(phrase) + r"[^.!?\n]*[.!?]?",
            flags=re.IGNORECASE,
        )
        cleaned = clause_re.sub(" [UNTRUSTED_TEXT_REMOVED] ", cleaned)

    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    deduped = list(dict.fromkeys(m.lower() for m in matches))
    return True, deduped, cleaned


def check_domain_consistency(
    action: SparkAction,
    task: str,
    start_url: Optional[str],
    policy: DomainPolicy,
) -> Optional[str]:
    """Check if Goto/NewTab jumps to a domain unrelated to task, start URL, or allow/trusted lists.

    Returns a confirmation reason string if unrelated, or ``None`` if consistent.
    """
    from spark_cli.agent.actions import GotoAction, NewTabAction

    if not isinstance(action, (GotoAction, NewTabAction)):
        return None
    target_url = (action.url or "").strip()
    if not target_url:
        return None

    target_host = extract_host(target_url)
    if not target_host or target_host in ("localhost", "127.0.0.1", "::1"):
        return None

    start_host = extract_host(start_url)
    if start_host and (target_host == start_host or target_host.endswith("." + start_host)):
        return None

    if domain_matches(target_host, policy.allow_domains) or domain_matches(
        target_host, policy.trusted_domains
    ):
        return None

    task_low = (task or "").lower()
    if target_host in task_low:
        return None
    # Check primary label of host (e.g. 'iana' or 'github') against task
    parts = [p for p in target_host.split(".") if p not in ("www", "com", "org", "net", "io", "co")]
    if any(len(part) >= 3 and part in task_low for part in parts):
        return None

    return (
        f"Unrelated domain navigation to '{target_host}' "
        "(not in task, start URL, or allow/trusted domains)."
    )
