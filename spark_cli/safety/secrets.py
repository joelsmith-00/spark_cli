"""Secrets protection, sensitive field detection, and storage sanitization."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from spark_cli.agent.snapshot import SnapshotElement

BLOCKED_SECRET_LABEL_CUES: tuple[str, ...] = (
    "password",
    "passwd",
    "passcode",
    "otp",
    "one-time",
    "totp",
    "2fa",
    "verification code",
    "card number",
    "credit card",
    "debit card",
    "cvv",
    "cvc",
    "security code",
    "ssn",
    "social security",
    "bank account",
    "routing number",
    "iban",
    "swift",
)

BLOCKED_AUTOCOMPLETE_VALUES: tuple[str, ...] = (
    "current-password",
    "new-password",
    "one-time-code",
    "cc-number",
    "cc-csc",
    "cc-exp",
    "cc-exp-month",
    "cc-exp-year",
)

REDACT_FIELD_CUES: tuple[str, ...] = BLOCKED_SECRET_LABEL_CUES + (
    "secret",
    "token",
    "api key",
    "apikey",
    "email",
    "e-mail",
    "phone",
    "mobile",
    "tel",
)

_RE_GITHUB_TOKEN = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{8,}\b")
_RE_SK_TOKEN = re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{8,}\b")
_RE_AIZA_TOKEN = re.compile(r"\bAIza[0-9A-Za-z_-]{10,}\b")
_RE_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", flags=re.IGNORECASE)
_RE_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-])?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)")
_RE_CARD_DIGITS = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string passes the Luhn card checksum."""
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _looks_like_card_number(candidate: str) -> bool:
    """Detect credit/debit card or long account digit strings (13-19 digits)."""
    digits = re.sub(r"\D", "", candidate)
    if not (13 <= len(digits) <= 19):
        return False
    # Redact if Luhn valid or grouped like 4-4-4-4 or 16+ contiguous digits
    if _passes_luhn(digits):
        return True
    return len(digits) >= 15


def is_blocked_secret_field(el: Optional[SnapshotElement]) -> bool:
    """Return True if element is a password, OTP, card, CVV, SSN, or bank field.

    The agent must NEVER type into these fields directly; it must hand off via
    ``wait_for_human`` so the user types in the browser.
    """
    if el is None:
        return False
    if (el.input_type or "").lower() == "password":
        return True
    if el.value == "***":
        return True
    ac = (el.autocomplete or "").lower().strip()
    if ac and any(tok in ac for tok in BLOCKED_AUTOCOMPLETE_VALUES):
        return True
    lbl = (el.label or "").lower()
    return any(cue in lbl for cue in BLOCKED_SECRET_LABEL_CUES)


def is_redactable_input_field(label: str, value: Optional[str] = None, autocomplete: Optional[str] = None) -> bool:
    """Return True if typed values into this field must be redacted in persisted logs."""
    if value == "***":
        return True
    ac = (autocomplete or "").lower()
    if ac and (ac in BLOCKED_AUTOCOMPLETE_VALUES or ac in ("email", "tel")):
        return True
    lowered = (label or "").lower()
    return any(cue in lowered for cue in REDACT_FIELD_CUES)


def scan_text_for_secrets(text: str) -> list[str]:
    """Scan arbitrary text and return distinct secret categories detected."""
    if not text:
        return []
    found: list[str] = []
    if _RE_GITHUB_TOKEN.search(text):
        found.append("github_token")
    if _RE_SK_TOKEN.search(text):
        found.append("api_key_sk")
    if _RE_AIZA_TOKEN.search(text):
        found.append("google_api_key")
    if _RE_BEARER.search(text):
        found.append("bearer_token")
    if _RE_SSN.search(text):
        found.append("ssn")
    if _RE_EMAIL.search(text):
        found.append("email")
    if _RE_PHONE.search(text):
        found.append("phone")
    for m in _RE_CARD_DIGITS.finditer(text):
        if _looks_like_card_number(m.group(0)):
            found.append("card_number")
            break
    return found


def redact_secrets(text: str) -> str:
    """Redact API tokens, Bearer secrets, cards, SSNs, emails, and phones from text."""
    if not text:
        return text
    out = _RE_GITHUB_TOKEN.sub("[REDACTED_TOKEN]", text)
    out = _RE_SK_TOKEN.sub("[REDACTED_KEY]", out)
    out = _RE_AIZA_TOKEN.sub("[REDACTED_KEY]", out)
    out = _RE_BEARER.sub("Bearer [REDACTED_TOKEN]", out)
    out = _RE_SSN.sub("[REDACTED_SSN]", out)
    out = _RE_EMAIL.sub("[REDACTED_EMAIL]", out)
    out = _RE_PHONE.sub("[REDACTED_PHONE]", out)

    def _mask_card(match: re.Match[str]) -> str:
        val = match.group(0)
        return "[REDACTED_CARD]" if _looks_like_card_number(val) else val

    out = _RE_CARD_DIGITS.sub(_mask_card, out)

    try:
        from spark_cli.docs.profile import profile_redaction_values

        for val in profile_redaction_values():
            if val in out:
                out = out.replace(val, "[REDACTED_PROFILE]")
    except Exception:
        pass
    return out
