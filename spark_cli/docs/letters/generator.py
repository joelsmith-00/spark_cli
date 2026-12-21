"""Forced-JSON letter content generator, natural date parser, and interactive approval UI."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.config import ensure_spark_home, get_outputs_dir
from spark_cli.docs.letters.templates import LetterTemplate, get_letter_template
from spark_cli.docs.profile import UserProfile, load_user_profile, save_user_profile
from spark_cli.providers.base import BaseProvider
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

LENGTH_WORD_TARGETS: dict[str, tuple[int, int]] = {
    "short": (60, 140),
    "normal": (150, 250),
    "long": (260, 420),
}

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_WEEKDAYS: dict[str, int] = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

_SUSPECT_HALLUCINATED_NAMES = {
    "john doe",
    "jane doe",
    "jane smith",
    "john smith",
    "your name",
    "[your name]",
    "applicant name",
    "abc company",
    "xyz company",
    "xyz corp",
    "example",
    "n/a",
    "unknown",
    "none",
}

_AMBIGUOUS_DATE_CUES = (
    r"\bmaybe\b",
    r"\bpossibly\b",
    r"\bor\b",
    r"\bsometime\b",
    r"\blater\b",
    r"\bsoon\b",
    r"\btbd\b",
    r"\bnot sure\b",
    r"\bnext week\b",
    r"\bnext month\b",
    r"\bfew days\b",
)


def _has_ambiguous_date_cue(text: str) -> bool:
    low = (text or "").lower()
    return any(re.search(pat, low) for pat in _AMBIGUOUS_DATE_CUES)


class LetterSpec(BaseModel):
    """Structured formal letter specification."""

    letter_type: Literal[
        "leave",
        "permission",
        "resignation",
        "bonafide",
        "event_permission",
        "complaint",
        "recommendation",
        "custom",
    ] = "leave"
    sender_name: str
    sender_designation: str = ""
    sender_organization: str = ""
    sender_phone: str = ""
    sender_city: str = ""
    recipient_name: str = ""
    recipient_title: str
    recipient_org: str = ""
    date: str
    subject: str
    salutation: str
    paragraphs: list[str] = Field(..., min_length=1, max_length=6)
    closing: str
    signature: str
    length: Literal["short", "normal", "long"] = "normal"
    tone: Literal["formal", "respectful", "firm"] = "formal"
    language: str = "English"
    fields: dict[str, str] = Field(default_factory=dict)


class LetterGenerationResult(BaseModel):
    """Output wrapper tracking generated spec plus whether fields were missing."""

    spec: LetterSpec
    had_missing_fields: bool = False
    missing_fields: list[str] = Field(default_factory=list)


EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "letter_type": {
            "type": "string",
            "enum": [
                "leave",
                "permission",
                "resignation",
                "bonafide",
                "event_permission",
                "complaint",
                "recommendation",
                "custom",
            ],
        },
        "recipient_name": {"type": ["string", "null"]},
        "recipient_title": {"type": ["string", "null"]},
        "recipient_org": {"type": ["string", "null"]},
        "sender_name": {"type": ["string", "null"]},
        "reason": {"type": ["string", "null"]},
        "purpose": {"type": ["string", "null"]},
        "raw_dates": {"type": ["string", "null"]},
        "last_working_day": {"type": ["string", "null"]},
        "certificate_type": {"type": ["string", "null"]},
        "event_name": {"type": ["string", "null"]},
        "event_date": {"type": ["string", "null"]},
        "venue": {"type": ["string", "null"]},
        "issue_summary": {"type": ["string", "null"]},
        "incident_date": {"type": ["string", "null"]},
        "target_program_or_role": {"type": ["string", "null"]},
        "deadline": {"type": ["string", "null"]},
        "brief": {"type": ["string", "null"]},
    },
    "required": ["letter_type"],
}

BODY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "paragraphs": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
        },
    },
    "required": ["subject", "paragraphs"],
}


def _resolve_month_day(day: int, month: int, year: Optional[int], ref: date) -> Optional[date]:
    try:
        if year is not None:
            return date(year, month, day)
        candidate = date(ref.year, month, day)
        if candidate < ref - timedelta(days=30):
            candidate = date(ref.year + 1, month, day)
        return candidate
    except ValueError:
        return None


def _has_ambiguous_date_cue(low: str) -> bool:
    """Return True if ``low`` contains vague or non-committal date wording."""
    for pat in _AMBIGUOUS_DATE_CUES:
        if pat == r"\bor\b":
            # Treat "Monday or Tuesday" / "12 or 13 December" as ambiguous, not "fever or cold"
            if re.search(
                r"\b(?:\d{1,2}|monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|friday|fri|saturday|sat|sunday|sun|today|tomorrow|week|month)\s+or\s+"
                r"(?:\d{1,2}|monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|friday|fri|saturday|sat|sunday|sun|today|tomorrow|week|month)\b",
                low,
            ):
                return True
            continue
        if re.search(pat, low):
            return True
    return False


def _resolve_ordinal_day(day: int, ref: date) -> Optional[date]:
    """Resolve an explicit ordinal day without month name ('12th') on or after ``ref``."""
    if day < 1 or day > 31:
        return None
    year, month = ref.year, ref.month
    for offset in range(4):
        m = ((month - 1 + offset) % 12) + 1
        y = year + ((month - 1 + offset) // 12)
        try:
            cand = date(y, m, day)
        except ValueError:
            continue
        if cand >= ref:
            return cand
    return None


def normalize_recipient_title(request: str, extracted_title: str) -> str:
    """Resolve canonical recipient role from prompt/abbreviations; never default to Manager."""
    req = (request or "").strip()
    ext = (extracted_title or "").strip()

    abbr_map = {
        "md": "Managing Director",
        "m.d": "Managing Director",
        "m.d.": "Managing Director",
        "hod": "Head of the Department",
        "h.o.d": "Head of the Department",
        "h.o.d.": "Head of the Department",
        "hr": "Human Resources Manager",
        "ceo": "Chief Executive Officer",
    }

    role_patterns: list[tuple[str, str]] = [
        (r"\b(?:to\s+)?(?:my|the|our)?\s*m\.?d\.?\b|\bmanaging\s+director\b", "Managing Director"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*h\.?o\.?d\.?\b|\bhead\s+of\s+(?:the\s+)?department\b", "Head of the Department"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*hr\s+manager\b", "HR Manager"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*hr\b", "Human Resources Manager"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*vice\s+principal\b", "Vice Principal"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*principal\b", "Principal"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*dean\b", "Dean"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*class\s+teacher\b", "Class Teacher"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*teacher\b", "Teacher"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*professor\b", "Professor"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*c\.?e\.?o\.?\b|\bchief\s+executive\s+officer\b", "Chief Executive Officer"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*engineering\s+manager\b", "Engineering Manager"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*reporting\s+manager\b", "Reporting Manager"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*director\b", "Director"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*manager\b", "Manager"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*supervisor\b", "Supervisor"),
        (r"\b(?:to\s+)?(?:my|the|our)?\s*team\s+lead\b", "Team Lead"),
    ]

    for pat, canonical in role_patterns:
        if re.search(pat, req, flags=re.IGNORECASE):
            return canonical

    ext_low = ext.lower()
    if ext_low in abbr_map:
        return abbr_map[ext_low]

    if ext_low == "manager" and not re.search(r"\bmanager\b", req, flags=re.IGNORECASE):
        # Prevent LLM from silently defaulting arbitrary recipients to "Manager"
        ext = ""

    if not ext:
        m_rec = re.search(
            r"\bto\s+(?:my|the)\s+([a-zA-Z][a-zA-Z .]{1,35}?)(?=\s+(?:for|on|about|regarding|because|due|that|since|to)\b|[.,]|$)",
            req,
            flags=re.IGNORECASE,
        )
        if m_rec:
            cand = m_rec.group(1).strip()
            if cand.lower() in abbr_map:
                return abbr_map[cand.lower()]
            if cand.lower() not in ("take", "request", "apply", "write", "attend"):
                return cand if cand.isupper() else cand.title()
        return ""

    return ext


def _strip_greeting_and_signoff(
    paragraphs: list[str],
    *,
    sender_name: str,
    closing: str,
) -> list[str]:
    """Remove duplicate greetings, closings, or sender signatures accidentally generated in body."""
    greet_re = re.compile(
        r"^(?:dear|respected)\s+[^,\n.!?;:]{1,60}[,:]?\s*"
        r"|^to\s+whom\s+it\s+may\s+concern[,:]?\s*"
        r"|(?:^(?:hello|hi)\b[^,\n.!?]{0,40}[,:]?\s*)",
        re.IGNORECASE,
    )
    closing_head = re.escape(closing.strip().rstrip(",").lower()) if closing else "yours sincerely"
    signoff_line_re = re.compile(
        rf"^(?:{closing_head}|yours\s+(?:sincerely|faithfully|truly|obediently)"
        r"|sincerely|warm\s+regards|best\s+regards|kind\s+regards|regards"
        r"|thanking\s+you|respectfully(?:\s+yours)?)\b[,:\s]*$",
        re.IGNORECASE,
    )
    inline_signoff_re = re.compile(
        r"(?:\n+|\s{2,})(?:yours\s+(?:sincerely|faithfully|truly|obediently)|sincerely|warm\s+regards|best\s+regards|kind\s+regards)\b[,:\s].*$",
        re.IGNORECASE | re.DOTALL,
    )
    sender_clean = (sender_name or "").strip().lower()

    cleaned: list[str] = []
    for idx, raw_p in enumerate(paragraphs):
        lines = [ln.strip() for ln in str(raw_p).splitlines() if ln.strip()]
        kept_lines: list[str] = []
        stop_after = False
        for li, ln in enumerate(lines):
            if idx == 0 and li == 0:
                ln = greet_re.sub("", ln).strip()
                if not ln:
                    continue
            elif greet_re.match(ln) and len(ln) < 70 and (ln.endswith(",") or ln.endswith(":")):
                continue
            if signoff_line_re.match(ln):
                stop_after = True
                break
            if sender_clean and not sender_clean.startswith("[missing:") and ln.lower() == sender_clean:
                continue
            ln = inline_signoff_re.sub("", ln).strip()
            if ln:
                kept_lines.append(ln)
        if kept_lines:
            joined = " ".join(kept_lines).strip()
            if sender_clean and not sender_clean.startswith("[missing:") and joined.lower() == sender_clean:
                continue
            cleaned.append(joined)
        if stop_after:
            break
    return cleaned


def _format_event_date_span(fields: dict[str, str]) -> tuple[str, str, str]:
    """Return ``(primary_date, end_date, span_label)`` from validated letter fields."""
    primary = ""
    end_d = ""
    for dk in ("start_date", "last_working_day", "event_date", "incident_date", "deadline"):
        val = str(fields.get(dk) or "").strip()
        if val and not val.startswith("[MISSING:"):
            primary = val
            if dk == "start_date":
                ev = str(fields.get("end_date") or "").strip()
                if ev and ev != val and not ev.startswith("[MISSING:"):
                    end_d = ev
            break
    if primary and end_d:
        return primary, end_d, f"{primary} to {end_d}"
    return primary, "", primary


def parse_natural_dates(
    raw_text: str,
    *,
    today: Optional[date] = None,
) -> tuple[list[str], bool]:
    """Parse explicit or natural-language dates relative to ``today``.

    Returns:
        ``(formatted_dates, is_ambiguous)``. Ambiguous strings return ``([], True)``.
    """
    ref = today or date.today()
    text = (raw_text or "").strip()
    if not text:
        return [], False

    low = text.lower()
    if _has_ambiguous_date_cue(low):
        return [], True

    # ISO YYYY-MM-DD dates
    iso_matches = re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if iso_matches:
        parsed_iso: list[str] = []
        for y_s, m_s, d_s in iso_matches:
            try:
                parsed_iso.append(date(int(y_s), int(m_s), int(d_s)).strftime("%d %B %Y"))
            except ValueError:
                return [], True
        return parsed_iso, False

    # Numeric slash/hyphen dates: "12/12", "12/12/2026", "12-12-2026"
    num_matches = list(re.finditer(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", low))
    if num_matches:
        parsed_num: list[str] = []
        for nm in num_matches:
            p1, p2 = int(nm.group(1)), int(nm.group(2))
            y_raw = nm.group(3)
            yr: Optional[int] = None
            if y_raw:
                yr = int(y_raw) + 2000 if len(y_raw) == 2 else int(y_raw)
            if 1 <= p2 <= 12 and 1 <= p1 <= 31:
                dt = _resolve_month_day(p1, p2, yr, ref)
            elif 1 <= p1 <= 12 and 1 <= p2 <= 31:
                dt = _resolve_month_day(p2, p1, yr, ref)
            else:
                return [], True
            if dt is None:
                return [], True
            fmt = dt.strftime("%d %B %Y")
            if fmt not in parsed_num:
                parsed_num.append(fmt)
        return parsed_num, False

    if re.search(r"\btoday\b", low):
        return [ref.strftime("%d %B %Y")], False
    if re.search(r"\btomorrow\b", low):
        return [(ref + timedelta(days=1)).strftime("%d %B %Y")], False

    # Two or more explicit "<day> <month>" tokens (handles "from 12 December to 14 December")
    single_pat = r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-zA-Z]+)(?:\s+(\d{4}))?\b"
    single_hits = [m for m in re.finditer(single_pat, low) if m.group(2).lower() in _MONTHS]
    if len(single_hits) >= 2:
        parsed_multi_toks: list[str] = []
        for sm in single_hits:
            dt = _resolve_month_day(
                int(sm.group(1)),
                _MONTHS[sm.group(2).lower()],
                int(sm.group(3)) if sm.group(3) else None,
                ref,
            )
            if dt is None:
                return [], True
            fmt = dt.strftime("%d %B %Y")
            if fmt not in parsed_multi_toks:
                parsed_multi_toks.append(fmt)
        return parsed_multi_toks, False

    # Multi-day with shared month name: "12 and 13 December", "from 12 to 14 Dec 2026"
    m_multi = re.search(
        r"\b(?:from\s+)?(\d{1,2})(?:st|nd|rd|th)?\s*(?:and|&|to|-)\s*(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-zA-Z]+)(?:,?\s*(\d{4}))?\b",
        low,
    )
    if m_multi:
        d1, d2 = int(m_multi.group(1)), int(m_multi.group(2))
        mon = _MONTHS.get(m_multi.group(3).lower())
        yr = int(m_multi.group(4)) if m_multi.group(4) else None
        if mon is not None:
            dt1 = _resolve_month_day(d1, mon, yr, ref)
            dt2 = _resolve_month_day(d2, mon, yr, ref)
            if dt1 and dt2:
                return [dt1.strftime("%d %B %Y"), dt2.strftime("%d %B %Y")], False
        return [], True

    if len(single_hits) == 1:
        sm = single_hits[0]
        dt1 = _resolve_month_day(
            int(sm.group(1)),
            _MONTHS[sm.group(2).lower()],
            int(sm.group(3)) if sm.group(3) else None,
            ref,
        )
        if dt1:
            return [dt1.strftime("%d %B %Y")], False
        return [], True

    # Month first: "December 12", "Dec 12 and 14, 2026"
    m_mon_first = re.search(
        r"\b([a-zA-Z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*(?:and|&|to|-)\s*(\d{1,2})(?:st|nd|rd|th)?)?(?:,?\s*(\d{4}))?\b",
        low,
    )
    if m_mon_first and m_mon_first.group(1).lower() in _MONTHS:
        mon = _MONTHS[m_mon_first.group(1).lower()]
        d1 = int(m_mon_first.group(2))
        d2 = int(m_mon_first.group(3)) if m_mon_first.group(3) else None
        yr = int(m_mon_first.group(4)) if m_mon_first.group(4) else None
        dt1 = _resolve_month_day(d1, mon, yr, ref)
        if not dt1:
            return [], True
        if d2 is not None:
            dt2 = _resolve_month_day(d2, mon, yr, ref)
            if not dt2:
                return [], True
            return [dt1.strftime("%d %B %Y"), dt2.strftime("%d %B %Y")], False
        return [dt1.strftime("%d %B %Y")], False

    # Relative weekday: "next Monday", "this Friday"
    wd_match = re.search(
        r"\b(this|next)?\s*(monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|friday|fri|saturday|sat|sunday|sun)\b",
        low,
    )
    if wd_match:
        mod = (wd_match.group(1) or "").strip()
        target_wd = _WEEKDAYS[wd_match.group(2)]
        days_ahead = (target_wd - ref.weekday()) % 7
        if mod == "next":
            days_ahead = days_ahead + 7 if days_ahead == 0 else (days_ahead + 7 if days_ahead < 3 else days_ahead)
        elif days_ahead == 0 and mod != "this":
            days_ahead = 7
        return [(ref + timedelta(days=days_ahead)).strftime("%d %B %Y")], False

    # Bare ordinal day without month name: "12th", "on the 12th"
    ord_hits = re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)\b", low)
    if ord_hits:
        parsed_ord: list[str] = []
        for ds in ord_hits:
            dt_ord = _resolve_ordinal_day(int(ds), ref)
            if dt_ord is None:
                return [], True
            fmt = dt_ord.strftime("%d %B %Y")
            if fmt not in parsed_ord:
                parsed_ord.append(fmt)
        return parsed_ord, False

    return [], True


def _clean_extracted_value(val: Any, *, request_text: str, profile: UserProfile) -> str:
    """Reject empty or likely hallucinated facts not grounded in prompt/profile."""
    if val is None:
        return ""
    s = str(val).strip()
    if not s:
        return ""
    low = s.lower()
    if low in _SUSPECT_HALLUCINATED_NAMES and low not in request_text.lower():
        if low not in (profile.full_name or "").lower() and low not in (profile.organization or "").lower():
            return ""
    return s


def _infer_letter_type_from_text(request: str, model_type: str) -> str:
    low = request.lower()
    if "resign" in low:
        return "resignation"
    if "bonafide" in low or "certificate" in low:
        return "bonafide"
    if "event" in low and "permission" in low:
        return "event_permission"
    if "complaint" in low or "grievance" in low:
        return "complaint"
    if "recommend" in low or "lor" in low:
        return "recommendation"
    if "permission" in low and "leave" not in low:
        return "permission"
    if "leave" in low:
        return "leave"
    return get_letter_template(model_type).letter_type


async def _extract_request_fields(
    request: str,
    provider: BaseProvider,
    *,
    today: date,
) -> dict[str, Any]:
    messages = [
        {
            "role": "system",
            "content": (
                "Extract explicitly stated facts for a formal letter into JSON. "
                "NEVER guess or invent any name, date, title, organization, or reason that "
                "is not explicitly written in the user's request. Use null when not stated."
            ),
        },
        {
            "role": "user",
            "content": f"Today is {today.isoformat()}.\nUser request: {request}",
        },
    ]
    from spark_cli.rag.grounded import resolve_fast_provider

    extract_prov = resolve_fast_provider(provider)
    try:
        raw = await asyncio.to_thread(extract_prov.chat_json, messages, EXTRACTION_JSON_SCHEMA, 0.0)
        data = _parse_dict_tolerantly(raw)
        if not isinstance(data, dict):
            return {"letter_type": _infer_letter_type_from_text(request, "custom")}
        return data
    except Exception:
        return {"letter_type": _infer_letter_type_from_text(request, "custom")}


async def _generate_subject_and_paragraphs(
    *,
    template: LetterTemplate,
    fields: dict[str, str],
    tone: str,
    length: str,
    language: str,
    provider: BaseProvider,
    rewrite_instruction: str = "",
) -> tuple[str, list[str]]:
    min_w, max_w = LENGTH_WORD_TARGETS.get(length, (150, 250))
    safe_facts = {k: v for k, v in fields.items() if v}
    primary_dt, end_dt, span_dt = _format_event_date_span(safe_facts)
    date_rule = (
        f" CRITICAL: The event/leave/effective date MUST be written as '{span_dt}' "
        "in both subject and paragraphs (do NOT substitute today's date)."
        if span_dt
        else ""
    )
    has_missing_marker = any(
        isinstance(v, str) and v.startswith("[MISSING:") for v in safe_facts.values()
    )
    missing_rule = (
        " Keep any [MISSING: ...] markers verbatim if present."
        if has_missing_marker
        else " Write clean natural prose with NO bracketed placeholders."
    )
    extra = f"\nRewrite feedback from user: {rewrite_instruction}" if rewrite_instruction else ""
    messages = [
        {
            "role": "system",
            "content": (
                "Return ONLY JSON with `subject` and `paragraphs` (array of strings). "
                "Write ONLY body paragraphs and subject line. Do NOT include date, To address, "
                "salutation ('Dear ...'), closing ('Yours sincerely'), or sender signature inside `paragraphs`. "
                "Do NOT invent any personal names, dates, IDs, venues, or reasons beyond the facts provided."
                + date_rule
                + missing_rule
            ),
        },
        {
            "role": "user",
            "content": (
                f"Letter type: {template.label}\n"
                f"Tone: {tone}\n"
                f"Language: {language}\n"
                f"Target total body length: {min_w}-{max_w} words ({length})\n"
                f"Facts (JSON):\n{json.dumps(safe_facts, indent=2)}"
                f"{extra}"
            ),
        },
    ]
    raw = await asyncio.to_thread(provider.chat_json, messages, BODY_JSON_SCHEMA, 0.2)
    data = _parse_dict_tolerantly(raw)
    subject = ""
    paragraphs: list[str] = []
    if isinstance(data, dict):
        subject = str(data.get("subject") or "").strip()
        raw_paras = data.get("paragraphs")
        if isinstance(raw_paras, list):
            paragraphs = [str(p).strip() for p in raw_paras if str(p).strip()]

    if not subject:
        subject = f"{template.label}"
    if not paragraphs:
        reason = safe_facts.get("reason") or safe_facts.get("purpose") or safe_facts.get("brief") or template.label
        paragraphs = [f"I am writing to respectfully submit this {template.label.lower()} regarding {reason}."]
    # Preserve explicit [MISSING: ...] placeholders if a model omitted them
    joined_body = " ".join(paragraphs)
    missing_markers = [
        v
        for k, v in safe_facts.items()
        if isinstance(v, str)
        and v.startswith("[MISSING:")
        and k not in ("sender_name", "recipient_title")
        and v not in joined_body
    ]
    if missing_markers:
        paragraphs = [*paragraphs, "Details required: " + ", ".join(missing_markers)]
    return subject, paragraphs[:5]


def assemble_letter_spec(
    *,
    template: LetterTemplate,
    profile: UserProfile,
    fields: dict[str, str],
    subject: str,
    paragraphs: list[str],
    length: Literal["short", "normal", "long"] = "normal",
    tone: Literal["formal", "respectful", "firm"] = "formal",
    language: str = "English",
    today: Optional[date] = None,
) -> LetterSpec:
    """Deterministically assemble complete LetterSpec from verified fields and body JSON."""
    ref = today or date.today()
    header_date = ref.strftime("%d %B %Y")
    sender_name = fields.get("sender_name") or profile.full_name or "[MISSING: sender_name]"
    sender_desig = fields.get("sender_designation") or profile.designation
    sender_org = fields.get("sender_organization") or profile.organization
    sender_phone = fields.get("sender_phone") or profile.phone
    sender_city = fields.get("sender_city") or profile.city

    recipient_name = fields.get("recipient_name", "")
    recipient_title = fields.get("recipient_title") or "[MISSING: recipient_title]"
    recipient_org = fields.get("recipient_org", "")

    if recipient_name and not recipient_name.startswith("[MISSING:"):
        salutation = f"Dear {recipient_name},"
    else:
        salutation = "Dear Sir/Madam,"

    # Strip any duplicate salutation, closing, or sender name from generated body paragraphs
    clean_paras = _strip_greeting_and_signoff(
        list(paragraphs),
        sender_name=sender_name,
        closing=template.default_closing,
    )
    if not clean_paras:
        clean_paras = list(paragraphs)

    # Ensure explicit leave/event date(s) appear in subject and body (never replaced by today's header date)
    primary_dt, end_dt, span_dt = _format_event_date_span(fields)
    clean_subject = (subject or template.label).strip()
    if span_dt:
        short_primary = " ".join(primary_dt.split()[:2])  # e.g. "12 December"
        header_short = " ".join(header_date.split()[:2])
        if header_date != primary_dt:
            clean_subject = clean_subject.replace(header_date, span_dt)
            if header_short and header_short != short_primary:
                clean_subject = re.sub(rf"\b{re.escape(header_short)}(?:\s+\d{{4}})?\b", span_dt, clean_subject)
            clean_paras = [
                re.sub(
                    rf"\b{re.escape(header_short)}(?:\s+\d{{4}})?\b",
                    span_dt,
                    p.replace(header_date, span_dt),
                )
                if header_short
                else p.replace(header_date, span_dt)
                for p in clean_paras
            ]
        if short_primary.lower() not in clean_subject.lower() and primary_dt.lower() not in clean_subject.lower():
            clean_subject = f"{clean_subject} ({span_dt})"
        if end_dt:
            short_end = " ".join(end_dt.split()[:2])
            if short_end.lower() not in clean_subject.lower():
                clean_subject = f"{clean_subject} to {end_dt}"

        joined_paras = " ".join(clean_paras).lower()
        missing_primary = short_primary.lower() not in joined_paras
        missing_end = bool(end_dt and " ".join(end_dt.split()[:2]).lower() not in joined_paras)
        if missing_primary or missing_end:
            clean_paras[0] = f"{clean_paras[0].rstrip()} (Date(s): {span_dt}.)"

    subject = clean_subject
    paragraphs = clean_paras

    sig_lines = [sender_name]
    if sender_desig:
        sig_lines.append(sender_desig)
    if sender_org:
        sig_lines.append(sender_org)
    if sender_phone:
        sig_lines.append(sender_phone)
    signature = "\n".join(sig_lines)

    return LetterSpec(
        letter_type=template.letter_type,  # type: ignore[arg-type]
        sender_name=sender_name,
        sender_designation=sender_desig,
        sender_organization=sender_org,
        sender_phone=sender_phone,
        sender_city=sender_city,
        recipient_name=recipient_name,
        recipient_title=recipient_title,
        recipient_org=recipient_org,
        date=header_date,
        subject=subject,
        salutation=salutation,
        paragraphs=paragraphs,
        closing=template.default_closing,
        signature=signature,
        length=length,
        tone=tone,
        language=language,
        fields=fields,
    )


def render_letter_text(spec: LetterSpec) -> str:
    """Assemble standard formal letter plain text from ``LetterSpec``."""
    lines: list[str] = []
    if spec.sender_city:
        lines.append(f"{spec.sender_city}")
    lines.append(spec.date)
    lines.append("")

    lines.append("To,")
    if spec.recipient_name:
        lines.append(spec.recipient_name)
    lines.append(spec.recipient_title)
    if spec.recipient_org:
        lines.append(spec.recipient_org)
    lines.append("")

    lines.append(spec.salutation)
    lines.append("")
    lines.append(f"Subject: {spec.subject}")
    lines.append("")

    for para in spec.paragraphs:
        lines.append(para)
        lines.append("")

    lines.append(spec.closing)
    lines.append("")
    lines.extend(spec.signature.splitlines())
    return "\n".join(lines).rstrip() + "\n"


async def generate_letter_spec(
    request: str,
    *,
    provider: BaseProvider,
    length: Literal["short", "normal", "long"] = "normal",
    tone: Literal["formal", "respectful", "firm"] = "formal",
    language: str = "English",
    ask_missing: bool = True,
    input_fn: Optional[Callable[[str], str]] = None,
    console: Optional[Console] = None,
    today: Optional[date] = None,
    persist_profile: Optional[bool] = None,
) -> LetterGenerationResult:
    """Extract facts, ask ONLY missing fields, parse dates, and generate body JSON."""
    ref_date = today or date.today()
    out_console = console or create_console()
    profile = load_user_profile()

    extracted = await _extract_request_fields(request, provider, today=ref_date)
    letter_type = _infer_letter_type_from_text(request, str(extracted.get("letter_type") or "custom"))
    template = get_letter_template(letter_type)

    fields: dict[str, str] = {}
    for k, v in extracted.items():
        if k == "letter_type":
            continue
        cleaned = _clean_extracted_value(v, request_text=request, profile=profile)
        if cleaned:
            fields[k] = cleaned

    if profile.full_name and "sender_name" not in fields:
        fields["sender_name"] = profile.full_name
    if profile.designation:
        fields["sender_designation"] = profile.designation
    if profile.organization:
        fields["sender_organization"] = profile.organization
    if profile.phone:
        fields["sender_phone"] = profile.phone
    if profile.city:
        fields["sender_city"] = profile.city

    # Parse natural-language dates cleanly; ambiguous dates become missing so user is asked
    date_field_map = {
        "leave": ("start_date", "end_date"),
        "permission": ("start_date", "end_date"),
        "resignation": ("last_working_day", None),
        "event_permission": ("event_date", None),
        "complaint": ("incident_date", None),
        "recommendation": ("deadline", None),
    }
    primary_date_key, end_date_key = date_field_map.get(template.letter_type, ("start_date", None))
    # Prioritize explicit unambiguous dates found verbatim in the user's request
    req_dates, req_amb = parse_natural_dates(request, today=ref_date)
    if req_amb:
        fields.pop("raw_dates", None)
        fields.pop(primary_date_key, None)
        if end_date_key:
            fields.pop(end_date_key, None)
    elif req_dates:
        fields[primary_date_key] = req_dates[0]
        if len(req_dates) > 1 and end_date_key:
            fields[end_date_key] = req_dates[-1]
    else:
        raw_date_str = fields.get("raw_dates") or fields.get(primary_date_key) or ""
        if raw_date_str:
            parsed_dates, ambiguous = parse_natural_dates(raw_date_str, today=ref_date)
            if ambiguous or not parsed_dates:
                fields.pop("raw_dates", None)
                fields.pop(primary_date_key, None)
                if end_date_key:
                    fields.pop(end_date_key, None)
            else:
                fields[primary_date_key] = parsed_dates[0]
                if len(parsed_dates) > 1 and end_date_key:
                    fields[end_date_key] = parsed_dates[-1]

    norm_title = normalize_recipient_title(request, str(fields.get("recipient_title") or ""))
    if norm_title:
        fields["recipient_title"] = norm_title
    else:
        fields.pop("recipient_title", None)

    if template.letter_type == "leave" and not fields.get("reason"):
        m_why = re.search(
            r"\b(?:because of|due to)\s+(?:a\s+|an\s+)?([^.,;]+)",
            request,
            flags=re.IGNORECASE,
        )
        if m_why:
            fields["reason"] = m_why.group(1).strip()

    if template.letter_type == "bonafide":
        if not fields.get("certificate_type") and re.search(r"\bbonafide\b", request, re.I):
            fields["certificate_type"] = "Bonafide Certificate"
        if not fields.get("purpose"):
            m_pur = re.search(
                r"\b(?:for|purpose\s+of)\s+(?:a\s+|an\s+|the\s+)?([^.,;]+)",
                request,
                flags=re.IGNORECASE,
            )
            if m_pur:
                cand_pur = re.sub(
                    r"^(?:letter|request|certificate)\s+(?:to\s+\S+\s+)?",
                    "",
                    m_pur.group(1).strip(),
                    flags=re.IGNORECASE,
                ).strip()
                if cand_pur:
                    fields["purpose"] = cand_pur

    if template.letter_type == "permission" and not fields.get("purpose"):
        # Split on every 'for ' clause so "for 15 December for attending seminar" doesn't swallow the second 'for'
        for raw_seg in reversed(re.split(r"\bfor\s+", request, flags=re.IGNORECASE)[1:]):
            cp = re.split(r"[.,;]", raw_seg, maxsplit=1)[0].strip()
            if not cp:
                continue
            # Strip trailing date prepositions like "... on 15 December"
            cp_nodate = re.sub(
                r"\s+\b(?:on|from|between|during)\s+.+$",
                "",
                cp,
                flags=re.IGNORECASE,
            ).strip()
            candidate = cp_nodate if (cp_nodate and parse_natural_dates(cp, today=ref_date)[0]) else cp
            if candidate and not parse_natural_dates(candidate, today=ref_date)[0]:
                fields["purpose"] = candidate
                break

    if template.letter_type == "event_permission" and not fields.get("event_name"):
        m_ev = re.search(
            r"\b(?:for|regarding)\s+(?:the\s+|a\s+|an\s+)?([^.,;]+?)(?:\s+on\b|\s+at\b|$)",
            request,
            flags=re.IGNORECASE,
        )
        if m_ev and m_ev.group(1).strip():
            fields["event_name"] = m_ev.group(1).strip()

    # Required fields to verify: template required fields + sender_name if absent
    required_to_check = list(template.required_fields)
    if not fields.get("sender_name"):
        required_to_check.insert(0, "sender_name")

    missing = [f for f in required_to_check if not fields.get(f)]
    had_missing = bool(missing)

    if missing and ask_missing:
        prompt_call = input_fn or input
        out_console.print(
            f"[{YELLOW}]A few required details are missing for your {template.label}:[/]"
        )
        for field_key in missing:
            q_label = template.field_prompts.get(field_key, field_key.replace("_", " "))
            while True:
                try:
                    ans = prompt_call(f"  {q_label}: ").strip()
                except (EOFError, KeyboardInterrupt):
                    fields[field_key] = f"[MISSING: {field_key}]"
                    break
                if not ans:
                    out_console.print(f"[{YELLOW}]  Please provide '{field_key}'.[/]")
                    continue
                if field_key in ("start_date", "end_date", "last_working_day", "event_date", "incident_date", "deadline"):
                    p_dates, amb = parse_natural_dates(ans, today=ref_date)
                    if not amb and p_dates:
                        fields[field_key] = p_dates[0]
                        if len(p_dates) > 1 and end_date_key and field_key == primary_date_key:
                            fields[end_date_key] = p_dates[-1]
                        break
                    # Allow explicit formatted dates entered directly by the user if unambiguous digits+month
                    if re.search(r"\d", ans) and not _has_ambiguous_date_cue(ans):
                        fields[field_key] = ans
                        break
                    out_console.print(f"[{YELLOW}]  Date seems ambiguous; please give an exact date (e.g. 12 December 2026).[/]")
                    continue
                if field_key == "recipient_title":
                    fields[field_key] = normalize_recipient_title("", ans) or ans
                else:
                    fields[field_key] = ans
                if field_key == "sender_name":
                    should_persist = (
                        persist_profile if persist_profile is not None else (input_fn is None)
                    )
                    if should_persist:
                        profile = UserProfile(
                            full_name=ans,
                            designation=profile.designation,
                            organization=profile.organization,
                            phone=profile.phone,
                            city=profile.city,
                        )
                        save_user_profile(profile)
                break
    elif missing:
        for field_key in missing:
            fields[field_key] = f"[MISSING: {field_key}]"

    subject, paragraphs = await _generate_subject_and_paragraphs(
        template=template,
        fields=fields,
        tone=tone,
        length=length,
        language=language,
        provider=provider,
    )
    spec = assemble_letter_spec(
        template=template,
        profile=profile,
        fields=fields,
        subject=subject,
        paragraphs=paragraphs,
        length=length,
        tone=tone,
        language=language,
        today=ref_date,
    )
    return LetterGenerationResult(
        spec=spec,
        had_missing_fields=had_missing,
        missing_fields=missing,
    )


def _default_open_editor(text: str) -> str:
    """Open $EDITOR on a temporary text file and return edited text cleanly."""
    editor = (os.environ.get("EDITOR") or "nano").strip()
    with tempfile.NamedTemporaryFile(
        mode="w+", suffix=".txt", encoding="utf-8", delete=False
    ) as tf:
        tf.write(text)
        tmp_path = Path(tf.name)
    try:
        subprocess.run([editor, str(tmp_path)], shell=False, check=False)
        return tmp_path.read_text(encoding="utf-8")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _apply_edited_text(spec: LetterSpec, edited_text: str) -> LetterSpec:
    """Update ``spec`` subject and body paragraphs from edited plain-text letter."""
    lines = edited_text.splitlines()
    new_subject = spec.subject
    subj_idx = -1
    for i, ln in enumerate(lines):
        if ln.strip().lower().startswith("subject:"):
            new_subject = ln.split(":", 1)[1].strip() or spec.subject
            subj_idx = i
            break

    closing_idx = len(lines)
    closing_low = spec.closing.strip().lower().rstrip(",")
    for i in range(max(0, subj_idx + 1), len(lines)):
        low = lines[i].strip().lower()
        if low.startswith(closing_low) or low.startswith("yours ") or low.startswith("warm regards"):
            closing_idx = i
            break

    body_chunk = "\n".join(lines[subj_idx + 1 : closing_idx]).strip() if subj_idx >= 0 else edited_text.strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", body_chunk) if p.strip()]
    if not paras:
        paras = spec.paragraphs
    return spec.model_copy(update={"subject": new_subject, "paragraphs": paras})


async def approve_letter_spec(
    spec: LetterSpec,
    *,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
    yes: bool = False,
    had_missing_fields: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    editor_fn: Optional[Callable[[str], str]] = None,
) -> tuple[bool, LetterSpec]:
    """Show the rich approval panel with [y] approve, [e] edit, [r] rewrite, [n] cancel.

    ``--yes`` skips ONLY when ``had_missing_fields`` is False.
    """
    out_console = console or create_console()
    current = spec

    if yes and not had_missing_fields:
        out_console.print(
            Panel(
                render_letter_text(current),
                title=f"[bold {YELLOW}]⚡ Approved {get_letter_template(current.letter_type).label}[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                padding=(1, 2),
            )
        )
        return True, current

    prompt_call = input_fn or input
    open_editor = editor_fn or _default_open_editor

    while True:
        body_words = sum(len(p.split()) for p in current.paragraphs)
        out_console.print(
            Panel(
                render_letter_text(current)
                + f"\n[dim]Type: {current.letter_type} | Tone: {current.tone} | Words: ~{body_words}[/dim]",
                title=f"[bold {YELLOW}]⚡ Letter Draft Approval ({get_letter_template(current.letter_type).label})[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                padding=(1, 2),
            )
        )
        try:
            choice = prompt_call("[y] approve  [e] edit  [r] rewrite  [n] cancel: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False, current

        if choice in ("y", "yes"):
            return True, current
        if choice in ("n", "no", ""):
            return False, current
        if choice in ("e", "edit"):
            edited = open_editor(render_letter_text(current))
            if edited.strip():
                current = _apply_edited_text(current, edited)
                out_console.print(f"[{GREEN}]✔ Updated letter draft from editor.[/]")
            continue
        if choice in ("r", "rewrite"):
            if provider is None:
                out_console.print(f"[{RED}]No LLM provider available to rewrite.[/]")
                continue
            try:
                instr = prompt_call("Rewrite instruction (e.g. 'make it shorter', or Enter): ").strip()
            except (EOFError, KeyboardInterrupt):
                instr = ""
            template = get_letter_template(current.letter_type)
            subj, paras = await _generate_subject_and_paragraphs(
                template=template,
                fields=current.fields,
                tone=current.tone,
                length=current.length,
                language=current.language,
                provider=provider,
                rewrite_instruction=instr or "Make the wording clearer and more concise.",
            )
            current = current.model_copy(update={"subject": subj, "paragraphs": paras})
            out_console.print(f"[{CYAN}]↻ Regenerated letter body.[/]")
            continue

        out_console.print(f"[{YELLOW}]Please choose y, e, r, or n.[/]")


def save_letter_draft(spec: LetterSpec, out_dir: Optional[Path] = None) -> tuple[Path, Path]:
    """Save ``letter_spec.json`` and plain-text preview to ~/.spark/outputs/letters/."""
    ensure_spark_home()
    letters_root = out_dir or (get_outputs_dir() / "letters")
    letters_root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", f"{spec.letter_type}-{spec.subject[:32]}").strip("-").lower()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    draft_dir = letters_root / f"{stamp}_{slug or spec.letter_type}"
    draft_dir.mkdir(parents=True, exist_ok=True)

    json_path = draft_dir / "letter_spec.json"
    txt_path = draft_dir / "letter_preview.txt"
    json_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    txt_path.write_text(render_letter_text(spec), encoding="utf-8")
    return json_path, txt_path
