"""Standard formal letter templates and deterministic layout definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class LetterTemplate:
    """Defines required/optional fields and layout sections for a letter type."""

    letter_type: str
    label: str
    required_fields: tuple[str, ...]
    optional_fields: tuple[str, ...]
    default_closing: str
    field_prompts: Mapping[str, str]
    layout_sections: tuple[str, ...] = (
        "date",
        "to_address",
        "salutation",
        "subject",
        "body",
        "closing",
        "signature",
    )


LETTER_TEMPLATES: dict[str, LetterTemplate] = {
    "leave": LetterTemplate(
        letter_type="leave",
        label="Leave Letter",
        required_fields=("recipient_title", "start_date", "reason"),
        optional_fields=("recipient_name", "recipient_org", "end_date", "leave_days"),
        default_closing="Yours sincerely,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Manager, HR Manager, Head of Department)",
            "start_date": "Leave start date or date(s) (e.g. 12 December 2026)",
            "end_date": "Leave end date (if multi-day)",
            "reason": "Reason for leave",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Recipient organization / department (optional)",
        },
    ),
    "permission": LetterTemplate(
        letter_type="permission",
        label="Permission Letter",
        required_fields=("recipient_title", "purpose", "start_date"),
        optional_fields=("recipient_name", "recipient_org", "end_date"),
        default_closing="Yours respectfully,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Managing Director, Dean, Principal)",
            "purpose": "What permission is being requested for",
            "start_date": "Date or period for the permission",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Recipient organization / department (optional)",
        },
    ),
    "resignation": LetterTemplate(
        letter_type="resignation",
        label="Resignation Letter",
        required_fields=("recipient_title", "last_working_day"),
        optional_fields=("recipient_name", "recipient_org", "reason", "notice_period"),
        default_closing="Yours sincerely,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Engineering Manager, HR Director)",
            "last_working_day": "Intended last working day (date)",
            "notice_period": "Notice period (optional)",
            "reason": "Brief reason or gratitude note (optional)",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Recipient organization (optional)",
        },
    ),
    "bonafide": LetterTemplate(
        letter_type="bonafide",
        label="Bonafide / Certificate Request",
        required_fields=("recipient_title", "certificate_type", "purpose"),
        optional_fields=("recipient_name", "recipient_org", "id_number"),
        default_closing="Yours faithfully,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Registrar, Principal, HR Manager)",
            "certificate_type": "Type of certificate requested (e.g. Bonafide Certificate, Employment Verification)",
            "purpose": "Purpose for the certificate (e.g. visa application, bank account)",
            "id_number": "Employee / Student ID number (optional)",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Institution / organization name (optional)",
        },
    ),
    "event_permission": LetterTemplate(
        letter_type="event_permission",
        label="Event Permission Letter",
        required_fields=("recipient_title", "event_name", "event_date", "venue"),
        optional_fields=("recipient_name", "recipient_org", "participants", "purpose"),
        default_closing="Yours respectfully,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Dean, Facilities Manager, Director)",
            "event_name": "Name of the event",
            "event_date": "Date (and time) of the event",
            "venue": "Requested venue or hall",
            "participants": "Expected number of participants (optional)",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Organization / institution (optional)",
        },
    ),
    "complaint": LetterTemplate(
        letter_type="complaint",
        label="Complaint Letter",
        required_fields=("recipient_title", "issue_summary", "incident_date"),
        optional_fields=("recipient_name", "recipient_org", "requested_resolution"),
        default_closing="Yours sincerely,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Grievance Officer, Customer Support Lead)",
            "issue_summary": "Specific issue or grievance summary",
            "incident_date": "Date when the issue occurred or began",
            "requested_resolution": "Requested action or resolution (optional)",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Organization / department (optional)",
        },
    ),
    "recommendation": LetterTemplate(
        letter_type="recommendation",
        label="Recommendation Request Letter",
        required_fields=("recipient_title", "target_program_or_role", "deadline"),
        optional_fields=("recipient_name", "recipient_org", "relationship_context"),
        default_closing="Warm regards,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role (e.g. Professor, Team Lead, Director)",
            "target_program_or_role": "Target role, scholarship, or program",
            "deadline": "Submission deadline date",
            "relationship_context": "How the recipient knows your work (optional)",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Recipient organization (optional)",
        },
    ),
    "custom": LetterTemplate(
        letter_type="custom",
        label="Custom Formal Letter",
        required_fields=("recipient_title", "brief"),
        optional_fields=("recipient_name", "recipient_org", "start_date"),
        default_closing="Yours sincerely,",
        field_prompts={
            "sender_name": "Your full name (sender)",
            "recipient_title": "Recipient title/role",
            "brief": "Short brief explaining what the letter should state",
            "recipient_name": "Recipient name (optional)",
            "recipient_org": "Recipient organization (optional)",
        },
    ),
}


def get_letter_template(letter_type: str) -> LetterTemplate:
    """Return the LetterTemplate for ``letter_type``, defaulting safely to custom."""
    key = (letter_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in LETTER_TEMPLATES:
        return LETTER_TEMPLATES[key]
    aliases = {
        "certificate": "bonafide",
        "bonafide_certificate": "bonafide",
        "event": "event_permission",
        "recommendation_request": "recommendation",
    }
    return LETTER_TEMPLATES.get(aliases.get(key, "custom"), LETTER_TEMPLATES["custom"])
