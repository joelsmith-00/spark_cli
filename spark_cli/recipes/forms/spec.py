"""Pydantic specifications for Google Forms generation and building."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

QuestionType = Literal[
    "short_answer",
    "paragraph",
    "multiple_choice",
    "checkboxes",
    "dropdown",
    "linear_scale",
    "date",
    "time",
]

CHOICE_QUESTION_TYPES: frozenset[str] = frozenset(
    {"multiple_choice", "checkboxes", "dropdown"}
)

TYPE_ALIASES: dict[str, str] = {
    "mcq": "multiple_choice",
    "multiple choice": "multiple_choice",
    "multiple-choice": "multiple_choice",
    "short": "short_answer",
    "short answer": "short_answer",
    "short-answer": "short_answer",
    "long_answer": "paragraph",
    "long": "paragraph",
    "checkbox": "checkboxes",
    "multi": "checkboxes",
    "select": "dropdown",
    "scale": "linear_scale",
    "linear scale": "linear_scale",
}


def normalize_question_type(raw_type: str) -> str:
    """Normalize user or 3B-model question type aliases into canonical QuestionType literals."""
    cleaned = (raw_type or "").strip().lower()
    return TYPE_ALIASES.get(cleaned, cleaned)


class Question(BaseModel):
    """Single structured form or quiz question."""

    type: QuestionType
    text: str = Field(..., min_length=1, max_length=500)
    options: list[str] = Field(default_factory=list)
    required: bool = True
    correct_answers: list[str] = Field(default_factory=list)
    points: int = Field(default=1, ge=0, le=100)
    explanation: Optional[str] = Field(default=None, max_length=500)
    scale_min: int = Field(default=1, ge=0, le=1)
    scale_max: int = Field(default=5, ge=2, le=10)
    low_label: Optional[str] = Field(default=None, max_length=80)
    high_label: Optional[str] = Field(default=None, max_length=80)

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if isinstance(out.get("type"), str):
            out["type"] = normalize_question_type(out["type"])
        if isinstance(out.get("text"), str):
            out["text"] = out["text"].strip()
        if isinstance(out.get("options"), list):
            out["options"] = [str(x).strip() for x in out["options"] if str(x).strip()]
        if isinstance(out.get("correct_answers"), list):
            out["correct_answers"] = [
                str(x).strip() for x in out["correct_answers"] if str(x).strip()
            ]
        elif isinstance(out.get("correct_answer"), str) and out["correct_answer"].strip():
            # Allow 3B models emitting singular 'correct_answer' by normalizing to list
            out["correct_answers"] = [out["correct_answer"].strip()]
        return out

    @model_validator(mode="after")
    def _validate_question_rules(self) -> "Question":
        if self.type in CHOICE_QUESTION_TYPES:
            if not (2 <= len(self.options) <= 8):
                raise ValueError(
                    f"Choice question '{self.text}' ({self.type}) must have 2-8 options, got {len(self.options)}."
                )
        return self


class FormSpec(BaseModel):
    """Complete structured specification for a Google Form or Quiz."""

    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)
    collect_email: bool = False
    quiz_mode: bool = False
    questions: list[Question] = Field(..., min_length=1, max_length=30)

    @model_validator(mode="before")
    @classmethod
    def _strip_meta(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if isinstance(out.get("title"), str):
            out["title"] = out["title"].strip()
        if isinstance(out.get("description"), str):
            out["description"] = out["description"].strip()
        return out
