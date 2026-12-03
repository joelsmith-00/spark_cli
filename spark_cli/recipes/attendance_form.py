"""Built-in `attendance-form` recipe built on top of GoogleFormRecipe."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from rich.console import Console

from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.forms.builder import DEFAULT_FORMS_HOME_URL
from spark_cli.recipes.forms.google_form import GoogleFormRecipe
from spark_cli.recipes.forms.spec import FormSpec, Question

DEFAULT_ATTENDANCE_FIELDS = (
    "Name, Register Number, Department, Date, Present/Absent"
)


def _field_to_question(field_name: str, date_hint: str = "") -> Question:
    """Map an attendance field label into a deterministic FormSpec Question."""
    clean = field_name.strip()
    low = clean.lower()
    if low in ("present/absent", "attendance", "status", "present or absent"):
        return Question(
            type="multiple_choice",
            text=clean if "/" in clean else "Present/Absent",
            options=["Present", "Absent"],
            required=True,
        )
    if low == "date" or low.startswith("date "):
        label = f"Date ({date_hint})" if date_hint else clean
        return Question(type="date", text=label, required=True)
    if low in ("remarks", "notes", "comments"):
        return Question(type="paragraph", text=clean, required=False)
    return Question(type="short_answer", text=clean, required=True)


def build_attendance_spec(
    class_name: str,
    *,
    date: str = "",
    fields: str = "",
    collect_email: bool = False,
) -> FormSpec:
    """Create deterministic attendance FormSpec with standard or custom fields."""
    clean_class = class_name.strip() or "Class"
    date_label = (date or "").strip() or datetime.now().strftime("%Y-%m-%d")
    raw_fields = (fields or "").strip() or DEFAULT_ATTENDANCE_FIELDS
    field_list = [f.strip() for f in raw_fields.split(",") if f.strip()]
    if not field_list:
        field_list = [f.strip() for f in DEFAULT_ATTENDANCE_FIELDS.split(",")]

    questions = [_field_to_question(f, date_hint=(date or "").strip()) for f in field_list[:30]]
    return FormSpec(
        title=f"{clean_class} Attendance ({date_label})",
        description=f"Attendance record for {clean_class} on {date_label}.",
        collect_email=collect_email,
        quiz_mode=False,
        questions=questions,
    )


class AttendanceFormRecipe(Recipe):
    """Built-in recipe creating an attendance Google Form for a class and optional date."""

    name = "attendance-form"
    description = "Create a Google Form for class attendance (Name, Register Number, Department, Date, Present/Absent)."
    keywords = [
        "attendance form",
        "attendance sheet",
        "take attendance",
        "class attendance",
        "roll call",
        "present absent",
    ]
    inputs = [
        RecipeInput(
            name="class_name",
            type="str",
            description="Class, course, or section name",
            required=True,
        ),
        RecipeInput(
            name="date",
            type="str",
            description="Optional session date (defaults to today)",
            default="",
            required=False,
        ),
        RecipeInput(
            name="fields",
            type="str",
            description="Optional comma-separated attendance fields",
            default=DEFAULT_ATTENDANCE_FIELDS,
            required=False,
        ),
        RecipeInput(
            name="email",
            type="bool",
            description="Collect responder email addresses",
            default=False,
            required=False,
        ),
        RecipeInput(
            name="copy",
            type="bool",
            description="Copy share link to clipboard when finished",
            default=False,
            required=False,
        ),
    ]
    source = "builtin"

    def __init__(self) -> None:
        self._delegate = GoogleFormRecipe()

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        return self._delegate.step_names(spec)

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        resolved = super().resolve_inputs(raw_inputs)
        for passthrough in ("forms_url", "yes"):
            if passthrough in raw_inputs and raw_inputs[passthrough] is not None:
                resolved[passthrough] = raw_inputs[passthrough]
        return resolved

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """Deterministically construct the attendance FormSpec without extra LLM calls."""
        form_spec = build_attendance_spec(
            str(inputs["class_name"]),
            date=str(inputs.get("date") or ""),
            fields=str(inputs.get("fields") or ""),
            collect_email=bool(inputs.get("email", False)),
        )
        return {
            "form_spec": form_spec.model_dump(),
            "url": str(inputs.get("forms_url") or DEFAULT_FORMS_HOME_URL),
            "copy": bool(inputs.get("copy", False)),
            "yes": bool(inputs.get("yes", True)),
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        """Build the attendance FormSpec via GoogleFormRecipe."""
        res = await self._delegate.execute(
            spec,
            session,
            ui,
            provider=provider,
            config=config,
            context=context,
        )
        res.recipe_name = self.name
        return res
