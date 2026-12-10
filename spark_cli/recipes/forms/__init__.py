"""Google Forms recipe specifications, generator, builder, and recipe class."""

from __future__ import annotations

from spark_cli.recipes.forms.builder import (
    DEFAULT_FORMS_HOME_URL,
    GOOGLE_TYPE_LABELS,
    assert_action_not_sharing,
    build_google_form,
    copy_to_clipboard,
    dismiss_overlays,
    extract_form_id_from_url,
    render_form_result_panel,
    save_form_result_files,
    verify_responder_preview,
)
from spark_cli.recipes.forms.generator import (
    approve_form_spec,
    generate_form_spec,
    render_form_spec_table,
    save_form_spec_json,
    validate_and_filter_questions,
)
from spark_cli.recipes.forms.google_form import GoogleFormRecipe, resume_google_form_run
from spark_cli.recipes.forms.spec import (
    CHOICE_QUESTION_TYPES,
    FormSpec,
    Question,
    QuestionType,
    normalize_question_type,
)

__all__ = [
    "CHOICE_QUESTION_TYPES",
    "DEFAULT_FORMS_HOME_URL",
    "FormSpec",
    "GOOGLE_TYPE_LABELS",
    "GoogleFormRecipe",
    "Question",
    "QuestionType",
    "approve_form_spec",
    "assert_action_not_sharing",
    "build_google_form",
    "copy_to_clipboard",
    "dismiss_overlays",
    "extract_form_id_from_url",
    "generate_form_spec",
    "normalize_question_type",
    "render_form_result_panel",
    "render_form_spec_table",
    "resume_google_form_run",
    "save_form_result_files",
    "save_form_spec_json",
    "validate_and_filter_questions",
    "verify_responder_preview",
]
