"""Letter templates, date parsing, forced-JSON generator, and approval UI."""

from spark_cli.docs.letters.generator import (
    LetterGenerationResult,
    LetterSpec,
    approve_letter_spec,
    assemble_letter_spec,
    generate_letter_spec,
    parse_natural_dates,
    render_letter_text,
    save_letter_draft,
)
from spark_cli.docs.letters.templates import (
    LETTER_TEMPLATES,
    LetterTemplate,
    get_letter_template,
)

__all__ = [
    "LETTER_TEMPLATES",
    "LetterGenerationResult",
    "LetterSpec",
    "LetterTemplate",
    "approve_letter_spec",
    "assemble_letter_spec",
    "generate_letter_spec",
    "get_letter_template",
    "parse_natural_dates",
    "render_letter_text",
    "save_letter_draft",
]
