"""Local allowlist-enforced Office and PDF tools for Spark CLI (Stage 8E-1)."""

from spark_cli.office.common import (
    convert_office_file,
    resolve_office_input,
    resolve_office_output,
)
from spark_cli.office.excel import (
    add_chart,
    add_formulas,
    clean_workbook,
    csv_to_xlsx,
    from_rows,
    read_workbook,
    summarize_workbook,
    xlsx_to_csv,
)
from spark_cli.office.pdf import (
    extract_pages,
    merge_pdfs,
    pdf_to_text,
    read_pdf,
    rotate_pdf,
    split_pdf,
    watermark_pdf,
)
from spark_cli.office.pptx import build_deck, extract_notes, read_pptx
from spark_cli.office.fill_template import (
    FillTemplateRecipe,
    apply_mapped_pptx,
    assert_canva_safe_action,
    ensure_canva_working_copy,
    inspect_pptx_template,
    load_fill_content,
    map_content_to_slides,
    run_canva_live_fill,
)
from spark_cli.office.word import (
    append_docx_section,
    docx_to_pdf,
    fill_docx_placeholders,
    merge_docx,
    read_docx,
    replace_docx_text,
)

__all__ = [
    "FillTemplateRecipe",
    "add_chart",
    "add_formulas",
    "append_docx_section",
    "apply_mapped_pptx",
    "assert_canva_safe_action",
    "build_deck",
    "clean_workbook",
    "convert_office_file",
    "csv_to_xlsx",
    "docx_to_pdf",
    "ensure_canva_working_copy",
    "extract_notes",
    "extract_pages",
    "fill_docx_placeholders",
    "from_rows",
    "inspect_pptx_template",
    "load_fill_content",
    "map_content_to_slides",
    "merge_docx",
    "merge_pdfs",
    "pdf_to_text",
    "read_docx",
    "read_pdf",
    "read_pptx",
    "read_workbook",
    "replace_docx_text",
    "resolve_office_input",
    "resolve_office_output",
    "rotate_pdf",
    "run_canva_live_fill",
    "split_pdf",
    "summarize_workbook",
    "watermark_pdf",
    "xlsx_to_csv",
]
