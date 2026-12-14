"""Stage 16 guided paper writing package: reference analysis, content collection, and Docs export."""

from spark_cli.paper.analyzer import analyze_paper_reference, render_format_summary
from spark_cli.paper.collector import (
    assert_no_reference_leakage,
    collect_paper_content,
    draft_section_from_notes,
    estimate_page_count,
    get_paper_content_path,
    get_papers_dir,
    list_paper_projects,
    load_paper_project,
    new_paper_id,
    parse_full_paper_paste,
    render_approval_plan,
    save_paper_project,
)
from spark_cli.paper.docs_writer import (
    GoogleDocPaperRecipe,
    build_local_paper_from_project,
    execute_google_docs_paper,
    verify_paper_docx,
)
from spark_cli.paper.models import (
    CaptionStyleSpec,
    CollectedSectionEntry,
    DetectedPaperSection,
    HeadingStyleSpec,
    PaperProject,
    PaperReferenceSpec,
    ReferenceStyleSpec,
    TitleBlockSpec,
)

__all__ = [
    "CaptionStyleSpec",
    "CollectedSectionEntry",
    "DetectedPaperSection",
    "GoogleDocPaperRecipe",
    "HeadingStyleSpec",
    "PaperProject",
    "PaperReferenceSpec",
    "ReferenceStyleSpec",
    "TitleBlockSpec",
    "analyze_paper_reference",
    "assert_no_reference_leakage",
    "build_local_paper_from_project",
    "collect_paper_content",
    "draft_section_from_notes",
    "estimate_page_count",
    "execute_google_docs_paper",
    "get_paper_content_path",
    "get_papers_dir",
    "list_paper_projects",
    "load_paper_project",
    "new_paper_id",
    "parse_full_paper_paste",
    "render_approval_plan",
    "render_format_summary",
    "save_paper_project",
    "verify_paper_docx",
]
