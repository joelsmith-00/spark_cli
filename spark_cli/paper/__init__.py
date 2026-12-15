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
from spark_cli.paper.fidelity_loop import (
    HONEST_DOCS_MESSAGE,
    build_weak_aspect_suggestions,
    evaluate_and_refine_paper_docs,
    render_fidelity_report,
    score_paper_result,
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
    "HONEST_DOCS_MESSAGE",
    "HeadingStyleSpec",
    "PaperProject",
    "PaperReferenceSpec",
    "ReferenceStyleSpec",
    "TitleBlockSpec",
    "analyze_paper_reference",
    "assert_no_reference_leakage",
    "build_local_paper_from_project",
    "build_weak_aspect_suggestions",
    "collect_paper_content",
    "draft_section_from_notes",
    "estimate_page_count",
    "evaluate_and_refine_paper_docs",
    "execute_google_docs_paper",
    "get_paper_content_path",
    "get_papers_dir",
    "list_paper_projects",
    "load_paper_project",
    "new_paper_id",
    "parse_full_paper_paste",
    "render_approval_plan",
    "render_fidelity_report",
    "render_format_summary",
    "save_paper_project",
    "score_paper_result",
    "verify_paper_docx",
]
