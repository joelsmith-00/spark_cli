"""Local SQLite FTS5 file index for Spark CLI (Stage 8I)."""

from spark_cli.index.extract import (
    BUILTIN_EXCLUDE_DIRS,
    BUILTIN_EXCLUDE_PATTERNS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_TEXT_BYTES,
    chunk_text,
    classify_kind,
    extract_file_text,
    is_excluded_path,
)
from spark_cli.index.query import (
    SearchFilters,
    answer_file_question,
    check_index_health,
    explain_file,
    find_duplicates,
    folder_summary,
    recent_files,
    render_file_results,
    search,
)
from spark_cli.index.scanner import IndexBuildSummary, build_index
from spark_cli.index.store import IndexStore, get_index_db_path

__all__ = [
    "BUILTIN_EXCLUDE_DIRS",
    "BUILTIN_EXCLUDE_PATTERNS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_MAX_TEXT_BYTES",
    "IndexBuildSummary",
    "IndexStore",
    "SearchFilters",
    "answer_file_question",
    "build_index",
    "check_index_health",
    "chunk_text",
    "classify_kind",
    "explain_file",
    "extract_file_text",
    "find_duplicates",
    "folder_summary",
    "get_index_db_path",
    "is_excluded_path",
    "recent_files",
    "render_file_results",
    "search",
]
