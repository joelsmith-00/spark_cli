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
from spark_cli.index.scanner import IndexBuildSummary, build_index
from spark_cli.index.store import IndexStore, get_index_db_path

__all__ = [
    "BUILTIN_EXCLUDE_DIRS",
    "BUILTIN_EXCLUDE_PATTERNS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_MAX_TEXT_BYTES",
    "IndexBuildSummary",
    "IndexStore",
    "build_index",
    "chunk_text",
    "classify_kind",
    "extract_file_text",
    "get_index_db_path",
    "is_excluded_path",
]
