"""SQLite + FTS5 persistent store for the local Spark file index (~/.spark/index/index.db)."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable, Optional, Sequence

from spark_cli.config import ensure_spark_home, get_spark_home


def get_index_db_path() -> Path:
    """Return the path to the local index SQLite database (~/.spark/index/index.db)."""
    return get_spark_home() / "index" / "index.db"


class IndexStore:
    """SQLite + FTS5 store for local file metadata and extracted text chunks."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        if db_path is None:
            ensure_spark_home()
            self.db_path = get_index_db_path()
        else:
            self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self.init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> "IndexStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def init_schema(self) -> None:
        """Create required tables and indexes if they do not exist."""
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    ext TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL DEFAULT 'other',
                    size INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL DEFAULT 0,
                    modified REAL NOT NULL DEFAULT 0,
                    sha256 TEXT,
                    duration_s REAL,
                    content_indexed INTEGER NOT NULL DEFAULT 0,
                    indexed_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    path UNINDEXED,
                    chunk_no UNINDEXED,
                    text,
                    tokenize='unicode61'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_name ON files(name)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_ext ON files(ext)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_kind ON files(kind)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_modified ON files(modified)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_size ON files(size)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256)")

    def get_file(self, path: str) -> Optional[dict[str, Any]]:
        """Fetch a single file metadata record by canonical path."""
        row = self._conn.execute("SELECT * FROM files WHERE path = ?", (path,)).fetchone()
        return dict(row) if row is not None else None

    def list_files(self) -> list[dict[str, Any]]:
        """Return all indexed file metadata rows."""
        rows = self._conn.execute("SELECT * FROM files ORDER BY modified DESC").fetchall()
        return [dict(r) for r in rows]

    def get_chunks_for_path(self, path: str) -> list[dict[str, Any]]:
        """Return ordered extracted text chunks for a file path."""
        rows = self._conn.execute(
            "SELECT path, chunk_no, text FROM chunks_fts WHERE path = ? ORDER BY chunk_no ASC",
            (path,),
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_file(
        self,
        *,
        path: str,
        name: str,
        ext: str,
        kind: str,
        size: int,
        created: float,
        modified: float,
        sha256: Optional[str],
        indexed_at: Optional[float] = None,
        duration_s: Optional[float] = None,
        chunks: Sequence[str] = (),
        content_indexed: Optional[bool] = None,
    ) -> None:
        """Insert or update a file metadata row and replace its FTS5 text chunks."""
        ts = time.time() if indexed_at is None else float(indexed_at)
        has_content = int(bool(chunks)) if content_indexed is None else int(bool(content_indexed))
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO files (
                    path, name, ext, kind, size, created, modified,
                    sha256, duration_s, content_indexed, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name=excluded.name,
                    ext=excluded.ext,
                    kind=excluded.kind,
                    size=excluded.size,
                    created=excluded.created,
                    modified=excluded.modified,
                    sha256=excluded.sha256,
                    duration_s=excluded.duration_s,
                    content_indexed=excluded.content_indexed,
                    indexed_at=excluded.indexed_at
                """,
                (
                    path,
                    name,
                    ext,
                    kind,
                    int(size),
                    float(created),
                    float(modified),
                    sha256,
                    duration_s,
                    has_content,
                    ts,
                ),
            )
            self._conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
            if chunks:
                self._conn.executemany(
                    "INSERT INTO chunks_fts (path, chunk_no, text) VALUES (?, ?, ?)",
                    [(path, idx, chunk) for idx, chunk in enumerate(chunks)],
                )

    def delete_file(self, path: str) -> None:
        """Remove a file and its chunks from the index."""
        with self._conn:
            self._conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
            self._conn.execute("DELETE FROM files WHERE path = ?", (path,))

    def prune_missing(
        self,
        seen_paths: set[str],
        scanned_roots: Sequence[Path],
    ) -> int:
        """Remove entries under ``scanned_roots`` that were not seen (or files missing on disk)."""
        root_strs = [str(Path(r).resolve()) for r in scanned_roots]
        rows = self._conn.execute("SELECT path FROM files").fetchall()
        to_delete: list[str] = []
        for row in rows:
            p_str = str(row["path"])
            if p_str in seen_paths:
                continue
            under_scanned = any(
                p_str == rs or p_str.startswith(rs.rstrip(os.sep) + os.sep)
                for rs in root_strs
            )
            if under_scanned or not os.path.exists(p_str):
                to_delete.append(p_str)

        if not to_delete:
            return 0

        with self._conn:
            for p_str in to_delete:
                self._conn.execute("DELETE FROM chunks_fts WHERE path = ?", (p_str,))
                self._conn.execute("DELETE FROM files WHERE path = ?", (p_str,))
        return len(to_delete)

    def clear(self) -> None:
        """Delete all indexed files, chunks, and build metadata."""
        with self._conn:
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM files")
            self._conn.execute("DELETE FROM meta")

    def set_meta(self, key: str, value: str) -> None:
        """Persist a metadata key-value entry."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )

    def get_meta(self, key: str) -> Optional[str]:
        """Read a metadata entry if present."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def stats(self, *, stale_days: float = 7.0) -> dict[str, Any]:
        """Compute summary statistics and staleness for the local index."""
        row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS total_files,
                COALESCE(SUM(size), 0) AS total_bytes,
                COALESCE(SUM(content_indexed), 0) AS content_files,
                MAX(indexed_at) AS last_indexed_at
            FROM files
            """
        ).fetchone()
        chunks_row = self._conn.execute("SELECT COUNT(*) AS total_chunks FROM chunks_fts").fetchone()
        kind_rows = self._conn.execute(
            "SELECT kind, COUNT(*) AS cnt, COALESCE(SUM(size), 0) AS bytes FROM files GROUP BY kind ORDER BY cnt DESC"
        ).fetchall()

        last_built_raw = self.get_meta("last_built_at")
        last_built_at: Optional[float] = None
        if last_built_raw:
            try:
                last_built_at = float(last_built_raw)
            except ValueError:
                last_built_at = None
        if last_built_at is None and row["last_indexed_at"] is not None:
            last_built_at = float(row["last_indexed_at"])

        total_files = int(row["total_files"] or 0)
        is_empty = total_files == 0
        age_seconds = (time.time() - last_built_at) if last_built_at is not None else None
        is_stale = bool(age_seconds is not None and age_seconds > stale_days * 86400.0)

        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_bytes": db_size,
            "total_files": total_files,
            "content_files": int(row["content_files"] or 0),
            "total_chunks": int(chunks_row["total_chunks"] or 0),
            "total_bytes": int(row["total_bytes"] or 0),
            "last_built_at": last_built_at,
            "age_seconds": age_seconds,
            "is_empty": is_empty,
            "is_stale": is_stale,
            "by_kind": [
                {"kind": str(r["kind"]), "count": int(r["cnt"]), "bytes": int(r["bytes"])}
                for r in kind_rows
            ],
        }

    def iter_connections(self) -> Iterable[sqlite3.Connection]:
        """Expose underlying SQLite connection for read-only FTS5 queries."""
        yield self._conn
