"""Query, ranking, duplicate detection, folder summary, and local LLM file explanation."""

from __future__ import annotations

import builtins
from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import load_config
from spark_cli.files.tools import format_size, parse_size
from spark_cli.index.extract import (
    classify_kind,
    extract_file_text,
    is_excluded_path,
)
from spark_cli.index.store import IndexStore
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.grounded import (
    GroundedSource,
    _call_with_timeout,
    _run_map_phase,
    is_fake_provider,
    resolve_fast_provider,
    verify_and_prune_grounded,
)
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path
from spark_cli.system.apps import open_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

_ORIG_INPUT = builtins.input


class SearchFilters(BaseModel):
    """Structured filters for querying the local file index."""

    kind: Optional[str] = None
    ext: Optional[str] = None
    min_size: Optional[str | int] = None
    max_size: Optional[str | int] = None
    modified_after: Optional[str | float | datetime] = None
    modified_before: Optional[str | float | datetime] = None
    folder: Optional[str] = None
    sort_by: Literal[
        "relevance",
        "size_desc",
        "size_asc",
        "modified_desc",
        "modified_asc",
        "name_asc",
    ] = "relevance"
    limit: int = 20


def _parse_timestamp(value: str | float | int | datetime) -> float:
    """Convert ISO string, epoch number, or datetime to Unix timestamp."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    raw = str(value).strip()
    try:
        return float(raw)
    except ValueError:
        return datetime.fromisoformat(raw).timestamp()


def _normalize_exts(ext: Optional[str]) -> set[str]:
    if not ext:
        return set()
    out: set[str] = set()
    for part in re.split(r"[,\s]+", ext.strip()):
        cleaned = part.strip().lower()
        if cleaned:
            out.add(cleaned if cleaned.startswith(".") else f".{cleaned}")
    return out


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _tokenize_query(query: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", (query or "").lower()) if len(t) >= 2]


def _score_filename(query: str, tokens: list[str], name: str, path: str) -> float:
    """Compute a [0.0, 1.0] filename/path lexical match score."""
    q_low = (query or "").strip().lower()
    if not q_low:
        return 0.0
    name_low = name.lower()
    stem_low = Path(name_low).stem
    path_low = path.lower()

    if q_low == name_low or q_low == stem_low:
        return 1.0
    if q_low in name_low:
        return 0.85
    if not tokens:
        return 0.0

    name_tokens = set(re.findall(r"[a-z0-9_]+", stem_low))
    path_tokens = set(re.findall(r"[a-z0-9_]+", path_low))
    exact_hits = sum(1 for t in tokens if t in name_tokens or t in name_low)
    path_hits = sum(1 for t in tokens if t in path_tokens)
    if exact_hits == len(tokens):
        return 0.8
    if exact_hits > 0:
        return 0.4 + 0.35 * (exact_hits / len(tokens))
    if path_hits > 0:
        return 0.25 * (path_hits / len(tokens))
    return 0.0


def _fts_search(
    store: IndexStore,
    tokens: list[str],
    limit: int = 80,
) -> dict[str, dict[str, Any]]:
    """Query FTS5 chunks_fts using AND first, falling back to OR, returning best hit per path."""
    if not tokens:
        return {}
    conn = next(store.iter_connections())
    quoted = [f'"{t}"' for t in tokens]
    queries = [" AND ".join(quoted)]
    if len(quoted) > 1:
        queries.append(" OR ".join(quoted))

    hits_by_path: dict[str, dict[str, Any]] = {}
    for match_expr in queries:
        try:
            rows = conn.execute(
                """
                SELECT
                    path,
                    chunk_no,
                    text,
                    snippet(chunks_fts, 2, '[', ']', '...', 14) AS snip,
                    bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
        except Exception:
            rows = []

        for r in rows:
            p = str(r["path"])
            bm25_val = float(r["rank"]) if r["rank"] is not None else 0.0
            # In SQLite FTS5 bm25(), more negative values mean better relevance
            norm_score = max(0.0, -bm25_val) / (1.0 + max(0.0, -bm25_val))
            # Prefer AND match slightly over OR match
            if " AND " in match_expr:
                norm_score = min(1.0, norm_score + 0.15)
            prev = hits_by_path.get(p)
            if prev is None or norm_score > prev["fts_score"]:
                hits_by_path[p] = {
                    "fts_score": norm_score,
                    "snippet": str(r["snip"] or r["text"][:160]).replace("\n", " ").strip(),
                    "chunk_text": str(r["text"] or ""),
                    "chunk_no": int(r["chunk_no"]),
                }
        if hits_by_path and " AND " in match_expr:
            break

    return hits_by_path


def check_index_health(store: IndexStore) -> Optional[str]:
    """Return a helpful warning message if the index is empty or older than 7 days."""
    st = store.stats(stale_days=7.0)
    if st["is_empty"]:
        return "Local file index is empty. Run `spark index build` to index your allowlisted folders."
    if st["is_stale"]:
        return "Local file index is older than 7 days. Run `spark index build` to refresh it."
    return None


def _matches_filters(row: dict[str, Any], flt: SearchFilters, folder_root: Optional[Path]) -> bool:
    if flt.kind:
        if str(row.get("kind", "")).lower() != flt.kind.strip().lower():
            return False
    exts = _normalize_exts(flt.ext)
    if exts and str(row.get("ext", "")).lower() not in exts:
        return False
    size_b = int(row.get("size", 0))
    if flt.min_size is not None and size_b < parse_size(flt.min_size):
        return False
    if flt.max_size is not None and size_b > parse_size(flt.max_size):
        return False
    mod = float(row.get("modified", 0.0))
    if flt.modified_after is not None and mod < _parse_timestamp(flt.modified_after):
        return False
    if flt.modified_before is not None and mod > _parse_timestamp(flt.modified_before):
        return False
    if folder_root is not None:
        p_str = str(row.get("path", ""))
        root_str = str(folder_root)
        if not (p_str == root_str or p_str.startswith(root_str.rstrip(os.sep) + os.sep)):
            return False
    return True


def search(
    query: str = "",
    filters: Optional[SearchFilters | dict[str, Any]] = None,
    *,
    store: Optional[IndexStore] = None,
    provider: Optional[BaseProvider] = None,
    rerank: bool = True,
) -> list[dict[str, Any]]:
    """Search the local index combining filename match, FTS5 bm25, and optional top-20 embedding rerank."""
    flt = (
        filters
        if isinstance(filters, SearchFilters)
        else SearchFilters(**(filters or {}))
    )
    folder_root: Optional[Path] = None
    if flt.folder:
        folder_root = check_path(flt.folder, mode="read")

    owns_store = store is None
    idx_store = store or IndexStore()
    try:
        all_rows = idx_store.list_files()
        filtered_rows: list[dict[str, Any]] = []
        for row in all_rows:
            p_str = str(row["path"])
            try:
                check_path(p_str, mode="read")
            except PermissionError:
                continue
            if _matches_filters(row, flt, folder_root):
                filtered_rows.append(row)

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            results = []
            for row in filtered_rows:
                results.append(
                    {
                        **row,
                        "folder": str(Path(row["path"]).parent),
                        "score": 0.0,
                        "snippet": "",
                    }
                )
        else:
            tokens = _tokenize_query(cleaned_query)
            fts_hits = _fts_search(idx_store, tokens)
            results = []
            for row in filtered_rows:
                p_str = str(row["path"])
                name_score = _score_filename(cleaned_query, tokens, str(row["name"]), p_str)
                fts = fts_hits.get(p_str)
                fts_score = float(fts["fts_score"]) if fts else 0.0
                if name_score <= 0.0 and fts_score <= 0.0:
                    continue
                lexical = round(
                    max(name_score, fts_score) + 0.25 * min(name_score, fts_score),
                    4,
                )
                results.append(
                    {
                        **row,
                        "folder": str(Path(p_str).parent),
                        "score": lexical,
                        "name_score": name_score,
                        "fts_score": fts_score,
                        "snippet": fts["snippet"] if fts else "",
                        "_rerank_text": (
                            f"{row['name']} {fts['chunk_text'][:500]}"
                            if fts
                            else str(row["name"])
                        ),
                    }
                )

            results.sort(key=lambda r: (r["score"], r.get("modified", 0.0)), reverse=True)

            # Optional Stage 2 embedding rerank strictly on the TOP 20 candidates only
            if rerank and provider is not None and results:
                top_candidates = results[:20]
                try:
                    texts = [cleaned_query] + [c["_rerank_text"] for c in top_candidates]
                    vecs = provider.embed(texts)
                    if vecs and len(vecs) == len(texts):
                        q_vec = vecs[0]
                        for cand, c_vec in zip(top_candidates, vecs[1:]):
                            emb_sim = _cosine_similarity(q_vec, c_vec)
                            cand["embed_score"] = round(emb_sim, 4)
                            cand["score"] = round(0.7 * cand["score"] + 0.3 * emb_sim, 4)
                        top_candidates.sort(key=lambda r: r["score"], reverse=True)
                        results = top_candidates + results[20:]
                except Exception:
                    pass

            for item in results:
                item.pop("_rerank_text", None)

        if flt.sort_by == "size_desc":
            results.sort(key=lambda r: int(r.get("size", 0)), reverse=True)
        elif flt.sort_by == "size_asc":
            results.sort(key=lambda r: int(r.get("size", 0)))
        elif flt.sort_by == "modified_desc":
            results.sort(key=lambda r: float(r.get("modified", 0.0)), reverse=True)
        elif flt.sort_by == "modified_asc":
            results.sort(key=lambda r: float(r.get("modified", 0.0)))
        elif flt.sort_by == "name_asc":
            results.sort(key=lambda r: str(r.get("name", "")).lower())

        return results[: max(1, flt.limit)]
    finally:
        if owns_store:
            idx_store.close()


def recent_files(
    *,
    days: int = 7,
    ext: Optional[str] = None,
    kind: Optional[str] = None,
    folder: Optional[str | Path] = None,
    limit: int = 30,
    store: Optional[IndexStore] = None,
) -> list[dict[str, Any]]:
    """Return files modified within the last ``days`` days, newest first."""
    cutoff = (datetime.now() - timedelta(days=max(0, days))).timestamp()
    flt = SearchFilters(
        ext=ext,
        kind=kind,
        folder=str(folder) if folder is not None else None,
        modified_after=cutoff,
        sort_by="modified_desc",
        limit=limit,
    )
    return search("", flt, store=store, rerank=False)


def find_duplicates(
    path: Optional[str | Path] = None,
    *,
    store: Optional[IndexStore] = None,
) -> list[dict[str, Any]]:
    """Group indexed files with identical non-null SHA-256 hashes."""
    folder_root: Optional[Path] = check_path(path, mode="read") if path else None
    owns_store = store is None
    idx_store = store or IndexStore()
    try:
        conn = next(idx_store.iter_connections())
        rows = conn.execute(
            """
            SELECT * FROM files
            WHERE sha256 IS NOT NULL AND sha256 != ''
            ORDER BY size DESC, path ASC
            """
        ).fetchall()

        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            item = dict(r)
            p_str = str(item["path"])
            try:
                check_path(p_str, mode="read")
            except PermissionError:
                continue
            if folder_root is not None:
                root_str = str(folder_root)
                if not (p_str == root_str or p_str.startswith(root_str.rstrip(os.sep) + os.sep)):
                    continue
            item["folder"] = str(Path(p_str).parent)
            groups.setdefault(str(item["sha256"]), []).append(item)

        dup_groups: list[dict[str, Any]] = []
        for sha, members in groups.items():
            if len(members) > 1:
                sz = int(members[0].get("size", 0))
                dup_groups.append(
                    {
                        "sha256": sha,
                        "size": sz,
                        "count": len(members),
                        "wasted_bytes": sz * (len(members) - 1),
                        "files": members,
                    }
                )
        dup_groups.sort(key=lambda g: (g["wasted_bytes"], g["count"]), reverse=True)
        return dup_groups
    finally:
        if owns_store:
            idx_store.close()


def folder_summary(
    path: str | Path,
    *,
    provider: Optional[BaseProvider] = None,
    store: Optional[IndexStore] = None,
) -> dict[str, Any]:
    """Summarize counts per type, newest files, total size, and optional local-LLM description."""
    safe_dir = check_path(path, mode="read")
    if not safe_dir.exists():
        raise FileNotFoundError(f"Folder not found: '{safe_dir}'")
    if not safe_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: '{safe_dir}'")

    owns_store = store is None
    idx_store = store or IndexStore()
    try:
        rows = search(
            "",
            SearchFilters(folder=str(safe_dir), sort_by="modified_desc", limit=5000),
            store=idx_store,
            rerank=False,
        )
        # If folder hasn't been indexed yet, inspect allowlisted metadata non-destructively
        if not rows:
            for root_str, dirnames, filenames in os.walk(safe_dir, followlinks=False):
                rp = Path(root_str)
                dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".")]
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    fp = rp / fname
                    try:
                        real_fp = check_path(fp, mode="read")
                        st = real_fp.stat()
                    except (PermissionError, OSError):
                        continue
                    rows.append(
                        {
                            "path": str(real_fp),
                            "name": real_fp.name,
                            "ext": real_fp.suffix.lower(),
                            "kind": classify_kind(real_fp),
                            "size": int(st.st_size),
                            "modified": float(st.st_mtime),
                            "folder": str(real_fp.parent),
                        }
                    )
            rows.sort(key=lambda r: float(r.get("modified", 0.0)), reverse=True)

        counts_by_kind: dict[str, int] = {}
        size_by_kind: dict[str, int] = {}
        total_bytes = 0
        for row in rows:
            k = str(row.get("kind", "other"))
            sz = int(row.get("size", 0))
            counts_by_kind[k] = counts_by_kind.get(k, 0) + 1
            size_by_kind[k] = size_by_kind.get(k, 0) + sz
            total_bytes += sz

        newest = rows[:5]
        fallback_desc = (
            f"{safe_dir} contains {len(rows)} file(s) totaling {format_size(total_bytes)}."
        )
        description = fallback_desc

        if provider is not None and rows:
            try:
                kind_summary = ", ".join(f"{k}: {c}" for k, c in sorted(counts_by_kind.items()))
                sample_names = ", ".join(str(r["name"]) for r in newest)
                reply = provider.chat(
                    [
                        {
                            "role": "system",
                            "content": "Summarize this folder in 1-2 short factual sentences using only the provided counts and filenames.",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Folder: {safe_dir}\n"
                                f"Total files: {len(rows)}, Total size: {format_size(total_bytes)}\n"
                                f"Counts by kind: {kind_summary}\n"
                                f"Newest files: {sample_names}"
                            ),
                        },
                    ]
                )
                if reply and reply.strip():
                    description = reply.strip()
            except Exception:
                description = fallback_desc

        return {
            "folder": str(safe_dir),
            "total_files": len(rows),
            "total_bytes": total_bytes,
            "counts_by_kind": counts_by_kind,
            "size_by_kind": size_by_kind,
            "newest_files": newest,
            "description": description,
        }
    finally:
        if owns_store:
            idx_store.close()


def explain_file(
    path: str | Path,
    *,
    provider: BaseProvider,
    store: Optional[IndexStore] = None,
    max_chunks: int = 8,
    fast_provider: Optional[BaseProvider] = None,
    chunk_timeout_s: float = 45.0,
    console: Optional[Console] = None,
) -> dict[str, Any]:
    """Read an allowlisted non-excluded file in chunks and explain it via grounded analysis."""
    safe_file = check_path(path, mode="read")
    if not safe_file.exists():
        raise FileNotFoundError(f"File not found: '{safe_file}'")
    if safe_file.is_dir():
        raise IsADirectoryError(f"Expected a file, got directory: '{safe_file}'")

    cfg = load_config()
    excluded, hidden = is_excluded_path(safe_file, user_patterns=cfg.index_exclude or ())
    if excluded or hidden:
        raise PermissionError(
            f"Refused to read excluded/sensitive file '{safe_file}' for LLM explanation."
        )

    st = safe_file.stat()
    chunks: list[str] = []
    if store is not None:
        stored_chunks = store.get_chunks_for_path(str(safe_file))
        chunks = [str(c["text"]) for c in stored_chunks]

    if not chunks:
        from spark_cli.index.extract import chunk_text

        res = extract_file_text(safe_file)
        if res.text:
            chunks = chunk_text(res.text)

    if not chunks:
        explanation = (
            f"File `{safe_file}` ({format_size(int(st.st_size))}) has no extractable text "
            f"(kind: {classify_kind(safe_file)})."
        )
        return {
            "path": str(safe_file),
            "name": safe_file.name,
            "folder": str(safe_file.parent),
            "size": int(st.st_size),
            "modified": float(st.st_mtime),
            "chunks_used": 0,
            "explanation": explanation,
            "citations": [str(safe_file)],
            "grounded": False,
        }

    selected = chunks[:max_chunks]
    fast = resolve_fast_provider(provider, fast_provider=fast_provider, config=cfg)
    step_timings: list[dict[str, Any]] = []
    partial = False
    full_text = "\n\n".join(selected)
    src = GroundedSource(label=safe_file.name, location=str(safe_file), text=full_text)

    if len(selected) > 1:
        chunk_dicts = [
            {
                "label": safe_file.name,
                "location": f"{safe_file}, chunk {i + 1}/{len(selected)}",
                "citation": f"[{safe_file} (chunk {i + 1}/{len(selected)})]",
                "chunk_index": i,
                "total_chunks": len(selected),
                "text": ch,
            }
            for i, ch in enumerate(selected)
        ]
        mapped, partial = _run_map_phase(
            chunk_dicts,
            f"Explain contents of {safe_file.name}",
            fast,
            chunk_timeout_s,
            console,
            step_timings,
        )
        joined = "\n".join(f"{m['citation']}: {m['text']}" for m in mapped)
    else:
        joined = f"[Chunk 1]\n{selected[0]}"

    t0 = time.monotonic()
    reply, timed_out, err = _call_with_timeout(
        lambda: provider.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a local file assistant. Explain what this file is about using ONLY facts "
                        "stated in the file text, citing the exact file path provided. Never invent details."
                    ),
                },
                {
                    "role": "user",
                    "content": f"File path: {safe_file}\n\n{joined}",
                },
            ]
        ),
        chunk_timeout_s,
    )
    elapsed = time.monotonic() - t0
    step_timings.append(
        {
            "step": "explain_reduce",
            "model": getattr(provider, "model", getattr(provider, "name", "main")),
            "elapsed_s": round(elapsed, 3),
            "status": "timeout" if timed_out else ("error" if err else "ok"),
        }
    )
    if console is not None:
        console.print(f"[{DIM_GRAY}][Explain {safe_file.name}] ({elapsed:.2f}s)[/]")

    if timed_out or not reply:
        partial = True
        explanation = f"Source: {safe_file}\n[Partial excerpt]\n{selected[0][:500]}"
        kept: list[str] = [explanation]
        removed: list[str] = []
    else:
        raw_exp = reply.strip()
        do_llm = not is_fake_provider(fast) or fast is not provider
        kept, removed = verify_and_prune_grounded(
            [raw_exp],
            [src],
            fast_provider=fast,
            run_llm_check=do_llm,
            chunk_timeout_s=min(chunk_timeout_s, 30.0),
            console=console,
            step_timings=step_timings,
        )
        if kept:
            explanation = kept[0]
        else:
            explanation = f"Source: {safe_file}\nNot found in the source."
        if str(safe_file) not in explanation:
            explanation = f"Source: {safe_file}\n{explanation}"

    log_audit_event("index", f"explain_file({safe_file})", "SAFE", "allowed", f"chunks={len(selected)}")
    return {
        "path": str(safe_file),
        "name": safe_file.name,
        "folder": str(safe_file.parent),
        "size": int(st.st_size),
        "modified": float(st.st_mtime),
        "chunks_used": len(selected),
        "explanation": explanation,
        "citations": [str(safe_file)],
        "grounded": bool(kept),
        "removed_claims": removed,
        "partial": partial,
        "step_timings": step_timings,
    }


def answer_file_question(
    question: str,
    *,
    provider: Optional[BaseProvider] = None,
    store: Optional[IndexStore] = None,
    limit: int = 10,
    fast_provider: Optional[BaseProvider] = None,
    chunk_timeout_s: float = 45.0,
    console: Optional[Console] = None,
) -> dict[str, Any]:
    """Answer a natural-language question using the local index without inventing paths or facts."""
    owns_store = store is None
    idx_store = store or IndexStore()
    try:
        health_msg = check_index_health(idx_store)
        hits = search(
            question,
            SearchFilters(limit=limit),
            store=idx_store,
            provider=provider,
            rerank=provider is not None,
        )
        if not hits:
            return {
                "found": False,
                "health_warning": health_msg,
                "hits": [],
                "citations": [],
                "grounded": False,
                "answer": (
                    "No matching files were found in the local index. "
                    "Run `spark index build` to build or refresh your file index."
                ),
            }

        answer_text = ""
        citations = [str(h["path"]) for h in hits[:6]]
        removed_claims: list[str] = []
        step_timings: list[dict[str, Any]] = []
        partial = False
        grounded = True

        if provider is not None:
            fast = resolve_fast_provider(provider, fast_provider=fast_provider)
            context_lines = []
            sources: list[GroundedSource] = []
            for idx, h in enumerate(hits[:6], 1):
                snip = h.get("snippet") or "(filename/metadata match)"
                stored = idx_store.get_chunks_for_path(str(h["path"]))
                full_file_txt = "\n".join(str(c["text"]) for c in stored[:4]) if stored else snip
                context_lines.append(f"{idx}. {h['path']} — {full_file_txt[:1400] if stored else snip}")
                sources.append(
                    GroundedSource(
                        label=Path(str(h["path"])).name,
                        location=str(h["path"]),
                        text=f"{h['path']} {snip}\n{full_file_txt}",
                    )
                )

            t0 = time.monotonic()
            reply, timed_out, err = _call_with_timeout(
                lambda: provider.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Answer the user's file question using ONLY the exact file paths and snippets provided. "
                                "Never invent or guess any file path or fact. Cite the full absolute path. "
                                "If the answer is not in the provided files, say 'Not found in the source.'"
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Question: {question}\n\nMatches:\n" + "\n".join(context_lines),
                        },
                    ]
                ),
                chunk_timeout_s,
            )
            elapsed = time.monotonic() - t0
            step_timings.append(
                {
                    "step": "ask_files_answer",
                    "model": getattr(provider, "model", getattr(provider, "name", "main")),
                    "elapsed_s": round(elapsed, 3),
                    "status": "timeout" if timed_out else ("error" if err else "ok"),
                }
            )
            if timed_out:
                partial = True
                answer_text = ""
            elif reply and reply.strip():
                raw_ans = reply.strip()
                do_llm = not is_fake_provider(fast) or fast is not provider
                kept, removed_claims = verify_and_prune_grounded(
                    [raw_ans],
                    sources,
                    fast_provider=fast,
                    run_llm_check=do_llm,
                    chunk_timeout_s=min(chunk_timeout_s, 30.0),
                    console=console,
                    step_timings=step_timings,
                )
                if kept:
                    answer_text = kept[0]
                    if hits and str(hits[0]["path"]) not in answer_text:
                        answer_text = f"{answer_text}\nSources: {', '.join(citations[:3])}"
                else:
                    grounded = False
                    answer_text = "Not found in the source."

        if not answer_text:
            top = hits[0]
            snip = f" — {top['snippet']}" if top.get("snippet") else ""
            answer_text = f"Top match: {top['path']}{snip}"

        return {
            "found": grounded,
            "grounded": grounded,
            "health_warning": health_msg,
            "hits": hits,
            "citations": citations,
            "removed_claims": removed_claims,
            "partial": partial,
            "step_timings": step_timings,
            "answer": answer_text,
        }
    finally:
        if owns_store:
            idx_store.close()


def _should_prompt_open(input_fn: Optional[Callable[[str], str]]) -> bool:
    if input_fn is not None:
        return True
    if builtins.input is not _ORIG_INPUT:
        return True
    if os.environ.get("SPARK_NON_INTERACTIVE") == "1":
        return False
    return bool(sys.stdin is not None and sys.stdin.isatty())


def maybe_prompt_open_folder(
    target_path: str | Path,
    *,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    """Prompt 'Open folder? [y/n]' and open the parent folder via allowlisted open_path."""
    out = console or create_console()
    if not _should_prompt_open(input_fn):
        return False
    reader = input_fn or builtins.input
    try:
        ans = (reader("Open folder? [y/n]: ") or "n").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    if ans in ("y", "yes"):
        p = Path(target_path)
        folder = p if p.is_dir() else p.parent
        opened = open_path(folder)
        out.print(f"[{GREEN}]✔ Opened folder:[/] {opened}")
        return True
    return False


def render_file_results(
    rows: list[dict[str, Any]],
    *,
    title: str,
    console: Optional[Console] = None,
    health_warning: Optional[str] = None,
    show_snippet: bool = False,
    prompt_open: bool = True,
    input_fn: Optional[Callable[[str], str]] = None,
) -> None:
    """Render matched files with full absolute paths in a Rich table plus optional Open folder prompt."""
    out = console or create_console()
    if health_warning:
        out.print(f"[{YELLOW}]⚠ {health_warning}[/]")

    if not rows:
        out.print(
            f"[{YELLOW}]No matching files found.[/] "
            "Try rebuilding the index with: [cyan]spark index build[/cyan]"
        )
        return

    table = Table(
        title=f"[bold {YELLOW}]{title}[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", width=4)
    table.add_column("Name", style=f"bold {CYAN}")
    table.add_column("Folder", style=DIM_GRAY)
    table.add_column("Size", justify="right", width=10)
    table.add_column("Modified", style=DIM_GRAY, width=19)
    if show_snippet:
        table.add_column("Snippet")

    for idx, row in enumerate(rows, 1):
        mod_ts = float(row.get("modified", 0.0))
        mod_str = (
            datetime.fromtimestamp(mod_ts).isoformat(timespec="seconds")
            if mod_ts > 0
            else "-"
        )
        vals = [
            str(idx),
            str(row.get("name", "")),
            str(row.get("folder") or Path(str(row["path"])).parent),
            format_size(int(row.get("size", 0))),
            mod_str,
        ]
        if show_snippet:
            vals.append(str(row.get("snippet", ""))[:80])
        table.add_row(*vals)

    out.print(table)
    out.print(f"[bold {YELLOW}]Full paths:[/]")
    for idx, row in enumerate(rows, 1):
        out.print(f"  {idx}. {row['path']}", soft_wrap=True, highlight=False)

    if prompt_open:
        maybe_prompt_open_folder(rows[0]["path"], console=out, input_fn=input_fn)
