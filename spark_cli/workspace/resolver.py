"""Resolution helpers for Spark workspace: explicit path -> workspace lookup -> file index."""

from __future__ import annotations

import builtins
from dataclasses import dataclass, field
import difflib
from pathlib import Path
from typing import Callable, Optional, Sequence

from rich.console import Console

from spark_cli.config import SparkConfig
from spark_cli.safety.paths import looks_like_extension_only
from spark_cli.ui.theme import CYAN, DIM_GRAY, create_console
from spark_cli.workspace.manager import (
    WORKSPACE_SUBFOLDERS,
    _iter_user_files_in_folder,
    get_workspace_root,
    is_workspace_initialized,
)


@dataclass
class WorkspaceResolveResult:
    """Resolved file path with source stage ('explicit', 'workspace', or 'index')."""

    path: Optional[Path]
    source: str = ""
    candidates: list[Path] = field(default_factory=list)


def _looks_explicit_path(raw: str) -> bool:
    s = raw.strip().lstrip("@").strip("\"'").strip()
    if not s:
        return False
    return s.startswith(("/", "~/", "./", "../")) or "/" in s or "\\" in s


def _score_candidate(query_low: str, path: Path) -> float:
    if not query_low:
        return 0.0
    name_low = path.name.lower()
    stem_low = path.stem.lower()
    if query_low == name_low or query_low == stem_low:
        return 1.0
    if query_low in name_low:
        return 0.88 + min(0.10, len(query_low) / max(1, len(name_low)) * 0.1)
    q_tokens = [t for t in query_low.replace("_", " ").replace("-", " ").split() if len(t) >= 2]
    if q_tokens and all(t in name_low for t in q_tokens):
        return 0.82
    return difflib.SequenceMatcher(None, query_low, stem_low).ratio()


def find_workspace_candidates(
    query: str,
    *,
    preferred_subfolders: Sequence[str] = (),
    extensions: Sequence[str] = (),
    cfg: Optional[SparkConfig] = None,
    limit: int = 10,
) -> list[Path]:
    """Find matching files inside the Spark workspace, preferring *preferred_subfolders*."""
    if not is_workspace_initialized(cfg):
        return []
    root = get_workspace_root(cfg=cfg)
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions if e}
    q_clean = query.strip().lstrip("@").strip("\"'").strip()
    q_low = q_clean.lower()

    ordered_subs: list[str] = [s for s in preferred_subfolders if s in WORKSPACE_SUBFOLDERS]
    for s in WORKSPACE_SUBFOLDERS:
        if s not in ordered_subs and s not in ("outputs", "inbox"):
            ordered_subs.append(s)
    for tail in ("inbox", "outputs"):
        if tail not in ordered_subs:
            ordered_subs.append(tail)

    scored: list[tuple[float, int, Path]] = []
    generic_mode = not q_low or q_low in ("paper", "pdf", "file", "video", "videos", "content", "latest")

    for rank_idx, sub in enumerate(ordered_subs):
        files = _iter_user_files_in_folder(root / sub)
        for fp in files:
            if ext_set and fp.suffix.lower() not in ext_set:
                continue
            if generic_mode:
                if not preferred_subfolders or sub in preferred_subfolders:
                    scored.append((0.75, rank_idx, fp))
                continue
            sc = _score_candidate(q_low, fp)
            # Small bonus when file is inside the preferred subfolder for the task
            bonus = 0.08 if sub in preferred_subfolders else 0.0
            if sc >= 0.50:
                scored.append((min(1.0, sc + bonus), rank_idx, fp))

    scored.sort(key=lambda item: (-item[0], item[1], item[2].name.lower()))
    deduped: list[Path] = []
    seen: set[str] = set()
    for _sc, _r, fp in scored:
        key = str(fp.resolve())
        if key not in seen:
            seen.add(key)
            deduped.append(fp)
            if len(deduped) >= limit:
                break
    return deduped


def find_index_candidates(
    query: str,
    *,
    extensions: Sequence[str] = (),
    limit: int = 10,
) -> list[Path]:
    """Query the Stage 8I local SQLite index for files matching *query* cleanly."""
    q_clean = query.strip().lstrip("@").strip("\"'").strip()
    if not q_clean:
        return []
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions if e}
    results: list[Path] = []
    seen: set[str] = set()
    try:
        from spark_cli.index.store import IndexStore

        q_stem = Path(q_clean).stem.lower()
        q_low = q_clean.lower()
        with IndexStore() as store:
            cur = store._conn.execute("SELECT path, name FROM files")
            rows = cur.fetchall()
        scored: list[tuple[float, Path]] = []
        for row in rows:
            p = Path(str(row[0]))
            if not p.is_file():
                continue
            if ext_set and p.suffix.lower() not in ext_set:
                continue
            sc = max(_score_candidate(q_low, p), _score_candidate(q_stem, p))
            if sc >= 0.55:
                scored.append((sc, p))
        scored.sort(key=lambda t: (-t[0], t[1].name.lower()))
        for _sc, p in scored:
            k = str(p.resolve())
            if k not in seen:
                seen.add(k)
                results.append(p)
                if len(results) >= limit:
                    break
    except Exception:
        return []
    return results


def _pick_from_candidates(
    candidates: list[Path],
    *,
    source_label: str,
    console: Console,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Optional[Path]:
    if not candidates:
        return None
    if len(candidates) == 1:
        console.print(f"[{DIM_GRAY}]Resolved from {source_label}: {candidates[0]}[/]")
        return candidates[0]

    console.print(f"[{CYAN}]Multiple matching files found ({source_label}):[/]")
    for idx, p in enumerate(candidates, 1):
        console.print(f"  [{idx}] {p}")

    reader = input_fn or builtins.input
    try:
        ans = (reader(f"Select file [1-{len(candidates)}] (or Enter for [1]): ") or "1").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if ans.isdigit():
        num = int(ans)
        if 1 <= num <= len(candidates):
            return candidates[num - 1]
    return candidates[0]


def resolve_spark_file(
    query: str | Path,
    *,
    preferred_subfolders: Sequence[str] = (),
    extensions: Sequence[str] = (),
    cfg: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    prompt_if_ambiguous: bool = True,
) -> WorkspaceResolveResult:
    """Resolve a user file reference in order: explicit path -> Spark workspace -> file index."""
    raw = str(query or "").strip().lstrip("@").strip("\"'").strip()
    if not raw or looks_like_extension_only(raw):
        return WorkspaceResolveResult(path=None, source="")

    out = console or create_console()

    # 1. Explicit path or direct cwd hit
    explicit_cand = Path(raw).expanduser()
    if _looks_explicit_path(raw) or explicit_cand.exists():
        if explicit_cand.is_file():
            return WorkspaceResolveResult(path=explicit_cand, source="explicit", candidates=[explicit_cand])
        # If user wrote an explicit path that does not exist, do NOT silently guess another file
        if _looks_explicit_path(raw):
            return WorkspaceResolveResult(path=None, source="explicit")

    # 2. Spark workspace filename / fuzzy lookup
    ws_matches = find_workspace_candidates(
        raw,
        preferred_subfolders=preferred_subfolders,
        extensions=extensions,
        cfg=cfg,
    )
    if ws_matches:
        if len(ws_matches) == 1 or not prompt_if_ambiguous:
            if len(ws_matches) == 1:
                out.print(f"[{DIM_GRAY}]Found in Spark workspace: {ws_matches[0]}[/]")
            return WorkspaceResolveResult(path=ws_matches[0], source="workspace", candidates=ws_matches)
        picked = _pick_from_candidates(
            ws_matches,
            source_label="Spark workspace",
            console=out,
            input_fn=input_fn,
        )
        return WorkspaceResolveResult(path=picked, source="workspace", candidates=ws_matches)

    # 3. Local file index fallback
    idx_matches = find_index_candidates(raw, extensions=extensions)
    if idx_matches:
        if len(idx_matches) == 1 or not prompt_if_ambiguous:
            if len(idx_matches) == 1:
                out.print(f"[{DIM_GRAY}]Found via file index: {idx_matches[0]}[/]")
            return WorkspaceResolveResult(path=idx_matches[0], source="index", candidates=idx_matches)
        picked = _pick_from_candidates(
            idx_matches,
            source_label="file index",
            console=out,
            input_fn=input_fn,
        )
        return WorkspaceResolveResult(path=picked, source="index", candidates=idx_matches)

    return WorkspaceResolveResult(path=None, source="")
