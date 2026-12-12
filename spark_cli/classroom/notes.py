"""Class notes knowledge management on Stage 8I index + Stage 2 RAG `class_notes` collection (Stage 8F-2)."""

from __future__ import annotations

import asyncio
import builtins
import hashlib
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Optional, Sequence

from pypdf import PdfReader
from pptx import Presentation
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.config import SparkConfig, ensure_spark_home, get_outputs_dir, load_config
from spark_cli.docs.local_builder import build_local_docx_from_structured_doc, save_output_mirror
from spark_cli.index.extract import (
    DEFAULT_MAX_TEXT_BYTES,
    chunk_text,
    extract_file_text,
    is_excluded_path,
)
from spark_cli.index.scanner import build_index
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.rag.grounded import (
    GroundedSource,
    _call_with_timeout,
    analyze_grounded_summary,
    is_fake_provider,
    resolve_fast_provider,
    verify_and_prune_grounded,
)
from spark_cli.rag.store import RAGStore
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.injection import detect_and_strip_injection
from spark_cli.safety.paths import check_path
from spark_cli.safety.secrets import redact_secrets
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

CLASS_NOTES_COLLECTION = "class_notes"
_ORIG_INPUT = builtins.input
_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "the",
        "and",
        "for",
        "with",
        "from",
        "about",
        "that",
        "this",
        "these",
        "those",
        "into",
        "explain",
        "tell",
        "does",
        "did",
        "can",
        "could",
    }
)


def _prompt_confirm(
    prompt: str,
    *,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    if yes:
        return True
    reader = input_fn
    if reader is None:
        if builtins.input is not _ORIG_INPUT:
            reader = builtins.input
        elif os.environ.get("SPARK_NON_INTERACTIVE") == "1":
            return False
        elif sys.stdin is not None and sys.stdin.isatty():
            reader = builtins.input
        else:
            return False
    try:
        ans = (reader(prompt) or "n").strip().lower()
        return ans in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def _extract_located_chunks(path: Path) -> list[tuple[str, str, int]]:
    """Extract sanitized text chunks with location metadata: ``(text, location_label, page_or_slide)``."""
    ext = path.suffix.lower()
    out: list[tuple[str, str, int]] = []

    if ext == ".pdf":
        reader = PdfReader(str(path))
        total_bytes = 0
        for p_idx, page in enumerate(reader.pages[:200], 1):
            raw = (page.extract_text() or "").strip()
            if not raw:
                continue
            _, _, clean = detect_and_strip_injection(raw)
            for piece in chunk_text(clean):
                total_bytes += len(piece.encode("utf-8", errors="ignore"))
                if total_bytes > DEFAULT_MAX_TEXT_BYTES:
                    return out
                out.append((piece, f"page {p_idx}", p_idx))
        return out

    if ext == ".pptx":
        prs = Presentation(str(path))
        total_bytes = 0
        for s_idx, slide in enumerate(prs.slides, 1):
            bits: list[str] = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False):
                    t = (shape.text_frame.text or "").strip()
                    if t:
                        bits.append(t)
            if getattr(slide, "has_notes_slide", False):
                try:
                    nt = (slide.notes_slide.notes_text_frame.text or "").strip()
                    if nt:
                        bits.append(f"Notes: {nt}")
                except Exception:
                    pass
            joined = "\n".join(bits).strip()
            if not joined:
                continue
            _, _, clean = detect_and_strip_injection(joined)
            for piece in chunk_text(clean):
                total_bytes += len(piece.encode("utf-8", errors="ignore"))
                if total_bytes > DEFAULT_MAX_TEXT_BYTES:
                    return out
                out.append((piece, f"slide {s_idx}", s_idx))
        return out

    res = extract_file_text(path)
    if not res.text:
        return out
    _, _, clean = detect_and_strip_injection(res.text)
    for c_idx, piece in enumerate(chunk_text(clean), 1):
        out.append((piece, f"section {c_idx}", c_idx))
    return out


def add_class_notes(
    folder: str | Path,
    *,
    class_name: Optional[str] = None,
    yes: bool = False,
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Index a class folder with Stage 8I and ingest chunks into RAG collection ``class_notes``."""
    out = console or create_console()
    safe_dir = check_path(folder, mode="read")
    if not safe_dir.exists():
        raise FileNotFoundError(f"Folder not found: '{safe_dir}'")
    if not safe_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory: '{safe_dir}'")

    cls_label = (class_name or safe_dir.name).strip() or safe_dir.name
    if not _prompt_confirm(
        f"Index and store class notes from '{safe_dir}' under class '{cls_label}' into local RAG? [y/n]: ",
        yes=yes,
        input_fn=input_fn,
    ):
        return {"cancelled": True, "class_name": cls_label, "files": 0, "chunks": 0}

    cfg = load_config()
    emb_provider = provider or get_provider(cfg, warn_on_fallback=False)
    rag_store = store or RAGStore()

    # 1. Index with Stage 8I SQLite FTS5
    idx_summary = build_index([safe_dir], show_progress=False, console=out)

    # 2. Walk allowlisted files and ingest into `class_notes`
    user_excl = list(cfg.index_exclude or [])
    files_ingested = 0
    chunks_added = 0
    col = rag_store.get_collection(CLASS_NOTES_COLLECTION)

    for root_str, dirnames, filenames in os.walk(safe_dir, followlinks=False):
        rp = Path(root_str)
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".")]
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fp = rp / fname
            try:
                real_fp = check_path(fp, mode="read")
            except PermissionError:
                continue
            excl, hidden = is_excluded_path(fp, root=safe_dir, user_patterns=user_excl)
            if excl or hidden:
                continue

            located = _extract_located_chunks(real_fp)
            if not located:
                continue

            texts = [redact_secrets(t) for t, _loc, _num in located]
            vecs = emb_provider.embed(texts)
            if not vecs or len(vecs) != len(texts):
                continue

            path_hash = hashlib.sha256(str(real_fp).encode("utf-8")).hexdigest()[:12]
            ids = [f"cn_{path_hash}_{i}" for i in range(len(texts))]
            metas = [
                {
                    "class_name": cls_label,
                    "source": str(real_fp),
                    "filename": real_fp.name,
                    "location": loc,
                    "page": int(num),
                }
                for _t, loc, num in located
            ]
            # Upsert cleanly (delete existing chunks for this file if re-ingesting)
            try:
                col.delete(where={"source": str(real_fp)})
            except Exception:
                pass
            rag_store.add_chunks(
                CLASS_NOTES_COLLECTION,
                ids=ids,
                documents=texts,
                embeddings=vecs,
                metadatas=metas,
            )
            files_ingested += 1
            chunks_added += len(texts)

    log_audit_event(
        "notes",
        f"notes_add({cls_label})",
        "SAFE",
        "allowed",
        f"files={files_ingested}, chunks={chunks_added}",
    )
    return {
        "cancelled": False,
        "class_name": cls_label,
        "folder": str(safe_dir),
        "files": files_ingested,
        "chunks": chunks_added,
        "indexed": idx_summary.scanned,
    }


def _query_class_notes(
    query: str,
    *,
    class_name: Optional[str] = None,
    k: int = 6,
    provider: BaseProvider,
    store: RAGStore,
) -> list[dict[str, Any]]:
    """Query `class_notes` collection with optional class filter and lexical fallback scoring."""
    col = store.get_collection(CLASS_NOTES_COLLECTION)
    total = col.count()
    if total == 0:
        return []

    q_vecs = provider.embed([query.strip()])
    if not q_vecs:
        return []

    raw = col.query(
        query_embeddings=[q_vecs[0]],
        n_results=min(max(k * 3, 12), total),
        include=["documents", "metadatas", "distances"],
    )
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]
    ids = raw.get("ids", [[]])[0]

    q_tokens = {
        t
        for t in re.findall(r"[a-z0-9_]+", query.lower())
        if len(t) >= 3 and t not in _STOPWORDS
    }

    candidates: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs):
        meta = metas[idx] if idx < len(metas) else {}
        if class_name:
            stored_cls = str(meta.get("class_name", "")).lower()
            if class_name.strip().lower() not in stored_cls:
                continue
        dist = float(distances[idx]) if idx < len(distances) else 1.0
        sem_score = max(0.0, 1.0 - dist)
        doc_low = str(doc or "").lower()
        tok_hits = sum(1 for t in q_tokens if t in doc_low)
        lex_score = (tok_hits / len(q_tokens)) if q_tokens else 0.0
        combined = round(0.55 * sem_score + 0.45 * lex_score, 4)
        candidates.append(
            {
                "id": ids[idx] if idx < len(ids) else str(idx),
                "document": str(doc or ""),
                "source": str(meta.get("source") or "unknown"),
                "filename": str(meta.get("filename") or ""),
                "location": str(meta.get("location") or ""),
                "page": int(meta.get("page") or 0),
                "class_name": str(meta.get("class_name") or ""),
                "sem_score": sem_score,
                "lex_score": lex_score,
                "score": combined,
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:k]


def ask_class_notes(
    question: str,
    *,
    class_name: Optional[str] = None,
    k: int = 5,
    provider: Optional[BaseProvider] = None,
    fast_provider: Optional[BaseProvider] = None,
    chunk_timeout_s: float = 45.0,
    store: Optional[RAGStore] = None,
    console: Optional[Console] = None,
) -> dict[str, Any]:
    """Answer a question strictly from ingested class notes with file+page/slide citations."""
    cfg = load_config()
    active_provider = provider or get_provider(cfg, warn_on_fallback=False)
    rag_store = store or RAGStore()

    hits = _query_class_notes(
        question,
        class_name=class_name,
        k=k,
        provider=active_provider,
        store=rag_store,
    )

    # Require genuine relevance: either lexical token overlap OR high semantic similarity
    relevant = [
        h
        for h in hits
        if h["lex_score"] > 0.0 or h["sem_score"] >= 0.72
    ]
    if not relevant:
        return {
            "found": False,
            "grounded": False,
            "answer": "Not in your notes — no relevant passages were found in the ingested class notes.",
            "citations": [],
        }

    context_blocks = []
    citations: list[dict[str, Any]] = []
    grounded_sources: list[GroundedSource] = []
    for idx, h in enumerate(relevant, 1):
        loc = h["location"] or f"page {h['page']}"
        context_blocks.append(f"[{idx}] {h['source']} ({loc}):\n{h['document']}")
        citations.append(
            {
                "source": h["source"],
                "filename": h["filename"],
                "location": loc,
                "page": h["page"],
                "class_name": h["class_name"],
                "snippet": h["document"][:140].replace("\n", " "),
            }
        )
        grounded_sources.append(
            GroundedSource(
                label=str(h["filename"] or h["source"]),
                location=str(loc),
                text=f"{h['source']} {h['filename']} {loc}\n{h['document']}",
            )
        )

    fast = resolve_fast_provider(active_provider, fast_provider=fast_provider, config=cfg)
    step_timings: list[dict[str, Any]] = []
    partial = False

    t0 = time.monotonic()
    reply, timed_out, err = _call_with_timeout(
        lambda: active_provider.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Answer the question ONLY using the provided class notes excerpts. "
                        "Cite the exact file path and page/slide for each claim. "
                        "Never guess or invent information. "
                        "If the excerpts do not contain the answer, reply exactly: 'Not in your notes.'"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nNotes Excerpts:\n" + "\n\n".join(context_blocks),
                },
            ]
        ),
        chunk_timeout_s,
    )
    elapsed = time.monotonic() - t0
    step_timings.append(
        {
            "step": "notes_ask",
            "model": getattr(active_provider, "model", getattr(active_provider, "name", "main")),
            "elapsed_s": round(elapsed, 3),
            "status": "timeout" if timed_out else ("error" if err else "ok"),
        }
    )

    if timed_out:
        partial = True
        ans = (
            f"Partial excerpts (timed out) from {citations[0]['source']} ({citations[0]['location']}): "
            f"{citations[0]['snippet']}"
        )
        return {
            "found": True,
            "grounded": True,
            "partial": True,
            "answer": ans,
            "citations": citations,
            "step_timings": step_timings,
        }

    ans = (reply or "").strip()
    if not ans or "not in your notes" in ans.lower() or "not found in the source" in ans.lower():
        if "not in your notes" in ans.lower() or "not found in the source" in ans.lower():
            return {
                "found": False,
                "grounded": False,
                "answer": "Not in your notes — not found in the source.",
                "citations": [],
                "step_timings": step_timings,
            }
        ans = f"Based on your notes ({citations[0]['source']}, {citations[0]['location']}): {citations[0]['snippet']}"

    do_llm = not is_fake_provider(fast) or fast is not active_provider
    kept, removed = verify_and_prune_grounded(
        [ans],
        grounded_sources,
        fast_provider=fast,
        run_llm_check=do_llm,
        chunk_timeout_s=min(chunk_timeout_s, 30.0),
        console=console,
        step_timings=step_timings,
    )
    if not kept:
        return {
            "found": False,
            "grounded": False,
            "answer": "Not in your notes — not found in the source.",
            "citations": [],
            "removed_claims": removed,
            "step_timings": step_timings,
        }

    final_ans = kept[0]
    cite_preview = ", ".join(f"[{c['filename']} ({c['location']})]" for c in citations[:3])
    if citations and not any(
        c["filename"] in final_ans or c["source"] in final_ans for c in citations
    ):
        final_ans = f"{final_ans}\nSources: {cite_preview}"

    return {
        "found": True,
        "grounded": True,
        "partial": partial,
        "answer": final_ans,
        "citations": citations,
        "removed_claims": removed,
        "step_timings": step_timings,
    }


def summarize_notes(
    topic_or_file: str,
    *,
    fmt: str = "md",
    out: Optional[str | Path] = None,
    provider: Optional[BaseProvider] = None,
    fast_provider: Optional[BaseProvider] = None,
    chunk_timeout_s: float = 45.0,
    store: Optional[RAGStore] = None,
    console: Optional[Console] = None,
) -> dict[str, Any]:
    """Generate a grounded 1-page revision summary (.docx or .md) from a notes file or ingested topic."""
    cfg = load_config()
    active_provider = provider or get_provider(cfg, warn_on_fallback=False)
    rag_store = store or RAGStore()

    cleaned = (topic_or_file or "").strip().strip("'\"")
    source_text = ""
    title_hint = cleaned
    src_ref = cleaned
    grounded_sources: list[GroundedSource] = []

    cand_path = Path(cleaned).expanduser()
    if cand_path.exists() and cand_path.is_file():
        safe_file = check_path(cand_path, mode="read")
        res = extract_file_text(safe_file)
        _, _, source_text = detect_and_strip_injection(res.text)
        title_hint = safe_file.stem
        src_ref = str(safe_file)
        grounded_sources.append(GroundedSource(label=safe_file.name, location=str(safe_file), text=source_text))
    else:
        hits = _query_class_notes(
            cleaned,
            k=8,
            provider=active_provider,
            store=rag_store,
        )
        relevant = [h for h in hits if h["lex_score"] > 0.0 or h["sem_score"] >= 0.72]
        if not relevant:
            raise ValueError(f"Not in your notes: no material found matching '{cleaned}'.")
        source_text = "\n\n".join(f"[{h['filename']} {h['location']}]\n{h['document']}" for h in relevant)
        src_ref = ", ".join(dict.fromkeys(h["source"] for h in relevant))
        for h in relevant:
            grounded_sources.append(
                GroundedSource(
                    label=str(h["filename"] or h["source"]),
                    location=str(h["location"] or f"page {h['page']}"),
                    text=str(h["document"]),
                )
            )

    fast = resolve_fast_provider(active_provider, fast_provider=fast_provider, config=cfg)
    step_timings: list[dict[str, Any]] = []

    if len(source_text) > 2000:
        gres = analyze_grounded_summary(
            grounded_sources,
            title=f"Revision Summary: {title_hint}",
            main_provider=active_provider,
            fast_provider=fast,
            config=cfg,
            chunk_timeout_s=chunk_timeout_s,
            console=console,
        )
        title = f"Revision Summary: {title_hint}"
        overview = gres.overview
        key_points = gres.bullets or ([overview] if overview else [])
        takeaways = gres.takeaways
        step_timings.extend(gres.step_timings)
    else:
        schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "overview": {"type": "string"},
                "key_points": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "takeaways": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "overview", "key_points"],
        }
        raw, timed_out, err = _call_with_timeout(
            lambda: active_provider.chat_json(
                [
                    {
                        "role": "system",
                        "content": (
                            "Create a concise 1-page revision summary JSON strictly from the provided class notes. "
                            "Include only facts grounded in the notes."
                        ),
                    },
                    {"role": "user", "content": source_text[:18000]},
                ],
                schema,
                0.1,
            ),
            chunk_timeout_s,
        )
        if timed_out or not raw:
            title = f"Revision Summary: {title_hint}"
            overview = f"Partial notes excerpt ({src_ref}): {source_text[:300]}"
            key_points = [overview]
            takeaways = []
        else:
            data = _parse_dict_tolerantly(raw) or {}
            title = str(data.get("title") or f"Revision Summary: {title_hint}").strip()
            overview = str(data.get("overview") or "").strip()
            key_points = [str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()]
            takeaways = [str(x).strip() for x in (data.get("takeaways") or []) if str(x).strip()]

            do_llm = not is_fake_provider(fast) or fast is not active_provider
            kept_ov, _ = verify_and_prune_grounded(
                [overview] if overview else [], grounded_sources, fast_provider=fast, run_llm_check=do_llm
            )
            kept_kp, _ = verify_and_prune_grounded(
                key_points, grounded_sources, fast_provider=fast, run_llm_check=False
            )
            kept_tw, _ = verify_and_prune_grounded(
                takeaways, grounded_sources, fast_provider=fast, run_llm_check=False
            )
            overview = kept_ov[0] if kept_ov else (kept_kp[0] if kept_kp else "Not in your notes.")
            key_points = kept_kp or ([overview] if overview != "Not in your notes." else [])
            takeaways = kept_tw

    fmt_clean = fmt.strip().lower()
    if fmt_clean not in ("docx", "md"):
        fmt_clean = "md"

    ensure_spark_home()
    if out:
        out_path = check_path(out, mode="write")
    else:
        notes_out_dir = get_outputs_dir() / "notes"
        notes_out_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", title_hint).strip("-") or "notes-summary"
        out_path = notes_out_dir / f"{slug}-summary.{fmt_clean}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt_clean == "docx":
        sections = [
            {"heading": "Sources", "paragraphs": [src_ref]},
            {"heading": "Overview", "paragraphs": [overview] if overview else []},
            {"heading": "Key Revision Points", "bullets": key_points},
        ]
        if takeaways:
            sections.append({"heading": "Exam Takeaways", "bullets": takeaways})
        # Allow writing to ~/.spark/outputs/notes as well as allowlisted paths
        if str(get_outputs_dir()) in str(out_path):
            from docx import Document as _Doc

            d = _Doc()
            d.add_heading(title, level=1)
            for sec in sections:
                if sec.get("heading"):
                    d.add_heading(sec["heading"], level=2)
                for p in sec.get("paragraphs", []):
                    d.add_paragraph(p)
                for b in sec.get("bullets", []):
                    d.add_paragraph(f"• {b}")
            d.save(str(out_path))
        else:
            build_local_docx_from_structured_doc(title, sections, out_path)
    else:
        lines = [f"# {title}", f"Sources: {src_ref}", ""]
        if overview:
            lines.extend(["## Overview", overview, ""])
        if key_points:
            lines.append("## Key Revision Points")
            lines.extend(f"- {pt}" for pt in key_points)
            lines.append("")
        if takeaways:
            lines.append("## Exam Takeaways")
            lines.extend(f"- {tw}" for tw in takeaways)
            lines.append("")
        out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Summary artifact was not created at {out_path}")

    if out_path.parent.resolve() != (get_outputs_dir() / "notes").resolve():
        save_output_mirror(out_path, category="notes")
    return {
        "title": title,
        "output": str(out_path),
        "format": fmt_clean,
        "sources": src_ref,
        "step_timings": step_timings,
    }


async def quiz_from_class_notes(
    topic: str,
    *,
    questions: int = 5,
    qtype: str = "mcq",
    class_name: Optional[str] = None,
    forms_url: Optional[str] = None,
    yes: bool = False,
    yolo: bool = False,
    headless: Optional[bool] = None,
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
    console: Optional[Console] = None,
) -> dict[str, Any]:
    """Select matching files' text from class_notes and chain into GoogleFormRecipe."""
    from spark_cli.recipes.forms.builder import DEFAULT_FORMS_HOME_URL
    from spark_cli.recipes.forms.generator import generate_form_spec
    from spark_cli.recipes.forms.google_form import GoogleFormRecipe
    from spark_cli.recipes.runner import run_recipe

    out = console or create_console()
    cfg = load_config()
    active_provider = provider or get_provider(cfg, warn_on_fallback=False)
    rag_store = store or RAGStore()

    hits = _query_class_notes(
        topic,
        class_name=class_name,
        k=8,
        provider=active_provider,
        store=rag_store,
    )
    relevant = [h for h in hits if h["lex_score"] > 0.0 or h["sem_score"] >= 0.72]
    if not relevant:
        raise ValueError(f"Not in your notes: no material found matching '{topic}'.")

    selected_files = list(dict.fromkeys(h["source"] for h in relevant))
    source_text = "\n\n---\n\n".join(h["document"] for h in relevant)
    out.print(f"[{CYAN}]Generating {questions}-question quiz from {len(selected_files)} notes file(s)...[/]")

    form_spec = await generate_form_spec(
        topic,
        provider=active_provider,
        num_questions=questions,
        question_type=qtype,
        quiz_mode=True,
        collect_email=False,
        source_text=source_text,
    )
    recipe = GoogleFormRecipe()
    res = await run_recipe(
        recipe,
        {
            "topic": topic,
            "questions": questions,
            "type": qtype,
            "quiz": True,
            "form_spec": form_spec.model_dump(),
            "forms_url": forms_url or DEFAULT_FORMS_HOME_URL,
            "yes": yes,
        },
        provider=active_provider,
        config=cfg,
        ui=out,
        headless=headless,
        yolo=yolo,
        no_dashboard=True,
    )
    return {
        "success": res.success,
        "message": res.message,
        "selected_files": selected_files,
        "form_title": form_spec.title,
        "questions": len(form_spec.questions),
        "outputs": res.outputs,
    }


def list_class_notes(*, store: Optional[RAGStore] = None) -> list[dict[str, Any]]:
    """List ingested classes, file counts, and chunk counts from `class_notes`."""
    rag_store = store or RAGStore()
    col = rag_store.get_collection(CLASS_NOTES_COLLECTION)
    if col.count() == 0:
        return []
    res = col.get(include=["metadatas"])
    by_class: dict[str, dict[str, Any]] = {}
    for meta in res.get("metadatas", []) or []:
        if not isinstance(meta, dict):
            continue
        cls_name = str(meta.get("class_name") or "Uncategorized")
        src = str(meta.get("source") or "")
        entry = by_class.setdefault(cls_name, {"class_name": cls_name, "files": set(), "chunks": 0})
        if src:
            entry["files"].add(src)
        entry["chunks"] += 1
    out = [
        {"class_name": k, "file_count": len(v["files"]), "chunk_count": v["chunks"]}
        for k, v in sorted(by_class.items())
    ]
    return out


def remove_class_notes(class_name: str, *, store: Optional[RAGStore] = None) -> int:
    """Delete all `class_notes` RAG entries matching ``class_name`` (case-insensitive)."""
    rag_store = store or RAGStore()
    col = rag_store.get_collection(CLASS_NOTES_COLLECTION)
    if col.count() == 0:
        return 0
    res = col.get(include=["metadatas"])
    ids = res.get("ids", []) or []
    metas = res.get("metadatas", []) or []
    target_low = class_name.strip().lower()
    to_delete = [
        cid
        for cid, meta in zip(ids, metas)
        if isinstance(meta, dict) and str(meta.get("class_name", "")).strip().lower() == target_low
    ]
    if to_delete:
        col.delete(ids=to_delete)
    log_audit_event("notes", f"notes_remove({class_name})", "CAUTION", "allowed", f"deleted={len(to_delete)}")
    return len(to_delete)
