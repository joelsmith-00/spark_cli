"""Shared grounded analysis engine for Spark CLI.

Provides chunking, map-reduce summarization/QA with fast/main model splitting,
citation preservation, per-step timing & progress, chunk timeout handling,
and two-layer self-check verification that removes unsupported claims.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from rich.console import Console

from spark_cli.config import SparkConfig
from spark_cli.providers.base import BaseProvider

_CITATION_BRACKET_RE = re.compile(r"\[[^\]]{1,120}\]")
_FILE_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:tmp|home|Users|var|opt|etc)/)[^\s),;\]]+")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[$€£₹]?\d+(?:[.,:/-]\d+)*%?(?![A-Za-z0-9_])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_GENERIC_ACRONYMS = {
    "PDF", "DOC", "DOCX", "PPT", "PPTX", "XLS", "XLSX", "CSV", "TXT", "MD",
    "HTML", "JSON", "YAML", "URL", "URI", "HTTP", "HTTPS", "API", "CLI",
    "FAQ", "FYI", "ASAP", "UTC", "GMT", "IST", "EST", "PST", "USA", "ID",
    "NO", "OK", "NA", "N/A", "PM", "AM",
}

_GENERIC_CAP_WORDS = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "While", "Which", "What", "Who", "Whom", "Whose", "Why", "How", "Yes",
    "No", "Not", "None", "Null", "Unknown", "Note", "Notes", "Summary",
    "Overview", "Key", "Takeaway", "Takeaways", "Citation", "Citations",
    "Source", "Sources", "Mail", "Email", "Page", "Slide", "Chunk", "File",
    "Document", "Section", "Action", "Actions", "Deadline", "Deadlines",
    "Request", "Requests", "Attachment", "Attachments", "Date", "Subject",
    "Sender", "Recipient", "From", "To", "Answer", "Question", "Details",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    "Sunday", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
    "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept",
    "Oct", "Nov", "Dec", "Today", "Tomorrow", "Yesterday", "Morning",
    "Afternoon", "Evening", "Week", "Month", "Year", "Please", "Thanks",
    "Thank", "Regards", "Sincerely", "Dear", "Hello", "Hi", "However",
    "Additionally", "Furthermore", "Meanwhile", "Otherwise", "Overall",
    "Finally", "First", "Second", "Third", "Next", "Also", "Both", "Each",
    "Every", "Some", "Many", "Most", "Few", "All", "Any", "No", "Only",
    "Found", "Missing", "Unavailable",
}

_REFUSAL_MARKERS = (
    "not found in the source",
    "not in your notes",
    "not mentioned in the provided",
    "no relevant information in",
    "cannot answer from the provided",
    "does not contain information",
    "do not contain information",
    "not present in the source",
)

_MAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Concrete factual statements directly supported by this excerpt only.",
        },
        "not_relevant": {"type": "boolean"},
    },
    "required": ["facts"],
}

_SUMMARY_REDUCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "bullets": {"type": "array", "items": {"type": "string"}},
        "takeaways": {"type": "array", "items": {"type": "string"}},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["overview", "bullets", "takeaways"],
}

_QA_REDUCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "bullets": {"type": "array", "items": {"type": "string"}},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer"],
}

_SELF_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "supported": {"type": "array", "items": {"type": "string"}},
        "unsupported": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["supported", "unsupported"],
}


@dataclass
class GroundedSource:
    """A single labelled source snippet fed to the grounded analysis engine."""

    label: str
    location: str
    text: str

    def citation_tag(self) -> str:
        """Return a concise readable citation tag."""
        if self.location:
            return f"[{self.label} ({self.location})]"
        return f"[{self.label}]"


@dataclass
class GroundedResult:
    """Output produced by grounded summary or QA."""

    answer: str
    overview: str = ""
    bullets: list[str] = field(default_factory=list)
    takeaways: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    grounded: bool = True
    removed_claims: list[str] = field(default_factory=list)
    partial: bool = False
    step_timings: list[dict[str, Any]] = field(default_factory=list)


def is_fake_provider(provider: Any) -> bool:
    """Return True if *provider* is a test/fake provider."""
    if provider is None:
        return False
    return (
        "fake" in str(getattr(provider, "name", "")).lower()
        or "fake" in type(provider).__name__.lower()
    )


def resolve_fast_provider(
    main_provider: BaseProvider,
    fast_provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
) -> BaseProvider:
    """Choose the fast provider without hitting real Ollama inside fake tests."""
    if fast_provider is not None:
        return fast_provider
    if is_fake_provider(main_provider):
        return main_provider
    from spark_cli.providers.factory import get_fast_provider

    resolved = get_fast_provider(config=config, fallback=main_provider)
    return resolved or main_provider


def chunk_sources(
    sources: list[GroundedSource],
    chunk_size: int = 1800,
    overlap: int = 120,
    max_chunks: int = 24,
) -> list[dict[str, Any]]:
    """Split sources into word-boundary character chunks preserving citations."""
    chunks: list[dict[str, Any]] = []
    size = max(200, chunk_size)
    ov = max(0, min(overlap, size // 2))

    for src in sources:
        clean = (src.text or "").strip()
        if not clean:
            continue
        if len(clean) <= size:
            chunks.append(
                {
                    "label": src.label,
                    "location": src.location,
                    "citation": src.citation_tag(),
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "text": clean,
                }
            )
            continue

        pieces: list[str] = []
        start = 0
        n = len(clean)
        while start < n:
            end = min(n, start + size)
            if end < n:
                ws = clean.rfind(" ", start + size // 2, end)
                if ws > start:
                    end = ws
            piece = clean[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= n:
                break
            next_start = max(start + 1, end - ov)
            if next_start < n and clean[next_start - 1] not in (" ", "\n", "\t"):
                ws_after = clean.find(" ", next_start, min(n, next_start + 40))
                if ws_after != -1:
                    next_start = ws_after + 1
            start = next_start

        total = len(pieces)
        for idx, piece in enumerate(pieces):
            loc = f"{src.location}, chunk {idx + 1}/{total}" if src.location else f"chunk {idx + 1}/{total}"
            chunks.append(
                {
                    "label": src.label,
                    "location": loc,
                    "citation": f"[{src.label} ({loc})]",
                    "chunk_index": idx,
                    "total_chunks": total,
                    "text": piece,
                }
            )
            if len(chunks) >= max_chunks:
                return chunks

    return chunks[:max_chunks]


def _extract_json_dict(raw: str) -> Optional[dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _call_with_timeout(
    fn: Callable[[], str],
    timeout_s: float,
) -> tuple[Optional[str], bool, Optional[str]]:
    """Run an LLM call bounded by *timeout_s*. Returns (output, timed_out, error)."""
    if timeout_s <= 0:
        try:
            return fn(), False, None
        except Exception as exc:  # pragma: no cover - defensive
            return None, False, str(exc)

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        out = future.result(timeout=timeout_s)
        executor.shutdown(wait=False)
        return out, False, None
    except FuturesTimeoutError:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        return None, True, f"Timed out after {timeout_s:.1f}s"
    except Exception as exc:
        executor.shutdown(wait=False)
        return None, False, str(exc)


def _emit_progress(
    console: Optional[Console],
    message: str,
) -> None:
    if console is None:
        return
    try:
        console.print(f"[dim]{message}[/dim]")
    except Exception:
        pass


def _strip_citations(text: str, extra_markers: Sequence[str] = ()) -> str:
    cleaned = _CITATION_BRACKET_RE.sub(" ", text)
    for m in extra_markers:
        if m:
            cleaned = cleaned.replace(m, " ")
    cleaned = _FILE_PATH_RE.sub(" ", cleaned)
    return cleaned.strip()


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text or "") if p.strip()]
    return parts


def _normalize_digits(tok: str) -> list[str]:
    clean = tok.lstrip("$€£₹").rstrip("%.,:/-")
    parts = [p for p in re.split(r"[:/\-.,]", clean) if p]
    return [clean] + parts if clean else parts


def _is_claim_supported_by_corpus(
    claim: str,
    corpus_raw: str,
    corpus_lower: str,
    extra_markers: Sequence[str] = (),
) -> bool:
    """Deterministic Layer-A check ensuring numbers, dates, and distinctive names appear in source."""
    stripped = _strip_citations(claim, extra_markers=extra_markers)
    if not stripped:
        return True

    lower_claim = stripped.lower()
    if any(marker in lower_claim for marker in _REFUSAL_MARKERS):
        return False

    # 1. Numeric/date/money/percentage check (ignore list prefixes like "1.", "Point 1:", "Step 2:")
    clean_no_list_prefix = re.sub(
        r"^\s*(?:(?:Point|Item|Step|Part|Section|Bullet|#)\s*)?\d+[.):\-]\s+",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    for num_tok in _NUMBER_RE.findall(clean_no_list_prefix):
        variants = _normalize_digits(num_tok)
        if not any(v and v.lower() in corpus_lower for v in variants):
            return False

    # 2. Acronyms >= 3 uppercase chars
    for acr in re.findall(r"\b[A-Z]{3,}\b", clean_no_list_prefix):
        if acr in _GENERIC_ACRONYMS:
            continue
        if acr.lower() not in corpus_lower:
            return False

    # 3. CamelCase tokens (e.g., ZetaCorp, OpenAI)
    for camel in re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z]*\b", clean_no_list_prefix):
        if camel.lower() not in corpus_lower:
            return False

    # 4. Non-sentence-initial capitalized proper nouns >= 3 chars
    tokens = re.findall(r"\b[A-Za-z][A-Za-z'-]*\b", clean_no_list_prefix)
    for idx, tok in enumerate(tokens):
        if idx == 0:
            continue
        if len(tok) >= 3 and tok[0].isupper() and not tok.isupper():
            if tok in _GENERIC_CAP_WORDS:
                continue
            if tok.lower() not in corpus_lower:
                return False

    # 5. Also catch multi-word Title Case entity at position 0 (e.g. "Apollo Global ...")
    if len(tokens) >= 2 and tokens[0][0].isupper() and tokens[1][0].isupper():
        if tokens[0] not in _GENERIC_CAP_WORDS and tokens[0].lower() not in corpus_lower:
            return False

    return True


def verify_and_prune_grounded(
    claims: list[str],
    sources: list[GroundedSource],
    fast_provider: Optional[BaseProvider] = None,
    run_llm_check: bool = False,
    chunk_timeout_s: float = 30.0,
    console: Optional[Console] = None,
    step_timings: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[str], list[str]]:
    """Verify claims against *sources* via Layer A deterministic + optional Layer B LLM self-check.

    Returns (kept_claims, removed_claims).
    """
    corpus_raw = "\n".join(s.text for s in sources if s.text)
    corpus_lower = corpus_raw.lower()
    extra_markers: list[str] = []
    for s in sources:
        if s.location:
            extra_markers.append(s.location)
        if s.label:
            extra_markers.append(s.label)
    extra_markers.sort(key=len, reverse=True)

    kept: list[str] = []
    removed: list[str] = []

    for item in claims:
        clean = (item or "").strip()
        if not clean:
            continue
        sentences = _split_sentences(clean)
        good_sents: list[str] = []
        for sent in sentences:
            if _is_claim_supported_by_corpus(
                sent, corpus_raw, corpus_lower, extra_markers=extra_markers
            ):
                good_sents.append(sent)
            else:
                removed.append(sent)
        if good_sents:
            kept.append(" ".join(good_sents))

    if not kept or not run_llm_check or fast_provider is None:
        return kept, removed

    # Layer B: fast_model self-check pass
    t0 = time.monotonic()
    excerpt = "\n\n".join(
        f"{s.citation_tag()}\n{(s.text or '')[:1600]}"
        for s in sources[:6]
        if s.text
    )[:4500]
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict fact checker. Compare every candidate claim against ONLY "
                "the provided SOURCE EXCERPTS. Put verbatim or paraphrased claims fully backed by "
                "the source into 'supported', and put any invented, extrapolated, or unsupported "
                "claims into 'unsupported'. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SOURCE EXCERPTS:\n{excerpt}\n\n"
                f"CANDIDATE CLAIMS:\n" + "\n".join(f"- {c}" for c in kept)
            ),
        },
    ]

    raw, timed_out, err = _call_with_timeout(
        lambda: fast_provider.chat_json(messages, schema=_SELF_CHECK_SCHEMA, temperature=0.0),
        timeout_s=chunk_timeout_s,
    )
    elapsed = time.monotonic() - t0
    if step_timings is not None:
        step_timings.append(
            {
                "step": "self_check",
                "model": getattr(fast_provider, "model", getattr(fast_provider, "name", "unknown")),
                "elapsed_s": round(elapsed, 3),
                "status": "timeout" if timed_out else ("error" if err else "ok"),
            }
        )
    _emit_progress(console, f"[Self-check] verified {len(kept)} claim(s) ({elapsed:.2f}s)")

    if not raw:
        return kept, removed

    parsed = _extract_json_dict(raw)
    if not isinstance(parsed, dict) or not (
        isinstance(parsed.get("supported"), list) and isinstance(parsed.get("unsupported"), list)
    ):
        # Canned fake response or malformed JSON: keep Layer-A result safely.
        return kept, removed

    unsupported_norm = {
        _strip_citations(str(u)).strip().lower()
        for u in parsed.get("unsupported", [])
        if str(u).strip()
    }
    supported_list = [str(s).strip() for s in parsed.get("supported", []) if str(s).strip()]

    if unsupported_norm:
        filtered: list[str] = []
        for c in kept:
            c_norm = _strip_citations(c).strip().lower()
            if any(u in c_norm or c_norm in u for u in unsupported_norm):
                removed.append(c)
            else:
                filtered.append(c)
        kept = filtered

    if not kept and supported_list:
        # Re-validate LLM-returned supported strings with Layer A so invented items can't sneak back in.
        for s_item in supported_list:
            if _is_claim_supported_by_corpus(
                s_item, corpus_raw, corpus_lower, extra_markers=extra_markers
            ):
                kept.append(s_item)

    return kept, removed


def _run_map_phase(
    chunks: list[dict[str, Any]],
    task_instruction: str,
    fast_provider: BaseProvider,
    chunk_timeout_s: float,
    console: Optional[Console],
    step_timings: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], bool]:
    """Map over chunks with fast_provider; capture partial notes if a chunk times out."""
    mapped: list[dict[str, str]] = []
    partial = False
    total = len(chunks)
    model_name = getattr(fast_provider, "model", getattr(fast_provider, "name", "fast"))

    for idx, ch in enumerate(chunks, start=1):
        t0 = time.monotonic()
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract ONLY concrete facts from the given excerpt that help answer or "
                    "summarize the task. Never invent information outside this excerpt. "
                    "Return JSON with 'facts' (list of short strings) and 'not_relevant' (bool)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task: {task_instruction}\n"
                    f"Source: {ch['citation']}\n\n"
                    f"Excerpt:\n{ch['text']}"
                ),
            },
        ]
        raw, timed_out, err = _call_with_timeout(
            lambda m=messages: fast_provider.chat_json(m, schema=_MAP_SCHEMA, temperature=0.1),
            timeout_s=chunk_timeout_s,
        )
        elapsed = time.monotonic() - t0
        status = "timeout" if timed_out else ("error" if err else "ok")
        step_timings.append(
            {
                "step": f"map_{idx}/{total}",
                "model": model_name,
                "elapsed_s": round(elapsed, 3),
                "status": status,
            }
        )
        _emit_progress(console, f"[Map {idx}/{total}] {ch['citation']} ({elapsed:.2f}s, {status})")

        if raw:
            parsed = _extract_json_dict(raw)
            if parsed and isinstance(parsed.get("facts"), list):
                facts = [str(f).strip() for f in parsed["facts"] if str(f).strip()]
                if facts:
                    mapped.append({"citation": ch["citation"], "text": " | ".join(facts)})
                continue
            # If the provider returned plain text instead of JSON, keep bounded snippet
            if raw.strip():
                mapped.append({"citation": ch["citation"], "text": raw.strip()[:600]})
                continue

        # Timeout or provider error -> record partial & keep trimmed raw excerpt
        partial = True
        snippet = ch["text"][:400].strip()
        if snippet:
            mapped.append({"citation": ch["citation"], "text": f"[Partial excerpt] {snippet}"})

    return mapped, partial


def _default_citations(sources: list[GroundedSource], parsed_citations: list[str] | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in (parsed_citations or []):
        clean = str(c).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    for src in sources:
        tag = src.citation_tag()
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def analyze_grounded_summary(
    sources: list[GroundedSource],
    title: str,
    main_provider: BaseProvider,
    focus: Optional[str] = None,
    fast_provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    max_chunks: int = 24,
    chunk_size: int = 1800,
    chunk_timeout_s: float = 45.0,
    console: Optional[Console] = None,
    run_llm_self_check: Optional[bool] = None,
) -> GroundedResult:
    """Summarize one or more sources with map-reduce, citations, and self-check grounding."""
    non_empty = [s for s in sources if (s.text or "").strip()]
    if not non_empty:
        return GroundedResult(
            answer="Not found in the source.",
            overview="Not found in the source.",
            grounded=False,
        )

    fast = resolve_fast_provider(main_provider, fast_provider=fast_provider, config=config)
    chunks = chunk_sources(non_empty, chunk_size=chunk_size, max_chunks=max_chunks)
    step_timings: list[dict[str, Any]] = []
    partial = False

    task_desc = f"Summarize {title}" + (f" focusing on: {focus}" if focus else "")
    if len(chunks) > 1:
        mapped, partial = _run_map_phase(
            chunks, task_desc, fast, chunk_timeout_s, console, step_timings
        )
        reduce_context = "\n".join(f"{m['citation']}: {m['text']}" for m in mapped)
    else:
        ch = chunks[0]
        reduce_context = f"{ch['citation']}\n{ch['text']}"

    t0 = time.monotonic()
    reduce_msgs = [
        {
            "role": "system",
            "content": (
                "Produce a grounded structured summary using ONLY facts stated in the provided "
                "source text. Include exact source tags (e.g. [filename]). Never invent "
                "facts, statistics, names, or claims not in the source. If the source contains no "
                "relevant text, return empty fields. Return JSON."
            ),
        },
        {
            "role": "user",
            "content": f"Title: {title}\n"
            + (f"Focus: {focus}\n" if focus else "")
            + f"\nSOURCE MATERIAL:\n{reduce_context[:7000]}",
        },
    ]
    raw_reduce, timed_out, err = _call_with_timeout(
        lambda: main_provider.chat_json(reduce_msgs, schema=_SUMMARY_REDUCE_SCHEMA, temperature=0.1),
        timeout_s=chunk_timeout_s,
    )
    elapsed = time.monotonic() - t0
    main_name = getattr(main_provider, "model", getattr(main_provider, "name", "main"))
    step_timings.append(
        {
            "step": "reduce_summary",
            "model": main_name,
            "elapsed_s": round(elapsed, 3),
            "status": "timeout" if timed_out else ("error" if err else "ok"),
        }
    )
    _emit_progress(console, f"[Reduce] summary synthesis ({elapsed:.2f}s)")

    if timed_out or not raw_reduce:
        partial = True
        fallback_bullets = [f"{ch['citation']} {ch['text'][:220].strip()}" for ch in chunks[:5]]
        cites = _default_citations(non_empty)
        return GroundedResult(
            answer="\n".join(fallback_bullets),
            overview=fallback_bullets[0] if fallback_bullets else "Partial source excerpt.",
            bullets=fallback_bullets,
            takeaways=[],
            citations=cites,
            grounded=bool(fallback_bullets),
            partial=True,
            step_timings=step_timings,
        )

    parsed = _extract_json_dict(raw_reduce)
    if parsed:
        overview = str(parsed.get("overview", "")).strip()
        bullets = [str(b).strip() for b in (parsed.get("bullets") or []) if str(b).strip()]
        takeaways = [str(t).strip() for t in (parsed.get("takeaways") or []) if str(t).strip()]
        parsed_cites = [str(c).strip() for c in (parsed.get("citations") or []) if str(c).strip()]
    else:
        text_lines = [ln.strip("-* \t") for ln in raw_reduce.splitlines() if ln.strip()]
        overview = text_lines[0] if text_lines else raw_reduce.strip()
        bullets = text_lines[1:6]
        takeaways = []
        parsed_cites = []

    do_llm_check = (
        run_llm_self_check
        if run_llm_self_check is not None
        else (not is_fake_provider(fast) or fast is not main_provider)
    )

    kept_overview, rm1 = verify_and_prune_grounded(
        [overview] if overview else [],
        non_empty,
        fast_provider=fast,
        run_llm_check=do_llm_check,
        chunk_timeout_s=chunk_timeout_s,
        console=console,
        step_timings=step_timings,
    )
    kept_bullets, rm2 = verify_and_prune_grounded(
        bullets,
        non_empty,
        fast_provider=fast,
        run_llm_check=False,
        console=console,
    )
    kept_takeaways, rm3 = verify_and_prune_grounded(
        takeaways,
        non_empty,
        fast_provider=fast,
        run_llm_check=False,
        console=console,
    )
    removed = rm1 + rm2 + rm3
    citations = _default_citations(non_empty, parsed_cites)

    if not kept_overview and not kept_bullets and not kept_takeaways:
        return GroundedResult(
            answer="Not found in the source.",
            overview="Not found in the source.",
            citations=citations,
            grounded=False,
            removed_claims=removed,
            partial=partial,
            step_timings=step_timings,
        )

    final_overview = kept_overview[0] if kept_overview else (kept_bullets[0] if kept_bullets else "")
    lines_out = [final_overview]
    if kept_bullets:
        lines_out.extend(f"- {b}" for b in kept_bullets)
    if kept_takeaways:
        lines_out.extend(f"* {t}" for t in kept_takeaways)
    if citations and not any(c in "\n".join(lines_out) for c in citations):
        lines_out.append("Sources: " + ", ".join(citations))

    return GroundedResult(
        answer="\n".join(lines_out).strip(),
        overview=final_overview,
        bullets=kept_bullets,
        takeaways=kept_takeaways,
        citations=citations,
        grounded=True,
        removed_claims=removed,
        partial=partial,
        step_timings=step_timings,
    )


def analyze_grounded_qa(
    question: str,
    sources: list[GroundedSource],
    main_provider: BaseProvider,
    refusal_text: str = "Not found in the source.",
    fast_provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    max_chunks: int = 24,
    chunk_size: int = 1800,
    chunk_timeout_s: float = 45.0,
    console: Optional[Console] = None,
    run_llm_self_check: Optional[bool] = None,
) -> GroundedResult:
    """Answer *question* strictly from *sources* using map-reduce, citations, and self-check."""
    non_empty = [s for s in sources if (s.text or "").strip()]
    if not non_empty:
        return GroundedResult(
            answer=refusal_text,
            grounded=False,
        )

    fast = resolve_fast_provider(main_provider, fast_provider=fast_provider, config=config)
    chunks = chunk_sources(non_empty, chunk_size=chunk_size, max_chunks=max_chunks)
    step_timings: list[dict[str, Any]] = []
    partial = False

    if len(chunks) > 1:
        mapped, partial = _run_map_phase(
            chunks, question, fast, chunk_timeout_s, console, step_timings
        )
        qa_context = "\n".join(f"{m['citation']}: {m['text']}" for m in mapped)
    else:
        ch = chunks[0]
        qa_context = f"{ch['citation']}\n{ch['text']}"

    t0 = time.monotonic()
    qa_msgs = [
        {
            "role": "system",
            "content": (
                "Answer using ONLY facts stated in the provided text. Include exact source tags "
                "(e.g. [filename]). Never guess, extrapolate, or invent details. If the text has "
                'no answer to the question, return an empty string "" in answer. Return JSON.'
            ),
        },
        {
            "role": "user",
            "content": f"{qa_context[:7000]}\n\nQuestion: {question}",
        },
    ]
    raw_ans, timed_out, err = _call_with_timeout(
        lambda: main_provider.chat_json(qa_msgs, schema=_QA_REDUCE_SCHEMA, temperature=0.1),
        timeout_s=chunk_timeout_s,
    )
    elapsed = time.monotonic() - t0
    main_name = getattr(main_provider, "model", getattr(main_provider, "name", "main"))
    step_timings.append(
        {
            "step": "reduce_qa",
            "model": main_name,
            "elapsed_s": round(elapsed, 3),
            "status": "timeout" if timed_out else ("error" if err else "ok"),
        }
    )
    _emit_progress(console, f"[Reduce] grounded answer ({elapsed:.2f}s)")

    if timed_out or not raw_ans:
        fallback_snippets = [f"{ch['citation']} {ch['text'][:220].strip()}" for ch in chunks[:3]]
        cites = _default_citations(non_empty)
        return GroundedResult(
            answer="Partial excerpts (analysis timed out):\n" + "\n".join(fallback_snippets),
            bullets=fallback_snippets,
            citations=cites,
            grounded=bool(fallback_snippets),
            partial=True,
            step_timings=step_timings,
        )

    parsed = _extract_json_dict(raw_ans)
    if parsed:
        if parsed.get("found") is False:
            return GroundedResult(
                answer=refusal_text,
                citations=_default_citations(non_empty, parsed.get("citations")),
                grounded=False,
                partial=partial,
                step_timings=step_timings,
            )
        answer_str = str(parsed.get("answer", "")).strip()
        bullets = [str(b).strip() for b in (parsed.get("bullets") or []) if str(b).strip()]
        parsed_cites = [str(c).strip() for c in (parsed.get("citations") or []) if str(c).strip()]
    else:
        answer_str = raw_ans.strip()
        bullets = []
        parsed_cites = []

    do_llm_check = (
        run_llm_self_check
        if run_llm_self_check is not None
        else (not is_fake_provider(fast) or fast is not main_provider)
    )

    candidate_claims = [answer_str] + bullets if answer_str else list(bullets)
    kept_claims, removed = verify_and_prune_grounded(
        candidate_claims,
        non_empty,
        fast_provider=fast,
        run_llm_check=do_llm_check,
        chunk_timeout_s=chunk_timeout_s,
        console=console,
        step_timings=step_timings,
    )
    citations = _default_citations(non_empty, parsed_cites)

    if not kept_claims:
        return GroundedResult(
            answer=refusal_text,
            citations=citations,
            grounded=False,
            removed_claims=removed,
            partial=partial,
            step_timings=step_timings,
        )

    final_answer = kept_claims[0]
    kept_bullets = kept_claims[1:]
    if kept_bullets:
        final_answer = final_answer + "\n" + "\n".join(f"- {b}" for b in kept_bullets)
    if citations and not any(c in final_answer for c in citations):
        final_answer = final_answer + f"\nSources: {', '.join(citations)}"

    return GroundedResult(
        answer=final_answer,
        bullets=kept_bullets,
        citations=citations,
        grounded=True,
        removed_claims=removed,
        partial=partial,
        step_timings=step_timings,
    )
