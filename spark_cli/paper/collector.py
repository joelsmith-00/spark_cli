"""Guided section-by-section paper content collector, parser, draft helper, and persistence."""

from __future__ import annotations

import builtins
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Optional
import uuid

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.paper.analyzer import analyze_paper_reference, render_format_summary
from spark_cli.paper.models import (
    CollectedSectionEntry,
    DetectedPaperSection,
    PaperProject,
    PaperReferenceSpec,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.paths import (
    OutsideAllowedRootsError,
    add_allowed_root,
    check_path,
    is_interactive_allowlist_prompt_active,
    prompt_for_validated_file_async,
    validate_existing_file_input,
)
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, RED, YELLOW, create_console

_ORIG_BUILTIN_INPUT = builtins.input

_ROMAN_HEADING_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+)?(?:section\s+)?([IVXLC]+)\s*[.)\-:]\s+(.+?)\s*$",
    re.I,
)
_NUMERIC_HEADING_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+)?(\d+(?:\.\d+)*)\s*[.)\-:]?\s+(.+?)\s*$"
)
_MD_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FIG_MARKER_RE = re.compile(r"^\[(?:FIGURE|FIG\.?)\s*(\d+)\s*:\s*(.*?)\]\s*$", re.I)
_TBL_MARKER_RE = re.compile(r"^\[(?:TABLE|TBL\.?)\s*(\d+|[IVXLC]+)\s*:\s*(.*?)\]\s*$", re.I)
_FIG_CAPTION_LINE_RE = re.compile(r"^(?:fig\.?|figure)\s*(\d+)[.:]?\s*(.*)$", re.I)
_TBL_CAPTION_LINE_RE = re.compile(r"^table\s*(\d+|[IVXLC]+)[.:]?\s*(.*)$", re.I)


def get_papers_dir() -> Path:
    """Return local-only ~/.spark/papers directory for saved paper sessions."""
    ensure_spark_home()
    p = get_spark_home() / "papers"
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_paper_id() -> str:
    """Generate a compact unique paper project identifier."""
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def get_paper_content_path(paper_id: str) -> Path:
    """Return path to ~/.spark/papers/<paper_id>/content.json."""
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", paper_id.strip())
    return get_papers_dir() / safe_id / "content.json"


def save_paper_project(project: PaperProject) -> Path:
    """Persist PaperProject atomically to ~/.spark/papers/<id>/content.json."""
    project.updated_at = datetime.now().isoformat(timespec="seconds")
    out_path = get_paper_content_path(project.paper_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(project.model_dump(), indent=2), encoding="utf-8")
    return out_path


def load_paper_project(paper_id: str) -> PaperProject:
    """Load an existing PaperProject by ID from ~/.spark/papers/<id>/content.json."""
    path = get_paper_content_path(paper_id)
    if not path.is_file():
        raise FileNotFoundError(f"Saved paper session '{paper_id}' not found at {path}.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return PaperProject.model_validate(data)


def list_paper_projects() -> list[PaperProject]:
    """List saved paper projects newest-first."""
    base = get_papers_dir()
    out: list[PaperProject] = []
    for p in sorted(base.glob("*/content.json"), reverse=True):
        try:
            out.append(PaperProject.model_validate(json.loads(p.read_text(encoding="utf-8"))))
        except Exception:
            continue
    return out


def _strip_markdown_prefix(heading: str) -> str:
    return re.sub(r"^#{1,6}\s+", "", (heading or "").strip()).strip()


def _normalize_heading_key(text: str) -> str:
    s = _strip_markdown_prefix(text).lower()
    s = re.sub(r"^(?:section\s+)?(?:[ivxlc]+|\d+(?:\.\d+)*)\s*[.)\-:]\s*", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _filter_reference_sentences(
    text: str,
    reference_sentences: list[str],
    reference_sentence_hashes: Optional[list[str]] = None,
) -> str:
    """Remove any sentence that duplicates a sentence from the reference paper."""
    if not text.strip() or (not reference_sentences and not reference_sentence_hashes):
        return text
    ref_norm = {
        re.sub(r"\s+", " ", s.strip().lower())
        for s in reference_sentences
        if len(s.strip()) >= 18
    }
    hash_set = set(reference_sentence_hashes or [])

    out_lines: list[str] = []
    for line in text.splitlines():
        parts = re.split(r"(?<=[.!?])\s+", line)
        kept_parts: list[str] = []
        for part in parts:
            norm_p = re.sub(r"\s+", " ", part.strip().lower())
            if norm_p:
                if norm_p in ref_norm:
                    continue
                if hash_set and len(norm_p) >= 18:
                    h = hashlib.sha256(norm_p.encode("utf-8")).hexdigest()
                    if h in hash_set:
                        continue
            kept_parts.append(part)
        joined = " ".join(kept_parts).strip()
        if joined or not line.strip():
            out_lines.append(joined)
    return "\n".join(out_lines).strip()


def _sanitize_draft_no_inventions(draft_text: str, notes: str) -> str:
    """Ensure local-model draft contains zero citations or numbers absent from user notes."""
    text = (draft_text or "").strip()
    if not text:
        return text

    notes_nums = set(re.findall(r"\d+(?:\.\d+)?", notes or ""))
    notes_lower = (notes or "").lower()

    # Strip bracketed citations like [1], [2, 3], [4-6] unless exact citation appeared in notes
    def _rep_cite(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok if tok.lower() in notes_lower else ""

    text = re.sub(r"\[\s*\d+(?:\s*[-,;]\s*\d+)*\s*\]", _rep_cite, text)
    # Strip author-year citations like (Smith, 2024) or (Doe et al., 2023) unless in notes
    text = re.sub(
        r"\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s*(?:19|20)\d{2}\)",
        lambda m: m.group(0) if m.group(0).lower() in notes_lower else "",
        text,
    )

    # Replace any numeric token not grounded in user notes with [Add metric]
    def _rep_num(m: re.Match[str]) -> str:
        raw_num = m.group(1)
        return m.group(0) if raw_num in notes_nums else "[Add value]"

    text = re.sub(r"\b(\d+(?:\.\d+)?)(%?)\b", _rep_num, text)
    text = re.sub(r"\[Add value\]\s*%+", "[Add value]", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text.strip()


async def _read_user_file_text_async(
    raw_path: str,
    *,
    console: Console,
    input_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """Validate and read .txt, .md, or .docx via Stage 6 allowlist (offering parent folder if outside)."""
    cleaned = raw_path.strip().lstrip("@").strip("\"'")
    candidate, val_err = validate_existing_file_input(
        cleaned, allow_extensions=(".txt", ".md", ".docx")
    )
    if val_err is not None or candidate is None:
        raise FileNotFoundError(val_err or f"That path does not exist: {cleaned}. Type the full path of the file.")

    while True:
        try:
            safe = check_path(candidate, mode="read")
            break
        except OutsideAllowedRootsError as err:
            if is_interactive_allowlist_prompt_active():
                raise
            if err.target_path != err.suggested_folder:
                console.print(f"[{DIM_GRAY}]Parent folder to allow: {err.suggested_folder}[/]")
            ans = (
                (
                    await _prompt_line_async(
                        f"{err.suggested_folder} is not allowed yet. Add it now? [y/n] ",
                        input_fn=input_fn,
                    )
                )
                .strip()
                .lower()
            )
            if ans not in ("y", "yes"):
                raise
            add_allowed_root(str(err.suggested_folder))
            console.print(f"[{GREEN}]✔ Added allowed root:[/] {err.suggested_folder}")

    if not safe.is_file():
        raise FileNotFoundError(f"Content file not found: '{safe}'")

    ext = safe.suffix.lower()
    if ext == ".docx":
        from docx import Document

        doc = Document(str(safe))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return safe.read_text(encoding="utf-8")


def _extract_input_file_candidate(raw: str) -> Optional[str]:
    txt = raw.strip()
    if not txt or "\n" in txt:
        return None
    if txt.startswith("@") and len(txt) > 1:
        return txt[1:].strip().strip("\"'")
    if (
        (txt.startswith("/") or txt.startswith("~/") or txt.startswith("./"))
        and len(txt.split()) == 1
        and Path(txt).suffix.lower() in (".txt", ".md", ".docx")
    ):
        return txt
    return None


def _build_default_entries(spec: PaperReferenceSpec) -> list[CollectedSectionEntry]:
    entries: list[CollectedSectionEntry] = []
    for sec in spec.sections:
        entries.append(
            CollectedSectionEntry(
                key=sec.key,
                label=sec.prompt_label,
                kind=sec.kind,
                status="placeholder",
                content=f"[Placeholder: Add {sec.prompt_label} here]",
                after_section_key=sec.after_section_key,
                fig_or_tbl_num=sec.fig_or_tbl_num,
                column_group=sec.column_group,
                width_pt=sec.width_pt,
                height_pt=sec.height_pt,
            )
        )
    return entries


def parse_full_paper_paste(
    raw_text: str,
    spec: PaperReferenceSpec,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Parse an entire pasted paper by headings into ``spec.sections`` and extra Roman headings.

    Returns:
        ``(matched_by_key, unmatched_roman_headings)`` where each unmatched item has
        ``{"heading": str, "roman": str, "content": str}``.
    """
    lines = (raw_text or "").splitlines()
    blocks: list[tuple[str, str, bool]] = []  # (heading_text, body_text, is_roman)
    cur_head: Optional[str] = None
    cur_roman = False
    cur_buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_head, cur_roman, cur_buf
        if cur_head is not None:
            blocks.append((cur_head, "\n".join(cur_buf).strip(), cur_roman))
        elif cur_buf and "\n".join(cur_buf).strip():
            blocks.append(("Title", "\n".join(cur_buf).strip(), False))
        cur_buf = []

    for ln in lines:
        s = ln.strip()
        m_fig = _FIG_MARKER_RE.match(s) or _FIG_CAPTION_LINE_RE.match(s)
        if m_fig and (s.startswith("[") or len(s) <= 140):
            _flush()
            fnum = m_fig.group(1)
            fcap = m_fig.group(2).strip()
            blocks.append((f"Figure {fnum} Caption", fcap or f"Fig. {fnum}.", False))
            cur_head = None
            cur_roman = False
            continue

        m_tbl = _TBL_MARKER_RE.match(s) or _TBL_CAPTION_LINE_RE.match(s)
        if m_tbl and (s.startswith("[") or len(s) <= 140):
            _flush()
            tnum = m_tbl.group(1)
            tcap = m_tbl.group(2).strip()
            blocks.append((f"Table {tnum} Caption & Rows", tcap or f"Table {tnum}.", False))
            cur_head = None
            cur_roman = False
            continue

        m_rom = _ROMAN_HEADING_LINE_RE.match(s)
        if m_rom:
            _flush()
            cur_head = _strip_markdown_prefix(s)
            cur_roman = True
            continue

        m_md = _MD_HEADING_LINE_RE.match(s)
        if m_md:
            _flush()
            cur_head = m_md.group(2).strip()
            cur_roman = bool(_ROMAN_HEADING_LINE_RE.match(cur_head))
            continue

        # Plain labeled top-level blocks ("Abstract:", "Keywords:", "Authors:", "References:")
        m_lbl = re.match(
            r"^(Title|Authors?(?:\s*&\s*Affiliations?)?|Affiliations?|Abstract|Keywords?|Index\s+Terms|References?|Acknowledgements?)\s*[:—\-]\s*(.*)$",
            s,
            re.I,
        )
        if m_lbl:
            _flush()
            cur_head = m_lbl.group(1).strip()
            cur_roman = False
            if m_lbl.group(2).strip():
                cur_buf.append(m_lbl.group(2).strip())
            continue

        if cur_head is None and _NUMERIC_HEADING_LINE_RE.match(s) and len(s) <= 90:
            _flush()
            cur_head = s
            cur_roman = False
            continue

        if re.match(r"^(?:abstract|keywords?|index\s+terms|references|acknowledgements)$", s, re.I):
            _flush()
            cur_head = s
            cur_roman = False
            continue

        cur_buf.append(ln)

    _flush()

    matched: dict[str, str] = {}
    unmatched_roman: list[dict[str, str]] = []

    sec_by_norm: dict[str, DetectedPaperSection] = {}
    for sec in spec.sections:
        sec_by_norm[_normalize_heading_key(sec.prompt_label)] = sec
        sec_by_norm[sec.key.lower()] = sec

    for head, body, is_roman in blocks:
        norm = _normalize_heading_key(head)
        target_sec: Optional[DetectedPaperSection] = None

        # Exact or normalized heading match
        if norm in sec_by_norm:
            target_sec = sec_by_norm[norm]
        elif norm in ("index terms", "keyword", "keywords"):
            target_sec = next((s for s in spec.sections if s.kind == "keywords"), None)
        elif norm in ("author", "authors", "authors affiliations", "affiliations"):
            target_sec = next((s for s in spec.sections if s.kind == "authors"), None)
        elif norm in ("reference", "references", "bibliography"):
            target_sec = next((s for s in spec.sections if s.kind == "references"), None)
        elif head.lower().startswith("figure "):
            m_fn = re.search(r"(\d+)", head)
            if m_fn:
                target_sec = next(
                    (s for s in spec.sections if s.kind == "figure_caption" and str(s.fig_or_tbl_num) == m_fn.group(1)),
                    None,
                )
        elif head.lower().startswith("table "):
            m_tn = re.search(r"(\d+)", head)
            if m_tn:
                target_sec = next(
                    (s for s in spec.sections if s.kind == "table_caption" and str(s.fig_or_tbl_num) == m_tn.group(1)),
                    None,
                )
        else:
            # Word-overlap fuzzy match for slight heading wording differences (e.g. "Intro" vs "Introduction")
            head_words = {w for w in norm.split() if len(w) >= 3}
            best_score = 0.0
            best_sec: Optional[DetectedPaperSection] = None
            for sec in spec.sections:
                if sec.kind not in ("heading", "references", "abstract"):
                    continue
                sec_words = {w for w in _normalize_heading_key(sec.prompt_label).split() if len(w) >= 3}
                if not head_words or not sec_words:
                    continue
                overlap = len(head_words & sec_words) / max(len(head_words), len(sec_words))
                if overlap > best_score:
                    best_score = overlap
                    best_sec = sec
            if best_score >= 0.5:
                target_sec = best_sec

        filtered_body = _filter_reference_sentences(
            body,
            spec.reference_sentences,
            spec.reference_sentence_hashes,
        )
        if target_sec is not None:
            if target_sec.key in matched and filtered_body:
                matched[target_sec.key] = (matched[target_sec.key] + "\n\n" + filtered_body).strip()
            elif filtered_body:
                matched[target_sec.key] = filtered_body
        elif is_roman:
            unmatched_roman.append({"heading": head, "content": filtered_body})

    return matched, unmatched_roman


async def draft_section_from_notes(
    section: DetectedPaperSection,
    notes: str,
    *,
    title_context: str,
    provider: BaseProvider,
    reference_sentences: list[str],
) -> str:
    """Ask the local model to turn brief user notes into clean section prose without inventing facts."""
    prompt = (
        f"Paper Title: {title_context or 'Untitled Paper'}\n"
        f"Target Section: {section.prompt_label}\n"
        f"User Notes:\n{notes.strip()}\n\n"
        "Instructions:\n"
        "1. Write concise academic prose ONLY from the User Notes above.\n"
        "2. Do NOT invent any numbers, statistics, percentages, years, datasets, authors, or citations.\n"
        "3. If numeric results or citations are not in User Notes, leave '[Add value]' rather than guessing.\n"
        "4. Return plain body text only (no heading prefix, no salutation)."
    )
    raw = provider.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a careful academic writing assistant running locally. "
                    "Never fabricate facts, numbers, datasets, or citations."
                ),
            },
            {"role": "user", "content": prompt},
        ]
    )
    cleaned = _filter_reference_sentences(str(raw or "").strip(), reference_sentences)
    return _sanitize_draft_no_inventions(cleaned, notes)


def estimate_page_count(project: PaperProject) -> int:
    """Estimate resulting page count from word count, columns, and figure/table frame heights."""
    total_words = sum(
        len((e.content or "").split())
        for e in (project.entries + project.extra_sections)
        if e.status != "skipped"
    )
    fig_height_pts = sum(
        (e.height_pt or 90.0)
        for e in project.entries
        if e.kind in ("figure_caption", "table_caption")
    )
    words_per_page = 780 if project.spec.is_two_column_paper else 450
    fig_pages = fig_height_pts / 700.0
    return max(1, int(round((total_words / words_per_page) + fig_pages + 0.35)))


def assert_no_reference_leakage(project: PaperProject) -> list[str]:
    """Return any leaked reference sentence detected across collected entries."""
    ref_norm = {
        re.sub(r"\s+", " ", s.strip().lower()): s.strip()
        for s in project.spec.reference_sentences
        if len(s.strip()) >= 18
    }
    hash_set = set(project.spec.reference_sentence_hashes or [])
    leaks: list[str] = []
    if not ref_norm and not hash_set:
        return leaks
    for entry in project.entries + project.extra_sections:
        low_entry = re.sub(r"\s+", " ", (entry.content or "").strip().lower())
        for norm_s, orig_s in ref_norm.items():
            if norm_s in low_entry:
                leaks.append(orig_s)
        if hash_set:
            for part in re.split(r"(?<=[.!?])\s+", entry.content or ""):
                norm_p = re.sub(r"\s+", " ", part.strip().lower())
                if len(norm_p) >= 18 and hashlib.sha256(norm_p.encode("utf-8")).hexdigest() in hash_set:
                    leaks.append(part.strip())
    return leaks


async def _prompt_line_async(
    prompt_text: str,
    *,
    input_fn: Optional[Callable[[str], str]] = None,
    multiline_hint: bool = False,
) -> str:
    """Await a line from *input_fn*, patched builtins.input, or prompt_toolkit async session."""
    if input_fn is not None:
        return input_fn(prompt_text)
    if builtins.input is not _ORIG_BUILTIN_INPUT:
        return builtins.input(prompt_text)
    if sys.stdin.isatty():
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.completion import Completer, ThreadedCompleter
            from prompt_toolkit.history import FileHistory
            from spark_cli.ui.session import AtFileCompleter

            class _AtOnlyAdapter(Completer):
                def __init__(self) -> None:
                    self._at = AtFileCompleter()

                def get_completions(self, document: Any, complete_event: Any) -> Any:
                    return self._at.get_completions(document, complete_event)

            hist = get_papers_dir() / "prompt_history.txt"
            ps: PromptSession[str] = PromptSession(
                history=FileHistory(str(hist)),
                completer=ThreadedCompleter(_AtOnlyAdapter()),
                complete_while_typing=True,
                multiline=False,
            )
            return await ps.prompt_async(prompt_text)
        except KeyboardInterrupt:
            raise
        except Exception:
            return builtins.input(prompt_text)
    return builtins.input(prompt_text)


def render_approval_plan(project: PaperProject, console: Console) -> None:
    """Display the full section-by-section paper plan, placeholders, figure frames, and page estimate."""
    project.estimated_pages = estimate_page_count(project)
    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Guided Paper Plan (Session {project.paper_id})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("#", justify="right", width=4)
    tbl.add_column("Section", style=f"bold {CYAN}", width=24)
    tbl.add_column("Status", width=15)
    tbl.add_column("Content / Frame Preview", overflow="fold")

    all_items = project.entries + project.extra_sections
    for i, entry in enumerate(all_items, 1):
        if entry.status == "draft":
            badge = f"[{YELLOW}]DRAFT - review[/]"
        elif entry.status == "placeholder":
            badge = f"[{YELLOW}]PLACEHOLDER[/]"
        elif entry.status == "skipped":
            badge = f"[{DIM_GRAY}]skipped[/]"
        else:
            badge = f"[{GREEN}]filled[/]"

        preview = (entry.content or "").replace("\n", " ").strip()
        if len(preview) > 95:
            preview = preview[:92] + "..."
        if entry.kind == "figure_caption":
            preview = f"[Empty frame: Insert Figure {entry.fig_or_tbl_num} here] | Caption: {preview}"
        elif entry.kind == "table_caption":
            preview = f"[Empty table slot {entry.fig_or_tbl_num}] | Caption: {preview}"
        tbl.add_row(str(i), entry.label, badge, preview)

    console.print(tbl)
    console.print(
        Panel(
            f"Reference: {Path(project.reference_path).name} ({project.spec.source_kind.upper()}, "
            f"{project.spec.columns} column(s))\n"
            f"Estimated output length: ~{project.estimated_pages} page(s)\n"
            f"Figures: {len(project.spec.figure_positions)} empty frame(s) (never copied from reference)\n"
            f"Drafts marked 'DRAFT - review': {sum(1 for e in all_items if e.status == 'draft')} · "
            f"Placeholders: {sum(1 for e in all_items if e.status == 'placeholder')}",
            title=f"[bold {CYAN}]Plan Summary[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


async def collect_paper_content(
    ref_path: Optional[str | Path] = None,
    *,
    resume_id: Optional[str] = None,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    yes: bool = False,
) -> PaperProject:
    """Run Steps 1-4 of Stage 16: analyze reference, collect sections interactively, approve & persist."""
    out = console or create_console()

    if resume_id:
        project = load_paper_project(resume_id)
        out.print(
            f"[{CYAN}]Resuming paper session {project.paper_id}[/] "
            f"(progress {min(project.current_index + 1, max(1, len(project.entries)))}/{len(project.entries)})"
        )
        render_format_summary(project.spec, console=out)
    else:
        async def _ask_async(prompt_str: str) -> str:
            return await _prompt_line_async(prompt_str, input_fn=input_fn)

        if not ref_path or not str(ref_path).strip():
            picked_ref, _ = await prompt_for_validated_file_async(
                "Reference paper path (PDF or Word file), e.g. ~/Downloads/paper.pdf  (or type 'browse' to pick from the Spark folder): ",
                extensions=(".pdf", ".docx", ".dotx"),
                preferred_subfolders=("papers", "pdf"),
                async_prompt_fn=_ask_async,
                print_fn=lambda msg: out.print(f"[{YELLOW}]{msg}[/]"),
                max_tries=3,
            )
            clean_ref = str(picked_ref)
        else:
            clean_ref = str(ref_path).strip().lstrip("@").strip("\"'")
            from spark_cli.workspace.resolver import resolve_spark_file

            ws_ref = resolve_spark_file(
                clean_ref,
                preferred_subfolders=("papers", "pdf"),
                extensions=(".pdf", ".docx", ".dotx"),
                console=out,
                input_fn=input_fn,
            )
            if ws_ref.path is not None:
                clean_ref = str(ws_ref.path)
            validated_ref, val_err = validate_existing_file_input(
                clean_ref, allow_extensions=(".pdf", ".docx", ".dotx")
            )
            if val_err is not None or validated_ref is None:
                raise FileNotFoundError(val_err or f"That path does not exist: {clean_ref}. Type the full path of the file.")
            clean_ref = str(validated_ref)

        # Allow standalone prompt-based allowlist recovery only AFTER existence validation succeeds
        while True:
            try:
                spec = analyze_paper_reference(clean_ref)
                break
            except OutsideAllowedRootsError as err:
                if is_interactive_allowlist_prompt_active():
                    raise
                if err.target_path != err.suggested_folder:
                    out.print(f"[{DIM_GRAY}]Parent folder to allow: {err.suggested_folder}[/]")
                ans = (
                    (
                        await _prompt_line_async(
                            f"{err.suggested_folder} is not allowed yet. Add it now? [y/n] ",
                            input_fn=input_fn,
                        )
                    )
                    .strip()
                    .lower()
                )
                if ans not in ("y", "yes"):
                    raise
                add_allowed_root(str(err.suggested_folder))
                out.print(f"[{GREEN}]✔ Added allowed root:[/] {err.suggested_folder}")

        render_format_summary(spec, console=out)
        now_iso = datetime.now().isoformat(timespec="seconds")
        project = PaperProject(
            paper_id=new_paper_id(),
            created_at=now_iso,
            updated_at=now_iso,
            reference_path=spec.source_path,
            reference_kind=spec.source_kind,
            spec=spec,
            entries=_build_default_entries(spec),
            current_index=0,
            status="in_progress",
        )
        save_paper_project(project)

    out.print(
        f"[{DIM_GRAY}]Options per section: paste text | @file (.txt/.md/.docx) | "
        "'skip' (placeholder) | 'draft <notes>' | 'all' (paste/file full paper) | Ctrl+C to save & exit[/]"
    )

    total = len(project.entries)
    try:
        while project.current_index < total:
            idx = project.current_index
            sec = project.spec.sections[idx]
            entry = project.entries[idx]
            prompt_hdr = f"\n[{idx + 1}/{total}] {sec.prompt_label}"
            if sec.style_hint:
                prompt_hdr += f" ({sec.style_hint})"
            out.print(f"[bold {CYAN}]{prompt_hdr}[/]")
            raw_ans = await _prompt_line_async(f"  Content for '{sec.prompt_label}': ", input_fn=input_fn)
            ans_s = raw_ans.strip()
            ans_low = ans_s.lower()

            if ans_low == "skip" or ans_s == "":
                entry.status = "placeholder"
                entry.content = f"[Placeholder: Add {sec.prompt_label} here]"
                project.current_index += 1
                save_paper_project(project)
                continue

            if ans_low == "all" or ans_low.startswith("all "):
                rest = ans_s[3:].strip()
                if rest:
                    cand = _extract_input_file_candidate(rest)
                    full_text = (
                        await _read_user_file_text_async(cand, console=out, input_fn=input_fn)
                        if cand
                        else rest
                    )
                else:
                    pasted_lines: list[str] = []
                    out.print(
                        f"[{DIM_GRAY}]Paste your full paper below (or enter @path/to/file), "
                        "then enter a line with 'END' (or blank line twice):[/]"
                    )
                    first_line = await _prompt_line_async("  > ", input_fn=input_fn)
                    cand_first = _extract_input_file_candidate(first_line)
                    if cand_first:
                        full_text = await _read_user_file_text_async(
                            cand_first, console=out, input_fn=input_fn
                        )
                    else:
                        pasted_lines.append(first_line)
                        while True:
                            try:
                                nxt = await _prompt_line_async("  > ", input_fn=input_fn)
                            except EOFError:
                                break
                            if nxt.strip().upper() == "END":
                                break
                            if nxt == "" and pasted_lines and pasted_lines[-1] == "":
                                break
                            pasted_lines.append(nxt)
                        full_text = "\n".join(pasted_lines).strip()

                matched_map, unmatched_romans = parse_full_paper_paste(full_text, project.spec)
                for e_item in project.entries:
                    if e_item.key in matched_map and matched_map[e_item.key].strip():
                        e_item.content = matched_map[e_item.key].strip()
                        e_item.status = "filled"

                # Handle Roman headings not found in the reference: add / merge / ignore
                for extra in unmatched_romans:
                    ex_head = extra["heading"]
                    ex_body = extra["content"]
                    choice = (
                        (
                            await _prompt_line_async(
                                f"Roman heading '{ex_head}' is not in the reference. "
                                "[a]dd section / [m]erge / [i]gnore? ",
                                input_fn=input_fn,
                            )
                        )
                        .strip()
                        .lower()
                    )
                    if choice.startswith("a"):
                        project.extra_sections.append(
                            CollectedSectionEntry(
                                key=f"extra_{len(project.extra_sections) + 1}",
                                label=ex_head,
                                kind="heading",
                                status="filled" if ex_body else "placeholder",
                                content=ex_body or f"[Placeholder: Add {ex_head} here]",
                            )
                        )
                    elif choice.startswith("m"):
                        heading_choices = [
                            e_i for e_i in project.entries if e_i.kind == "heading"
                        ] or project.entries
                        choice_str = ", ".join(
                            f"{n}:{e_i.label}" for n, e_i in enumerate(heading_choices, 1)
                        )
                        target_raw = (
                            await _prompt_line_async(
                                f"  Merge '{ex_head}' into which section ({choice_str})? ",
                                input_fn=input_fn,
                            )
                        ).strip()
                        target_entry: Optional[CollectedSectionEntry] = None
                        if target_raw.isdigit() and 1 <= int(target_raw) <= len(heading_choices):
                            target_entry = heading_choices[int(target_raw) - 1]
                        else:
                            t_norm = _normalize_heading_key(target_raw)
                            target_entry = next(
                                (
                                    e_i
                                    for e_i in heading_choices
                                    if _normalize_heading_key(e_i.label) == t_norm
                                    or target_raw.lower() in e_i.label.lower()
                                ),
                                heading_choices[0],
                            )
                        addition = f"{ex_head}\n{ex_body}".strip()
                        if target_entry.status == "placeholder":
                            target_entry.content = addition
                        else:
                            target_entry.content = (target_entry.content + "\n\n" + addition).strip()
                        target_entry.status = "filled"

                project.current_index = total
                save_paper_project(project)
                break

            if ans_low == "draft" or ans_low.startswith("draft "):
                notes = ans_s[5:].strip()
                if not notes:
                    notes = (
                        await _prompt_line_async(
                            "  Short notes to draft from (no invented facts): ",
                            input_fn=input_fn,
                        )
                    ).strip()
                if not notes:
                    entry.status = "placeholder"
                    entry.content = f"[Placeholder: Add {sec.prompt_label} here]"
                elif provider is None:
                    entry.status = "draft"
                    entry.source_notes = notes
                    entry.content = _filter_reference_sentences(
                        notes,
                        project.spec.reference_sentences,
                        project.spec.reference_sentence_hashes,
                    )
                else:
                    title_ctx = project.entries[0].content if project.entries else ""
                    drafted = await draft_section_from_notes(
                        sec,
                        notes,
                        title_context=title_ctx,
                        provider=provider,
                        reference_sentences=project.spec.reference_sentences,
                    )
                    entry.status = "draft"
                    entry.source_notes = notes
                    entry.content = _filter_reference_sentences(
                        drafted,
                        project.spec.reference_sentences,
                        project.spec.reference_sentence_hashes,
                    ) or f"[Placeholder: Add {sec.prompt_label} here]"
                project.current_index += 1
                save_paper_project(project)
                continue

            file_cand = _extract_input_file_candidate(ans_s)
            if file_cand:
                loaded_txt = await _read_user_file_text_async(
                    file_cand, console=out, input_fn=input_fn
                )
                clean_txt = _filter_reference_sentences(
                    loaded_txt,
                    project.spec.reference_sentences,
                    project.spec.reference_sentence_hashes,
                )
                entry.content = clean_txt or f"[Placeholder: Add {sec.prompt_label} here]"
                entry.status = "filled" if clean_txt else "placeholder"
                project.current_index += 1
                save_paper_project(project)
                continue

            clean_pasted = _filter_reference_sentences(
                ans_s,
                project.spec.reference_sentences,
                project.spec.reference_sentence_hashes,
            )
            entry.content = clean_pasted or f"[Placeholder: Add {sec.prompt_label} here]"
            entry.status = "filled" if clean_pasted else "placeholder"
            project.current_index += 1
            save_paper_project(project)
    except KeyboardInterrupt:
        save_paper_project(project)
        out.print(
            f"\n[{YELLOW}]Progress saved ({project.current_index}/{total}). "
            f"Resume later with:[/] [cyan]spark paper --resume {project.paper_id}[/]"
        )
        return project

    leaks = assert_no_reference_leakage(project)
    if leaks:
        # Defensive cleanup if any reference sentence somehow remained
        for e_item in project.entries + project.extra_sections:
            e_item.content = _filter_reference_sentences(e_item.content, project.spec.reference_sentences)

    render_approval_plan(project, out)
    if not yes:
        ans_ok = (
            (
                await _prompt_line_async(
                    "Approve this guided paper plan? [y/n] ", input_fn=input_fn
                )
            )
            .strip()
            .lower()
        )
        if ans_ok not in ("y", "yes"):
            save_paper_project(project)
            out.print(
                f"[{YELLOW}]Plan saved (not yet approved). Resume with:[/] "
                f"[cyan]spark paper --resume {project.paper_id}[/]"
            )
            return project

    project.status = "approved"
    saved_path = save_paper_project(project)
    out.print(
        f"[{GREEN}]✔ Paper plan approved and saved:[/] {saved_path}\n"
        f"[{DIM_GRAY}]Session ID: {project.paper_id}[/]"
    )
    return project
