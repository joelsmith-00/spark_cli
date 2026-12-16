"""AI-assisted local Office recipes: summarize-document, make-slides, excel-from-text, fix-document."""

from __future__ import annotations

import asyncio
import builtins
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, load_config
from spark_cli.docs.documents import approve_text_document
from spark_cli.docs.local_builder import build_local_docx_from_structured_doc, save_output_mirror
from spark_cli.index.extract import extract_file_text, is_excluded_path
from spark_cli.index.query import SearchFilters, search
from spark_cli.index.store import IndexStore
from spark_cli.office.common import resolve_office_input, resolve_office_output
from spark_cli.office.excel import from_rows
from spark_cli.office.pptx import build_deck
from spark_cli.office.word import read_docx, replace_docx_text
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.grounded import (
    GroundedSource,
    analyze_grounded_summary,
    is_fake_provider,
    resolve_fast_provider,
    verify_and_prune_grounded,
)
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

_ORIG_INPUT = builtins.input
_MAX_SLIDES = 12


def _looks_like_path(target: str) -> bool:
    t = (target or "").strip()
    return (
        t.startswith(("/", "~/", "./", "../"))
        or os.sep in t
        or Path(t).expanduser().exists()
    )


def _prompt_confirm_line(
    prompt: str,
    *,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Optional[str]:
    reader = input_fn
    if reader is None:
        if builtins.input is not _ORIG_INPUT:
            reader = builtins.input
        elif os.environ.get("SPARK_NON_INTERACTIVE") == "1":
            return None
        elif sys.stdin is not None and sys.stdin.isatty():
            reader = builtins.input
        else:
            return None
    try:
        return reader(prompt)
    except (EOFError, KeyboardInterrupt):
        return None


def resolve_file_or_name(
    target: str,
    *,
    ext_hint: Optional[str] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    confirm_resolved: bool = True,
) -> Path:
    """Resolve an explicit allowlisted file path OR resolve a filename/description via the local index.

    When resolved through the index (user gave only a name like 'my resume'), ALWAYS prints
    the full resolved absolute path and asks confirmation before acting.
    """
    out = console or create_console()
    cleaned = (target or "").strip().strip("'\"")
    if not cleaned:
        raise ValueError("No file path or file name provided.")

    if _looks_like_path(cleaned):
        return resolve_office_input(cleaned, action="office_recipe_resolve")

    # Check Spark workspace before falling back to Stage 8I index
    query = re.sub(r"^(?:the|my|a|an)\s+", "", cleaned, flags=re.I).strip() or cleaned
    from spark_cli.workspace.resolver import find_workspace_candidates

    exts = (ext_hint,) if ext_hint else ()
    ws_hits = find_workspace_candidates(query, extensions=exts, limit=5)
    if ws_hits:
        resolved_ws = check_path(ws_hits[0], mode="read")
        out.print(f"[{CYAN}]Resolved '{cleaned}' from Spark workspace ->[/] {resolved_ws}", highlight=False)
        if confirm_resolved:
            ans = _prompt_confirm_line(f"Use resolved file '{resolved_ws}'? [y/n]: ", input_fn=input_fn)
            if not ans or ans.strip().lower() not in ("y", "yes"):
                raise ValueError(f"Cancelled acting on resolved file '{resolved_ws}'.")
        return resolved_ws

    with IndexStore() as store:
        hits = search(query, SearchFilters(ext=ext_hint, limit=5), store=store, rerank=False)

    if not hits:
        raise FileNotFoundError(
            f"Could not find '{cleaned}' in the local index. "
            "Provide a full path or run `spark index build`."
        )

    resolved = check_path(hits[0]["path"], mode="read")
    if not resolved.exists():
        raise FileNotFoundError(f"Indexed file no longer exists on disk: '{resolved}'")

    out.print(f"[{CYAN}]Resolved '{cleaned}' ->[/] {resolved}", highlight=False)
    if confirm_resolved:
        ans = _prompt_confirm_line(f"Use resolved file '{resolved}'? [y/n]: ", input_fn=input_fn)
        if not ans or ans.strip().lower() not in ("y", "yes"):
            raise ValueError(f"Cancelled acting on resolved file '{resolved}'.")
    return resolved


def _sanitize_slug(text: str, fallback: str = "output") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", (text or "").strip()).strip("-.")
    return (cleaned[:60] or fallback)


def _default_output_dir(cfg: Optional[SparkConfig] = None) -> Path:
    conf = cfg or load_config()
    dl = Path(conf.downloads_dir).expanduser().resolve()
    dl.mkdir(parents=True, exist_ok=True)
    return check_path(dl, mode="write")


def _extract_safe_document_text(path: Path, max_chars: int = 24000) -> str:
    cfg = load_config()
    excluded, hidden = is_excluded_path(path, user_patterns=cfg.index_exclude or ())
    if excluded or hidden:
        raise PermissionError(f"Refused to read excluded/sensitive file '{path}'.")
    res = extract_file_text(path)
    txt = (res.text or "").strip()
    if not txt:
        raise ValueError(f"No extractable text found in '{path}'.")
    return txt[:max_chars]


class SummarizeDocumentRecipe(Recipe):
    """Summarize any docx/pdf/pptx/xlsx/txt into a 1-page .docx or .md summary."""

    name = "summarize-document"
    description = "Summarize any local docx/pdf/pptx/xlsx/txt into a clean 1-page .docx or .md file"
    keywords = [
        "summarize document",
        "summarize file",
        "summarize pdf",
        "summarize docx",
        "1-page summary",
        "one page summary",
        "summarize",
    ]
    inputs = [
        RecipeInput(name="file", type="str", description="File path or file name in index", required=True),
        RecipeInput(name="format", type="str", description="Output format: docx | md", default="docx", required=False),
        RecipeInput(name="out", type="str", description="Optional allowlisted output file path", default="", required=False),
        RecipeInput(name="yes", type="bool", description="Skip summary approval prompt", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for hidden_key in ("_input_fn", "_console", "_confirm_resolved"):
            if hidden_key in raw_inputs:
                res[hidden_key] = raw_inputs[hidden_key]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        input_fn = inputs.get("_input_fn")
        out_console = inputs.get("_console") or create_console()
        confirm_resolved = bool(inputs.get("_confirm_resolved", True))

        src_path = resolve_file_or_name(
            str(inputs["file"]),
            console=out_console,
            input_fn=input_fn,
            confirm_resolved=confirm_resolved,
        )
        doc_text = _extract_safe_document_text(src_path)

        fmt = str(inputs.get("format") or "docx").strip().lower()
        if fmt not in ("docx", "md"):
            fmt = "docx"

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

        src_grounded = GroundedSource(
            label=src_path.name,
            location=src_path.suffix.lstrip(".") or "document",
            text=doc_text,
        )

        async def _build(feedback: str = "") -> dict[str, Any]:
            if not feedback and len(doc_text) > 2000:
                res = await asyncio.to_thread(
                    analyze_grounded_summary,
                    [src_grounded],
                    f"Summary: {src_path.stem}",
                    provider,
                    console=out_console,
                )
                return {
                    "title": f"Summary: {src_path.stem}",
                    "overview": res.overview,
                    "key_points": res.bullets or ([res.overview] if res.overview else []),
                    "takeaways": res.takeaways,
                    "citations": res.citations or [src_grounded.citation_tag()],
                }

            extra = f"\nRevision instruction: {feedback}" if feedback else ""
            raw = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": (
                            "Produce a concise 1-page structured JSON summary of the provided document. "
                            "Include only facts grounded in the document text; cite the file name."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"File: {src_path.name}\n\n{doc_text}{extra}",
                    },
                ],
                schema,
                0.1,
            )
            data = _parse_dict_tolerantly(raw) or {}
            title = str(data.get("title") or f"Summary: {src_path.stem}").strip()
            overview = str(data.get("overview") or "").strip()
            key_points = [str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()]
            takeaways = [str(x).strip() for x in (data.get("takeaways") or []) if str(x).strip()]

            fast = resolve_fast_provider(provider)
            do_llm = not is_fake_provider(fast) or fast is not provider
            kept_ov, _ = await asyncio.to_thread(
                verify_and_prune_grounded,
                [overview] if overview else [],
                [src_grounded],
                fast,
                do_llm,
                30.0,
                out_console,
            )
            kept_kp, _ = await asyncio.to_thread(
                verify_and_prune_grounded, key_points, [src_grounded], fast, False
            )
            kept_tw, _ = await asyncio.to_thread(
                verify_and_prune_grounded, takeaways, [src_grounded], fast, False
            )
            overview = kept_ov[0] if kept_ov else (kept_kp[0] if kept_kp else "Not found in the source.")
            key_points = kept_kp or ([overview] if overview != "Not found in the source." else [])
            takeaways = kept_tw

            return {
                "title": title,
                "overview": overview,
                "key_points": key_points,
                "takeaways": takeaways,
                "citations": [src_grounded.citation_tag()],
            }

        def _render_md(obj: dict[str, Any]) -> str:
            cites = obj.get("citations") or [src_grounded.citation_tag()]
            lines = [
                f"# {obj['title']}",
                f"Source: {src_path}",
                f"Citations: {', '.join(cites)}",
                "",
            ]
            if obj["overview"]:
                lines.extend(["## Overview", obj["overview"], ""])
            if obj["key_points"]:
                lines.append("## Key Points")
                lines.extend(f"- {pt}" for pt in obj["key_points"])
                lines.append("")
            if obj["takeaways"]:
                lines.append("## Takeaways")
                lines.extend(f"- {tw}" for tw in obj["takeaways"])
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        summary_obj = await _build()
        rendered = _render_md(summary_obj)

        async def _rewrite(instr: str) -> str:
            nonlocal summary_obj
            summary_obj = await _build(instr)
            return _render_md(summary_obj)

        approved, final_md = await approve_text_document(
            title=summary_obj["title"],
            rendered_text=rendered,
            rewrite_fn=_rewrite,
            console=out_console,
            yes=bool(inputs.get("yes")),
            had_missing_fields=False,
            input_fn=input_fn,
        )
        if not approved:
            raise ValueError("Summary cancelled.")

        return {
            "local": True,
            "source_path": str(src_path),
            "format": fmt,
            "out": str(inputs.get("out") or ""),
            "title": summary_obj["title"],
            "overview": summary_obj["overview"],
            "key_points": summary_obj["key_points"],
            "takeaways": summary_obj["takeaways"],
            "markdown": final_md,
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        src_path = Path(str(spec["source_path"]))
        fmt = str(spec.get("format") or "docx")
        out_opt = str(spec.get("out") or "").strip() or None
        out_path = resolve_office_output(
            src_path,
            out_opt,
            default_suffix="-summary",
            new_ext=f".{fmt}",
            action="summarize_document",
        )

        if fmt == "md":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(str(spec["markdown"]), encoding="utf-8")
        else:
            sections: list[dict[str, Any]] = [
                {"heading": "Source", "paragraphs": [str(src_path)]},
            ]
            if spec.get("overview"):
                sections.append({"heading": "Overview", "paragraphs": [str(spec["overview"])]})
            if spec.get("key_points"):
                sections.append({"heading": "Key Points", "bullets": list(spec["key_points"])})
            if spec.get("takeaways"):
                sections.append({"heading": "Takeaways", "bullets": list(spec["takeaways"])})
            build_local_docx_from_structured_doc(
                str(spec["title"]),
                sections,
                out_path,
            )

        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError(f"Summary artifact was not created at {out_path}")

        save_output_mirror(out_path, category="documents")
        log_audit_event("office", f"summarize_document({src_path} -> {out_path})", "CAUTION", "allowed", fmt)
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Saved 1-page summary to {out_path}",
            files=[str(out_path)],
            steps_run=1,
            outputs={"source": str(src_path), "output": str(out_path), "format": fmt},
        )


class MakeSlidesRecipe(Recipe):
    """Generate a PowerPoint (.pptx) deck (max 12 slides) from a topic or document with outline approval."""

    name = "make-slides"
    description = "Create a themed .pptx slide deck (max 12 slides) from a topic or document"
    keywords = [
        "make slides",
        "make a ppt",
        "make ppt",
        "create slides",
        "create presentation",
        "powerpoint on",
        "slides on",
        "ppt on",
        "deck on",
    ]
    inputs = [
        RecipeInput(name="topic", type="str", description="Presentation topic or prompt", required=True),
        RecipeInput(name="file", type="str", description="Optional source document path/name", default="", required=False),
        RecipeInput(name="slides", type="int", description="Target slide count (max 12)", default=6, required=False),
        RecipeInput(name="out", type="str", description="Optional allowlisted .pptx output path", default="", required=False),
        RecipeInput(name="yes", type="bool", description="Skip outline approval prompt", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for hidden_key in ("_input_fn", "_console", "_confirm_resolved"):
            if hidden_key in raw_inputs:
                res[hidden_key] = raw_inputs[hidden_key]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        input_fn = inputs.get("_input_fn")
        out_console = inputs.get("_console") or create_console()
        confirm_resolved = bool(inputs.get("_confirm_resolved", True))

        topic = str(inputs["topic"]).strip()
        target_slides = max(1, min(_MAX_SLIDES, int(inputs.get("slides") or 6)))
        source_path: Optional[Path] = None
        doc_context = ""
        file_arg = str(inputs.get("file") or "").strip()
        if file_arg:
            source_path = resolve_file_or_name(
                file_arg,
                console=out_console,
                input_fn=input_fn,
                confirm_resolved=confirm_resolved,
            )
            doc_context = _extract_safe_document_text(source_path, max_chars=12000)

        schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "slides": {
                    "type": "array",
                    "maxItems": _MAX_SLIDES,
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "bullets": {"type": "array", "items": {"type": "string"}},
                            "notes": {"type": "string"},
                        },
                        "required": ["title", "bullets"],
                    },
                },
            },
            "required": ["title", "slides"],
        }

        async def _build_outline(feedback: str = "") -> dict[str, Any]:
            extra = f"\nRevision instruction: {feedback}" if feedback else ""
            ctx_part = f"\n\nSource Document Context ({source_path.name}):\n{doc_context}" if doc_context and source_path else ""
            raw = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": (
                            f"Create a concise, well-structured presentation outline JSON with at most {_MAX_SLIDES} content slides "
                            "(aim for the requested count). Keep bullets crisp (3-5 per slide) and include brief speaker notes."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Topic: {topic}\nTarget slides: {target_slides}{ctx_part}{extra}",
                    },
                ],
                schema,
                0.2,
            )
            data = _parse_dict_tolerantly(raw) or {}
            slides_raw = list(data.get("slides") or [])
            # Enforce max 12 slides (counting title slide + content slides <= 12? Or max 12 content slides; let's cap total <= 12 -> max 11 content slides if title counts, OR max 12 slides in outline! Prompt says "max 12 slides"; capping total deck slides <= 12 guarantees both len(outline["slides"]) <= 12 AND prs.slides <= 12!)
            cleaned_slides: list[dict[str, Any]] = []
            for s in slides_raw[: _MAX_SLIDES - 1]:
                if isinstance(s, dict):
                    cleaned_slides.append(
                        {
                            "title": str(s.get("title") or "Slide").strip(),
                            "bullets": [str(b).strip() for b in (s.get("bullets") or []) if str(b).strip()],
                            "notes": str(s.get("notes") or "").strip(),
                        }
                    )
            return {
                "title": str(data.get("title") or topic).strip(),
                "subtitle": str(data.get("subtitle") or "").strip(),
                "slides": cleaned_slides,
            }

        def _render_outline(outline_obj: dict[str, Any]) -> str:
            lines = [f"Title: {outline_obj['title']}"]
            if outline_obj.get("subtitle"):
                lines.append(f"Subtitle: {outline_obj['subtitle']}")
            lines.append(f"Total Slides (incl. title): {1 + len(outline_obj['slides'])} (max {_MAX_SLIDES})")
            lines.append("")
            for idx, sl in enumerate(outline_obj["slides"], 1):
                lines.append(f"Slide {idx}: {sl['title']}")
                for b in sl["bullets"]:
                    lines.append(f"  • {b}")
                if sl.get("notes"):
                    lines.append(f"  [Notes] {sl['notes']}")
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        outline_obj = await _build_outline()
        rendered = _render_outline(outline_obj)

        async def _rewrite(instr: str) -> str:
            nonlocal outline_obj
            outline_obj = await _build_outline(instr)
            return _render_outline(outline_obj)

        approved, _ = await approve_text_document(
            title=f"Slide Outline: {outline_obj['title']}",
            rendered_text=rendered,
            rewrite_fn=_rewrite,
            console=out_console,
            yes=bool(inputs.get("yes")),
            had_missing_fields=False,
            input_fn=input_fn,
        )
        if not approved:
            raise ValueError("Slide deck creation cancelled.")

        return {
            "local": True,
            "outline": outline_obj,
            "source_path": str(source_path) if source_path else "",
            "out": str(inputs.get("out") or ""),
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        outline_obj = dict(spec["outline"])
        out_opt = str(spec.get("out") or "").strip()
        src_str = str(spec.get("source_path") or "").strip()
        if out_opt:
            out_path = check_path(out_opt, mode="write")
            if out_path.exists():
                out_path = resolve_office_output(out_path, None, default_suffix="-new", new_ext=".pptx")
        elif src_str:
            out_path = resolve_office_output(Path(src_str), None, default_suffix="-slides", new_ext=".pptx")
        else:
            dl_dir = _default_output_dir(config)
            slug = _sanitize_slug(outline_obj.get("title", "presentation"), "presentation")
            cand = check_path(dl_dir / f"{slug}.pptx", mode="write")
            out_path = resolve_office_output(cand, None, default_suffix="", new_ext=".pptx") if cand.exists() else cand

        res = build_deck(outline_obj, out=out_path)
        save_output_mirror(Path(res["output"]), category="presentations")
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Built {res['slide_count']}-slide deck at {res['output']}",
            files=[res["output"]],
            steps_run=1,
            outputs=res,
        )


class ExcelFromTextRecipe(Recipe):
    """Turn messy pasted text or a document table into a clean formatted .xlsx workbook."""

    name = "excel-from-text"
    description = "Convert messy pasted text or a document table into a formatted .xlsx workbook"
    keywords = [
        "excel from text",
        "spreadsheet from text",
        "table to excel",
        "text to excel",
        "make an excel",
        "create excel from",
    ]
    inputs = [
        RecipeInput(name="text", type="str", description="Messy pasted text or file path/name", required=True),
        RecipeInput(name="file", type="str", description="Optional source document path/name", default="", required=False),
        RecipeInput(name="out", type="str", description="Optional allowlisted .xlsx output path", default="", required=False),
        RecipeInput(name="yes", type="bool", description="Skip table preview approval prompt", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for hidden_key in ("_input_fn", "_console", "_confirm_resolved"):
            if hidden_key in raw_inputs:
                res[hidden_key] = raw_inputs[hidden_key]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        input_fn = inputs.get("_input_fn")
        out_console = inputs.get("_console") or create_console()
        confirm_resolved = bool(inputs.get("_confirm_resolved", True))

        raw_text = str(inputs["text"]).strip()
        file_arg = str(inputs.get("file") or "").strip()
        source_path: Optional[Path] = None

        if file_arg:
            source_path = resolve_file_or_name(
                file_arg,
                console=out_console,
                input_fn=input_fn,
                confirm_resolved=confirm_resolved,
            )
            raw_text = _extract_safe_document_text(source_path, max_chars=16000)
        elif _looks_like_path(raw_text) and Path(raw_text).expanduser().exists():
            source_path = resolve_office_input(raw_text, action="excel_from_text")
            raw_text = _extract_safe_document_text(source_path, max_chars=16000)

        schema = {
            "type": "object",
            "properties": {
                "sheet_name": {"type": "string"},
                "headers": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "rows": {
                    "type": "array",
                    "items": {"type": "array"},
                },
            },
            "required": ["headers", "rows"],
        }

        async def _parse_table(feedback: str = "") -> dict[str, Any]:
            extra = f"\nRevision instruction: {feedback}" if feedback else ""
            raw = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": (
                            "Extract tabular data from the messy text into clean JSON with sheet_name, headers, and rows. "
                            "Keep numbers numeric and preserve all real rows without inventing values."
                        ),
                    },
                    {"role": "user", "content": f"{raw_text}{extra}"},
                ],
                schema,
                0.0,
            )
            data = _parse_dict_tolerantly(raw) or {}
            headers = [str(h).strip() for h in (data.get("headers") or []) if str(h).strip()]
            rows_in = [list(r) for r in (data.get("rows") or []) if isinstance(r, list)]
            if not headers:
                headers = ["Value"]
                rows_in = [[line] for line in raw_text.splitlines() if line.strip()]
            return {
                "sheet_name": (str(data.get("sheet_name") or "Data").strip()[:31] or "Data"),
                "headers": headers,
                "rows": rows_in,
            }

        def _render_preview(tbl_obj: dict[str, Any]) -> str:
            lines = [f"Sheet: {tbl_obj['sheet_name']}", " | ".join(tbl_obj["headers"]), "-" * 40]
            for r in tbl_obj["rows"][:20]:
                lines.append(" | ".join("" if v is None else str(v) for v in r))
            if len(tbl_obj["rows"]) > 20:
                lines.append(f"... and {len(tbl_obj['rows']) - 20} more row(s)")
            return "\n".join(lines) + "\n"

        tbl_obj = await _parse_table()
        rendered = _render_preview(tbl_obj)

        async def _rewrite(instr: str) -> str:
            nonlocal tbl_obj
            tbl_obj = await _parse_table(instr)
            return _render_preview(tbl_obj)

        approved, _ = await approve_text_document(
            title=f"Excel Table Preview ({tbl_obj['sheet_name']})",
            rendered_text=rendered,
            rewrite_fn=_rewrite,
            console=out_console,
            yes=bool(inputs.get("yes")),
            had_missing_fields=False,
            input_fn=input_fn,
        )
        if not approved:
            raise ValueError("Excel creation cancelled.")

        return {
            "local": True,
            "table": tbl_obj,
            "source_path": str(source_path) if source_path else "",
            "out": str(inputs.get("out") or ""),
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        tbl_obj = dict(spec["table"])
        all_rows = [tbl_obj["headers"], *tbl_obj["rows"]]
        out_opt = str(spec.get("out") or "").strip()
        src_str = str(spec.get("source_path") or "").strip()
        if out_opt:
            out_path = check_path(out_opt, mode="write")
            if out_path.exists():
                out_path = resolve_office_output(out_path, None, default_suffix="-new", new_ext=".xlsx")
        elif src_str:
            out_path = resolve_office_output(Path(src_str), None, default_suffix="-table", new_ext=".xlsx")
        else:
            dl_dir = _default_output_dir(config)
            slug = _sanitize_slug(tbl_obj.get("sheet_name", "table"), "table")
            cand = check_path(dl_dir / f"{slug}.xlsx", mode="write")
            out_path = resolve_office_output(cand, None, default_suffix="", new_ext=".xlsx") if cand.exists() else cand

        res = from_rows(all_rows, out=out_path, sheet_name=tbl_obj["sheet_name"], format_header=True)
        save_output_mirror(Path(res["output"]), category="spreadsheets")
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Created formatted workbook ({len(tbl_obj['rows'])} rows) at {res['output']}",
            files=[res["output"]],
            steps_run=1,
            outputs=res,
        )


class FixDocumentRecipe(Recipe):
    """Proofread a .docx into a NEW copy after showing a before/after list of changes for approval."""

    name = "fix-document"
    description = "Proofread a .docx into a NEW copy, showing before/after changes for user approval"
    keywords = [
        "fix document",
        "proofread document",
        "proofread docx",
        "fix docx",
        "proofread",
        "fix grammar",
    ]
    inputs = [
        RecipeInput(name="file", type="str", description="Word .docx path or file name in index", required=True),
        RecipeInput(name="out", type="str", description="Optional allowlisted output .docx path", default="", required=False),
        RecipeInput(name="yes", type="bool", description="Auto-approve suggested edits", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for hidden_key in ("_input_fn", "_console", "_confirm_resolved"):
            if hidden_key in raw_inputs:
                res[hidden_key] = raw_inputs[hidden_key]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        input_fn = inputs.get("_input_fn")
        out_console = inputs.get("_console") or create_console()
        confirm_resolved = bool(inputs.get("_confirm_resolved", True))

        src_path = resolve_file_or_name(
            str(inputs["file"]),
            ext_hint="docx",
            console=out_console,
            input_fn=input_fn,
            confirm_resolved=confirm_resolved,
        )
        doc_info = read_docx(src_path)
        doc_text = (doc_info.get("text") or "").strip()
        if not doc_text:
            raise ValueError(f"Document '{src_path}' contains no readable text.")

        schema = {
            "type": "object",
            "properties": {
                "changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "before": {"type": "string"},
                            "after": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["before", "after"],
                    },
                }
            },
            "required": ["changes"],
        }

        raw = await asyncio.to_thread(
            provider.chat_json,
            [
                {
                    "role": "system",
                    "content": (
                        "Proofread the document text and return exact JSON list of minimal, high-value corrections. "
                        "Each 'before' string MUST match verbatim text from the document."
                    ),
                },
                {"role": "user", "content": doc_text[:16000]},
            ],
            schema,
            0.0,
        )
        data = _parse_dict_tolerantly(raw) or {}
        changes: list[dict[str, str]] = []
        for item in (data.get("changes") or []):
            if not isinstance(item, dict):
                continue
            before = str(item.get("before") or "")
            after = str(item.get("after") or "")
            if before and after and before != after and before in doc_text:
                changes.append(
                    {
                        "before": before,
                        "after": after,
                        "reason": str(item.get("reason") or "clarity/grammar").strip(),
                    }
                )

        if changes:
            table = Table(
                title=f"[bold {YELLOW}]⚡ Proposed Proofread Changes ({src_path.name})[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                header_style=f"bold {YELLOW}",
                padding=(0, 1),
            )
            table.add_column("#", justify="right", width=4)
            table.add_column("Before", style=YELLOW)
            table.add_column("After", style=GREEN)
            table.add_column("Reason", style=DIM_GRAY)
            for idx, ch in enumerate(changes, 1):
                table.add_row(str(idx), ch["before"], ch["after"], ch["reason"])
            out_console.print(table)
        else:
            out_console.print(
                Panel(
                    f"No proofreading changes suggested for {src_path}.",
                    title=f"[bold {CYAN}]⚡ Proofread Review[/]",
                    border_style=PURPLE,
                )
            )

        if not bool(inputs.get("yes")):
            ans = _prompt_confirm_line(
                f"Apply {len(changes)} change(s) into a NEW copy of {src_path.name}? [y/n]: ",
                input_fn=input_fn,
            )
            if not ans or ans.strip().lower() not in ("y", "yes"):
                raise ValueError("Document fix cancelled.")

        return {
            "local": True,
            "source_path": str(src_path),
            "out": str(inputs.get("out") or ""),
            "changes": changes,
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        src_path = Path(str(spec["source_path"]))
        changes = list(spec.get("changes") or [])
        out_opt = str(spec.get("out") or "").strip() or None
        out_path = resolve_office_output(
            src_path,
            out_opt,
            default_suffix="-edited",
            action="fix_document",
        )

        # Apply all approved changes sequentially starting from src_path into out_path
        from docx import Document
        from spark_cli.office.word import _iter_doc_paragraphs, _replace_in_paragraph_runs

        doc = Document(str(src_path))
        applied = 0
        paras = _iter_doc_paragraphs(doc)
        for ch in changes:
            for para in paras:
                applied += _replace_in_paragraph_runs(para, ch["before"], ch["after"])

        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_path))
        save_output_mirror(out_path, category="documents")
        log_audit_event("office", f"fix_document({src_path} -> {out_path})", "CAUTION", "allowed", f"applied={applied}")
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Saved proofread copy ({applied} edit(s)) to {out_path}",
            files=[str(out_path)],
            steps_run=1,
            outputs={"source": str(src_path), "output": str(out_path), "applied": applied, "changes": changes},
        )
