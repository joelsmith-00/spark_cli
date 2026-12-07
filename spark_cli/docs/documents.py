"""Additional document recipes: `meeting-minutes`, `notice`, and `report-outline`."""

from __future__ import annotations

import asyncio
from datetime import date as _date
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig
from spark_cli.docs.letters.generator import parse_natural_dates
from spark_cli.docs.letters.google_docs import (
    execute_google_docs_build,
    resolve_letters_download_dir,
    sanitize_doc_filename,
)
from spark_cli.docs.local_builder import (
    build_local_docx_from_structured_doc,
    convert_docx_to_pdf,
    save_output_mirror,
)
from spark_cli.docs.profile import load_user_profile
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.locators import force_english_url
from spark_cli.system.apps import open_path
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console


class ActionItem(BaseModel):
    owner: str = ""
    task: str
    due: str = ""


class MeetingMinutesSpec(BaseModel):
    title: str
    date: str
    attendees: list[str] = Field(default_factory=list)
    agenda_items: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    summary_note: str = ""


class NoticeSpec(BaseModel):
    organization: str = ""
    date: str
    heading: str
    audience: str = "All Concerned"
    paragraphs: list[str] = Field(default_factory=list)
    signatory_name: str = ""
    signatory_title: str = ""


class OutlineSection(BaseModel):
    heading: str
    description: str


class ReportOutlineSpec(BaseModel):
    title: str
    subtitle: str = ""
    sections: list[OutlineSection] = Field(default_factory=list)


def _prompt_missing(
    missing_specs: list[tuple[str, str]],
    values: dict[str, str],
    *,
    ask_missing: bool,
    input_fn: Optional[Callable[[str], str]] = None,
    console: Optional[Console] = None,
) -> bool:
    """Prompt ONLY for genuinely missing fields; return True if any were missing."""
    missing = [(k, label) for k, label in missing_specs if not (values.get(k) or "").strip()]
    if not missing:
        return False

    out_console = console or create_console()
    if not ask_missing:
        for k, _label in missing:
            values[k] = f"[MISSING: {k}]"
        return True

    prompt_call = input_fn or input
    out_console.print(f"[{YELLOW}]Please provide missing document details:[/]")
    for k, label in missing:
        while True:
            try:
                ans = prompt_call(f"  {label}: ").strip()
            except (EOFError, KeyboardInterrupt):
                values[k] = f"[MISSING: {k}]"
                break
            if ans:
                values[k] = ans
                break
            out_console.print(f"[{YELLOW}]  '{k}' is required.[/]")
    return True


def _default_editor(text: str) -> str:
    editor = (os.environ.get("EDITOR") or "nano").strip()
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write(text)
        p = Path(tf.name)
    try:
        subprocess.run([editor, str(p)], shell=False, check=False)
        return p.read_text(encoding="utf-8")
    finally:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


async def approve_text_document(
    *,
    title: str,
    rendered_text: str,
    rewrite_fn: Callable[[str], Any],
    console: Optional[Console] = None,
    yes: bool = False,
    had_missing_fields: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    editor_fn: Optional[Callable[[str], str]] = None,
) -> tuple[bool, str]:
    """Shared interactive approval panel ([y] approve [e] edit [r] rewrite [n] cancel)."""
    out_console = console or create_console()
    current = rendered_text

    if yes and not had_missing_fields:
        out_console.print(
            Panel(
                current,
                title=f"[bold {YELLOW}]⚡ Approved: {title}[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                padding=(1, 2),
            )
        )
        return True, current

    prompt_call = input_fn or input
    open_editor = editor_fn or _default_editor

    while True:
        out_console.print(
            Panel(
                current,
                title=f"[bold {YELLOW}]⚡ Document Preview ({title})[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                padding=(1, 2),
            )
        )
        try:
            choice = prompt_call("[y] approve  [e] edit  [r] rewrite  [n] cancel: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False, current

        if choice in ("y", "yes"):
            return True, current
        if choice in ("n", "no", ""):
            return False, current
        if choice in ("e", "edit"):
            edited = open_editor(current)
            if edited.strip():
                current = edited.strip() + "\n"
                out_console.print(f"[{GREEN}]✔ Updated document text.[/]")
            continue
        if choice in ("r", "rewrite"):
            try:
                instr = prompt_call("Rewrite instruction (e.g. 'more concise', or Enter): ").strip()
            except (EOFError, KeyboardInterrupt):
                instr = ""
            res = rewrite_fn(instr or "Make clearer and more concise.")
            if asyncio.iscoroutine(res):
                current = await res
            else:
                current = str(res)
            out_console.print(f"[{CYAN}]↻ Regenerated document content.[/]")
            continue
        out_console.print(f"[{YELLOW}]Please enter y, e, r, or n.[/]")


def _render_minutes_text_and_sections(spec: MeetingMinutesSpec) -> tuple[str, list[dict[str, Any]]]:
    sections: list[dict[str, Any]] = [
        {"heading": "Meeting Details", "paragraphs": [f"Date: {spec.date}", f"Attendees: {', '.join(spec.attendees)}"]},
    ]
    if spec.summary_note:
        sections.append({"heading": "Summary", "paragraphs": [spec.summary_note]})
    if spec.agenda_items:
        sections.append({"heading": "Agenda & Discussion", "bullets": spec.agenda_items})
    if spec.decisions:
        sections.append({"heading": "Decisions", "bullets": spec.decisions})
    if spec.action_items:
        bullets = [
            f"{a.task}" + (f" (Owner: {a.owner})" if a.owner else "") + (f" [Due: {a.due}]" if a.due else "")
            for a in spec.action_items
        ]
        sections.append({"heading": "Action Items", "bullets": bullets})

    lines = [spec.title, f"Date: {spec.date}", f"Attendees: {', '.join(spec.attendees)}", ""]
    for sec in sections[1:]:
        lines.append(sec["heading"])
        for p in sec.get("paragraphs", []):
            lines.append(p)
        for b in sec.get("bullets", []):
            lines.append(f"- {b}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n", sections


def _render_notice_text_and_sections(spec: NoticeSpec) -> tuple[str, list[dict[str, Any]]]:
    sections: list[dict[str, Any]] = []
    if spec.organization:
        sections.append({"heading": spec.organization, "paragraphs": []})
    sections.append({"heading": "NOTICE", "paragraphs": [f"Date: {spec.date}", f"Attention: {spec.audience}"]})
    sections.append({"heading": spec.heading, "paragraphs": spec.paragraphs})
    if spec.signatory_name or spec.signatory_title:
        sig = "\n".join(x for x in (spec.signatory_name, spec.signatory_title) if x)
        sections.append({"heading": "", "paragraphs": [sig]})

    lines = []
    if spec.organization:
        lines.append(spec.organization)
    lines.extend(["NOTICE", f"Date: {spec.date}", f"To: {spec.audience}", "", spec.heading, ""])
    lines.extend(spec.paragraphs)
    lines.append("")
    if spec.signatory_name:
        lines.append(spec.signatory_name)
    if spec.signatory_title:
        lines.append(spec.signatory_title)
    return "\n".join(lines).rstrip() + "\n", sections


def _render_outline_text_and_sections(spec: ReportOutlineSpec) -> tuple[str, list[dict[str, Any]]]:
    sections = [
        {"heading": f"{idx}. {s.heading}", "paragraphs": [s.description]}
        for idx, s in enumerate(spec.sections, 1)
    ]
    lines = [spec.title]
    if spec.subtitle:
        lines.append(spec.subtitle)
    lines.append("")
    for idx, s in enumerate(spec.sections, 1):
        lines.append(f"{idx}. {s.heading}")
        lines.append(s.description)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n", sections


async def _run_local_or_docs_structured(
    *,
    recipe_name: str,
    doc_title: str,
    full_text: str,
    sections: list[dict[str, Any]],
    bold_target: str,
    spec: dict[str, Any],
    session: BrowserSession,
    ui: Console,
    provider: Optional[BaseProvider],
    config: Optional[SparkConfig],
    context: Optional[dict[str, Any]],
    center_title: bool = False,
    subtitle: str = "",
) -> RecipeResult:
    fmt = str(spec.get("format") or "both").lower()
    if fmt not in ("docx", "pdf", "both"):
        fmt = "both"
    yes = bool(spec.get("yes", False))

    if spec.get("local"):
        dl_dir = resolve_letters_download_dir(
            spec.get("download_dir") or None,
            yes=yes,
            console=ui,
        )
        docx_name = sanitize_doc_filename(doc_title, "docx")
        docx_path = build_local_docx_from_structured_doc(
            doc_title,
            sections,
            dl_dir / docx_name,
            subtitle=subtitle,
            center_title=center_title,
        )
        files_out: list[str] = []
        pdf_path: Optional[Path] = None
        note = ""
        if fmt in ("pdf", "both"):
            pdf_path, note = convert_docx_to_pdf(docx_path, dl_dir)
            if pdf_path is not None:
                files_out.append(str(pdf_path))
                save_output_mirror(pdf_path, category="documents")
        if fmt in ("docx", "both") or pdf_path is None:
            files_out.insert(0, str(docx_path))
            save_output_mirror(docx_path, category="documents")
        if spec.get("open_folder") and files_out:
            try:
                open_path(str(Path(files_out[0]).parent))
            except Exception:
                pass
        ui.print(
            Panel(
                f"[bold {CYAN}]Title:[/] {doc_title}\n"
                f"[bold {CYAN}]Local Files:[/] {', '.join(files_out)}"
                + (f"\n[dim]{note}[/dim]" if note else ""),
                title=f"[bold {YELLOW}]⚡ Local Document Result ({recipe_name})[/]",
                box=box.ROUNDED,
                border_style=GREEN,
            )
        )
        return RecipeResult(
            success=True,
            recipe_name=recipe_name,
            message=f"Built '{doc_title}' locally.",
            files=files_out,
            steps_run=len(files_out),
            outputs={
                "title": doc_title,
                "docx_path": str(docx_path) if str(docx_path) in files_out else None,
                "pdf_path": str(pdf_path) if pdf_path else None,
                "files": files_out,
                "note": note,
            },
        )

    return await execute_google_docs_build(
        recipe_name=recipe_name,
        doc_title=doc_title,
        full_text=full_text,
        bold_target=bold_target,
        target_url=str(spec.get("url") or "https://docs.new/?hl=en"),
        fmt=fmt,
        download_dir=spec.get("download_dir") or None,
        yes=yes,
        copy=bool(spec.get("copy")),
        open_folder=bool(spec.get("open_folder")),
        session=session,
        ui=ui,
        provider=provider,
        config=config,
        context=context,
    )


class MeetingMinutesRecipe(Recipe):
    """Structured meeting minutes with agenda, decisions, and action items."""

    name = "meeting-minutes"
    description = "Generate structured meeting minutes with decisions & action items in Google Docs or locally"
    keywords = ["meeting minutes", "minutes of meeting", "mom", "notes to minutes"]
    inputs = [
        RecipeInput(name="request", type="str", description="Meeting notes or request", default="", required=False),
        RecipeInput(name="title", type="str", description="Meeting title", default="", required=False),
        RecipeInput(name="date", type="str", description="Meeting date", default="", required=False),
        RecipeInput(name="attendees", type="str", description="Comma-separated attendees", default="", required=False),
        RecipeInput(name="notes", type="str", description="Raw meeting notes", default="", required=False),
        RecipeInput(name="url", type="str", description="Google Docs URL", default="https://docs.new", required=False),
        RecipeInput(name="format", type="str", description="docx | pdf | both", default="both", required=False),
        RecipeInput(name="local", type="bool", description="Build locally as A4 .docx/.pdf", default=False, required=False),
        RecipeInput(name="download_dir", type="str", description="Allowlisted download directory", default="", required=False),
        RecipeInput(name="copy", type="bool", description="Copy Docs URL", default=False, required=False),
        RecipeInput(name="open_folder", type="bool", description="Open output folder", default=False, required=False),
        RecipeInput(name="yes", type="bool", description="Skip confirmation when no fields missing", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        if "_non_interactive" in raw_inputs:
            res["_non_interactive"] = bool(raw_inputs["_non_interactive"])
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        req = str(inputs.get("request") or "").strip()
        vals = {
            "title": str(inputs.get("title") or "").strip(),
            "date": str(inputs.get("date") or "").strip(),
            "attendees": str(inputs.get("attendees") or "").strip(),
            "notes": str(inputs.get("notes") or req).strip(),
        }

        if vals["date"]:
            parsed, amb = parse_natural_dates(vals["date"], today=_date.today())
            if not amb and parsed:
                vals["date"] = parsed[0]
            elif amb:
                vals["date"] = ""

        had_missing = _prompt_missing(
            [
                ("title", "Meeting title"),
                ("date", "Meeting date (e.g. 07 December 2026)"),
                ("attendees", "Attendees (comma-separated)"),
                ("notes", "Key discussion points / raw notes"),
            ],
            vals,
            ask_missing=not bool(inputs.get("_non_interactive")),
        )

        schema = {
            "type": "object",
            "properties": {
                "summary_note": {"type": "string"},
                "agenda_items": {"type": "array", "items": {"type": "string"}},
                "decisions": {"type": "array", "items": {"type": "string"}},
                "action_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "owner": {"type": "string"},
                            "task": {"type": "string"},
                            "due": {"type": "string"},
                        },
                        "required": ["task"],
                    },
                },
            },
            "required": ["agenda_items", "decisions", "action_items"],
        }

        async def _build_minutes_body(feedback: str = "") -> MeetingMinutesSpec:
            extra = f"\nRewrite instruction: {feedback}" if feedback else ""
            raw = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": (
                            "Convert the given meeting notes into structured JSON minutes. "
                            "Do NOT invent attendees, owners, or dates not present in the notes."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Title: {vals['title']}\nDate: {vals['date']}\n"
                            f"Attendees: {vals['attendees']}\nNotes: {vals['notes']}{extra}"
                        ),
                    },
                ],
                schema,
                0.15,
            )
            data = _parse_dict_tolerantly(raw) or {}
            attendee_list = [a.strip() for a in vals["attendees"].split(",") if a.strip()]
            raw_actions = data.get("action_items") if isinstance(data, dict) else []
            parsed_actions = []
            for item in (raw_actions or []):
                if isinstance(item, dict) and str(item.get("task") or "").strip():
                    parsed_actions.append(
                        ActionItem(
                            owner=str(item.get("owner") or "").strip(),
                            task=str(item["task"]).strip(),
                            due=str(item.get("due") or "").strip(),
                        )
                    )
            return MeetingMinutesSpec(
                title=vals["title"],
                date=vals["date"],
                attendees=attendee_list or [vals["attendees"]],
                summary_note=str(data.get("summary_note") or "").strip(),
                agenda_items=[str(x).strip() for x in (data.get("agenda_items") or [vals["notes"]]) if str(x).strip()],
                decisions=[str(x).strip() for x in (data.get("decisions") or []) if str(x).strip()],
                action_items=parsed_actions,
            )

        spec_obj = await _build_minutes_body()
        rendered, sections = _render_minutes_text_and_sections(spec_obj)

        async def _rewrite(instr: str) -> str:
            nonlocal spec_obj, sections
            spec_obj = await _build_minutes_body(instr)
            txt, sections = _render_minutes_text_and_sections(spec_obj)
            return txt

        ok, final_text = await approve_text_document(
            title=spec_obj.title,
            rendered_text=rendered,
            rewrite_fn=_rewrite,
            yes=bool(inputs.get("yes")),
            had_missing_fields=had_missing,
        )
        if not ok:
            raise ValueError("Meeting minutes cancelled.")

        return {
            "url": force_english_url(str(inputs.get("url") or "https://docs.new")),
            "doc_title": f"Minutes - {spec_obj.title} ({spec_obj.date})",
            "text": final_text,
            "sections": sections,
            "bold_target": spec_obj.title,
            "format": str(inputs.get("format") or "both"),
            "local": bool(inputs.get("local")),
            "download_dir": str(inputs.get("download_dir") or ""),
            "copy": bool(inputs.get("copy")),
            "open_folder": bool(inputs.get("open_folder")),
            "yes": bool(inputs.get("yes")),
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
        return await _run_local_or_docs_structured(
            recipe_name=self.name,
            doc_title=str(spec["doc_title"]),
            full_text=str(spec["text"]),
            sections=list(spec["sections"]),
            bold_target=str(spec["bold_target"]),
            spec=spec,
            session=session,
            ui=ui,
            provider=provider,
            config=config,
            context=context,
        )


class NoticeRecipe(Recipe):
    """Formal college/office notice recipe (heading, date, body, signatory)."""

    name = "notice"
    description = "Create a formal college/office Notice with heading, date, body, and signatory"
    keywords = [
        "write a notice",
        "write notice",
        "create a notice",
        "college notice",
        "office notice",
        "notice about",
        "notice",
    ]
    inputs = [
        RecipeInput(name="request", type="str", description="Notice topic or brief", default="", required=False),
        RecipeInput(name="title", type="str", description="Notice heading", default="", required=False),
        RecipeInput(name="date", type="str", description="Notice date", default="", required=False),
        RecipeInput(name="details", type="str", description="Key details (date, venue, time, instructions)", default="", required=False),
        RecipeInput(name="audience", type="str", description="Target audience", default="All Concerned", required=False),
        RecipeInput(name="url", type="str", description="Google Docs URL", default="https://docs.new", required=False),
        RecipeInput(name="format", type="str", description="docx | pdf | both", default="both", required=False),
        RecipeInput(name="local", type="bool", description="Build locally as A4 .docx/.pdf", default=False, required=False),
        RecipeInput(name="download_dir", type="str", description="Allowlisted download directory", default="", required=False),
        RecipeInput(name="copy", type="bool", description="Copy Docs URL", default=False, required=False),
        RecipeInput(name="open_folder", type="bool", description="Open output folder", default=False, required=False),
        RecipeInput(name="yes", type="bool", description="Skip confirmation when no fields missing", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        if "_non_interactive" in raw_inputs:
            res["_non_interactive"] = bool(raw_inputs["_non_interactive"])
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        req = str(inputs.get("request") or "").strip()
        prof = load_user_profile()

        # Quick forced-JSON field extraction from natural-language notice request
        ext_schema = {
            "type": "object",
            "properties": {
                "heading": {"type": ["string", "null"]},
                "date_mention": {"type": ["string", "null"]},
                "audience": {"type": ["string", "null"]},
                "details": {"type": ["string", "null"]},
            },
            "required": [],
        }
        ext_data: dict[str, Any] = {}
        if req and not inputs.get("title"):
            raw_ext = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": "Extract explicit notice fields into JSON. Never invent unstated facts; use null if missing.",
                    },
                    {"role": "user", "content": req},
                ],
                ext_schema,
                0.0,
            )
            ext_data = _parse_dict_tolerantly(raw_ext) or {}

        vals = {
            "heading": str(inputs.get("title") or ext_data.get("heading") or "").strip(),
            "date": str(inputs.get("date") or _date.today().strftime("%d %B %Y")).strip(),
            "audience": str(inputs.get("audience") or ext_data.get("audience") or "All Concerned").strip(),
            "details": str(inputs.get("details") or ext_data.get("details") or "").strip(),
            "signatory_name": prof.full_name,
            "signatory_title": prof.designation,
            "organization": prof.organization,
        }
        if not vals["details"] and req and len(req.split()) >= 5 and ext_data.get("heading"):
            vals["details"] = req

        had_missing = _prompt_missing(
            [
                ("heading", "Notice heading / subject"),
                ("details", "Notice details (what, when, where)"),
                ("signatory_name", "Issued by (signatory name)"),
            ],
            vals,
            ask_missing=not bool(inputs.get("_non_interactive")),
        )

        body_schema = {
            "type": "object",
            "properties": {
                "heading": {"type": "string"},
                "paragraphs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            },
            "required": ["heading", "paragraphs"],
        }

        async def _gen_notice_body(feedback: str = "") -> NoticeSpec:
            extra = f"\nRewrite feedback: {feedback}" if feedback else ""
            raw = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": (
                            "Write a clear, formal notice body (JSON with heading and paragraphs). "
                            "Never invent dates, times, venues, or names not provided."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Heading: {vals['heading']}\nAudience: {vals['audience']}\n"
                            f"Details: {vals['details']}{extra}"
                        ),
                    },
                ],
                body_schema,
                0.2,
            )
            data = _parse_dict_tolerantly(raw) or {}
            paras = [str(p).strip() for p in (data.get("paragraphs") or [vals["details"]]) if str(p).strip()]
            return NoticeSpec(
                organization=vals["organization"],
                date=vals["date"],
                heading=str(data.get("heading") or vals["heading"]).strip(),
                audience=vals["audience"],
                paragraphs=paras,
                signatory_name=vals["signatory_name"],
                signatory_title=vals["signatory_title"],
            )

        spec_obj = await _gen_notice_body()
        rendered, sections = _render_notice_text_and_sections(spec_obj)

        async def _rewrite(instr: str) -> str:
            nonlocal spec_obj, sections
            spec_obj = await _gen_notice_body(instr)
            txt, sections = _render_notice_text_and_sections(spec_obj)
            return txt

        ok, final_text = await approve_text_document(
            title=f"Notice: {spec_obj.heading}",
            rendered_text=rendered,
            rewrite_fn=_rewrite,
            yes=bool(inputs.get("yes")),
            had_missing_fields=had_missing,
        )
        if not ok:
            raise ValueError("Notice creation cancelled.")

        return {
            "url": force_english_url(str(inputs.get("url") or "https://docs.new")),
            "doc_title": f"Notice - {spec_obj.heading}",
            "text": final_text,
            "sections": sections,
            "bold_target": "NOTICE",
            "format": str(inputs.get("format") or "both"),
            "local": bool(inputs.get("local")),
            "download_dir": str(inputs.get("download_dir") or ""),
            "copy": bool(inputs.get("copy")),
            "open_folder": bool(inputs.get("open_folder")),
            "yes": bool(inputs.get("yes")),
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
        return await _run_local_or_docs_structured(
            recipe_name=self.name,
            doc_title=str(spec["doc_title"]),
            full_text=str(spec["text"]),
            sections=list(spec["sections"]),
            bold_target=str(spec["bold_target"]),
            spec=spec,
            session=session,
            ui=ui,
            provider=provider,
            config=config,
            context=context,
            center_title=True,
        )


class ReportOutlineRecipe(Recipe):
    """Structured report outline (section headings + 1-2 sentence descriptions)."""

    name = "report-outline"
    description = "Generate a structured report outline (headings + brief descriptions) in Google Docs or locally"
    keywords = [
        "report outline",
        "outline for report",
        "write a report outline",
        "project report outline",
        "outline report",
    ]
    inputs = [
        RecipeInput(name="request", type="str", description="Topic/brief for report outline", default="", required=False),
        RecipeInput(name="title", type="str", description="Report title", default="", required=False),
        RecipeInput(name="brief", type="str", description="Short report brief or scope", default="", required=False),
        RecipeInput(name="url", type="str", description="Google Docs URL", default="https://docs.new", required=False),
        RecipeInput(name="format", type="str", description="docx | pdf | both", default="both", required=False),
        RecipeInput(name="local", type="bool", description="Build locally as A4 .docx/.pdf", default=False, required=False),
        RecipeInput(name="download_dir", type="str", description="Allowlisted download directory", default="", required=False),
        RecipeInput(name="copy", type="bool", description="Copy Docs URL", default=False, required=False),
        RecipeInput(name="open_folder", type="bool", description="Open output folder", default=False, required=False),
        RecipeInput(name="yes", type="bool", description="Skip confirmation when no fields missing", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        if "_non_interactive" in raw_inputs:
            res["_non_interactive"] = bool(raw_inputs["_non_interactive"])
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        req = str(inputs.get("request") or "").strip()
        vals = {
            "title": str(inputs.get("title") or "").strip(),
            "brief": str(inputs.get("brief") or req).strip(),
        }
        if not vals["title"] and req:
            # Use concise cleaned topic phrase from request as candidate title if explicitly framed
            cleaned_t = re.sub(
                r"^(?:write|create|draft|make)\s+(?:a\s+)?(?:report\s+outline\s*(?:for|about|on)?)\s*",
                "",
                req,
                flags=re.IGNORECASE,
            ).strip()
            if cleaned_t:
                vals["title"] = cleaned_t.rstrip(".")[:80]

        had_missing = _prompt_missing(
            [("title", "Report title"), ("brief", "Short brief describing the report scope")],
            vals,
            ask_missing=not bool(inputs.get("_non_interactive")),
        )

        schema = {
            "type": "object",
            "properties": {
                "subtitle": {"type": "string"},
                "sections": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 10,
                    "items": {
                        "type": "object",
                        "properties": {
                            "heading": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["heading", "description"],
                    },
                },
            },
            "required": ["sections"],
        }

        async def _gen_outline(feedback: str = "") -> ReportOutlineSpec:
            extra = f"\nRewrite instruction: {feedback}" if feedback else ""
            raw = await asyncio.to_thread(
                provider.chat_json,
                [
                    {
                        "role": "system",
                        "content": (
                            "Generate a structured report outline as JSON. Each section must have a "
                            "heading and ONLY a concise 1-2 sentence description (headings + brief descriptions only)."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Title: {vals['title']}\nBrief: {vals['brief']}{extra}",
                    },
                ],
                schema,
                0.2,
            )
            data = _parse_dict_tolerantly(raw) or {}
            raw_secs = data.get("sections") or []
            parsed_secs = [
                OutlineSection(
                    heading=str(s.get("heading") or f"Section {i}").strip(),
                    description=str(s.get("description") or "").strip(),
                )
                for i, s in enumerate(raw_secs, 1)
                if isinstance(s, dict) and str(s.get("heading") or "").strip()
            ]
            if not parsed_secs:
                parsed_secs = [
                    OutlineSection(heading="Introduction", description=f"Overview and scope of {vals['title']}."),
                    OutlineSection(heading="Findings", description=vals["brief"]),
                    OutlineSection(heading="Conclusion", description="Summary of key takeaways and next steps."),
                ]
            return ReportOutlineSpec(
                title=vals["title"],
                subtitle=str(data.get("subtitle") or "").strip(),
                sections=parsed_secs,
            )

        spec_obj = await _gen_outline()
        rendered, sections = _render_outline_text_and_sections(spec_obj)

        async def _rewrite(instr: str) -> str:
            nonlocal spec_obj, sections
            spec_obj = await _gen_outline(instr)
            txt, sections = _render_outline_text_and_sections(spec_obj)
            return txt

        ok, final_text = await approve_text_document(
            title=f"Outline: {spec_obj.title}",
            rendered_text=rendered,
            rewrite_fn=_rewrite,
            yes=bool(inputs.get("yes")),
            had_missing_fields=had_missing,
        )
        if not ok:
            raise ValueError("Report outline cancelled.")

        return {
            "url": force_english_url(str(inputs.get("url") or "https://docs.new")),
            "doc_title": f"Outline - {spec_obj.title}",
            "text": final_text,
            "sections": sections,
            "bold_target": spec_obj.title,
            "subtitle": spec_obj.subtitle,
            "format": str(inputs.get("format") or "both"),
            "local": bool(inputs.get("local")),
            "download_dir": str(inputs.get("download_dir") or ""),
            "copy": bool(inputs.get("copy")),
            "open_folder": bool(inputs.get("open_folder")),
            "yes": bool(inputs.get("yes")),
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
        return await _run_local_or_docs_structured(
            recipe_name=self.name,
            doc_title=str(spec["doc_title"]),
            full_text=str(spec["text"]),
            sections=list(spec["sections"]),
            bold_target=str(spec["bold_target"]),
            spec=spec,
            session=session,
            ui=ui,
            provider=provider,
            config=config,
            context=context,
            subtitle=str(spec.get("subtitle") or ""),
        )
