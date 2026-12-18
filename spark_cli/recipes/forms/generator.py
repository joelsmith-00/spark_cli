"""Batched forced-JSON Google Forms content generator, code validator, and approval UI."""

from __future__ import annotations

import builtins
import json
import math
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly, _strip_markdown_fences
from spark_cli.config import get_outputs_dir
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.forms.spec import (
    CHOICE_QUESTION_TYPES,
    FormSpec,
    Question,
    normalize_question_type,
)
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

BATCH_SIZE = 5

_PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PII_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_PII_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def _normalize_stem(text: str) -> str:
    """Normalize question text for duplicate detection."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _contains_invented_pii(text_blob: str, allowed_source: Optional[str] = None) -> bool:
    """Detect fabricated personal data (emails, phone numbers, SSNs) in generated text."""
    src_low = (allowed_source or "").lower()
    for regex in (_PII_EMAIL_RE, _PII_PHONE_RE, _PII_SSN_RE):
        for match in regex.findall(text_blob):
            if str(match).lower() not in src_low:
                return True
    return False


def _build_question_item_schema(quiz_mode: bool) -> dict[str, Any]:
    """Build compact JSON schema for one Question suited to small 3B models."""
    req = ["type", "text", "options", "required"]
    if quiz_mode:
        req.extend(["correct_answers", "points"])
    return {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": [
                    "short_answer",
                    "paragraph",
                    "multiple_choice",
                    "checkboxes",
                    "dropdown",
                    "linear_scale",
                    "date",
                    "time",
                ],
            },
            "text": {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"}},
            "required": {"type": "boolean"},
            "correct_answers": {"type": "array", "items": {"type": "string"}},
            "points": {"type": "integer"},
            "explanation": {"type": "string"},
        },
        "required": req,
    }


def _build_batch_schema(
    count: int,
    *,
    include_meta: bool,
    quiz_mode: bool,
) -> dict[str, Any]:
    """Build forced-JSON schema for a batch of up to 5 questions."""
    props: dict[str, Any] = {
        "questions": {
            "type": "array",
            "minItems": 1,
            "maxItems": max(1, min(BATCH_SIZE, count)),
            "items": _build_question_item_schema(quiz_mode),
        }
    }
    req = ["questions"]
    if include_meta:
        props["title"] = {"type": "string"}
        props["description"] = {"type": "string"}
        req = ["title", "description", "questions"]
    return {
        "type": "object",
        "properties": props,
        "required": req,
    }


def _parse_raw_batch_json(raw: str) -> dict[str, Any]:
    """Recover JSON dict tolerantly from fenced, prose-wrapped, or noisy 3B output."""
    cleaned = _strip_markdown_fences(raw or "").strip()
    if not cleaned:
        return {}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    candidate = cleaned[start : end + 1] if (start != -1 and end > start) else cleaned
    try:
        data = _parse_dict_tolerantly(candidate)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _match_option(answer: str, options: Sequence[str]) -> Optional[str]:
    """Match a proposed answer to one of ``options`` exact or case-insensitive trimmed."""
    ans = (answer or "").strip()
    if not ans:
        return None
    for opt in options:
        if opt == ans:
            return opt
    ans_low = ans.lower()
    matches = [opt for opt in options if opt.lower() == ans_low]
    if len(matches) == 1:
        return matches[0]
    return None


def validate_and_filter_questions(
    raw_items: Sequence[Any],
    *,
    quiz_mode: bool,
    seen_stems: Optional[set[str]] = None,
    source_text: Optional[str] = None,
) -> list[Question]:
    """Validate raw question dicts, enforcing schema, MCQ answer, dedupe, and no-PII rules."""
    seen = seen_stems if seen_stems is not None else set()
    accepted: list[Question] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            continue

        stem = _normalize_stem(raw_text)
        if not stem or stem in seen:
            continue

        qtype = normalize_question_type(str(item.get("type") or ""))
        if qtype not in {
            "short_answer",
            "paragraph",
            "multiple_choice",
            "checkboxes",
            "dropdown",
            "linear_scale",
            "date",
            "time",
        }:
            continue

        raw_opts = item.get("options") if isinstance(item.get("options"), list) else []
        dedup_opts: list[str] = []
        opt_seen_low: set[str] = set()
        for opt in raw_opts:
            opt_str = str(opt).strip()
            if not opt_str or opt_str.lower() in opt_seen_low:
                continue
            opt_seen_low.add(opt_str.lower())
            dedup_opts.append(opt_str)

        if qtype in CHOICE_QUESTION_TYPES:
            if len(dedup_opts) < 2:
                continue
            dedup_opts = dedup_opts[:8]
        else:
            dedup_opts = []

        blob = " ".join([raw_text, *dedup_opts, str(item.get("explanation") or "")])
        if _contains_invented_pii(blob, allowed_source=source_text):
            continue

        # Normalize & validate correct_answers
        raw_answers = item.get("correct_answers")
        if raw_answers is None and isinstance(item.get("correct_answer"), str):
            raw_answers = [item["correct_answer"]]
        ans_list = (
            [str(a).strip() for a in raw_answers if str(a).strip()]
            if isinstance(raw_answers, list)
            else []
        )

        validated_answers: list[str] = []
        if qtype in ("multiple_choice", "dropdown"):
            if quiz_mode:
                # Must have exactly ONE correct answer and it must appear in options
                if len(ans_list) != 1:
                    continue
                matched = _match_option(ans_list[0], dedup_opts)
                if matched is None:
                    continue
                validated_answers = [matched]
            else:
                if ans_list:
                    if len(ans_list) > 1:
                        continue
                    matched = _match_option(ans_list[0], dedup_opts)
                    if matched is None:
                        continue
                    validated_answers = [matched]
        elif qtype == "checkboxes":
            for a in ans_list:
                matched = _match_option(a, dedup_opts)
                if matched is not None and matched not in validated_answers:
                    validated_answers.append(matched)
            if quiz_mode and not validated_answers:
                continue
        else:
            validated_answers = ans_list

        pts_raw = item.get("points", 1 if quiz_mode else 0)
        try:
            pts = max(0, min(100, int(pts_raw)))
        except (TypeError, ValueError):
            pts = 1 if quiz_mode else 0
        if quiz_mode and pts < 1:
            pts = 1

        exp_raw = item.get("explanation")
        explanation = str(exp_raw).strip() if isinstance(exp_raw, str) and exp_raw.strip() else None

        try:
            q_obj = Question(
                type=qtype,  # type: ignore[arg-type]
                text=raw_text,
                options=dedup_opts,
                required=bool(item.get("required", True)),
                correct_answers=validated_answers,
                points=pts,
                explanation=explanation,
            )
        except Exception:
            continue

        seen.add(stem)
        accepted.append(q_obj)

    return accepted


def _build_generation_messages(
    topic: str,
    count: int,
    question_type: str,
    quiz_mode: bool,
    *,
    include_meta: bool,
    existing_questions: Sequence[Question],
    source_text: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build compact prompt instructions for strict-JSON batched question generation."""
    canonical_hint = normalize_question_type(question_type)
    if canonical_hint == "mixed":
        type_instruction = "Use a mix of appropriate question types."
    else:
        type_instruction = f"Every question MUST have type='{canonical_hint}'."

    quiz_instruction = (
        "Quiz mode ON: for multiple_choice give 4 clear options and EXACTLY 1 correct_answers entry matching one option verbatim, points>=1, and a short explanation."
        if quiz_mode
        else "Non-quiz form: leave correct_answers empty unless clearly applicable."
    )
    meta_line = (
        "Also generate concise form 'title' and 'description'. "
        if include_meta
        else ""
    )
    existing_block = ""
    if existing_questions:
        stems = "\n".join(f"- {q.text}" for q in existing_questions[-15:])
        existing_block = f"\nDo NOT repeat or paraphrase these already generated questions:\n{stems}\n"

    source_block = ""
    if source_text:
        trimmed = source_text[:3500]
        source_block = (
            "\nBase EVERY question strictly on the SOURCE TEXT below. Do not invent facts outside it.\n"
            f"<source>\n{trimmed}\n</source>\n"
        )

    sys_msg = (
        "You generate structured Google Form questions as strict JSON only. "
        "Never invent personal data (names, emails, phone numbers, IDs, or addresses). "
        "Choice types (multiple_choice, checkboxes, dropdown) require 2 to 8 distinct options."
    )
    user_msg = (
        f"Topic: {topic}\n"
        f"Generate exactly {count} unique questions.\n"
        f"{meta_line}{type_instruction}\n"
        f"{quiz_instruction}"
        f"{existing_block}{source_block}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


async def generate_form_spec(
    topic: str,
    *,
    provider: BaseProvider,
    num_questions: int = 5,
    question_type: str = "multiple_choice",
    quiz_mode: bool = False,
    collect_email: bool = False,
    source_text: Optional[str] = None,
    max_topup_calls: int = 4,
) -> FormSpec:
    """Generate a validated FormSpec in batches of 5 with automatic dedupe and top-up."""
    target_count = max(1, min(30, int(num_questions)))
    collected: list[Question] = []
    seen_stems: set[str] = set()
    title = topic.strip()[:120] or "Generated Form"
    description = ""

    def _invoke_chat_json(
        msgs: list[dict[str, str]],
        sch: dict[str, Any],
        temp: float,
    ) -> str:
        last_exc: Optional[Exception] = None
        for retry_idx in range(2):
            try:
                return provider.chat_json(msgs, sch, temperature=temp)
            except Exception as exc:
                last_exc = exc
                msg_low = str(exc).lower()
                is_timeout = (
                    isinstance(exc, TimeoutError)
                    or "timed out" in msg_low
                    or "timeout" in msg_low
                )
                if is_timeout and retry_idx == 0:
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    # Planned batches of up to 5 questions each
    num_batches = max(1, math.ceil(target_count / BATCH_SIZE))
    for batch_idx in range(num_batches):
        remaining = target_count - len(collected)
        if remaining <= 0:
            break
        want = min(BATCH_SIZE, remaining)
        include_meta = batch_idx == 0
        schema = _build_batch_schema(want, include_meta=include_meta, quiz_mode=quiz_mode)
        messages = _build_generation_messages(
            topic,
            want,
            question_type,
            quiz_mode,
            include_meta=include_meta,
            existing_questions=collected,
            source_text=source_text,
        )
        raw = _invoke_chat_json(messages, schema, 0.2)
        parsed = _parse_raw_batch_json(raw)
        if include_meta:
            if isinstance(parsed.get("title"), str) and parsed["title"].strip():
                title = parsed["title"].strip()
            if isinstance(parsed.get("description"), str) and parsed["description"].strip():
                description = parsed["description"].strip()

        raw_qs = parsed.get("questions") if isinstance(parsed.get("questions"), list) else []
        valid_qs = validate_and_filter_questions(
            raw_qs,
            quiz_mode=quiz_mode,
            seen_stems=seen_stems,
            source_text=source_text,
        )
        for q in valid_qs:
            if len(collected) < target_count:
                collected.append(q)

    # Top-up calls if validation/dedupe/malformed JSON left fewer than requested
    topup_idx = 0
    while len(collected) < target_count and topup_idx < max_topup_calls:
        topup_idx += 1
        missing = min(BATCH_SIZE, target_count - len(collected))
        schema = _build_batch_schema(missing, include_meta=False, quiz_mode=quiz_mode)
        messages = _build_generation_messages(
            topic,
            missing,
            question_type,
            quiz_mode,
            include_meta=False,
            existing_questions=collected,
            source_text=source_text,
        )
        raw = _invoke_chat_json(messages, schema, 0.3)
        parsed = _parse_raw_batch_json(raw)
        raw_qs = parsed.get("questions") if isinstance(parsed.get("questions"), list) else []
        valid_qs = validate_and_filter_questions(
            raw_qs,
            quiz_mode=quiz_mode,
            seen_stems=seen_stems,
            source_text=source_text,
        )
        for q in valid_qs:
            if len(collected) < target_count:
                collected.append(q)

    if not collected:
        raise ValueError(
            f"Unable to generate any valid form questions for topic '{topic}'."
        )

    if topic.strip().startswith("Spark Test - ") and not title.startswith("Spark Test - "):
        title = f"Spark Test - {title}"[:200]

    return FormSpec(
        title=title,
        description=description,
        collect_email=collect_email,
        quiz_mode=quiz_mode,
        questions=collected[:target_count],
    )


def render_form_spec_table(spec: FormSpec, console: Console) -> None:
    """Display generated FormSpec metadata and questions in a styled Rich table."""
    flags = [
        f"Questions: [bold]{len(spec.questions)}[/bold]",
        f"Quiz: [bold]{'Yes' if spec.quiz_mode else 'No'}[/bold]",
        f"Collect Email: [bold]{'Yes' if spec.collect_email else 'No'}[/bold]",
    ]
    console.print(
        Panel(
            f"[bold {CYAN}]{spec.title}[/]\n"
            f"[dim]{spec.description or '(no description)'}[/dim]\n"
            + "   |   ".join(flags),
            title=f"[bold {YELLOW}]⚡ Form Draft Preview[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )

    table = Table(
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", style=f"bold {CYAN}", width=3)
    table.add_column("Type", style=YELLOW, width=15)
    table.add_column("Question", style="white")
    table.add_column("Options / Correct", style=GREEN)
    table.add_column("Req", justify="center", width=4)
    if spec.quiz_mode:
        table.add_column("Pts", justify="right", width=4)

    for idx, q in enumerate(spec.questions, 1):
        opts_parts: list[str] = []
        for opt in q.options:
            if opt in q.correct_answers:
                opts_parts.append(f"[bold {GREEN}]✔ {opt}[/]")
            else:
                opts_parts.append(opt)
        opts_cell = "\n".join(opts_parts) if opts_parts else (
            ", ".join(q.correct_answers) if q.correct_answers else "-"
        )
        req_cell = "✔" if q.required else "-"
        row = [str(idx), q.type, q.text, opts_cell, req_cell]
        if spec.quiz_mode:
            row.append(str(q.points))
        table.add_row(*row)

    console.print(table)


def _open_spec_in_editor(spec: FormSpec, editor_cmd: Optional[str] = None) -> FormSpec:
    """Write ``spec`` as JSON to a temporary file, invoke ``$EDITOR``, and parse updated FormSpec."""
    editor = (editor_cmd or os.environ.get("EDITOR") or "nano").strip()
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="spark_form_", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(spec.model_dump_json(indent=2))
        tmp_path = Path(tmp.name)

    try:
        cmd_parts = shlex.split(editor) + [str(tmp_path)]
        subprocess.run(cmd_parts, check=False)
        edited_text = tmp_path.read_text(encoding="utf-8")
        raw_obj = json.loads(edited_text)
        edited_spec = FormSpec(**raw_obj)
        # Re-run validator rules over edited questions so invariants always hold
        cleaned = validate_and_filter_questions(
            [q.model_dump() for q in edited_spec.questions],
            quiz_mode=edited_spec.quiz_mode,
        )
        if not cleaned:
            raise ValueError("Edited form has no valid questions after validation.")
        return edited_spec.model_copy(update={"questions": cleaned[:30]})
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def approve_form_spec(
    spec: FormSpec,
    console: Optional[Console] = None,
    *,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    editor_fn: Optional[Callable[[FormSpec], FormSpec]] = None,
) -> tuple[bool, FormSpec]:
    """Show the FormSpec Rich table and prompt ``[y/n/edit]`` (edit opens JSON in $EDITOR)."""
    out_console = console or create_console()
    reader = input_fn or builtins.input
    edit_runner = editor_fn or _open_spec_in_editor
    current = spec

    while True:
        render_form_spec_table(current, out_console)
        if yes:
            return True, current

        try:
            ans = (reader("Approve form? [y/n/edit]: ") or "n").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False, current

        if ans in ("y", "yes"):
            return True, current
        if ans in ("n", "no"):
            return False, current
        if ans in ("e", "edit"):
            try:
                current = edit_runner(current)
            except Exception as exc:
                out_console.print(f"[{RED}]✘ Invalid edited FormSpec: {exc}[/]")
            continue
        return False, current


def save_form_spec_json(
    spec: FormSpec,
    filename: str = "form_spec.json",
    outputs_dir: Optional[Path] = None,
) -> Path:
    """Save validated ``FormSpec`` JSON to ``~/.spark/outputs/forms/<filename>``."""
    base_dir = (outputs_dir or get_outputs_dir()) / "forms"
    base_dir.mkdir(parents=True, exist_ok=True)
    target = base_dir / filename
    target.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return target
