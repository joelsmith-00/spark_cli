"""Safe sequential file-sending via Gmail Compose with strict confirmations, dedupe, and queue control (Stage 8G-2)."""

from __future__ import annotations

import asyncio
import builtins
import csv
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import _parse_dict_tolerantly
from spark_cli.browser.handoff import detect_blocker
from spark_cli.browser.session import BrowserSession
from spark_cli.classroom.downloader import is_executable_bytes, is_executable_filename
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.index.extract import is_excluded_path
from spark_cli.providers.base import BaseProvider
from spark_cli.queue.engine import (
    Job,
    JobQueue,
    QueueFatalError,
    create_queue,
    load_queue,
    register_queue_handler,
    run_queue,
)
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.safety.audit import is_stop_requested, log_audit_event
from spark_cli.safety.confirm import _UNATTENDED_APPROVED_KINDS
from spark_cli.safety.paths import check_path
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, ORANGE, PURPLE, RED, YELLOW, create_console

GMAIL_COMPOSE_URL = "https://mail.google.com/mail/u/0/?hl=en#compose"
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25 MB per email
DEFAULT_MAX_RECIPIENTS = 25
DEFAULT_PAUSE_RANGE: tuple[float, float] = (5.0, 10.0)
_ORIG_INPUT = builtins.input

_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)


class SendFilePlanItem(BaseModel):
    """Planned single outgoing email (one file or a validated bundle)."""

    index: int
    recipient: str
    cc: str = ""
    bcc: str = ""
    files: list[str] = Field(default_factory=list)
    total_size_bytes: int = 0
    sha256: str = ""
    subject: str
    body: str
    duplicate: bool = False
    skip_reason: str = ""

    @property
    def primary_file_label(self) -> str:
        if len(self.files) == 1:
            return Path(self.files[0]).name
        return f"{len(self.files)} files ({', '.join(Path(p).name for p in self.files[:3])}{'...' if len(self.files) > 3 else ''})"


@dataclass
class SendPlanSummary:
    """Validated plan + skipped metadata prior to user confirmation."""

    folder: Path
    items: list[SendFilePlanItem] = field(default_factory=list)
    skipped_files: list[tuple[str, str]] = field(default_factory=list)
    distinct_recipients: list[str] = field(default_factory=list)
    draft: bool = False
    bundle: bool = False


def assert_gmail_send_interactive(*, yolo: bool = False, config: Optional[SparkConfig] = None) -> None:
    """Refuse unattended, scheduled, replay, or --yolo invocations of gmail-send-files."""
    if _UNATTENDED_APPROVED_KINDS.get() is not None:
        log_audit_event(
            "gmail_send",
            "gmail_send_files",
            "DANGEROUS",
            "blocked",
            "Refused gmail-send-files inside strict unattended context.",
        )
        raise PermissionError(
            "gmail-send-files cannot run in unattended or scheduled mode."
        )
    if os.environ.get("SPARK_UNATTENDED", "").strip().lower() in ("1", "true", "yes"):
        log_audit_event(
            "gmail_send",
            "gmail_send_files",
            "DANGEROUS",
            "blocked",
            "Refused gmail-send-files while SPARK_UNATTENDED is set.",
        )
        raise PermissionError(
            "gmail-send-files cannot run while SPARK_UNATTENDED is enabled."
        )
    cfg = config or load_config()
    if yolo or cfg.safety_mode == "yolo":
        log_audit_event(
            "gmail_send",
            "gmail_send_files",
            "DANGEROUS",
            "blocked",
            "Refused gmail-send-files under --yolo / yolo safety mode.",
        )
        raise PermissionError(
            "gmail-send-files NEVER runs with --yolo; interactive typed confirmation is mandatory."
        )


def validate_recipient_email(raw: str) -> str:
    """Validate strict email syntax and disallow whitespace/CRLF injection."""
    cleaned = (raw or "").strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\0")):
        raise ValueError(f"Invalid recipient email address: {raw!r}")
    if not _EMAIL_RE.match(cleaned):
        raise ValueError(f"Invalid recipient email syntax: {cleaned!r}")
    return cleaned.lower()


def _validate_recipient_list(raw: Optional[str]) -> str:
    """Validate optional comma-separated recipient list (used for --cc / --bcc)."""
    if not raw or not str(raw).strip():
        return ""
    parts = [validate_recipient_email(part) for part in str(raw).split(",") if part.strip()]
    return ", ".join(parts)


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _bundle_sha256(file_hashes: list[tuple[str, str]]) -> str:
    """Compute deterministic SHA-256 across an ordered bundle of (filename, file_sha256)."""
    if len(file_hashes) == 1:
        return file_hashes[0][1]
    h = hashlib.sha256()
    for name, digest in sorted(file_hashes):
        h.update(f"{name}:{digest}\n".encode("utf-8"))
    return h.hexdigest()


def _sent_history_path() -> Path:
    return get_spark_home() / "outputs" / "mail" / "sent_history.json"


def _load_sent_history() -> dict[str, dict[str, Any]]:
    path = _sent_history_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _record_sent_history(digest: str, recipient: str, files: list[str]) -> None:
    path = _sent_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    history = _load_sent_history()
    key = f"{digest}:{recipient.lower()}"
    history[key] = {
        "sha256": digest,
        "recipient": recipient.lower(),
        "files": [Path(p).name for p in files],
        "sent_at": datetime.now().isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _is_already_sent(history: dict[str, dict[str, Any]], digest: str, recipient: str) -> bool:
    return f"{digest}:{recipient.lower()}" in history


def _load_recipient_map(map_path: Path, folder: Path, config: SparkConfig) -> dict[Path, str]:
    """Parse CSV mapping of `file -> recipient` strictly within allowlist and syntax checks."""
    check_path(map_path, mode="read")
    if not map_path.exists() or not map_path.is_file():
        raise FileNotFoundError(f"Recipient map CSV not found: {map_path}")

    mapping: dict[Path, str] = {}
    with map_path.open("r", encoding="utf-8-sig", newline="") as fh:
        sample = fh.read(2048)
        fh.seek(0)
        if not sample.strip():
            raise ValueError(f"Recipient map CSV is empty: {map_path}")
        reader = csv.DictReader(fh)
        if reader.fieldnames:
            norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
            file_col = norm_fields.get("file") or norm_fields.get("filename") or norm_fields.get("path")
            rec_col = norm_fields.get("recipient") or norm_fields.get("to") or norm_fields.get("email")
            if file_col and rec_col:
                for row in reader:
                    raw_f = (row.get(file_col) or "").strip()
                    raw_r = (row.get(rec_col) or "").strip()
                    if not raw_f:
                        continue
                    candidate = Path(raw_f)
                    if not candidate.is_absolute():
                        candidate = folder / raw_f
                    mapping[candidate.resolve()] = validate_recipient_email(raw_r)
                return mapping

        fh.seek(0)
        plain_reader = csv.reader(fh)
        for row in plain_reader:
            if not row or len(row) < 2:
                continue
            first = row[0].strip().lower()
            if first in ("file", "filename", "path") and row[1].strip().lower() in ("recipient", "to", "email"):
                continue
            raw_f = row[0].strip()
            raw_r = row[1].strip()
            if not raw_f:
                continue
            candidate = Path(raw_f)
            if not candidate.is_absolute():
                candidate = folder / raw_f
            mapping[candidate.resolve()] = validate_recipient_email(raw_r)

    if not mapping:
        raise ValueError(f"No valid file -> recipient rows found in {map_path}")
    return mapping


def _render_template(template: str, variables: dict[str, str]) -> str:
    rendered = template
    for k, v in variables.items():
        rendered = rendered.replace("{" + k + "}", v)
    return rendered


async def _polish_email_text(
    subject: str,
    body: str,
    *,
    recipient: str,
    filenames: list[str],
    provider: BaseProvider,
) -> tuple[str, str]:
    """Use local LLM to polish grammar without altering filenames, addresses, or facts."""
    schema = {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "body": {"type": "string"},
        },
        "required": ["subject", "body"],
    }
    prompt = (
        "Lightly tidy grammar in the email subject and body below. "
        "Keep ALL filenames, numbers, dates, and recipient names verbatim. "
        "Do not invent facts, commitments, or URLs.\n\n"
        f"Recipient: {recipient}\n"
        f"Filenames: {', '.join(filenames)}\n"
        f"Subject: {subject}\n"
        f"Body:\n{body}"
    )
    try:
        raw = await asyncio.to_thread(
            provider.chat_json,
            [{"role": "user", "content": prompt}],
            schema,
        )
        parsed = _parse_dict_tolerantly(raw)
        if isinstance(parsed, dict):
            new_subj = str(parsed.get("subject") or "").strip()
            new_body = str(parsed.get("body") or "").strip()
            if new_subj and new_body and all(name in (new_subj + "\n" + new_body) for name in filenames):
                return new_subj, new_body
    except Exception:
        pass
    return subject, body


async def plan_send_files_queue(
    folder: str | Path,
    *,
    to: Optional[str] = None,
    map_csv: Optional[str | Path] = None,
    cc: Optional[str] = None,
    bcc: Optional[str] = None,
    subject_template: Optional[str] = None,
    body_template: Optional[str] = None,
    bundle: bool = False,
    draft: bool = False,
    max_recipients: int = DEFAULT_MAX_RECIPIENTS,
    allow_resend: bool = False,
    polish: bool = False,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
) -> SendPlanSummary:
    """Validate folder, recipients, attachment sizes, executables, exclusions, and build outgoing plan."""
    cfg = config or load_config()
    folder_path = check_path(Path(folder).expanduser(), mode="read")
    if not folder_path.exists() or not folder_path.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {folder_path}")

    resolved_folder = folder_path.resolve()
    cc_clean = _validate_recipient_list(cc)
    bcc_clean = _validate_recipient_list(bcc)

    single_to: Optional[str] = validate_recipient_email(to) if (to and str(to).strip()) else None
    file_to_recipient: dict[Path, str] = {}
    map_resolved: Optional[Path] = None
    if map_csv:
        map_path = Path(map_csv).expanduser()
        map_resolved = map_path.resolve()
        file_to_recipient = _load_recipient_map(map_path, resolved_folder, cfg)

    if single_to is None and not file_to_recipient:
        raise ValueError("Provide either --to <address> or --map <map.csv> (Spark never invents recipients).")

    all_entries = sorted(resolved_folder.iterdir(), key=lambda p: p.name.lower())
    eligible: list[tuple[Path, int, str, str]] = []  # (path, size, sha256, recipient)
    skipped_files: list[tuple[str, str]] = []

    for fp in all_entries:
        if not fp.is_file():
            continue
        if map_resolved is not None and fp.resolve() == map_resolved:
            continue
        excluded, hidden = is_excluded_path(
            fp, root=resolved_folder, user_patterns=cfg.index_exclude
        )
        if fp.name.startswith(".") or excluded or hidden:
            skipped_files.append((fp.name, "hidden or excluded"))
            continue
        try:
            check_path(fp, mode="read")
        except PermissionError as path_reason:
            skipped_files.append((fp.name, f"access denied: {path_reason}"))
            continue
        if is_executable_filename(fp.name):
            skipped_files.append((fp.name, "executable filename blocked"))
            continue
        try:
            head = fp.read_bytes()[:4]
        except Exception as err:
            skipped_files.append((fp.name, f"unreadable: {err}"))
            continue
        if is_executable_bytes(head):
            skipped_files.append((fp.name, "executable magic bytes blocked"))
            continue

        size = fp.stat().st_size
        if size > MAX_ATTACHMENT_BYTES:
            raise ValueError(
                f"Attachment '{fp.name}' is {_format_size(size)}, exceeding Gmail's 25 MB per-mail limit."
            )

        rec = file_to_recipient.get(fp.resolve()) or single_to
        if not rec:
            skipped_files.append((fp.name, "not listed in --map CSV"))
            continue

        eligible.append((fp, size, _sha256_file(fp), rec))

    if not eligible:
        raise ValueError(
            f"No eligible files found in {resolved_folder} to {'draft' if draft else 'send'}."
        )

    distinct_recipients = sorted({rec for _, _, _, rec in eligible})
    effective_limit = max(1, int(max_recipients))
    if len(distinct_recipients) > effective_limit:
        raise ValueError(
            f"Refusing to send to {len(distinct_recipients)} distinct recipients "
            f"(limit {effective_limit}; pass --max-recipients N to override explicitly)."
        )

    history = _load_sent_history()
    subj_tpl = subject_template or (
        "Sending {count} files from {folder}" if bundle else "Sending file: {filename}"
    )
    body_tpl = body_template or (
        "Hello,\n\nPlease find the attached files ({count}, {size}):\n{files}\n\nRegards"
        if bundle
        else "Hello,\n\nPlease find attached {filename} ({size}).\n\nRegards"
    )

    items: list[SendFilePlanItem] = []
    if bundle:
        grouped: dict[str, list[tuple[Path, int, str]]] = {}
        for fp, size, digest, rec in eligible:
            grouped.setdefault(rec, []).append((fp, size, digest))

        for idx, (rec, group) in enumerate(grouped.items(), start=1):
            total_bytes = sum(s for _, s, _ in group)
            if total_bytes > MAX_ATTACHMENT_BYTES:
                raise ValueError(
                    f"Bundled attachments for {rec} total {_format_size(total_bytes)}, "
                    "exceeding the 25 MB per-mail limit."
                )
            bundle_digest = _bundle_sha256([(fp.name, dg) for fp, _, dg in group])
            file_list = [str(fp) for fp, _, _ in group]
            names_joined = ", ".join(fp.name for fp, _, _ in group)
            vars_map = {
                "filename": names_joined,
                "stem": group[0][0].stem,
                "ext": group[0][0].suffix,
                "size": _format_size(total_bytes),
                "recipient": rec,
                "folder": resolved_folder.name,
                "files": "\n".join(f"- {fp.name}" for fp, _, _ in group),
                "count": str(len(group)),
            }
            subj = _render_template(subj_tpl, vars_map)
            body = _render_template(body_tpl, vars_map)
            if polish and provider is not None:
                subj, body = await _polish_email_text(
                    subj, body, recipient=rec, filenames=[fp.name for fp, _, _ in group], provider=provider
                )
            dup = (not draft) and (not allow_resend) and _is_already_sent(history, bundle_digest, rec)
            items.append(
                SendFilePlanItem(
                    index=idx,
                    recipient=rec,
                    cc=cc_clean,
                    bcc=bcc_clean,
                    files=file_list,
                    total_size_bytes=total_bytes,
                    sha256=bundle_digest,
                    subject=subj,
                    body=body,
                    duplicate=dup,
                    skip_reason="already sent (use --allow-resend to resend)" if dup else "",
                )
            )
    else:
        for idx, (fp, size, digest, rec) in enumerate(eligible, start=1):
            vars_map = {
                "filename": fp.name,
                "stem": fp.stem,
                "ext": fp.suffix,
                "size": _format_size(size),
                "recipient": rec,
                "folder": resolved_folder.name,
                "files": fp.name,
                "count": "1",
            }
            subj = _render_template(subj_tpl, vars_map)
            body = _render_template(body_tpl, vars_map)
            if polish and provider is not None:
                subj, body = await _polish_email_text(
                    subj, body, recipient=rec, filenames=[fp.name], provider=provider
                )
            dup = (not draft) and (not allow_resend) and _is_already_sent(history, digest, rec)
            items.append(
                SendFilePlanItem(
                    index=idx,
                    recipient=rec,
                    cc=cc_clean,
                    bcc=bcc_clean,
                    files=[str(fp)],
                    total_size_bytes=size,
                    sha256=digest,
                    subject=subj,
                    body=body,
                    duplicate=dup,
                    skip_reason="already sent (use --allow-resend to resend)" if dup else "",
                )
            )

    return SendPlanSummary(
        folder=resolved_folder,
        items=items,
        skipped_files=skipped_files,
        distinct_recipients=distinct_recipients,
        draft=draft,
        bundle=bundle,
    )


def render_send_preview(plan: SendPlanSummary, console: Console) -> None:
    """Display preview table of all planned emails and any pre-skipped files."""
    table = Table(
        title=f"Gmail {'Draft' if plan.draft else 'Send'} Preview ({plan.folder.name})",
        box=box.ROUNDED,
        header_style=f"bold {CYAN}",
        border_style=PURPLE,
    )
    table.add_column("#", justify="right", width=3)
    table.add_column("File")
    table.add_column("Size", justify="right")
    table.add_column("Recipient")
    table.add_column("Subject")
    table.add_column("Body preview")
    table.add_column("Status")

    for item in plan.items:
        first_lines = " / ".join(line.strip() for line in item.body.splitlines() if line.strip())[:70]
        status_txt = f"[{YELLOW}]DUPLICATE SKIP[/]" if item.duplicate else f"[{GREEN}]Ready[/]"
        table.add_row(
            str(item.index),
            item.primary_file_label,
            _format_size(item.total_size_bytes),
            item.recipient,
            item.subject[:50],
            first_lines,
            status_txt,
        )
    console.print(table)

    if plan.skipped_files:
        console.print(
            Panel(
                "\n".join(f"• {name}: {why}" for name, why in plan.skipped_files),
                title=f"[bold {YELLOW}]Skipped files[/]",
                border_style=YELLOW,
                padding=(0, 2),
            )
        )


def prompt_typed_count_confirmation(
    count: int,
    *,
    draft: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> bool:
    """Prompt 'Send N emails? type the number N to confirm' and verify exact match."""
    ui = console or create_console()
    ask = input_fn or _ORIG_INPUT
    action_word = "Save" if draft else "Send"
    noun = f"{count} draft email{'s' if count != 1 else ''}" if draft else f"{count} email{'s' if count != 1 else ''}"
    ui.print(
        Panel(
            f"[bold {RED}]⚠ DANGEROUS ACTION[/]\n"
            f"You are about to {action_word.lower()} [bold]{noun}[/].\n"
            f"Type the exact number [bold {CYAN}]{count}[/] to confirm, or anything else to cancel.",
            border_style=RED,
            padding=(0, 2),
        )
    )
    try:
        answer = ask(f"{action_word} {noun}? type the number {count} to confirm: ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer == str(count)


def _save_mail_result_csv(rows: list[tuple[str, str, str]]) -> Path:
    """Persist `(file, recipient, status)` CSV without any mail content to ~/.spark/outputs/mail/<date>.csv."""
    ensure_spark_home()
    out_dir = get_spark_home() / "outputs" / "mail"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{date.today().isoformat()}.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["file", "recipient", "status"])
        for file_label, recipient, status in rows:
            writer.writerow([file_label, recipient, status])
    return csv_path


def _check_fatal_gmail_text(text: str) -> Optional[str]:
    low = (text or "").lower()
    if any(
        tok in low
        for tok in (
            "reached a limit for sending mail",
            "daily sending limit",
            "limit for sending mail",
            "sending limit exceeded",
            "too many messages",
        )
    ):
        return "Gmail daily sending limit reached — stopping queue immediately."
    if any(
        tok in low
        for tok in (
            "couldn't send",
            "could not send",
            "message couldn't be sent",
            "message could not be sent",
            "message was not sent",
        )
    ):
        return f"Gmail reported a send failure ({text.strip()[:120]}) — stopping queue immediately."
    if any(
        tok in low
        for tok in (
            "verify you are human",
            "complete the captcha",
            "unusual traffic",
            "g-recaptcha",
        )
    ):
        return "CAPTCHA / human verification detected — stopping mail queue immediately."
    return None


async def _fill_and_verify_compose(
    page: Any,
    item: SendFilePlanItem,
    *,
    draft: bool,
    compose_url: str,
) -> dict[str, Any]:
    """Open Gmail compose, attach files, read back all compose fields to verify, then click Send or Save Draft."""
    await page.goto(compose_url, wait_until="domcontentloaded")
    await asyncio.sleep(0.15)

    # Check if we landed on inbox rather than direct compose view; click Compose if so.
    to_loc = page.locator('input[name="to"], input[aria-label="To recipients"]').first
    if await to_loc.count() == 0:
        compose_btn = page.locator(
            'a[role="button"]:has-text("Compose"), div[role="button"]:has-text("Compose"), button:has-text("Compose")'
        ).first
        if await compose_btn.count() > 0:
            await compose_btn.click()
            await asyncio.sleep(0.15)

    blocker = await detect_blocker(page)
    if blocker == "captcha":
        raise QueueFatalError("CAPTCHA / human verification detected — stopping mail queue immediately.")
    if blocker in ("login", "2fa"):
        raise QueueFatalError(
            f"Gmail requires interactive sign-in ({blocker}) — run `spark login google` first."
        )

    body_text_initial = await page.inner_text("body")
    fatal_initial = _check_fatal_gmail_text(body_text_initial)
    if fatal_initial:
        raise QueueFatalError(fatal_initial)

    to_input = page.locator('input[name="to"], input[aria-label="To recipients"]').first
    if await to_input.count() == 0:
        raise RuntimeError("Gmail Compose 'To' field was not found.")
    await to_input.fill(item.recipient)

    if item.cc:
        cc_input = page.locator('input[name="cc"], input[aria-label="CC"]').first
        if await cc_input.count() == 0:
            raise RuntimeError("Gmail Compose 'CC' field was not found.")
        await cc_input.fill(item.cc)

    if item.bcc:
        bcc_input = page.locator('input[name="bcc"], input[aria-label="BCC"]').first
        if await bcc_input.count() == 0:
            raise RuntimeError("Gmail Compose 'BCC' field was not found.")
        await bcc_input.fill(item.bcc)

    subj_input = page.locator('input[name="subjectbox"], input[aria-label="Subject"]').first
    if await subj_input.count() == 0:
        raise RuntimeError("Gmail Compose 'Subject' field was not found.")
    await subj_input.fill(item.subject)

    msg_box = page.locator(
        '#msg-body, div[role="textbox"][aria-label="Message Body"], div[aria-label="Message Body"]'
    ).first
    if await msg_box.count() == 0:
        raise RuntimeError("Gmail Compose 'Message Body' textbox was not found.")
    await msg_box.click()
    await msg_box.fill(item.body)

    attach_input = page.locator('#attach-input, input[type="file"][name="Filedata"], input[type="file"]').first
    if await attach_input.count() == 0:
        raise RuntimeError("Gmail Compose attachment file input was not found.")
    await attach_input.set_input_files(item.files)
    await asyncio.sleep(0.15)

    # Read back all compose fields BEFORE clicking Send / Save Draft!
    actual_to = (await to_input.input_value()).strip().lower()
    if actual_to != item.recipient.lower():
        raise RuntimeError(
            f"Compose verification failed for To: expected {item.recipient!r}, got {actual_to!r}"
        )

    if item.cc:
        actual_cc = (await page.locator('input[name="cc"], input[aria-label="CC"]').first.input_value()).strip().lower()
        if actual_cc != item.cc.lower():
            raise RuntimeError(f"Compose verification failed for CC: expected {item.cc!r}, got {actual_cc!r}")

    if item.bcc:
        actual_bcc = (await page.locator('input[name="bcc"], input[aria-label="BCC"]').first.input_value()).strip().lower()
        if actual_bcc != item.bcc.lower():
            raise RuntimeError(f"Compose verification failed for BCC: expected {item.bcc!r}, got {actual_bcc!r}")

    actual_subj = (await subj_input.input_value()).strip()
    if actual_subj != item.subject.strip():
        raise RuntimeError(
            f"Compose verification failed for Subject: expected {item.subject!r}, got {actual_subj!r}"
        )

    actual_body = " ".join((await msg_box.inner_text()).split())
    expected_body = " ".join(item.body.split())
    if actual_body != expected_body:
        raise RuntimeError(
            f"Compose verification failed for Message Body: expected {expected_body[:60]!r}, got {actual_body[:60]!r}"
        )

    attached_names: list[str] = []
    attached_el = page.locator("#attached-list").first
    if await attached_el.count() > 0:
        raw_attr = await attached_el.get_attribute("data-attached-files") or ""
        if raw_attr:
            attached_names = [p.strip() for p in raw_attr.split(",") if p.strip()]
        else:
            attached_names = [await attached_el.inner_text()]
    else:
        attached_names = await page.evaluate(
            "() => Array.from(document.querySelector('input[type=\"file\"]')?.files || []).map(f => f.name)"
        )

    expected_names = [Path(p).name for p in item.files]
    attached_joined = " ".join(attached_names)
    for expected_name in expected_names:
        if expected_name not in attached_joined and expected_name not in attached_names:
            raise RuntimeError(
                f"Compose verification failed for attachment {expected_name!r}: found {attached_names!r}"
            )

    # Audit log every send attempt at DANGEROUS level (no mail content logged)
    log_audit_event(
        "gmail_send",
        f"{'draft' if draft else 'send'}({item.recipient})",
        "DANGEROUS",
        "allowed",
        f"Verified compose fields for {len(item.files)} file(s): {', '.join(expected_names)}",
    )

    if draft:
        btn = page.locator(
            'button#draft-btn, button[aria-label*="Save & close"], button:has-text("Save Draft")'
        ).first
    else:
        btn = page.locator('button#send-btn, button[aria-label="Send"], button:has-text("Send")').first
    if await btn.count() == 0:
        raise RuntimeError(f"Compose action button ({'Save Draft' if draft else 'Send'}) not found.")
    await btn.click()

    expected_status = "Draft saved" if draft else "Message sent"
    status_text = ""
    status_loc = page.locator("#compose-status, [role='alert']").first
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        post_blocker = await detect_blocker(page)
        if post_blocker == "captcha":
            raise QueueFatalError("CAPTCHA detected after clicking Send — stopping mail queue immediately.")
        if await status_loc.count() > 0:
            status_text = (await status_loc.inner_text()).strip()
        else:
            status_text = ""
        body_now = await page.inner_text("body")
        combined = f"{status_text}\n{body_now}"
        fatal = _check_fatal_gmail_text(combined)
        if fatal:
            raise QueueFatalError(fatal)
        if expected_status.lower() in combined.lower():
            return {
                "recipient": item.recipient,
                "files": item.files,
                "sha256": item.sha256,
                "status": "drafted" if draft else "sent",
                "confirmation": expected_status,
            }
        await asyncio.sleep(0.15)

    raise RuntimeError(
        f"Timed out waiting for Gmail confirmation '{expected_status}' (status='{status_text[:80]}')."
    )


async def _execute_send_queue(
    queue: JobQueue,
    *,
    session: BrowserSession,
    compose_url: str,
    pause_range: tuple[float, float] = DEFAULT_PAUSE_RANGE,
    console: Optional[Console] = None,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
) -> tuple[JobQueue, Optional[Path]]:
    ui = console or create_console()
    draft = bool(queue.meta.get("draft", False))
    allow_resend = bool(queue.meta.get("allow_resend", False))
    csv_rows: list[tuple[str, str, str]] = []
    sent_count = 0

    async def worker(job: Job, q: JobQueue) -> dict[str, Any]:
        nonlocal sent_count
        item = SendFilePlanItem.model_validate(job.payload["item"])
        # Re-check allowlist and STOP safety right before sending
        if is_stop_requested():
            raise QueueFatalError("Kill switch (~/.spark/STOP) active — stopping mail queue.")
        for fp_str in item.files:
            fp = Path(fp_str)
            try:
                check_path(fp, mode="read")
            except PermissionError as reason:
                raise QueueFatalError(f"Path access denied during send: {reason}") from reason
            if not fp.exists():
                raise RuntimeError(f"Attachment missing on disk: {fp}")
            if is_executable_filename(fp.name) or is_executable_bytes(fp.read_bytes()[:4]):
                raise QueueFatalError(f"Executable blocked during send: {fp.name}")

        if sent_count > 0:
            lo, hi = pause_range
            delay = random.uniform(lo, hi) if hi > lo else lo
            if delay > 0:
                await sleep_fn(delay)

        page = await session.new_tab()
        try:
            res = await _fill_and_verify_compose(page, item, draft=draft, compose_url=compose_url)
            if not draft:
                _record_sent_history(item.sha256, item.recipient, item.files)
            sent_count += 1
            csv_rows.append((item.primary_file_label, item.recipient, res["status"]))
            ui.print(
                f"  [{GREEN}]✓[/] {res['confirmation']}: [bold]{item.primary_file_label}[/] → {item.recipient}"
            )
            return res
        finally:
            try:
                await page.close()
            except Exception:
                pass

    finished = await run_queue(queue.queue_id, worker, sleep_fn=sleep_fn)

    # Record skipped duplicates and failures in result CSV (without mail content)
    for skipped_entry in queue.meta.get("skipped_duplicates", []):
        csv_rows.append(
            (
                str(skipped_entry.get("file", "")),
                str(skipped_entry.get("recipient", "")),
                "skipped_duplicate",
            )
        )
    for job in finished.jobs:
        if job.status == "failed":
            item_data = job.payload.get("item", {})
            files = item_data.get("files", [])
            label = Path(files[0]).name if files else job.id
            csv_rows.append((label, str(item_data.get("recipient", "")), f"failed: {job.error or 'error'}"))

    csv_path = _save_mail_result_csv(csv_rows) if csv_rows else None
    return finished, csv_path


async def send_files_via_gmail(
    folder: str | Path,
    *,
    session: Optional[BrowserSession] = None,
    to: Optional[str] = None,
    map_csv: Optional[str | Path] = None,
    cc: Optional[str] = None,
    bcc: Optional[str] = None,
    subject_template: Optional[str] = None,
    body_template: Optional[str] = None,
    bundle: bool = False,
    draft: bool = False,
    dry_run: bool = False,
    max_recipients: int = DEFAULT_MAX_RECIPIENTS,
    allow_resend: bool = False,
    polish: bool = False,
    yolo: bool = False,
    compose_url: str = GMAIL_COMPOSE_URL,
    pause_range: tuple[float, float] = DEFAULT_PAUSE_RANGE,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
) -> dict[str, Any]:
    """Validate, preview, require typed-number confirmation, and send/draft files one by one via Gmail."""
    cfg = config or load_config()
    ui = console or create_console()

    assert_gmail_send_interactive(yolo=yolo, config=cfg)

    plan = await plan_send_files_queue(
        folder,
        to=to,
        map_csv=map_csv,
        cc=cc,
        bcc=bcc,
        subject_template=subject_template,
        body_template=body_template,
        bundle=bundle,
        draft=draft,
        max_recipients=max_recipients,
        allow_resend=allow_resend,
        polish=polish,
        provider=provider,
        config=cfg,
    )
    render_send_preview(plan, ui)

    ready_items = [it for it in plan.items if not it.duplicate]
    dup_items = [it for it in plan.items if it.duplicate]

    if dry_run:
        log_audit_event(
            "gmail_send",
            f"dry_run({plan.folder})",
            "SAFE",
            "allowed",
            f"Previewed {len(ready_items)} mail(s) ({len(dup_items)} skipped as duplicates); dry-run sent 0 mails.",
        )
        ui.print(f"[{YELLOW}]Dry run complete: 0 emails sent ({len(ready_items)} ready, {len(dup_items)} duplicate skipped).[/]")
        return {
            "dry_run": True,
            "sent": 0,
            "drafted": 0,
            "failed": 0,
            "skipped_duplicates": len(dup_items),
            "ready": len(ready_items),
            "plan": plan,
            "queue": None,
            "csv_path": None,
        }

    if not ready_items:
        csv_path = _save_mail_result_csv(
            [(it.primary_file_label, it.recipient, "skipped_duplicate") for it in dup_items]
        )
        ui.print(
            f"[{YELLOW}]All {len(dup_items)} matching mail(s) were already sent previously (pass --allow-resend to resend).[/]"
        )
        return {
            "dry_run": False,
            "sent": 0,
            "drafted": 0,
            "failed": 0,
            "skipped_duplicates": len(dup_items),
            "ready": 0,
            "plan": plan,
            "queue": None,
            "csv_path": str(csv_path) if csv_path else None,
        }

    confirmed = prompt_typed_count_confirmation(
        len(ready_items),
        draft=draft,
        console=ui,
        input_fn=input_fn,
    )
    if not confirmed:
        log_audit_event(
            "gmail_send",
            f"cancelled({plan.folder})",
            "DANGEROUS",
            "cancelled",
            "Typed confirmation did not match count; cancelled before opening compose.",
        )
        raise RuntimeError("Send cancelled: typed confirmation did not match email count.")

    jobs = [
        Job(
            id=f"mail-{it.index:03d}",
            kind="gmail_send_files",
            payload={
                "title": f"{it.primary_file_label} -> {it.recipient}",
                "item": it.model_dump(),
            },
        )
        for it in ready_items
    ]
    queue = create_queue(
        jobs,
        name=f"gmail-send-{plan.folder.name}",
        kind="gmail_send_files",
        meta={
            "folder": str(plan.folder),
            "draft": draft,
            "allow_resend": allow_resend,
            "compose_url": compose_url,
            "item_label": "draft" if draft else "mail",
            "skipped_duplicates": [
                {"file": it.primary_file_label, "recipient": it.recipient} for it in dup_items
            ],
        },
        max_retries=0,
        stop_after_consecutive_failures=2,
        job_timeout_s=120.0,
    )

    if session is None:
        raise ValueError("A live BrowserSession is required unless --dry-run is set.")

    finished, csv_path = await _execute_send_queue(
        queue,
        session=session,
        compose_url=compose_url,
        pause_range=pause_range,
        console=ui,
        sleep_fn=sleep_fn,
    )
    counts = finished.counts()
    return {
        "dry_run": False,
        "sent": counts["done"] if not draft else 0,
        "drafted": counts["done"] if draft else 0,
        "failed": counts["failed"],
        "skipped_duplicates": len(dup_items),
        "ready": len(ready_items),
        "plan": plan,
        "queue": finished,
        "stop_reason": finished.stop_reason,
        "csv_path": str(csv_path) if csv_path else None,
    }


async def resume_send_files_queue(
    queue_id: str,
    *,
    session: BrowserSession,
    pause_range: tuple[float, float] = DEFAULT_PAUSE_RANGE,
    yolo: bool = False,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
) -> JobQueue:
    """Resume an interrupted gmail_send_files queue with mandatory interactive typed confirmation."""
    assert_gmail_send_interactive(yolo=yolo)
    q = load_queue(queue_id)
    pending_count = sum(1 for j in q.jobs if j.status in ("pending", "running"))
    if pending_count == 0:
        return q
    draft = bool(q.meta.get("draft", False))
    if not prompt_typed_count_confirmation(pending_count, draft=draft, console=console, input_fn=input_fn):
        raise RuntimeError("Resume cancelled: typed confirmation did not match pending email count.")
    compose_url = str(q.meta.get("compose_url") or GMAIL_COMPOSE_URL)
    finished, _csv = await _execute_send_queue(
        q,
        session=session,
        compose_url=compose_url,
        pause_range=pause_range,
        console=console,
        sleep_fn=sleep_fn,
    )
    return finished


async def _resume_send_files_handler(
    queue: JobQueue,
    *,
    console: Optional[Console] = None,
    headless: Optional[bool] = None,
    yolo: bool = False,
    **_kwargs: Any,
) -> JobQueue:
    assert_gmail_send_interactive(yolo=yolo)
    cfg = load_config()
    async with BrowserSession(
        profile=cfg.profile,
        headless=cfg.headless if headless is None else headless,
        downloads_dir=cfg.downloads_dir,
        config=cfg,
    ) as sess:
        return await resume_send_files_queue(queue.queue_id, session=sess, yolo=yolo, console=console)


register_queue_handler("gmail_send_files", _resume_send_files_handler)


class GmailSendFilesRecipe(Recipe):
    """Built-in Stage 8G-2 recipe for sequentially emailing files via Gmail with strict confirmation."""

    name = "gmail-send-files"
    description = "Send files via Gmail one by one (or bundled) with typed confirmation and dedupe"
    keywords = ["gmail", "send", "mail", "email", "attach", "send-files", "dispatch"]
    inputs = [
        RecipeInput(name="folder", type="path", description="Allowlisted folder containing files to send", required=True),
        RecipeInput(name="to", type="str", description="Recipient email address (--to)", default=None, required=False),
        RecipeInput(name="map", type="path", description="Optional CSV mapping file -> recipient", default=None, required=False),
        RecipeInput(name="cc", type="str", description="Optional CC email address", default="", required=False),
        RecipeInput(name="bcc", type="str", description="Optional BCC email address", default="", required=False),
        RecipeInput(name="subject_template", type="str", description="Optional Subject template", default=None, required=False),
        RecipeInput(name="body_template", type="str", description="Optional Body template", default=None, required=False),
        RecipeInput(name="bundle", type="bool", description="Bundle files into one mail per recipient", default=False, required=False),
        RecipeInput(name="draft", type="bool", description="Save as Gmail Draft instead of sending", default=False, required=False),
        RecipeInput(name="dry_run", type="bool", description="Preview without sending", default=False, required=False),
        RecipeInput(name="polish", type="bool", description="Tidy subject/body grammar locally before preview", default=False, required=False),
        RecipeInput(name="allow_resend", type="bool", description="Allow resending identical file+recipient pairs", default=False, required=False),
        RecipeInput(name="max_recipients", type="int", description="Safety cap on distinct recipients", default=DEFAULT_MAX_RECIPIENTS, required=False),
        RecipeInput(name="url", type="str", description="Gmail compose URL", default=GMAIL_COMPOSE_URL, required=False),
    ]

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        return [
            "Validate folder, recipients, file sizes & exclusions",
            "Preview emails & verify typed count confirmation",
            "Compose, verify fields & dispatch one by one",
            "Write redacted CSV log & dedupe records",
        ]

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        assert_gmail_send_interactive()
        plan = await plan_send_files_queue(
            inputs["folder"],
            to=inputs.get("to"),
            map_csv=inputs.get("map"),
            cc=inputs.get("cc"),
            bcc=inputs.get("bcc"),
            subject_template=inputs.get("subject_template"),
            body_template=inputs.get("body_template"),
            bundle=bool(inputs.get("bundle", False)),
            draft=bool(inputs.get("draft", False)),
            max_recipients=int(inputs.get("max_recipients", DEFAULT_MAX_RECIPIENTS)),
            allow_resend=bool(inputs.get("allow_resend", False)),
            polish=bool(inputs.get("polish", False)),
            provider=provider,
        )
        return {
            "folder": str(plan.folder),
            "to": inputs.get("to"),
            "map": inputs.get("map"),
            "cc": inputs.get("cc"),
            "bcc": inputs.get("bcc"),
            "subject_template": inputs.get("subject_template"),
            "body_template": inputs.get("body_template"),
            "bundle": bool(inputs.get("bundle", False)),
            "draft": bool(inputs.get("draft", False)),
            "dry_run": bool(inputs.get("dry_run", False)),
            "polish": bool(inputs.get("polish", False)),
            "allow_resend": bool(inputs.get("allow_resend", False)),
            "max_recipients": int(inputs.get("max_recipients", DEFAULT_MAX_RECIPIENTS)),
            "url": inputs.get("url") or GMAIL_COMPOSE_URL,
            "ready_count": sum(1 for it in plan.items if not it.duplicate),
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
        ctx = context or {}
        yolo_flag = bool(ctx.get("yolo", False))
        t0 = time.monotonic()
        res = await send_files_via_gmail(
            spec["folder"],
            session=session,
            to=spec.get("to"),
            map_csv=spec.get("map"),
            cc=spec.get("cc"),
            bcc=spec.get("bcc"),
            subject_template=spec.get("subject_template"),
            body_template=spec.get("body_template"),
            bundle=bool(spec.get("bundle", False)),
            draft=bool(spec.get("draft", False)),
            dry_run=bool(spec.get("dry_run", False)),
            max_recipients=int(spec.get("max_recipients", DEFAULT_MAX_RECIPIENTS)),
            allow_resend=bool(spec.get("allow_resend", False)),
            polish=bool(spec.get("polish", False)),
            yolo=yolo_flag,
            compose_url=str(spec.get("url") or GMAIL_COMPOSE_URL),
            provider=provider,
            config=config,
            console=ui,
        )
        queue_obj: Optional[JobQueue] = res.get("queue")
        csv_path = res.get("csv_path")
        ok = bool(res.get("dry_run") or (res.get("failed", 0) == 0 and (queue_obj is None or queue_obj.status != "stopped")))
        return RecipeResult(
            success=ok,
            recipe_name=self.name,
            message=(
                f"Dry run previewed {res['ready']} mail(s)"
                if res.get("dry_run")
                else f"Sent={res['sent']}, Drafted={res['drafted']}, Failed={res['failed']}, SkippedDup={res['skipped_duplicates']}"
            ),
            outputs={
                "sent": res["sent"],
                "drafted": res["drafted"],
                "failed": res["failed"],
                "skipped_duplicates": res["skipped_duplicates"],
                "queue_id": queue_obj.queue_id if queue_obj else "",
                "stop_reason": res.get("stop_reason") or "",
                "csv_path": csv_path or "",
            },
            files=[csv_path] if csv_path else [],
            steps_run=4,
            duration_s=round(time.monotonic() - t0, 3),
        )
