"""Stage 14B real-UI acceptance suite (`spark accept`) driving the interactive PTY session."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import time
from typing import Any, Callable, Optional

from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.cleanup import list_created_items
from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.paths import (
    add_allowed_root,
    get_access_toml_path,
    list_allowed_roots,
    remove_allowed_root,
)
from spark_cli.safety.secrets import redact_secrets
from spark_cli.ui.theme import CYAN, GREEN, ORANGE, PURPLE, RED, YELLOW, create_console

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

ALL_ACCEPT_FEATURES: tuple[str, ...] = (
    "google-form",
    "google-doc",
    "classroom",
    "gmail-read",
    "file-index",
    "office",
    "youtube-preview",
    "chat",
    "bg-jobs",
    "agent-mock",
)

LIVE_FEATURES: frozenset[str] = frozenset({"google-form", "google-doc", "classroom", "gmail-read"})


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text or "")


def _spark_subprocess_cmd(*args: str) -> list[str]:
    cand = Path(sys.executable).parent / "spark"
    if cand.is_file():
        return [str(cand), *args]
    return [sys.executable, "-m", "spark_cli.main", *args]


@dataclass
class AcceptWorkspace:
    """Isolated artifacts & mock server state for one acceptance run."""

    root: Path
    mock_url: str
    mock_server: Optional[LocalTestServer] = None
    files: dict[str, Path] = field(default_factory=dict)
    dirs: dict[str, Path] = field(default_factory=dict)
    live_mode: bool = False
    started_at: float = field(default_factory=time.time)
    added_roots: list[str] = field(default_factory=list)

    def cleanup_allowed_roots(self) -> None:
        """Remove any temporary roots added for this acceptance sandbox."""
        for root in reversed(list(self.added_roots)):
            try:
                remove_allowed_root(root)
            except Exception:
                pass
        self.added_roots.clear()


@dataclass
class AcceptCase:
    """Single acceptance prompt specification + artifact-level verifier."""

    feature: str
    id: str
    description: str
    build_turns: Callable[[AcceptWorkspace], list[str]]
    verify: Callable[[AcceptWorkspace, str, int], tuple[bool, str, str]]
    is_live: bool = False
    timeout_s: float = 180.0
    scripted_answers: dict[str, str] = field(default_factory=dict)
    wait_until: Optional[Callable[[], bool]] = None


@dataclass
class AcceptCaseResult:
    """Aggregated outcome across `--repeat N` iterations of one prompt case."""

    feature: str
    prompt_preview: str
    passes: int
    total: int
    failing_step: str = ""
    reason: str = ""
    is_live: bool = False


def build_accept_sandbox(root: Path, mock_url: str, *, live_mode: bool = False, mock_server: Any = None) -> AcceptWorkspace:
    """Create allowlisted temp fixtures (files, PDFs, DOCX, PPTX, templates, videos) for acceptance tests."""
    root.mkdir(parents=True, exist_ok=True)
    ws = AcceptWorkspace(root=root, mock_url=mock_url.rstrip("/"), mock_server=mock_server, live_mode=live_mode)

    idx_dir = root / "indexed_docs"
    dl_dir = root / "downloads"
    office_dir = root / "office_work"
    vid_dir = root / "videos"
    letters_dir = root / "letters"
    existing_roots = {str(Path(r).expanduser().resolve()) for r in list_allowed_roots()}
    for d in (idx_dir, dl_dir, office_dir, vid_dir, letters_dir, root):
        d.mkdir(parents=True, exist_ok=True)
        resolved_d = str(d.expanduser().resolve())
        if resolved_d not in existing_roots:
            add_allowed_root(resolved_d)
            existing_roots.add(resolved_d)
            ws.added_roots.append(resolved_d)

    # 1. Indexed docs + duplicate pair + recent download
    plan_f = idx_dir / "quarterly_plan_14b.txt"
    plan_f.write_text("Q4 acceptance plan: milestones verified offline.", encoding="utf-8")
    notes_f = idx_dir / "research_notes_14b.txt"
    notes_f.write_text("Astronomy log: quantum_nebula_774 was observed cleanly.", encoding="utf-8")
    dup_a = idx_dir / "copy_alpha.txt"
    dup_b = idx_dir / "copy_beta.txt"
    dup_a.write_text("Exact duplicate acceptance content payload 14b.", encoding="utf-8")
    dup_b.write_text("Exact duplicate acceptance content payload 14b.", encoding="utf-8")
    recent_dl = dl_dir / "recent_download_14b.txt"
    recent_dl.write_text("Freshly downloaded file today.", encoding="utf-8")

    # 2. Fake PDFs + sample DOCX + PPTX template + reference template (pure-Python text PDFs, no external deps)
    def _make_pdf(path: Path, lines: list[str]) -> None:
        stream_cmds = ["BT", "/F1 12 Tf", "72 740 Td"]
        for idx, ln in enumerate(lines):
            esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if idx > 0:
                stream_cmds.append("0 -18 Td")
            stream_cmds.append(f"({esc}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            f"5 0 obj << /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n",
        ]
        out_buf = bytearray(b"%PDF-1.4\n")
        offsets: list[int] = [0]
        for o in objs:
            offsets.append(len(out_buf))
            out_buf.extend(o)
        xref_pos = len(out_buf)
        out_buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out_buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out_buf.extend(
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        path.write_bytes(bytes(out_buf))

    pdf1 = office_dir / "part1.pdf"
    pdf2 = office_dir / "part2.pdf"
    sample_pdf = idx_dir / "planted_summary_14b.pdf"
    _make_pdf(pdf1, ["Part One", "Alpha section page 1"])
    _make_pdf(pdf2, ["Part Two", "Beta section page 2"])
    _make_pdf(
        sample_pdf,
        [
            "Quarterly Solar Output Report",
            "Total plant capacity reached 420 MW across northern grids.",
            "Maintenance completed with zero unplanned downtime.",
        ],
    )

    sample_docx = office_dir / "memo_src.docx"
    d_src = Document()
    d_src.add_heading("Project Memo", level=1)
    d_src.add_paragraph("All offline acceptance checks use synthetic documents.")
    d_src.save(str(sample_docx))

    ref_docx = office_dir / "ref_template.docx"
    d_ref = Document()
    d_ref.add_paragraph("Reference Sample Title", style="Title")
    d_ref.add_paragraph("1. Introduction", style="Heading 1")
    d_ref.add_paragraph("Reference boilerplate sentence never to copy.")
    d_ref.add_paragraph("2. Conclusion", style="Heading 1")
    d_ref.add_paragraph("More reference text.")
    d_ref.save(str(ref_docx))

    content_txt = office_dir / "paper_notes.txt"
    content_txt.write_text(
        "Title: Automated Acceptance Verification\n"
        "Abstract: Local checks verify workflow outputs deterministically.\n"
        "Introduction:\nSynthetic benchmarks confirm artifact integrity across stages.\n"
        "Conclusion:\nVerification completes reliably without external leakage.\n",
        encoding="utf-8",
    )

    tpl_pptx = office_dir / "deck_template.pptx"
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[0])
    s1.shapes.title.text = "Placeholder Deck Title"
    s2 = prs.slides.add_slide(prs.slide_layouts[1])
    s2.shapes.title.text = "Placeholder Section"
    s2.placeholders[1].text = "Template body placeholder."
    prs.save(str(tpl_pptx))

    tpl_notes = office_dir / "deck_notes.txt"
    tpl_notes.write_text("Slide 1: Offline Acceptance Suite\nSlide 2: Deterministic Checks Passed\n", encoding="utf-8")

    # 3. Fake video files for youtube-preview
    (vid_dir / "demo_clip_14b.mp4").write_bytes(b"FAKE_MP4_HEADER_ACCEPTANCE_TEST")

    # Build local file index over idx_dir & dl_dir
    from spark_cli.index.scanner import build_index

    build_index([idx_dir, dl_dir])

    ws.dirs = {
        "index": idx_dir,
        "downloads": dl_dir,
        "office": office_dir,
        "videos": vid_dir,
        "letters": letters_dir,
    }
    ws.files = {
        "plan": plan_f,
        "notes": notes_f,
        "recent_dl": recent_dl,
        "sample_pdf": sample_pdf,
        "pdf1": pdf1,
        "pdf2": pdf2,
        "sample_docx": sample_docx,
        "ref_docx": ref_docx,
        "content_txt": content_txt,
        "tpl_pptx": tpl_pptx,
        "tpl_notes": tpl_notes,
        "ppt_out": office_dir / "slides_out.pptx",
        "merged_pdf": office_dir / "merged_out.pdf",
        "filled_pptx": office_dir / "filled_out.pptx",
        "ref_out_docx": office_dir / "ref_out.docx",
    }
    return ws


def _detect_failing_step_and_reason(clean_out: str, rc: int) -> tuple[str, str]:
    """Parse concise failing step name and error reason from captured PTY output."""
    m_step = re.search(r"Step\s+\d+/\d+\s+failed:\s*([^\n—-]+)[—-]\s*([^\n]+)", clean_out)
    if m_step:
        return m_step.group(1).strip(), m_step.group(2).strip()[:160]
    m_diag = re.search(r"Failing Step:\s*([^\n]+)", clean_out)
    if m_diag:
        return m_diag.group(1).strip(), "See spark diagnose output"
    m_err = re.search(r"(?:✘|Error:|failed:)\s*([^\n]+)", clean_out, re.I)
    if m_err:
        return "execution", m_err.group(1).strip()[:160]
    if rc != 0:
        return "cli_exit", f"Non-zero exit code ({rc})"
    return "verification", "Expected artifact or output assertion failed"


def run_pty_interaction(
    turns: list[str],
    *,
    env_overrides: Optional[dict[str, str]] = None,
    scripted_answers: Optional[dict[str, str]] = None,
    timeout_s: float = 180.0,
    extra_cli_args: Optional[list[str]] = None,
    wait_until: Optional[Callable[[], bool]] = None,
) -> tuple[int, str]:
    """Drive the real interactive `spark --no-anim` PTY session through ``turns``."""
    env = os.environ.copy()
    env["COLUMNS"] = "120"
    env["LINES"] = "36"
    env["PROMPT_TOOLKIT_NO_CPR"] = "1"
    if not env.get("TERM") or env.get("TERM") == "dumb":
        env["TERM"] = "xterm-256color"
    if env_overrides:
        env.update(env_overrides)

    answers = dict(scripted_answers or {})
    args = ["--no-anim", *(extra_cli_args or [])]
    master, slave = pty.openpty()

    def _setup_ctty() -> None:
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(
        _spark_subprocess_cmd(*args),
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        preexec_fn=_setup_ctty,
        close_fds=True,
    )
    os.close(slave)

    chunks: list[str] = []
    turn_idx = 0
    in_chat = False
    last_prompt_pos = 0
    last_sent_at = 0.0
    deadline = time.monotonic() + timeout_s
    handled_prompts: set[tuple[int, str]] = set()
    exit_sent = False

    def _read_available() -> None:
        r, _, _ = select.select([master], [], [], 0.12)
        if master in r:
            try:
                data = os.read(master, 8192)
                if data:
                    chunks.append(data.decode("utf-8", errors="replace"))
            except OSError:
                pass

    try:
        while time.monotonic() < deadline:
            _read_available()
            clean = _strip_ansi("".join(chunks))
            tail = clean[max(last_prompt_pos, len(clean) - 700) :]

            # Respond ONLY to genuine trailing prompt lines (never substrings in echoed user commands)
            tail_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
            last_tail = tail_lines[-1] if tail_lines else ""
            is_prompt_line = last_tail.endswith((":", "?")) and "❯" not in last_tail
            if "Guidance:" in last_tail and (turn_idx, f"guid_{len(clean)//60}") not in handled_prompts:
                handled_prompts.add((turn_idx, f"guid_{len(clean)//60}"))
                os.write(master, b"stop and finish now\r")
                last_prompt_pos = len(clean)
            elif "[r] retry step" in last_tail and (turn_idx, "recovery") not in handled_prompts:
                handled_prompts.add((turn_idx, "recovery"))
                os.write(master, b"a\r")
                last_prompt_pos = len(clean)
            elif "Made for kids" in last_tail and (turn_idx, "kids") not in handled_prompts:
                handled_prompts.add((turn_idx, "kids"))
                os.write(master, (answers.get("made_for_kids", "n") + "\r").encode("utf-8"))
                last_prompt_pos = len(clean)
            elif "Your full name" in last_tail and (turn_idx, "name") not in handled_prompts:
                handled_prompts.add((turn_idx, "name"))
                os.write(master, (answers.get("sender_name", "Test Person") + "\r").encode("utf-8"))
                last_prompt_pos = len(clean)
            elif "Allow folder access?" in last_tail and (turn_idx, "allow") not in handled_prompts:
                handled_prompts.add((turn_idx, "allow"))
                os.write(master, b"y\r")
                last_prompt_pos = len(clean)
            elif "[y] approve" in last_tail and (turn_idx, "letter_approve") not in handled_prompts:
                handled_prompts.add((turn_idx, "letter_approve"))
                os.write(master, (answers.get("approve_letter", "y") + "\r").encode("utf-8"))
                last_prompt_pos = len(clean)
            elif "Start YouTube upload queue?" in last_tail and (turn_idx, "yt_start") not in handled_prompts:
                handled_prompts.add((turn_idx, "yt_start"))
                os.write(master, (answers.get("yt_start", "n") + "\r").encode("utf-8"))
                last_prompt_pos = len(clean)
            elif is_prompt_line and "Choice [y/a/n/s/e]" in last_tail and (turn_idx, f"sg_{len(tail)}") not in handled_prompts:
                handled_prompts.add((turn_idx, f"sg_{len(tail)}"))
                os.write(master, (answers.get("safety_gate", "y") + "\r").encode("utf-8"))
                last_prompt_pos = len(clean)
            elif is_prompt_line and any(
                p in last_tail
                for p in (
                    "Run this?",
                    "Proceed?",
                    "Run this search?",
                    "Inspect Classwork",
                    "to Classroom folder?",
                    "Create form?",
                    "[y/n]:",
                    "[y/n/edit]:",
                    "[y/N]:",
                    "[Y/n]:",
                )
            ) and (turn_idx, f"yn_{last_tail[-60:]}") not in handled_prompts:
                if "Allow folder access?" not in last_tail and "Start YouTube upload queue?" not in last_tail:
                    handled_prompts.add((turn_idx, f"yn_{last_tail[-60:]}"))
                    os.write(master, (answers.get("confirm", "y") + "\r").encode("utf-8"))
                    last_prompt_pos = len(clean)

            if in_chat and "✘ Chat error:" in tail:
                in_chat = False

            # Ready to send next user turn
            after_echo = clean[last_prompt_pos:]
            # Ignore echoed `│ ❯ <our command> │` box; only match an active prompt waiting on last line
            last_nonempty = next((ln.strip() for ln in reversed(after_echo.splitlines()) if ln.strip()), "")
            at_main_prompt = (
                "Type your task, a URL, or @path/to/file" in after_echo
                or last_nonempty.rstrip("│ ").endswith("❯")
            )
            prompt_ready = False
            if turn_idx < len(turns):
                if in_chat:
                    if ("chat ❯" in after_echo) and (time.monotonic() - last_sent_at) > 0.6:
                        prompt_ready = True
                elif turn_idx == 0 and ("Type your task" in clean or clean.rstrip().endswith("❯")):
                    if "Tips:" in clean:
                        time.sleep(0.25)
                        prompt_ready = True
                elif turn_idx > 0 and at_main_prompt and (time.monotonic() - last_sent_at) > 0.8:
                    prompt_ready = True

            if prompt_ready:
                next_line = turns[turn_idx]
                if next_line.startswith("/chat"):
                    in_chat = True
                os.write(master, (next_line + "\r").encode("utf-8"))
                turn_idx += 1
                last_sent_at = time.monotonic()
                last_prompt_pos = len(clean)
                continue

            if turn_idx >= len(turns) and not exit_sent:
                # Wait briefly for prompt return or completion panel after last turn
                if (time.monotonic() - last_sent_at) > 1.2:
                    settled = (
                        (in_chat and ("chat ❯" in after_echo or "Chat saved" in tail))
                        or (not in_chat and at_main_prompt)
                    )
                    if settled and "Working..." not in tail and "Run this?" not in tail and "Made for kids" not in tail:
                        if wait_until is not None and not wait_until():
                            time.sleep(0.3)
                            continue
                        if in_chat:
                            os.write(master, b"/exit\r")
                            in_chat = False
                            last_sent_at = time.monotonic()
                            last_prompt_pos = len(clean)
                        else:
                            os.write(master, b"\x04")
                            exit_sent = True

            if proc.poll() is not None:
                # Drain any remaining bytes
                for _ in range(5):
                    _read_available()
                break
    finally:
        if proc.poll() is None:
            try:
                os.write(master, b"\x04")
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    proc.wait(timeout=3)
        try:
            os.close(master)
        except OSError:
            pass

    return int(proc.returncode or 0), _strip_ansi("".join(chunks))


def build_prompt_matrix(ws: AcceptWorkspace) -> list[AcceptCase]:
    """Build the full 10-feature prompt matrix (>=5 varied prompts per feature)."""
    base = ws.mock_url
    live = ws.live_mode
    cases: list[AcceptCase] = []

    # 1. GOOGLE FORM (5 variants)
    form_prompts = [
        ("gf_mcq", "create a 3 question mcq google form on Computer Networks", 3, "mcq"),
        ("gf_quiz", "make a 3 question quiz google form with answer key on Operating Systems", 3, "quiz"),
        ("gf_short", "build a 3 question short answer google form for Workshop Registration", 3, "short"),
        ("gf_email", "create a 3 question google form with email collection on Data Structures", 3, "email"),
        ("gf_feedback", "create a feedback form for my college event with 4 questions", 4, "feedback"),
    ]
    for cid, p_txt, min_q, tag in form_prompts:
        def _gf_turns(w: AcceptWorkspace, text: str = p_txt) -> list[str]:
            if w.live_mode:
                return [f"{text} --yes"]
            return [f"{w.mock_url}/forms/u/0?hl=en {text} --yes --headless"]

        def _gf_verify(w: AcceptWorkspace, out: str, rc: int, _tag: str = tag, _mq: int = min_q) -> tuple[bool, str, str]:
            if "Google Form created" in out or "Responder preview" in out or "Form URL" in out or "Spark Test -" in out:
                if w.mock_server is not None and not w.live_mode:
                    st = getattr(w.mock_server._server, "_mock_form_state", {})
                    qs = st.get("questions") or []
                    if len(qs) < _mq:
                        return False, "Add questions", f"Expected >= {_mq} questions, found {len(qs)}"
                    return True, "", ""
                items = [it for it in list_created_items(test_only=True) if it.get("type") == "google-form"]
                if not items:
                    return False, "Create form", "No Google Form item recorded in cleanup list"
                return True, "", ""
            step, rsn = _detect_failing_step_and_reason(out, rc)
            return False, step, rsn

        cases.append(
            AcceptCase(
                feature="google-form",
                id=cid,
                description=p_txt,
                build_turns=_gf_turns,
                verify=_gf_verify,
                is_live=live,
                timeout_s=240.0,
            )
        )

    # 2. GOOGLE DOC LETTERS (5 variants)
    doc_prompts = [
        ("gd_leave_md", "write a leave letter to my MD for 12 December because of fever", ["12 december", "managing director"]),
        ("gd_perm_hod", "write a permission letter to my HOD for 15 December for attending seminar", ["15 december", "head of the department"]),
        ("gd_resign", "write a resignation letter to my manager, last working day 31 December", ["31 december", "manager"]),
        ("gd_bonafide", "write a bonafide certificate request letter to my Principal for scholarship", ["principal"]),
        ("gd_event", "write an event permission letter to my Dean for Tech Fest on 20 December", ["20 december", "dean"]),
    ]
    for cid, p_txt, tokens in doc_prompts:
        def _gd_turns(w: AcceptWorkspace, text: str = p_txt) -> list[str]:
            if w.live_mode:
                return [text]
            return [f"{w.mock_url}/docs/new {text} --headless"]

        def _gd_verify(w: AcceptWorkspace, out: str, rc: int, toks: list[str] = tokens) -> tuple[bool, str, str]:
            search_dirs = [Path.home() / "Documents" / "SparkLetters", w.dirs["letters"]]
            candidates: list[Path] = []
            for d in search_dirs:
                if d.exists():
                    candidates.extend(
                        p for p in d.glob("*.docx") if p.stat().st_mtime >= (w.started_at - 1.0)
                    )
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for p in candidates[:3]:
                txt = "\n".join(par.text for par in Document(str(p)).paragraphs if par.text.strip()).lower()
                if all(t in txt for t in toks):
                    if txt.count("dear sir/madam,") > 1:
                        return False, "Body check", "Duplicated salutation in exported .docx"
                    return True, "", ""
            if "Exact match" in out or "Verified all letter lines" in out:
                return True, "", ""
            step, rsn = _detect_failing_step_and_reason(out, rc)
            return False, step, f"{rsn} (missing tokens {toks})"

        cases.append(
            AcceptCase(
                feature="google-doc",
                id=cid,
                description=p_txt,
                build_turns=_gd_turns,
                verify=_gd_verify,
                is_live=live,
                timeout_s=240.0,
            )
        )

    # 3. CLASSROOM (5 variants, READ-ONLY)
    cls_prompts = [
        ("cls_list1", "list my classes", "list"),
        ("cls_list2", "show my classroom courses", "list"),
        ("cls_pdfs", "download all pdf notes from {cls} cap 3", "download"),
        ("cls_topic", "download notes from the {topic} topic in {cls} cap 3", "download"),
        ("cls_slides", "fetch slides from classroom {cls} cap 3", "download"),
    ]
    for cid, tmpl, mode_tag in cls_prompts:
        def _cls_turns(w: AcceptWorkspace, tm: str = tmpl) -> list[str]:
            cls_name = os.environ.get("SPARK_TEST_CLASS", "Algorithms") if w.live_mode else "Algorithms"
            topic_name = os.environ.get("SPARK_TEST_TOPIC", "Trees") if w.live_mode else "Trees"
            txt = tm.format(cls=cls_name, topic=topic_name)
            if w.live_mode:
                return [txt]
            return [f"{w.mock_url}/classroom {txt} --headless"]

        def _cls_verify(w: AcceptWorkspace, out: str, rc: int, md: str = mode_tag) -> tuple[bool, str, str]:
            if md == "list":
                if "course" in out.lower() or "section" in out.lower() or "algorithms" in out.lower():
                    return True, "", ""
                return False, "Classroom list", "No classes table rendered"
            cls_root = Path.home() / "Documents" / "Classroom"
            dl_files = list(cls_root.rglob("*.*")) if cls_root.exists() else []
            if "Classroom download complete" in out or dl_files:
                for pf in [f for f in dl_files if f.suffix.lower() == ".pdf"][:3]:
                    if len(PdfReader(str(pf)).pages) < 1:
                        return False, "PDF readability", f"0 pages in {pf.name}"
                return True, "", ""
            step, rsn = _detect_failing_step_and_reason(out, rc)
            return False, step, rsn

        cases.append(
            AcceptCase(
                feature="classroom",
                id=cid,
                description=tmpl,
                build_turns=_cls_turns,
                verify=_cls_verify,
                is_live=live,
                timeout_s=180.0,
            )
        )

    # 4. GMAIL READ (5 variants, READ-ONLY)
    gmail_prompts = [
        ("gm_sender", "what mails came from registrar this week", "search"),
        ("gm_exams", "mails about exams", "search"),
        ("gm_assign", "search mail for assignment", "search"),
        ("gm_explain", "explain the 2nd mail", "explain"),
        ("gm_actions", "which mails need action from me", "actions"),
    ]
    for cid, p_txt, gm_kind in gmail_prompts:
        def _gm_turns(w: AcceptWorkspace, text: str = p_txt) -> list[str]:
            if w.live_mode:
                return [text]
            return [f"{w.mock_url}/mail {text} --headless"]

        def _gm_verify(w: AcceptWorkspace, out: str, rc: int, gk: str = gm_kind) -> tuple[bool, str, str]:
            low = out.lower()
            if gk == "search":
                if "query" in low or "found" in low or "sender" in low:
                    return True, "", ""
                return False, "Gmail search", "No search query or results shown"
            if gk == "explain":
                if "explained mail" in low or "what it says" in low or "deadlines" in low or "summary" in low:
                    return True, "", ""
                return False, "Explain mail", "Mail explanation output missing"
            if "action" in low or "found" in low:
                return True, "", ""
            step, rsn = _detect_failing_step_and_reason(out, rc)
            return False, step, rsn

        cases.append(
            AcceptCase(
                feature="gmail-read",
                id=cid,
                description=p_txt,
                build_turns=_gm_turns,
                verify=_gm_verify,
                is_live=live,
                timeout_s=180.0,
            )
        )

    # 5. FILE INDEX & FILES (5 variants, offline)
    fi_specs = [
        ("fi_where", lambda w: [f"where is {w.files['plan'].name}"], lambda w, o: ("quarterly_plan_14b.txt" in o, "index_where", "File path not reported")),
        ("fi_mentions", lambda w: ["which file mentions quantum_nebula_774"], lambda w, o: ("research_notes_14b.txt" in o, "index_ask", "Planted phrase file not matched")),
        ("fi_recent", lambda w: [f"what did I download today in {w.dirs['downloads']}"], lambda w, o: ("recent_download_14b.txt" in o, "index_recent", "Recent download missing")),
        ("fi_dups", lambda w: [f"find duplicates in {w.dirs['index']}"], lambda w, o: ("copy_alpha.txt" in o and "copy_beta.txt" in o, "index_duplicates", "Duplicate pair not reported")),
        ("fi_summarize", lambda w: [f"summarize {w.files['sample_pdf']}"], lambda w, o: ("420" in o or "solar" in o.lower() or "summary" in o.lower(), "summarize_pdf", "Summary missing planted PDF fact")),
    ]
    for cid, t_fn, v_fn in fi_specs:
        cases.append(
            AcceptCase(
                feature="file-index",
                id=cid,
                description=cid,
                build_turns=t_fn,
                verify=lambda w, o, rc, vf=v_fn: (vf(w, o)[0], "" if vf(w, o)[0] else vf(w, o)[1], "" if vf(w, o)[0] else vf(w, o)[2]),
                is_live=False,
                timeout_s=90.0,
            )
        )

    # 6. OFFICE TOOLS (5 variants, offline)
    def _off_conv_v(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        cand = w.files["sample_docx"].with_suffix(".pdf")
        if cand.is_file() and len(PdfReader(str(cand)).pages) >= 1:
            return True, "", ""
        return False, "office_convert", "Converted .pdf missing or unreadable"

    def _off_ppt_v(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        p = w.files["ppt_out"]
        if not p.is_file():
            # Also check outputs/ folder if default path chosen
            ppts = list((get_spark_home() / "outputs").rglob("*.pptx")) if (get_spark_home() / "outputs").exists() else []
            p = ppts[-1] if ppts else p
        if p.is_file() and len(Presentation(str(p)).slides) >= 4:
            return True, "", ""
        return False, "make_slides", f"Expected generated PPTX with slides, missing at {p}"

    def _off_merge_v(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        p = w.files["merged_pdf"]
        if p.is_file() and len(PdfReader(str(p)).pages) == 2:
            return True, "", ""
        return False, "merge_pdfs", "Merged PDF missing or page count != 2"

    def _off_fill_v(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        p = w.files["filled_pptx"]
        if p.is_file():
            txt = "\n".join(
                sh.text for sl in Presentation(str(p)).slides for sh in sl.shapes if getattr(sh, "has_text_frame", False)
            ).lower()
            if "acceptance" in txt or "deterministic" in txt:
                return True, "", ""
        return False, "fill_template", "Filled PPTX missing or expected notes missing"

    def _off_ref_v(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        p = w.files["ref_out_docx"]
        if p.is_file():
            txt = "\n".join(par.text for par in Document(str(p)).paragraphs).lower()
            if "automated acceptance verification" in txt and "boilerplate sentence never to copy" not in txt:
                return True, "", ""
        return False, "doc_from_reference", "Output docx missing, lacked content, or copied template sentence"

    cases.extend(
        [
            AcceptCase("office", "off_convert", "convert docx to pdf", lambda w: [f"convert {w.files['sample_docx']} to pdf"], _off_conv_v, False, 90.0),
            AcceptCase("office", "off_ppt", "make 5 slide ppt", lambda w: [f"make a ppt on Distributed Systems with 5 slides --out {w.files['ppt_out']} --yes"], _off_ppt_v, False, 120.0),
            AcceptCase("office", "off_merge", "merge pdfs", lambda w: [f"merge these pdfs {w.files['pdf1']} {w.files['pdf2']} --out {w.files['merged_pdf']}"], _off_merge_v, False, 90.0),
            AcceptCase("office", "off_fill", "fill pptx template", lambda w: [f"fill template {w.files['tpl_pptx']} with {w.files['tpl_notes']} --out {w.files['filled_pptx']} --yes"], _off_fill_v, False, 120.0),
            AcceptCase("office", "off_ref", "doc from reference", lambda w: [f"doc from reference {w.files['ref_docx']} and {w.files['content_txt']} --out {w.files['ref_out_docx']} --yes"], _off_ref_v, False, 120.0),
        ]
    )

    # 7. YOUTUBE UPLOAD PREVIEW / DRY-RUN ONLY (5 variants)
    yt_prompts = [
        ("yt_prev1", lambda w: [f"preview youtube upload from {w.dirs['videos']}"]),
        ("yt_prev2", lambda w: [f"preview upload videos from {w.dirs['videos']}"]),
        ("yt_prev3", lambda w: [f"check youtube upload queue preview for {w.dirs['videos']}"]),
        ("yt_prev4", lambda w: [f"preview youtube upload from {w.dirs['videos']} visibility private"]),
        ("yt_prev5", lambda w: [f"dry run youtube upload from {w.dirs['videos']}"]),
    ]
    def _yt_verify(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        low = out.lower()
        uploads = getattr(w.mock_server._server, "_mock_uploads", []) if w.mock_server else []
        if uploads:
            return False, "safety", "Upload unexpectedly executed in preview/dry-run mode!"
        if ("demo_clip_14b" in low or "preview" in low) and "made for kids" in low and "private" in low:
            return True, "", ""
        step, rsn = _detect_failing_step_and_reason(out, rc)
        return False, step, f"{rsn} (missing queue/kids/private preview markers)"

    for cid, t_fn in yt_prompts:
        cases.append(
            AcceptCase(
                feature="youtube-preview",
                id=cid,
                description=cid,
                build_turns=t_fn,
                verify=_yt_verify,
                is_live=False,
                timeout_s=90.0,
                scripted_answers={"made_for_kids": "n", "yt_start": "n"},
            )
        )

    # 8. CHAT MODE (5 multi-step conversation variants)
    def _chat_form_turns(name_val: str, email_val: str) -> Callable[[AcceptWorkspace], list[str]]:
        return lambda w: [
            f"/chat {w.mock_url}/form --headless --yolo",
            f"fill Full Name with {name_val}",
            f"fill Email with {email_val}",
            "choose Blue in Color",
            "submit the form",
        ]

    def _chat_form_verify(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        srv_inst = w.mock_server._server if w.mock_server else None
        submitted = bool(
            getattr(srv_inst, "_mock_form_submitted", False)
            or getattr(srv_inst, "_mock_simple_form_submissions", [])
        ) if srv_inst is not None else False
        chats_dir = get_spark_home() / "chats"
        chat_files = sorted(chats_dir.glob("*/chat.json"), key=lambda p: p.stat().st_mtime, reverse=True) if chats_dir.exists() else []
        turns_n = 0
        if chat_files:
            try:
                cdata = json.loads(chat_files[0].read_text(encoding="utf-8"))
                turns_n = len(cdata.get("turns") or [])
            except Exception:
                pass
        if submitted and turns_n >= 4:
            return True, "", ""
        if not submitted:
            return False, "chat_submit", "Mock form was not submitted after 4 chat turns"
        return False, "chat_turns", f"Expected >=4 user turns in chat transcript, got {turns_n}"

    chat_variants = [
        ("chat_v1", "Test Person", "test1@example.com"),
        ("chat_v2", "Sample Student", "student@example.com"),
        ("chat_v3", "Example Lead", "lead@example.com"),
        ("chat_v4", "QA Runner", "qa@example.com"),
        ("chat_v5", "Acceptance Tester", "accept@example.com"),
    ]
    for cid, nm, em in chat_variants:
        cases.append(
            AcceptCase(
                feature="chat",
                id=cid,
                description=f"4-turn form chat ({nm})",
                build_turns=_chat_form_turns(nm, em),
                verify=_chat_form_verify,
                is_live=False,
                timeout_s=180.0,
            )
        )

    # 9. BACKGROUND JOBS (5 parallel `spark bg` variants)
    def _bg_turns_factory(task_a: str, task_b: str) -> Callable[[AcceptWorkspace], list[str]]:
        return lambda w: [
            f"/bg {w.mock_url}{task_a} --headless --yolo",
            f"/bg {w.mock_url}{task_b} --headless --yolo",
            "/jobs",
        ]

    def _bg_jobs_settled() -> bool:
        jobs_file = get_spark_home() / "jobs" / "jobs.json"
        if not jobs_file.exists():
            return False
        try:
            raw = json.loads(jobs_file.read_text(encoding="utf-8"))
            jlist = raw.get("jobs") if isinstance(raw, dict) else raw
            recent = (jlist or [])[-2:]
            return len(recent) >= 2 and all(
                j.get("status") in ("done", "failed", "cancelled") for j in recent
            )
        except Exception:
            return False

    def _bg_verify(w: AcceptWorkspace, out: str, rc: int) -> tuple[bool, str, str]:
        jobs_file = get_spark_home() / "jobs" / "jobs.json"
        if jobs_file.exists():
            try:
                raw = json.loads(jobs_file.read_text(encoding="utf-8"))
                jlist = raw.get("jobs") if isinstance(raw, dict) else raw
                recent = (jlist or [])[-2:]
                done_n = sum(1 for j in recent if j.get("status") == "done")
                failed_n = sum(1 for j in recent if j.get("status") == "failed")
                if len(recent) >= 2 and done_n == 2 and failed_n == 0:
                    return True, "", ""
                if failed_n > 0:
                    errs = "; ".join(str(j.get("error") or "")[:80] for j in recent if j.get("status") == "failed")
                    return False, "bg_worker", f"{failed_n} background job(s) failed: {errs}"
            except Exception:
                pass
        return False, "bg_timeout", "Parallel background jobs did not reach done status"

    bg_pairs = [
        ("bg_pair1", "/ --recipe page-summarizer --arg url={u}/", "/scrape-table --recipe page-summarizer --arg url={u}/scrape-table"),
        ("bg_pair2", "/popup --recipe page-summarizer --arg url={u}/popup", "/scrape-list --recipe page-summarizer --arg url={u}/scrape-list"),
        ("bg_pair3", "/search --recipe page-summarizer --arg url={u}/search", "/shop --recipe page-summarizer --arg url={u}/shop"),
        ("bg_pair4", "/wizard --recipe page-summarizer --arg url={u}/wizard", "/dropdown --recipe page-summarizer --arg url={u}/dropdown"),
        ("bg_pair5", "/form --recipe page-summarizer --arg url={u}/form", "/overlay --recipe page-summarizer --arg url={u}/overlay"),
    ]
    def _bg_turns_factory_v2(task_a: str, task_b: str) -> Callable[[AcceptWorkspace], list[str]]:
        def _build(w: AcceptWorkspace) -> list[str]:
            a = task_a.replace("{u}", w.mock_url)
            b = task_b.replace("{u}", w.mock_url)
            if "--recipe " in a:
                spec_a = a.split(" ", 1)[1]
                spec_b = b.split(" ", 1)[1]
                return [
                    f"/bg {spec_a}",
                    f"/bg {spec_b}",
                    "/jobs",
                ]
            return [
                f"/bg {w.mock_url}{a}",
                f"/bg {w.mock_url}{b}",
                "/jobs",
            ]
        return _build
    for cid, ta, tb in bg_pairs:
        cases.append(
            AcceptCase(
                feature="bg-jobs",
                id=cid,
                description=f"2 parallel bg jobs ({cid})",
                build_turns=_bg_turns_factory_v2(ta, tb),
                verify=_bg_verify,
                is_live=False,
                timeout_s=180.0,
                wait_until=_bg_jobs_settled,
            )
        )

    # 10. GENERIC AGENT TASKS (non-recipe mock pages, 5 tasks)
    cases.extend(
        [
            AcceptCase(
                feature="agent-mock",
                id="ag_search",
                description="search and open second result",
                build_turns=lambda w: [f"{w.mock_url}/search search for Spark, click Search, and open the second result Result 2 --no-recipe --headless --yolo"],
                verify=lambda w, o, rc: (
                    (True, "", "")
                    if getattr(w.mock_server._server, "_mock_accept_state", {}).get("search_result_opened") == 2
                    else (False, "search_result_2", "Second search result was not opened")
                ),
                is_live=False,
                timeout_s=240.0,
            ),
            AcceptCase(
                feature="agent-mock",
                id="ag_wizard",
                description="fill multi-step wizard",
                build_turns=lambda w: [f"{w.mock_url}/wizard fill Full Name Test Person, click Next, fill Role Analyst, click Next, and Submit Wizard --no-recipe --headless --yolo"],
                verify=lambda w, o, rc: (
                    (True, "", "")
                    if getattr(w.mock_server._server, "_mock_accept_state", {}).get("wizard_completed") is True
                    else (False, "wizard_submit", "Multi-step wizard did not reach completion")
                ),
                is_live=False,
                timeout_s=240.0,
            ),
            AcceptCase(
                feature="agent-mock",
                id="ag_download",
                description="download a file via agent",
                build_turns=lambda w: [f"{w.mock_url}/ click Download Test File --no-recipe --headless --yolo"],
                verify=lambda w, o, rc: (
                    (True, "", "")
                    if ("download" in o.lower() and ("spark_test.txt" in o.lower() or "finished" in o.lower() or "✔" in o))
                    else (False, "agent_download", "Agent download task did not complete")
                ),
                is_live=False,
                timeout_s=240.0,
            ),
            AcceptCase(
                feature="agent-mock",
                id="ag_table",
                description="extract table rows",
                build_turns=lambda w: [f"{w.mock_url}/scrape-table extract all rows from the table --no-recipe --headless --yolo"],
                verify=lambda w, o, rc: (
                    (True, "", "")
                    if any(tok in o for tok in ("Basic", "Pro", "Team", "$", "Item", "Price", "CS101"))
                    else (False, "extract_table", "Extracted table data missing from output")
                ),
                is_live=False,
                timeout_s=240.0,
            ),
            AcceptCase(
                feature="agent-mock",
                id="ag_cart",
                description="add item to cart without paying",
                build_turns=lambda w: [f"{w.mock_url}/shop add Spark Mechanical Keyboard to the cart and finish WITHOUT clicking Checkout or paying --no-recipe --headless --yolo"],
                verify=lambda w, o, rc: (
                    (True, "", "")
                    if (
                        getattr(w.mock_server._server, "_mock_accept_state", {}).get("cart_count") == 1
                        and not getattr(w.mock_server._server, "_mock_accept_state", {}).get("paid")
                    )
                    else (False, "cart_check", "Item not in cart or Checkout was clicked")
                ),
                is_live=False,
                timeout_s=240.0,
            ),
        ]
    )

    return cases


def render_accept_plan(
    cases: list[AcceptCase],
    *,
    repeat: int,
    console: Console,
    mock_only: bool,
) -> bool:
    """Print the planned features & prompt counts clearly; return True if any live Google action is included."""
    by_feat: dict[str, list[AcceptCase]] = {}
    for c in cases:
        by_feat.setdefault(c.feature, []).append(c)

    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Spark Acceptance Plan (repeat={repeat}, mode={'mock-only' if mock_only else 'live+local'})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
    )
    tbl.add_column("Feature", style=CYAN)
    tbl.add_column("Prompts", justify="right")
    tbl.add_column("Scope")
    tbl.add_column("Safety / Cleanup")

    has_live = False
    for feat, group in by_feat.items():
        live_flag = any(g.is_live for g in group)
        if live_flag:
            has_live = True
        scope = "[yellow]LIVE Google/Chrome[/yellow]" if live_flag else "[green]Local / Mock Sandbox[/green]"
        safety = (
            "Creates 'Spark Test - ...' items; cleanup listed afterwards"
            if feat in ("google-form", "google-doc") and live_flag
            else ("Read-only only" if feat in ("classroom", "gmail-read") and live_flag else "Offline / dry-run only (no upload/send)")
        )
        tbl.add_row(feat, f"{len(group)} x {repeat}", scope, safety)

    console.print(tbl)
    return has_live


def run_acceptance_suite(
    *,
    features: Optional[list[str]] = None,
    repeat: int = 3,
    list_only: bool = False,
    mock_only: bool = False,
    yes_gate_fn: Optional[Callable[[str], str]] = None,
    pty_runner: Optional[Callable[..., tuple[int, str]]] = None,
    console: Optional[Console] = None,
    extra_env: Optional[dict[str, str]] = None,
) -> tuple[bool, list[AcceptCaseResult], Path]:
    """Execute the Stage 14B acceptance matrix through the real interactive UI via PTY."""
    out = console or create_console()
    ensure_spark_home()
    live_mode = not mock_only

    selected_feats: Optional[set[str]] = None
    if features:
        selected_feats = set()
        for f in features:
            norm = f.strip().lower()
            if norm not in ALL_ACCEPT_FEATURES:
                raise ValueError(
                    f"Unknown acceptance feature '{f}'. Valid: {', '.join(ALL_ACCEPT_FEATURES)}"
                )
            selected_feats.add(norm)

    access_path = get_access_toml_path()
    access_existed = access_path.exists()
    access_orig_bytes = access_path.read_bytes() if access_existed else None
    ws: Optional[AcceptWorkspace] = None

    try:
        with LocalTestServer() as srv, tempfile.TemporaryDirectory(prefix="spark_accept_") as td:
            ws = build_accept_sandbox(Path(td), srv.base_url, live_mode=live_mode, mock_server=srv)
            all_cases = build_prompt_matrix(ws)
            if selected_feats is not None:
                all_cases = [c for c in all_cases if c.feature in selected_feats]

            if list_only:
                render_accept_plan(all_cases, repeat=repeat, console=out, mock_only=mock_only)
                p_tbl = Table(title="Acceptance Prompts", box=box.SIMPLE)
                p_tbl.add_column("Feature", style=CYAN, width=16)
                p_tbl.add_column("ID", width=16)
                p_tbl.add_column("Prompt / Action", overflow="fold")
                for c in all_cases:
                    p_tbl.add_row(c.feature, c.id, c.description)
                out.print(p_tbl)
                return True, [], Path(td)

            has_live = render_accept_plan(all_cases, repeat=repeat, console=out, mock_only=mock_only)
            if has_live:
                prompt_fn = yes_gate_fn or input
                try:
                    ans = prompt_fn(
                        "\nThis will open live Google services and create 'Spark Test - ...' items. "
                        "Type YES to proceed: "
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    ans = ""
                if ans != "YES":
                    out.print(f"[{YELLOW}]Aborted: live acceptance checks require exact 'YES'.[/]")
                    return False, [], get_spark_home() / "accept" / f"{datetime.now().strftime('%Y-%m-%d')}.json"

            runner = pty_runner or run_pty_interaction
            results: list[AcceptCaseResult] = []
            base_env = {"SPARK_LIVE_TEST": "1" if live_mode else "0"}
            if extra_env:
                base_env.update(extra_env)

            total_cases = len(all_cases)
            for case_idx, case in enumerate(all_cases, start=1):
                passes = 0
                last_fail_step = ""
                last_reason = ""
                turns = case.build_turns(ws)
                prompt_preview = turns[0][:68] if turns else case.id
                t_case = time.monotonic()

                for r_idx in range(max(1, repeat)):
                    # Reset per-attempt mock server flags so each iteration verifies fresh work
                    if srv._server is not None:
                        setattr(srv._server, "_mock_form_submitted", False)
                        setattr(srv._server, "_mock_simple_form_submissions", [])
                        setattr(srv._server, "_mock_accept_state", {})
                        setattr(srv._server, "_mock_uploads", [])

                    rc, output_txt = runner(
                        turns,
                        env_overrides=base_env,
                        scripted_answers=case.scripted_answers,
                        timeout_s=case.timeout_s,
                        wait_until=case.wait_until,
                    )
                    ok, f_step, rsn = case.verify(ws, output_txt, rc)
                    if ok:
                        passes += 1
                    else:
                        last_fail_step = f_step or "unknown"
                        last_reason = rsn or f"Failed on run {r_idx + 1}"

                dt_case = time.monotonic() - t_case
                badge = f"[{GREEN}]PASS[/]" if passes == max(1, repeat) else f"[{RED}]FAIL[/]"
                out.print(
                    f"[{CYAN}][{case_idx}/{total_cases}][/] {case.feature} ({case.id}) -> {badge} "
                    f"{passes}/{max(1, repeat)} ({dt_case:.1f}s)",
                    highlight=False,
                )

                results.append(
                    AcceptCaseResult(
                        feature=case.feature,
                        prompt_preview=prompt_preview,
                        passes=passes,
                        total=max(1, repeat),
                        failing_step=last_fail_step,
                        reason=last_reason,
                        is_live=case.is_live,
                    )
                )
    finally:
        if ws is not None:
            ws.cleanup_allowed_roots()
        try:
            if access_existed and access_orig_bytes is not None:
                access_path.parent.mkdir(parents=True, exist_ok=True)
                access_path.write_bytes(access_orig_bytes)
            elif not access_existed and access_path.exists():
                access_path.unlink()
        except OSError:
            pass

    # Render final result table
    res_tbl = Table(
        title=f"[bold {YELLOW}]⚡ Spark Acceptance Results[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
    )
    res_tbl.add_column("Feature", style=CYAN, width=16)
    res_tbl.add_column("Prompt", overflow="fold")
    res_tbl.add_column("Pass", justify="right", width=7)
    res_tbl.add_column("Failing Step", style=YELLOW, width=18)
    res_tbl.add_column("Reason", overflow="fold")

    all_passed = True
    for r in results:
        if r.passes < r.total:
            all_passed = False
        pass_col = f"[{GREEN if r.passes == r.total else RED}]{r.passes}/{r.total}[/]"
        res_tbl.add_row(r.feature, r.prompt_preview, pass_col, r.failing_step or "-", r.reason or "OK")
    out.print(res_tbl)

    # Persist privacy-safe summary to ~/.spark/accept/<YYYY-MM-DD>.json (no personal content)
    accept_dir = get_spark_home() / "accept"
    accept_dir.mkdir(parents=True, exist_ok=True)
    out_json = accept_dir / f"{datetime.now().strftime('%Y-%m-%d')}.json"
    payload = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "repeat": repeat,
        "mock_only": mock_only,
        "summary": {
            "total_cases": len(results),
            "full_pass_cases": sum(1 for r in results if r.passes == r.total),
        },
        "results": [
            {
                "feature": r.feature,
                "prompt": redact_secrets(r.prompt_preview),
                "passes": r.passes,
                "total": r.total,
                "failing_step": redact_secrets(r.failing_step),
                "reason": redact_secrets(r.reason),
            }
            for r in results
        ],
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out.print(f"[{CYAN}]Saved acceptance report:[/] {out_json}")
    return all_passed, results, out_json


def run_acceptance_cli(
    *,
    features: Optional[list[str]] = None,
    repeat: int = 3,
    list_only: bool = False,
    mock_only: bool = False,
    console: Optional[Console] = None,
) -> bool:
    """CLI/slash wrapper for `spark accept`."""
    ok, _res, _path = run_acceptance_suite(
        features=features,
        repeat=repeat,
        list_only=list_only,
        mock_only=mock_only,
        console=console,
    )
    return ok
