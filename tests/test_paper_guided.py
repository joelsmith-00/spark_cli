"""Stage 16A tests: reference paper analysis & guided section-by-section content collection."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional

import pymupdf
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home
from spark_cli.files.router import classify_local_route
from spark_cli.main import app
from spark_cli.paper.analyzer import analyze_paper_reference, render_format_summary
from spark_cli.paper.collector import (
    assert_no_reference_leakage,
    collect_paper_content,
    get_paper_content_path,
    list_paper_projects,
    load_paper_project,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.paths import add_allowed_root, list_allowed_roots
from spark_cli.ui.session import InteractiveSession, get_registered_slash_commands

cli_runner = CliRunner()


class FakeDraftProvider(BaseProvider):
    """Fake local provider returning drafted prose (including planted metrics/citations to verify stripping)."""

    def __init__(self, reply_text: Optional[str] = None) -> None:
        self._reply = reply_text
        self.calls: int = 0

    @property
    def name(self) -> str:
        return "fake-draft"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(self, messages: list[dict[str, Any]], json_schema: Any = None) -> str:
        self.calls += 1
        if self._reply is not None:
            return self._reply
        return (
            "Our local tool processes classroom notes cleanly. "
            "It reached 99.4% accuracy in 2025 benchmark runs [7]."
        )

    def chat_json(self, messages: list[dict[str, Any]], schema: Any, temperature: float = 0.1) -> str:
        return json.dumps({"text": self.chat(messages)})

    def embed(self, text: str) -> list[float]:
        return [0.1] * 8


def _make_fake_two_col_paper(
    path: Path,
    *,
    sections: list[tuple[str, str]],
    include_figure: bool = True,
) -> tuple[Path, list[str]]:
    """Build a synthetic two-column IEEE-style PDF with custom sections and sample sentences."""
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)  # Letter

    sample_sentences: list[str] = []

    # Single-column title block
    pg.insert_text(pymupdf.Point(130, 58), "Sample Reference Neural Architecture Study", fontsize=20, fontname="tibo")
    pg.insert_text(pymupdf.Point(190, 82), "Reference Author One, Reference Author Two", fontsize=11, fontname="tiro")
    pg.insert_text(pymupdf.Point(175, 98), "Department of Example Research, Sample University", fontsize=10, fontname="tiro")

    abs_line = "Abstract—This reference abstract explains sample benchmark behaviors across synthetic test suites."
    sample_sentences.append("This reference abstract explains sample benchmark behaviors across synthetic test suites.")
    pg.insert_textbox(pymupdf.Rect(45, 114, 567, 150), abs_line, fontsize=9.5, fontname="tibi")
    pg.insert_text(pymupdf.Point(45, 162), "Index Terms—synthetic layout, reference extraction, test corpus.", fontsize=9.5, fontname="tiro")

    left_rect = pymupdf.Rect(45, 185, 297, 730)
    right_rect = pymupdf.Rect(315, 185, 567, 730)

    mid = max(1, (len(sections) + 1) // 2)
    left_secs = sections[:mid]
    right_secs = sections[mid:]

    y_l = left_rect.y0
    for idx, (heading, body) in enumerate(left_secs):
        pg.insert_text(pymupdf.Point(left_rect.x0 + 25, y_l + 10), heading, fontsize=10.5, fontname="tibo")
        y_l += 20
        sample_sentences.append(body)
        pg.insert_textbox(pymupdf.Rect(left_rect.x0, y_l, left_rect.x1, y_l + 55), body, fontsize=9.5, fontname="tiro")
        y_l += 62
        if include_figure and idx == 0:
            # Draw figure box + image bytes + caption inside left column
            fig_box = pymupdf.Rect(left_rect.x0 + 10, y_l, left_rect.x1 - 10, y_l + 65)
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 40), False)
            pix.set_rect(pix.irect, (70, 120, 180))
            pg.insert_image(fig_box, pixmap=pix)
            y_l += 72
            cap = "Fig. 1. Sample diagram from the reference study."
            sample_sentences.append("Sample diagram from the reference study.")
            pg.insert_text(pymupdf.Point(left_rect.x0, y_l + 10), cap, fontsize=8.5, fontname="tiro")
            y_l += 22

    y_r = right_rect.y0
    for heading, body in right_secs:
        pg.insert_text(pymupdf.Point(right_rect.x0 + 25, y_r + 10), heading, fontsize=10.5, fontname="tibo")
        y_r += 20
        sample_sentences.append(body)
        pg.insert_textbox(pymupdf.Rect(right_rect.x0, y_r, right_rect.x1, y_r + 55), body, fontsize=9.5, fontname="tiro")
        y_r += 62

    # References at bottom of right column
    pg.insert_text(pymupdf.Point(right_rect.x0 + 45, max(y_r + 14, 620)), "REFERENCES", fontsize=10.5, fontname="tibo")
    ref_entry = "[1] R. Reference, 'Sample Citation Title,' Journal of Mock Tests, pp. 1-5."
    pg.insert_textbox(pymupdf.Rect(right_rect.x0, max(y_r + 28, 636), right_rect.x1, 700), ref_entry, fontsize=8.5, fontname="tiro")

    doc.save(str(path))
    doc.close()
    return path, sample_sentences


def test_dynamic_section_discovery_and_format_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Different reference section structures dynamically drive distinct question lists."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    ws = tmp_path / "papers_ws"
    ws.mkdir()
    add_allowed_root(str(ws))

    ref_a, _ = _make_fake_two_col_paper(
        ws / "ref_a.pdf",
        sections=[
            ("I. INTRODUCTION", "First synthetic intro sentence describing domain X."),
            ("II. RELATED WORK", "Reference prior work sentence mentioning baseline B."),
            ("III. CONCLUSION", "Reference conclusion sentence wrapping up study A."),
        ],
    )
    ref_b, _ = _make_fake_two_col_paper(
        ws / "ref_b.pdf",
        sections=[
            ("I. INTRODUCTION", "Second synthetic intro sentence describing domain Y."),
            ("II. METHODOLOGY", "Reference methodology sentence explaining architecture Y."),
            ("III. ACKNOWLEDGEMENTS", "Reference acknowledgement thanking mock funding agency."),
        ],
        include_figure=False,
    )

    spec_a = analyze_paper_reference(ref_a)
    spec_b = analyze_paper_reference(ref_b)

    labels_a = [s.prompt_label for s in spec_a.sections]
    labels_b = [s.prompt_label for s in spec_b.sections]

    assert "I. INTRODUCTION" in labels_a
    assert "II. RELATED WORK" in labels_a
    assert "II. RELATED WORK" not in labels_b
    assert "III. ACKNOWLEDGEMENTS" in labels_b
    assert "Figure 1 Caption" in labels_a
    assert "Figure 1 Caption" not in labels_b
    assert "References" in labels_a
    assert spec_a.is_two_column_paper is True
    assert spec_a.page_size_name == "Letter"

    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)
    render_format_summary(spec_a, console=con)
    rendered = buf.getvalue()
    assert "Format Summary" in rendered
    assert "2 column(s)" in rendered
    assert "II. RELATED WORK" in rendered


def test_guided_collection_skip_draft_no_inventions_and_no_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`skip` yields highlighted placeholders; `draft` marks DRAFT - review & strips invented stats/cites."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    ws = tmp_path / "guided"
    ws.mkdir()
    add_allowed_root(str(ws))

    ref_pdf, ref_sents = _make_fake_two_col_paper(
        ws / "conf_ref.pdf",
        sections=[
            ("I. INTRODUCTION", "Sample reference intro text that must never leak into user plans."),
            ("II. EVALUATION", "Sample reference benchmark sentence comparing scores."),
        ],
    )

    # First prompt is Title, Authors, Abstract, Keywords, I. INTRODUCTION, Fig 1 Caption, II. EVALUATION, References
    # Answer map by prompt label keyword
    def _input(prompt: str) -> str:
        low = prompt.lower()
        if "title" in low:
            return "Test Person Lightweight Engine"
        if "authors" in low:
            return "Test Person, Example Company"
        if "abstract" in low:
            return "draft builds small engine cleanly with 3 modules"
        if "keywords" in low:
            return "skip"
        if "introduction" in low:
            return "We present a deterministic local tool for structured formatting."
        if "figure 1" in low:
            return "System block pipeline overview"
        if "evaluation" in low:
            return "skip"
        if "references" in low:
            return "[1] T. Person, 'Local Paper Formatting,' Example Venue."
        if "approve" in low:
            return "y"
        return "skip"

    prov = FakeDraftProvider()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True)
    project = asyncio.run(
        collect_paper_content(
            ref_path=ref_pdf,
            provider=prov,
            console=con,
            input_fn=_input,
        )
    )

    assert project.status == "approved"
    saved_file = get_paper_content_path(project.paper_id)
    assert saved_file.is_file()
    assert str(ws) not in str(saved_file) or ".spark" in str(saved_file)

    by_key = {e.key: e for e in project.entries}
    assert by_key["title"].content == "Test Person Lightweight Engine"
    assert by_key["keywords"].status == "placeholder"
    assert "[Placeholder:" in by_key["keywords"].content

    # Draft entry marked DRAFT - review and stripped of invented 99.4%, 2025, and [7] while keeping user's 3
    abs_entry = by_key["abstract"]
    assert abs_entry.status == "draft"
    assert "99.4" not in abs_entry.content
    assert "2025" not in abs_entry.content
    assert "[7]" not in abs_entry.content
    assert "DRAFT - review" in buf.getvalue()

    # Zero reference leakage anywhere in plan or saved content.json
    assert assert_no_reference_leakage(project) == []
    saved_txt = saved_file.read_text(encoding="utf-8")
    for s in ref_sents:
        assert s.lower() not in saved_txt.lower()


def test_all_paste_roman_heading_validation_and_resume_after_ctrl_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`all` paste parses headings, prompts add/merge/ignore on unknown Roman headings, and Ctrl+C resumes."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    ws = tmp_path / "paste_ws"
    ws.mkdir()
    add_allowed_root(str(ws))

    ref_pdf, _ = _make_fake_two_col_paper(
        ws / "ref.pdf",
        sections=[
            ("I. INTRODUCTION", "Reference intro sentence not to copy."),
            ("II. CONCLUSION", "Reference conclusion sentence not to copy."),
        ],
        include_figure=False,
    )

    # Phase 1: Simulate Ctrl+C at prompt 3 (after filling Title and Authors)
    answers_part1 = iter(["My Offline Paper", "Test Person"])

    def _interrupt_after_two(prompt: str) -> str:
        try:
            return next(answers_part1)
        except StopIteration:
            raise KeyboardInterrupt

    buf1 = StringIO()
    proj1 = asyncio.run(
        collect_paper_content(
            ref_path=ref_pdf,
            console=Console(file=buf1, force_terminal=False, no_color=True),
            input_fn=_interrupt_after_two,
        )
    )
    assert proj1.status == "in_progress"
    assert proj1.current_index == 2
    assert "spark paper --resume" in buf1.getvalue()

    # Phase 2: Resume via load -> continues at Abstract without re-asking Title/Authors, then uses `all @file`
    full_paper_file = ws / "full_paper.txt"
    full_paper_file.write_text(
        "# Abstract\n"
        "Resumed paper abstract content.\n\n"
        "# I. INTRODUCTION\n"
        "Resumed introduction body.\n\n"
        "# III. ETHICAL DISCUSSION\n"
        "Extra Roman section not present in the reference.\n\n"
        "# IV. FUTURE WORK\n"
        "Extra Roman section merged into conclusion.\n\n"
        "# II. CONCLUSION\n"
        "Final concluding remarks.\n\n"
        "# References\n"
        "[1] A. Researcher, 'Paper Title,' Conf.\n",
        encoding="utf-8",
    )

    prompts_resumed: list[str] = []

    def _resume_inputs(prompt: str) -> str:
        prompts_resumed.append(prompt)
        low = prompt.lower()
        if "roman heading" in low and "ethical discussion" in low:
            return "a"
        if "roman heading" in low and "future work" in low:
            return "m"
        if "merge 'iv. future work'" in low:
            return "2"
        if "approve" in low:
            return "y"
        if "abstract" in low:
            return f"all @{full_paper_file}"
        return "skip"

    buf2 = StringIO()
    proj2 = asyncio.run(
        collect_paper_content(
            resume_id=proj1.paper_id,
            console=Console(file=buf2, force_terminal=False, no_color=True),
            input_fn=_resume_inputs,
        )
    )
    assert proj2.status == "approved"
    # Title/Authors were NOT re-asked on resume
    assert not any("Content for 'Title'" in p for p in prompts_resumed)
    assert not any("Content for 'Authors" in p for p in prompts_resumed)

    reloaded = load_paper_project(proj1.paper_id)
    by_key = {e.key: e for e in reloaded.entries}
    assert by_key["title"].content == "My Offline Paper"
    assert by_key["abstract"].content == "Resumed paper abstract content."
    assert by_key["sec_1"].content == "Resumed introduction body."
    assert "Extra Roman section merged into conclusion." in by_key["sec_2"].content
    assert any("ETHICAL DISCUSSION" in e.label for e in reloaded.extra_sections)


def test_allowlist_yn_prompt_nl_routing_and_slash_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Allowlist [y/n] prompt works seamlessly for outside reference; NL routing & /paper work."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    (tmp_path / ".spark" / "config.toml").write_text('provider = "fake"\n', encoding="utf-8")

    outside_dir = tmp_path / "OutsideConf"
    outside_dir.mkdir()
    ref_pdf, _ = _make_fake_two_col_paper(
        outside_dir / "conf_paper.pdf",
        sections=[("I. INTRODUCTION", "Sample text.")],
        include_figure=False,
    )

    # 1. Registry + NL routing checks
    assert "/paper" in get_registered_slash_commands()
    r1 = classify_local_route(f"use the conference paper at {ref_pdf} as the format and write my paper")
    assert r1 is not None and r1["route"] == "paper_guided" and r1["ref"] == str(ref_pdf)

    r2 = classify_local_route(f"wrtie my papr using @{ref_pdf} in the same frmat")
    assert r2 is not None and r2["route"] == "paper_guided" and r2["ref"] == str(ref_pdf)

    # 2. InteractiveSession [y/n] allowlist recovery via NL prompt without retyping
    prompts_seen: list[str] = []
    answers = iter(["y", "Guided Title", "Test Person", "skip", "skip", "Intro text", "skip", "y"])

    def _fake_input(prompt: str = "") -> str:
        prompts_seen.append(prompt)
        try:
            return next(answers)
        except StopIteration:
            return "skip"

    monkeypatch.setattr("builtins.input", _fake_input)
    out_buf = StringIO()
    con = Console(file=out_buf, force_terminal=False, no_color=True)
    sess = InteractiveSession(console=con, input_fn=_fake_input)

    keep_going = sess.handle_line(
        f"use the conference paper at @{ref_pdf} as the format and write my paper"
    )
    assert keep_going is True
    assert any(f"{outside_dir.resolve()} is not allowed yet. Add it now? [y/n]" in p for p in prompts_seen)
    assert str(outside_dir.resolve()) in list_allowed_roots()
    captured = out_buf.getvalue() + capsys.readouterr().out
    assert "Paper plan approved and saved" in captured
    projects = list_paper_projects()
    assert len(projects) == 1
    assert projects[0].status == "approved"
    assert any(e.content == "Guided Title" for e in projects[0].entries)
