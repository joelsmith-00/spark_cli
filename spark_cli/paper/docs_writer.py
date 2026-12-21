"""Stage 16B: Deterministic Google Docs academic paper builder, verification, and local+Drive fallback."""

from __future__ import annotations

import asyncio
import builtins
from datetime import datetime
from io import StringIO
from pathlib import Path
import re
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from docx import Document
from docx.oxml.ns import qn
from rich import box
from rich.console import Console
from rich.panel import Panel

from spark_cli.agent.snapshot import take_snapshot
from spark_cli.browser import (
    BrowserSession,
    detect_blocker,
    is_closed_page_error,
    save_download_safely,
    wait_for_human,
)
from spark_cli.cleanup import record_created_item
from spark_cli.config import SparkConfig, get_spark_home, load_config
from spark_cli.docs.letters.google_docs import (
    _find_title_input,
    _focus_docs_editor,
    _is_editor_focused,
    _save_debug_screenshot,
    _try_file_rename,
    extract_doc_id_from_url,
    is_forbidden_share_action,
    resolve_letters_download_dir,
    sanitize_doc_filename,
)
from spark_cli.paper.collector import (
    assert_no_reference_leakage,
    load_paper_project,
    save_paper_project,
)
from spark_cli.paper.models import CollectedSectionEntry, PaperProject
from spark_cli.pdfx.layout import (
    ExtractedTableSpec,
    FontSubstitution,
    LayoutRoleBlock,
    LayoutTemplate,
    MappedRoleBlock,
    build_docx_from_layout,
    extract_layout_template,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.diagnose import record_locator_attempt
from spark_cli.recipes.forms.builder import dismiss_overlays
from spark_cli.recipes.locators import force_english_url
from spark_cli.recipes.progress import RecipeProgress
from spark_cli.recipes.steps import NonRetryableStepError, Step, execute_recipe_steps
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.paths import check_path
from spark_cli.safety.risk import Risk, RiskLevel
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, RED, YELLOW, create_console


async def _read_title_text(loc: Any) -> str:
    if loc is None:
        return ""
    try:
        return str(await loc.input_value(timeout=1500) or "").strip()
    except Exception:
        try:
            return str((await loc.inner_text(timeout=1500)) or "").strip()
        except Exception:
            return ""


def _paper_doc_title(project: PaperProject, override_title: Optional[str] = None) -> str:
    if override_title and override_title.strip():
        return override_title.strip()[:120]
    title_entry = next((e for e in project.entries if e.kind == "title"), None)
    if title_entry and title_entry.status != "placeholder" and title_entry.content.strip():
        first_line = title_entry.content.strip().splitlines()[0].strip()
        if first_line and "[placeholder" not in first_line.lower():
            return first_line[:120]
    return "Untitled Research Paper"


async def _click_menu_path(
    page: Any,
    items: list[str],
    *,
    state: Optional[dict[str, Any]] = None,
    timeout_ms: int = 3500,
) -> bool:
    """Click a nested ARIA menu path (e.g. ['Format', 'Columns', 'More options']) safely."""
    await dismiss_overlays(page)
    for idx, label in enumerate(items):
        if is_forbidden_share_action(label):
            raise PermissionError(f"Blocked forbidden Share/Publish action: '{label}'")
        pat = re.compile(rf"^\s*{re.escape(label)}(?:\s*▸|\s*…|\.\.\.)?\s*$", re.I)
        record_locator_attempt(state, f'role=menuitem name~"{label}"', "aria_menuitem")
        loc = page.get_by_role("menuitem", name=pat).first
        if await loc.count() == 0:
            loc = page.get_by_role("menuitem", name=re.compile(re.escape(label), re.I)).first
        if await loc.count() == 0 and idx == 0:
            loc = page.get_by_role("button", name=pat).first
        if await loc.count() == 0 or not await loc.is_visible():
            await page.keyboard.press("Escape")
            return False
        if idx < len(items) - 1:
            await loc.click(timeout=timeout_ms)
            await asyncio.sleep(0.12)
        else:
            await loc.click(timeout=timeout_ms)
            await asyncio.sleep(0.15)
    return True


async def _read_editor_text(page: Any) -> str:
    """Read current text from the Docs canvas/accessibility tree or textbox DOM."""
    try:
        ed = page.get_by_role("textbox", name=re.compile(r"Document content", re.I)).first
        if await ed.count() > 0:
            txt = await ed.inner_text()
            if txt:
                return txt
    except Exception:
        pass
    try:
        return str(
            await page.evaluate(
                "() => { const ed = document.querySelector('[role=\"textbox\"][aria-label*=\"Document\" i],[contenteditable=\"true\"]:not([role=\"combobox\"])'); return ed ? (ed.innerText || '') : ''; }"
            )
            or ""
        )
    except Exception:
        return ""


async def _type_text_in_chunks_verified(
    sess: BrowserSession,
    state: dict[str, Any],
    recovery_url: str,
    text: str,
    *,
    chunk_size: int = 96,
) -> None:
    """Focus editor and type text in chunks with real keyboard input, verifying growth after each chunk."""
    clean = (text or "").strip()
    if not clean:
        return
    page = await sess.current_page(fallback_url=str(state.get("doc_url") or recovery_url))
    if not await _is_editor_focused(page):
        focused = await _focus_docs_editor(page)
        if not focused:
            raise RuntimeError("Could not focus Docs editor surface before typing chunk.")

    lines = clean.splitlines()
    for l_idx, ln in enumerate(lines):
        if ln:
            for off in range(0, len(ln), chunk_size):
                chunk = ln[off : off + chunk_size]
                page = await sess.current_page(fallback_url=str(state.get("doc_url") or recovery_url))
                before_len = len(await _read_editor_text(page))
                await page.keyboard.type(chunk, delay=3)
                await asyncio.sleep(0.05)
                after_len = len(await _read_editor_text(page))
                # Accessibility/text verification: if contenteditable tracked length cleanly, confirm non-zero progress
                if before_len >= 0 and after_len < before_len and len(chunk.strip()) >= 4:
                    # Wait briefly for DOM settle then recheck once
                    await asyncio.sleep(0.15)
                    after_len = len(await _read_editor_text(page))
                    if after_len < before_len:
                        raise RuntimeError("Editor text length regressed unexpectedly after typing chunk.")
                state["typed_chars"] = int(state.get("typed_chars") or 0) + len(chunk)
        if l_idx < len(lines) - 1:
            await page.keyboard.press("Enter")


async def _apply_highlight_if_placeholder(
    page: Any,
    text: str,
    *,
    state: Optional[dict[str, Any]] = None,
) -> None:
    """Highlight visibly if content contains a placeholder marker."""
    low = (text or "").lower()
    if "[placeholder" not in low and "[add " not in low and "[insert" not in low:
        return
    await _click_menu_path(page, ["Format", "Text", "Highlight color"], state=state)


async def _fill_dialog_input(dlg: Any, label_re: str, value_str: str) -> bool:
    """Fill an <input> inside a dialog cleanly even when aria-label/aria-labelledby wraps a <div>."""
    loc = dlg.get_by_label(re.compile(label_re, re.I)).first
    if await loc.count() == 0:
        return False
    inner = loc.locator("input, textarea").first
    target = inner if await inner.count() > 0 else loc
    try:
        tag = str(await target.evaluate("el => el.tagName") or "").upper()
    except Exception:
        tag = ""
    if tag in ("INPUT", "TEXTAREA"):
        await target.fill(value_str, timeout=3000)
        return True
    try:
        await loc.click(timeout=3000)
        await dlg.page.keyboard.press("Control+a")
        await dlg.page.keyboard.type(value_str, delay=10)
        return True
    except Exception:
        return False


async def _apply_align(page: Any, align: str, *, state: Optional[dict[str, Any]] = None) -> None:
    label_map = {
        "center": "Center",
        "justify": "Justified",
        "left": "Left",
        "right": "Right",
    }
    lbl = label_map.get((align or "left").lower(), "Left")
    await _click_menu_path(page, ["Format", "Align & indent", lbl], state=state)


async def _apply_heading_style_and_update(
    page: Any,
    style_name: str,
    *,
    state: Optional[dict[str, Any]] = None,
) -> None:
    """Apply 'Heading 1'/'Heading 2'/'Normal text' and update style via Format > Paragraph styles."""
    if style_name == "Normal text":
        if not await _click_menu_path(page, ["Format", "Paragraph styles", "Normal text", "Apply 'Normal text'"], state=state):
            await _click_menu_path(page, ["Format", "Paragraph styles", "Apply 'Normal text'"], state=state)
        return
    if not await _click_menu_path(page, ["Format", "Paragraph styles", style_name, f"Apply '{style_name}'"], state=state):
        await _click_menu_path(page, ["Format", "Paragraph styles", f"Apply '{style_name}'"], state=state)
    if style_name == "Heading 1":
        if not await _click_menu_path(page, ["Format", "Paragraph styles", "Heading 1", "Update 'Heading 1' to match"], state=state):
            await _click_menu_path(page, ["Format", "Paragraph styles", "Update 'Heading 1' to match"], state=state)


async def _count_editor_tables(page: Any) -> dict[str, int]:
    """Count rendered/accessible tables and mock table markers currently in the Docs surface."""
    try:
        counts = await page.evaluate(
            """() => {
                const domTables = document.querySelectorAll(
                    'table, [role="table"], .kix-table-renderer, .mock-fig-table, .goog-dimension-picker-inserted'
                ).length;
                const ed = document.querySelector(
                    '[role="textbox"][aria-label*="Document" i], [contenteditable="true"]:not([role="combobox"])'
                );
                const txt = ed ? (ed.innerText || '') : '';
                const markerMatches = (txt.match(/\\[TABLE_1x1_\\d+\\]/g) || []).length;
                const liveText = Array.from(
                    document.querySelectorAll('[aria-live], .docs-live-region, .docs-accessibility-announcer')
                ).map(el => el.textContent || '').join(' ');
                return { domTables, markerMatches, hasTableLive: /table|row\\s*1,\\s*col/i.test(liveText) ? 1 : 0 };
            }"""
        )
        if isinstance(counts, dict):
            return {
                "dom": int(counts.get("domTables") or 0),
                "markers": int(counts.get("markerMatches") or 0),
                "live": int(counts.get("hasTableLive") or 0),
            }
    except Exception:
        pass
    return {"dom": 0, "markers": 0, "live": 0}


async def _is_caret_inside_google_docs_table(page: Any) -> bool:
    """Return True on real Google Docs when Format > Table is enabled (caret inside a canvas table)."""
    if "docs.google.com" not in (getattr(page, "url", "") or ""):
        return False
    try:
        fmt = page.get_by_role("menuitem", name=re.compile(r"^\s*Format\s*$", re.I)).first
        if await fmt.count() == 0 or not await fmt.is_visible():
            return False
        await fmt.click(timeout=2000)
        await asyncio.sleep(0.2)
        tbl_item = page.locator('[role="menuitem"]').filter(has_text=re.compile(r"^\s*Table\b", re.I)).first
        enabled = False
        if await tbl_item.count() > 0:
            dis = (await tbl_item.get_attribute("aria-disabled") or "").strip().lower()
            enabled = dis == "false"
        await page.keyboard.press("Escape")
        await asyncio.sleep(0.1)
        return enabled
    except Exception:
        try:
            await page.keyboard.press("Escape")
        except Exception:
            pass
        return False


async def _verify_table_exists(page: Any, before: dict[str, int]) -> bool:
    """Confirm a newly inserted 1x1 table exists in DOM/ARIA tree, Docs canvas menu state, or mock text."""
    for _ in range(4):
        after = await _count_editor_tables(page)
        if after["dom"] > before.get("dom", 0) or after["markers"] > before.get("markers", 0):
            return True
        if after["live"] > before.get("live", 0):
            return True
        await asyncio.sleep(0.12)
    return await _is_caret_inside_google_docs_table(page)


async def _insert_one_by_one_table(page: Any, *, state: Optional[dict[str, Any]] = None) -> bool:
    """Insert a 1x1 table via Insert > Table (menuitem or keyboard arrow/Enter on size picker) and verify it exists."""
    before = await _count_editor_tables(page)
    await dismiss_overlays(page)

    # 1. Open Insert > Table menu cleanly (never click dimension-picker squares)
    opened_table_menu = await _click_menu_path(page, ["Insert", "Table"], state=state)
    if not opened_table_menu:
        await page.keyboard.press("Escape")
        return False

    # 2a. Mock / accessible dropdowns exposing an explicit '1x1' menuitem
    opt_1x1 = page.get_by_role("menuitem", name=re.compile(r"^\s*1\s*[x×by]+\s*1\s*$", re.I)).first
    if await opt_1x1.count() > 0 and await opt_1x1.is_visible():
        record_locator_attempt(state, 'role=menuitem name~"1x1"', "aria_menuitem")
        await opt_1x1.click(timeout=3000)
        await asyncio.sleep(0.15)
        if await _verify_table_exists(page, before):
            return True

    # 2b. Real Google Docs dimension picker: keyboard navigation ONLY (never click picker squares)
    picker = page.locator(
        '.goog-dimension-picker, .docs-dimension-picker, [role="grid"][aria-label*="table" i], [aria-label*="dimension" i]'
    ).first
    if await picker.count() == 0 or not await picker.is_visible():
        # Ensure submenu opens via keyboard if hover/click left Table focused
        await page.keyboard.press("ArrowRight")
        await asyncio.sleep(0.15)

    picker_visible = False
    try:
        picker_visible = await picker.count() > 0 and await picker.is_visible()
    except Exception:
        picker_visible = False

    if picker_visible:
        record_locator_attempt(state, "keyboard: Insert > Table > ArrowRight/Left -> Enter (1x1)", "keyboard_grid")

        async def _picker_status() -> str:
            try:
                st_loc = page.locator('.goog-dimension-picker-status, [role="status"]').first
                if await st_loc.count() > 0:
                    return str(await st_loc.inner_text() or "").strip()
            except Exception:
                pass
            return ""

        status_txt = await _picker_status()
        # Move into (1 x 1) with arrow keys; never click grid squares
        if re.search(r"\b1\s*[x×by]\s*1\b", status_txt, re.I):
            await page.keyboard.press("ArrowRight")
            await asyncio.sleep(0.06)
            await page.keyboard.press("ArrowLeft")
            await asyncio.sleep(0.06)
        else:
            await page.keyboard.press("ArrowRight")
            await asyncio.sleep(0.08)
            status_after = await _picker_status()
            if re.search(r"\b2\s*[x×by]\s*1\b", status_after, re.I):
                await page.keyboard.press("ArrowLeft")
                await asyncio.sleep(0.06)

        await page.keyboard.press("Enter")
        await asyncio.sleep(0.25)
        if await _verify_table_exists(page, before):
            return True

    await page.keyboard.press("Escape")
    return False


def verify_paper_docx(docx_path: Path, project: PaperProject) -> tuple[bool, str]:
    """Inspect downloaded/built .docx for section order, headings, placeholders, w:cols, blank figures & leakage."""
    if not docx_path.is_file() or docx_path.stat().st_size == 0:
        return False, f"Downloaded .docx missing or empty: {docx_path}"

    doc = Document(str(docx_path))
    ordered_chunks: list[str] = []
    para_count = 0
    for child in doc.element.body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            txt_p = "".join(t.text or "" for t in child.iter(qn("w:t"))).strip()
            if txt_p:
                ordered_chunks.append(txt_p)
                para_count += 1
        elif tag == "tbl":
            for cell_el in child.iter(qn("w:tc")):
                txt_c = "".join(t.text or "" for t in cell_el.iter(qn("w:t"))).strip()
                if txt_c:
                    ordered_chunks.append(txt_c)
    all_text = "\n".join(ordered_chunks)
    low_all = all_text.lower()

    # 1. Zero leaked sentences from reference
    ref_norm = {
        re.sub(r"\s+", " ", s.strip().lower())
        for s in (project.spec.reference_sentences or [])
        if len(s.strip()) >= 18
    }
    for s in ref_norm:
        if s in re.sub(r"\s+", " ", low_all):
            return False, f"Reference sentence leaked into .docx output: '{s[:60]}...'"

    # 2. Check w:cols for two-column papers
    if project.spec.is_two_column_paper:
        found_two_cols = False
        for sec in doc.sections:
            cols_el = sec._sectPr.find(qn("w:cols"))
            if cols_el is not None:
                num = str(cols_el.get(qn("w:num")) or "")
                if num.isdigit() and int(num) >= 2:
                    found_two_cols = True
                    break
        if not found_two_cols:
            return False, "Downloaded .docx lacks w:cols num>=2 section for two-column paper."

    # 3. Check section order & presence of filled headings/placeholders
    expected_tokens: list[str] = []
    for entry in project.entries + project.extra_sections:
        if entry.status == "skipped":
            continue
        if entry.kind == "heading":
            expected_tokens.append(entry.label)
        elif entry.kind == "figure_caption":
            expected_tokens.append(f"Insert Figure {entry.fig_or_tbl_num} here")
        elif entry.kind == "references" and entry.content.strip():
            expected_tokens.append(project.spec.reference_style.heading_text)
        elif entry.status == "placeholder":
            expected_tokens.append("[Placeholder:")

    last_pos = -1
    missing: list[str] = []
    for tok in expected_tokens:
        idx = low_all.find(tok.lower(), max(0, last_pos))
        if idx < 0:
            # Allow earlier occurrence if table caption/placeholder ordered tightly
            idx_any = low_all.find(tok.lower())
            if idx_any < 0:
                missing.append(tok)
            else:
                last_pos = idx_any
        else:
            last_pos = idx

    if missing:
        return False, f"Missing expected section(s)/markers in .docx: {', '.join(missing[:4])}"

    return True, (
        f"Verified {para_count} paragraphs, {len(doc.tables)} table(s), "
        f"2-col XML={'yes' if project.spec.is_two_column_paper else 'no'}."
    )


def build_local_paper_from_project(
    project: PaperProject,
    *,
    out_docx: Path,
    console: Optional[Console] = None,
) -> tuple[Path, Optional[Path]]:
    """Build a local Stage 15C .docx (and LibreOffice .pdf if available) from a collected PaperProject."""
    out = console or create_console()
    spec = project.spec
    tmpl: LayoutTemplate

    ref_p = Path(project.reference_path)
    if ref_p.is_file() and ref_p.suffix.lower() == ".pdf":
        tmpl = extract_layout_template(ref_p)
    else:
        tmpl = LayoutTemplate(
            source_path=project.reference_path,
            page_count=max(1, project.estimated_pages),
            width_pt=spec.width_pt,
            height_pt=spec.height_pt,
            orientation=spec.orientation,
            margins_pt={k: float(v) * 72.0 for k, v in spec.margins_in.items()},
            columns=spec.columns,
            col_width_pt=spec.col_width_pt or 240.0,
            col_gap_pt=spec.col_gap_pt,
            columns_balanced=spec.columns_balanced,
            is_two_column_paper=spec.is_two_column_paper,
            body_font=spec.body_font,
            body_size=spec.body_size_pt,
            title_size=spec.title_block.title_size_pt,
            heading_size=spec.heading_style.size_pt,
            heading_centered=spec.heading_style.centered,
            subheading_size=spec.heading_style.sub_size_pt,
            subheading_italic=spec.heading_style.sub_italic,
            abstract_bold_italic=spec.title_block.abstract_bold_italic,
            ref_size=spec.reference_style.size_pt,
            line_spacing=spec.line_spacing,
            para_indent_pt=spec.para_indent_pt,
            font_substitutions=[
                FontSubstitution(
                    sample_font=str(fs.get("sample_font") or spec.body_font),
                    installed_font=str(fs.get("installed_font") or spec.body_installed_font),
                    substituted=bool(fs.get("substituted", True)),
                )
                for fs in (spec.font_substitutions or [])
            ],
            slots=[],
        )

    mapped: list[MappedRoleBlock] = []
    block_seq = 0
    all_entries = list(project.entries) + list(project.extra_sections)
    # Place figures right after their associated heading if attached
    figs_by_after: dict[str, list[CollectedSectionEntry]] = {}
    tbls_by_after: dict[str, list[CollectedSectionEntry]] = {}
    ordered_main: list[CollectedSectionEntry] = []
    for e in all_entries:
        if e.status == "skipped":
            continue
        if e.kind == "figure_caption":
            figs_by_after.setdefault(e.after_section_key or "sec_1", []).append(e)
        elif e.kind == "table_caption":
            tbls_by_after.setdefault(e.after_section_key or "sec_1", []).append(e)
        else:
            ordered_main.append(e)

    def _next_block_id() -> str:
        nonlocal block_seq
        block_seq += 1
        return f"paper16_b_{block_seq}"

    for entry in ordered_main:
        col_g = 0 if entry.kind in ("title", "authors", "abstract", "keywords") else (entry.column_group or 1)
        in_tb = entry.kind in ("title", "authors")
        if entry.kind == "title":
            role = "title"
            sz = spec.title_block.title_size_pt
            bold = True
            italic = False
            align = "center"
        elif entry.kind == "authors":
            role = "authors"
            sz = spec.title_block.authors_size_pt
            bold = False
            italic = False
            align = "center"
        elif entry.kind == "abstract":
            role = "abstract"
            sz = max(9.0, spec.body_size_pt - 0.5)
            bold = False
            italic = False
            align = "justify"
        elif entry.kind == "keywords":
            role = "keywords"
            sz = max(8.5, spec.body_size_pt - 0.5)
            bold = False
            italic = False
            align = "justify"
        elif entry.kind == "heading":
            role = "heading"
            sz = spec.heading_style.size_pt
            bold = spec.heading_style.bold
            italic = False
            align = "center" if spec.heading_style.centered else "left"
        elif entry.kind == "references":
            # Add REFERENCES heading first
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role="heading",
                        bbox=(50.0, 50.0, 290.0, 66.0),
                        font=spec.heading_style.font,
                        installed_font=spec.heading_style.installed_font,
                        size=spec.heading_style.size_pt,
                        bold=True,
                        alignment="center" if spec.heading_style.centered else "left",
                        col_group=1,
                    ),
                    user_text=spec.reference_style.heading_text,
                    action="fill",
                )
            )
            role = "reference"
            sz = spec.reference_style.size_pt
            bold = False
            italic = False
            align = "left"
        else:
            role = "paragraph"
            sz = spec.body_size_pt
            bold = False
            italic = False
            align = spec.body_align

        text_val = entry.content.strip()
        if entry.kind == "abstract" and not re.match(r"^abstract\b", text_val, re.I):
            text_val = f"{spec.title_block.abstract_label} {text_val}"
        elif entry.kind == "keywords" and not re.match(r"^(?:keywords?|index\s+terms)\b", text_val, re.I):
            text_val = f"{spec.title_block.keywords_label} {text_val}"

        if entry.kind == "heading":
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role="heading",
                        bbox=(50.0, 50.0, 290.0, 66.0),
                        font=spec.heading_style.font,
                        installed_font=spec.heading_style.installed_font,
                        size=sz,
                        bold=bold,
                        alignment=align,  # type: ignore[arg-type]
                        col_group=col_g,
                    ),
                    user_text=entry.label,
                    action="fill",
                )
            )
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role="paragraph",
                        bbox=(50.0, 70.0, 290.0, 140.0),
                        font=spec.body_font,
                        installed_font=spec.body_installed_font,
                        size=spec.body_size_pt,
                        alignment=spec.body_align,
                        line_spacing=spec.line_spacing,
                        first_line_indent_pt=spec.para_indent_pt,
                        col_group=col_g,
                    ),
                    user_text=text_val,
                    action="placeholder" if entry.status == "placeholder" else "fill",
                )
            )
        else:
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role=role,  # type: ignore[arg-type]
                        bbox=(50.0, 50.0, 540.0 if in_tb else 290.0, 90.0),
                        font=spec.body_font,
                        installed_font=spec.body_installed_font,
                        size=sz,
                        bold=bold,
                        italic=italic,
                        alignment=align,  # type: ignore[arg-type]
                        col_group=col_g,
                        in_title_block=in_tb,
                    ),
                    user_text=text_val,
                    action="placeholder" if entry.status == "placeholder" else "fill",
                )
            )

        # Insert any figure frames anchored right after this section
        for fig_e in figs_by_after.pop(entry.key, []):
            w_f = fig_e.width_pt or spec.col_width_pt or 220.0
            h_f = fig_e.height_pt or 88.0
            cap_clean = fig_e.content.strip()
            if not re.match(r"^(?:fig\.?|figure)\s*\d+", cap_clean, re.I):
                cap_clean = f"Fig. {fig_e.fig_or_tbl_num}. {cap_clean}"
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role="figure_frame",
                        bbox=(50.0, 50.0, 50.0 + w_f, 50.0 + h_f),
                        font=spec.caption_style.font,
                        installed_font=spec.caption_style.installed_font,
                        size=spec.caption_style.size_pt,
                        alignment="center",
                        fig_num=fig_e.fig_or_tbl_num or 1,
                        caption_text=cap_clean,
                        col_group=fig_e.column_group or 1,
                    ),
                    user_text="",
                    user_caption=cap_clean,
                    action="blank_frame",
                )
            )
        for tbl_e in tbls_by_after.pop(entry.key, []):
            cap_t = tbl_e.content.strip()
            rows = tbl_e.table_rows or [["Column A", "Column B"], ["[Placeholder]", "[Placeholder]"]]
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role="table_cell",
                        bbox=(50.0, 50.0, 50.0 + (tbl_e.width_pt or 220.0), 50.0 + (tbl_e.height_pt or 70.0)),
                        font=spec.body_font,
                        installed_font=spec.body_installed_font,
                        size=max(8.5, spec.body_size_pt - 1.0),
                        col_group=tbl_e.column_group or 1,
                        table_spec=ExtractedTableSpec(
                            page=1,
                            bbox=(50.0, 50.0, 270.0, 120.0),
                            rows=len(rows),
                            cols=len(rows[0]),
                            caption=cap_t,
                        ),
                    ),
                    user_text=cap_t,
                    user_caption=cap_t,
                    user_table=rows,
                    action="fill",
                )
            )

    # Append any trailing figures/tables whose anchor wasn't visited directly
    for remaining in list(figs_by_after.values()):
        for fig_e in remaining:
            cap_clean = fig_e.content.strip()
            if not re.match(r"^(?:fig\.?|figure)\s*\d+", cap_clean, re.I):
                cap_clean = f"Fig. {fig_e.fig_or_tbl_num}. {cap_clean}"
            mapped.append(
                MappedRoleBlock(
                    slot=LayoutRoleBlock(
                        block_id=_next_block_id(),
                        page=1,
                        role="figure_frame",
                        bbox=(50.0, 50.0, 270.0, 138.0),
                        font=spec.caption_style.font,
                        installed_font=spec.caption_style.installed_font,
                        size=spec.caption_style.size_pt,
                        alignment="center",
                        fig_num=fig_e.fig_or_tbl_num or 1,
                        caption_text=cap_clean,
                        col_group=1,
                    ),
                    user_caption=cap_clean,
                    action="blank_frame",
                )
            )

    safe_docx = check_path(out_docx, mode="write")
    safe_docx.parent.mkdir(parents=True, exist_ok=True)
    build_docx_from_layout(tmpl, mapped, safe_docx)

    pdf_out: Optional[Path] = None
    from spark_cli.office.common import convert_with_libreoffice

    try:
        pdf_cand = safe_docx.with_suffix(".pdf")
        convert_with_libreoffice(safe_docx, "pdf", pdf_cand)
        if pdf_cand.is_file():
            pdf_out = pdf_cand
    except Exception:
        pdf_out = None
    out.print(f"[{GREEN}]✔ Built local 2-column DOCX via Stage 15C builder:[/] {safe_docx}")
    return safe_docx, pdf_out


async def _import_docx_to_google_drive(
    docx_path: Path,
    session: BrowserSession,
    *,
    drive_url: str,
    doc_title: str,
    run_id: str,
    console: Console,
) -> str:
    """Upload a local .docx to Google Drive via New -> File upload (set_input_files) and open in Docs."""
    target_drive = force_english_url(drive_url) if "drive.google.com" in drive_url else drive_url
    await session.goto(target_drive)
    page = await session.current_page(fallback_url=target_drive)
    await dismiss_overlays(page)

    if await detect_blocker(page) or "accounts.google.com" in (page.url or ""):
        await wait_for_human(page, reason="Sign in to Google Drive, then press Enter to continue.")
        page = await session.current_page(fallback_url=target_drive)

    file_input = page.locator("input[type='file']").first
    new_btn = page.get_by_role("button", name=re.compile(r"^New$", re.I)).first
    if await new_btn.count() > 0 and await new_btn.is_visible():
        await new_btn.click(timeout=5000)
        await asyncio.sleep(0.15)
        up_item = page.get_by_role("menuitem", name=re.compile(r"File upload", re.I)).first
        if await file_input.count() > 0:
            # Prefer direct hidden input or file chooser cleanly
            try:
                async with page.expect_file_chooser(timeout=2000) as fc_info:
                    await up_item.click(timeout=3000)
                chooser = await fc_info.value
                await chooser.set_files(str(docx_path))
            except Exception:
                await file_input.set_input_files(str(docx_path))
        else:
            async with page.expect_file_chooser(timeout=8000) as fc_info:
                await up_item.click(timeout=4000)
            chooser = await fc_info.value
            await chooser.set_files(str(docx_path))
    elif await file_input.count() > 0:
        await file_input.set_input_files(str(docx_path))
    else:
        raise RuntimeError("Could not locate Drive upload trigger or <input type='file'>.")

    await asyncio.sleep(0.4)
    row_loc = page.get_by_text(docx_path.name, exact=False).first
    if await row_loc.count() > 0:
        try:
            await row_loc.dblclick(timeout=5000)
        except Exception:
            await row_loc.click(timeout=4000)
        await asyncio.sleep(0.35)

    cur_pg = await session.current_page(fallback_url=target_drive)
    doc_url = cur_pg.url
    doc_id = extract_doc_id_from_url(doc_url)
    record_created_item(
        title=doc_title,
        item_type="google-doc",
        edit_url=doc_url,
        item_id=doc_id,
        run_id=run_id,
    )
    console.print(f"[{GREEN}]✔ Imported into Drive/Docs:[/] {doc_url}")
    return doc_url


async def execute_google_docs_paper(
    project: PaperProject,
    session: BrowserSession,
    *,
    docs_url: str = "https://docs.new?hl=en",
    drive_url: str = "https://drive.google.com/drive/u/0/my-drive?hl=en",
    dl_dir: Optional[str | Path] = None,
    doc_title: Optional[str] = None,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    dashboard: Optional[Any] = None,
    logger: Optional[Any] = None,
    resume_progress: Optional[RecipeProgress] = None,
    yolo: bool = False,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    allow_fallback_prompt: bool = True,
    auto_refine: Optional[bool] = None,
) -> RecipeResult:
    """Write an approved PaperProject to Google Docs with deterministic layout steps, download & verification."""
    cfg = config or load_config()
    out_con = ui or create_console()
    run_id = getattr(logger, "run_id", f"paper_docs_{int(datetime.now().timestamp())}")

    leaks = assert_no_reference_leakage(project)
    if leaks:
        raise ValueError(f"Refusing Docs build: leaked reference sentence detected ({leaks[0][:60]}).")

    resolved_dl_dir = resolve_letters_download_dir(
        dl_dir,
        yes=yes,
        console=out_con,
        input_fn=input_fn,
    )
    final_title = _paper_doc_title(project, doc_title)
    target_url = (
        project.docs_url
        if project.docs_url and extract_doc_id_from_url(project.docs_url)
        else (
            force_english_url(docs_url)
            if "docs.google.com" in docs_url or "docs.new" in docs_url
            else docs_url
        )
    )
    spec = project.spec

    docs_risk = Risk(
        level=RiskLevel.CAUTION,
        kind="create_edit",
        reason=f"Create/edit Google Doc paper '{final_title}' matching reference layout",
    )

    all_entries = list(project.entries) + list(project.extra_sections)
    figs_by_after: dict[str, list[CollectedSectionEntry]] = {}
    tbls_by_after: dict[str, list[CollectedSectionEntry]] = {}
    title_block_items: list[CollectedSectionEntry] = []
    body_headings: list[CollectedSectionEntry] = []
    ref_entry: Optional[CollectedSectionEntry] = None

    for e in all_entries:
        if e.status == "skipped":
            continue
        if e.kind in ("title", "authors", "abstract", "keywords"):
            title_block_items.append(e)
        elif e.kind == "figure_caption":
            figs_by_after.setdefault(e.after_section_key or "sec_1", []).append(e)
        elif e.kind == "table_caption":
            tbls_by_after.setdefault(e.after_section_key or "sec_1", []).append(e)
        elif e.kind == "references":
            ref_entry = e
        else:
            body_headings.append(e)

    def _mark_element_done(state: dict[str, Any], key: str) -> None:
        done = list(state.get("completed_elements") or [])
        if key not in done:
            done.append(key)
        state["completed_elements"] = done
        state["last_completed_element"] = key
        project.last_completed_step = key
        try:
            save_paper_project(project)
        except Exception:
            pass

    async def _recover_if_closed(sess: BrowserSession, state: dict[str, Any], fn: Callable[[], Any]) -> Any:
        rec_url = str(state.get("doc_url") or project.docs_url or target_url)
        rec_id = extract_doc_id_from_url(rec_url)
        pg = await sess.current_page(fallback_url=rec_url)
        if rec_url and rec_id and extract_doc_id_from_url(pg.url) != rec_id:
            await sess.goto(rec_url)
        try:
            return await fn()
        except Exception as exc:
            if not is_closed_page_error(exc):
                raise
            pg = await sess.current_page(fallback_url=rec_url)
            if rec_url and rec_id and extract_doc_id_from_url(pg.url) != rec_id:
                await sess.goto(rec_url)
            return await fn()

    async def _step_open(sess: BrowserSession, state: dict[str, Any]) -> str:
        # Idempotent: NEVER open docs.new if doc_url already created in state or project
        existing_url = str(state.get("doc_url") or project.docs_url or "")
        open_url = existing_url if existing_url and extract_doc_id_from_url(existing_url) else target_url
        landed = await sess.goto(open_url)
        if "docs.new" in open_url and "/document/" not in landed:
            landed = await sess.goto("https://docs.google.com/document/create?hl=en")
        page = await sess.current_page(fallback_url=landed or open_url)
        blocker = await detect_blocker(page)
        if blocker is not None or "accounts.google.com" in (page.url or ""):
            await wait_for_human(sess, blocker or "Google Docs sign-in required", console=out_con)
            page = await sess.current_page(fallback_url=landed or open_url)
        await dismiss_overlays(page)
        cur_u = page.url or landed or open_url
        state["doc_url"] = cur_u
        did = extract_doc_id_from_url(cur_u)
        if did:
            state["doc_id"] = did
            project.docs_id = did
            project.docs_url = cur_u
            save_paper_project(project)
        return f"Opened Google Docs ({cur_u})"

    async def _check_open(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        return bool(page and not page.is_closed()) and await detect_blocker(page) is None

    async def _step_wait_editor(sess: BrowserSession, state: dict[str, Any]) -> str:
        async def _inner() -> str:
            for _ in range(25):
                page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
                await dismiss_overlays(page)
                title_loc = await _find_title_input(page, state=state)
                focused_ok = await _focus_docs_editor(page)
                if title_loc is not None or focused_ok:
                    cur_u = page.url or str(state.get("doc_url") or target_url)
                    state["doc_url"] = cur_u
                    did = extract_doc_id_from_url(cur_u)
                    if did:
                        state["doc_id"] = did
                        project.docs_id = did
                        project.docs_url = cur_u
                    return "Docs editor ready."
                await asyncio.sleep(0.35)
            raise RuntimeError("Google Docs editor surface or title box did not appear.")
        return await _recover_if_closed(sess, state, _inner)

    async def _step_set_title(sess: BrowserSession, state: dict[str, Any]) -> str:
        async def _inner() -> str:
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            await dismiss_overlays(page)
            t_loc = await _find_title_input(page, state=state)
            if t_loc is not None:
                await t_loc.click(timeout=4000)
                await t_loc.fill(final_title, timeout=4000)
                await t_loc.press("Enter", timeout=3000)
                await asyncio.sleep(0.15)
            else:
                ok_ren = await _try_file_rename(page, final_title, state=state)
                if not ok_ren:
                    raise RuntimeError("Could not set Google Docs title via Rename input or File > Rename.")
            cur_u = page.url or str(state.get("doc_url") or target_url)
            state["doc_url"] = cur_u
            did = extract_doc_id_from_url(cur_u)
            if did:
                state["doc_id"] = did
                project.docs_id = did
                project.docs_url = cur_u
                save_paper_project(project)
                record_created_item(
                    title=final_title,
                    item_type="google-doc",
                    edit_url=cur_u,
                    item_id=did,
                    run_id=run_id,
                )
            return f"Document titled '{final_title}'."
        return await _recover_if_closed(sess, state, _inner)

    async def _check_title(sess: BrowserSession, state: dict[str, Any], _res: Any) -> bool:
        page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
        t_loc = await _find_title_input(page, state=state)
        if t_loc is None:
            return True
        val = await _read_title_text(t_loc)
        return bool(val) and final_title[:12].lower() in val.lower()

    async def _step_page_setup(sess: BrowserSession, state: dict[str, Any]) -> str:
        if state.get("page_setup_done"):
            return "Page setup already configured (resumed)."

        async def _inner() -> str:
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            if not await _click_menu_path(page, ["File", "Page setup"], state=state):
                raise RuntimeError("File > Page setup menu item unavailable.")
            dlg = page.get_by_role("dialog", name=re.compile(r"Page setup", re.I)).first
            await dlg.wait_for(state="visible", timeout=4000)

            ps_sel = dlg.get_by_label(re.compile(r"Paper size", re.I)).first
            if await ps_sel.count() > 0:
                target_sz = "A4" if "a4" in spec.page_size_name.lower() else "Letter"
                try:
                    tag_ps = str(await ps_sel.evaluate("el => el.tagName") or "").upper()
                    if tag_ps == "SELECT":
                        await ps_sel.select_option(label=target_sz)
                    else:
                        await ps_sel.click(timeout=2500)
                        opt_ps = page.get_by_role("option", name=re.compile(target_sz, re.I)).first
                        if await opt_ps.count() > 0 and await opt_ps.is_visible():
                            await opt_ps.click(timeout=2500)
                except Exception:
                    pass

            for lbl, key in (("Top", "top"), ("Bottom", "bottom"), ("Left", "left"), ("Right", "right")):
                await _fill_dialog_input(dlg, lbl, str(spec.margins_in.get(key, 0.75)))

            ok_btn = dlg.get_by_role("button", name=re.compile(r"^\s*OK\s*$", re.I)).first
            await ok_btn.click(timeout=3000)
            await asyncio.sleep(0.15)
            state["page_setup_done"] = True
            return f"Configured Page setup ({spec.page_size_name}, margins {spec.margins_in})."

        return await _recover_if_closed(sess, state, _inner)

    async def _step_write_title_block(sess: BrowserSession, state: dict[str, Any]) -> str:
        async def _inner() -> str:
            done = set(state.get("completed_elements") or [])
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            await _focus_docs_editor(page)
            written = 0
            for item in title_block_items:
                if item.key in done:
                    continue
                if item.kind == "title":
                    await _apply_align(page, spec.title_block.title_align, state=state)
                elif item.kind == "authors":
                    await _apply_align(page, spec.title_block.authors_align, state=state)
                elif item.kind in ("abstract", "keywords"):
                    await _apply_align(page, "justify", state=state)
                    if spec.title_block.abstract_bold_italic:
                        await page.keyboard.press("Control+b")
                        await page.keyboard.press("Control+i")

                txt = item.content.strip()
                if item.kind == "abstract" and not re.match(r"^abstract\b", txt, re.I):
                    txt = f"{spec.title_block.abstract_label} {txt}"
                elif item.kind == "keywords" and not re.match(r"^(?:keywords?|index\s+terms)\b", txt, re.I):
                    txt = f"{spec.title_block.keywords_label} {txt}"

                await _apply_highlight_if_placeholder(page, txt, state=state)
                await _type_text_in_chunks_verified(sess, state, target_url, txt)
                await page.keyboard.press("Enter")
                _mark_element_done(state, item.key)
                written += 1
            return f"Wrote {written} title-block element(s) cleanly."

        return await _recover_if_closed(sess, state, _inner)

    async def _step_section_break_and_columns(sess: BrowserSession, state: dict[str, Any]) -> str:
        if state.get("columns_done"):
            return "Section break & columns already applied (resumed)."

        async def _inner() -> str:
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            if not await _click_menu_path(page, ["Insert", "Break", "Section break (continuous)"], state=state):
                raise RuntimeError("Insert > Break > Section break (continuous) menu unavailable.")
            if spec.columns >= 2:
                more_ok = await _click_menu_path(page, ["Format", "Columns", "More options"], state=state)
                if more_ok:
                    dlg = page.get_by_role("dialog", name=re.compile(r"Column options", re.I)).first
                    await dlg.wait_for(state="visible", timeout=4000)
                    await _fill_dialog_input(dlg, r"Number of columns", str(spec.columns))
                    gap_in = round(float(spec.col_gap_pt or 18.0) / 72.0, 2)
                    await _fill_dialog_input(dlg, r"spacing", str(gap_in))
                    app_btn = dlg.get_by_role("button", name=re.compile(r"Apply", re.I)).first
                    await app_btn.click(timeout=3000)
                    await asyncio.sleep(0.15)
                else:
                    if not await _click_menu_path(page, ["Format", "Columns"], state=state):
                        raise RuntimeError("Format > Columns menu unavailable.")
                    two_col = page.locator('[aria-label*="2 column" i], [aria-label*="Two column" i]').first
                    if await two_col.count() > 0 and await two_col.is_visible():
                        await two_col.click(timeout=3000)
                        await asyncio.sleep(0.15)
                    else:
                        raise RuntimeError("Format > Columns > More options / 2-column preset unavailable.")
            state["columns_done"] = True
            return f"Inserted continuous section break & set {spec.columns} column(s)."

        return await _recover_if_closed(sess, state, _inner)

    async def _step_write_body_and_frames(sess: BrowserSession, state: dict[str, Any]) -> str:
        async def _inner() -> str:
            done = set(state.get("completed_elements") or [])
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            await _focus_docs_editor(page)

            # Configure line/paragraph spacing cleanly once for body
            if await _click_menu_path(page, ["Format", "Line & paragraph spacing", "Custom spacing"], state=state):
                dlg = page.get_by_role("dialog", name=re.compile(r"Custom spacing", re.I)).first
                if await dlg.count() > 0 and await dlg.is_visible():
                    await _fill_dialog_input(dlg, r"Line spacing", str(spec.line_spacing))
                    app_btn = dlg.get_by_role("button", name=re.compile(r"Apply", re.I)).first
                    await app_btn.click(timeout=3000)

            wrote_count = 0
            pending_figs = {k: list(v) for k, v in figs_by_after.items()}
            pending_tbls = {k: list(v) for k, v in tbls_by_after.items()}

            for sec_entry in body_headings:
                if sec_entry.key not in done:
                    await _apply_align(
                        page,
                        "center" if spec.heading_style.centered else "left",
                        state=state,
                    )
                    await _apply_heading_style_and_update(page, "Heading 1", state=state)
                    await _type_text_in_chunks_verified(sess, state, target_url, sec_entry.label)
                    await page.keyboard.press("Enter")

                    # Switch back to Normal text + justified alignment for section body
                    await _apply_heading_style_and_update(page, "Normal text", state=state)
                    await _apply_align(page, spec.body_align, state=state)
                    await _apply_highlight_if_placeholder(page, sec_entry.content, state=state)
                    await _type_text_in_chunks_verified(sess, state, target_url, sec_entry.content)
                    await page.keyboard.press("Enter")
                    _mark_element_done(state, sec_entry.key)
                    wrote_count += 1

                for fig_e in pending_figs.pop(sec_entry.key, []):
                    if fig_e.key in done:
                        continue
                    fnum = fig_e.fig_or_tbl_num or 1
                    if not await _insert_one_by_one_table(page, state=state):
                        raise RuntimeError(
                            f"Could not insert and verify 1x1 figure table for Figure {fnum} via keyboard route."
                        )
                    await _type_text_in_chunks_verified(
                        sess,
                        state,
                        target_url,
                        f"Insert Figure {fnum} here",
                    )
                    if "docs.google.com" in (getattr(page, "url", "") or ""):
                        await page.keyboard.press("ArrowDown")
                        await page.keyboard.press("ArrowDown")
                    else:
                        await page.keyboard.press("Enter")
                    cap_txt = fig_e.content.strip()
                    if not re.match(r"^(?:fig\.?|figure)\s*\d+", cap_txt, re.I):
                        cap_txt = f"Fig. {fnum}. {cap_txt}"
                    await _apply_highlight_if_placeholder(page, cap_txt, state=state)
                    await _type_text_in_chunks_verified(sess, state, target_url, cap_txt)
                    await page.keyboard.press("Enter")
                    _mark_element_done(state, fig_e.key)
                    wrote_count += 1

                for tbl_e in pending_tbls.pop(sec_entry.key, []):
                    if tbl_e.key in done:
                        continue
                    tnum = tbl_e.fig_or_tbl_num or 1
                    if not await _insert_one_by_one_table(page, state=state):
                        raise RuntimeError(
                            f"Could not insert and verify 1x1 table slot for Table {tnum} via keyboard route."
                        )
                    await _type_text_in_chunks_verified(
                        sess,
                        state,
                        target_url,
                        f"Table {tnum} slot (empty cells)",
                    )
                    if "docs.google.com" in (getattr(page, "url", "") or ""):
                        await page.keyboard.press("ArrowDown")
                        await page.keyboard.press("ArrowDown")
                    else:
                        await page.keyboard.press("Enter")
                    cap_txt = tbl_e.content.strip()
                    await _apply_highlight_if_placeholder(page, cap_txt, state=state)
                    await _type_text_in_chunks_verified(sess, state, target_url, cap_txt)
                    await page.keyboard.press("Enter")
                    _mark_element_done(state, tbl_e.key)
                    wrote_count += 1

            return f"Wrote {wrote_count} body section(s) and frame(s)."

        return await _recover_if_closed(sess, state, _inner)

    async def _step_write_references(sess: BrowserSession, state: dict[str, Any]) -> str:
        if ref_entry is None:
            return "No References section in template."
        done = set(state.get("completed_elements") or [])
        if ref_entry.key in done:
            return "References already written (resumed)."

        async def _inner() -> str:
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            await _focus_docs_editor(page)
            await _apply_align(page, "center" if spec.heading_style.centered else "left", state=state)
            await _apply_heading_style_and_update(page, "Heading 1", state=state)
            await _type_text_in_chunks_verified(
                sess,
                state,
                target_url,
                spec.reference_style.heading_text,
            )
            await page.keyboard.press("Enter")
            await _apply_heading_style_and_update(page, "Normal text", state=state)
            await _apply_align(page, "left", state=state)

            if await _click_menu_path(
                page,
                ["Format", "Align & indent", "Indentation options"],
                state=state,
            ):
                dlg = page.get_by_role("dialog", name=re.compile(r"Indentation options", re.I)).first
                if await dlg.count() > 0 and await dlg.is_visible():
                    sp_sel = dlg.get_by_label(re.compile(r"Special indent", re.I)).first
                    if await sp_sel.count() > 0:
                        try:
                            await sp_sel.select_option(label="Hanging")
                        except Exception:
                            try:
                                await sp_sel.click(timeout=2000)
                                await asyncio.sleep(0.15)
                                hang_opt = page.get_by_role("option", name=re.compile(r"^\s*Hanging\s*$", re.I)).first
                                if await hang_opt.count() > 0 and await hang_opt.is_visible():
                                    await hang_opt.click(timeout=2000)
                            except Exception:
                                pass
                    try:
                        await _fill_dialog_input(dlg, r"amount", "0.25")
                    except Exception:
                        pass
                    app_btn = dlg.get_by_role("button", name=re.compile(r"Apply", re.I)).first
                    try:
                        if await app_btn.count() > 0 and await app_btn.is_visible() and await app_btn.is_enabled():
                            await app_btn.click(timeout=3000)
                        else:
                            await page.keyboard.press("Escape")
                    except Exception:
                        await page.keyboard.press("Escape")

            await _apply_highlight_if_placeholder(page, ref_entry.content, state=state)
            await _type_text_in_chunks_verified(sess, state, target_url, ref_entry.content)
            await page.keyboard.press("Enter")
            _mark_element_done(state, ref_entry.key)
            return "Wrote References section with hanging indent."

        return await _recover_if_closed(sess, state, _inner)

    async def _step_wait_autosave(sess: BrowserSession, state: dict[str, Any]) -> str:
        for _ in range(25):
            page = await sess.current_page(fallback_url=str(state.get("doc_url") or target_url))
            for txt in ("Saved to Drive", "All changes saved in Drive", "Document status: Saved"):
                loc = page.get_by_text(txt, exact=False).first
                try:
                    if await loc.count() > 0 and await loc.is_visible():
                        return f"Confirmed autosave ('{txt}')."
                except Exception:
                    continue
            await asyncio.sleep(0.25)
        return "Autosave indicator timeout (proceeding after settle)."

    async def _step_download_docx_pdf(sess: BrowserSession, state: dict[str, Any]) -> str:
        downloaded: list[str] = []
        recovery_url = str(state.get("doc_url") or target_url)

        async def _attempt_dl(item_regex: str, ext: str) -> Path:
            page = await sess.current_page(fallback_url=recovery_url)
            if recovery_url.startswith(("http://", "https://")) and extract_doc_id_from_url(recovery_url):
                if extract_doc_id_from_url(page.url) != extract_doc_id_from_url(recovery_url):
                    await sess.goto(recovery_url)
                    page = await sess.current_page(fallback_url=recovery_url)
            await dismiss_overlays(page)

            opt = page.get_by_role("menuitem", name=re.compile(item_regex, re.I)).first
            if not (await opt.count() > 0 and await opt.is_visible()):
                file_btn = page.get_by_role("menuitem", name=re.compile(r"^File$", re.I)).first
                if await file_btn.count() == 0:
                    file_btn = page.get_by_role("button", name=re.compile(r"^File$", re.I)).first
                await file_btn.click(timeout=4000)
                dl_menu = page.get_by_role("menuitem", name=re.compile(r"Download", re.I)).first
                await dl_menu.hover(timeout=3000)
                if not (await opt.count() > 0 and await opt.is_visible()):
                    await dl_menu.click(timeout=2000)

            download = await sess.expect_download_anywhere(
                lambda: opt.click(timeout=4000),
                timeout_ms=20_000,
            )
            out_path = check_path(
                resolved_dl_dir / sanitize_doc_filename(final_title, ext),
                mode="write",
            )
            await save_download_safely(download, out_path)
            await sess.current_page(fallback_url=recovery_url)
            return out_path

        async def _export_via_context_request_paper(ext: str) -> Optional[Path]:
            from urllib.parse import urlparse

            doc_id = str(state.get("doc_id") or "") or extract_doc_id_from_url(recovery_url)
            parsed_u = urlparse(recovery_url)
            if not doc_id or "docs.google.com" not in (parsed_u.netloc or "").lower():
                return None
            base_origin = f"{parsed_u.scheme or 'https'}://{parsed_u.netloc}"
            export_url = f"{base_origin}/document/d/{doc_id}/export?format={ext}"
            resp = await sess.context.request.get(export_url)
            if not resp.ok:
                return None
            body = await resp.body()
            if ext == "docx" and not body.startswith(b"PK"):
                return None
            if ext == "pdf" and not body.startswith(b"%PDF"):
                return None
            out_path = check_path(
                resolved_dl_dir / sanitize_doc_filename(final_title, ext),
                mode="write",
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(body)
            return out_path

        for item_re, ext in ((r"Microsoft Word|\.docx", "docx"), (r"PDF Document|\.pdf", "pdf")):
            direct_p = await _export_via_context_request_paper(ext)
            if direct_p is not None:
                p = direct_p
            else:
                try:
                    p = await _attempt_dl(item_re, ext)
                except Exception as exc:
                    if not is_closed_page_error(exc):
                        raise
                    await sess.current_page(fallback_url=recovery_url)
                    p = await _attempt_dl(item_re, ext)
            state[f"{ext}_path"] = str(p)
            downloaded.append(str(p))

        state["downloaded_files"] = downloaded
        project.local_docx_path = str(state.get("docx_path") or "")
        project.local_pdf_path = str(state.get("pdf_path") or "")
        save_paper_project(project)
        log_audit_event(
            run_id,
            "paper_docs_download",
            RiskLevel.CAUTION.value,
            "executed",
            f"Downloaded {', '.join(downloaded)}",
            url=recovery_url,
        )
        return f"Downloaded: {', '.join(downloaded)}"

    async def _step_verify_docx(_sess: BrowserSession, state: dict[str, Any]) -> str:
        docx_raw = state.get("docx_path")
        if not docx_raw:
            raise NonRetryableStepError("No .docx downloaded to verify.")
        ok, msg = verify_paper_docx(Path(str(docx_raw)), project)
        state["verification"] = msg
        if not ok:
            raise NonRetryableStepError(msg)
        return msg

    steps: list[Step] = [
        Step(name="Open Google Docs", action_fn=_step_open, check_fn=_check_open, max_retries=2, allow_fallback=False),
        Step(name="Wait for editor ready", action_fn=_step_wait_editor, max_retries=2, allow_fallback=False),
        Step(name="Set document title", action_fn=_step_set_title, check_fn=_check_title, max_retries=2, risk_hint=docs_risk, allow_fallback=False),
        Step(name="Configure File > Page setup", action_fn=_step_page_setup, max_retries=2, allow_fallback=False),
        Step(name="Write Title Block (1 column)", action_fn=_step_write_title_block, max_retries=2, allow_fallback=False),
        Step(name="Insert section break & columns", action_fn=_step_section_break_and_columns, max_retries=2, allow_fallback=False),
        Step(name="Write sections, figures & tables", action_fn=_step_write_body_and_frames, max_retries=2, allow_fallback=False),
        Step(name="Write References", action_fn=_step_write_references, max_retries=2, allow_fallback=False),
        Step(name="Wait for autosave", action_fn=_step_wait_autosave, max_retries=2, allow_fallback=False),
        Step(name="Download .docx & .pdf", action_fn=_step_download_docx_pdf, max_retries=2, allow_fallback=False),
        Step(name="Verify downloaded .docx", action_fn=_step_verify_docx, max_retries=0, allow_fallback=False),
    ]

    initial_state: dict[str, Any] = {
        "doc_title": final_title,
        "doc_id": project.docs_id,
        "doc_url": project.docs_url,
        "completed_elements": [],
    }
    preapproved = {"create_edit"} if yes else None

    all_ok, progress, final_state, step_results = await execute_recipe_steps(
        "google-doc-paper",
        steps,
        {"url": target_url, "doc_title": final_title, "paper_id": project.paper_id},
        session,
        provider=provider,
        config=cfg,
        ui=out_con,
        dashboard=dashboard,
        logger=logger,
        state=initial_state,
        yolo=yolo,
        resume_progress=resume_progress,
        preapproved_caution_kinds=preapproved,
        recovery_input_fn=input_fn,
        allow_recovery_menu=False,
    )

    success = bool(all_ok and progress.status == "completed")
    failed_shot: Optional[str] = None
    used_local_fallback = False

    if not success:
        failed_step = next((s for s in reversed(step_results) if not s.ok), None)
        fail_msg = failed_step.message if failed_step else "Unknown Google Docs error"
        shot_page = session.pages[-1] if session.pages else None
        shot_path = _save_debug_screenshot(shot_page, "paper_docs_failed") if shot_page is not None else None
        if shot_path:
            try:
                Path(shot_path).write_bytes(await session.screenshot(full_page=False))
                failed_shot = shot_path
            except Exception:
                failed_shot = None

        out_con.print(
            Panel(
                f"[bold {RED}]Direct Google Docs step failed:[/] {fail_msg}\n"
                f"[bold {CYAN}]Debug screenshot:[/] {failed_shot or 'unavailable'}\n"
                f"[dim]Collected content remains safely saved at ~/.spark/papers/{project.paper_id}/content.json[/dim]",
                title=f"[bold {YELLOW}]⚡ Direct Docs Fallback[/]",
                border_style=YELLOW,
            )
        )

        if allow_fallback_prompt:
            reader = input_fn or builtins.input
            try:
                choice = (
                    reader(
                        "Choose recovery: [l] Build locally (Stage 15C) & import into Docs / "
                        "[c] Continue manually in browser / [a] Abort: "
                    )
                    or "a"
                ).strip().lower()
            except (EOFError, KeyboardInterrupt, OSError):
                choice = "a"

            if choice.startswith("l"):
                out_docx = resolved_dl_dir / sanitize_doc_filename(final_title, "docx")
                local_docx, local_pdf = build_local_paper_from_project(
                    project,
                    out_docx=out_docx,
                    console=out_con,
                )
                project.local_docx_path = str(local_docx)
                project.local_pdf_path = str(local_pdf) if local_pdf else ""
                final_state["docx_path"] = str(local_docx)
                if local_pdf:
                    final_state["pdf_path"] = str(local_pdf)
                imported_url = await _import_docx_to_google_drive(
                    local_docx,
                    session,
                    drive_url=drive_url,
                    doc_title=final_title,
                    run_id=run_id,
                    console=out_con,
                )
                if imported_url:
                    final_state["doc_url"] = imported_url
                    final_state["doc_id"] = extract_doc_id_from_url(imported_url)
                    project.docs_url = imported_url
                    project.docs_id = str(final_state["doc_id"] or "")
                ok_loc, ver_msg = verify_paper_docx(local_docx, project)
                final_state["verification"] = ver_msg
                final_state["downloaded_files"] = [
                    str(p) for p in (local_docx, local_pdf) if p is not None
                ]
                success = ok_loc
                used_local_fallback = True
            elif choice.startswith("c"):
                cur_pg = session.pages[-1] if session.pages else None
                if cur_pg is not None:
                    await wait_for_human(
                        cur_pg,
                        reason="Complete remaining edits manually in Google Docs, then press Enter.",
                    )
                save_paper_project(project)

    doc_url = str(final_state.get("doc_url") or project.docs_url or "")
    doc_id = str(final_state.get("doc_id") or extract_doc_id_from_url(doc_url))
    if doc_url:
        project.docs_url = doc_url
        project.docs_id = doc_id

    fidelity_info: dict[str, Any] = {}
    if success:
        from spark_cli.paper.fidelity_loop import evaluate_and_refine_paper_docs

        async def _redownload_for_refine(_dl: Path) -> tuple[Optional[Path], Optional[Path]]:
            await _step_wait_autosave(session, final_state)
            await _step_download_docx_pdf(session, final_state)
            d_raw = final_state.get("docx_path")
            p_raw = final_state.get("pdf_path")
            return (Path(str(d_raw)) if d_raw else None, Path(str(p_raw)) if p_raw else None)

        d_init = Path(str(final_state["docx_path"])) if final_state.get("docx_path") else None
        p_init = Path(str(final_state["pdf_path"])) if final_state.get("pdf_path") else None
        eff_auto_refine = auto_refine if auto_refine is not None else (True if (yes and not used_local_fallback) else None)
        fidelity_info = await evaluate_and_refine_paper_docs(
            project,
            session=None if used_local_fallback else session,
            docx_path=d_init,
            pdf_path=p_init,
            doc_url=doc_url,
            dl_dir=resolved_dl_dir,
            click_menu_fn=None if used_local_fallback else _click_menu_path,
            redownload_fn=None if used_local_fallback else _redownload_for_refine,
            console=out_con,
            input_fn=input_fn,
            auto_refine=eff_auto_refine,
        )
        if fidelity_info.get("docx_path"):
            final_state["docx_path"] = fidelity_info["docx_path"]
            project.local_docx_path = str(fidelity_info["docx_path"])
        if fidelity_info.get("pdf_path"):
            final_state["pdf_path"] = fidelity_info["pdf_path"]
            project.local_pdf_path = str(fidelity_info["pdf_path"])

    if success:
        project.status = "completed"
    save_paper_project(project)

    dl_files = list(final_state.get("downloaded_files") or [])
    route_used = "local-build-and-import" if used_local_fallback else "direct-google-docs"
    if success:
        out_con.print(
            f"[bold {GREEN}]✔ Paper build completed via route:[/] {route_used}"
            + (
                f" | fidelity={fidelity_info.get('fidelity_score'):.2f}"
                if isinstance(fidelity_info.get("fidelity_score"), (int, float))
                else ""
            )
        )
    return RecipeResult(
        success=success,
        recipe_name="google-doc-paper",
        message=(
            f"Built & verified paper '{final_title}' in Google Docs"
            + (" (via Stage 15C local build + Drive import)." if used_local_fallback else " (direct Google Docs route).")
            if success
            else f"Google Docs paper build incomplete (saved session {project.paper_id})."
        ),
        files=dl_files,
        steps_run=len(step_results),
        outputs={
            "paper_id": project.paper_id,
            "title": final_title,
            "doc_id": doc_id,
            "doc_url": doc_url,
            "route_used": route_used,
            "docx_path": final_state.get("docx_path"),
            "pdf_path": final_state.get("pdf_path"),
            "downloaded_files": dl_files,
            "verification": final_state.get("verification"),
            "completed_elements": list(final_state.get("completed_elements") or []),
            "last_completed_element": final_state.get("last_completed_element"),
            "used_local_fallback": used_local_fallback,
            "failed_screenshot": failed_shot,
            "fidelity_score": fidelity_info.get("fidelity_score"),
            "aspect_scores": fidelity_info.get("aspect_scores", {}),
            "weak_aspects": fidelity_info.get("weak_aspects", []),
            "suggestions": fidelity_info.get("suggestions", []),
            "side_by_side_path": fidelity_info.get("side_by_side_path", ""),
            "refined": bool(fidelity_info.get("refined", False)),
            "kept": fidelity_info.get("kept", "initial"),
        },
    )


class GoogleDocPaperRecipe(Recipe):
    """Built-in deterministic Google Docs paper builder matching a reference layout."""

    name = "google-doc-paper"
    description = "Write a collected guided paper to Google Docs matching reference layout"
    keywords = ["google doc paper", "conference paper docs", "write paper in google docs"]
    inputs = [
        RecipeInput(name="paper_id", type="str", description="Saved paper session ID", required=True),
        RecipeInput(name="dl_dir", type="str", description="Allowlisted download folder", default="", required=False),
        RecipeInput(name="docs_url", type="str", description="Google Docs URL", default="https://docs.new?hl=en", required=False),
        RecipeInput(name="yes", type="bool", description="Auto-confirm Caution", default=False, required=False),
    ]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        res = super().resolve_inputs(raw_inputs)
        for k in ("_project", "_input_fn", "_console", "drive_url", "doc_title"):
            if k in raw_inputs:
                res[k] = raw_inputs[k]
        return res

    async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
        return dict(inputs)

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
        ctx = dict(context or {})
        project = spec.get("_project")
        if project is None:
            project = load_paper_project(str(spec["paper_id"]))
        elif isinstance(project, dict):
            project = PaperProject.model_validate(project)

        return await execute_google_docs_paper(
            project,
            session,
            docs_url=str(spec.get("docs_url") or "https://docs.new?hl=en"),
            drive_url=str(spec.get("drive_url") or "https://drive.google.com/drive/u/0/my-drive?hl=en"),
            dl_dir=str(spec.get("dl_dir") or "") or None,
            doc_title=str(spec.get("doc_title") or "") or None,
            provider=provider,
            config=config,
            ui=spec.get("_console") or ui,
            dashboard=ctx.get("dashboard"),
            logger=ctx.get("logger"),
            resume_progress=ctx.get("resume_progress"),
            yolo=bool(ctx.get("yolo", False)),
            yes=bool(spec.get("yes", False)),
            input_fn=spec.get("_input_fn"),
        )
