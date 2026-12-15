"""Stage 16C: Fidelity scoring, weak-aspect suggestions, and one-round Google Docs refinement."""

from __future__ import annotations

import asyncio
import builtins
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.browser import BrowserSession
from spark_cli.config import get_spark_home
from spark_cli.office.common import convert_with_libreoffice
from spark_cli.paper.models import PaperProject
from spark_cli.pdfx.fidelity import FidelityReport, score_pdf_layout_fidelity
from spark_cli.ui.theme import CYAN, DIM_GRAY, GREEN, PURPLE, YELLOW, create_console

HONEST_DOCS_MESSAGE = (
    "Google Docs can approximate a conference layout; for the exact template "
    "use the conference's official .docx/.dotx as the reference."
)

ASPECT_SUGGESTIONS: dict[str, str] = {
    "title_block": (
        "title block alignment/height differs from reference: verify centered 1-column Title/Authors "
        "and Abstract spacing before the continuous section break."
    ),
    "columns": (
        "columns gap or width differs from reference: adjust via Format > Columns > More options "
        "(column count and spacing)."
    ),
    "headings": (
        "heading size/placement differs from reference: adjust Heading 1 font/alignment and click "
        "Format > Paragraph styles > Heading 1 > Update 'Heading 1' to match."
    ),
    "figures": (
        "figure frame placement/size differs from reference: resize or reposition the 1x1 table "
        "via Table properties and keep caption below."
    ),
    "margins": (
        "page margins differ from reference: adjust Top/Bottom/Left/Right values via File > Page setup."
    ),
}


def build_weak_aspect_suggestions(weak_aspects: list[str]) -> list[str]:
    """Return concrete formatting remediation tips for each weak fidelity aspect."""
    tips: list[str] = []
    for aspect in weak_aspects:
        if aspect in ASPECT_SUGGESTIONS:
            tips.append(f"{aspect}: {ASPECT_SUGGESTIONS[aspect]}")
    return tips


def ensure_pdf_for_scoring(
    *,
    docx_path: Optional[Path],
    pdf_path: Optional[Path],
    out_dir: Path,
) -> Optional[Path]:
    """Return a readable result PDF path, converting from .docx with LibreOffice if needed."""
    if pdf_path is not None and pdf_path.is_file() and pdf_path.stat().st_size > 0:
        return pdf_path
    if docx_path is not None and docx_path.is_file():
        target_pdf = out_dir / f"{docx_path.stem}.pdf"
        try:
            convert_with_libreoffice(docx_path, "pdf", target_pdf)
            if target_pdf.is_file() and target_pdf.stat().st_size > 0:
                return target_pdf
        except Exception:
            return None
    return None


def _ensure_reference_pdf(project: PaperProject, work_dir: Path) -> Optional[Path]:
    ref_p = Path(project.reference_path)
    if not ref_p.is_file():
        return None
    if ref_p.suffix.lower() == ".pdf":
        return ref_p
    if ref_p.suffix.lower() in (".docx", ".dotx"):
        conv = work_dir / f"{ref_p.stem}_ref_preview.pdf"
        try:
            convert_with_libreoffice(ref_p, "pdf", conv)
            if conv.is_file():
                return conv
        except Exception:
            return None
    return None


def score_paper_result(
    project: PaperProject,
    *,
    result_pdf: Path,
    side_by_side_name: str = "side_by_side.png",
) -> Optional[FidelityReport]:
    """Compare generated result PDF against reference using Stage 15C structure scoring."""
    out_dir = get_spark_home() / "outputs" / "papers" / project.paper_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_pdf = _ensure_reference_pdf(project, out_dir)
    if ref_pdf is None:
        return None
    sbs_out = out_dir / side_by_side_name
    return score_pdf_layout_fidelity(ref_pdf, result_pdf, side_by_side_out=sbs_out)


def render_fidelity_report(
    report: FidelityReport,
    *,
    console: Optional[Console] = None,
    round_label: str = "Initial",
) -> None:
    """Print overall score, five aspect scores, side-by-side image path, and concrete suggestions."""
    out = console or create_console()
    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Layout Fidelity Breakdown ({round_label})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    tbl.add_column("Aspect", style=f"bold {CYAN}", width=18)
    tbl.add_column("Score", justify="right", width=9)
    tbl.add_column("Status / Suggestion", overflow="fold")

    for aspect in ("title_block", "columns", "headings", "figures", "margins"):
        sc = float(report.aspect_scores.get(aspect, 0.0))
        is_weak = aspect in report.weak_aspects
        color = YELLOW if is_weak else GREEN
        note = ASPECT_SUGGESTIONS[aspect] if (is_weak and aspect in ASPECT_SUGGESTIONS) else "OK"
        tbl.add_row(aspect, f"[{color}]{sc:.2f}[/]", note)

    out.print(tbl)
    out.print(
        Panel(
            f"Overall Fidelity: [bold]{report.combined_score:.2f}[/] "
            f"(SSIM={report.ssim:.2f}, BBox IoU={report.bbox_iou:.2f}, "
            f"pages sample={report.sample_pages} / result={report.result_pages})\n"
            f"Side-by-side comparison PNG: {report.side_by_side_path or 'unavailable'}",
            title=f"[bold {CYAN}]Fidelity Summary[/]",
            border_style=GREEN if report.combined_score >= 0.78 else YELLOW,
            padding=(0, 2),
        )
    )
    tips = build_weak_aspect_suggestions(report.weak_aspects)
    for tip in tips:
        out.print(f"[{YELLOW}]• {tip}[/]")


async def apply_weak_aspect_refinements_in_docs(
    session: BrowserSession,
    project: PaperProject,
    weak_aspects: list[str],
    *,
    click_menu_fn: Any,
    doc_url: str,
) -> list[str]:
    """Perform one targeted formatting pass on the SAME Google Doc for weak layout aspects."""
    from spark_cli.paper.docs_writer import _fill_dialog_input

    applied: list[str] = []
    page = await session.current_page(fallback_url=doc_url)

    if "margins" in weak_aspects:
        if await click_menu_fn(page, ["File", "Page setup"]):
            dlg = page.get_by_role("dialog", name=re.compile(r"Page setup", re.I)).first
            if await dlg.count() > 0 and await dlg.is_visible():
                for lbl, key in (("Top", "top"), ("Bottom", "bottom"), ("Left", "left"), ("Right", "right")):
                    base_val = float(project.spec.margins_in.get(key, 0.75))
                    nudged = max(0.35, round(base_val * 0.92, 2))
                    await _fill_dialog_input(dlg, lbl, str(nudged))
                ok_btn = dlg.get_by_role("button", name=re.compile(r"^\s*OK\s*$", re.I)).first
                if await ok_btn.count() > 0:
                    await ok_btn.click(timeout=3000)
                    applied.append("margins")

    if "columns" in weak_aspects and project.spec.columns >= 2:
        if await click_menu_fn(page, ["Format", "Columns", "More options"]):
            dlg = page.get_by_role("dialog", name=re.compile(r"Column options", re.I)).first
            if await dlg.count() > 0 and await dlg.is_visible():
                gap_in = max(0.15, round((float(project.spec.col_gap_pt or 18.0) / 72.0) * 0.85, 2))
                await _fill_dialog_input(dlg, r"spacing", str(gap_in))
                app_btn = dlg.get_by_role("button", name=re.compile(r"Apply", re.I)).first
                if await app_btn.count() > 0:
                    await app_btn.click(timeout=3000)
                    applied.append("columns")

    if any(a in weak_aspects for a in ("headings", "title_block")):
        if await click_menu_fn(page, ["Format", "Line & paragraph spacing", "Custom spacing"]):
            dlg = page.get_by_role("dialog", name=re.compile(r"Custom spacing", re.I)).first
            if await dlg.count() > 0 and await dlg.is_visible():
                nudged_sp = max(1.0, round(float(project.spec.line_spacing or 1.15) * 0.94, 2))
                await _fill_dialog_input(dlg, r"Line spacing", str(nudged_sp))
                app_btn = dlg.get_by_role("button", name=re.compile(r"Apply", re.I)).first
                if await app_btn.count() > 0:
                    await app_btn.click(timeout=3000)
                    applied.append("spacing")
        if "headings" in weak_aspects:
            if await click_menu_fn(page, ["Format", "Paragraph styles", "Heading 1", "Update 'Heading 1' to match"]) or await click_menu_fn(page, ["Format", "Paragraph styles", "Update 'Heading 1' to match"]):
                applied.append("headings")

    await asyncio.sleep(0.25)
    return applied


async def evaluate_and_refine_paper_docs(
    project: PaperProject,
    *,
    session: Optional[BrowserSession],
    docx_path: Optional[Path],
    pdf_path: Optional[Path],
    doc_url: str,
    dl_dir: Path,
    click_menu_fn: Optional[Any] = None,
    redownload_fn: Optional[Any] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    auto_refine: Optional[bool] = None,
) -> dict[str, Any]:
    """Run fidelity scoring + offer 1 automatic refinement pass keeping the higher-scoring result."""
    out = console or create_console()
    paper_out_dir = get_spark_home() / "outputs" / "papers" / project.paper_id
    paper_out_dir.mkdir(parents=True, exist_ok=True)

    scored_pdf = ensure_pdf_for_scoring(
        docx_path=docx_path,
        pdf_path=pdf_path,
        out_dir=paper_out_dir,
    )
    if scored_pdf is None:
        out.print(f"[{DIM_GRAY}]{HONEST_DOCS_MESSAGE}[/]")
        return {
            "fidelity": None,
            "refined": False,
            "kept": "initial",
            "docx_path": str(docx_path) if docx_path else "",
            "pdf_path": str(pdf_path) if pdf_path else "",
            "side_by_side_path": "",
            "weak_aspects": [],
            "suggestions": [],
        }

    initial_rep = score_paper_result(
        project,
        result_pdf=scored_pdf,
        side_by_side_name="side_by_side_r0.png",
    )
    if initial_rep is None:
        out.print(f"[{DIM_GRAY}]{HONEST_DOCS_MESSAGE}[/]")
        return {
            "fidelity": None,
            "refined": False,
            "kept": "initial",
            "docx_path": str(docx_path) if docx_path else "",
            "pdf_path": str(scored_pdf),
            "side_by_side_path": "",
            "weak_aspects": [],
            "suggestions": [],
        }

    render_fidelity_report(initial_rep, console=out, round_label="Initial")
    best_rep = initial_rep
    best_docx = docx_path
    best_pdf = scored_pdf
    refined = False
    kept = "initial"

    if initial_rep.weak_aspects and session is not None and click_menu_fn is not None and redownload_fn is not None and doc_url:
        should_refine = auto_refine
        if should_refine is None:
            reader = input_fn or builtins.input
            try:
                ans = (
                    reader(
                        f"Weak aspect(s): {', '.join(initial_rep.weak_aspects)}. "
                        "Run one automatic refinement round on the same Doc? [y/n] "
                    )
                    or "n"
                ).strip().lower()
                should_refine = ans in ("y", "yes")
            except (EOFError, KeyboardInterrupt, OSError):
                should_refine = False

        if should_refine:
            # Snapshot initial artifacts so keeping initial never loses original files
            snap_docx = paper_out_dir / "initial_snapshot.docx"
            snap_pdf = paper_out_dir / "initial_snapshot.pdf"
            if docx_path and docx_path.is_file():
                shutil.copy2(docx_path, snap_docx)
            if scored_pdf.is_file():
                shutil.copy2(scored_pdf, snap_pdf)

            applied = await apply_weak_aspect_refinements_in_docs(
                session,
                project,
                initial_rep.weak_aspects,
                click_menu_fn=click_menu_fn,
                doc_url=doc_url,
            )
            if applied:
                refined_docx, refined_pdf = await redownload_fn(dl_dir)
                cand_pdf = ensure_pdf_for_scoring(
                    docx_path=refined_docx,
                    pdf_path=refined_pdf,
                    out_dir=paper_out_dir,
                )
                if cand_pdf is not None:
                    r1_rep = score_paper_result(
                        project,
                        result_pdf=cand_pdf,
                        side_by_side_name="side_by_side_r1.png",
                    )
                    if r1_rep is not None:
                        refined = True
                        render_fidelity_report(r1_rep, console=out, round_label="Refined Round 1")
                        if r1_rep.combined_score >= initial_rep.combined_score:
                            best_rep = r1_rep
                            best_docx = refined_docx
                            best_pdf = cand_pdf
                            kept = "refined"
                            out.print(
                                f"[{GREEN}]✔ Kept refined layout ({initial_rep.combined_score:.2f} -> {r1_rep.combined_score:.2f}).[/]"
                            )
                        else:
                            if docx_path and snap_docx.is_file():
                                shutil.copy2(snap_docx, docx_path)
                            if pdf_path and snap_pdf.is_file():
                                shutil.copy2(snap_pdf, pdf_path)
                            best_rep = initial_rep
                            best_docx = docx_path
                            best_pdf = scored_pdf
                            kept = "initial"
                            out.print(
                                f"[{YELLOW}]Kept initial layout ({initial_rep.combined_score:.2f} > refined {r1_rep.combined_score:.2f}).[/]"
                            )

    out.print(f"[{DIM_GRAY}]{HONEST_DOCS_MESSAGE}[/]")
    return {
        "fidelity": best_rep.model_dump(),
        "fidelity_score": best_rep.combined_score,
        "aspect_scores": dict(best_rep.aspect_scores),
        "weak_aspects": list(best_rep.weak_aspects),
        "suggestions": build_weak_aspect_suggestions(best_rep.weak_aspects),
        "side_by_side_path": best_rep.side_by_side_path,
        "refined": refined,
        "kept": kept,
        "docx_path": str(best_docx) if best_docx else "",
        "pdf_path": str(best_pdf) if best_pdf else "",
    }
