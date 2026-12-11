"""Recipe failure diagnostics (`spark diagnose`) and step-level resume helpers (`spark resume`)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import ensure_spark_home, get_spark_home, load_config
from spark_cli.recipes.progress import (
    RecipeProgress,
    load_progress,
    save_progress,
)
from spark_cli.ui.theme import CYAN, GREEN, ORANGE, RED, YELLOW, create_console


class DiagnoseReport(BaseModel):
    """Structured diagnostic artifact captured when a recipe step fails."""

    run_id: str
    recipe_name: str
    failing_step: str
    failing_step_index: int = 0
    error_message: str = ""
    locators_tried: list[dict[str, str]] = Field(default_factory=list)
    interactive_elements: list[dict[str, Any]] = Field(default_factory=list)
    overlays_detected: list[str] = Field(default_factory=list)
    page_domain: str = ""
    screenshot_path: Optional[str] = None
    suggested_action: str = ""
    can_resume: bool = True
    optional_step: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def record_locator_attempt(
    state: Optional[dict[str, Any]],
    locator: str,
    strategy: str,
) -> None:
    """Append a locator + strategy entry into shared step state for failure diagnostics."""
    if state is None:
        return
    bucket = state.setdefault("_locators_tried", [])
    entry = {"locator": str(locator)[:160], "strategy": str(strategy)[:80]}
    if entry not in bucket and len(bucket) < 40:
        bucket.append(entry)


def _domain_only(url: str) -> str:
    """Return host/domain only so diagnostic artifacts never leak full URLs/IDs."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if parsed.netloc:
            return parsed.netloc
        return parsed.path.split("/", 1)[0][:64]
    except Exception:
        return ""


async def _collect_page_diagnostics(
    page: Any,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Inspect top 40 interactive elements, visible overlays, and domain from ``page``."""
    elements: list[dict[str, Any]] = []
    overlays: list[str] = []
    page_url = ""
    if page is None:
        return elements, overlays, ""

    try:
        page_url = str(getattr(page, "url", "") or "")
    except Exception:
        page_url = ""

    try:
        raw_elems = await page.evaluate(
            """() => {
                const selectors = [
                    'button', 'a[href]', 'input', 'textarea', 'select',
                    '[role="button"]', '[role="textbox"]', '[role="combobox"]',
                    '[role="menuitem"]', '[role="tab"]', '[role="link"]',
                    '[contenteditable="true"]'
                ].join(',');
                const nodes = Array.from(document.querySelectorAll(selectors));
                const out = [];
                for (const el of nodes) {
                    if (out.length >= 40) break;
                    const style = window.getComputedStyle(el);
                    if (style && (style.display === 'none' || style.visibility === 'hidden')) continue;
                    const rect = el.getBoundingClientRect();
                    if (!rect || rect.width <= 0 || rect.height <= 0) continue;
                    const role = el.getAttribute('role') || el.tagName.toLowerCase();
                    const name = (
                        el.getAttribute('aria-label')
                        || el.getAttribute('placeholder')
                        || el.getAttribute('title')
                        || el.innerText
                        || el.value
                        || ''
                    ).replace(/\\s+/g, ' ').trim().slice(0, 80);
                    out.push({
                        idx: out.length + 1,
                        tag: el.tagName.toLowerCase(),
                        role: role,
                        name: name || '(unnamed)',
                    });
                }
                return out;
            }"""
        )
        if isinstance(raw_elems, list):
            elements = [dict(x) for x in raw_elems[:40] if isinstance(x, dict)]
    except Exception:
        elements = []

    try:
        raw_overlays = await page.evaluate(
            """() => {
                const ovSel = [
                    '[role="dialog"]', '[role="alertdialog"]', '[role="complementary"]',
                    '[role="tooltip"]', '[aria-modal="true"]', 'aside',
                    '[aria-label*="Gemini" i]', '[aria-label*="Help me" i]',
                    '[aria-label*="Getting started" i]', '[aria-label*="Get started" i]'
                ].join(',');
                const nodes = Array.from(document.querySelectorAll(ovSel));
                const out = [];
                for (const el of nodes) {
                    if (out.length >= 10) break;
                    const style = window.getComputedStyle(el);
                    if (style && (style.display === 'none' || style.visibility === 'hidden')) continue;
                    const rect = el.getBoundingClientRect();
                    if (!rect || rect.width <= 0 || rect.height <= 0) continue;
                    const role = el.getAttribute('role') || el.tagName.toLowerCase();
                    const lbl = (
                        el.getAttribute('aria-label')
                        || el.innerText
                        || ''
                    ).replace(/\\s+/g, ' ').trim().slice(0, 80);
                    out.push(lbl ? `${role}: ${lbl}` : role);
                }
                return out;
            }"""
        )
        if isinstance(raw_overlays, list):
            overlays = [str(x) for x in raw_overlays[:10] if str(x).strip()]
    except Exception:
        overlays = []

    return elements, overlays, _domain_only(page_url)


def _suggest_next_action(
    *,
    run_id: str,
    recipe_name: str,
    failing_step: str,
    error_message: str,
    overlays: list[str],
    page_domain: str,
    optional_step: bool,
) -> str:
    """Choose a concise recovery action hint from diagnostic context."""
    low = (error_message or "").lower()
    if "sign in" in low or "login" in low or "accounts.google.com" in page_domain.lower():
        return f"Run `spark login google` to refresh the saved session, then `spark resume {run_id}`."
    if overlays:
        return (
            f"Close blocking overlay(s) ({overlays[0][:40]}) or run `spark resume {run_id}`."
        )
    if "refused step" in low or "blocked" in low:
        return f"Re-run and approve the confirmation prompt, or run `spark resume {run_id}`."
    if optional_step:
        return (
            f"Retry or skip '{failing_step}', or resume from that step with `spark resume {run_id}`."
        )
    if recipe_name == "google-doc-letter" and "title" in failing_step.lower():
        return (
            f"Use File > Rename or resume cleanly via `spark resume {run_id}` (or run with --local)."
        )
    return f"Inspect the screenshot/elements above and resume with `spark resume {run_id}`."


async def capture_recipe_diagnostic(
    *,
    run_id: str,
    run_dir: Path,
    recipe_name: str,
    failing_step: str,
    failing_step_index: int,
    error_message: str,
    session: Any = None,
    state: Optional[dict[str, Any]] = None,
    optional_step: bool = False,
) -> DiagnoseReport:
    """Capture DOM elements, overlays, screenshot, and locators into ``diagnose.json``."""
    ensure_spark_home()
    st = state or {}
    locators = [dict(x) for x in (st.get("_locators_tried") or []) if isinstance(x, dict)]
    if not locators and st.get("failed_locator"):
        locators.append({"locator": str(st["failed_locator"]), "strategy": "recipe_step"})

    page = None
    if session is not None:
        try:
            pages = getattr(session, "pages", None) or []
            for p in reversed(pages):
                if not getattr(p, "is_closed", lambda: False)():
                    page = p
                    break
            if page is None:
                page = getattr(session, "page", None)
        except Exception:
            page = None

    elements, overlays, domain = await _collect_page_diagnostics(page)
    if not domain and st.get("doc_url"):
        domain = _domain_only(str(st["doc_url"]))

    shot_path: Optional[str] = None
    if page is not None:
        try:
            dbg_dir = get_spark_home() / "debug" / run_id
            dbg_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_png = dbg_dir / f"{stamp}_failed_step.png"
            await page.screenshot(path=str(out_png), full_page=False)
            shot_path = str(out_png)
        except Exception:
            shot_path = None
    if not shot_path and st.get("failed_screenshot"):
        shot_path = str(st["failed_screenshot"])

    suggested = _suggest_next_action(
        run_id=run_id,
        recipe_name=recipe_name,
        failing_step=failing_step,
        error_message=error_message,
        overlays=overlays,
        page_domain=domain,
        optional_step=optional_step,
    )

    report = DiagnoseReport(
        run_id=run_id,
        recipe_name=recipe_name,
        failing_step=failing_step,
        failing_step_index=failing_step_index,
        error_message=error_message,
        locators_tried=locators[:40],
        interactive_elements=elements[:40],
        overlays_detected=overlays[:10],
        page_domain=domain,
        screenshot_path=shot_path,
        suggested_action=suggested,
        can_resume=True,
        optional_step=optional_step,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    diag_file = run_dir / "diagnose.json"
    diag_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def _synthesize_from_progress(run_dir: Path, progress: RecipeProgress) -> DiagnoseReport:
    """Build a best-effort ``DiagnoseReport`` for legacy failed runs lacking ``diagnose.json``."""
    failing_idx = progress.current_step
    failing_name = ""
    err_msg = ""
    for st in progress.steps:
        if st.status == "failed":
            failing_idx = st.step_index
            failing_name = st.name
            err_msg = st.message
            break
    if not failing_name and 0 <= failing_idx < len(progress.step_names):
        failing_name = progress.step_names[failing_idx]
    if not err_msg and (run_dir / "result.json").exists():
        try:
            res_data = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            err_msg = str(res_data.get("result_text") or "")
        except Exception:
            pass

    raw_url = str(
        progress.outputs.get("doc_url")
        or progress.outputs.get("edit_url")
        or progress.inputs.get("url")
        or ""
    )
    domain = _domain_only(raw_url)
    locators: list[dict[str, str]] = []
    if progress.outputs.get("failed_locator"):
        locators.append({"locator": str(progress.outputs["failed_locator"]), "strategy": "recipe_step"})

    shot = str(progress.outputs.get("failed_screenshot") or "") or None
    return DiagnoseReport(
        run_id=progress.run_id,
        recipe_name=progress.recipe_name,
        failing_step=failing_name or f"step {failing_idx + 1}",
        failing_step_index=failing_idx,
        error_message=err_msg,
        locators_tried=locators,
        interactive_elements=[],
        overlays_detected=[],
        page_domain=domain,
        screenshot_path=shot,
        suggested_action=_suggest_next_action(
            run_id=progress.run_id,
            recipe_name=progress.recipe_name,
            failing_step=failing_name or f"step {failing_idx + 1}",
            error_message=err_msg,
            overlays=[],
            page_domain=domain,
            optional_step=False,
        ),
    )


def find_latest_failed_run_id() -> Optional[str]:
    """Return the most recently modified failed or stopped run ID under ``~/.spark/runs``."""
    runs_dir = get_spark_home() / "runs"
    if not runs_dir.exists():
        return None
    candidates: list[tuple[float, str]] = []
    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        diag = d / "diagnose.json"
        prog_p = d / "progress.json"
        res_p = d / "result.json"
        if diag.exists():
            candidates.append((diag.stat().st_mtime, d.name))
            continue
        if prog_p.exists():
            try:
                p_obj = json.loads(prog_p.read_text(encoding="utf-8"))
                if p_obj.get("status") in ("failed", "stopped"):
                    candidates.append((prog_p.stat().st_mtime, d.name))
                    continue
            except Exception:
                pass
        if res_p.exists():
            try:
                r_obj = json.loads(res_p.read_text(encoding="utf-8"))
                if r_obj.get("success") is False:
                    candidates.append((res_p.stat().st_mtime, d.name))
            except Exception:
                pass
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def load_diagnostic(run_id: Optional[str] = None) -> tuple[Path, DiagnoseReport]:
    """Load ``DiagnoseReport`` for ``run_id`` (or latest failed run if ``run_id`` is None)."""
    target_id = (run_id or "").strip() or find_latest_failed_run_id()
    if not target_id:
        raise FileNotFoundError("No failed recipe runs found under ~/.spark/runs/.")

    run_dir = get_spark_home() / "runs" / target_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")

    diag_file = run_dir / "diagnose.json"
    if diag_file.exists():
        data = json.loads(diag_file.read_text(encoding="utf-8"))
        return run_dir, DiagnoseReport(**data)

    prog = load_progress(run_dir)
    if prog is not None:
        return run_dir, _synthesize_from_progress(run_dir, prog)

    res_p = run_dir / "result.json"
    if res_p.exists():
        r_data = json.loads(res_p.read_text(encoding="utf-8"))
        return run_dir, DiagnoseReport(
            run_id=target_id,
            recipe_name="agent-task",
            failing_step="agent",
            error_message=str(r_data.get("result_text") or ""),
            page_domain=_domain_only(str(r_data.get("final_url") or "")),
            suggested_action=f"Re-run or inspect steps in ~/.spark/runs/{target_id}/steps.jsonl",
            can_resume=False,
        )
    raise FileNotFoundError(f"No diagnostic or progress data found in {run_dir}")


def render_diagnose_panel(
    report: DiagnoseReport,
    *,
    console: Optional[Console] = None,
) -> None:
    """Render structured failure diagnostics clearly to the terminal."""
    out = console or create_console()
    lines = [
        f"[bold {CYAN}]Run ID:[/] {report.run_id}",
        f"[bold {CYAN}]Recipe:[/] {report.recipe_name}",
        f"[bold {RED}]Failing Step:[/] [{report.failing_step_index + 1}] {report.failing_step}",
        f"[bold {RED}]Error:[/] {report.error_message or '(none recorded)'}",
        f"[bold {CYAN}]Page Domain:[/] {report.page_domain or '(unknown)'}",
        f"[bold {CYAN}]Screenshot:[/] {report.screenshot_path or '(not captured)'}",
        f"[bold {YELLOW}]Overlays Detected:[/] {', '.join(report.overlays_detected) if report.overlays_detected else 'none'}",
    ]
    if report.locators_tried:
        loc_lines = [
            f"  - [{x.get('strategy', 'unknown')}] {x.get('locator', '')}"
            for x in report.locators_tried
        ]
        lines.append(f"[bold {CYAN}]Locators Tried:[/]\n" + "\n".join(loc_lines))
    else:
        lines.append(f"[bold {CYAN}]Locators Tried:[/] (none recorded)")
    lines.append(f"[bold {GREEN}]Suggested Action:[/] {report.suggested_action}")

    out.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {ORANGE}]⚡ Spark Failure Diagnosis[/]",
            box=box.ROUNDED,
            border_style=RED,
            padding=(1, 2),
        )
    )

    if report.interactive_elements:
        tbl = Table(
            title=f"Page Interactive Elements (top {len(report.interactive_elements)})",
            box=box.SIMPLE,
        )
        tbl.add_column("#", style="dim", width=4)
        tbl.add_column("Role", style=CYAN, width=14)
        tbl.add_column("Tag", style="dim", width=10)
        tbl.add_column("Accessible Name / Label", overflow="fold")
        for el in report.interactive_elements[:40]:
            tbl.add_row(
                str(el.get("idx", "")),
                str(el.get("role", "")),
                str(el.get("tag", "")),
                str(el.get("name", "(unnamed)")),
            )
        out.print(tbl)


async def resume_recipe_run(
    run_id: str,
    *,
    headless: Optional[bool] = None,
    yes: bool = False,
    yolo: bool = False,
    request_override: Optional[str] = None,
    console: Optional[Console] = None,
) -> Any:
    """Resume a failed/stopped recipe run from its next incomplete step."""
    from spark_cli.browser.session import BrowserSession
    from spark_cli.providers.factory import get_provider
    from spark_cli.recipes.registry import get_recipe_by_name
    from spark_cli.recipes.runner import RecipeResult, run_recipe

    out = console or create_console()
    run_dir = get_spark_home() / "runs" / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")
    prog = load_progress(run_dir)
    if prog is None:
        raise FileNotFoundError(f"No progress.json found in {run_dir}")

    recipe = get_recipe_by_name(prog.recipe_name)
    if recipe is None:
        raise ValueError(f"Unknown recipe '{prog.recipe_name}' in progress.json")

    cfg = load_config()
    eff_headless = cfg.headless if headless is None else headless
    provider = get_provider(cfg)

    saved_inputs = dict(prog.inputs or {})
    if isinstance(prog.outputs.get("_resume_spec"), dict):
        spec = dict(prog.outputs["_resume_spec"])
        spec.setdefault("yes", yes or bool(spec.get("yes")))
    elif prog.recipe_name == "google-doc-letter":
        from spark_cli.docs.letters.google_docs import execute_google_docs_build

        doc_url = str(prog.outputs.get("doc_url") or "")
        doc_title = str(saved_inputs.get("doc_title") or prog.outputs.get("title") or "Untitled document")
        fmt = str(saved_inputs.get("format") or "both")
        typed_done = (3 in set(prog.completed_steps)) or int(prog.outputs.get("typed_chars") or 0) > 0
        if not typed_done and not request_override:
            # Need letter text if typing hasn't completed yet
            draft_path = prog.outputs.get("draft_txt_path")
            letter_text = ""
            if draft_path and Path(str(draft_path)).is_file():
                letter_text = Path(str(draft_path)).read_text(encoding="utf-8")
            if not letter_text:
                raise ValueError(
                    "Letter text is not stored in run logs (privacy rule). "
                    f"Re-run with: spark resume {run_id} --request \"<your letter prompt>\""
                )
        else:
            letter_text = ""
            if request_override:
                from spark_cli.docs.letters.generator import generate_letter_spec, render_letter_text

                gen = await generate_letter_spec(request_override, provider=provider, ask_missing=not yes)
                letter_text = render_letter_text(gen.spec)

        sess = BrowserSession(profile=cfg.profile, headless=eff_headless, config=cfg)
        await sess.start()
        try:
            return await execute_google_docs_build(
                recipe_name=prog.recipe_name,
                doc_title=doc_title,
                full_text=letter_text,
                bold_target="Subject:",
                target_url=str(saved_inputs.get("url") or doc_url or "https://docs.new"),
                fmt=fmt,
                download_dir=str(prog.outputs.get("download_dir") or "") or None,
                yes=True,
                copy=False,
                open_folder=False,
                session=sess,
                ui=out,
                provider=provider,
                config=cfg,
                context={
                    "yolo": yolo,
                    "resume_progress": prog,
                    "caution_preapproved": True,
                },
                resume_doc_url=doc_url or None,
                resume_from_download=bool(typed_done and doc_url),
                initial_state=dict(prog.outputs),
            )
        finally:
            await sess.close()
    else:
        spec = dict(saved_inputs)

    out.print(
        f"[{CYAN}]Resuming '{prog.recipe_name}' ({run_id}) from step "
        f"{prog.current_step + 1}/{len(prog.step_names)} (skipping {len(prog.completed_steps)} completed step(s))...[/]"
    )
    return await run_recipe(
        recipe,
        spec,
        provider=provider,
        config=cfg,
        ui=out,
        headless=headless,
        yolo=yolo,
        extra_context={"resume_progress": prog},
    )
