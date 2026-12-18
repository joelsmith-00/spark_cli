"""Recipe execution orchestrator and interactive confirmation/routing helpers."""

from __future__ import annotations

import builtins
import time
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.planner import Plan
from spark_cli.agent.runlog import RunLogger
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.providers.ollama import ollama_status_scope
from spark_cli.recipes.base import Recipe, RecipeResult
from spark_cli.recipes.progress import RecipeProgress, RecipeStepProgress, save_progress
from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe
from spark_cli.safety import (
    OutsideAllowedRootsError,
    RiskLevel,
    is_denied_url,
    is_interactive_allowlist_prompt_active,
    load_domain_policy,
    log_audit_event,
    resolve_effective_mode,
)
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console

_ORIG_INPUT = builtins.input


def render_recipe_inputs_table(
    recipe: Recipe,
    inputs: dict[str, Any],
    console: Console,
) -> None:
    """Print extracted recipe inputs in a styled Rich table."""
    table = Table(
        title=f"[bold {YELLOW}]⚡ Recipe Inputs: {recipe.name}[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("Input", style=f"bold {CYAN}")
    table.add_column("Type", style="dim")
    table.add_column("Value")

    for inp in recipe.inputs:
        val = inputs.get(inp.name)
        if recipe.name == "youtube-upload" and inp.name == "made_for_kids" and val is None:
            shown = "[yellow](required — will ask)[/yellow]"
        else:
            shown = "(none)" if val is None else str(val)
        table.add_row(inp.name, inp.type, shown)
    console.print(table)


def confirm_recipe_inputs(
    recipe: Recipe,
    inputs: dict[str, Any],
    console: Console,
    *,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    status_out: Optional[dict[str, str]] = None,
) -> tuple[bool, dict[str, Any]]:
    """Show ``Using recipe: <name>``, print inputs table, and ask ``Run this? [y/n/edit]``."""
    console.print(f"[bold {CYAN}]Using recipe:[/] [bold {YELLOW}]{recipe.name}[/]")
    current = dict(inputs)
    reader = input_fn or builtins.input

    while True:
        render_recipe_inputs_table(recipe, current, console)
        if yes:
            if status_out is not None:
                status_out["reason"] = "approved"
            return True, current

        try:
            ans = (reader("Run this? [y/n/edit]: ") or "n").strip().lower()
        except (EOFError, KeyboardInterrupt):
            if status_out is not None:
                status_out["reason"] = "eof"
            return False, current

        if ans in ("y", "yes"):
            if status_out is not None:
                status_out["reason"] = "approved"
            return True, current
        if ans in ("n", "no"):
            if status_out is not None:
                status_out["reason"] = "declined"
            return False, current
        if ans in ("e", "edit"):
            try:
                raw_edit = reader("Enter key=value (blank to finish editing): ").strip()
            except (EOFError, KeyboardInterrupt):
                return False, current
            if raw_edit and "=" in raw_edit:
                k, v = raw_edit.split("=", 1)
                current[k.strip()] = v.strip()
                try:
                    current = recipe.resolve_inputs(current)
                except ValueError as err:
                    console.print(f"[{RED}]✘ {err}[/]")
            continue
        return False, current


async def run_recipe(
    recipe: Recipe,
    raw_inputs: dict[str, Any],
    *,
    session: Optional[BrowserSession] = None,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    headless: Optional[bool] = None,
    yolo: bool = False,
    profile: Optional[str] = None,
    out_dir: Optional[str] = None,
    no_dashboard: bool = False,
    extra_context: Optional[dict[str, Any]] = None,
) -> RecipeResult:
    """Generate spec/content and run a Recipe with Dashboard, Safety, Progress, and Audit Logs."""
    t0 = time.monotonic()
    cfg = config or load_config()
    out_console = ui or create_console()
    active_provider = provider or get_provider(cfg)
    effective_headless = cfg.headless if headless is None else headless
    active_profile = profile or cfg.profile

    resolved_inputs = recipe.resolve_inputs(raw_inputs)
    if recipe.name == "youtube-upload" and not resolved_inputs.get("made_for_kids"):
        from spark_cli.recipes.youtube_upload import prompt_made_for_kids

        resolved_inputs["made_for_kids"] = prompt_made_for_kids(console=out_console)

    domain_policy = load_domain_policy()
    effective_mode = resolve_effective_mode(cfg, domain_policy, yolo=yolo)

    target_url = str(resolved_inputs.get("url") or "")
    logger = RunLogger(
        task=f"recipe:{recipe.name} {target_url}".strip(),
        url=target_url or None,
        provider_name=active_provider.name,
        model_name=getattr(active_provider, "model", active_provider.name),
    )

    def _on_ollama_status(msg: str) -> None:
        out_console.print(f"[{YELLOW}]⏳ Ollama: {msg}[/]")

    try:
        with ollama_status_scope(_on_ollama_status):
            spec = await recipe.generate(resolved_inputs, active_provider)
    except Exception as exc:
        if isinstance(exc, ValueError) and "cancelled" in str(exc).lower():
            raise
        err_low = str(exc).lower()
        is_model_err = (
            "timed out" in err_low
            or "timeout" in err_low
            or "ollama" in err_low
            or "ollama" in type(exc).__name__.lower()
        )
        safe_inputs = {k: v for k, v in resolved_inputs.items() if not k.startswith("_")}
        save_progress(
            logger.run_dir,
            RecipeProgress(
                run_id=logger.run_id,
                recipe_name=recipe.name,
                inputs=safe_inputs,
                step_names=["Generate content"],
                current_step=0,
                steps=[
                    RecipeStepProgress(
                        step_index=0,
                        name="Generate content",
                        status="failed",
                        message=str(exc),
                    )
                ],
                status="failed",
            ),
        )
        logger.save_result(
            success=False,
            result_text=f"Content generation failed: {exc}",
            steps=0,
            final_url=target_url or None,
            files=[],
            duration_s=round(time.monotonic() - t0, 3),
        )
        if is_model_err:
            resume_hint = (
                f"spark form {safe_inputs.get('topic', '')!r}"
                if recipe.name == "google-form"
                else f"spark resume {logger.run_id}"
            )
            out_console.print(
                Panel(
                    "The local model did not answer in time: run `ollama ps`, retry, or use a smaller model.\n"
                    f"Preserved inputs: {safe_inputs}\n"
                    f"Retry / resume command: [cyan]{resume_hint}[/]\n"
                    f"[dim]Run ID: {logger.run_id} | Error: {exc}[/dim]",
                    title=f"[bold {YELLOW}]⚡ Local Model Timeout[/]",
                    box=box.ROUNDED,
                    border_style=YELLOW,
                    padding=(0, 2),
                )
            )
        else:
            out_console.print(f"[bold red]✘ Recipe '{recipe.name}' failed:[/bold red] {exc}")
        return RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message=str(exc),
            outputs={"preserved_inputs": safe_inputs, "model_timeout": is_model_err},
            run_id=logger.run_id,
            run_dir=str(logger.run_dir),
            duration_s=round(time.monotonic() - t0, 3),
        )

    step_names = recipe.step_names(spec)
    target_url = str(resolved_inputs.get("url") or spec.get("url") or "")

    if target_url and is_denied_url(target_url, domain_policy):
        reason = f"Target URL '{target_url}' is blocked by deny_domains policy."
        log_audit_event(
            logger.run_id, f"recipe:{recipe.name}", RiskLevel.BLOCKED.value, "blocked", reason, url=target_url
        )
        res = RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message=reason,
            run_id=logger.run_id,
            run_dir=str(logger.run_dir),
            duration_s=round(time.monotonic() - t0, 3),
        )
        out_console.print(
            SparkDashboard(
                task=f"Recipe: {recipe.name}",
                max_steps=max(1, len(step_names)),
                model=getattr(active_provider, "model", active_provider.name),
                safety_mode=effective_mode,
                console=out_console,
                no_dashboard=True,
            ).render_final_panel(
                success=False,
                result_text=reason,
                steps=0,
                duration_s=res.duration_s,
                final_url=target_url,
                run_id=logger.run_id,
                run_dir=str(logger.run_dir),
            )
        )
        return res

    dashboard = SparkDashboard(
        task=f"Recipe {recipe.name}: {target_url or recipe.description}",
        max_steps=max(1, len(step_names)),
        model=getattr(active_provider, "model", active_provider.name),
        safety_mode=effective_mode,
        console=out_console,
        no_dashboard=no_dashboard,
    )
    dashboard.set_plan(Plan(subgoals=step_names, start_url=target_url or None))
    if dashboard.use_live:
        dashboard.start()

    owns_session = session is None
    skip_browser_launch = bool(spec.get("local")) and owns_session
    active_session = session or BrowserSession(
        profile=active_profile,
        headless=effective_headless,
        downloads_dir=out_dir or cfg.downloads_dir,
        config=cfg,
    )

    result: RecipeResult
    try:
        if owns_session and not skip_browser_launch:
            await active_session.start()

        exec_ctx: dict[str, Any] = {
            "dashboard": dashboard,
            "logger": logger,
            "yolo": yolo,
        }
        if extra_context:
            exec_ctx.update(extra_context)
        result = await recipe.execute(
            spec,
            active_session,
            out_console,
            provider=active_provider,
            config=cfg,
            context=exec_ctx,
        )
        if result.success:
            verified = await recipe.verify(result, active_session)
            if not verified:
                result.success = False
                result.message = f"Verification failed for recipe '{recipe.name}'."
    except (KeyboardInterrupt,):
        result = RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message="Aborted by user (Ctrl+C).",
            run_id=logger.run_id,
            run_dir=str(logger.run_dir),
            duration_s=round(time.monotonic() - t0, 3),
        )
    except OutsideAllowedRootsError as exc:
        if is_interactive_allowlist_prompt_active():
            raise
        result = RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message=f"Recipe error: {exc}",
            run_id=logger.run_id,
            run_dir=str(logger.run_dir),
            duration_s=round(time.monotonic() - t0, 3),
        )
    except Exception as exc:
        result = RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message=f"Recipe error: {exc}",
            run_id=logger.run_id,
            run_dir=str(logger.run_dir),
            duration_s=round(time.monotonic() - t0, 3),
        )
    finally:
        dashboard.stop()
        if owns_session and not skip_browser_launch:
            await active_session.close()

    total_dur = round(time.monotonic() - t0, 3)
    result.duration_s = total_dur
    result.run_id = logger.run_id
    result.run_dir = str(logger.run_dir)
    logger.save_result(
        success=result.success,
        result_text=result.message,
        steps=result.steps_run,
        final_url=str((result.outputs or {}).get("share_url") or (result.outputs or {}).get("edit_url") or target_url or "") or None,
        files=result.files,
        duration_s=total_dur,
    )
    if result.outputs:
        try:
            import json
            res_obj = json.loads(logger.result_file.read_text(encoding="utf-8"))
            res_obj["outputs"] = result.outputs
            logger.result_file.write_text(json.dumps(res_obj, indent=2, default=str), encoding="utf-8")
        except Exception:
            pass

    if cfg.auto_report and result.run_id:
        try:
            from spark_cli.reports.html import generate_run_report

            generate_run_report(result.run_id)
        except Exception:
            pass

    out_console.print(
        dashboard.render_final_panel(
            success=result.success,
            result_text=result.message,
            steps=result.steps_run,
            duration_s=total_dur,
            final_url=target_url or None,
            files=result.files,
            run_id=result.run_id,
            run_dir=result.run_dir,
        )
    )
    return result


async def try_route_and_run_recipe(
    task: str,
    url: Optional[str],
    *,
    session: Optional[BrowserSession] = None,
    provider: BaseProvider,
    config: SparkConfig,
    console: Console,
    headless: Optional[bool] = None,
    yolo: bool = False,
    yes: bool = False,
    profile: Optional[str] = None,
    out_dir: Optional[str] = None,
    no_dashboard: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Optional[RecipeResult]:
    """Match ``task`` against registered recipes, confirm inputs, and run if approved."""
    recipe, _score = match_recipe(task, config=config, provider=provider)
    if recipe is None:
        return None

    try:
        with ollama_status_scope(lambda m: console.print(f"[{YELLOW}]⏳ Ollama: {m}[/]")):
            extracted = await extract_recipe_inputs(recipe, task, url, provider)
    except ValueError as err:
        console.print(f"[{RED}]✘ Recipe '{recipe.name}' could not parse inputs: {err}[/]")
        return RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message=str(err),
        )
    except Exception as err:
        console.print(
            Panel(
                "The local model did not answer in time: run `ollama ps`, retry, or use a smaller model.\n"
                f"[dim]Recipe: {recipe.name} | Error: {err}[/dim]",
                title=f"[bold {YELLOW}]⚡ Local Model Timeout[/]",
                box=box.ROUNDED,
                border_style=YELLOW,
                padding=(0, 2),
            )
        )
        return RecipeResult(
            success=False,
            recipe_name=recipe.name,
            message=str(err),
            outputs={"model_timeout": True},
        )

    if recipe.name in (
        "google-doc-letter",
        "meeting-minutes",
        "notice",
        "report-outline",
        "summarize-document",
        "make-slides",
        "excel-from-text",
        "fix-document",
        "doc-from-reference",
        "fill-template",
        "fill-pdf",
    ):
        extracted["yes"] = yes
        if out_dir and recipe.name in (
            "summarize-document",
            "make-slides",
            "excel-from-text",
            "fix-document",
            "doc-from-reference",
            "fill-template",
            "fill-pdf",
        ):
            extracted["out"] = out_dir
        if input_fn is not None and recipe.name in (
            "summarize-document",
            "make-slides",
            "excel-from-text",
            "fix-document",
            "doc-from-reference",
            "fill-template",
            "fill-pdf",
        ):
            extracted["_input_fn"] = input_fn
            extracted["_console"] = console
        try:
            return await run_recipe(
                recipe,
                extracted,
                session=session,
                provider=provider,
                config=config,
                ui=console,
                headless=headless,
                yolo=yolo,
                profile=profile,
                out_dir=out_dir,
                no_dashboard=no_dashboard,
            )
        except ValueError as err:
            if "cancelled" in str(err).lower():
                return RecipeResult(
                    success=True,
                    recipe_name=recipe.name,
                    message="Cancelled by user.",
                    outputs={"cancelled": True},
                )
            raise

    confirm_status: dict[str, str] = {}
    approved, final_inputs = confirm_recipe_inputs(
        recipe,
        extracted,
        console,
        yes=yes,
        input_fn=input_fn,
        status_out=confirm_status,
    )
    if not approved:
        if confirm_status.get("reason") == "eof":
            return None
        console.print(f"[{YELLOW}]Recipe '{recipe.name}' cancelled.[/]")
        return RecipeResult(
            success=True,
            recipe_name=recipe.name,
            message="Cancelled by user.",
            outputs={"cancelled": True},
        )

    return await run_recipe(
        recipe,
        final_inputs,
        session=session,
        provider=provider,
        config=config,
        ui=console,
        headless=headless,
        yolo=yolo,
        profile=profile,
        out_dir=out_dir,
        no_dashboard=no_dashboard,
    )
