"""Deterministic Step runner with retries, fallback agent loop, progress, and audit logs."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence

from pydantic import BaseModel
from rich.console import Console

from spark_cli.agent.actions import ActionResult, WaitAction
from spark_cli.agent.planner import Plan
from spark_cli.agent.runlog import RunLogger
from spark_cli.agent.snapshot import Snapshot, take_snapshot
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.progress import (
    RecipeProgress,
    RecipeStepProgress,
    save_progress,
)
from spark_cli.safety import (
    Risk,
    RiskLevel,
    ask_action_confirmation,
    evaluate_policy,
    is_stop_requested,
    load_domain_policy,
    log_audit_event,
    resolve_effective_mode,
)
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.theme import CYAN, GREEN, RED, YELLOW, create_console


class NonRetryableStepError(RuntimeError):
    """Raised when a recipe step must fail immediately without retries or LLM fallback."""


class StepResult(BaseModel):
    """Outcome of running a single deterministic recipe Step."""

    ok: bool
    message: str
    attempts: int = 1
    used_fallback: bool = False
    duration_s: float = 0.0
    data: Optional[Any] = None


@dataclass
class Step:
    """Declarative deterministic recipe step with success check, retries, and fallback goal."""

    name: str
    action_fn: Callable[[BrowserSession, dict[str, Any]], Awaitable[Any]]
    check_fn: Optional[Callable[[BrowserSession, dict[str, Any], Any], Awaitable[bool]]] = None
    max_retries: int = 2
    fallback_goal: Optional[str] = None
    expect_snapshot_change: bool = False
    risk_hint: Optional[Risk] = None
    allow_fallback: bool = True


async def run_step(
    step: Step,
    session: BrowserSession,
    state: dict[str, Any],
    *,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    yolo: bool = False,
) -> StepResult:
    """Execute ``step`` with up to ``max_retries`` (2 retries) and optional 6-step fallback."""
    t0 = time.monotonic()
    last_err = ""
    attempts = 0
    total_tries = 1 + max(0, step.max_retries)

    for attempt in range(1, total_tries + 1):
        attempts = attempt
        try:
            before_hash = ""
            if step.expect_snapshot_change:
                try:
                    before_hash = (await take_snapshot(session.page)).content_hash
                except Exception:
                    before_hash = ""

            result_data = await step.action_fn(session, state)

            passed = True
            if step.check_fn is not None:
                passed = bool(await step.check_fn(session, state, result_data))
            elif step.expect_snapshot_change:
                after_snap = await take_snapshot(session.page)
                passed = after_snap.content_hash != before_hash

            if passed:
                return StepResult(
                    ok=True,
                    message=f"Step '{step.name}' completed on attempt {attempt}.",
                    attempts=attempts,
                    used_fallback=False,
                    duration_s=round(time.monotonic() - t0, 3),
                    data=result_data,
                )
            last_err = f"Success check failed for '{step.name}'."
        except NonRetryableStepError as exc:
            return StepResult(
                ok=False,
                message=str(exc),
                attempts=attempts,
                used_fallback=False,
                duration_s=round(time.monotonic() - t0, 3),
            )
        except Exception as exc:
            last_err = str(exc)

    # Retries exhausted -> run generic Stage 5 loop for just fallback_goal (max 6 steps)
    if step.fallback_goal and step.allow_fallback:
        from spark_cli.agent.loop import run_task

        fallback_res = await run_task(
            task=step.fallback_goal,
            url=None,
            session=session,
            provider=provider,
            config=config,
            ui=ui,
            max_steps=6,
            yolo=yolo,
            fastpath=False,
            no_dashboard=True,
        )
        return StepResult(
            ok=fallback_res.success,
            message=(
                f"Fallback succeeded: {fallback_res.result_text}"
                if fallback_res.success
                else f"Fallback failed after {attempts} attempts: {fallback_res.result_text}"
            ),
            attempts=attempts,
            used_fallback=True,
            duration_s=round(time.monotonic() - t0, 3),
            data=fallback_res.result_text,
        )

    return StepResult(
        ok=False,
        message=f"Step '{step.name}' failed after {attempts} attempt(s): {last_err}",
        attempts=attempts,
        used_fallback=False,
        duration_s=round(time.monotonic() - t0, 3),
    )


def _sync_progress_outputs(progress: RecipeProgress, shared_state: dict[str, Any]) -> None:
    """Copy resumable primitive/dict keys from shared_state into progress.outputs."""
    for key in (
        "completed_questions",
        "form_id",
        "doc_id",
        "doc_url",
        "title",
        "typed_chars",
        "docx_path",
        "pdf_path",
        "downloaded_files",
        "edit_url",
        "share_url",
        "form_spec",
        "verification",
        "failed_step",
        "failed_locator",
        "failed_screenshot",
    ):
        if key in shared_state and shared_state[key] is not None:
            progress.outputs[key] = shared_state[key]


async def execute_recipe_steps(
    recipe_name: str,
    steps: Sequence[Step],
    inputs: dict[str, Any],
    session: BrowserSession,
    *,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    dashboard: Optional[SparkDashboard] = None,
    logger: Optional[RunLogger] = None,
    state: Optional[dict[str, Any]] = None,
    yolo: bool = False,
) -> tuple[bool, RecipeProgress, dict[str, Any], list[StepResult]]:
    """Run ordered recipe Steps with safety checks, progress.json persistence, audit, and dashboard."""
    cfg = config or load_config()
    out_console = ui or create_console()
    domain_policy = load_domain_policy()
    effective_mode = resolve_effective_mode(cfg, domain_policy, yolo=yolo)
    remembered_caution_kinds: set[str] = set()
    shared_state: dict[str, Any] = dict(state or {})

    run_id = logger.run_id if logger is not None else f"recipe_{int(time.time())}"
    run_dir = logger.run_dir if logger is not None else (cfg.screenshots_dir and None)
    if logger is not None:
        run_dir = logger.run_dir
    else:
        from spark_cli.config import get_spark_home
        run_dir = get_spark_home() / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

    plan = Plan(subgoals=[s.name for s in steps], start_url=inputs.get("url"))
    if logger is not None:
        logger.set_plan(plan)
    if dashboard is not None:
        dashboard.set_plan(plan)

    progress = RecipeProgress(
        run_id=run_id,
        recipe_name=recipe_name,
        inputs=inputs,
        step_names=[s.name for s in steps],
        steps=[
            RecipeStepProgress(step_index=idx, name=s.name)
            for idx, s in enumerate(steps)
        ],
    )
    save_progress(run_dir, progress)

    results: list[StepResult] = []
    all_ok = True

    for idx, step in enumerate(steps):
        step_num = idx + 1
        if is_stop_requested():
            progress.status = "stopped"
            save_progress(run_dir, progress)
            log_audit_event(
                run_id,
                f"recipe:{recipe_name}:{step.name}",
                RiskLevel.BLOCKED.value,
                "blocked",
                "~/.spark/STOP kill switch detected",
            )
            all_ok = False
            break

        progress.current_step = idx
        progress.steps[idx].status = "running"
        save_progress(run_dir, progress)
        if dashboard is not None:
            dashboard.begin_step(step_num, step.name)

        try:
            cur_url = session.page.url
        except Exception:
            cur_url = str(inputs.get("url") or "")
        if dashboard is not None and cur_url:
            dashboard.set_url(cur_url)

        # Optional pre-step Risk gate (e.g. create_edit on trusted domain -> CAUTION ask once)
        if step.risk_hint is not None:
            decision = evaluate_policy(
                step.risk_hint,
                cur_url,
                domain_policy,
                effective_mode,
                remembered_caution_kinds=remembered_caution_kinds,
                in_recipe=True,
            )
            if decision.decision == "block":
                all_ok = False
                progress.steps[idx].status = "failed"
                progress.steps[idx].message = decision.reason
                progress.status = "failed"
                save_progress(run_dir, progress)
                log_audit_event(
                    run_id,
                    f"recipe:{recipe_name}:{step.name}",
                    step.risk_hint.level.value,
                    "blocked",
                    decision.reason,
                    url=cur_url,
                )
                if dashboard is not None:
                    dashboard.finish_step(step_num, step.name, "blocked", 0.0)
                break
            if decision.decision == "ask":
                if dashboard is not None:
                    dashboard.pause()
                try:
                    choice = ask_action_confirmation(
                        step.risk_hint,
                        WaitAction(seconds=0.1),
                        None,
                        task=f"Recipe {recipe_name}: {step.name}",
                        url=cur_url,
                        provider=provider,
                        console=out_console,
                    )
                finally:
                    if dashboard is not None:
                        dashboard.resume()
                if choice in ("n", "s"):
                    all_ok = False
                    progress.steps[idx].status = "failed"
                    progress.steps[idx].message = f"User refused step ({choice})."
                    progress.status = "stopped" if choice == "s" else "failed"
                    save_progress(run_dir, progress)
                    log_audit_event(
                        run_id,
                        f"recipe:{recipe_name}:{step.name}",
                        step.risk_hint.level.value,
                        "asked-stop" if choice == "s" else "asked-no",
                        step.risk_hint.reason,
                        url=cur_url,
                    )
                    if dashboard is not None:
                        dashboard.finish_step(step_num, step.name, "refused", 0.0)
                    break
                if choice in ("a", "y") and step.risk_hint.level == RiskLevel.CAUTION:
                    remembered_caution_kinds.add(step.risk_hint.kind)
                log_audit_event(
                    run_id,
                    f"recipe:{recipe_name}:{step.name}",
                    step.risk_hint.level.value,
                    "asked-once-kind" if choice == "a" else "asked-yes",
                    step.risk_hint.reason,
                    url=cur_url,
                )

        res = await run_step(
            step,
            session,
            shared_state,
            provider=provider,
            config=cfg,
            ui=out_console,
            yolo=yolo,
        )
        results.append(res)

        try:
            snap_after = await take_snapshot(session.page, include_screenshot=bool(logger))
        except Exception:
            snap_after = Snapshot(url=cur_url)

        if logger is not None:
            logger.log_step(
                step_num,
                snap_after,
                f"RECIPE {recipe_name} STEP {step_num}: {step.name}",
                res.message,
                None,
                ActionResult(
                    ok=res.ok,
                    message=res.message,
                    new_url=snap_after.url,
                    changed=res.ok,
                ),
                res.duration_s,
                screenshot_jpeg=snap_after.screenshot_jpeg,
            )

        log_audit_event(
            run_id,
            f"recipe:{recipe_name}:{step.name}",
            step.risk_hint.level.value if step.risk_hint else RiskLevel.SAFE.value,
            "auto" if step.risk_hint is None else "auto",
            res.message,
            url=snap_after.url or cur_url,
        )

        progress.steps[idx].attempts = res.attempts
        progress.steps[idx].used_fallback = res.used_fallback
        progress.steps[idx].message = res.message
        progress.steps[idx].duration_s = res.duration_s
        _sync_progress_outputs(progress, shared_state)

        if res.ok:
            progress.steps[idx].status = "done"
            progress.completed_steps.append(idx)
            plan.mark_done(step_num)
            if dashboard is not None:
                dashboard.set_plan(plan)
                dashboard.finish_step(step_num, step.name, "ok", res.duration_s)
            else:
                out_console.print(f"[{CYAN}][{step_num}/{len(steps)}][/] {step.name} [{GREEN}]✔[/]")
            save_progress(run_dir, progress)
        else:
            progress.steps[idx].status = "failed"
            progress.status = "failed"
            save_progress(run_dir, progress)
            if dashboard is not None:
                dashboard.finish_step(step_num, step.name, "fail", res.duration_s)
            else:
                out_console.print(f"[{CYAN}][{step_num}/{len(steps)}][/] {step.name} [{RED}]✘[/] {res.message}")
            all_ok = False
            break

    if all_ok:
        progress.status = "completed"
        save_progress(run_dir, progress)

    return all_ok, progress, shared_state, results
