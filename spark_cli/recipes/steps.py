"""Deterministic Step runner with retries, fallback agent loop, progress, and audit logs."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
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
    optional: bool = False
    require_nonempty_result: bool = False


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
            elif step.require_nonempty_result:
                passed = bool(result_data)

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
        "completed_elements",
        "last_completed_element",
        "page_setup_done",
        "columns_done",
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
    resume_progress: Optional[RecipeProgress] = None,
    skip_step_indices: Optional[set[int]] = None,
    preapproved_caution_kinds: Optional[set[str]] = None,
    recovery_input_fn: Optional[Callable[[str], str]] = None,
    allow_recovery_menu: bool = True,
) -> tuple[bool, RecipeProgress, dict[str, Any], list[StepResult]]:
    """Run ordered recipe Steps with safety checks, diagnostics, recovery menu, and progress."""
    from spark_cli.recipes.diagnose import capture_recipe_diagnostic

    cfg = config or load_config()
    out_console = ui or create_console()
    domain_policy = load_domain_policy()
    effective_mode = resolve_effective_mode(cfg, domain_policy, yolo=yolo)
    remembered_caution_kinds: set[str] = set(preapproved_caution_kinds or ())
    shared_state: dict[str, Any] = dict(state or {})
    if resume_progress is not None:
        for k, v in (resume_progress.outputs or {}).items():
            shared_state.setdefault(k, v)

    run_id = logger.run_id if logger is not None else f"recipe_{int(time.time())}"
    if logger is not None:
        run_dir = logger.run_dir
    else:
        from spark_cli.config import get_spark_home
        run_dir = get_spark_home() / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

    completed_set: set[int] = set(skip_step_indices or ())
    if resume_progress is not None:
        completed_set |= set(resume_progress.completed_steps)

    plan = Plan(subgoals=[s.name for s in steps], start_url=inputs.get("url"))
    for c_idx in sorted(completed_set):
        if 0 <= c_idx < len(steps):
            plan.mark_done(c_idx + 1)
    if logger is not None:
        logger.set_plan(plan)
    if dashboard is not None:
        dashboard.set_plan(plan)

    step_items: list[RecipeStepProgress] = []
    for idx, s in enumerate(steps):
        prior = (
            resume_progress.steps[idx]
            if (resume_progress is not None and idx < len(resume_progress.steps))
            else None
        )
        if idx in completed_set:
            st_val = prior.status if prior and prior.status in ("done", "skipped") else "done"
            step_items.append(
                RecipeStepProgress(
                    step_index=idx,
                    name=s.name,
                    status=st_val,
                    attempts=prior.attempts if prior else 0,
                    used_fallback=prior.used_fallback if prior else False,
                    message=prior.message if prior else "Completed in prior run.",
                    duration_s=prior.duration_s if prior else 0.0,
                )
            )
        else:
            step_items.append(RecipeStepProgress(step_index=idx, name=s.name))

    progress = RecipeProgress(
        run_id=run_id,
        recipe_name=recipe_name,
        inputs=inputs,
        step_names=[s.name for s in steps],
        completed_steps=sorted(completed_set),
        current_step=next((i for i in range(len(steps)) if i not in completed_set), len(steps)),
        steps=step_items,
        outputs=dict(resume_progress.outputs if resume_progress is not None else {}),
    )
    save_progress(run_dir, progress)

    def _can_prompt_recovery() -> bool:
        if not allow_recovery_menu:
            return False
        if recovery_input_fn is not None:
            return True
        if os.environ.get("SPARK_NON_INTERACTIVE") == "1":
            return False
        try:
            return bool(sys.stdin.isatty())
        except Exception:
            return False

    async def _record_failure_diagnostic(idx: int, step_obj: Step, err_msg: str) -> None:
        diag = await capture_recipe_diagnostic(
            run_id=run_id,
            run_dir=run_dir,
            recipe_name=recipe_name,
            failing_step=step_obj.name,
            failing_step_index=idx,
            error_message=err_msg,
            session=session,
            state=shared_state,
            optional_step=step_obj.optional,
        )
        shared_state["failed_step"] = step_obj.name
        if diag.locators_tried:
            shared_state["failed_locator"] = diag.locators_tried[-1].get("locator", "")
        if diag.screenshot_path:
            shared_state["failed_screenshot"] = diag.screenshot_path
        _sync_progress_outputs(progress, shared_state)
        save_progress(run_dir, progress)

    results: list[StepResult] = []
    all_ok = True

    for idx, step in enumerate(steps):
        step_num = idx + 1
        if idx in completed_set:
            if dashboard is not None:
                dashboard.finish_step(step_num, step.name, "ok", 0.0)
            continue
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
                await _record_failure_diagnostic(idx, step, decision.reason)
                out_console.print(f"[{YELLOW}]Run: spark diagnose {run_id}[/]")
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
                    await _record_failure_diagnostic(idx, step, f"User refused step ({choice}).")
                    out_console.print(f"[{YELLOW}]Run: spark diagnose {run_id}[/]")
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

        step_done_or_skipped = False
        while True:
            shared_state["_locators_tried"] = []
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
                "auto",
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
                if idx not in progress.completed_steps:
                    progress.completed_steps.append(idx)
                plan.mark_done(step_num)
                if dashboard is not None:
                    dashboard.set_plan(plan)
                    dashboard.finish_step(step_num, step.name, "ok", res.duration_s)
                else:
                    out_console.print(f"[{CYAN}][{step_num}/{len(steps)}][/] {step.name} [{GREEN}]✔[/]")
                save_progress(run_dir, progress)
                step_done_or_skipped = True
                break

            await _record_failure_diagnostic(idx, step, res.message)
            if not _can_prompt_recovery():
                progress.steps[idx].status = "failed"
                progress.status = "failed"
                save_progress(run_dir, progress)
                if dashboard is not None:
                    dashboard.finish_step(step_num, step.name, "fail", res.duration_s)
                else:
                    out_console.print(f"[{CYAN}][{step_num}/{len(steps)}][/] {step.name} [{RED}]✘[/] {res.message}")
                out_console.print(f"[{YELLOW}]Run: spark diagnose {run_id}[/]")
                break

            if dashboard is not None:
                dashboard.pause()
            prompt_call = recovery_input_fn or input
            out_console.print(f"\n[bold {RED}]✘ Step {step_num}/{len(steps)} failed:[/] {step.name} — {res.message}")
            out_console.print(f"[{YELLOW}]Run: spark diagnose {run_id}[/]")
            menu_opts = (
                "[r] retry step  [s] skip step  [c] continue manually in browser then resume  [a] abort"
                if step.optional
                else "[r] retry step  [c] continue manually in browser then resume  [a] abort"
            )
            action_taken = "abort"
            while True:
                try:
                    choice = prompt_call(f"{menu_opts}: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    choice = "a"
                if choice in ("r", "retry"):
                    action_taken = "retry"
                    break
                if choice in ("s", "skip"):
                    if not step.optional:
                        out_console.print(f"[{YELLOW}]'{step.name}' is required and cannot be skipped.[/]")
                        continue
                    action_taken = "skip"
                    break
                if choice in ("c", "continue"):
                    try:
                        manual_ack = prompt_call(
                            f"Complete '{step.name}' manually in the browser, then press Enter to resume (or 'a' to abort): "
                        ).strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        manual_ack = "a"
                    if manual_ack in ("a", "abort"):
                        action_taken = "abort"
                    else:
                        action_taken = "continue"
                    break
                if choice in ("a", "abort", ""):
                    action_taken = "abort"
                    break
                out_console.print(f"[{YELLOW}]Please choose r, {'s, ' if step.optional else ''}c, or a.[/]")

            if dashboard is not None and action_taken != "abort":
                dashboard.resume()

            if action_taken == "retry":
                out_console.print(f"[{CYAN}]Retrying '{step.name}'...[/]")
                continue
            if action_taken == "skip":
                progress.steps[idx].status = "skipped"
                progress.steps[idx].message = f"Skipped by user after failure: {res.message}"
                if idx not in progress.completed_steps:
                    progress.completed_steps.append(idx)
                shared_state.setdefault("skipped_steps", []).append(step.name)
                plan.mark_done(step_num)
                if dashboard is not None:
                    dashboard.set_plan(plan)
                    dashboard.finish_step(step_num, step.name, "ok", res.duration_s)
                else:
                    out_console.print(f"[{CYAN}][{step_num}/{len(steps)}][/] {step.name} [{YELLOW}]skipped[/]")
                save_progress(run_dir, progress)
                step_done_or_skipped = True
                break
            if action_taken == "continue":
                progress.steps[idx].status = "done"
                progress.steps[idx].message = "Completed manually in browser and resumed."
                if idx not in progress.completed_steps:
                    progress.completed_steps.append(idx)
                plan.mark_done(step_num)
                if dashboard is not None:
                    dashboard.set_plan(plan)
                    dashboard.finish_step(step_num, step.name, "ok", res.duration_s)
                save_progress(run_dir, progress)
                step_done_or_skipped = True
                break

            progress.steps[idx].status = "failed"
            progress.status = "failed"
            save_progress(run_dir, progress)
            if dashboard is not None:
                dashboard.finish_step(step_num, step.name, "fail", res.duration_s)
            break

        if not step_done_or_skipped:
            all_ok = False
            break

    if all_ok:
        # Final artifact integrity check: refuse completion if any recorded output file is missing/empty.
        candidate_paths: list[str] = []
        for k in ("output_path", "docx_path", "pdf_path"):
            v = shared_state.get(k)
            if isinstance(v, str) and v.strip():
                candidate_paths.append(v.strip())
        for lk in ("files", "downloaded_files"):
            lv = shared_state.get(lk)
            if isinstance(lv, list):
                candidate_paths.extend(str(x).strip() for x in lv if str(x).strip())

        missing_artifacts = [
            cp for cp in candidate_paths if not (Path(cp).is_file() and Path(cp).stat().st_size > 0)
        ]
        if missing_artifacts:
            all_ok = False
            progress.status = "failed"
            msg = f"Expected output artifact missing or empty: {', '.join(missing_artifacts)}"
            if progress.steps:
                progress.steps[-1].status = "failed"
                progress.steps[-1].message = msg
            save_progress(run_dir, progress)
        else:
            progress.status = "completed"
            save_progress(run_dir, progress)

    return all_ok, progress, shared_state, results
