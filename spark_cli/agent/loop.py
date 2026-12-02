"""Autonomous browser agent loop for Spark CLI (Stage 5)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

from spark_cli.agent.actions import (
    ACTION_JSON_SCHEMA,
    ActionParseError,
    ActionResult,
    ActionValidationError,
    AskUserAction,
    ClickAction,
    DownloadAction,
    ExtractAction,
    FinishAction,
    GoBackAction,
    GotoAction,
    NewTabAction,
    PressKeyAction,
    ScreenshotAction,
    ScrollAction,
    SelectAction,
    SparkAction,
    SwitchTabAction,
    TypeAction,
    UploadFileAction,
    WaitAction,
    parse_action,
    validate_action,
)
from spark_cli.agent.executor import execute
from spark_cli.agent.formfill import run_form_fastpath, should_run_form_fastpath
from spark_cli.agent.guard import (
    AgentGuard,
    detect_noop,
    is_error_page,
    page_signature,
    verify_finish,
    verify_subgoal,
)
from spark_cli.agent.memory import (
    get_hints_for_task,
    is_sensitive_input_field,
    record_successful_run_memory,
)
from spark_cli.agent.planner import Plan, create_plan
from spark_cli.agent.prompts import SYSTEM_PROMPT, build_step_prompt
from spark_cli.agent.runlog import RunLogger
from spark_cli.agent.safety import ask_confirmation, needs_confirmation
from spark_cli.agent.snapshot import Snapshot, take_snapshot
from spark_cli.browser import (
    BrowserSession,
    SparkBrowserError,
    detect_blocker,
    wait_for_human,
)
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.ui.theme import CYAN, GREEN, ORANGE, PURPLE, RED, YELLOW, create_console


class RunResult(BaseModel):
    """Final outcome of an autonomous agent task run."""

    success: bool
    result_text: str
    steps: int = 0
    final_url: Optional[str] = None
    files: list[str] = Field(default_factory=list)
    run_id: str = ""
    run_dir: Optional[str] = None
    duration_s: float = 0.0


def _describe_action(action: SparkAction, snapshot: Optional[Snapshot] = None) -> str:
    """Render a compact human-readable description of an action for live UI and history."""
    label = ""
    is_secret = False
    if snapshot is not None and hasattr(action, "id"):
        el = snapshot.get_element(getattr(action, "id"))
        if el is not None:
            label = el.label
            is_secret = is_sensitive_input_field(el.label, el.value)

    if isinstance(action, GotoAction):
        return f"Navigating to {action.url}"
    if isinstance(action, ClickAction):
        return f'Clicking [{action.id}] "{label}"' if label else f"Clicking [{action.id}]"
    if isinstance(action, TypeAction):
        shown = "[REDACTED]" if is_secret else action.text[:30]
        target = f'[{action.id}] "{label}"' if label else f"[{action.id}]"
        return f'Typing "{shown}" into {target}'
    if isinstance(action, SelectAction):
        return f'Selecting "{action.option}" on [{action.id}]'
    if isinstance(action, PressKeyAction):
        return f"Pressing key '{action.key}'"
    if isinstance(action, ScrollAction):
        return f"Scrolling {action.direction}"
    if isinstance(action, WaitAction):
        return f"Waiting {action.seconds:.1f}s"
    if isinstance(action, GoBackAction):
        return "Going back"
    if isinstance(action, NewTabAction):
        return f"Opening new tab ({action.url or 'blank'})"
    if isinstance(action, SwitchTabAction):
        return f"Switching to tab {action.index}"
    if isinstance(action, ExtractAction):
        return f"Extracting {action.what}"
    if isinstance(action, DownloadAction):
        return f"Downloading via [{action.id}]"
    if isinstance(action, UploadFileAction):
        return f"Uploading file to [{action.id}]"
    if isinstance(action, ScreenshotAction):
        return "Taking screenshot"
    if isinstance(action, AskUserAction):
        return f"Asking user: {action.question}"
    if isinstance(action, FinishAction):
        return f"Finishing ({'success' if action.success else 'failed'})"
    return action.action


def _action_icon(action: SparkAction) -> str:
    """Return a colored icon character for live step logging."""
    icons = {
        "goto": f"[{CYAN}]🌐[/]",
        "click": f"[{YELLOW}]🖱[/]",
        "type": f"[{CYAN}]⌨[/]",
        "select": f"[{CYAN}]▾[/]",
        "press_key": f"[{CYAN}]⏎[/]",
        "scroll": f"[{PURPLE}]↕[/]",
        "wait": f"[{ORANGE}]⏳[/]",
        "go_back": f"[{PURPLE}]↩[/]",
        "extract": f"[{GREEN}]📋[/]",
        "download": f"[{GREEN}]⬇[/]",
        "upload_file": f"[{ORANGE}]⬆[/]",
        "ask_user": f"[{YELLOW}]❓[/]",
        "finish": f"[{GREEN}]🏁[/]",
    }
    return icons.get(action.action, f"[{CYAN}]⚡[/]")


def _print_plan(plan: Plan, console: Console) -> None:
    """Display the numbered sub-goal plan in a rounded Rich panel."""
    lines = [f"[bold {CYAN}]{i}.[/] {goal}" for i, goal in enumerate(plan.subgoals, 1)]
    if plan.start_url:
        lines.append(f"\n[dim]Start URL: {plan.start_url}[/dim]")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {YELLOW}]⚡ Execution Plan[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


def _print_final_panel(res: RunResult, console: Console) -> None:
    """Display final run summary panel."""
    status = (
        f"[bold {GREEN}]✔ Success[/]" if res.success else f"[bold {RED}]✘ Incomplete / Failed[/]"
    )
    body = [
        f"[bold]Status:[/bold] {status}",
        f"[bold]Result:[/bold] {res.result_text}",
        f"[bold]Steps:[/bold] {res.steps}   [bold]Duration:[/bold] {res.duration_s:.1f}s",
    ]
    if res.final_url:
        body.append(f"[bold]Final URL:[/bold] [{CYAN}]{res.final_url}[/]")
    if res.files:
        body.append("[bold]Files:[/bold] " + ", ".join(res.files))
    if res.run_id:
        body.append(f"[bold]Run ID:[/bold] {res.run_id}")
    if res.run_dir:
        body.append(f"[dim]Run folder: {res.run_dir}[/dim]")

    console.print(
        Panel(
            "\n".join(body),
            title=f"[bold {YELLOW}]⚡ Spark Run Summary[/]",
            border_style=PURPLE,
            padding=(0, 2),
        )
    )


async def run_task(
    task: str,
    url: Optional[str] = None,
    session: Optional[BrowserSession] = None,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    *,
    headless: Optional[bool] = None,
    max_steps: Optional[int] = None,
    yolo: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    profile: Optional[str] = None,
    out_dir: Optional[str] = None,
    fastpath: bool = True,
) -> RunResult:
    """Run the autonomous browser agent loop until finish, max_steps, or abort."""
    start_time = time.monotonic()
    cfg = config or load_config()
    out_console = ui or create_console()
    active_provider = provider or get_provider(cfg)
    effective_max_steps = max_steps if max_steps is not None else cfg.max_steps
    effective_headless = cfg.headless if headless is None else headless
    active_profile = profile or cfg.profile

    # 1. Retrieve RAG hints before planning/loop
    hints = get_hints_for_task(task, url=url, config=cfg)

    # 2. Generate numbered plan (1 LLM call)
    plan = await create_plan(task, url=url, provider=active_provider, hints=hints)
    _print_plan(plan, out_console)

    if dry_run:
        return RunResult(
            success=True,
            result_text="Dry run: plan generated only (browser not launched).",
            steps=0,
            final_url=plan.start_url or url,
            duration_s=round(time.monotonic() - start_time, 3),
        )

    logger = RunLogger(
        task=task,
        url=url or plan.start_url,
        provider_name=active_provider.name,
        model_name=getattr(active_provider, "model", active_provider.name),
    )
    logger.set_plan(plan)

    guard = AgentGuard()
    recent_actions: list[str] = []
    action_summaries: list[str] = []
    files_collected: list[str] = []
    warning: Optional[str] = None
    next_temp = 0.1

    steps_taken = 0
    final_success = False
    final_text = "Maximum steps reached without finishing."
    final_url: Optional[str] = url or plan.start_url

    owns_session = session is None
    active_session = session or BrowserSession(
        profile=active_profile,
        headless=effective_headless,
        downloads_dir=out_dir or cfg.downloads_dir,
        config=cfg,
    )

    try:
        if owns_session:
            await active_session.start()

        # Navigate to initial URL (explicit, planned, or user-provided)
        start_target = url or plan.start_url
        if start_target:
            final_url = await active_session.goto(start_target)
        else:
            out_console.print(
                f"[{YELLOW}]No start URL specified or suggested by planner.[/]"
            )
            try:
                user_url = await asyncio.to_thread(
                    input, "Enter start URL (or press Enter for blank): "
                )
            except (EOFError, KeyboardInterrupt):
                user_url = ""
            if user_url.strip():
                final_url = await active_session.goto(user_url.strip())

        start_step = 1
        last_two_outcomes: list[tuple[bool, bool]] = []

        # Optional Stage 5.5 Form Fast-Path (Phase 1 LLM map -> Phase 2 code fill -> hand off Submit to loop)
        if fastpath and effective_max_steps >= 1:
            ff_start = time.monotonic()
            initial_snap = await take_snapshot(
                active_session.page, include_screenshot=False
            )
            guard.mark_url_visited(initial_snap.url)
            if should_run_form_fastpath(task, initial_snap):
                executed_any, ff_res, ff_raw, ff_logs = await run_form_fastpath(
                    task=task,
                    snapshot=initial_snap,
                    session=active_session,
                    provider=active_provider,
                    guard=guard,
                    out_console=out_console,
                    verbose=verbose,
                )
                if executed_any:
                    steps_taken = 1
                    start_step = 2
                    recent_actions.extend(ff_logs[-5:])
                    action_summaries.append(ff_res.message)
                    last_two_outcomes.append((ff_res.ok, ff_res.changed))
                    post_ff_snap = await take_snapshot(
                        active_session.page, include_screenshot=True
                    )
                    logger.log_step(
                        1,
                        initial_snap,
                        f"FASTPATH FORM FILL\nTASK: {task}",
                        ff_raw,
                        None,
                        ff_res,
                        time.monotonic() - ff_start,
                        screenshot_jpeg=post_ff_snap.screenshot_jpeg,
                    )
                    submit_btn = post_ff_snap.find_submit_button()
                    if submit_btn is not None and "submit" in (task or "").lower():
                        plan.subgoals = [
                            "Fill form fields",
                            f'Click [{submit_btn.id}] "{submit_btn.label or "Submit"}"',
                            "Call finish with the submission result",
                        ]
                        plan.completed = {0}
                        plan.current_index = 1
                    else:
                        while (
                            len(plan.subgoals) > 1
                            and plan.current_index < len(plan.subgoals) - 1
                        ):
                            cur_sub = plan.current_subgoal()
                            if await verify_subgoal(cur_sub, post_ff_snap, active_provider):
                                plan.mark_done(plan.current_index + 1)
                            else:
                                break

        for step_num in range(start_step, effective_max_steps + 1):
            steps_taken = step_num
            step_start = time.monotonic()

            snapshot = await take_snapshot(active_session.page, include_screenshot=False)
            final_url = snapshot.url
            guard.mark_url_visited(final_url)
            before_sig = page_signature(snapshot)

            no_effect_warning: Optional[str] = None
            if (
                len(last_two_outcomes) >= 2
                and last_two_outcomes[-1] == (True, False)
                and last_two_outcomes[-2] == (True, False)
            ):
                no_effect_warning = (
                    "Those actions had no effect. Choose a DIFFERENT action."
                )

            prompt_text = build_step_prompt(
                task=task,
                plan=plan,
                snapshot=snapshot,
                recent_actions=recent_actions,
                warning=warning,
                hints=hints,
                done_so_far=guard.done_so_far_items(),
                no_effect_warning=no_effect_warning,
            )
            warning = None

            # Parse & validate with up to 3 attempts (counted as 1 step)
            conv: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ]
            parsed_action: Optional[SparkAction] = None
            raw_output = ""
            last_err = ""
            step_temp = next_temp
            next_temp = 0.1

            for attempt in range(1, 4):
                try:
                    raw_output = await asyncio.to_thread(
                        active_provider.chat_json,
                        conv,
                        ACTION_JSON_SCHEMA,
                        step_temp,
                    )
                except Exception as exc:
                    last_err = str(exc)
                    raise SparkBrowserError(f"Model call failed: {last_err}") from exc

                if verbose:
                    out_console.print(f"[dim]raw[{attempt}]: {raw_output}[/dim]")

                try:
                    candidate = parse_action(raw_output)
                    validate_action(candidate, snapshot)
                    parsed_action = candidate
                    break
                except (ActionParseError, ActionValidationError) as err:
                    last_err = str(err)
                    if attempt < 3:
                        conv.append({"role": "assistant", "content": raw_output})
                        conv.append(
                            {
                                "role": "user",
                                "content": f"Invalid action: {last_err}. Return one valid JSON action.",
                            }
                        )

            if parsed_action is None:
                warning = f"Your last action was invalid: {last_err}"
                fail_res = ActionResult(
                    ok=False, message=last_err, new_url=snapshot.url, changed=False
                )
                recent_actions.append(f"{step_num}. invalid -> {last_err[:60]}")
                logger.log_step(
                    step_num,
                    snapshot,
                    prompt_text,
                    raw_output,
                    None,
                    fail_res,
                    time.monotonic() - step_start,
                )
                out_console.print(
                    f"[{CYAN}][{step_num}][/] [{RED}]✘ Invalid action:[/] {last_err}"
                )
                continue

            if verbose and parsed_action.thought:
                out_console.print(f"[dim]thought: {parsed_action.thought}[/dim]")

            # Stage 5.5: ignore model-reported done_subgoal; progress is tracked by code.
            desc = _describe_action(parsed_action, snapshot)
            icon = _action_icon(parsed_action)

            # Safety gate
            if not yolo and cfg.safe_mode:
                needs_confirm, reason = needs_confirmation(parsed_action, snapshot)
                if needs_confirm:
                    approved = await asyncio.to_thread(
                        ask_confirmation, reason, out_console
                    )
                    if not approved:
                        warning = "the user refused this action"
                        refused_res = ActionResult(
                            ok=False,
                            message="User refused action",
                            new_url=snapshot.url,
                            changed=False,
                        )
                        recent_actions.append(f"{step_num}. {desc} -> refused by user")
                        logger.log_step(
                            step_num,
                            snapshot,
                            prompt_text,
                            raw_output,
                            parsed_action,
                            refused_res,
                            time.monotonic() - step_start,
                        )
                        out_console.print(
                            f"[{CYAN}][{step_num}][/] {icon} {desc} [{YELLOW}]✘ refused[/]"
                        )
                        continue

            # AskUserAction
            if isinstance(parsed_action, AskUserAction):
                out_console.print(
                    Panel(
                        f"[bold]{parsed_action.question}[/bold]",
                        title=f"[bold {YELLOW}]⚡ Spark Question[/]",
                        border_style=PURPLE,
                        padding=(0, 2),
                    )
                )
                try:
                    ans = await asyncio.to_thread(input, "Your answer: ")
                except (EOFError, KeyboardInterrupt):
                    ans = ""
                warning = f"User answered '{parsed_action.question}': {ans}"
                ask_res = ActionResult(
                    ok=True, message=f"User answered: {ans}", new_url=snapshot.url
                )
                recent_actions.append(f"{step_num}. ask_user -> '{ans[:40]}'")
                logger.log_step(
                    step_num,
                    snapshot,
                    prompt_text,
                    raw_output,
                    parsed_action,
                    ask_res,
                    time.monotonic() - step_start,
                )
                out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{GREEN}]✔[/]")
                continue

            # FinishAction + silent finish guard
            if isinstance(parsed_action, FinishAction):
                if parsed_action.success and guard.finish_rejections < 2:
                    is_done, why = await verify_finish(
                        task,
                        snapshot,
                        parsed_action.result,
                        active_provider,
                        done_so_far=guard.done_so_far_items(),
                    )
                    if not is_done:
                        guard.finish_rejections += 1
                        warning = f"Goal is not complete yet: {why}. Continue working."
                        reject_res = ActionResult(
                            ok=False,
                            message=f"Finish rejected: {why}",
                            new_url=snapshot.url,
                            changed=False,
                        )
                        recent_actions.append(
                            f"{step_num}. finish rejected -> {why[:50]}"
                        )
                        logger.log_step(
                            step_num,
                            snapshot,
                            prompt_text,
                            raw_output,
                            parsed_action,
                            reject_res,
                            time.monotonic() - step_start,
                        )
                        out_console.print(
                            f"[{CYAN}][{step_num}][/] {icon} Finish deferred: {why}"
                        )
                        continue

                final_success = parsed_action.success
                final_text = parsed_action.result
                final_url = snapshot.url
                fin_snap = await take_snapshot(
                    active_session.page, include_screenshot=True
                )
                fin_res = ActionResult(
                    ok=parsed_action.success,
                    message=parsed_action.result,
                    new_url=final_url,
                    changed=False,
                )
                logger.log_step(
                    step_num,
                    snapshot,
                    prompt_text,
                    raw_output,
                    parsed_action,
                    fin_res,
                    time.monotonic() - step_start,
                    screenshot_jpeg=fin_snap.screenshot_jpeg,
                )
                out_console.print(
                    f"[{CYAN}][{step_num}][/] {icon} {desc} "
                    + (f"[{GREEN}]✔[/]" if final_success else f"[{RED}]✘[/]")
                )
                break

            # Code-side no-op check (skip executing redundant type/select/checkbox/goto)
            noop_res = detect_noop(
                parsed_action,
                snapshot,
                task=task,
                completed_ids=set(guard.completed_fields.keys()),
            )
            if noop_res is not None:
                res = noop_res
                if isinstance(parsed_action, TypeAction):
                    el = snapshot.get_element(parsed_action.id)
                    lbl = el.label if el else ""
                    shown = (
                        "✓filled"
                        if (el and is_sensitive_input_field(el.label, el.value))
                        else f'"{parsed_action.text}"'
                    )
                    guard.mark_field_done(parsed_action.id, lbl, shown)
                elif isinstance(parsed_action, SelectAction):
                    el = snapshot.get_element(parsed_action.id)
                    guard.mark_field_done(
                        parsed_action.id,
                        el.label if el else "",
                        f'"{parsed_action.option}"',
                    )
                elif isinstance(parsed_action, ClickAction):
                    el = snapshot.get_element(parsed_action.id)
                    if el and el.role in ("checkbox", "radio"):
                        guard.mark_field_done(parsed_action.id, el.label, "checked")

                out_console.print(
                    f"[{CYAN}][{step_num}][/] {icon} {desc} [{YELLOW}]↷ no-op[/]"
                )
                warning = res.message
                final_url = snapshot.url
            else:
                # Execute standard browser action
                res = await execute(parsed_action, active_session, snapshot)
                final_url = res.new_url or active_session.page.url

                if res.ok and isinstance(parsed_action, (DownloadAction, UploadFileAction)):
                    if isinstance(res.data, str) and res.data not in files_collected:
                        files_collected.append(res.data)

                if res.ok and isinstance(parsed_action, TypeAction):
                    el = snapshot.get_element(parsed_action.id)
                    shown = (
                        "✓filled"
                        if (el and is_sensitive_input_field(el.label, el.value))
                        else f'"{parsed_action.text}"'
                    )
                    guard.mark_field_done(
                        parsed_action.id, el.label if el else "", shown
                    )
                elif res.ok and isinstance(parsed_action, SelectAction):
                    el = snapshot.get_element(parsed_action.id)
                    guard.mark_field_done(
                        parsed_action.id,
                        el.label if el else "",
                        f'"{parsed_action.option}"',
                    )
                elif res.ok and isinstance(parsed_action, ClickAction):
                    el = snapshot.get_element(parsed_action.id)
                    if el and el.role in ("checkbox", "radio"):
                        guard.mark_field_done(parsed_action.id, el.label, "checked")
                    elif res.changed:
                        lbl = el.label if el else f"[{parsed_action.id}]"
                        guard.mark_action_done(f'Clicked "{lbl}"')

                badge = f"[{GREEN}]✔[/]" if res.ok else f"[{RED}]✘[/]"
                out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} {badge}")
                if not res.ok:
                    warning = f"Your last action failed: {res.message}"

            last_two_outcomes.append((res.ok, res.changed))
            if len(last_two_outcomes) > 2:
                last_two_outcomes = last_two_outcomes[-2:]

            if res.ok and isinstance(parsed_action, ExtractAction):
                outcome = f"ok -> {res.message[:180]}"
            elif noop_res is not None:
                outcome = f"no-op -> {res.message[:120]}"
            else:
                outcome = (
                    "ok, page changed"
                    if (res.ok and res.changed)
                    else ("ok" if res.ok else f"failed: {res.message[:50]}")
                )
            recent_actions.append(f"{step_num}. {desc} -> {outcome}")
            if res.ok:
                action_summaries.append(desc)

            # Post-action snapshot (includes JPEG for step log)
            after_snap = await take_snapshot(
                active_session.page, include_screenshot=True
            )

            # Loop-owned sub-goal verification (max 60 tokens, temp 0)
            if (
                len(plan.subgoals) > 1
                and plan.current_index < len(plan.subgoals) - 1
                and (
                    (step_num % 2 == 0)
                    or noop_res is not None
                    or (
                        res.ok
                        and res.changed
                        and isinstance(
                            parsed_action, (TypeAction, SelectAction, ClickAction)
                        )
                    )
                )
            ):
                if await verify_subgoal(
                    plan.current_subgoal(),
                    after_snap,
                    active_provider,
                    done_so_far=guard.done_so_far_items(),
                ):
                    plan.mark_done(plan.current_index + 1)

            # Error page auto-recovery
            if is_error_page(after_snap.url, after_snap.title, after_snap.visible_text):
                try:
                    await active_session.page.go_back(
                        wait_until="domcontentloaded", timeout=10000
                    )
                    after_snap = await take_snapshot(
                        active_session.page, include_screenshot=True
                    )
                    warning = (
                        "Navigation hit an error page and Spark went back. Try a different approach."
                    )
                except Exception:
                    pass

            # Repeat & stuck detection
            after_sig = page_signature(after_snap)
            repeat_hint, raise_temp = guard.evaluate_step(
                parsed_action, before_sig, after_sig
            )
            if guard.needs_stuck_escalation():
                sub = plan.current_subgoal() or task
                out_console.print(
                    Panel(
                        f"I'm stuck on: [bold]{sub}[/bold]. What should I do?",
                        title=f"[bold {YELLOW}]⚡ Stuck Escalation[/]",
                        border_style=PURPLE,
                        padding=(0, 2),
                    )
                )
                try:
                    guidance = await asyncio.to_thread(input, "Guidance: ")
                except (EOFError, KeyboardInterrupt):
                    guidance = ""
                guard.reset_stuck()
                warning = f"User guidance while stuck: {guidance}"
            elif repeat_hint and noop_res is None:
                warning = repeat_hint
                if raise_temp:
                    next_temp = 0.35
            elif repeat_hint and noop_res is not None and raise_temp:
                next_temp = 0.35

            logger.log_step(
                step_num,
                snapshot,
                prompt_text,
                raw_output,
                parsed_action,
                res,
                time.monotonic() - step_start,
                screenshot_jpeg=after_snap.screenshot_jpeg,
            )

            # Blocker detection (login / captcha / 2fa / consent)
            blocker = await detect_blocker(active_session.page)
            if blocker is not None:
                await wait_for_human(active_session, blocker, console=out_console)

    except (KeyboardInterrupt, asyncio.CancelledError):
        final_success = False
        final_text = "Aborted by user (Ctrl+C)."
        out_console.print(f"\n[{YELLOW}]Aborted by user (Ctrl+C). Saving partial run log...[/]")
    except Exception as exc:
        final_success = False
        final_text = f"Agent error: {exc}"
        out_console.print(f"[{RED}]✘ Error:[/] {exc}")
    finally:
        if owns_session:
            await active_session.close()

    total_duration = round(time.monotonic() - start_time, 3)
    logger.save_result(
        success=final_success,
        result_text=final_text,
        steps=steps_taken,
        final_url=final_url,
        files=files_collected,
        duration_s=total_duration,
    )

    if final_success:
        record_successful_run_memory(
            task=task,
            final_url=final_url,
            action_summaries=action_summaries,
            result_text=final_text,
            config=cfg,
        )

    result_obj = RunResult(
        success=final_success,
        result_text=final_text,
        steps=steps_taken,
        final_url=final_url,
        files=files_collected,
        run_id=logger.run_id,
        run_dir=str(logger.run_dir),
        duration_s=total_duration,
    )
    _print_final_panel(result_obj, out_console)
    return result_obj
