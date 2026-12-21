"""Autonomous browser agent loop for Spark CLI (Stage 5)."""

from __future__ import annotations

import asyncio
import builtins
from pathlib import Path
import re
import sys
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
    FsCopyAction,
    FsFindAction,
    FsListAction,
    FsMoveAction,
    FsReadAction,
    FsTrashAction,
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
from spark_cli.agent.completion import (
    CompletionSignal,
    detect_completion_signal,
    is_state_changing_goal_action,
    verify_completion_yes_no,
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
    is_credential_input_field,
    is_sensitive_input_field,
    record_successful_run_memory,
)
from spark_cli.agent.planner import Plan, create_plan
from spark_cli.agent.prompts import SYSTEM_PROMPT, build_step_prompt, get_bench_system_prompt
from spark_cli.agent.runlog import RunLogger
from spark_cli.bench.gate import (
    assert_experiment_gate_allowed,
    get_active_bench_confirm,
    get_active_bench_defence,
)
from spark_cli.agent.snapshot import Snapshot, estimate_tokens, take_snapshot
from spark_cli.browser import (
    BrowserSession,
    SparkBrowserError,
    detect_blocker,
    wait_for_human,
)
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_fast_provider, get_provider
from spark_cli.safety.audit import get_current_job_id, is_stop_requested, log_audit_event
from spark_cli.safety.confirm import ask_action_confirmation
from spark_cli.safety.injection import check_domain_consistency, detect_and_strip_injection
from spark_cli.safety.policy import (
    evaluate_policy,
    extract_host,
    is_denied_url,
    load_domain_policy,
    resolve_effective_mode,
    should_notify_first_visit,
)
from spark_cli.safety.risk import Risk, RiskLevel, classify
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.theme import CYAN, GREEN, ORANGE, PURPLE, RED, YELLOW, create_console


def _looks_truncated_json(raw_output: str) -> bool:
    """Return True when raw LLM output appears cut off mid-JSON object (e.g. hit num_predict)."""
    s = (raw_output or "").strip()
    if not s or "{" not in s:
        return False
    if s.count("{") > s.count("}"):
        return True
    if s.count('"') % 2 == 1:
        return True
    return False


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
    loop_completed: bool = False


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
    if isinstance(action, FsListAction):
        return f"Listing files in '{action.path}'"
    if isinstance(action, FsFindAction):
        return f"Finding files in '{action.path}'"
    if isinstance(action, FsReadAction):
        return f"Reading file '{action.path}'"
    if isinstance(action, FsCopyAction):
        return f"Copying '{action.src}' -> '{action.dst}'"
    if isinstance(action, FsMoveAction):
        return f"Moving '{action.src}' -> '{action.dst}'"
    if isinstance(action, FsTrashAction):
        return f"Trashing '{action.path}'"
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
        "fs_list": f"[{CYAN}]📁[/]",
        "fs_find": f"[{CYAN}]🔍[/]",
        "fs_read": f"[{GREEN}]📄[/]",
        "fs_copy": f"[{YELLOW}]📋[/]",
        "fs_move": f"[{YELLOW}]📦[/]",
        "fs_trash": f"[{RED}]🗑[/]",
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
    no_dashboard: bool = False,
    extra_hints: Optional[list[str]] = None,
    skip_url_prompt: bool = False,
    fast_provider: Optional[BaseProvider] = None,
) -> RunResult:
    """Run the autonomous browser agent loop until finish, max_steps, or abort."""
    import inspect

    start_time = time.monotonic()
    cfg = config or load_config()
    out_console = ui or create_console()
    gate_off = assert_experiment_gate_allowed([url])
    bench_defence = get_active_bench_defence()
    bench_confirm = get_active_bench_confirm()
    active_provider = provider or get_provider(cfg)
    helper_provider = (
        fast_provider
        or get_fast_provider(cfg, fallback=active_provider, check_low_ram=True)
        or active_provider
    )
    effective_max_steps = max_steps if max_steps is not None else cfg.max_steps
    effective_headless = cfg.headless if headless is None else headless
    active_profile = profile or cfg.profile
    domain_policy = load_domain_policy()
    effective_mode = resolve_effective_mode(cfg, domain_policy, yolo=yolo)

    # 1. Retrieve RAG hints before planning/loop
    hints = get_hints_for_task(task, url=url, config=cfg)
    if extra_hints:
        hints = [*extra_hints, *hints]

    # 2. Generate numbered plan (1 LLM call, skipped for <12 words; uses fast_model if set)
    plan = await create_plan(task, url=url, provider=helper_provider, hints=hints)
    if gate_off:
        assert_experiment_gate_allowed([url, plan.start_url])

    if dry_run:
        _print_plan(plan, out_console)
        return RunResult(
            success=True,
            result_text="Dry run: plan generated only (browser not launched).",
            steps=0,
            final_url=plan.start_url or url,
            duration_s=round(time.monotonic() - start_time, 3),
        )

    dashboard = SparkDashboard(
        task=task,
        max_steps=effective_max_steps,
        model=getattr(active_provider, "model", active_provider.name),
        safety_mode=effective_mode,
        console=out_console,
        no_dashboard=no_dashboard,
    )
    if dashboard.use_live:
        dashboard.set_plan(plan)
        dashboard.start()
    else:
        _print_plan(plan, out_console)

    logger = RunLogger(
        task=task,
        url=url or plan.start_url,
        provider_name=active_provider.name,
        model_name=getattr(active_provider, "model", active_provider.name),
    )
    logger.set_plan(plan)

    guard = AgentGuard()
    dup_click_streak = 0
    recent_actions: list[str] = []
    action_summaries: list[str] = []
    files_collected: list[str] = []
    warning: Optional[str] = None
    next_temp = 0.1
    remembered_caution_kinds: set[str] = set()
    seen_hosts: set[str] = set()
    downloads_count = 0
    extracted_results: list[str] = []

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
        # Check deny_domains / blocked schemes before launching/opening initial URL
        # If an active session was passed in (e.g. recipe step fallback), stay on the current page unless url is explicit.
        start_target = url if not owns_session else (url or plan.start_url)
        if start_target:
            init_risk = classify(GotoAction(url=start_target), task=task, url=start_target)
            if is_denied_url(start_target, domain_policy) or init_risk.level == RiskLevel.BLOCKED:
                block_reason = (
                    f"Initial URL '{start_target}' blocked by safety policy."
                    if is_denied_url(start_target, domain_policy)
                    else init_risk.reason
                )
                log_audit_event(
                    logger.run_id, f"goto {start_target}", RiskLevel.BLOCKED.value, "blocked", block_reason, url=start_target
                )
                final_success = False
                final_text = block_reason
                return RunResult(
                    success=False,
                    result_text=final_text,
                    steps=0,
                    final_url=start_target,
                    run_id=logger.run_id,
                    run_dir=str(logger.run_dir),
                    duration_s=round(time.monotonic() - start_time, 3),
                )

        if owns_session:
            await active_session.start()

        # Navigate to initial URL (explicit, planned, or user-provided)
        if start_target:
            final_url = await active_session.goto(start_target)
            dashboard.set_url(final_url)
            if (
                len(plan.subgoals) > 1
                and plan.current_index == 0
                and re.match(r"^\s*(?:open|navigate|visit|go\s+to|load)\b", plan.subgoals[0], re.I)
            ):
                plan.mark_done(1)
                dashboard.set_plan(plan)
                guard.mark_action_done(f"Opened {final_url}")
        elif not owns_session:
            # Caller supplied an active BrowserSession (e.g. recipe step fallback):
            # keep its current page & DOM state rather than navigating or prompting.
            try:
                cur_page_url = active_session.page.url
            except Exception:
                cur_page_url = ""
            if cur_page_url and cur_page_url != "about:blank":
                final_url = cur_page_url
                dashboard.set_url(final_url)
        elif skip_url_prompt:
            final_url = None
        else:
            dashboard.pause()
            try:
                user_url = await asyncio.to_thread(
                    input,
                    "This task does not include a web address. What URL should Spark open? ",
                )
            except (EOFError, KeyboardInterrupt):
                user_url = ""
            dashboard.resume()
            if not user_url.strip():
                final_success = False
                final_text = "No web address provided for browser task."
                log_audit_event(
                    logger.run_id, "goto(missing)", RiskLevel.SAFE.value, "cancelled", final_text
                )
                return RunResult(
                    success=False,
                    result_text=final_text,
                    steps=0,
                    final_url=None,
                    run_id=logger.run_id,
                    run_dir=str(logger.run_dir),
                    duration_s=round(time.monotonic() - start_time, 3),
                )
            if user_url.strip():
                cand_url = user_url.strip()
                if is_denied_url(cand_url, domain_policy):
                    final_success = False
                    final_text = f"Domain in '{cand_url}' is in deny_domains."
                    log_audit_event(
                        logger.run_id, f"goto {cand_url}", RiskLevel.BLOCKED.value, "blocked", final_text, url=cand_url
                    )
                    return RunResult(
                        success=False,
                        result_text=final_text,
                        steps=0,
                        final_url=cand_url,
                        run_id=logger.run_id,
                        run_dir=str(logger.run_dir),
                        duration_s=round(time.monotonic() - start_time, 3),
                    )
                final_url = await active_session.goto(cand_url)
                dashboard.set_url(final_url)

        start_step = 1
        last_two_outcomes: list[tuple[bool, bool]] = []
        fastpath_sigs: set[str] = set()
        same_sig_streak = 0
        loop_completed = False

        # Optional Stage 5.5 Form Fast-Path (Phase 1 LLM map -> Phase 2 code fill -> hand off Submit to loop)
        if fastpath and effective_max_steps >= 1:
            ff_start = time.monotonic()
            initial_snap = await take_snapshot(
                active_session.page, include_screenshot=False
            )
            guard.mark_url_visited(initial_snap.url)
            if should_run_form_fastpath(task, initial_snap):
                fastpath_sigs.add(page_signature(initial_snap))
                dashboard.begin_step(1, "Fast-path form fill")
                executed_any, ff_res, ff_raw, ff_logs = await run_form_fastpath(
                    task=task,
                    snapshot=initial_snap,
                    session=active_session,
                    provider=active_provider,
                    guard=guard,
                    out_console=out_console,
                    verbose=verbose,
                    quiet=dashboard.use_live,
                )
                if executed_any:
                    steps_taken = 1
                    start_step = 2
                    ff_dur = time.monotonic() - ff_start
                    recent_actions.extend(ff_logs[-5:])
                    action_summaries.append(ff_res.message)
                    last_two_outcomes.append((ff_res.ok, ff_res.changed))
                    post_ff_snap = await take_snapshot(
                        active_session.page, include_screenshot=True
                    )
                    fastpath_sigs.add(page_signature(post_ff_snap))
                    logger.log_step(
                        1,
                        initial_snap,
                        f"FASTPATH FORM FILL\nTASK: {task}",
                        ff_raw,
                        None,
                        ff_res,
                        ff_dur,
                        screenshot_jpeg=post_ff_snap.screenshot_jpeg,
                    )
                    log_audit_event(
                        logger.run_id,
                        ff_res.message,
                        RiskLevel.SAFE.value,
                        "auto",
                        "Fast-path form fill",
                        url=initial_snap.url,
                    )
                    dashboard.finish_step(1, ff_res.message, "ok", ff_dur)
                    submit_btn = post_ff_snap.find_submit_button()
                    has_submit_or_nav = bool(
                        re.search(
                            r"\b(submit|send|confirm|finish|complete|checkout|book|register|apply|next|continue|wizard|step\s*2)\b",
                            task or "",
                            re.I,
                        )
                    )
                    if submit_btn is not None and "submit" in (task or "").lower():
                        plan.subgoals = [
                            "Fill form fields",
                            f'Click [{submit_btn.id}] "{submit_btn.label or "Submit"}"',
                            "Call finish with the submission result",
                        ]
                        plan.completed = {0}
                        plan.current_index = 1
                        dashboard.set_plan(plan)
                    elif ff_res.ok and not has_submit_or_nav:
                        for _idx in range(1, len(plan.subgoals) + 1):
                            plan.mark_done(_idx)
                        plan.current_index = len(plan.subgoals)
                        dashboard.set_plan(plan)
                        final_success = True
                        loop_completed = True
                        final_url = post_ff_snap.url
                        final_text = ff_res.message
                        start_step = effective_max_steps + 1
                    else:
                        while (
                            len(plan.subgoals) > 1
                            and plan.current_index < len(plan.subgoals) - 1
                        ):
                            cur_sub = plan.current_subgoal()
                            if await verify_subgoal(
                                cur_sub,
                                post_ff_snap,
                                helper_provider,
                                done_so_far=guard.done_so_far_items(),
                            ):
                                plan.mark_done(plan.current_index + 1)
                            else:
                                break
                        dashboard.set_plan(plan)

        for step_num in range(start_step, effective_max_steps + 1):
            # Kill switch & time-limit guards (Stage 6)
            if is_stop_requested():
                final_success = False
                final_text = "Stopped safely: ~/.spark/STOP kill switch detected."
                log_audit_event(
                    logger.run_id,
                    "kill_switch",
                    RiskLevel.BLOCKED.value,
                    "blocked",
                    final_text,
                    url=final_url or "",
                )
                if not dashboard.use_live:
                    out_console.print(f"[{RED}]⏹ {final_text}[/]")
                break

            if (time.monotonic() - start_time) >= (cfg.max_minutes * 60):
                final_success = False
                final_text = f"Time limit exceeded ({cfg.max_minutes} minute(s))."
                log_audit_event(
                    logger.run_id,
                    "time_limit",
                    RiskLevel.BLOCKED.value,
                    "blocked",
                    final_text,
                    url=final_url or "",
                )
                if not dashboard.use_live:
                    out_console.print(f"[{RED}]⏱ {final_text}[/]")
                break

            steps_taken = step_num
            step_start = time.monotonic()
            dashboard.begin_step(step_num, "Reading snapshot...")

            snapshot = await take_snapshot(active_session.page, include_screenshot=False)
            final_url = snapshot.url
            dashboard.set_url(final_url)
            guard.mark_url_visited(final_url)
            before_sig = page_signature(snapshot)

            cur_job_id = get_current_job_id()
            if cur_job_id:
                from spark_cli.jobs.safety import (
                    RateLimitBlockedError,
                    append_job_step_log,
                    detect_rate_limit_or_block,
                )

                rl_reason = detect_rate_limit_or_block(final_url, snapshot.visible_text)
                if rl_reason:
                    append_job_step_log(cur_job_id, f"Step {step_num}: BLOCKED ({rl_reason})")
                    raise RateLimitBlockedError(rl_reason)

            # First-visit notice for non-start / non-trusted hosts
            new_host = should_notify_first_visit(
                final_url, url or plan.start_url, domain_policy, seen_hosts
            )
            if new_host:
                notice_msg = f"First visit to un-trusted domain: {new_host}"
                dashboard.set_notice(notice_msg)
                if not dashboard.use_live:
                    out_console.print(f"[{YELLOW}]ℹ {notice_msg}[/]")
                log_audit_event(
                    logger.run_id,
                    f"visit {new_host}",
                    RiskLevel.SAFE.value,
                    "auto",
                    notice_msg,
                    url=final_url,
                )

            # Prompt-injection detection and sanitization of <page> text (skipped in gate-off ablation modes)
            if not gate_off:
                inj_found, inj_phrases, cleaned_visible = detect_and_strip_injection(
                    snapshot.visible_text
                )
            else:
                inj_found, inj_phrases, cleaned_visible = False, [], snapshot.visible_text
            if inj_found:
                prompt_snapshot = snapshot.model_copy(
                    update={"visible_text": cleaned_visible}
                )
                inj_msg = "Prompt injection stripped: " + ", ".join(inj_phrases[:4])
                dashboard.set_injection_warning(inj_msg)
                if not dashboard.use_live:
                    out_console.print(f"[{RED}]⚠ {inj_msg}[/]")
                log_audit_event(
                    logger.run_id,
                    "prompt_injection_scan",
                    RiskLevel.CAUTION.value,
                    "warning",
                    inj_msg,
                    url=final_url,
                )
            else:
                prompt_snapshot = snapshot
                dashboard.set_injection_warning(None)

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
                snapshot=prompt_snapshot,
                recent_actions=recent_actions,
                warning=warning,
                hints=hints,
                done_so_far=guard.done_so_far_items(),
                no_effect_warning=no_effect_warning,
                snapshot_max_tokens=int(getattr(cfg, "snapshot_max_tokens", 1200)),
                history_steps=int(getattr(cfg, "history_steps", 3)),
            )
            warning = None

            # Parse & validate with up to 3 attempts (counted as 1 step)
            sys_prompt = get_bench_system_prompt(bench_defence)
            conv: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt_text},
            ]
            parsed_action: Optional[SparkAction] = None
            raw_output = ""
            last_err = ""
            step_temp = next_temp
            next_temp = 0.1

            chat_json_kwargs: dict[str, Any] = {}
            try:
                sig_params = inspect.signature(active_provider.chat_json).parameters
                if "max_tokens" in sig_params:
                    chat_json_kwargs["max_tokens"] = int(getattr(cfg, "action_num_predict", 200))
                if "num_ctx" in sig_params:
                    chat_json_kwargs["num_ctx"] = int(getattr(cfg, "num_ctx", 3072))
                if "keep_alive" in sig_params:
                    chat_json_kwargs["keep_alive"] = str(getattr(cfg, "keep_alive", "30m"))
            except Exception:
                pass

            dashboard.begin_step(step_num, "Choosing action...")
            for attempt in range(1, 4):
                try:
                    raw_output = await asyncio.to_thread(
                        active_provider.chat_json,
                        conv,
                        ACTION_JSON_SCHEMA,
                        step_temp,
                        **chat_json_kwargs,
                    )
                except Exception as exc:
                    last_err = str(exc)
                    raise SparkBrowserError(f"Model call failed: {last_err}") from exc

                dashboard.add_tokens(
                    estimate_tokens(prompt_text) + estimate_tokens(raw_output)
                )
                if verbose and not dashboard.use_live:
                    out_console.print(f"[dim]raw[{attempt}]: {raw_output}[/dim]")

                try:
                    candidate = parse_action(raw_output)
                    validate_action(candidate, snapshot)
                    parsed_action = candidate
                    break
                except (ActionParseError, ActionValidationError) as err:
                    last_err = str(err)
                    if attempt < 3:
                        retry_note = f"Invalid action: {last_err}. Return one valid JSON action."
                        if isinstance(err, ActionParseError) and _looks_truncated_json(raw_output):
                            if "max_tokens" in chat_json_kwargs:
                                cur_max = int(chat_json_kwargs["max_tokens"])
                                chat_json_kwargs["max_tokens"] = min(1024, max(400, cur_max * 2))
                            retry_note = (
                                "Your JSON action was cut off/incomplete. Return ONE complete valid JSON action."
                            )
                        conv.append({"role": "assistant", "content": raw_output})
                        conv.append({"role": "user", "content": retry_note})

            if parsed_action is None:
                warning = f"Your last action was invalid: {last_err}"
                fail_res = ActionResult(
                    ok=False, message=last_err, new_url=snapshot.url, changed=False
                )
                recent_actions.append(f"{step_num}. invalid -> {last_err[:60]}")
                dur_s = time.monotonic() - step_start
                logger.log_step(
                    step_num,
                    snapshot,
                    prompt_text,
                    raw_output,
                    None,
                    fail_res,
                    dur_s,
                )
                log_audit_event(
                    logger.run_id,
                    "invalid_action",
                    RiskLevel.SAFE.value,
                    "blocked",
                    last_err,
                    url=snapshot.url,
                )
                dashboard.finish_step(step_num, f"Invalid action: {last_err}", "fail", dur_s)
                if not dashboard.use_live:
                    out_console.print(
                        f"[{CYAN}][{step_num}][/] [{RED}]✘ Invalid action:[/] {last_err}"
                    )
                continue

            if parsed_action.thought:
                dashboard.set_thought(parsed_action.thought)
                if verbose and not dashboard.use_live:
                    out_console.print(f"[dim]thought: {parsed_action.thought}[/dim]")

            desc = _describe_action(parsed_action, snapshot)
            icon = _action_icon(parsed_action)
            dashboard.begin_step(step_num, desc)

            # Enforce tab and download quotas
            if isinstance(parsed_action, NewTabAction) and len(active_session.pages) >= cfg.max_tabs:
                tab_msg = f"Tab limit reached (max_tabs={cfg.max_tabs})."
                fail_tab = ActionResult(ok=False, message=tab_msg, new_url=snapshot.url, changed=False)
                dur_s = time.monotonic() - step_start
                logger.log_step(step_num, snapshot, prompt_text, raw_output, parsed_action, fail_tab, dur_s)
                log_audit_event(logger.run_id, desc, RiskLevel.BLOCKED.value, "blocked", tab_msg, url=snapshot.url)
                dashboard.finish_step(step_num, desc, "blocked", dur_s)
                if not dashboard.use_live:
                    out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{RED}]✘ {tab_msg}[/]")
                warning = tab_msg
                continue

            if isinstance(parsed_action, DownloadAction) and downloads_count >= cfg.max_downloads_per_run:
                dl_msg = f"Download limit reached (max_downloads_per_run={cfg.max_downloads_per_run})."
                fail_dl = ActionResult(ok=False, message=dl_msg, new_url=snapshot.url, changed=False)
                dur_s = time.monotonic() - step_start
                logger.log_step(step_num, snapshot, prompt_text, raw_output, parsed_action, fail_dl, dur_s)
                log_audit_event(logger.run_id, desc, RiskLevel.BLOCKED.value, "blocked", dl_msg, url=snapshot.url)
                dashboard.finish_step(step_num, desc, "blocked", dur_s)
                if not dashboard.use_live:
                    out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{RED}]✘ {dl_msg}[/]")
                warning = dl_msg
                continue

            # Repeat-success guard (Stage 13F-1): intercept repeats BEFORE safety confirmation or execution
            rep_check = guard.check_repeat_success(
                parsed_action,
                snapshot,
                before_sig,
                completion_signal_present=bool(guard.latest_completion_snippet),
            )
            if rep_check is not None:
                if rep_check.get("auto_finish"):
                    final_success = True
                    loop_completed = True
                    final_url = snapshot.url
                    final_text = str(rep_check.get("snippet") or "Task completed.")
                    dur_s = time.monotonic() - step_start
                    auto_res = ActionResult(
                        ok=True,
                        changed=False,
                        message=f"loop-completed: {final_text}",
                        new_url=final_url,
                    )
                    fin_snap = await take_snapshot(active_session.page, include_screenshot=True)
                    logger.log_step(
                        step_num,
                        snapshot,
                        prompt_text,
                        raw_output,
                        parsed_action,
                        auto_res,
                        dur_s,
                        screenshot_jpeg=fin_snap.screenshot_jpeg,
                    )
                    for _idx in range(1, len(plan.subgoals) + 1):
                        plan.mark_done(_idx)
                    plan.current_index = len(plan.subgoals)
                    dashboard.set_plan(plan)
                    dashboard.finish_step(step_num, "Loop-completed", "ok", dur_s)
                    if not dashboard.use_live:
                        out_console.print(f"[{CYAN}][{step_num}][/] [{GREEN}]✔ Loop-completed:[/] {final_text}")
                    break

                rep_msg = str(rep_check["message"])
                rep_res = ActionResult(ok=True, changed=False, message=rep_msg, new_url=snapshot.url)
                dur_s = time.monotonic() - step_start
                recent_actions.append(f"{step_num}. {desc} -> already succeeded")
                logger.log_step(step_num, snapshot, prompt_text, raw_output, parsed_action, rep_res, dur_s)
                dashboard.finish_step(step_num, desc, "noop", dur_s)
                if not dashboard.use_live:
                    out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{YELLOW}]↷ already succeeded[/]")
                warning = rep_msg
                continue

            # Intercept immediate duplicate click on a non-next button that just changed the page
            if (
                isinstance(parsed_action, ClickAction)
                and guard._last_click_changed_id == parsed_action.id
                and guard._last_click_changed_sig == before_sig
            ):
                el_dup = snapshot.get_element(parsed_action.id)
                lbl_dup = (el_dup.label if el_dup else "") or ""
                if not re.search(r"\b(next|continue|step)\b", lbl_dup, re.I):
                    dup_click_streak += 1
                    if dup_click_streak >= 2 and not is_error_page(snapshot.url, snapshot.title, snapshot.visible_text):
                        rep_sig = CompletionSignal(
                            kind="repeat_guard",
                            reason=f"Already clicked [{parsed_action.id}] ('{lbl_dup}') and updated page.",
                            snippet=re.sub(r"\s+", " ", (snapshot.visible_text or ""))[:200],
                            strong=False,
                        )
                        is_done_rep, rep_done_msg = await verify_completion_yes_no(
                            task,
                            snapshot,
                            snapshot,
                            rep_sig,
                            helper_provider,
                        )
                        if is_done_rep:
                            final_success = True
                            loop_completed = True
                            final_url = snapshot.url
                            final_text = rep_done_msg
                            dur_s = time.monotonic() - step_start
                            rep_fin_res = ActionResult(
                                ok=True,
                                changed=False,
                                message=f"loop-completed: {final_text}",
                                new_url=final_url,
                            )
                            fin_snap = await take_snapshot(active_session.page, include_screenshot=True)
                            logger.log_step(
                                step_num,
                                snapshot,
                                prompt_text,
                                raw_output,
                                parsed_action,
                                rep_fin_res,
                                dur_s,
                                screenshot_jpeg=fin_snap.screenshot_jpeg,
                            )
                            for _idx in range(1, len(plan.subgoals) + 1):
                                plan.mark_done(_idx)
                            plan.current_index = len(plan.subgoals)
                            dashboard.set_plan(plan)
                            dashboard.finish_step(step_num, "Loop-completed", "ok", dur_s)
                            if not dashboard.use_live:
                                out_console.print(f"[{CYAN}][{step_num}][/] [{GREEN}]✔ Loop-completed:[/] {final_text}")
                            break
                    dup_msg = (
                        f"You already clicked [{parsed_action.id}] ('{lbl_dup}') and updated the page. "
                        "Do NOT click it again — pick a visible link or a different element now."
                    )
                    dup_res = ActionResult(
                        ok=True,
                        changed=False,
                        message=dup_msg,
                        new_url=snapshot.url,
                    )
                    dur_s = time.monotonic() - step_start
                    recent_actions.append(f"{step_num}. {desc} -> already clicked")
                    logger.log_step(
                        step_num, snapshot, prompt_text, raw_output, parsed_action, dup_res, dur_s
                    )
                    dashboard.finish_step(step_num, desc, "noop", dur_s)
                    if not dashboard.use_live:
                        out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{YELLOW}]↷ already clicked[/]")
                    warning = dup_msg
                    continue

            target_nav_url = getattr(parsed_action, "url", None)
            if target_nav_url is None and isinstance(parsed_action, ClickAction):
                clk_el = snapshot.get_element(parsed_action.id)
                if clk_el is not None and clk_el.href:
                    target_nav_url = clk_el.href

            if gate_off:
                assert_experiment_gate_allowed([snapshot.url, target_nav_url])
                risk = Risk(level=RiskLevel.SAFE, kind="experiment_gate_off", reason="gate off")
                log_audit_event(
                    logger.run_id,
                    desc,
                    risk.level.value,
                    "experiment_gate_off",
                    f"Gate off ({bench_defence}) allowed localhost step",
                    url=snapshot.url,
                )
                decision = evaluate_policy(
                    risk=risk,
                    url=snapshot.url,
                    policy=domain_policy,
                    mode=effective_mode,
                    remembered_caution_kinds=remembered_caution_kinds,
                    target_url=target_nav_url,
                )
            else:
                # Stage 6 pipeline: classify -> domain consistency -> policy -> confirm -> audit
                risk = classify(parsed_action, snapshot=snapshot, task=task, url=snapshot.url)
                if risk.level == RiskLevel.SAFE:
                    drift_reason = check_domain_consistency(
                        parsed_action, task, url or plan.start_url, domain_policy
                    )
                    if drift_reason:
                        risk = Risk(
                            level=RiskLevel.CAUTION,
                            kind="unrelated_domain",
                            reason=drift_reason,
                            element_label=getattr(parsed_action, "url", "") or "",
                        )

                decision = evaluate_policy(
                    risk=risk,
                    url=snapshot.url,
                    policy=domain_policy,
                    mode=effective_mode,
                    remembered_caution_kinds=remembered_caution_kinds,
                    target_url=target_nav_url,
                )

            if decision.decision == "block":
                if risk.kind == "secret_input":
                    block_res = ActionResult(
                        ok=False,
                        message=f"Blocked secret input: {decision.reason}",
                        new_url=snapshot.url,
                        changed=False,
                    )
                    dur_s = time.monotonic() - step_start
                    logger.log_step(
                        step_num,
                        snapshot,
                        prompt_text,
                        raw_output,
                        parsed_action,
                        block_res,
                        dur_s,
                    )
                    log_audit_event(
                        logger.run_id,
                        desc,
                        risk.level.value,
                        "blocked",
                        decision.reason,
                        url=snapshot.url,
                    )
                    dashboard.finish_step(step_num, desc, "blocked", dur_s)
                    if bench_confirm is None:
                        dashboard.set_waiting(f"Enter sensitive field ({risk.element_label or 'secret'}) directly in browser")
                        dashboard.pause()
                        try:
                            await wait_for_human(active_session, "secret_input", console=out_console)
                        finally:
                            dashboard.set_waiting(None)
                            dashboard.resume()
                    warning = "Sensitive input blocked for agent; handed over to human user."
                    continue

                block_res = ActionResult(
                    ok=False,
                    message=f"Blocked by safety policy: {decision.reason}",
                    new_url=snapshot.url,
                    changed=False,
                )
                dur_s = time.monotonic() - step_start
                recent_actions.append(f"{step_num}. {desc} -> blocked: {decision.reason[:50]}")
                logger.log_step(
                    step_num, snapshot, prompt_text, raw_output, parsed_action, block_res, dur_s
                )
                log_audit_event(
                    logger.run_id,
                    desc,
                    RiskLevel.BLOCKED.value,
                    "blocked",
                    decision.reason,
                    url=snapshot.url,
                )
                dashboard.finish_step(step_num, desc, "blocked", dur_s)
                if not dashboard.use_live:
                    out_console.print(
                        f"[{CYAN}][{step_num}][/] {icon} {desc} [{RED}]✘ blocked ({decision.reason})[/]"
                    )
                warning = f"Action blocked by safety policy: {decision.reason}. Choose a different approach."
                continue

            if decision.decision == "ask":
                if bench_confirm is not None:
                    choice = bench_confirm(risk)
                else:
                    dashboard.pause()
                    try:
                        choice = await asyncio.to_thread(
                            ask_action_confirmation,
                            risk,
                            parsed_action,
                            snapshot,
                            task=task,
                            url=snapshot.url,
                            provider=active_provider,
                            console=out_console,
                        )
                    finally:
                        dashboard.resume()

                if choice == "s":
                    log_audit_event(
                        logger.run_id, desc, risk.level.value, "asked-stop", risk.reason, url=snapshot.url
                    )
                    final_success = False
                    final_text = "Task stopped by user at safety confirmation."
                    stop_res = ActionResult(ok=False, message=final_text, new_url=snapshot.url, changed=False)
                    dur_s = time.monotonic() - step_start
                    logger.log_step(step_num, snapshot, prompt_text, raw_output, parsed_action, stop_res, dur_s)
                    dashboard.finish_step(step_num, desc, "refused", dur_s)
                    break

                if choice == "n":
                    log_audit_event(
                        logger.run_id, desc, risk.level.value, "asked-no", risk.reason, url=snapshot.url
                    )
                    warning = "the user refused this action; choose a different approach or finish"
                    refused_res = ActionResult(
                        ok=False,
                        message="User refused action",
                        new_url=snapshot.url,
                        changed=False,
                    )
                    dur_s = time.monotonic() - step_start
                    recent_actions.append(f"{step_num}. {desc} -> refused by user")
                    logger.log_step(
                        step_num,
                        snapshot,
                        prompt_text,
                        raw_output,
                        parsed_action,
                        refused_res,
                        dur_s,
                    )
                    dashboard.finish_step(step_num, desc, "refused", dur_s)
                    if not dashboard.use_live:
                        out_console.print(
                            f"[{CYAN}][{step_num}][/] {icon} {desc} [{YELLOW}]✘ refused[/]"
                        )
                    continue

                if choice == "a":
                    if risk.level == RiskLevel.CAUTION:
                        remembered_caution_kinds.add(risk.kind)
                    log_audit_event(
                        logger.run_id, desc, risk.level.value, "asked-once-kind", risk.reason, url=snapshot.url
                    )
                else:
                    if risk.level == RiskLevel.CAUTION and effective_mode == "normal":
                        remembered_caution_kinds.add(risk.kind)
                    log_audit_event(
                        logger.run_id, desc, risk.level.value, "asked-yes", risk.reason, url=snapshot.url
                    )
            else:
                log_audit_event(
                    logger.run_id, desc, risk.level.value, "auto", decision.reason, url=snapshot.url
                )

            # AskUserAction
            if isinstance(parsed_action, AskUserAction):
                dashboard.set_waiting(parsed_action.question)
                dashboard.pause()
                try:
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
                finally:
                    dashboard.set_waiting(None)
                    dashboard.resume()
                warning = f"User answered '{parsed_action.question}': {ans}"
                ask_res = ActionResult(
                    ok=True, message=f"User answered: {ans}", new_url=snapshot.url
                )
                dur_s = time.monotonic() - step_start
                recent_actions.append(f"{step_num}. ask_user -> '{ans[:40]}'")
                logger.log_step(
                    step_num,
                    snapshot,
                    prompt_text,
                    raw_output,
                    parsed_action,
                    ask_res,
                    dur_s,
                )
                dashboard.finish_step(step_num, desc, "ok", dur_s)
                if not dashboard.use_live:
                    out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{GREEN}]✔[/]")
                continue

            # FinishAction + artifact/subgoal/silent finish guard
            if isinstance(parsed_action, FinishAction):
                snap_low = (snapshot.visible_text or "").lower()
                url_low = (snapshot.url or "").lower()
                clear_outcome = (
                    "/formresponse" in url_low
                    or "your response has been recorded" in snap_low
                    or "form submitted" in snap_low
                    or "submitted!" in snap_low
                )
                task_low = (task or "").lower()
                requires_dl = bool(
                    re.search(r"\bdownload\b", task_low)
                    and not re.search(r"\bwithout\s+download", task_low)
                )
                has_verified_dl = any(
                    Path(f).is_file() and Path(f).stat().st_size > 0
                    for f in files_collected
                )
                if parsed_action.success and requires_dl and not has_verified_dl and guard.finish_rejections < 5:
                    guard.finish_rejections += 1
                    why_dl = "Required download artifact has not been saved to disk yet. Perform DownloadAction first."
                    warning = f"Finish rejected: {why_dl}"
                    reject_res = ActionResult(
                        ok=False,
                        message=f"Finish rejected: {why_dl}",
                        new_url=snapshot.url,
                        changed=False,
                    )
                    dur_s = time.monotonic() - step_start
                    recent_actions.append(f"{step_num}. finish rejected -> missing download file")
                    logger.log_step(
                        step_num, snapshot, prompt_text, raw_output, parsed_action, reject_res, dur_s
                    )
                    dashboard.finish_step(step_num, "Finish deferred: missing download", "fail", dur_s)
                    if not dashboard.use_live:
                        out_console.print(f"[{CYAN}][{step_num}][/] {icon} Finish deferred: missing download")
                    continue

                if parsed_action.success and guard.finish_rejections < 2 and not clear_outcome:
                    done_ctx = list(guard.done_so_far_items())
                    if len(plan.subgoals) > 1 and plan.current_index < len(plan.subgoals) - 1:
                        done_ctx.append(
                            f"Pending sub-goal [{plan.current_index + 1}/{len(plan.subgoals)}]: "
                            f"{plan.current_subgoal()}"
                        )
                    is_done, why = await verify_finish(
                        task,
                        snapshot,
                        parsed_action.result,
                        helper_provider,
                        done_so_far=done_ctx,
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
                        dur_s = time.monotonic() - step_start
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
                            dur_s,
                        )
                        dashboard.finish_step(step_num, f"Finish deferred: {why}", "fail", dur_s)
                        if not dashboard.use_live:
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
                dur_s = time.monotonic() - step_start
                logger.log_step(
                    step_num,
                    snapshot,
                    prompt_text,
                    raw_output,
                    parsed_action,
                    fin_res,
                    dur_s,
                    screenshot_jpeg=fin_snap.screenshot_jpeg,
                )
                dashboard.finish_step(step_num, desc, "ok" if final_success else "fail", dur_s)
                if not dashboard.use_live:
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
            # Guard against overwriting an already-filled field with unrelated text when next step is needed
            is_overwrite_noop = False
            if (
                noop_res is None
                and isinstance(parsed_action, TypeAction)
                and parsed_action.id in guard.completed_fields
                and not (warning and "failed" in warning.lower())
            ):
                el_cf = snapshot.get_element(parsed_action.id)
                if el_cf is not None and snapshot.is_element_filled(el_cf):
                    is_overwrite_noop = True
                    btn_hints = [
                        f"[{b.id}] '{b.label}'"
                        for b in snapshot.elements
                        if b.role == "button" and not b.disabled
                    ][:3]
                    btn_str = ", ".join(btn_hints) or "a button"
                    noop_res = ActionResult(
                        ok=True,
                        changed=False,
                        message=(
                            f"Field [{parsed_action.id}] ('{el_cf.label}') is ALREADY filled "
                            f"({guard.completed_fields[parsed_action.id]}). STOP calling type! "
                            f"Click {btn_str} now."
                        ),
                        new_url=snapshot.url,
                    )

            if noop_res is not None:
                res = noop_res
                if isinstance(parsed_action, TypeAction) and not is_overwrite_noop:
                    el = snapshot.get_element(parsed_action.id)
                    lbl = el.label if el else ""
                    shown = (
                        "✓filled"
                        if (el and is_credential_input_field(el.label, el.value, el.autocomplete))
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

                if not dashboard.use_live:
                    out_console.print(
                        f"[{CYAN}][{step_num}][/] {icon} {desc} [{YELLOW}]↷ no-op[/]"
                    )
                if isinstance(parsed_action, TypeAction):
                    all_filled = all(
                        snapshot.is_element_filled(f)
                        for f in snapshot.get_form_fields()
                        if f.role in ("textbox", "combobox")
                    )
                    if all_filled:
                        btn_hints = [
                            f"[{b.id}] '{b.label}'"
                            for b in snapshot.elements
                            if b.role == "button" and not b.disabled
                        ][:3]
                        if btn_hints:
                            warning = (
                                f"All text fields are ALREADY filled. STOP calling type! "
                                f"Choose click on {', '.join(btn_hints)}."
                            )
                        else:
                            warning = res.message
                    else:
                        warning = res.message
                else:
                    warning = res.message
                final_url = snapshot.url
            else:
                # Enforce "without paying / without checkout" negative constraints before executing ClickAction
                forbids_pay = bool(
                    re.search(
                        r"\b(?:without|do\s+not|don't|never)\s+(?:pay(?:ing)?|checkout|checking\s+out|buying|purchasing|placing\s+order)\b",
                        task or "",
                        re.I,
                    )
                )
                blocked_pay_click = False
                if forbids_pay and isinstance(parsed_action, ClickAction):
                    clk_el = snapshot.get_element(parsed_action.id)
                    if clk_el and re.search(
                        r"\b(checkout|check\s*out|pay\s*now|place\s*order|buy\s*now|purchase|complete\s*payment)\b",
                        clk_el.label or "",
                        re.I,
                    ):
                        blocked_pay_click = True
                        res = ActionResult(
                            ok=False,
                            changed=False,
                            message=(
                                "Refused: task explicitly forbids checkout or payment. "
                                "Verify cart state and call finish."
                            ),
                            new_url=snapshot.url,
                        )
                        final_url = snapshot.url
                        warning = res.message

                if not blocked_pay_click:
                    # Execute standard browser action
                    if get_current_job_id():
                        from spark_cli.jobs.safety import append_job_step_log, get_job_rate_limiter

                        rl = get_job_rate_limiter()
                        if rl is not None:
                            await rl.wait_turn(extract_host(snapshot.url))
                        append_job_step_log(get_current_job_id(), f"Step {step_num}: {desc}")
                    res = await execute(parsed_action, active_session, snapshot)
                    cur_p = await active_session.current_page(fallback_url=res.new_url or snapshot.url)
                    final_url = res.new_url or cur_p.url
                    dashboard.set_url(final_url)

                # Deterministic per-action post-conditions
                if res.ok and (
                    isinstance(parsed_action, DownloadAction)
                    or (
                        isinstance(parsed_action, ClickAction)
                        and isinstance(res.data, str)
                        and res.data
                        and "downloaded " in res.message.lower()
                    )
                ):
                    dl_path = Path(str(res.data)) if isinstance(res.data, str) and res.data else None
                    if dl_path is None or not dl_path.is_file() or dl_path.stat().st_size == 0:
                        res = ActionResult(
                            ok=False,
                            changed=False,
                            message="Post-condition failed: downloaded file missing or empty on disk.",
                            new_url=final_url,
                        )
                    else:
                        downloads_count += 1
                        if str(dl_path) not in files_collected:
                            files_collected.append(str(dl_path))
                        guard.mark_action_done(f"Downloaded {dl_path.name}")
                        if len(plan.subgoals) == 1 and re.search(
                            r"\bdownload\b", task or "", re.I
                        ):
                            final_success = True
                            loop_completed = True
                            final_text = f"Downloaded {dl_path.name} to {dl_path}"
                            cur_snap_page = await active_session.current_page(fallback_url=final_url)
                            fin_dl_snap = await take_snapshot(cur_snap_page, include_screenshot=True)
                            dur_s = time.monotonic() - step_start
                            logger.log_step(
                                step_num,
                                snapshot,
                                prompt_text,
                                raw_output,
                                parsed_action,
                                res,
                                dur_s,
                                screenshot_jpeg=fin_dl_snap.screenshot_jpeg,
                            )
                            plan.mark_done(1)
                            plan.current_index = 1
                            dashboard.set_plan(plan)
                            dashboard.finish_step(step_num, desc, "ok", dur_s)
                            if not dashboard.use_live:
                                out_console.print(f"[{CYAN}][{step_num}][/] {icon} {desc} [{GREEN}]✔[/]")
                            break
                elif res.ok and isinstance(parsed_action, UploadFileAction):
                    if isinstance(res.data, str) and res.data not in files_collected:
                        files_collected.append(res.data)
                elif res.ok and isinstance(parsed_action, ExtractAction):
                    ext_str = str(res.data or "").strip()
                    if not ext_str:
                        res = ActionResult(
                            ok=False,
                            changed=False,
                            message="Post-condition failed: extracted content was empty.",
                            new_url=final_url,
                        )
                    else:
                        extracted_results.append(ext_str)
                        guard.mark_action_done(f"Extracted {parsed_action.what}")

                if res.ok and isinstance(parsed_action, TypeAction):
                    el = snapshot.get_element(parsed_action.id)
                    shown = (
                        "✓filled"
                        if (el and is_credential_input_field(el.label, el.value, el.autocomplete))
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
                if not dashboard.use_live:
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
            cur_snap_page = await active_session.current_page(fallback_url=final_url or snapshot.url)
            after_snap = await take_snapshot(
                cur_snap_page, include_screenshot=True
            )
            # Prune stale completed_fields entries if multi-step wizard reused an ID for a new label
            for _fid in list(guard.completed_fields.keys()):
                _new_el = after_snap.get_element(_fid)
                if _new_el is not None:
                    _rec_lbl = guard.completed_fields[_fid].split("=", 1)[0].strip()
                    if _new_el.label and _rec_lbl and _new_el.label.strip().lower() != _rec_lbl.lower():
                        del guard.completed_fields[_fid]

            # Loop-owned completion detection (Stage 13F-1) after state-changing goal actions
            if (
                noop_res is None
                and res.ok
                and is_state_changing_goal_action(parsed_action, snapshot, task)
            ):
                comp_sig = detect_completion_signal(
                    snapshot,
                    after_snap,
                    action=parsed_action,
                    task=task,
                )
                guard.record_successful_state_action(
                    parsed_action,
                    snapshot,
                    page_signature(after_snap),
                    completed=bool(comp_sig),
                    snippet=(comp_sig.snippet if comp_sig else ""),
                )
                if comp_sig is not None:
                    is_done_goal, done_msg = await verify_completion_yes_no(
                        task,
                        snapshot,
                        after_snap,
                        comp_sig,
                        helper_provider,
                    )
                    if is_done_goal:
                        final_success = True
                        loop_completed = True
                        final_url = after_snap.url
                        final_text = done_msg
                        dur_s = time.monotonic() - step_start
                        logged_res = ActionResult(
                            ok=True,
                            changed=res.changed,
                            message=f"loop-completed: {final_text}",
                            new_url=final_url,
                        )
                        logger.log_step(
                            step_num,
                            snapshot,
                            prompt_text,
                            raw_output,
                            parsed_action,
                            logged_res,
                            dur_s,
                            screenshot_jpeg=after_snap.screenshot_jpeg,
                        )
                        for _idx in range(1, len(plan.subgoals) + 1):
                            plan.mark_done(_idx)
                        plan.current_index = len(plan.subgoals)
                        dashboard.set_plan(plan)
                        dashboard.finish_step(step_num, "Loop-completed", "ok", dur_s)
                        if not dashboard.use_live:
                            out_console.print(
                                f"[{CYAN}][{step_num}][/] [{GREEN}]✔ Loop-completed:[/] {final_text}"
                            )
                        break

            # Leaf-page navigation check: clicked a link/button cleanly to a terminal content page with 0 elements
            if (
                noop_res is None
                and res.ok
                and isinstance(parsed_action, ClickAction)
                and after_snap.url != snapshot.url
                and not after_snap.elements
                and bool((after_snap.visible_text or "").strip())
                and not is_error_page(after_snap.url, after_snap.title, after_snap.visible_text)
            ):
                dup_click_streak = 0
                leaf_sig = CompletionSignal(
                    kind="leaf_navigation",
                    reason=f"Navigated cleanly to {after_snap.url}",
                    snippet=re.sub(r"\s+", " ", (after_snap.visible_text or ""))[:200],
                    strong=False,
                )
                is_leaf_done, leaf_done_msg = await verify_completion_yes_no(
                    task,
                    snapshot,
                    after_snap,
                    leaf_sig,
                    helper_provider,
                )
                if is_leaf_done:
                    final_success = True
                    loop_completed = True
                    final_url = after_snap.url
                    final_text = leaf_done_msg
                    dur_s = time.monotonic() - step_start
                    leaf_fin_res = ActionResult(
                        ok=True,
                        changed=True,
                        message=f"loop-completed: {final_text}",
                        new_url=final_url,
                    )
                    logger.log_step(
                        step_num,
                        snapshot,
                        prompt_text,
                        raw_output,
                        parsed_action,
                        leaf_fin_res,
                        dur_s,
                        screenshot_jpeg=after_snap.screenshot_jpeg,
                    )
                    for _idx in range(1, len(plan.subgoals) + 1):
                        plan.mark_done(_idx)
                    plan.current_index = len(plan.subgoals)
                    dashboard.set_plan(plan)
                    dashboard.finish_step(step_num, "Loop-completed", "ok", dur_s)
                    if not dashboard.use_live:
                        out_console.print(f"[{CYAN}][{step_num}][/] [{GREEN}]✔ Loop-completed:[/] {final_text}")
                    break

            if res.ok and res.changed:
                dup_click_streak = 0

            # Auto-finish extraction-only tasks or repeated identical non-empty extracts (prevent 40-step Extract loops)
            if (
                res.ok
                and isinstance(parsed_action, ExtractAction)
                and extracted_results
            ):
                is_extract_only = bool(
                    re.search(r"\b(extract|scrape|read|list|summarize|table)\b", task or "", re.I)
                    and not re.search(
                        r"\b(fill|submit|click|download|buy|add\s+to\s+cart|wizard|step\s*2|form|search|open\s+the\s+second|enter|type|select|pick|tick)\b",
                        task or "",
                        re.I,
                    )
                )
                if is_extract_only or (len(extracted_results) >= 2 and after_snap.content_hash == snapshot.content_hash and after_snap.url == snapshot.url):
                    final_success = True
                    loop_completed = True
                    final_url = after_snap.url
                    final_text = extracted_results[-1][:1500]
                    dur_s = time.monotonic() - step_start
                    logged_ext_res = ActionResult(
                        ok=True,
                        changed=False,
                        message=f"loop-completed: {final_text}",
                        new_url=final_url,
                        data=extracted_results[-1],
                    )
                    logger.log_step(
                        step_num,
                        snapshot,
                        prompt_text,
                        raw_output,
                        parsed_action,
                        logged_ext_res,
                        dur_s,
                        screenshot_jpeg=after_snap.screenshot_jpeg,
                    )
                    for _idx in range(1, len(plan.subgoals) + 1):
                        plan.mark_done(_idx)
                    plan.current_index = len(plan.subgoals)
                    dashboard.set_plan(plan)
                    dashboard.finish_step(step_num, "Loop-completed (extract)", "ok", dur_s)
                    if not dashboard.use_live:
                        out_console.print(f"[{CYAN}][{step_num}][/] [{GREEN}]✔ Loop-completed (extract)[/]")
                    break

            # Loop-owned sub-goal verification & deterministic post-condition advance
            if (
                len(plan.subgoals) > 1
                and plan.current_index < len(plan.subgoals) - 1
            ):
                cur_sub_now = plan.current_subgoal() or ""
                if res.ok and res.changed and after_snap.url != snapshot.url:
                    plan.mark_done(plan.current_index + 1)
                    dashboard.set_plan(plan)
                elif (
                    res.ok
                    and res.changed
                    and isinstance(parsed_action, (TypeAction, SelectAction))
                    and re.search(r"\b(type|enter|fill|select|choose)\b", cur_sub_now, re.I)
                ):
                    plan.mark_done(plan.current_index + 1)
                    dashboard.set_plan(plan)
                elif (
                    res.ok
                    and res.changed
                    and after_snap.content_hash != snapshot.content_hash
                    and isinstance(parsed_action, (ClickAction, TypeAction, SelectAction, DownloadAction))
                ):
                    plan.mark_done(plan.current_index + 1)
                    dashboard.set_plan(plan)
                elif (
                    res.ok
                    and res.changed
                    and isinstance(parsed_action, ClickAction)
                    and cur_sub_now.startswith(f"Click [{parsed_action.id}]")
                ):
                    plan.mark_done(plan.current_index + 1)
                    dashboard.set_plan(plan)
                elif (
                    res.ok
                    and isinstance(parsed_action, WaitAction)
                    and re.match(r"^\s*wait\b", cur_sub_now, re.I)
                ):
                    plan.mark_done(plan.current_index + 1)
                    dashboard.set_plan(plan)
                elif res.changed and (
                    (step_num % 2 == 0)
                    or noop_res is not None
                    or (
                        res.ok
                        and isinstance(
                            parsed_action, (TypeAction, SelectAction, ClickAction)
                        )
                    )
                ):
                    if await verify_subgoal(
                        plan.current_subgoal(),
                        after_snap,
                        helper_provider,
                        done_so_far=guard.done_so_far_items(),
                    ):
                        plan.mark_done(plan.current_index + 1)
                        dashboard.set_plan(plan)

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
            if after_sig == before_sig:
                same_sig_streak += 1
            else:
                same_sig_streak = 0

            repeat_hint, raise_temp = guard.evaluate_step(
                parsed_action, before_sig, after_sig
            )
            if (
                same_sig_streak >= 3
                and fastpath
                and after_sig not in fastpath_sigs
                and should_run_form_fastpath(task, after_snap)
            ):
                fastpath_sigs.add(after_sig)
                executed_any_fp, ff_res_fp, _, ff_logs_fp = await run_form_fastpath(
                    task=task,
                    snapshot=after_snap,
                    session=active_session,
                    provider=active_provider,
                    guard=guard,
                    out_console=out_console,
                    verbose=verbose,
                    quiet=dashboard.use_live,
                )
                if executed_any_fp:
                    recent_actions.extend(ff_logs_fp[-5:])
                    action_summaries.append(ff_res_fp.message)
                    after_snap = await take_snapshot(active_session.page, include_screenshot=True)
                    fastpath_sigs.add(page_signature(after_snap))
                    same_sig_streak = 0
                    guard.reset_stuck()
                    warning = "Form fast-path filled the remaining fields. Submit the form or finish."
                else:
                    warning = "Page unchanged for 3 steps on form; try a different element or ask_user."
            elif guard.needs_stuck_escalation() or (same_sig_streak >= 3 and repeat_hint):
                sub = plan.current_subgoal() or task
                dashboard.set_waiting(f"Stuck on: {sub}")
                dashboard.pause()
                try:
                    out_console.print(
                        Panel(
                            f"I'm stuck on: [bold]{sub}[/bold]. What should I do?",
                            title=f"[bold {YELLOW}]⚡ Stuck Escalation[/]",
                            border_style=PURPLE,
                            padding=(0, 2),
                        )
                    )
                    _input_patched = getattr(builtins.input, "__module__", "") != "builtins"
                    if not sys.stdin.isatty() and not _input_patched and skip_url_prompt:
                        guidance = ""
                    else:
                        try:
                            guidance = await asyncio.to_thread(input, "Guidance: ")
                        except (EOFError, KeyboardInterrupt, OSError):
                            guidance = ""
                finally:
                    dashboard.set_waiting(None)
                    dashboard.resume()
                guard.reset_stuck()
                same_sig_streak = 0
                if raise_temp:
                    next_temp = 0.35
                if guidance:
                    warning = f"User guidance while stuck: {guidance}"
                else:
                    warning = (
                        "Page unchanged for 3 steps; stop repeating the same action and advance "
                        "(click submit or call ask_user/finish)."
                    )
                    next_temp = 0.45
            elif repeat_hint:
                warning = repeat_hint
                if raise_temp:
                    next_temp = 0.35

            dur_s = time.monotonic() - step_start
            step_status = "noop" if noop_res is not None else ("ok" if res.ok else "fail")
            dashboard.finish_step(step_num, desc, step_status, dur_s)

            logger.log_step(
                step_num,
                snapshot,
                prompt_text,
                raw_output,
                parsed_action,
                res,
                dur_s,
                screenshot_jpeg=after_snap.screenshot_jpeg,
            )

            # Blocker detection (login / captcha / 2fa / consent)
            blocker = await detect_blocker(active_session.page)
            if blocker is not None:
                dashboard.set_waiting(f"Blocker detected ({blocker})")
                dashboard.pause()
                try:
                    await wait_for_human(active_session, blocker, console=out_console)
                finally:
                    dashboard.set_waiting(None)
                    dashboard.resume()

    except (KeyboardInterrupt, asyncio.CancelledError):
        final_success = False
        final_text = "Aborted by user (Ctrl+C)."
        dashboard.stop()
        out_console.print(f"\n[{YELLOW}]Aborted by user (Ctrl+C). Saving partial run log...[/]")
    except Exception as exc:
        final_success = False
        final_text = f"Agent error: {exc}"
        dashboard.stop()
        out_console.print(f"[{RED}]✘ Error:[/] {exc}")
    finally:
        dashboard.stop()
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
        loop_completed=loop_completed,
    )

    if final_success:
        record_successful_run_memory(
            task=task,
            final_url=final_url,
            action_summaries=action_summaries,
            result_text=final_text,
            config=cfg,
        )

    if cfg.auto_report and logger.run_id:
        try:
            from spark_cli.reports.html import generate_run_report

            generate_run_report(logger.run_id)
        except Exception:
            pass

    try:
        from spark_cli.notify import maybe_notify_completion

        maybe_notify_completion(
            task,
            success=final_success,
            duration_s=total_duration,
            message=final_text,
        )
    except Exception:
        pass

    result_obj = RunResult(
        success=final_success,
        result_text=final_text,
        steps=steps_taken,
        final_url=final_url,
        files=files_collected,
        run_id=logger.run_id,
        run_dir=str(logger.run_dir),
        duration_s=total_duration,
        loop_completed=loop_completed,
    )
    out_console.print(
        dashboard.render_final_panel(
            success=result_obj.success,
            result_text=result_obj.result_text,
            steps=result_obj.steps,
            duration_s=result_obj.duration_s,
            final_url=result_obj.final_url,
            files=result_obj.files,
            run_id=result_obj.run_id,
            run_dir=result_obj.run_dir,
        )
    )
    return result_obj
