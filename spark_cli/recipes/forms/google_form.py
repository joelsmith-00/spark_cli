"""Built-in `google-form` recipe connecting FormSpec generation to deterministic browser building."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Optional

from rich.console import Console

from spark_cli.agent.planner import Plan
from spark_cli.agent.runlog import RunLogger
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, get_spark_home, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.forms.builder import (
    DEFAULT_FORMS_HOME_URL,
    build_google_form,
    copy_to_clipboard,
    render_form_result_panel,
    save_form_result_files,
)
from spark_cli.recipes.forms.generator import approve_form_spec, generate_form_spec
from spark_cli.recipes.forms.spec import FormSpec
from spark_cli.recipes.progress import load_progress
from spark_cli.safety import load_domain_policy, resolve_effective_mode
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.theme import create_console


class GoogleFormRecipe(Recipe):
    """Built-in Stage 7C recipe that builds Google Forms deterministically in Chrome."""

    name = "google-form"
    description = "Generate questions as JSON and build a Google Form deterministically."
    keywords = [
        "google form",
        "create form",
        "create a google form",
        "build a form",
        "quiz form",
        "make a quiz",
        "mcq",
        "survey",
        "feedback form",
    ]
    inputs = [
        RecipeInput(
            name="topic",
            type="str",
            description="Topic or title for the Google Form",
            required=True,
        ),
        RecipeInput(
            name="questions",
            type="int",
            description="Number of questions (1-30)",
            default=5,
            required=False,
        ),
        RecipeInput(
            name="type",
            type="str",
            description="Question type (mcq, short_answer, paragraph, checkboxes, dropdown, linear_scale, date, time, mixed)",
            default="mcq",
            required=False,
        ),
        RecipeInput(
            name="quiz",
            type="bool",
            description="Enable Google Forms quiz mode",
            default=False,
            required=False,
        ),
        RecipeInput(
            name="email",
            type="bool",
            description="Collect responder email addresses",
            default=False,
            required=False,
        ),
        RecipeInput(
            name="copy",
            type="bool",
            description="Copy share link to clipboard when finished",
            default=False,
            required=False,
        ),
    ]
    source = "builtin"

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        """Build ordered step labels for dashboard PLAN panel including question i/N."""
        q_count = 0
        quiz_or_email = False
        if isinstance(spec, dict) and isinstance(spec.get("form_spec"), dict):
            fspec = spec["form_spec"]
            q_count = len(fspec.get("questions") or [])
            quiz_or_email = bool(fspec.get("quiz_mode") or fspec.get("collect_email"))
        names = [
            "Open Google Forms home",
            "Start Blank form",
            "Set form title and description",
        ]
        if quiz_or_email:
            names.append("Configure quiz and email settings")
        for idx in range(1, max(1, q_count) + 1):
            names.append(f"Add question {idx}/{max(1, q_count)}")
        names.extend(
            [
                "Wait for autosave & read edit URL",
                "Extract responder link via Send dialog",
                "Verify responder preview in new tab",
            ]
        )
        return names

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Resolve standard RecipeInput fields while preserving optional internal overrides."""
        resolved = super().resolve_inputs(raw_inputs)
        for passthrough in ("url", "forms_url", "form_spec", "spec_json", "source_text", "form_title", "yes"):
            if passthrough in raw_inputs and raw_inputs[passthrough] is not None:
                resolved[passthrough] = raw_inputs[passthrough]
        return resolved

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """Generate a validated FormSpec via batched forced-JSON calls (or use pre-supplied spec)."""
        raw_spec = inputs.get("form_spec") or inputs.get("spec_json")
        if raw_spec is not None:
            if isinstance(raw_spec, str):
                form_spec = FormSpec(**json.loads(raw_spec))
            elif isinstance(raw_spec, FormSpec):
                form_spec = raw_spec
            elif isinstance(raw_spec, dict):
                form_spec = FormSpec(**raw_spec)
            else:
                raise ValueError(f"Unsupported pre-supplied form_spec type: {type(raw_spec)}")
        else:
            form_spec = await generate_form_spec(
                str(inputs["topic"]),
                provider=provider,
                num_questions=int(inputs.get("questions") or 5),
                question_type=str(inputs.get("type") or "mcq"),
                quiz_mode=bool(inputs.get("quiz", False)),
                collect_email=bool(inputs.get("email", False)),
                source_text=inputs.get("source_text"),
            )

        explicit_title = str(inputs.get("form_title") or "").strip()
        if explicit_title:
            form_spec = form_spec.model_copy(update={"title": explicit_title[:120]})

        if os.environ.get("SPARK_LIVE_TEST") == "1" and "spark test" not in (form_spec.title or "").lower():
            form_spec = form_spec.model_copy(update={"title": f"Spark Test - {form_spec.title}"})

        env_forms = os.environ.get("SPARK_TEST_FORMS_URL", "").strip()
        eff_forms_url = str(inputs.get("forms_url") or inputs.get("url") or "")
        if not eff_forms_url and env_forms.startswith(("http://127.0.0.1:", "http://localhost:")):
            eff_forms_url = env_forms
        return {
            "form_spec": form_spec.model_dump(),
            "url": eff_forms_url or DEFAULT_FORMS_HOME_URL,
            "copy": bool(inputs.get("copy", False)),
            "yes": bool(inputs.get("yes", True)),
        }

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
        """Build the generated FormSpec in Chrome and persist result artifacts."""
        cfg = config or load_config()
        ctx = dict(context or {})
        dashboard = ctx.get("dashboard")
        logger = ctx.get("logger")
        run_dir = logger.run_dir if logger is not None else None

        form_spec = FormSpec(**spec["form_spec"])
        forms_home_url = str(spec.get("url") or DEFAULT_FORMS_HOME_URL)

        if not spec.get("yes", True):
            if dashboard is not None:
                dashboard.pause()
            try:
                approved, form_spec = approve_form_spec(form_spec, console=ui, yes=False)
            finally:
                if dashboard is not None:
                    dashboard.resume()
            if not approved:
                return RecipeResult(
                    success=False,
                    recipe_name=self.name,
                    message="Cancelled at form draft approval screen.",
                    steps_run=0,
                    run_id=logger.run_id if logger else "",
                    run_dir=str(run_dir) if run_dir else None,
                )

        if run_dir is not None:
            (run_dir / "form_spec.json").write_text(
                form_spec.model_dump_json(indent=2), encoding="utf-8"
            )

        build_out = await build_google_form(
            form_spec,
            session,
            forms_home_url=forms_home_url,
            provider=provider,
            config=cfg,
            ui=ui,
            dashboard=dashboard,
            logger=logger,
            yolo=bool(ctx.get("yolo", False)),
        )

        copied = False
        if spec.get("copy") and build_out.get("share_url"):
            copied = copy_to_clipboard(str(build_out["share_url"]))

        result_payload = {
            "success": bool(build_out.get("success")),
            "title": build_out.get("title"),
            "questions": build_out.get("questions"),
            "edit_url": build_out.get("edit_url"),
            "share_url": build_out.get("share_url"),
            "verification": build_out.get("verification"),
            "failed_step": build_out.get("failed_step"),
            "failed_locator": build_out.get("failed_locator"),
            "failed_screenshot": build_out.get("failed_screenshot"),
            "copied_to_clipboard": copied,
        }
        saved_files = save_form_result_files(result_payload, run_dir=run_dir)

        if dashboard is not None:
            dashboard.pause()
        try:
            render_form_result_panel(result_payload, console=ui, copied=copied)
        finally:
            if dashboard is not None:
                dashboard.resume()

        ok = bool(build_out.get("success"))
        msg = (
            f"Built Google Form '{form_spec.title}' ({len(form_spec.questions)} questions). Share: {build_out.get('share_url')}"
            if ok
            else (
                f"Failed at step '{build_out.get('failed_step')}' "
                f"(locator={build_out.get('failed_locator')}, "
                f"screenshot={build_out.get('failed_screenshot')}): {build_out.get('error')}"
            )
        )
        return RecipeResult(
            success=ok,
            recipe_name=self.name,
            message=msg,
            outputs=result_payload,
            files=saved_files,
            steps_run=int(build_out.get("steps_run", 0)),
            run_id=logger.run_id if logger else "",
            run_dir=str(run_dir) if run_dir else None,
        )


async def resume_google_form_run(
    run_id: str,
    *,
    session: Optional[BrowserSession] = None,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    ui: Optional[Console] = None,
    headless: Optional[bool] = None,
    yolo: bool = False,
    profile: Optional[str] = None,
    no_dashboard: bool = False,
    copy: bool = False,
) -> RecipeResult:
    """Resume an interrupted `google-form` recipe run from `~/.spark/runs/<run_id>/progress.json`."""
    t0 = time.monotonic()
    cfg = config or load_config()
    out_console = ui or create_console()
    run_dir = get_spark_home() / "runs" / run_id
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Run folder not found for run ID '{run_id}': {run_dir}")

    progress = load_progress(run_dir)
    if progress is None:
        raise ValueError(f"No valid progress.json found in {run_dir}.")

    raw_spec: Any = progress.outputs.get("form_spec")
    if raw_spec is None and (run_dir / "form_spec.json").exists():
        raw_spec = json.loads((run_dir / "form_spec.json").read_text(encoding="utf-8"))
    if not isinstance(raw_spec, dict):
        raise ValueError(
            f"Run '{run_id}' does not contain form_spec data needed to resume."
        )

    form_spec = FormSpec(**raw_spec)
    completed_q = max(0, min(len(form_spec.questions), int(progress.outputs.get("completed_questions", 0))))
    edit_url = str(progress.outputs.get("edit_url") or progress.inputs.get("url") or DEFAULT_FORMS_HOME_URL)

    active_provider = provider or get_provider(cfg)
    effective_headless = cfg.headless if headless is None else headless
    active_profile = profile or cfg.profile
    domain_policy = load_domain_policy()
    effective_mode = resolve_effective_mode(cfg, domain_policy, yolo=yolo)

    logger = RunLogger(
        task=f"resume recipe:{progress.recipe_name} ({run_id})",
        url=edit_url,
        provider_name=active_provider.name,
        model_name=getattr(active_provider, "model", active_provider.name),
        run_id=run_id,
    )

    step_names_list = [f"Open existing form draft ({completed_q}/{len(form_spec.questions)} done)"] if completed_q > 0 else []
    for idx in range(completed_q + 1, len(form_spec.questions) + 1):
        step_names_list.append(f"Add question {idx}/{len(form_spec.questions)}")
    step_names_list.extend([
        "Wait for autosave & read edit URL",
        "Extract responder link via Send dialog",
        "Verify responder preview in new tab",
    ])

    dashboard = SparkDashboard(
        task=f"Resume {progress.recipe_name}: {form_spec.title}",
        max_steps=max(1, len(step_names_list)),
        model=getattr(active_provider, "model", active_provider.name),
        safety_mode=effective_mode,
        console=out_console,
        no_dashboard=no_dashboard,
    )
    dashboard.set_plan(Plan(subgoals=step_names_list, start_url=edit_url))
    if dashboard.use_live:
        dashboard.start()

    owns_session = session is None
    active_session = session or BrowserSession(
        profile=active_profile,
        headless=effective_headless,
        downloads_dir=cfg.downloads_dir,
        config=cfg,
    )

    try:
        if owns_session:
            await active_session.start()

        has_created_url = bool(
            progress.outputs.get("form_id")
            or ("/forms/d/" in edit_url)
            or (progress.outputs.get("edit_url") and edit_url != DEFAULT_FORMS_HOME_URL)
        )
        build_out = await build_google_form(
            form_spec,
            active_session,
            forms_home_url=edit_url,
            provider=active_provider,
            config=cfg,
            ui=out_console,
            dashboard=dashboard,
            logger=logger,
            yolo=yolo,
            start_question_index=completed_q,
            resume_edit_url=edit_url if (completed_q > 0 or has_created_url) else None,
        )
    finally:
        dashboard.stop()
        if owns_session:
            await active_session.close()

    copied = False
    if copy and build_out.get("share_url"):
        copied = copy_to_clipboard(str(build_out["share_url"]))

    result_payload = {
        "success": bool(build_out.get("success")),
        "title": build_out.get("title"),
        "questions": build_out.get("questions"),
        "edit_url": build_out.get("edit_url"),
        "share_url": build_out.get("share_url"),
        "verification": build_out.get("verification"),
        "failed_step": build_out.get("failed_step"),
        "failed_locator": build_out.get("failed_locator"),
        "failed_screenshot": build_out.get("failed_screenshot"),
        "copied_to_clipboard": copied,
        "resumed_from_question": completed_q,
    }
    saved_files = save_form_result_files(result_payload, run_dir=run_dir)
    render_form_result_panel(result_payload, console=out_console, copied=copied)

    total_dur = round(time.monotonic() - t0, 3)
    ok = bool(build_out.get("success"))
    msg = (
        f"Resumed Google Form '{form_spec.title}' from question {completed_q + 1} "
        f"({len(form_spec.questions)} total). Share: {build_out.get('share_url')}"
        if ok
        else f"Resume failed at step '{build_out.get('failed_step')}': {build_out.get('error')}"
    )
    logger.save_result(
        success=ok,
        result_text=msg,
        steps=int(build_out.get("steps_run", 0)),
        final_url=str(build_out.get("share_url") or build_out.get("edit_url") or edit_url),
        files=saved_files,
        duration_s=total_dur,
    )
    try:
        res_obj = json.loads(logger.result_file.read_text(encoding="utf-8"))
        res_obj["outputs"] = result_payload
        logger.result_file.write_text(json.dumps(res_obj, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass

    return RecipeResult(
        success=ok,
        recipe_name=progress.recipe_name,
        message=msg,
        outputs=result_payload,
        files=saved_files,
        steps_run=int(build_out.get("steps_run", 0)),
        run_id=run_id,
        run_dir=str(run_dir),
        duration_s=total_dur,
    )
