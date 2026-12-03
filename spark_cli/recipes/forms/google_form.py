"""Built-in `google-form` recipe connecting FormSpec generation to deterministic browser building."""

from __future__ import annotations

import json
from typing import Any, Optional

from rich.console import Console

from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.base import BaseProvider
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
        if isinstance(spec, dict) and isinstance(spec.get("form_spec"), dict):
            q_count = len(spec["form_spec"].get("questions") or [])
        names = [
            "Open Google Forms home",
            "Start Blank form",
            "Set form title and description",
        ]
        for idx in range(1, max(1, q_count) + 1):
            names.append(f"Add question {idx}/{max(1, q_count)}")
        names.extend(
            [
                "Wait for autosave & read edit URL",
                "Extract responder link via Send dialog",
            ]
        )
        return names

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Resolve standard RecipeInput fields while preserving optional internal overrides."""
        resolved = super().resolve_inputs(raw_inputs)
        for passthrough in ("forms_url", "form_spec", "spec_json", "source_text", "yes"):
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

        return {
            "form_spec": form_spec.model_dump(),
            "url": str(inputs.get("forms_url") or DEFAULT_FORMS_HOME_URL),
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
