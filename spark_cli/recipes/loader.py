"""Declarative YAML recipe loader and Pydantic validation for ~/.spark/recipes/."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, ValidationError
from rich.console import Console
import yaml

from spark_cli.agent.actions import (
    ClickAction,
    ExtractAction,
    GotoAction,
    SelectAction,
    SparkAction,
    TypeAction,
    WaitAction,
    _parse_dict_tolerantly,
    _strip_markdown_fences,
)
from spark_cli.agent.executor import _extract_from_page
from spark_cli.agent.snapshot import Snapshot, SnapshotElement, take_snapshot
from spark_cli.browser import helpers as browser_helpers
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, get_recipes_dir, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.locators import force_english_url, resolve_locator
from spark_cli.recipes.steps import Step, execute_recipe_steps
from spark_cli.safety import Risk, RiskLevel, classify


class YamlLocatorSpec(BaseModel):
    """Semantic locator definition inside a user YAML recipe."""

    role: Optional[str] = None
    name: Optional[str] = None
    label: Optional[str] = None
    placeholder: Optional[str] = None
    text: Optional[str] = None
    selector: Optional[str] = None
    exact: bool = False


class YamlInputSpec(BaseModel):
    """Typed recipe input declaration inside a user YAML recipe."""

    name: str = Field(..., min_length=1)
    type: Literal["str", "int", "bool", "path"] = "str"
    description: str = ""
    default: Optional[Any] = None
    required: bool = True


class YamlStepSpec(BaseModel):
    """Declarative step schema for YAML recipes."""

    name: str = Field(..., min_length=1)
    action: Literal["goto", "click", "type", "select", "wait_for", "extract"]
    url: Optional[str] = None
    locator: Optional[Union[str, YamlLocatorSpec]] = None
    text: Optional[str] = None
    value: Optional[str] = None
    option: Optional[str] = None
    what: str = "text"
    expect_text: Optional[str] = None
    expect_locator: Optional[Union[str, YamlLocatorSpec]] = None
    fallback_goal: Optional[str] = None
    max_retries: int = Field(default=2, ge=0, le=5)
    timeout_ms: int = Field(default=5000, ge=500, le=60000)


class YamlRecipeSpec(BaseModel):
    """Top-level schema for user YAML recipes in ~/.spark/recipes/."""

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    keywords: list[str] = Field(default_factory=list)
    inputs: list[YamlInputSpec] = Field(default_factory=list)
    content_prompt: Optional[str] = None
    content_schema: Optional[dict[str, Any]] = None
    steps: list[YamlStepSpec] = Field(..., min_length=1)


def _render_template(raw: Optional[str], values: dict[str, Any]) -> str:
    """Substitute ``{key}`` and ``{generated.key}`` placeholders safely."""
    if raw is None:
        return ""
    out = str(raw)
    inputs = values.get("inputs", {})
    generated = values.get("generated", {})
    if isinstance(inputs, dict):
        for k, v in inputs.items():
            out = out.replace("{" + str(k) + "}", "" if v is None else str(v))
    if isinstance(generated, dict):
        for k, v in generated.items():
            out = out.replace("{generated." + str(k) + "}", "" if v is None else str(v))
            out = out.replace("{" + str(k) + "}", "" if v is None else str(v))
    return out


def _locator_to_label(loc: Optional[Union[str, YamlLocatorSpec]]) -> str:
    """Extract a readable label from a YamlLocatorSpec for safety classification."""
    if loc is None:
        return ""
    if isinstance(loc, str):
        return loc
    for val in (loc.name, loc.label, loc.text, loc.placeholder, loc.selector, loc.role):
        if val:
            return str(val)
    return ""


def _build_step_risk(
    step_spec: YamlStepSpec,
    rendered_url: str,
    rendered_text: str,
    recipe_name: str,
    page_url: str,
) -> Risk:
    """Classify a declarative YAML recipe step using Stage 6 rules with ``in_recipe=True``."""
    loc_label = _locator_to_label(step_spec.locator)
    dummy_el = SnapshotElement(
        id=1,
        tag="button" if step_spec.action == "click" else ("select" if step_spec.action == "select" else "input"),
        role="button" if step_spec.action == "click" else ("select" if step_spec.action == "select" else "textbox"),
        label=loc_label or step_spec.name,
        href=rendered_url if step_spec.action == "goto" else None,
    )
    snap = Snapshot(url=page_url or rendered_url, elements=[dummy_el])

    act: SparkAction
    if step_spec.action == "goto":
        act = GotoAction(url=rendered_url)
    elif step_spec.action == "click":
        act = ClickAction(id=1)
    elif step_spec.action == "type":
        act = TypeAction(id=1, text=rendered_text)
    elif step_spec.action == "select":
        act = SelectAction(id=1, option=rendered_text)
    elif step_spec.action == "extract":
        act = ExtractAction(what=step_spec.what)
    else:
        act = WaitAction(seconds=0.5)

    return classify(
        act,
        snapshot=snap,
        task=f"{recipe_name}: {step_spec.name} {loc_label}",
        url=page_url or rendered_url,
        in_recipe=True,
    )


class YamlRecipe(Recipe):
    """Runtime Recipe implementation backed by a validated YAML definition."""

    def __init__(self, yaml_spec: YamlRecipeSpec, source_path: Optional[Path] = None) -> None:
        self.yaml_spec = yaml_spec
        self.source_path = source_path
        self.name = yaml_spec.name
        self.description = yaml_spec.description
        self.keywords = list(yaml_spec.keywords)
        self.inputs = [
            RecipeInput(
                name=inp.name,
                type=inp.type,
                description=inp.description,
                default=inp.default,
                required=inp.required,
            )
            for inp in yaml_spec.inputs
        ]
        self.source = "user"

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        return [s.name for s in self.yaml_spec.steps]

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """Generate structured JSON content if content_prompt is configured."""
        resolved = self.resolve_inputs(inputs)
        generated: dict[str, Any] = {}
        if self.yaml_spec.content_prompt:
            prompt_body = _render_template(self.yaml_spec.content_prompt, {"inputs": resolved})
            schema = self.yaml_spec.content_schema or {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
                "additionalProperties": True,
            }
            messages = [
                {
                    "role": "system",
                    "content": "Return strict JSON matching the schema with content for this recipe.",
                },
                {"role": "user", "content": prompt_body},
            ]
            raw = await asyncio.to_thread(provider.chat_json, messages, schema, 0.2)
            cleaned = _strip_markdown_fences(raw or "")
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start != -1 and end > start:
                parsed = _parse_dict_tolerantly(cleaned[start : end + 1])
                if isinstance(parsed, dict):
                    generated = parsed
        return {"inputs": resolved, "generated": generated}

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
        """Compile YAML steps into Step objects and execute them deterministically."""
        import time

        t0 = time.monotonic()
        cfg = config or load_config()
        ctx = context or {}
        tpl_vars = {
            "inputs": spec.get("inputs", {}),
            "generated": spec.get("generated", {}),
        }

        compiled_steps: list[Step] = []
        for s_spec in self.yaml_spec.steps:
            rendered_url = force_english_url(_render_template(s_spec.url, tpl_vars))
            raw_text_val = s_spec.text if s_spec.text is not None else (s_spec.value if s_spec.value is not None else s_spec.option)
            rendered_text = _render_template(raw_text_val, tpl_vars)
            rendered_opt = _render_template(s_spec.option or raw_text_val, tpl_vars)
            loc_payload: Union[str, dict[str, Any], None] = None
            if isinstance(s_spec.locator, YamlLocatorSpec):
                loc_payload = s_spec.locator.model_dump(exclude_none=True)
            elif isinstance(s_spec.locator, str):
                loc_payload = _render_template(s_spec.locator, tpl_vars)

            expect_text = _render_template(s_spec.expect_text, tpl_vars) if s_spec.expect_text else None
            expect_loc: Union[str, dict[str, Any], None] = None
            if isinstance(s_spec.expect_locator, YamlLocatorSpec):
                expect_loc = s_spec.expect_locator.model_dump(exclude_none=True)
            elif isinstance(s_spec.expect_locator, str):
                expect_loc = _render_template(s_spec.expect_locator, tpl_vars)

            risk_hint = _build_step_risk(
                s_spec,
                rendered_url,
                rendered_text,
                self.name,
                str(tpl_vars["inputs"].get("url") or rendered_url),
            )

            async def _make_action(
                sess: BrowserSession,
                state: dict[str, Any],
                _spec: YamlStepSpec = s_spec,
                _url: str = rendered_url,
                _txt: str = rendered_text,
                _opt: str = rendered_opt,
                _loc: Union[str, dict[str, Any], None] = loc_payload,
            ) -> Any:
                if _spec.action == "goto":
                    return await sess.goto(_url)
                if _spec.action == "click":
                    if _loc is None:
                        raise ValueError(f"Step '{_spec.name}' (click) requires a locator.")
                    loc = await resolve_locator(sess.page, _loc)
                    await loc.wait_for(state="visible", timeout=_spec.timeout_ms)
                    await loc.click(timeout=_spec.timeout_ms)
                    return "clicked"
                if _spec.action == "type":
                    if _loc is None:
                        raise ValueError(f"Step '{_spec.name}' (type) requires a locator.")
                    loc = await resolve_locator(sess.page, _loc)
                    await browser_helpers.type_text(sess, loc, _txt, clear=True, timeout=_spec.timeout_ms)
                    return _txt
                if _spec.action == "select":
                    if _loc is None:
                        raise ValueError(f"Step '{_spec.name}' (select) requires a locator.")
                    loc = await resolve_locator(sess.page, _loc)
                    await browser_helpers.select_option(sess, loc, _opt, timeout=_spec.timeout_ms)
                    return _opt
                if _spec.action == "wait_for":
                    if _loc is not None:
                        loc = await resolve_locator(sess.page, _loc)
                        await loc.wait_for(state="visible", timeout=_spec.timeout_ms)
                        return "visible"
                    if _txt:
                        await sess.page.get_by_text(_txt).first.wait_for(state="visible", timeout=_spec.timeout_ms)
                        return _txt
                    await asyncio.sleep(0.5)
                    return "waited"
                if _spec.action == "extract":
                    txt, data = await _extract_from_page(sess.page, _spec.what)
                    state[f"extract_{_spec.name}"] = txt
                    state["last_extracted"] = txt
                    return txt
                return None

            async def _make_check(
                sess: BrowserSession,
                state: dict[str, Any],
                res_data: Any,
                _exp_txt: Optional[str] = expect_text,
                _exp_loc: Union[str, dict[str, Any], None] = expect_loc,
                _action_name: str = s_spec.action,
            ) -> bool:
                if res_data is False:
                    return False
                if _action_name == "goto":
                    try:
                        cur = sess.page.url or ""
                    except Exception:
                        cur = ""
                    if not cur or cur.startswith("about:blank"):
                        return False
                if _action_name == "download" and isinstance(res_data, (str, Path)):
                    p = Path(str(res_data))
                    if not p.is_file() or p.stat().st_size == 0:
                        return False
                if _exp_txt:
                    body_txt = await sess.page.evaluate(
                        "() => document.body ? (document.body.innerText || '') : ''"
                    )
                    if _exp_txt.lower() not in (body_txt or "").lower():
                        return False
                if _exp_loc is not None:
                    loc = await resolve_locator(sess.page, _exp_loc)
                    if await loc.count() <= 0 or not await loc.is_visible():
                        return False
                return True

            compiled_steps.append(
                Step(
                    name=s_spec.name,
                    action_fn=_make_action,
                    check_fn=_make_check,
                    max_retries=s_spec.max_retries,
                    fallback_goal=_render_template(s_spec.fallback_goal, tpl_vars) if s_spec.fallback_goal else None,
                    risk_hint=risk_hint if risk_hint.level != RiskLevel.SAFE else None,
                )
            )

        all_ok, progress, state, step_results = await execute_recipe_steps(
            recipe_name=self.name,
            steps=compiled_steps,
            inputs=tpl_vars["inputs"],
            session=session,
            provider=provider,
            config=cfg,
            ui=ui,
            dashboard=ctx.get("dashboard"),
            logger=ctx.get("logger"),
            yolo=bool(ctx.get("yolo", False)),
        )

        msg = (
            f"Recipe '{self.name}' completed ({len(step_results)} step(s))."
            if all_ok
            else f"Recipe '{self.name}' failed: {step_results[-1].message if step_results else progress.status}"
        )
        return RecipeResult(
            success=all_ok,
            recipe_name=self.name,
            message=msg,
            outputs={"state": state, "generated": tpl_vars["generated"]},
            steps_run=len(step_results),
            run_id=progress.run_id,
            run_dir=str(ctx["logger"].run_dir) if ctx.get("logger") is not None else None,
            duration_s=round(time.monotonic() - t0, 3),
        )


def validate_yaml_recipe_file(yaml_path: Path) -> YamlRecipeSpec:
    """Load and validate a YAML recipe file, raising ValueError with clear diagnostics on error."""
    if not yaml_path.exists():
        raise ValueError(f"Recipe file not found: {yaml_path}")
    try:
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ValueError(f"Invalid YAML syntax in '{yaml_path.name}': {err}") from err
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid recipe '{yaml_path.name}': root must be a YAML mapping/object.")
    try:
        return YamlRecipeSpec(**loaded)
    except ValidationError as err:
        raise ValueError(f"Invalid recipe schema in '{yaml_path.name}': {err}") from err


def load_yaml_recipe(yaml_path: Path) -> YamlRecipe:
    """Validate and instantiate a YamlRecipe from a YAML file path."""
    spec = validate_yaml_recipe_file(yaml_path)
    return YamlRecipe(spec, source_path=yaml_path)


def discover_user_recipes(recipes_dir: Optional[Path] = None) -> list[YamlRecipe]:
    """Load all valid user YAML recipes from ~/.spark/recipes/."""
    rdir = recipes_dir or get_recipes_dir()
    if not rdir.exists():
        return []
    recipes: list[YamlRecipe] = []
    for path in sorted(list(rdir.glob("*.yaml")) + list(rdir.glob("*.yml"))):
        try:
            recipes.append(load_yaml_recipe(path))
        except ValueError:
            continue
    return recipes
