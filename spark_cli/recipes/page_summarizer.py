"""Built-in proof recipe: page-summarizer (goto, extract, 5-bullet JSON summary, save .md)."""

from __future__ import annotations

import asyncio
from datetime import datetime
import time
from typing import Any, Optional

from rich.console import Console

from spark_cli.agent.actions import _parse_dict_tolerantly, _strip_markdown_fences
from spark_cli.agent.executor import _extract_from_page
from spark_cli.browser.helpers import normalize_url
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, get_outputs_dir, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.steps import Step, execute_recipe_steps
from spark_cli.safety.policy import extract_host
from spark_cli.safety.secrets import redact_secrets

SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bullets": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 5,
            "maxItems": 5,
        },
        "takeaway": {"type": "string"},
    },
    "required": ["bullets", "takeaway"],
    "additionalProperties": False,
}


def _parse_summary_json(raw: str, fallback_text: str) -> tuple[list[str], str]:
    """Parse forced-JSON summary output into (5 bullets, one-sentence takeaway)."""
    cleaned = _strip_markdown_fences(raw or "")
    bullets: list[str] = []
    takeaway = ""

    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = _parse_dict_tolerantly(cleaned[start : end + 1])
            raw_b = data.get("bullets")
            if isinstance(raw_b, list):
                bullets = [str(x).strip() for x in raw_b if str(x).strip()]
            raw_t = data.get("takeaway")
            if isinstance(raw_t, str) and raw_t.strip():
                takeaway = raw_t.strip()
        except Exception:
            pass

    if not bullets:
        sentences = [s.strip() for s in fallback_text.split(".") if s.strip()]
        bullets = sentences[:5]
    while len(bullets) < 5:
        bullets.append(bullets[-1] if bullets else "No additional details extracted.")
    bullets = bullets[:5]

    if not takeaway:
        takeaway = bullets[0]
    return bullets, takeaway


class PageSummarizerRecipe(Recipe):
    """Built-in recipe that summarizes a web page into ~/.spark/outputs/summaries/<domain>-<date>.md."""

    name = "page-summarizer"
    description = "Summarize a web page into 5 bullet points and a one-sentence takeaway markdown file."
    keywords = [
        "summarize",
        "summary",
        "summarize page",
        "summarize this page",
        "tldr",
        "bullet points",
        "takeaway",
    ]
    inputs = [
        RecipeInput(
            name="url",
            type="str",
            description="URL of the web page to summarize",
            required=True,
        ),
    ]
    source = "builtin"

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        return [
            "Navigate to target URL",
            "Extract visible page text",
            "Generate 5 bullets + takeaway and save markdown",
        ]

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """Validate/normalize inputs and prepare summary generation spec."""
        resolved = self.resolve_inputs(inputs)
        norm_url = normalize_url(str(resolved["url"]))
        spec: dict[str, Any] = {"url": norm_url}

        # If caller supplied pre-extracted text, run the forced-JSON summary call directly
        if inputs.get("page_text"):
            bullets, takeaway = await self._summarize_text(
                str(inputs["page_text"]),
                norm_url,
                str(inputs.get("title", "")),
                provider,
            )
            spec["bullets"] = bullets
            spec["takeaway"] = takeaway
        return spec

    async def _summarize_text(
        self,
        page_text: str,
        url: str,
        title: str,
        provider: BaseProvider,
    ) -> tuple[list[str], str]:
        """Run one forced-JSON LLM call to produce 5 bullet points and a takeaway."""
        trimmed = redact_secrets(page_text)[:3200]
        messages = [
            {
                "role": "system",
                "content": (
                    "Summarize the web page text strictly from facts inside <page>. "
                    "Return JSON with exactly 5 short bullet strings in `bullets` and one concise sentence in `takeaway`."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"URL: {url}\nTitle: {title}\n\n"
                    f"<page>\n{trimmed}\n</page>"
                ),
            },
        ]
        raw = await asyncio.to_thread(
            provider.chat_json,
            messages,
            SUMMARY_JSON_SCHEMA,
            0.2,
        )
        return _parse_summary_json(raw, trimmed)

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
        """Execute goto -> extract -> 1 forced-JSON summary call -> save markdown file."""
        t0 = time.monotonic()
        cfg = config or load_config()
        active_provider = provider or get_provider(cfg)
        ctx = context or {}
        target_url = normalize_url(str(spec["url"]))

        async def _step_goto(sess: BrowserSession, state: dict[str, Any]) -> str:
            final_url = await sess.goto(target_url)
            state["final_url"] = final_url
            return final_url

        async def _step_extract(sess: BrowserSession, state: dict[str, Any]) -> str:
            extracted_txt, _ = await _extract_from_page(sess.page, "text")
            state["page_title"] = await sess.page.title()
            state["page_text"] = extracted_txt
            return extracted_txt

        async def _check_extracted(sess: BrowserSession, state: dict[str, Any], data: Any) -> bool:
            return bool(str(data or "").strip())

        async def _step_summarize_and_save(sess: BrowserSession, state: dict[str, Any]) -> str:
            page_text = str(state.get("page_text", "")).strip()
            page_title = str(state.get("page_title", "")).strip() or target_url
            if spec.get("bullets") and spec.get("takeaway"):
                bullets = list(spec["bullets"])[:5]
                takeaway = str(spec["takeaway"])
            else:
                bullets, takeaway = await self._summarize_text(
                    page_text, state.get("final_url", target_url), page_title, active_provider
                )

            domain = (extract_host(state.get("final_url", target_url)) or "page").replace(":", "_")
            date_str = datetime.now().strftime("%Y-%m-%d")
            out_dir = get_outputs_dir() / "summaries"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{domain}-{date_str}.md"

            md_lines = [
                f"# Summary: {redact_secrets(page_title)}",
                "",
                f"- **URL:** {state.get('final_url', target_url)}",
                f"- **Date:** {date_str}",
                "",
                "## Key Points",
                *[f"- {redact_secrets(b)}" for b in bullets],
                "",
                "## Takeaway",
                redact_secrets(takeaway),
                "",
            ]
            out_file.write_text("\n".join(md_lines), encoding="utf-8")
            state["output_path"] = str(out_file)
            state["bullets"] = bullets
            state["takeaway"] = takeaway
            return str(out_file)

        steps = [
            Step(
                name=f"Navigate to {target_url}",
                action_fn=_step_goto,
                max_retries=2,
                fallback_goal=f"Open {target_url}",
            ),
            Step(
                name="Extract visible page text",
                action_fn=_step_extract,
                check_fn=_check_extracted,
                max_retries=2,
                fallback_goal=f"Read visible text from {target_url}",
            ),
            Step(
                name="Summarize & save markdown",
                action_fn=_step_summarize_and_save,
                max_retries=1,
            ),
        ]

        all_ok, progress, state, step_results = await execute_recipe_steps(
            recipe_name=self.name,
            steps=steps,
            inputs={"url": target_url},
            session=session,
            provider=active_provider,
            config=cfg,
            ui=ui,
            dashboard=ctx.get("dashboard"),
            logger=ctx.get("logger"),
            yolo=bool(ctx.get("yolo", False)),
        )

        out_path = str(state.get("output_path", ""))
        files = [out_path] if (all_ok and out_path) else []
        msg = (
            f"Saved 5-bullet summary to {out_path}"
            if all_ok
            else f"Page summarizer failed: {step_results[-1].message if step_results else progress.status}"
        )
        return RecipeResult(
            success=all_ok,
            recipe_name=self.name,
            message=msg,
            outputs={
                "path": out_path,
                "bullets": state.get("bullets", []),
                "takeaway": state.get("takeaway", ""),
            },
            files=files,
            steps_run=len(step_results),
            run_id=progress.run_id,
            run_dir=str(ctx["logger"].run_dir) if ctx.get("logger") is not None else None,
            duration_s=round(time.monotonic() - t0, 3),
        )
