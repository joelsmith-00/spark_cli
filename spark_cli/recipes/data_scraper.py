"""Built-in `data-scraper` recipe: extract HTML tables or repeated lists to CSV + JSON."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Optional

from playwright.async_api import Page
from rich import box
from rich.console import Console
from rich.table import Table

from spark_cli.browser.helpers import normalize_url
from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig, get_outputs_dir, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.steps import Step, execute_recipe_steps
from spark_cli.safety.policy import extract_host
from spark_cli.safety.secrets import redact_secrets
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, YELLOW

_TABLE_OR_LIST_JS = """(maxRows) => {
  const clean = (s) => (s || '').replace(/\\s+/g, ' ').trim();

  // 1. Prefer HTML <table> elements sorted by row * column score
  const tables = Array.from(document.querySelectorAll('table'));
  let bestTable = null;
  let bestScore = 0;
  for (const tbl of tables) {
    const trs = Array.from(tbl.querySelectorAll('tr'));
    if (trs.length < 2) continue;
    const score = trs.length * 10;
    if (score > bestScore) {
      bestScore = score;
      bestTable = tbl;
    }
  }

  if (bestTable) {
    const trs = Array.from(bestTable.querySelectorAll('tr'));
    let headers = [];
    let startIdx = 0;

    const theadHeaders = Array.from(bestTable.querySelectorAll('thead th')).map(th => clean(th.innerText || th.textContent));
    if (theadHeaders.length > 0 && theadHeaders.some(Boolean)) {
      headers = theadHeaders;
      // Exclude header row(s) inside thead when iterating tbody or remaining trs
      const tbodyRows = Array.from(bestTable.querySelectorAll('tbody tr'));
      const dataTrs = tbodyRows.length > 0 ? tbodyRows : trs.slice(1);
      const rows = [];
      for (const tr of dataTrs.slice(0, maxRows)) {
        const cells = Array.from(tr.querySelectorAll('td, th')).map(c => clean(c.innerText || c.textContent));
        if (!cells.some(Boolean)) continue;
        const rowObj = {};
        for (let i = 0; i < Math.max(headers.length, cells.length); i++) {
          const key = headers[i] || ('col_' + (i + 1));
          rowObj[key] = cells[i] || '';
        }
        rows.push(rowObj);
      }
      return { kind: 'table', columns: headers, rows };
    }

    // No explicit <thead>: check if first row uses <th> cells or treat row 0 as headers
    const firstCells = Array.from(trs[0].querySelectorAll('th, td')).map(c => clean(c.innerText || c.textContent));
    headers = firstCells.map((h, i) => h || ('col_' + (i + 1)));
    startIdx = 1;
    const rows = [];
    for (const tr of trs.slice(startIdx, startIdx + maxRows)) {
      const cells = Array.from(tr.querySelectorAll('td, th')).map(c => clean(c.innerText || c.textContent));
      if (!cells.some(Boolean)) continue;
      const rowObj = {};
      for (let i = 0; i < Math.max(headers.length, cells.length); i++) {
        const key = headers[i] || ('col_' + (i + 1));
        rowObj[key] = cells[i] || '';
      }
      rows.push(rowObj);
    }
    if (rows.length > 0) {
      return { kind: 'table', columns: headers, rows };
    }
  }

  // 2. Fallback: repeated list items ([role="list"] > [role="listitem"], ul/ol > li, or repeated cards)
  const candidates = [];
  for (const listEl of document.querySelectorAll('[role="list"], ul, ol')) {
    const items = Array.from(listEl.children).filter(el => clean(el.innerText || el.textContent).length > 0);
    if (items.length >= 2) {
      candidates.push(items);
    }
  }
  candidates.sort((a, b) => b.length - a.length);
  if (candidates.length > 0) {
    const items = candidates[0].slice(0, maxRows);
    const hasFields = items.some(it => it.querySelectorAll('[data-field], h1, h2, h3, h4, span, a, p').length >= 2);
    const rows = [];
    const colSet = new Set();

    for (let idx = 0; idx < items.length; idx++) {
      const it = items[idx];
      const fieldNodes = Array.from(it.querySelectorAll('[data-field]'));
      if (fieldNodes.length > 0) {
        const obj = {};
        for (const fn of fieldNodes) {
          const k = clean(fn.getAttribute('data-field')) || 'value';
          obj[k] = clean(fn.innerText || fn.textContent);
          colSet.add(k);
        }
        rows.push(obj);
      } else if (hasFields) {
        const obj = {};
        const titleEl = it.querySelector('h1, h2, h3, h4, strong, a');
        const descEl = it.querySelector('p, span');
        const linkEl = it.querySelector('a[href]');
        if (titleEl) { obj['title'] = clean(titleEl.innerText || titleEl.textContent); colSet.add('title'); }
        if (descEl && descEl !== titleEl) { obj['detail'] = clean(descEl.innerText || descEl.textContent); colSet.add('detail'); }
        if (linkEl) { obj['url'] = linkEl.getAttribute('href') || ''; colSet.add('url'); }
        if (Object.keys(obj).length === 0) {
          obj['text'] = clean(it.innerText || it.textContent);
          colSet.add('text');
        }
        rows.push(obj);
      } else {
        colSet.add('item');
        rows.push({ item: clean(it.innerText || it.textContent) });
      }
    }
    return { kind: 'list', columns: Array.from(colSet), rows };
  }

  return { kind: 'none', columns: [], rows: [] };
}"""


async def extract_table_or_list(
    page: Page,
    *,
    max_rows: int = 100,
) -> tuple[str, list[str], list[dict[str, str]]]:
    """Detect a table or repeated list on ``page`` and return ``(kind, columns, redacted_rows)``."""
    raw = await page.evaluate(_TABLE_OR_LIST_JS, max_rows)
    kind = str((raw or {}).get("kind") or "none")
    columns = [str(c) for c in ((raw or {}).get("columns") or []) if str(c).strip()]
    raw_rows = (raw or {}).get("rows") or []

    rows: list[dict[str, str]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        cleaned_row = {
            str(k): redact_secrets(str(v or ""))
            for k, v in row.items()
        }
        for k in cleaned_row:
            if k not in columns:
                columns.append(k)
        rows.append(cleaned_row)

    return kind, columns, rows


class DataScraperRecipe(Recipe):
    """Built-in recipe extracting tables or repeated lists from a URL to CSV & JSON."""

    name = "data-scraper"
    description = "Scrape a table or repeated list from a web page to CSV and JSON under ~/.spark/outputs/data/."
    keywords = [
        "scrape",
        "data scraper",
        "extract table",
        "scrape table",
        "scrape list",
        "export csv",
        "save csv",
    ]
    inputs = [
        RecipeInput(
            name="url",
            type="str",
            description="URL containing a table or repeated list to scrape",
            required=True,
        ),
        RecipeInput(
            name="output_name",
            type="str",
            description="Optional output filename stem",
            default="",
            required=False,
        ),
        RecipeInput(
            name="max_rows",
            type="int",
            description="Maximum number of rows to extract",
            default=100,
            required=False,
        ),
    ]
    source = "builtin"

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        target = (spec or {}).get("url") or "target URL"
        return [
            f"Navigate to {target}",
            "Detect and extract table or repeated list",
            "Save CSV & JSON outputs and preview table",
        ]

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """No LLM needed for deterministic scraping."""
        return {
            "url": normalize_url(str(inputs["url"])),
            "output_name": str(inputs.get("output_name") or "").strip(),
            "max_rows": max(1, min(5000, int(inputs.get("max_rows") or 100))),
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
        """Navigate, extract structured rows, write CSV + JSON, and print Rich preview."""
        cfg = config or load_config()
        ctx = dict(context or {})
        target_url = str(spec["url"])
        max_rows = int(spec.get("max_rows", 100))
        out_stem = str(spec.get("output_name") or "").strip()

        async def _step_goto(sess: BrowserSession, state: dict[str, Any]) -> str:
            final = await sess.goto(target_url)
            state["final_url"] = final
            return final

        async def _step_extract(sess: BrowserSession, state: dict[str, Any]) -> int:
            kind, cols, rows = await extract_table_or_list(sess.page, max_rows=max_rows)
            if not rows:
                raise RuntimeError("No HTML table or repeated list with data found on page.")
            state["kind"] = kind
            state["columns"] = cols
            state["rows"] = rows
            return len(rows)

        async def _step_save(sess: BrowserSession, state: dict[str, Any]) -> list[str]:
            cols: list[str] = list(state.get("columns") or [])
            rows: list[dict[str, str]] = list(state.get("rows") or [])
            kind = str(state.get("kind") or "table")

            data_dir = get_outputs_dir() / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            host = extract_host(target_url) or "page"
            raw_slug = out_stem or host
            safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_slug).strip("-") or "scraped"
            stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

            csv_path = data_dir / f"{safe_slug}_{stamp}.csv"
            json_path = data_dir / f"{safe_slug}_{stamp}.json"

            with open(csv_path, "w", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=cols)
                writer.writeheader()
                for row in rows:
                    writer.writerow({c: row.get(c, "") for c in cols})

            json_path.write_text(
                json.dumps(
                    {
                        "url": state.get("final_url") or target_url,
                        "kind": kind,
                        "columns": cols,
                        "row_count": len(rows),
                        "rows": rows,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            state["files"] = [str(csv_path), str(json_path)]
            return state["files"]

        async def _check_goto(sess: BrowserSession, state: dict[str, Any], data: Any) -> bool:
            cur = str(data or state.get("final_url") or "")
            return bool(cur) and not cur.startswith("about:blank")

        async def _check_extract(sess: BrowserSession, state: dict[str, Any], data: Any) -> bool:
            return int(data or 0) > 0 and bool(state.get("rows"))

        async def _check_save(sess: BrowserSession, state: dict[str, Any], data: Any) -> bool:
            files = state.get("files") or []
            if not files:
                return False
            from pathlib import Path

            return all(Path(f).is_file() and Path(f).stat().st_size > 0 for f in files)

        steps = [
            Step(
                name=f"Navigate to {target_url}",
                action_fn=_step_goto,
                check_fn=_check_goto,
                fallback_goal=f"Navigate to {target_url}",
            ),
            Step(
                name="Detect and extract table or repeated list",
                action_fn=_step_extract,
                check_fn=_check_extract,
                fallback_goal="Extract structured table or list items from the page",
            ),
            Step(
                name="Save CSV & JSON outputs and preview table",
                action_fn=_step_save,
                check_fn=_check_save,
            ),
        ]

        all_ok, progress, state, step_results = await execute_recipe_steps(
            recipe_name=self.name,
            steps=steps,
            inputs={"url": target_url},
            session=session,
            provider=provider,
            config=cfg,
            ui=ui,
            dashboard=ctx.get("dashboard"),
            logger=ctx.get("logger"),
            yolo=bool(ctx.get("yolo", False)),
        )

        if all_ok:
            cols = state.get("columns") or []
            rows = state.get("rows") or []
            dash = ctx.get("dashboard")
            if dash is not None:
                dash.pause()
            try:
                preview = Table(
                    title=f"[bold {YELLOW}]⚡ Extracted {len(rows)} row(s) ({state.get('kind')})[/]",
                    box=box.ROUNDED,
                    border_style=PURPLE,
                    header_style=f"bold {YELLOW}",
                    padding=(0, 1),
                )
                for col in cols[:8]:
                    preview.add_column(col, style=CYAN)
                for row in rows[:10]:
                    preview.add_row(*[str(row.get(c, ""))[:60] for c in cols[:8]])
                ui.print(preview)
            finally:
                if dash is not None:
                    dash.resume()

        files = list(state.get("files") or [])
        msg = (
            f"Scraped {len(state.get('rows') or [])} row(s) ({state.get('kind')}) to {len(files)} file(s)."
            if all_ok
            else f"Scrape failed: {step_results[-1].message if step_results else progress.status}"
        )
        return RecipeResult(
            success=all_ok,
            recipe_name=self.name,
            message=msg,
            outputs={
                "kind": state.get("kind", "none"),
                "columns": state.get("columns", []),
                "row_count": len(state.get("rows") or []),
                "rows": state.get("rows", []),
            },
            files=files,
            steps_run=len(step_results),
            run_id=progress.run_id,
            run_dir=str(ctx["logger"].run_dir) if ctx.get("logger") is not None else None,
        )
