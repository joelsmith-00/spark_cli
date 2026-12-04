"""Batch task parser, preview confirmation, and JobQueue-backed execution."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console
from rich.table import Table

from spark_cli.agent.loop import run_task
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers import BaseProvider, get_provider
from spark_cli.queue.engine import (
    Job,
    JobQueue,
    create_queue,
    load_queue,
    register_queue_handler,
    run_queue,
    save_queue,
)
from spark_cli.recipes.registry import get_recipe_by_name
from spark_cli.recipes.runner import run_recipe, try_route_and_run_recipe
from spark_cli.safety.paths import check_path
from spark_cli.ui.dashboard import SparkDashboard
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console


def parse_col_map(raw_maps: Optional[list[str]]) -> dict[str, str]:
    """Parse ``--map key=column`` entries (comma-separated or repeated)."""
    mapping: dict[str, str] = {}
    if not raw_maps:
        return mapping
    for entry in raw_maps:
        for part in str(entry).split(","):
            piece = part.strip()
            if not piece:
                continue
            if "=" not in piece:
                raise ValueError(
                    f"Invalid --map '{piece}'. Expected 'target=csv_column'."
                )
            k, v = piece.split("=", 1)
            k_clean = k.strip()
            v_clean = v.strip()
            if not k_clean or not v_clean:
                raise ValueError(f"Invalid --map '{piece}'. Empty key or column.")
            mapping[k_clean] = v_clean
    return mapping


def _split_url_and_task(line: str) -> tuple[Optional[str], str]:
    parts = line.strip().split(maxsplit=1)
    if not parts:
        return None, ""
    first = parts[0]
    if first.startswith(("http://", "https://")):
        rest = parts[1].strip() if len(parts) > 1 else ""
        if not rest:
            return first, f"Open and summarize {first}"
        return first, rest
    return None, line.strip()


def parse_batch_tasks(
    file_path: Path | str,
    *,
    col_map: Optional[dict[str, str]] = None,
    recipe_name: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Parse tasks from a ``.txt`` or ``.csv`` file after checking path safety."""
    raw_path = Path(file_path).expanduser()
    safe_path = check_path(
        raw_path,
        mode="read",
        extra_allowed_roots=[raw_path.resolve().parent],
    )
    if not safe_path.exists():
        raise FileNotFoundError(f"Batch file not found: {safe_path}")
    if not safe_path.is_file():
        raise ValueError(f"Batch path is not a file: {safe_path}")

    suffix = safe_path.suffix.lower()
    mapping = col_map or {}
    items: list[dict[str, Any]] = []

    if suffix == ".csv":
        with open(safe_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, 1):
                clean_row = {str(k).strip(): (v or "").strip() for k, v in row.items() if k is not None}
                if not any(clean_row.values()):
                    continue

                mapped: dict[str, str] = dict(clean_row)
                for target_k, source_col in mapping.items():
                    if source_col in clean_row:
                        mapped[target_k] = clean_row[source_col]

                row_recipe = recipe_name or mapped.get("recipe") or None
                url_val = mapped.get("url") or None
                task_val = mapped.get("task") or ""
                if not task_val and row_recipe:
                    task_val = f"Run recipe {row_recipe} for row {idx}"
                elif not task_val:
                    pairs = ", ".join(f"{k}={v}" for k, v in mapped.items() if v)
                    task_val = f"Complete task: {pairs}"

                # Enforce strict allowlist on any local file/path payload fields
                for pkey in ("file", "path", "video", "document"):
                    pval = mapped.get(pkey)
                    if pval and not pval.startswith(("http://", "https://")):
                        check_path(pval, mode="read")

                items.append(
                    {
                        "index": idx,
                        "task": task_val,
                        "url": url_val,
                        "recipe": row_recipe,
                        "inputs": mapped,
                    }
                )
    else:
        lines = safe_path.read_text(encoding="utf-8").splitlines()
        idx = 0
        for raw in lines:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            idx += 1
            url_val, task_val = _split_url_and_task(stripped)
            items.append(
                {
                    "index": idx,
                    "task": task_val,
                    "url": url_val,
                    "recipe": recipe_name,
                    "inputs": {"task": task_val, **({"url": url_val} if url_val else {})},
                }
            )

    if not items:
        raise ValueError(f"No valid tasks found in '{safe_path}'.")
    return items


def preview_batch_table(items: list[dict[str, Any]], console: Console) -> None:
    """Display a Rich preview table of parsed batch tasks before execution."""
    table = Table(
        title=f"[bold {YELLOW}]⚡ Batch Preview ({len(items)} task(s))[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", style=f"bold {CYAN}", width=4)
    table.add_column("Route", style=YELLOW, width=14)
    table.add_column("Task / Description")
    table.add_column("URL", style=CYAN)
    table.add_column("Inputs")

    for idx, it in enumerate(items, 1):
        route_label = f"recipe:{it['recipe']}" if it.get("recipe") else "auto/agent"
        extra_inputs = {
            k: v
            for k, v in (it.get("inputs") or {}).items()
            if k not in ("task", "url", "recipe") and v
        }
        table.add_row(
            str(idx),
            route_label,
            str(it.get("task", ""))[:50],
            str(it.get("url") or "-")[:40],
            ", ".join(f"{k}={v}" for k, v in list(extra_inputs.items())[:3])[:40] or "-",
        )
    console.print(table)


def render_batch_summary(queue: JobQueue, console: Console) -> None:
    """Display final batch summary table."""
    table = Table(
        title=f"[bold {YELLOW}]⚡ Batch Summary ({queue.queue_id} · {queue.status})[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
    )
    table.add_column("#", justify="right", style=f"bold {CYAN}", width=4)
    table.add_column("Job ID", style=CYAN, no_wrap=True)
    table.add_column("Status", width=10)
    table.add_column("Run ID", style="dim", no_wrap=True)
    table.add_column("Time", justify="right", width=7)
    table.add_column("Result / Error")

    for idx, job in enumerate(queue.jobs, 1):
        st = job.status
        if st == "done":
            st_fmt = f"[{GREEN}]✔ done[/]"
        elif st == "failed":
            st_fmt = f"[{RED}]✘ failed[/]"
        else:
            st_fmt = f"[{YELLOW}]{st}[/]"
        res = job.result or {}
        run_id_val = str(res.get("run_id") or "-")
        msg = str(res.get("message") or job.error or "")[:60]
        table.add_row(
            str(idx),
            job.id,
            st_fmt,
            run_id_val,
            f"{float(job.duration_s or 0.0):.1f}s",
            msg,
        )
    console.print(table)


async def _execute_batch_queue(
    queue: JobQueue,
    *,
    headless: Optional[bool] = None,
    no_dashboard: bool = False,
    yolo: bool = False,
    max_steps: Optional[int] = None,
    no_recipe: bool = False,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
) -> JobQueue:
    cfg = config or load_config()
    out_console = console or create_console()
    eff_no_recipe = no_recipe or bool(queue.meta.get("no_recipe", False))
    eff_max_steps = max_steps if max_steps is not None else queue.meta.get("max_steps")
    provider_cache: list[BaseProvider] = [provider] if provider is not None else []

    def _get_active_provider() -> BaseProvider:
        if not provider_cache:
            provider_cache.append(get_provider(cfg))
        return provider_cache[0]

    async def _worker(job: Job, _queue: JobQueue) -> dict[str, Any]:
        payload = job.payload
        task = str(payload.get("task") or "")
        url = payload.get("url") or None
        explicit_recipe = payload.get("recipe") or None
        raw_inputs = dict(payload.get("inputs") or {})

        if explicit_recipe:
            rec = get_recipe_by_name(str(explicit_recipe))
            if rec is None:
                raise RuntimeError(f"Unknown batch recipe '{explicit_recipe}'.")
            res = await run_recipe(
                rec,
                raw_inputs,
                provider=_get_active_provider(),
                config=cfg,
                ui=out_console,
                headless=headless,
                yolo=yolo,
                no_dashboard=True,
            )
            if not res.success:
                raise RuntimeError(f"{res.message} (run_id={res.run_id})")
            return {
                "run_id": res.run_id,
                "message": res.message,
                "outputs": res.outputs,
            }

        if not eff_no_recipe:
            recipe_res = await try_route_and_run_recipe(
                task,
                url,
                provider=_get_active_provider(),
                config=cfg,
                console=out_console,
                headless=headless,
                yolo=yolo,
                yes=True,
                no_dashboard=True,
            )
            if recipe_res is not None:
                if not recipe_res.success:
                    raise RuntimeError(f"{recipe_res.message} (run_id={recipe_res.run_id})")
                return {
                    "run_id": recipe_res.run_id,
                    "message": recipe_res.message,
                    "outputs": recipe_res.outputs,
                }

        run_res = await run_task(
            task=task,
            url=url,
            provider=provider,
            config=cfg,
            ui=out_console,
            headless=headless,
            max_steps=eff_max_steps,
            yolo=yolo,
            no_dashboard=True,
        )
        if not run_res.success:
            raise RuntimeError(f"{run_res.result_text} (run_id={run_res.run_id})")
        return {
            "run_id": run_res.run_id,
            "message": run_res.result_text,
            "final_url": run_res.final_url,
        }

    dashboard: Optional[SparkDashboard] = None
    if not no_dashboard:
        dashboard = SparkDashboard(
            task=f"Batch: {queue.name or queue.queue_id}",
            max_steps=max(1, len(queue.jobs)),
            model=cfg.model,
            safety_mode="yolo" if yolo else cfg.safety_mode,
            console=out_console,
            no_dashboard=no_dashboard,
        )
        if dashboard.use_live:
            dashboard.start()

    try:
        final_q = await run_queue(queue.queue_id, _worker, dashboard=dashboard)
    finally:
        if dashboard is not None:
            dashboard.stop()

    render_batch_summary(final_q, out_console)
    if cfg.auto_report:
        try:
            from spark_cli.reports.html import generate_batch_report

            generate_batch_report(final_q.queue_id)
        except Exception:
            pass
    try:
        from spark_cli.notify import maybe_notify_completion

        counts = final_q.counts()
        maybe_notify_completion(
            f"Batch {final_q.name or final_q.queue_id}",
            success=(final_q.status == "completed" and counts["failed"] == 0),
            duration_s=sum(float(j.duration_s or 0.0) for j in final_q.jobs),
            message=f"done={counts['done']}, failed={counts['failed']}, skipped={counts['skipped']}",
            force=True,
        )
    except Exception:
        pass
    return final_q


async def resume_batch_queue(
    queue_id: str,
    *,
    headless: Optional[bool] = None,
    no_dashboard: bool = False,
    yolo: bool = False,
    ui: Optional[Console] = None,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
) -> JobQueue:
    """Resume a persisted batch queue cleanly."""
    queue = load_queue(queue_id)
    if queue.status == "stopped":
        queue.consecutive_failures = 0
        queue.stop_reason = None
        queue.status = "pending"
        save_queue(queue)
    return await _execute_batch_queue(
        queue,
        headless=headless,
        no_dashboard=no_dashboard,
        yolo=yolo,
        config=config,
        provider=provider,
        console=ui,
    )


async def run_batch(
    file_path: Path | str,
    *,
    yes: bool = False,
    stop_on_error: bool = False,
    col_map: Optional[dict[str, str]] = None,
    recipe_name: Optional[str] = None,
    headless: Optional[bool] = None,
    yolo: bool = False,
    max_steps: Optional[int] = None,
    no_dashboard: bool = False,
    no_recipe: bool = False,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> JobQueue:
    """Parse batch tasks, preview & confirm, enqueue, and run with JobQueue."""
    out_console = console or create_console()
    items = parse_batch_tasks(file_path, col_map=col_map, recipe_name=recipe_name)
    preview_batch_table(items, out_console)

    if not yes:
        prompt_call = input_fn or input
        try:
            answer = prompt_call(f"Start batch of {len(items)} task(s)? [y/N]: ")
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        if answer.strip().lower() not in ("y", "yes"):
            out_console.print(f"[{YELLOW}]Batch cancelled by user.[/]")
            return JobQueue(
                queue_id="cancelled",
                name=Path(file_path).name,
                kind="batch",
                status="cancelled",
                stop_reason="Cancelled before start",
            )

    jobs = [
        Job(
            id=f"batch_{it['index']:03d}",
            kind="batch",
            payload=it,
            max_retries=0,
        )
        for it in items
    ]
    queue = create_queue(
        jobs,
        name=Path(file_path).name,
        kind="batch",
        max_retries=0,
        stop_after_consecutive_failures=1 if stop_on_error else 999999,
        meta={
            "item_label": "task",
            "stop_on_error": stop_on_error,
            "no_recipe": no_recipe,
            "max_steps": max_steps,
        },
    )
    out_console.print(
        f"[{CYAN}]Created batch queue:[/] [bold]{queue.queue_id}[/] "
        f"(resume with: [cyan]spark batch resume {queue.queue_id}[/cyan])"
    )
    return await _execute_batch_queue(
        queue,
        headless=headless,
        no_dashboard=no_dashboard,
        yolo=yolo,
        max_steps=max_steps,
        no_recipe=no_recipe,
        config=config,
        provider=provider,
        console=out_console,
    )


register_queue_handler("batch", resume_batch_queue)
