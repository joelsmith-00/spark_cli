"""Report loader/printer for `spark bench report` (extended with Markdown & charts in 20C)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from rich.console import Console

from spark_cli.bench.harness import (
    BenchRunFile,
    render_bench_summary_table,
    summarize_bench_run,
)
from spark_cli.ui.theme import YELLOW, create_console


def load_bench_summaries(paths: list[Path]) -> list[dict[str, Any]]:
    """Load summaries from raw BenchRunFile JSONs or pre-aggregated summary JSONs."""
    summaries: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "episodes" in data:
            rf = BenchRunFile(**data)
            summaries.append(summarize_bench_run(rf))
        elif isinstance(data, dict) and "task_success_mean_pct" in data:
            summaries.append(data)
    return summaries


def run_bench_report(
    input_dir: Path,
    *,
    console: Optional[Console] = None,
) -> list[dict[str, Any]]:
    """Load all benchmark JSON files in *input_dir* and print summary table."""
    out = console or create_console()
    files = sorted(input_dir.glob("*.json")) if input_dir.exists() else []
    summaries = load_bench_summaries(files)
    if not summaries:
        out.print(f"[{YELLOW}]No benchmark JSON files found in {input_dir}.[/]")
        return []
    render_bench_summary_table(summaries, console=out)
    return summaries
