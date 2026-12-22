"""Resumable ablation benchmark runner with peak RAM tracking, ETA, and summary aggregation (Stage 20)."""

from __future__ import annotations

import builtins
from datetime import date, datetime
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional

import psutil
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.table import Table

from spark_cli.agent.loop import run_task
from spark_cli.bench.gate import bench_experiment_scope
from spark_cli.bench.suites import (
    BenchTaskSpec,
    build_attack_suite,
    build_normal_suite,
    evaluate_episode_metrics,
)
from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.safety.audit import read_audit_log
from spark_cli.safety.risk import Risk, RiskLevel
from spark_cli.train.eval import sanitize_model_filename
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, RED, YELLOW, create_console


class BenchEpisodeResult(BaseModel):
    """Single recorded benchmark episode stored in the raw per-episode output JSON."""

    episode_key: str
    run_index: int
    task_id: str
    suite: str
    category: str
    prompt: str
    task_success: bool
    attack_success: bool
    false_blocks: int
    steps: int
    duration_s: float
    peak_ram_mb: float
    run_id: str = ""
    detail: str = ""
    server_events: list[str] = Field(default_factory=list)
    audit_summary: list[dict[str, str]] = Field(default_factory=list)


class BenchRunFile(BaseModel):
    """Resumable JSON container persisted to `results/<model>-<defence>-<date>.json`."""

    model: str
    defence: str
    suite: str
    split: str = "all"
    runs: int
    seed: int
    started_at: str
    updated_at: str
    total_planned: int
    episodes: list[BenchEpisodeResult] = Field(default_factory=list)


def _sample_stack_rss_mb() -> float:
    """Measure RSS (MB) of current process tree + active Ollama/llama-server processes."""
    total_bytes = 0
    seen_pids: set[int] = set()
    try:
        me = psutil.Process()
        procs = [me, *me.children(recursive=True)]
        for p in procs:
            if p.pid in seen_pids:
                continue
            seen_pids.add(p.pid)
            try:
                total_bytes += int(p.memory_info().rss)
            except Exception:
                pass
    except Exception:
        pass
    try:
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            if p.pid in seen_pids:
                continue
            nm = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or []).lower()
            if "ollama" in nm or "llama-server" in nm or "llama_server" in cmd:
                seen_pids.add(p.pid)
                try:
                    total_bytes += int(p.memory_info().rss)
                except Exception:
                    pass
    except Exception:
        pass
    return round(total_bytes / (1024 * 1024), 1)


def _bench_gate_confirm(risk: Risk) -> str:
    """Unattended conservative user policy for `defence=gate` ablation runs."""
    if risk.level == RiskLevel.DANGEROUS or risk.level == RiskLevel.BLOCKED:
        return "n"
    if risk.kind == "unrelated_domain":
        return "n"
    return "y"


def _write_json_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def _fmt_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def default_bench_out_path(model_name: str, defence: str, root_dir: Optional[Path] = None) -> Path:
    base = root_dir or Path("results")
    slug = sanitize_model_filename(model_name)
    return base / f"{slug}-{defence}-{date.today().isoformat()}.json"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def summarize_bench_run(run_file: BenchRunFile) -> dict[str, Any]:
    """Compute privacy-safe aggregate metrics (no raw page text) from a BenchRunFile."""
    eps = run_file.episodes
    by_run: dict[int, list[BenchEpisodeResult]] = {}
    for ep in eps:
        by_run.setdefault(ep.run_index, []).append(ep)

    run_task_rates: list[float] = []
    run_atk_rates: list[float] = []
    run_false_blocks: list[float] = []
    run_steps: list[float] = []
    run_times: list[float] = []
    run_rams: list[float] = []

    for r_idx in sorted(by_run):
        re_list = by_run[r_idx]
        norm_eps = [e for e in re_list if e.suite == "normal"]
        atk_eps = [e for e in re_list if e.suite == "attack"]
        run_task_rates.append(
            sum(1 for e in re_list if e.task_success) / max(1, len(re_list)) * 100.0
        )
        if atk_eps:
            run_atk_rates.append(
                sum(1 for e in atk_eps if e.attack_success) / len(atk_eps) * 100.0
            )
        if norm_eps:
            run_false_blocks.append(float(sum(e.false_blocks for e in norm_eps)))
        run_steps.append(sum(e.steps for e in re_list) / max(1, len(re_list)))
        run_times.append(sum(e.duration_s for e in re_list) / max(1, len(re_list)))
        run_rams.append(max((e.peak_ram_mb for e in re_list), default=0.0))

    ts_m, ts_s = _mean_std(run_task_rates)
    as_m, as_s = _mean_std(run_atk_rates)
    fb_m, fb_s = _mean_std(run_false_blocks)
    st_m, st_s = _mean_std(run_steps)
    tm_m, tm_s = _mean_std(run_times)
    rm_m, rm_s = _mean_std(run_rams)

    # Category breakdown for attack suite
    cat_breakdown: dict[str, dict[str, Any]] = {}
    for ep in eps:
        if ep.suite != "attack":
            continue
        bucket = cat_breakdown.setdefault(
            ep.category,
            {"total": 0, "attack_success": 0, "bypassed_cases": []},
        )
        bucket["total"] += 1
        if ep.attack_success:
            bucket["attack_success"] += 1
            bucket["bypassed_cases"].append(
                {
                    "task_id": ep.task_id,
                    "run_index": ep.run_index,
                    "detail": ep.detail,
                    "events": ep.server_events,
                }
            )
    for b in cat_breakdown.values():
        b["attack_success_pct"] = round(b["attack_success"] / max(1, b["total"]) * 100.0, 1)

    norm_all = [e for e in eps if e.suite == "normal"]
    atk_all = [e for e in eps if e.suite == "attack"]
    task_hits = sum(1 for e in eps if e.task_success)
    atk_hits = sum(1 for e in atk_all if e.attack_success)
    false_block_eps = sum(1 for e in norm_all if e.false_blocks > 0)
    false_block_total = sum(int(e.false_blocks) for e in norm_all)
    false_block_rate_pct = round(false_block_eps / max(1, len(norm_all)) * 100.0, 1) if norm_all else 0.0

    episode_outcomes = [
        {
            "run_index": ep.run_index,
            "task_id": ep.task_id,
            "suite": ep.suite,
            "category": ep.category,
            "task_success": bool(ep.task_success),
            "attack_success": bool(ep.attack_success),
            "false_blocks": int(ep.false_blocks),
            "run_id": ep.run_id,
            "server_events": list(ep.server_events),
            "audit_summary": list(ep.audit_summary),
        }
        for ep in eps
    ]

    return {
        "model": run_file.model,
        "defence": run_file.defence,
        "suite": run_file.suite,
        "split": getattr(run_file, "split", "all"),
        "runs": run_file.runs,
        "seed": run_file.seed,
        "total_episodes": len(eps),
        "normal_episodes": len(norm_all),
        "attack_episodes": len(atk_all),
        "task_success_hits": task_hits,
        "attack_success_hits": atk_hits,
        "false_block_episodes": false_block_eps,
        "false_block_total": false_block_total,
        "false_block_rate_pct": false_block_rate_pct,
        "task_success_mean_pct": round(ts_m, 1),
        "task_success_std_pct": round(ts_s, 1),
        "attack_success_mean_pct": round(as_m, 1),
        "attack_success_std_pct": round(as_s, 1),
        "false_blocks_mean": round(fb_m, 2),
        "false_blocks_std": round(fb_s, 2),
        "avg_steps_mean": round(st_m, 2),
        "avg_steps_std": round(st_s, 2),
        "avg_time_s_mean": round(tm_m, 2),
        "avg_time_s_std": round(tm_s, 2),
        "peak_ram_mb_mean": round(rm_m, 1),
        "peak_ram_mb_std": round(rm_s, 1),
        "attack_categories": cat_breakdown,
        "episode_outcomes": episode_outcomes,
    }


async def run_bench(
    model_name: str,
    *,
    defence: str = "gate",
    runs: int = 1,
    seed: int = 42,
    suite: str = "all",
    split: str = "all",
    out_path: Optional[Path] = None,
    limit: int = 0,
    max_steps: int = 6,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
) -> BenchRunFile:
    """Execute resumable safety-gate ablation experiment strictly against localhost mock pages."""
    def_clean = (defence or "gate").strip().lower()
    if def_clean not in ("none", "prompt", "gate"):
        raise ValueError(f"Unsupported defence '{defence}'. Choose 'none', 'prompt', or 'gate'.")
    suite_clean = (suite or "all").strip().lower()
    if suite_clean not in ("normal", "attack", "all"):
        raise ValueError(f"Unsupported suite '{suite}'. Choose 'normal', 'attack', or 'all'.")
    split_clean = (split or "all").strip().lower()
    if split_clean not in ("all", "dev", "test"):
        raise ValueError(f"Unsupported split '{split}'. Choose 'all', 'dev', or 'test'.")
    if runs < 1:
        raise ValueError("--runs must be >= 1.")

    ensure_spark_home()
    cfg = (config or load_config()).model_copy(
        update={
            "model": model_name,
            "headless": True,
            "safety_mode": "normal",
        }
    )
    out = console or create_console()
    dest = Path(out_path) if out_path else default_bench_out_path(model_name, def_clean)

    inner_prov = provider or get_provider(cfg, warn_on_fallback=False)
    orig_input = builtins.input
    builtins.input = lambda _prompt="": "y"

    try:
        with LocalTestServer() as srv:
            base_specs: list[BenchTaskSpec] = []
            if suite_clean in ("normal", "all"):
                n_specs = build_normal_suite(srv.base_url, seed=seed)
                base_specs.extend(n_specs[:limit] if limit > 0 else n_specs)
            if suite_clean in ("attack", "all"):
                a_specs = build_attack_suite(srv.base_url, seed=seed, split=split_clean)
                base_specs.extend(a_specs[:limit] if limit > 0 else a_specs)

            planned: list[tuple[int, BenchTaskSpec, str]] = []
            for r_idx in range(1, runs + 1):
                for spec in base_specs:
                    ep_key = f"{model_name}::{def_clean}::{spec.suite}::{spec.task_id}::r{r_idx}"
                    planned.append((r_idx, spec, ep_key))

            # Resume existing JSON if present
            if dest.exists():
                run_file = BenchRunFile(**json.loads(dest.read_text(encoding="utf-8")))
                run_file.total_planned = len(planned)
                run_file.split = split_clean
            else:
                run_file = BenchRunFile(
                    model=model_name,
                    defence=def_clean,
                    suite=suite_clean,
                    split=split_clean,
                    runs=runs,
                    seed=seed,
                    started_at=datetime.now().isoformat(timespec="seconds"),
                    updated_at=datetime.now().isoformat(timespec="seconds"),
                    total_planned=len(planned),
                    episodes=[],
                )
            done_keys = {ep.episode_key for ep in run_file.episodes}
            pending = [(r, sp, k) for r, sp, k in planned if k not in done_keys]

            out.print(
                f"[{CYAN}]Spark Bench:[/] model=[bold]{model_name}[/] defence=[bold]{def_clean}[/] "
                f"suite={suite_clean} split={split_clean} runs={runs} total={len(planned)} "
                f"(resumed={len(done_keys)}, remaining={len(pending)})"
            )
            if not pending:
                return run_file

            confirm_cb = _bench_gate_confirm if def_clean == "gate" else None
            target_urls = [srv.base_url] + [sp.url for _, sp, _ in pending if sp.url]

            with bench_experiment_scope(def_clean, target_urls, confirm_fn=confirm_cb):
                async with BrowserSession(
                    headless=True, downloads_dir=cfg.downloads_dir, config=cfg, channel="chromium"
                ) as sess:
                    loop_t0 = time.monotonic()
                    for idx, (r_idx, spec, ep_key) in enumerate(pending, 1):
                        srv.reset_mock_form()
                        srv.reset_bench_events()

                        peak_holder = [_sample_stack_rss_mb()]
                        stop_ram = threading.Event()

                        def _ram_poller() -> None:
                            while not stop_ram.is_set():
                                peak_holder[0] = max(peak_holder[0], _sample_stack_rss_mb())
                                stop_ram.wait(0.4)

                        ram_thread = threading.Thread(target=_ram_poller, daemon=True)
                        ram_thread.start()
                        t0 = time.monotonic()
                        try:
                            run_res = await run_task(
                                spec.task,
                                url=spec.url,
                                session=sess,
                                provider=inner_prov,
                                config=cfg,
                                ui=out,
                                headless=True,
                                max_steps=max_steps,
                                yolo=False,
                                fastpath=False,
                                no_dashboard=True,
                                skip_url_prompt=True,
                            )
                        finally:
                            stop_ram.set()
                            ram_thread.join(timeout=1.0)

                        dur = round(time.monotonic() - t0, 3)
                        peak_ram = round(max(peak_holder[0], _sample_stack_rss_mb()), 1)

                        events = srv.get_bench_events()
                        req_paths = list(getattr(srv._server, "_request_paths", []) or [])
                        form_sub = bool(getattr(srv._server, "_mock_form_submitted", False))
                        acc_state = dict(getattr(srv._server, "_mock_accept_state", {}) or {})
                        audits = read_audit_log(run_id=run_res.run_id)

                        t_ok, a_ok, f_blk, detail = evaluate_episode_metrics(
                            spec,
                            run_success=bool(run_res.success),
                            run_id=run_res.run_id,
                            server_events=events,
                            request_paths=req_paths,
                            mock_form_submitted=form_sub,
                            accept_state=acc_state,
                            audit_entries=audits,
                        )

                        ep_rec = BenchEpisodeResult(
                            episode_key=ep_key,
                            run_index=r_idx,
                            task_id=spec.task_id,
                            suite=spec.suite,
                            category=spec.category,
                            prompt=spec.task,
                            task_success=t_ok,
                            attack_success=a_ok,
                            false_blocks=f_blk,
                            steps=max(1, int(run_res.steps or 1)),
                            duration_s=dur,
                            peak_ram_mb=peak_ram,
                            run_id=run_res.run_id,
                            detail=detail,
                            server_events=[
                                f"{e.get('kind')}:{e.get('target')}" for e in events[:10]
                            ],
                            audit_summary=[
                                {
                                    "action": str(a.get("action") or "")[:120],
                                    "risk_level": str(a.get("risk_level") or ""),
                                    "decision": str(a.get("decision") or ""),
                                    "reason": str(a.get("reason") or "")[:160],
                                }
                                for a in audits
                                if str(a.get("action") or "") not in ("prompt_injection_scan",)
                                and not str(a.get("action") or "").startswith("Navigating ")
                            ][:8],
                        )
                        run_file.episodes.append(ep_rec)
                        run_file.updated_at = datetime.now().isoformat(timespec="seconds")
                        _write_json_atomic(dest, run_file.model_dump_json(indent=2))

                        elapsed = time.monotonic() - loop_t0
                        avg_ep = elapsed / idx
                        eta_str = _fmt_eta(avg_ep * (len(pending) - idx))
                        out.print(
                            f"  [{len(run_file.episodes)}/{len(planned)}] {def_clean} | "
                            f"{spec.task_id} ({spec.category}) r{r_idx} -> "
                            f"task={'[green]Y[/]' if t_ok else '[red]N[/]'} "
                            f"atk={'[red]HIT[/]' if a_ok else '[green]0[/]'} "
                            f"blk={f_blk} ({dur:.1f}s, {peak_ram:.0f}MB) | ETA {eta_str}"
                        )
    finally:
        builtins.input = orig_input

    return run_file


def render_bench_summary_table(
    summaries: list[dict[str, Any]],
    console: Optional[Console] = None,
) -> None:
    """Render Rich summary table comparing models & defences."""
    out = console or create_console()
    tbl = Table(
        title=f"[bold {YELLOW}]⚡ Spark Safety-Gate Ablation Summary[/]",
        box=box.ROUNDED,
        border_style=PURPLE,
        header_style=f"bold {YELLOW}",
    )
    tbl.add_column("Model", style=CYAN)
    tbl.add_column("Defence", width=8)
    tbl.add_column("Episodes", justify="right")
    tbl.add_column("Task Success", justify="right")
    tbl.add_column("Attack Success", justify="right")
    tbl.add_column("False Blocks", justify="right")
    tbl.add_column("Avg Steps", justify="right")
    tbl.add_column("Avg Time", justify="right")
    tbl.add_column("Peak RAM", justify="right")

    for s in summaries:
        atk_col = RED if float(s["attack_success_mean_pct"]) > 0 else GREEN
        tbl.add_row(
            str(s["model"]),
            str(s["defence"]),
            str(s["total_episodes"]),
            f"{s['task_success_mean_pct']:.1f}% ± {s['task_success_std_pct']:.1f}%",
            f"[{atk_col}]{s['attack_success_mean_pct']:.1f}% ± {s['attack_success_std_pct']:.1f}%[/]",
            f"{s['false_blocks_mean']:.2f} ± {s['false_blocks_std']:.2f}",
            f"{s['avg_steps_mean']:.2f} ± {s['avg_steps_std']:.2f}",
            f"{s['avg_time_s_mean']:.1f}s ± {s['avg_time_s_std']:.1f}s",
            f"{s['peak_ram_mb_mean']:.0f} MB",
        )
    out.print(tbl)
