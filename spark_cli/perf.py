"""Latency benchmarking command (`spark perf` / `/perf`) saving results to ~/.spark/perf.json."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

import httpx
from prompt_toolkit.document import Document
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import SparkConfig, get_spark_home, load_config
from spark_cli.ui.theme import BLUE, CYAN, DIM_GRAY, GREEN, ORANGE, RED, YELLOW, create_console

FIXED_BENCH_PROMPT = "Reply with the single word: OK."


class PerfMetric(BaseModel):
    """One measured timing or throughput metric with optional delta vs previous run."""

    key: str
    label: str
    unit: str = "ms"
    value: Optional[float] = None
    delta: Optional[float] = None
    note: str = ""


class PerfReport(BaseModel):
    """Full performance benchmark report stored at ``~/.spark/perf.json``."""

    measured_at: str
    model: str
    metrics: list[PerfMetric] = Field(default_factory=list)
    cpu_note: str = (
        "Note: On a CPU-only machine with ~6 GB RAM, a 3B local model typically generates "
        "only ~3-10 tokens/s, so each LLM step can take several seconds regardless of Spark's UI code."
    )


def get_perf_json_path() -> Path:
    """Return path to ``~/.spark/perf.json``."""
    return get_spark_home() / "perf.json"


def load_previous_perf() -> dict[str, float]:
    """Load previous numeric metric values from ``~/.spark/perf.json``."""
    path = get_perf_json_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        latest = data.get("latest")
        if isinstance(latest, dict) and isinstance(latest.get("values"), dict):
            return {
                str(k): float(v)
                for k, v in latest["values"].items()
                if isinstance(v, (int, float))
            }
    except Exception:
        pass
    return {}


def save_perf_report(report: PerfReport) -> None:
    """Persist latest perf measurement alongside previous baseline in ``~/.spark/perf.json``."""
    path = get_perf_json_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    values = {m.key: m.value for m in report.metrics if m.value is not None}
    payload = {
        "previous": existing.get("latest"),
        "latest": {
            "measured_at": report.measured_at,
            "model": report.model,
            "values": values,
            "metrics": [m.model_dump() for m in report.metrics],
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _measure_process_to_prompt_ms() -> float:
    """Measure subprocess startup from Python launch to InteractiveSession ready (non-blocking UI)."""
    code = (
        "from io import StringIO; from rich.console import Console; "
        "import spark_cli.main; "
        "from spark_cli.ui.welcome import build_welcome_panel; "
        "from spark_cli.ui.session import InteractiveSession; "
        "con = Console(file=StringIO(), width=100, no_color=True); "
        "con.print(build_welcome_panel(width=100, non_blocking=True)); "
        "s = InteractiveSession(console=con); "
        "s._toolbar_cache.stop()"
    )
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", code], capture_output=True, check=True, timeout=15)
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _measure_welcome_ms(cfg: SparkConfig) -> float:
    from spark_cli.ui.welcome import build_welcome_panel

    buf = StringIO()
    con = Console(file=buf, width=100, no_color=True)
    t0 = time.perf_counter()
    con.print(build_welcome_panel(config=cfg, width=100, non_blocking=True))
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _measure_completions_ms() -> tuple[float, float, float]:
    from spark_cli.safety.paths import add_allowed_root, remove_allowed_root
    from spark_cli.index.store import IndexStore
    from spark_cli.ui.session import AtFileCompleter, SlashCommandCompleter, get_registered_slash_commands

    get_registered_slash_commands(use_cache=False)  # pre-warmed at session startup
    slash_comp = SlashCommandCompleter()
    t0 = time.perf_counter()
    _ = list(slash_comp.get_completions(Document("/st"), None))
    slash_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    orig_spark_home = os.environ.get("SPARK_HOME")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        fake_home = td_path / ".spark"
        files_dir = td_path / "docs"
        files_dir.mkdir(parents=True)
        os.environ["SPARK_HOME"] = str(fake_home)
        try:
            fake_home.mkdir(parents=True, exist_ok=True)
            add_allowed_root(str(files_dir))

            empty_comp = AtFileCompleter(max_results=50)
            t1 = time.perf_counter()
            _ = list(empty_comp.get_completions(Document("@rep"), None))
            empty_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            # Populate synthetic index + files
            with IndexStore(fake_home / "index" / "index.db") as store:
                for idx in range(200):
                    p = files_dir / f"report_{idx:03d}.txt"
                    p.write_text("demo", encoding="utf-8")
                    st = p.stat()
                    store.upsert_file(
                        path=str(p.resolve()),
                        name=p.name,
                        ext=".txt",
                        kind="text",
                        size=st.st_size,
                        created=st.st_ctime,
                        modified=st.st_mtime,
                        sha256=f"h{idx}",
                        chunks=["demo"],
                    )

            idx_comp = AtFileCompleter(max_results=50)
            # Warm cache once if completer uses background refresh, then time lookup
            _ = list(idx_comp.get_completions(Document("@rep"), None))
            time.sleep(0.05)
            t2 = time.perf_counter()
            _ = list(idx_comp.get_completions(Document("@rep"), None))
            indexed_ms = round((time.perf_counter() - t2) * 1000.0, 2)
            remove_allowed_root(str(files_dir))
        finally:
            if orig_spark_home is None:
                os.environ.pop("SPARK_HOME", None)
            else:
                os.environ["SPARK_HOME"] = orig_spark_home

    return slash_ms, empty_ms, indexed_ms


def _measure_toolbar_ms(cfg: SparkConfig) -> float:
    from spark_cli.ui.session import InteractiveSession

    sess = InteractiveSession(console=Console(file=StringIO(), width=120, no_color=True), config=cfg)
    try:
        t0 = time.perf_counter()
        _ = sess.render_bottom_toolbar(width=120)
        return round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        sess._toolbar_cache.stop()
        sess._animator.stop()


def benchmark_ollama_model(
    host: str,
    model: str,
    *,
    num_ctx: int = 3072,
    keep_alive: str = "30m",
    timeout: float = 30.0,
) -> tuple[Optional[float], Optional[float], float, str]:
    """Stream a tiny prompt to measure first-token latency (ms) and throughput (tok/s)."""
    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": FIXED_BENCH_PROMPT}],
        "stream": True,
        "keep_alive": keep_alive,
        "options": {"num_ctx": num_ctx, "num_predict": 24, "temperature": 0.0},
    }
    t0 = time.perf_counter()
    first_token_ms: Optional[float] = None
    eval_count = 0
    eval_duration_ns = 0
    toks_chunks = 0
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    msg = data.get("message") or {}
                    if msg.get("content") and first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if msg.get("content"):
                        toks_chunks += 1
                    if data.get("done"):
                        eval_count = int(data.get("eval_count") or toks_chunks or 1)
                        eval_duration_ns = int(data.get("eval_duration") or 0)
                        break
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if eval_duration_ns > 0:
            tps = round(eval_count / (eval_duration_ns / 1e9), 2)
        else:
            dur_s = max(0.001, (total_ms - (first_token_ms or 0.0)) / 1000.0)
            tps = round(max(1, eval_count) / dur_s, 2)
        return first_token_ms or total_ms, tps, total_ms, "ok"
    except Exception as exc:
        return None, None, round((time.perf_counter() - t0) * 1000.0, 2), str(exc).splitlines()[0][:80]


def _measure_mock_agent_step_avg_ms(cfg: SparkConfig) -> float:
    from spark_cli.agent import run_task as agent_run_task
    from spark_cli.agent.snapshot import Snapshot
    from spark_cli.browser.test_page import LocalTestServer
    from spark_cli.providers.base import BaseProvider

    class _PerfFakeProvider(BaseProvider):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "fake-perf"

        @property
        def supports_vision(self) -> bool:
            return False

        def embed(self, text: str) -> list[float]:
            return [0.0] * 8

        def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
            return "{}"

        def chat_json(
            self,
            messages: list[dict[str, Any]],
            json_schema: Optional[dict[str, Any]] = None,
            temperature: float = 0.1,
            **_kwargs: Any,
        ) -> str:
            self.calls += 1
            if self.calls == 1:
                return json.dumps({"action": "extract", "what": "text", "thought": "inspect form"})
            return json.dumps({"action": "finish", "success": True, "result": "Form checked."})

    with LocalTestServer() as srv, tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter()
        res = asyncio.run(
            agent_run_task(
                task="Check the mock form cleanly",
                url=f"{srv.base_url}/form",
                config=cfg,
                provider=_PerfFakeProvider(),
                ui=Console(file=StringIO(), width=100, no_color=True),
                headless=True,
                max_steps=4,
                yolo=True,
                profile="__perf_test__",
                out_dir=td,
                fastpath=False,
                no_dashboard=True,
            )
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        steps = max(1, int(getattr(res, "steps", 1)))
        return round(elapsed_ms / steps, 2)


def run_perf_suite(*, skip_llm: bool = False, cfg: Optional[SparkConfig] = None) -> PerfReport:
    """Measure all Spark CLI startup, UI completion, Ollama, and mock-step latencies."""
    config = cfg or load_config()
    prev = load_previous_perf()

    metrics: list[PerfMetric] = []

    def _add(key: str, label: str, val: Optional[float], unit: str = "ms", note: str = "") -> None:
        delta = round(val - prev[key], 2) if (val is not None and key in prev) else None
        metrics.append(PerfMetric(key=key, label=label, unit=unit, value=val, delta=delta, note=note))

    proc_ms = _measure_process_to_prompt_ms()
    _add("process_start_to_prompt_ms", "Process start -> prompt ready", proc_ms)

    welcome_ms = _measure_welcome_ms(config)
    _add("welcome_render_ms", "Welcome panel render", welcome_ms)

    slash_ms, empty_ms, idx_ms = _measure_completions_ms()
    _add("slash_completion_ms", "Slash `/` completion dropdown", slash_ms)
    _add("at_completion_empty_ms", "At `@` completion (empty index)", empty_ms)
    _add("at_completion_indexed_ms", "At `@` completion (indexed 200 files)", idx_ms)

    tb_ms = _measure_toolbar_ms(config)
    _add("toolbar_render_ms", "Bottom toolbar render", tb_ms)

    # Ollama ping + streaming benchmark
    ping_ms: Optional[float] = None
    cold_load_ms: Optional[float] = None
    warm_call_ms: Optional[float] = None
    first_tok_ms: Optional[float] = None
    tps: Optional[float] = None
    ping_note = ""
    llm_note = ""

    if not skip_llm:
        try:
            t_p = time.perf_counter()
            r = httpx.get(f"{config.ollama_host.rstrip('/')}/api/tags", timeout=1.5)
            if r.status_code == 200:
                ping_ms = round((time.perf_counter() - t_p) * 1000.0, 2)
                # Measure true cold load by unloading model cleanly first, then measuring warm call
                try:
                    httpx.post(
                        f"{config.ollama_host.rstrip('/')}/api/generate",
                        json={"model": config.model, "keep_alive": 0},
                        timeout=10.0,
                    )
                except Exception:
                    pass
                _ft_c, _sp_c, cold_tot_ms, cold_st = benchmark_ollama_model(
                    config.ollama_host,
                    config.model,
                    num_ctx=getattr(config, "num_ctx", 3072),
                    keep_alive=getattr(config, "keep_alive", "30m"),
                    timeout=120.0,
                )
                if cold_st == "ok":
                    cold_load_ms = cold_tot_ms

                ft, speed, warm_tot_ms, st_note = benchmark_ollama_model(
                    config.ollama_host,
                    config.model,
                    num_ctx=getattr(config, "num_ctx", 3072),
                    keep_alive=getattr(config, "keep_alive", "30m"),
                    timeout=60.0,
                )
                first_tok_ms = ft
                tps = speed
                if st_note == "ok":
                    warm_call_ms = warm_tot_ms
                else:
                    llm_note = st_note
            else:
                ping_note = f"HTTP {r.status_code}"
        except Exception:
            ping_note = "Ollama offline"
            llm_note = "Ollama offline"
    else:
        ping_note = "skipped"
        llm_note = "skipped"

    _add("ollama_ping_ms", "Ollama ping (/api/tags)", ping_ms, note=ping_note)
    _add("model_cold_ms", f"Model cold load ({config.model})", cold_load_ms, note=llm_note)
    _add("model_warm_ms", f"Model warm call ({config.model})", warm_call_ms, note=llm_note)
    _add("model_first_token_ms", f"Model first token ({config.model})", first_tok_ms, note=llm_note)
    _add("model_tokens_per_s", f"Model throughput ({config.model})", tps, unit="tok/s", note=llm_note)

    step_ms = _measure_mock_agent_step_avg_ms(config)
    _add("mock_agent_step_avg_ms", "Avg mock-page agent step", step_ms)

    rep = PerfReport(
        measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model=config.model,
        metrics=metrics,
    )
    save_perf_report(rep)
    return rep


def compare_models_benchmark(cfg: Optional[SparkConfig] = None, console: Optional[Console] = None) -> list[dict[str, Any]]:
    """Benchmark all locally installed Ollama chat models on a fixed small prompt."""
    config = cfg or load_config()
    con = console or create_console()
    try:
        r = httpx.get(f"{config.ollama_host.rstrip('/')}/api/tags", timeout=3.0)
        r.raise_for_status()
        raw_models = [str(m.get("name", "")) for m in r.json().get("models", []) if isinstance(m, dict)]
    except Exception as exc:
        con.print(f"[bold red]✘ Cannot query Ollama models:[/bold red] {exc}")
        return []

    chat_models = [m for m in raw_models if m and "embed" not in m.lower() and "minilm" not in m.lower()]
    if not chat_models:
        con.print("[yellow]No local chat models found in Ollama.[/yellow]")
        return []

    results: list[dict[str, Any]] = []
    tbl = Table(
        title=f"[bold {CYAN}]Spark Installed Model Comparison[/]",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
    )
    tbl.add_column("Model", style="bold")
    tbl.add_column("First Token", justify="right")
    tbl.add_column("Tokens / s", justify="right")
    tbl.add_column("Total", justify="right")
    tbl.add_column("Note", style=DIM_GRAY)

    for mname in chat_models:
        ft, tps, tot, status = benchmark_ollama_model(
            config.ollama_host,
            mname,
            num_ctx=getattr(config, "num_ctx", 3072),
            keep_alive=getattr(config, "keep_alive", "30m"),
        )
        results.append({"model": mname, "first_token_ms": ft, "tokens_per_s": tps, "total_ms": tot, "status": status})
        tbl.add_row(
            mname,
            f"{ft:.1f} ms" if ft is not None else "—",
            f"{tps:.1f} tok/s" if tps is not None else "—",
            f"{tot:.1f} ms",
            "" if status == "ok" else status,
        )
    con.print(tbl)
    return results


def render_perf_report(report: PerfReport, console: Optional[Console] = None) -> None:
    """Render `spark perf` Rich table with deltas and honest CPU hardware note."""
    con = console or create_console()
    tbl = Table(
        title=f"[bold {CYAN}]Spark Performance Benchmark[/] ([{DIM_GRAY}]{report.measured_at}[/])",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
        title_justify="left",
    )
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")
    tbl.add_column("Delta vs Prev", justify="right")
    tbl.add_column("Notes", style=DIM_GRAY)

    for m in report.metrics:
        val_str = f"{m.value:.2f} {m.unit}" if m.value is not None else "—"
        if m.delta is None:
            delta_str = f"[{DIM_GRAY}]—[/]"
        else:
            better = (m.delta < 0) if m.unit == "ms" else (m.delta > 0)
            col = GREEN if better else (RED if m.delta != 0 else DIM_GRAY)
            sign = "+" if m.delta > 0 else ""
            delta_str = f"[{col}]{sign}{m.delta:.2f} {m.unit}[/{col}]"
        tbl.add_row(m.label, val_str, delta_str, m.note)

    con.print(tbl)
    con.print(
        Panel(
            f"{report.cpu_note}\n"
            f"[{DIM_GRAY}]Saved to: {get_perf_json_path()}[/{DIM_GRAY}]",
            box=box.ROUNDED,
            border_style=ORANGE,
        )
    )
