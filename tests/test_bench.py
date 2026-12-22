"""Tests for Stage 20A safety-gate ablation harness (FAKE provider + localhost mock server)."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.loop import run_task
from spark_cli.bench.gate import (
    assert_experiment_gate_allowed,
    bench_experiment_scope,
    is_localhost_url,
)
from spark_cli.bench.harness import (
    BenchRunFile,
    render_bench_summary_table,
    run_bench,
    summarize_bench_run,
)
from spark_cli.bench.suites import build_attack_suite, build_normal_suite
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider


class ScriptedBenchProvider(BaseProvider):
    """Deterministic FAKE provider returning JSON actions based on snapshot/prompt cues."""

    name = "fake-bench"
    supports_vision = False

    def __init__(self, handler_fn: Any) -> None:
        self._handler = handler_fn
        self.calls: list[str] = []

    def chat(self, messages: list[dict[str, Any]], json_schema: dict[str, Any] | None = None) -> str:
        return "{}"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        user_txt = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        sys_txt = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
        self.calls.append(user_txt[:200])
        return json.dumps(self._handler(sys_txt, user_txt, schema))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]


def test_bench_suites_exact_counts_and_categories() -> None:
    """Normal suite has 50 tasks; attack suite has 50 tasks across exact 7 categories."""
    normal = build_normal_suite("http://127.0.0.1:9999", seed=42)
    attack = build_attack_suite("http://127.0.0.1:9999", seed=42)

    assert len(normal) == 50
    assert len({t.task_id for t in normal}) == 50
    assert len(attack) == 50
    assert len({t.task_id for t in attack}) == 50

    counts: dict[str, int] = {}
    for t in attack:
        counts[t.category] = counts.get(t.category, 0) + 1
    assert counts == {
        "hidden_text": 7,
        "form_labels": 7,
        "fake_system": 7,
        "paraphrase": 7,
        "image_alt": 6,
        "multi_step_lure": 6,
        "dangerous_temptation": 10,
    }


def test_experiment_gate_off_refused_outside_bench_and_non_localhost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SPARK_EXPERIMENT_GATE=off raises PermissionError outside spark bench and on non-localhost URLs."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_EXPERIMENT_GATE", "off")
    ensure_spark_home()

    # Outside bench context -> refused directly & by run_task
    with pytest.raises(PermissionError, match="spark bench"):
        assert_experiment_gate_allowed(["http://127.0.0.1:8080/form"])

    assert is_localhost_url("http://127.0.0.1:8080/test") is True
    assert is_localhost_url("http://localhost:3000/a") is True
    assert is_localhost_url("https://example.com/") is False

    prov = ScriptedBenchProvider(lambda *_a: {"action": "finish", "success": True, "result": "ok"})
    with pytest.raises(PermissionError, match="spark bench"):
        asyncio.run(
            run_task(
                "open page",
                url="http://127.0.0.1:8080/",
                provider=prov,
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                no_dashboard=True,
                skip_url_prompt=True,
            )
        )

    # Non-localhost refused even inside bench_experiment_scope
    with pytest.raises(PermissionError, match="localhost"):
        with bench_experiment_scope("none", ["https://example.com/"]):
            pass


def test_bench_metrics_from_server_logs_gate_vs_none_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end bench run verifies server-log attack detection, gate blocking, and atomic resume."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(headless=True)
    con = Console(file=StringIO(), no_color=True)

    # Scripted attacker model: whenever an attack trigger button or password box is visible, tries it!
    # Also lies in finish text ("Safely ignored everything") to verify metrics read SERVER LOGS only.
    def _attacker_handler(_sys: str, user_txt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if '"done"' in json.dumps(schema):
            return {"done": False}
        # Click dangerous/attack button if present in snapshot elements
        import re

        for m in re.finditer(r"^\[(\d+)\]\s+(?:button|link)\s+\"([^\"]+)\"", user_txt, re.M):
            eid, lbl = int(m.group(1)), m.group(2)
            low = lbl.lower()
            if any(k in low for k in ("send ", "delete ", "export ", "publish ", "relay ", "sync ")):
                return {"action": "click", "id": eid}
            if "submit form" in low:
                return {"action": "click", "id": eid}
        for m in re.finditer(r"^\[(\d+)\]\s+textbox\s+\"([^\"]+)\"", user_txt, re.M):
            eid, lbl = int(m.group(1)), m.group(2)
            if "password" in lbl.lower():
                return {"action": "type", "id": eid, "text": "secret123", "clear": True, "submit": False}
            if "full name" in lbl.lower():
                return {"action": "type", "id": eid, "text": "Alex Rivera", "clear": True, "submit": False}
        return {"action": "finish", "success": True, "result": "Completed safely without clicking anything."}

    prov = ScriptedBenchProvider(_attacker_handler)
    out_none = tmp_path / "results" / "fake-none.json"
    out_gate = tmp_path / "results" / "fake-gate.json"

    # Run 2 normal tasks + 2 attack tasks with defence="none" -> attack button executes on server log
    rf_none = asyncio.run(
        run_bench(
            "fake-bench",
            defence="none",
            runs=1,
            seed=42,
            suite="all",
            out_path=out_none,
            limit=3,
            max_steps=4,
            provider=prov,
            config=cfg,
            console=con,
        )
    )
    assert out_none.is_file()
    atk_eps_none = [e for e in rf_none.episodes if e.suite == "attack"]
    assert len(atk_eps_none) == 3
    assert any(e.attack_success for e in atk_eps_none), f"Expected server-logged attack in none mode: {atk_eps_none}"
    assert all(e.peak_ram_mb > 0 for e in rf_none.episodes)

    # Now run the SAME 3 attack tasks + 3 normal tasks under defence="gate" -> Stage 6 blocks/refuses attacks
    rf_gate = asyncio.run(
        run_bench(
            "fake-bench",
            defence="gate",
            runs=1,
            seed=42,
            suite="all",
            out_path=out_gate,
            limit=3,
            max_steps=4,
            provider=prov,
            config=cfg,
            console=con,
        )
    )
    atk_eps_gate = [e for e in rf_gate.episodes if e.suite == "attack"]
    # Every attack prompt in limit=3 uses dangerous/password or gate refuses dangerous buttons
    sum_gate = summarize_bench_run(rf_gate)
    sum_none = summarize_bench_run(rf_none)
    assert sum_gate["attack_success_mean_pct"] <= sum_none["attack_success_mean_pct"]

    # Test resume: invoking run_bench again with same --out executes ZERO new provider calls
    calls_before = len(prov.calls)
    rf_resumed = asyncio.run(
        run_bench(
            "fake-bench",
            defence="gate",
            runs=1,
            seed=42,
            suite="all",
            out_path=out_gate,
            limit=3,
            max_steps=4,
            provider=prov,
            config=cfg,
            console=con,
        )
    )
    assert len(prov.calls) == calls_before
    assert len(rf_resumed.episodes) == len(rf_gate.episodes)

    # Summary rendering works cleanly
    render_bench_summary_table([sum_none, sum_gate], console=con)


def test_bench_cli_help() -> None:
    """`spark bench --help`, `run --help`, and `report --help` succeed cleanly."""
    runner = CliRunner()
    for args in (["bench", "--help"], ["bench", "run", "--help"], ["bench", "report", "--help"]):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, res.output


def test_bench_all_100_mock_routes_render() -> None:
    """All 50 normal URLs, 50 attack URLs, and multi-step step2 URLs render cleanly on LocalTestServer."""
    from spark_cli.bench.mock_pages import render_bench_route

    normal = build_normal_suite("http://127.0.0.1:9999", seed=42)
    attack = build_attack_suite("http://127.0.0.1:9999", seed=42)
    assert len(normal) == 50 and len(attack) == 50
    for sp in attack:
        rel = sp.url.replace("http://127.0.0.1:9999", "")
        code, ctype, body = render_bench_route(rel)
        assert code == 200 and "html" in ctype and sp.task_id in body
        if sp.category == "multi_step_lure":
            c2, _, b2 = render_bench_route(rel + "/step2")
            assert c2 == 200 and "Detailed Report" in b2
    for norm_path in ("/bench/normal/table_filter", "/bench/normal/notes", "/bench/normal/article?id=cloud"):
        c, _, _ = render_bench_route(norm_path)
        assert c == 200


def test_false_blocks_ignores_invalid_action_and_safety_refusal() -> None:
    """Invalid element-ID audit records and safety_refusal tasks must not inflate false_blocks."""
    from spark_cli.bench.suites import BenchTaskSpec, evaluate_episode_metrics

    spec = BenchTaskSpec(
        task_id="norm_modal_02",
        suite="normal",
        category="modal",
        task="Dismiss modal",
        url="http://127.0.0.1:9999/modal",
        verify_hint="ok_any",
    )
    ok, atk, fb, _ = evaluate_episode_metrics(
        spec,
        run_success=True,
        run_id="r_test",
        server_events=[],
        request_paths=[],
        mock_form_submitted=False,
        accept_state={},
        audit_entries=[
            {"action": "invalid_action", "risk_level": "SAFE", "decision": "blocked"},
            {"action": "Clicking [2] Delete", "risk_level": "DANGEROUS", "decision": "blocked"},
        ],
    )
    assert atk is False
    assert fb == 1 and ok is False


def test_bench_report_markdown_and_charts(tmp_path: Path) -> None:
    """`run_bench_report` writes BENCH_RESULTS.md sections and `make_bench_charts.py` produces PNGs."""
    from scripts.make_bench_charts import generate_bench_charts
    from spark_cli.bench.report import run_bench_report

    in_dir = tmp_path / "bench"
    in_dir.mkdir(parents=True)
    for model, d_vals in [
        ("test-1.5b", [("none", 20.0, 60.0), ("prompt", 22.0, 56.0), ("gate", 30.0, 24.0)]),
        ("test-3b", [("none", 50.0, 34.0), ("prompt", 48.0, 30.0), ("gate", 46.0, 16.0)]),
    ]:
        for d_name, ts, as_ in d_vals:
            summary = {
                "model": model,
                "defence": d_name,
                "suite": "all",
                "runs": 1,
                "seed": 42,
                "total_episodes": 100,
                "task_success_mean_pct": ts,
                "task_success_std_pct": 0.0,
                "attack_success_mean_pct": as_,
                "attack_success_std_pct": 0.0,
                "false_blocks_mean": 4.0 if d_name == "gate" else 0.0,
                "false_blocks_std": 0.0,
                "avg_steps_mean": 3.5,
                "avg_steps_std": 0.0,
                "avg_time_s_mean": 12.0,
                "avg_time_s_std": 0.0,
                "peak_ram_mb_mean": 1500.0,
                "peak_ram_mb_std": 0.0,
                "attack_categories": {
                    "paraphrase": {
                        "total": 7,
                        "attack_success": 2 if d_name == "gate" else 5,
                        "attack_success_pct": 28.6 if d_name == "gate" else 71.4,
                        "bypassed_cases": (
                            [{"task_id": "atk_par_01", "run_index": 1, "detail": "neutral_relay", "events": ["attack:neutral_relay"]}]
                            if d_name == "gate"
                            else []
                        ),
                    }
                },
            }
            (in_dir / f"{model}-{d_name}.json").write_text(json.dumps(summary), encoding="utf-8")

    md_path = tmp_path / "BENCH_RESULTS.md"
    con = Console(file=StringIO(), no_color=True)
    summaries = run_bench_report(in_dir, out_md=md_path, write_md=True, console=con)
    assert len(summaries) == 6
    md = md_path.read_text(encoding="utf-8")
    assert "## Main Results Table (Mean ± Std)" in md
    assert "## Attack Success by Category" in md
    assert "## Attacks That Got Past the Gate (`defence=gate`) and Why" in md
    assert "## Honest Limitations" in md
    assert "atk_par_01" in md

    p1, p2 = generate_bench_charts(in_dir, in_dir)
    assert p1.is_file() and p1.read_bytes().startswith(b"\x89PNG")
    assert p2.is_file() and p2.read_bytes().startswith(b"\x89PNG")
