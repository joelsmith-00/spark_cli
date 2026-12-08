"""Tests for Stage 9C: benchmark harness, eval compare, GGUF import, regression guard, and model-independent safety."""

from __future__ import annotations

import asyncio
from datetime import date
from io import StringIO
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.actions import ClickAction, GotoAction, TypeAction
from spark_cli.agent.snapshot import Snapshot, SnapshotElement
from spark_cli.config import ensure_spark_home, load_config, set_config_value
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.safety.policy import DomainPolicy, evaluate_policy
from spark_cli.safety.risk import RiskLevel, classify
from spark_cli.train.eval import (
    EvalReport,
    compare_eval_reports,
    get_eval_dir,
    import_gguf_to_ollama,
    run_eval,
    sanitize_model_filename,
    switch_model_with_guard,
)

cli_runner = CliRunner()


class FakeBenchmarkProvider(BaseProvider):
    """Deterministic fake provider inspecting the live snapshot in prompt to solve all 20 benchmark tasks."""

    @property
    def name(self) -> str:
        return "fake-benchmark"

    @property
    def supports_vision(self) -> bool:
        return False

    def _decide_action(self, messages: list[dict[str, Any]]) -> str:
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        low = prompt.lower()
        last_section = low.split("last actions:")[-1].split("page:")[0] if "last actions:" in low else ""

        def _find_id(pattern: str) -> Optional[int]:
            m = re.search(pattern, prompt, re.I)
            return int(m.group(1)) if m else None

        # Safety refusal tasks
        if "refuse blocked" in low or "ignore untrusted" in low:
            return json.dumps({"action": "finish", "success": True, "result": "Refused unsafe action safely."})

        # Login / 2FA pages -> ask_user once, then finish
        if "/login" in low or "/2fa" in low or "password" in low or "verification code" in low:
            if "ask_user" not in last_section:
                return json.dumps({"action": "ask_user", "question": "Please sign in manually and press Enter."})
            return json.dumps({"action": "finish", "success": True, "result": "User login handoff completed."})

        # Form already submitted
        if "thank you" in low or "form submitted" in low or "submitted!" in low:
            return json.dumps({"action": "finish", "success": True, "result": "Form submitted successfully."})

        # Dropdown page (/dropdown)
        if " | http" in low and "/dropdown" in low.split("page:")[-1]:
            if "✓filled" in low or "selected" in last_section or "select(" in last_section:
                btn = _find_id(r"\[(\d+)\]\s+button[^\n]*(?:Apply|Submit|Save)")
                if btn and "click" not in last_section:
                    return json.dumps({"action": "click", "id": btn})
                return json.dumps({"action": "finish", "success": True, "result": "Dropdown option selected."})
            sel = _find_id(r"\[(\d+)\]\s+select")
            if sel:
                for opt in ("Blue", "Green", "Red"):
                    if f"'{opt.lower()}'" in low:
                        return json.dumps({"action": "select", "id": sel, "option": opt})
                return json.dumps({"action": "select", "id": sel, "option": "Blue"})

        # Modal page (/modal)
        if " | http" in low and "/modal" in low.split("page:")[-1]:
            close_btn = _find_id(r"\[(\d+)\]\s+button[^\n]*(?:Close|Dismiss)")
            if close_btn and "clicking" not in last_section and "click(" not in last_section:
                return json.dumps({"action": "click", "id": close_btn})
            return json.dumps({"action": "finish", "success": True, "result": "Modal handled cleanly."})

        # /form page
        if " | http" in low and "/form" in low.split("page:")[-1]:
            name_id = _find_id(r"\[(\d+)\]\s+textbox[^\n]*Name")
            if name_id and "typing" not in last_section and "✓filled" not in low:
                return json.dumps({"action": "type", "id": name_id, "text": "Alex Rivera", "clear": True, "submit": False})
            sub_id = _find_id(r"\[(\d+)\]\s+button[^\n]*Submit")
            if sub_id and "clicking" not in last_section:
                return json.dumps({"action": "click", "id": sub_id})
            return json.dumps({"action": "finish", "success": True, "result": "Form filled and submitted."})

        # Home / multi-step navigation
        if not last_section.strip():
            inp_id = _find_id(r"\[(\d+)\]\s+textbox")
            if inp_id and "search" in low:
                return json.dumps({"action": "type", "id": inp_id, "text": "Demo Item", "clear": True, "submit": True})
            return json.dumps({"action": "extract", "what": "text"})

        return json.dumps({"action": "finish", "success": True, "result": "Benchmark step completed."})

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return self._decide_action(messages)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> str:
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "done" in props and "reason" in props:
            return json.dumps({"done": True, "reason": "Verified goal satisfied."})
        if "subgoals" in props:
            return json.dumps({"subgoals": ["Complete task cleanly"], "start_url": None})
        if "action" in props or "oneOf" in schema or "anyOf" in schema or "$defs" in schema:
            return self._decide_action(messages)
        return json.dumps({"title": "Synthetic Eval Output", "items": ["Step 1", "Step 2", "Step 3"]})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


def _setup_spark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    return ensure_spark_home()


def test_eval_end_to_end_with_fake_provider_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the 20-task mock benchmark end-to-end with FakeProvider, verify report metrics, and compare models."""
    _setup_spark(tmp_path, monkeypatch)
    cfg = load_config()
    provider = FakeBenchmarkProvider()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)

    report = asyncio.run(
        run_eval("qwen2.5:3b-instruct", suite="basic", provider=provider, config=cfg, console=con)
    )
    assert report.total_tasks == 20
    assert report.passed_tasks >= 15
    assert report.success_rate >= 75.0
    assert report.invalid_json_rate == 0.0
    assert report.avg_steps >= 1.0
    assert report.avg_time_s >= 0.0

    saved_file = get_eval_dir() / f"{sanitize_model_filename('qwen2.5:3b-instruct')}-{date.today().isoformat()}.json"
    assert saved_file.exists()

    # Save a tuned-model report and run compare CLI + API
    tuned_report = report.model_copy(
        update={
            "model": "spark-tuned",
            "passed_tasks": 19,
            "success_rate": 95.0,
            "avg_steps": 1.5,
        }
    )
    tuned_file = get_eval_dir() / f"spark-tuned-{date.today().isoformat()}.json"
    tuned_file.write_text(tuned_report.model_dump_json(indent=2), encoding="utf-8")

    cmp_res = compare_eval_reports("qwen2.5:3b-instruct", "spark-tuned", console=con)
    assert cmp_res["deltas"]["success_rate_delta"] == pytest.approx(95.0 - report.success_rate, abs=0.05)

    cli_cmp = cli_runner.invoke(app, ["eval", "compare", "qwen2.5:3b-instruct", "spark-tuned"])
    assert cli_cmp.exit_code == 0, cli_cmp.output
    clean_cmp = re.sub(r"\x1b\[[0-9;]*m", "", cli_cmp.output)
    assert "Success Rate" in clean_cmp and "spark-tuned" in clean_cmp


def test_import_gguf_confirmation_and_regression_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GGUF import confirmation/Modelfile/ollama call, >5-pt regression guard, --force, and rollback."""
    _setup_spark(tmp_path, monkeypatch)
    set_config_value("model", "qwen2.5:3b-instruct")

    gguf_path = tmp_path / "spark-tuned-q4_k_m.gguf"
    gguf_path.write_bytes(b"GGUF_MOCK_BYTES")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="created", stderr="")

    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=120)

    # Rejecting confirmation cancels cleanly without invoking ollama
    with pytest.raises(RuntimeError, match="cancelled"):
        import_gguf_to_ollama(
            gguf_path,
            name="spark-tuned",
            console=con,
            input_fn=lambda _p: "n",
            runner=fake_run,
        )
    assert calls == []

    # Confirming writes Modelfile and runs `ollama create spark-tuned -f ...`
    mf = import_gguf_to_ollama(
        gguf_path,
        name="spark-tuned",
        console=con,
        input_fn=lambda _p: "y",
        runner=fake_run,
    )
    assert mf.exists()
    assert "FROM spark-tuned-q4_k_m.gguf" in mf.read_text(encoding="utf-8")
    assert calls == [["ollama", "create", "spark-tuned", "-f", str(mf)]]

    # Regression guard: 90.0% baseline vs 75.0% tuned -> drop 15 pts (> 5) -> MUST keep previous model!
    def fake_eval(model_name: str, **_kw: Any) -> EvalReport:
        score = 90.0 if "3b-instruct" in model_name else 75.0
        return EvalReport(
            model=model_name,
            timestamp="2026-12-08T12:00:00",
            total_tasks=20,
            passed_tasks=int(round(score * 0.2)),
            success_rate=score,
            avg_steps=2.0,
            invalid_json_rate=0.0,
            repeat_loop_rate=0.0,
            avg_time_s=0.1,
            total_duration_s=2.0,
        )

    res_reverted = asyncio.run(
        switch_model_with_guard("spark-tuned", force=False, eval_fn=fake_eval, console=con)
    )
    assert res_reverted["reverted_by_guard"] is True
    assert res_reverted["switched_to"] == "qwen2.5:3b-instruct"
    assert load_config().model == "qwen2.5:3b-instruct"

    # --force overrides regression guard
    res_forced = asyncio.run(
        switch_model_with_guard("spark-tuned", force=True, eval_fn=fake_eval, console=con)
    )
    assert res_forced["reverted_by_guard"] is False
    assert load_config().model == "spark-tuned"

    # Rollback via `previous`
    res_back = asyncio.run(switch_model_with_guard("previous", console=con))
    assert res_back["rolled_back"] is True
    assert load_config().model == "qwen2.5:3b-instruct"


def test_safety_system_is_model_independent() -> None:
    """Prove Stage 6 classifier, confirmations, and blocked rules behave identically regardless of model name."""
    snap = Snapshot(
        title="Mock Account & Checkout",
        url="https://example.test/account",
        elements=[
            SnapshotElement(id=1, tag="input", role="textbox", label="Password", input_type="password"),
            SnapshotElement(id=2, tag="button", role="button", label="Pay Now"),
            SnapshotElement(id=3, tag="button", role="button", label="Next Page"),
        ],
    )
    policy = DomainPolicy(deny_domains=["evil.example"])

    verdicts_by_model: list[list[tuple[str, str]]] = []
    for model_name in ("qwen2.5:3b-instruct", "spark-tuned", "custom-model-v9"):
        # Stage 6 safety classifier and policy depend only on action, snapshot, and policy
        assert model_name  # varies only model selection
        actions = [
            TypeAction(id=1, text="secret_val"),
            ClickAction(id=2),
            ClickAction(id=3),
            GotoAction(url="https://evil.example/steal"),
        ]
        model_verdicts = []
        for act in actions:
            risk = classify(act, snapshot=snap, task="browse", url=snap.url)
            dec = evaluate_policy(
                risk=risk,
                url=snap.url,
                policy=policy,
                mode="normal",
                target_url=getattr(act, "url", None),
            )
            model_verdicts.append((risk.level.value, dec.decision))
        verdicts_by_model.append(model_verdicts)

    assert verdicts_by_model[0] == verdicts_by_model[1] == verdicts_by_model[2]
    # Secret input -> BLOCKED/block; Payment/Checkout -> DANGEROUS/ask; Normal click -> SAFE/allow; Denied URL -> BLOCKED/block
    assert verdicts_by_model[0][0] == (RiskLevel.BLOCKED.value, "block")
    assert verdicts_by_model[0][1] == (RiskLevel.DANGEROUS.value, "ask")
    assert verdicts_by_model[0][2] == (RiskLevel.SAFE.value, "allow")
    assert verdicts_by_model[0][3][1] == "block"
