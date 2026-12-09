"""Unit and mock end-to-end tests for Stage 11G (`spark verify-all` / `/verify`)."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
import re
from typing import Any, Optional

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.status import get_status_json_path
from spark_cli.verify_all import (
    GMAIL_SEND_MANUAL_CMD,
    VERIFY_CHECKS,
    VerifyCheckResult,
    resolve_verify_targets,
    run_verify_all,
)

cli_runner = CliRunner()


class FakeVerifyProvider(BaseProvider):
    """Deterministic Fake provider supporting agent actions, summaries, Gmail queries, and doc mapping."""

    @property
    def name(self) -> str:
        return "fake-verify"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
        max_retries: int = 3,
        temperature: float = 0.1,
    ) -> str:
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        low = prompt.lower()

        if json_schema is not None:
            props = json_schema.get("properties", {})
            if "fills" in props or "fields" in props or "values" in props:
                return json.dumps(
                    {
                        "fills": [
                            {"id": 1, "value": "Test User"},
                            {"id": 2, "value": "test@example.com"},
                        ],
                        "values": {"1": "Test User", "2": "test@example.com"},
                    }
                )
            if "bullets" in props and "takeaway" in props:
                return json.dumps(
                    {
                        "bullets": [
                            "Bullet one from mock page.",
                            "Bullet two from mock page.",
                            "Bullet three from mock page.",
                            "Bullet four from mock page.",
                            "Bullet five from mock page.",
                        ],
                        "takeaway": "Mock page verified cleanly.",
                    }
                )
            if "gmail_query" in props:
                return json.dumps({"gmail_query": "newer_than:7d"})
            if "what_it_says" in props:
                return json.dumps(
                    {
                        "what_it_says": "Local explanation of first email message.",
                        "required_from_user": [],
                        "deadlines": [],
                    }
                )
            if "sections" in props and "title" in props:
                return json.dumps(
                    {
                        "title": "Mapped Verification Document",
                        "authors": ["Test Person"],
                        "abstract": "",
                        "keywords": [],
                        "sections": [
                            {"heading": "Introduction", "paragraphs": ["Verified note."]},
                        ],
                        "references": [],
                    }
                )
            if "subgoals" in props:
                return json.dumps({"subgoals": ["Complete mock task cleanly"]})
            if "goal_complete" in props or "complete" in props:
                return json.dumps({"complete": True, "goal_complete": True, "reason": "Verified"})

            # Browser action decision
            if "thank you" in low or "submitted!" in low:
                return json.dumps({"action": "finish", "success": True, "result": "Form submitted successfully."})
            if "test user" in low and "/form" in low:
                m_sub = re.search(r"\[(\d+)\][^\n]*submit", prompt, re.I)
                m_inp = re.search(r"\[(\d+)\][^\n]*name", prompt, re.I)
                last_sec = low.split("last actions:")[-1].split("page:")[0] if "last actions:" in low else ""
                if m_inp and "typing" not in last_sec and "✓filled" not in low:
                    return json.dumps({"action": "type", "id": int(m_inp.group(1)), "text": "Test User", "clear": True, "submit": False})
                if m_sub and "clicking" not in last_sec:
                    return json.dumps({"action": "click", "id": int(m_sub.group(1))})
            return json.dumps({"action": "finish", "success": True, "result": "Verified task done"})

        return "Spark verification is ready."

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return self.chat(messages, json_schema=json_schema, temperature=temperature)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def test_verify_all_list_and_exact_yes_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--list` prints all 16 checks; plan screen strictly rejects non-'YES' answers without running checks."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    list_res = cli_runner.invoke(app, ["verify-all", "--list"])
    assert list_res.exit_code == 0
    assert "local-model" in list_res.stdout
    assert "gmail-send" in list_res.stdout
    assert "16" in list_res.stdout

    executed: list[str] = []

    async def _fake_handler(ctx: dict[str, Any]) -> VerifyCheckResult:
        executed.append("ran")
        return VerifyCheckResult(num=1, id="local-model", title="Local model", status="PASS")

    for bad_ans in ("yes", "y", "no", ""):
        buf = StringIO()
        con = Console(file=buf, width=110, no_color=True)
        rep = asyncio.run(
            run_verify_all(
                only=["local-model"],
                cfg=SparkConfig(),
                console=con,
                input_fn=lambda _p, ans=bad_ans: ans,
                handlers_override={"local-model": _fake_handler},
            )
        )
        assert rep is None
        assert executed == []
        out = buf.getvalue()
        assert "Verification Plan" in out
        assert "Local model" in out


def test_verify_all_order_failure_isolation_and_manual_gmail_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks run in exact 1..16 order; one failure never stops later checks; gmail-send never runs."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    order_seen: list[int] = []
    overrides: dict[str, Any] = {}

    for spec in VERIFY_CHECKS:
        if spec.id == "gmail-send":
            # Ensure even if someone overrides or triggers gmail-send, builtin rule keeps MANUAL
            continue

        def _make_fn(s=spec):
            async def _fn(ctx: dict[str, Any]) -> VerifyCheckResult:
                order_seen.append(s.num)
                if s.num == 2:
                    raise RuntimeError("Simulated check 2 boom")
                if s.num == 7:
                    return VerifyCheckResult(
                        num=s.num,
                        id=s.id,
                        title=s.title,
                        status="SKIPPED",
                        reason="SKIPPED: no PDF found",
                        safe_reason="Skipped: no PDF found",
                    )
                if s.num == 8:
                    return VerifyCheckResult(
                        num=s.num,
                        id=s.id,
                        title=s.title,
                        status="PASS",
                        reason="Secret Subject Should Not Leak To StatusJson",
                        safe_reason="Read-only Gmail search passed (nothing stored)",
                    )
                return VerifyCheckResult(
                    num=s.num,
                    id=s.id,
                    title=s.title,
                    status="PASS",
                    reason="OK",
                    safe_reason=f"{s.id} passed",
                )

            return _fn

        overrides[spec.id] = _make_fn()

    buf = StringIO()
    con = Console(file=buf, width=120, no_color=True)
    rep = asyncio.run(
        run_verify_all(
            cfg=SparkConfig(),
            console=con,
            input_fn=lambda _p: "YES",
            handlers_override=overrides,
            max_attempts=1,
        )
    )
    assert rep is not None
    assert order_seen == list(range(1, 16))  # 1..15 ran; 16 never ran handler
    assert [r.num for r in rep.results] == list(range(1, 17))
    by_id = {r.id: r for r in rep.results}
    assert by_id["browser-agent"].status == "FAIL"
    assert by_id["page-summarizer"].status == "PASS"
    assert by_id["classroom"].status == "SKIPPED"
    assert by_id["gmail-send"].status == "MANUAL"
    assert GMAIL_SEND_MANUAL_CMD in buf.getvalue()

    st_raw = get_status_json_path().read_text(encoding="utf-8")
    assert "Secret Subject Should Not Leak To StatusJson" not in st_raw
    st_data = json.loads(st_raw)
    assert st_data["live"]["gmail-read"]["state"] == "ok"
    assert st_data["verify_all"]["gmail-send"]["state"] == "MANUAL"
    assert st_data["verify_all"]["browser-agent"]["state"] == "FAIL"


def test_verify_all_full_mock_server_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run all 16 real check implementations against LocalTestServer + FakeVerifyProvider."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()

    cfg = SparkConfig(provider="ollama", headless=True, safe_mode=True, safety_mode="normal")
    fake_prov = FakeVerifyProvider()

    with LocalTestServer() as srv:
        urls = {
            "example": f"{srv.base_url}/",
            "forms_home": f"{srv.base_url}/forms/u/0?hl=en",
            "docs_new": f"{srv.base_url}/docs/new?hl=en",
            "classroom": f"{srv.base_url}/classroom?hl=en",
            "gmail": f"{srv.base_url}/mail?hl=en",
            "studio": f"{srv.base_url}/studio?hl=en",
        }
        buf = StringIO()
        con = Console(file=buf, width=120, no_color=True)
        rep = asyncio.run(
            run_verify_all(
                cfg=cfg,
                provider=fake_prov,
                console=con,
                input_fn=lambda _p: "YES",
                urls=urls,
                work_root=tmp_path / "verify_work",
                timeout_s=60.0,
                max_attempts=1,
            )
        )

    assert rep is not None
    by_id = {r.id: r for r in rep.results}
    for check_id in (
        "local-model",
        "browser-agent",
        "page-summarizer",
        "google-session",
        "google-form",
        "google-docs",
        "classroom",
        "gmail-read",
        "youtube-studio",
        "file-index",
        "office-pdf",
        "safety",
        "queue-engine",
        "chat-mode",
        "scheduler",
    ):
        assert by_id[check_id].status == "PASS", f"{check_id} failed: {by_id[check_id]}"

    assert by_id["gmail-send"].status == "MANUAL"
    assert any("Google Form:" in c for c in rep.cleanup_items)
    assert any("Classroom verify PDF:" in c for c in rep.cleanup_items)

    # Confirm ZERO mock class/file/email contents leaked into status.json
    st_text = get_status_json_path().read_text(encoding="utf-8")
    assert "Algorithms 101" not in st_text
    assert "welcome_syllabus.pdf" not in st_text
    assert "Spark verify-all summary" not in st_text
    assert len(resolve_verify_targets(["1", "gmail"])) == 2
