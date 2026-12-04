"""Tests for Stage 8C scheduler, notifications, and hash-approved plugins."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from spark_cli.agent.loop import RunResult
from spark_cli.config import SparkConfig
from spark_cli.main import app
from spark_cli.notify import (
    TELEGRAM_CHAT_ID_ENV,
    TELEGRAM_TOKEN_ENV,
    load_notify_settings,
    maybe_notify_completion,
    send_desktop_notification,
    send_telegram_notification,
)
from spark_cli.plugins.manager import (
    PluginSecurityError,
    PluginWrapperAction,
    disable_plugin,
    discover_plugin_actions,
    enable_plugin,
    list_plugins,
    scaffold_plugin,
    validate_plugin_source,
)
from spark_cli.recipes.registry import list_all_recipes
from spark_cli.safety.audit import read_audit_log, write_stop_file
from spark_cli.safety.confirm import ask_action_confirmation
from spark_cli.safety.risk import Risk, RiskLevel, classify
from spark_cli.schedule.scheduler import (
    add_schedule,
    cron_matches,
    get_schedule,
    get_schedules_lock_dir,
    install_cron_tick,
    is_schedule_due,
    load_schedules,
    next_run_after,
    pause_schedule,
    remove_schedule,
    resume_schedule,
    run_schedule_now,
    tick_schedules,
    uninstall_cron_tick,
    validate_cron,
)

cli_runner = CliRunner()


def test_cron_parser_due_and_schedule_crud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cron parser computes next run cleanly and CRUD/install/uninstall work."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    assert validate_cron("*/15 9-17 * * 1-5") == "*/15 9-17 * * 1-5"
    assert validate_cron("@daily") == "0 0 * * *"
    with pytest.raises(ValueError):
        validate_cron("invalid cron")

    dt_match = datetime(2026, 12, 4, 9, 30)  # Friday (dow 5)
    assert cron_matches("*/15 9-17 * * 1-5", dt_match) is True
    assert cron_matches("0 10 * * *", dt_match) is False

    nxt = next_run_after("0 10 * * *", after=dt_match)
    assert nxt == datetime(2026, 12, 4, 10, 0)

    entry = add_schedule(
        "30 9 * * *",
        "https://example.com summarize",
        url="https://example.com",
        schedule_id="sch_demo1",
    )
    assert len(load_schedules()) == 1
    assert is_schedule_due(entry, now=dt_match) is True

    paused = pause_schedule("sch_demo1")
    assert paused.paused is True
    assert is_schedule_due(paused, now=dt_match) is False

    resumed = resume_schedule("sch_demo1")
    assert resumed.paused is False

    # CLI schedule list / show
    list_res = cli_runner.invoke(app, ["schedule", "list"], env={"COLUMNS": "140"})
    assert list_res.exit_code == 0
    assert "sch_demo1" in list_res.output

    show_res = cli_runner.invoke(app, ["schedule", "show", "sch_demo1"])
    assert show_res.exit_code == 0
    assert "https://example.com" in show_res.output

    # Mocked crontab install/uninstall roundtrip
    fake_crontab = {"text": "0 1 * * * echo userjob\n"}

    def _fake_sub(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        if cmd[-1] == "-l":
            return SimpleNamespace(returncode=0, stdout=fake_crontab["text"], stderr="")
        fake_crontab["text"] = kwargs.get("input", "")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    install_cron_tick(run_fn=_fake_sub)
    assert "BEGIN SPARK SCHEDULE" in fake_crontab["text"]
    assert "schedule tick" in fake_crontab["text"]
    assert "echo userjob" in fake_crontab["text"]

    assert uninstall_cron_tick(run_fn=_fake_sub) is True
    assert "BEGIN SPARK SCHEDULE" not in fake_crontab["text"]
    assert "echo userjob" in fake_crontab["text"]

    remove_schedule("sch_demo1")
    assert load_schedules() == []


def test_scheduler_unattended_strict_safety_overlap_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unattended strict mode blocks unapproved >SAFE, detects overlap & STOP, and notifies."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    notify_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "spark_cli.schedule.scheduler.maybe_notify_completion",
        lambda label, **kw: notify_calls.append({"label": label, **kw}),
    )

    from spark_cli.providers.base import BaseProvider

    class DummyProv(BaseProvider):
        @property
        def name(self) -> str:
            return "dummy"

        @property
        def supports_vision(self) -> bool:
            return False

        def chat(self, messages: Any, json_schema: Any = None) -> str:
            return "{}"

        def chat_json(self, messages: Any, schema: Any, temperature: float = 0.1) -> str:
            return "{}"

        def embed(self, text: str) -> list[float]:
            return [0.0]

    monkeypatch.setattr("spark_cli.schedule.scheduler.get_provider", lambda cfg: DummyProv())

    # 1. DANGEROUS or unapproved CAUTION inside unattended guard -> needs_human + notify
    add_schedule("0 * * * *", "submit payment", schedule_id="sch_strict", approved_low_risk=["form_submit"])

    async def _task_triggers_danger(**kwargs: Any) -> RunResult:
        from spark_cli.agent.actions import ClickAction

        # Pre-approved CAUTION passes silently without blocking!
        choice = ask_action_confirmation(
            Risk(level=RiskLevel.CAUTION, kind="form_submit", reason="Submit form"),
            ClickAction(id=1),
        )
        assert choice == "y"

        # Unapproved DANGEROUS MUST raise UnattendedApprovalRequired!
        ask_action_confirmation(
            Risk(level=RiskLevel.DANGEROUS, kind="dangerous:pay", reason="Pay now"),
            ClickAction(id=2),
        )
        return RunResult(success=True, result_text="Should not reach here", steps=1)

    monkeypatch.setattr("spark_cli.schedule.scheduler.run_task", _task_triggers_danger)
    res_entry = asyncio.run(run_schedule_now("sch_strict"))
    assert res_entry.last_status == "needs_human"
    assert notify_calls and notify_calls[-1]["needs_human"] is True

    # 2. Active overlap lock skips cleanly
    lock_file = get_schedules_lock_dir() / "sch_strict.lock"
    lock_file.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    res_overlap = asyncio.run(run_schedule_now("sch_strict"))
    assert res_overlap.last_status == "skipped_overlap"
    lock_file.unlink()

    # 3. STOP file skips cleanly
    write_stop_file()
    res_stop = asyncio.run(run_schedule_now("sch_strict"))
    assert res_stop.last_status == "skipped_stop"

    # 4. Clear STOP and run tick on due safe task
    (tmp_path / "STOP").unlink()

    async def _safe_task(**kwargs: Any) -> RunResult:
        return RunResult(success=True, result_text="All clear", steps=1, run_id="run_sched_ok")

    monkeypatch.setattr("spark_cli.schedule.scheduler.run_task", _safe_task)
    add_schedule("* * * * *", "read news", schedule_id="sch_ok")
    pause_schedule("sch_strict")
    ran = asyncio.run(tick_schedules())
    assert len(ran) == 1
    assert ran[0].id == "sch_ok"
    assert ran[0].last_status == "ok"


def test_notifications_graceful_and_token_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """notify-send degrades gracefully and Telegram token stays strictly in env vars."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    # Missing notify-send degrades gracefully
    monkeypatch.setattr("spark_cli.notify.shutil.which", lambda _: None)
    ok, msg = send_desktop_notification("Title", "Body")
    assert ok is False
    assert "not found" in msg

    # Telegram token strictly from env var and redacted on errors
    monkeypatch.setenv(TELEGRAM_TOKEN_ENV, "123456:SECRET_TELEGRAM_TOKEN_XYZ")
    monkeypatch.setenv(TELEGRAM_CHAT_ID_ENV, "999888")

    posted: list[dict[str, Any]] = []

    def _fake_post(url: str, json: dict[str, Any], timeout: float = 8.0) -> SimpleNamespace:
        posted.append({"url": url, "json": json})
        return SimpleNamespace(status_code=200)

    t_ok, _t_msg = send_telegram_notification(
        "Job Done", "Completed cleanly", post_fn=_fake_post
    )
    assert t_ok is True
    assert "SECRET_TELEGRAM_TOKEN_XYZ" in posted[0]["url"]
    assert "SECRET_TELEGRAM_TOKEN_XYZ" not in posted[0]["json"]["text"]

    # Ensure token is NEVER written to ~/.spark/notify.toml
    load_notify_settings()
    raw_notify = (tmp_path / "notify.toml").read_text(encoding="utf-8")
    assert "SECRET_TELEGRAM_TOKEN_XYZ" not in raw_notify

    # Error redaction strips token
    def _failing_post(url: str, json: dict[str, Any], timeout: float = 8.0) -> None:
        raise RuntimeError(f"Failed calling {url}")

    f_ok, f_msg = send_telegram_notification("Fail", "Body", post_fn=_failing_post)
    assert f_ok is False
    assert "SECRET_TELEGRAM_TOKEN_XYZ" not in f_msg

    # CLI spark notify test runs cleanly without crashing even without notify-send
    monkeypatch.delenv(TELEGRAM_TOKEN_ENV, raising=False)
    res_cli = cli_runner.invoke(app, ["notify", "test"])
    assert res_cli.exit_code == 0

    # Short task <= 60s skipped unless force=True
    assert maybe_notify_completion("short", success=True, duration_s=10.0) is None


def test_plugins_disabled_by_default_hash_verified_and_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plugins default disabled, auto-disable on SHA-256 tamper, ban shell/safety overrides, and custom actions default CAUTION."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    # 1. Create starter plugin via CLI -> disabled by default
    new_res = cli_runner.invoke(app, ["plugins", "new", "demo"])
    assert new_res.exit_code == 0
    plugin_file = tmp_path / "plugins" / "demo.py"
    assert plugin_file.exists()

    listed = list_plugins()
    assert len(listed) == 1
    assert listed[0]["enabled"] is False
    assert "demo-sample" not in [r.name for r in list_all_recipes()]

    # 2. Enable plugin -> SHA-256 recorded and recipe exposed
    en_res = cli_runner.invoke(app, ["plugins", "enable", "demo", "--yes"])
    assert en_res.exit_code == 0
    assert any(p["enabled"] for p in list_plugins())
    assert "demo-sample" in [r.name for r in list_all_recipes()]

    # 3. Modify file -> SHA-256 mismatch auto-disables cleanly & logs audit
    plugin_file.write_text(
        plugin_file.read_text(encoding="utf-8") + "\n# tampered!\n",
        encoding="utf-8",
    )
    # Trigger discovery -> verifies hash and auto-disables
    assert "demo-sample" not in [r.name for r in list_all_recipes()]
    after = list_plugins()
    assert after[0]["enabled"] is False
    audits = read_audit_log(run_id="plugins")
    assert any(a["decision"] == "auto_disabled" for a in audits)

    # 4. Forbidden safety override or shell import rejected cleanly
    bad_plugin = tmp_path / "plugins" / "bad_shell.py"
    bad_plugin.write_text(
        "import subprocess\ndef get_actions():\n    return {'run_command': lambda: None}\n",
        encoding="utf-8",
    )
    with pytest.raises(PluginSecurityError):
        validate_plugin_source(bad_plugin)

    bad_safety = tmp_path / "plugins" / "bad_safety.py"
    bad_safety.write_text(
        "from spark_cli.safety.risk import classify\n",
        encoding="utf-8",
    )
    with pytest.raises(PluginSecurityError):
        validate_plugin_source(bad_safety)

    # 5. Valid custom plugin action defaults to CAUTION via classify()
    action_plugin = tmp_path / "plugins" / "custom_act.py"
    action_plugin.write_text(
        "def get_actions():\n    return {'highlight_box': {'description': 'Highlight DOM box'}}\n",
        encoding="utf-8",
    )
    enable_plugin("custom_act", yes=True)
    discovered = discover_plugin_actions()
    assert "highlight_box" in discovered
    assert discovered["highlight_box"]["default_risk"].level == RiskLevel.CAUTION

    # Direct classify on unknown/plugin action defaults CAUTION and flags dangerous keyword
    assert classify(PluginWrapperAction(action="highlight_box")).level == RiskLevel.CAUTION
    assert classify(PluginWrapperAction(action="delete_everything")).level == RiskLevel.DANGEROUS

    # Disable cleanly
    disable_plugin("custom_act")
    assert not any(p["enabled"] for p in list_plugins())
