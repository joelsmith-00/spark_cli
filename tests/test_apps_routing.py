"""Tests for Part 7.5D app launching allowlist, task routing, and no-shell guarantees."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.agent.actions import ACTION_JSON_SCHEMA
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.files import classify_local_route
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe
from spark_cli.recipes.runner import try_route_and_run_recipe
from spark_cli.safety import add_allowed_root, read_audit_log
from spark_cli.system import (
    add_allowed_app,
    get_apps_toml_path,
    load_apps_policy,
    open_app,
    open_path,
)

runner = CliRunner()


class FakeRoutingProvider(BaseProvider):
    name = "fake"
    model = "fake-3b"

    def chat(self, messages, **kwargs) -> str:  # type: ignore[override]
        return "{}"

    def chat_json(self, messages, schema, temperature=0.0) -> str:  # type: ignore[override]
        return "{}"

    def embed(self, texts):  # type: ignore[override]
        return [[0.1, 0.2] for _ in texts]

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def supports_vision(self) -> bool:
        return False


def test_routing_table_youtube_and_local_files_and_confirmation_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify natural-language routing for youtube-upload, PDF file listing, and confirmation screen decline."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    cfg = load_config()

    # 1. YouTube bulk upload prompt routes to youtube-upload and cancels cleanly on 'n'
    yt_prompt = "upload all videos in ~/Videos/YouTube to youtube"
    matched_recipe, score = match_recipe(yt_prompt, config=cfg, provider=None)
    assert matched_recipe is not None
    assert matched_recipe.name == "youtube-upload"
    assert score >= 0.55

    extracted = asyncio.run(
        extract_recipe_inputs(matched_recipe, yt_prompt, None, FakeRoutingProvider())
    )
    assert extracted["folder"] == "~/Videos/YouTube"
    assert extracted["visibility"] == "private"
    assert extracted["made_for_kids"] is None

    from rich.console import Console

    res = asyncio.run(
        try_route_and_run_recipe(
            yt_prompt,
            None,
            provider=FakeRoutingProvider(),
            config=cfg,
            console=Console(quiet=True),
            input_fn=lambda _prompt: "n",
        )
    )
    assert res is not None
    assert res.outputs.get("cancelled") is True

    # 2. "list the pdf files in <folder>" routes cleanly to file tools via CLI
    docs_dir = tmp_path / "Docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "lecture1.pdf").write_text("%PDF", encoding="utf-8")
    (docs_dir / "ignore.txt").write_text("txt", encoding="utf-8")
    add_allowed_root(str(docs_dir))

    local_route = classify_local_route(f"list the pdf files in {docs_dir}")
    assert local_route == {"route": "files_find", "path": str(docs_dir), "ext": "pdf"}

    cli_res = runner.invoke(app, [f"list the pdf files in {docs_dir}"])
    assert cli_res.exit_code == 0
    assert "lecture1.pdf" in cli_res.stdout
    assert "ignore.txt" not in cli_res.stdout


def test_apps_allowlist_open_path_and_gtk_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ~/.spark/apps.toml defaults, allowlist checks on open_path/open_app, and gtk-launch."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()

    pol = load_apps_policy()
    assert get_apps_toml_path().exists()
    assert {"browser", "file_manager", "text_editor"} <= set(pol.apps.keys())

    allowed_dir = tmp_path / "files"
    allowed_dir.mkdir()
    sample = allowed_dir / "note.txt"
    sample.write_text("hello", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    add_allowed_root(str(allowed_dir))

    launched: list[tuple[list[str], dict]] = []

    def fake_popen(cmd, **kwargs):
        launched.append((list(cmd), dict(kwargs)))
        return None

    # Allowlisted path opens with xdg-open and shell=False
    with patch("spark_cli.system.apps.shutil.which", return_value="/usr/bin/xdg-open"):
        opened = open_path(sample, launcher=fake_popen)
    assert opened == sample.resolve()
    assert launched[-1][0] == ["/usr/bin/xdg-open", str(sample.resolve())]
    assert launched[-1][1]["shell"] is False

    # Outside root or protected path rejected
    with pytest.raises(PermissionError):
        open_path(outside, launcher=fake_popen)
    ssh_key = tmp_path / ".ssh" / "id_rsa"
    ssh_key.parent.mkdir(parents=True, exist_ok=True)
    ssh_key.write_text("key", encoding="utf-8")
    with pytest.raises(PermissionError):
        open_path(ssh_key, launcher=fake_popen)

    # Disallowed apps and shell-injection payloads blocked cleanly
    for bad in ("bash", "rm", "curl", "python3", "firefox; rm -rf /", "/bin/sh"):
        with pytest.raises(PermissionError):
            open_app(bad, launcher=fake_popen)

    # Desktop entry uses gtk-launch with shell=False; targets still pass check_path
    add_allowed_app("file_manager", "org.gnome.Nautilus.desktop")
    with patch("spark_cli.system.apps.shutil.which", return_value="/usr/bin/gtk-launch"):
        cmd = open_app("org.gnome.Nautilus.desktop", target=allowed_dir, launcher=fake_popen)
    assert cmd == ["/usr/bin/gtk-launch", "org.gnome.Nautilus.desktop", str(allowed_dir.resolve())]
    assert launched[-1][1]["shell"] is False

    with pytest.raises(PermissionError):
        open_app("org.gnome.Nautilus.desktop", target=outside, launcher=fake_popen)

    audit = read_audit_log(limit=20)
    assert any(a["risk_level"] == "BLOCKED" and "open_app" in a["action"] for a in audit)


def test_no_arbitrary_run_command_tool_in_agent_schema() -> None:
    """Confirm Spark agent schema never exposes any shell/run-command execution tool."""
    schema_actions = {v["properties"]["action"]["const"] for v in ACTION_JSON_SCHEMA["oneOf"]}
    for forbidden in ("run_command", "shell", "bash", "exec", "system"):
        assert forbidden not in schema_actions
    schema_text = json.dumps(ACTION_JSON_SCHEMA).lower()
    assert "run_command" not in schema_text
