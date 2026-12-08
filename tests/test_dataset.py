"""Tests for Stage 9A: privacy-audited dataset builder, synthetic oracle, opt-in whitelist, filters, and caps."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home, get_spark_home, load_config
from spark_cli.docs.profile import UserProfile, save_user_profile
from spark_cli.main import app
from spark_cli.safety.audit import log_audit_event
from spark_cli.train.dataset import (
    _dedupe_and_cap_actions,
    audit_dataset,
    build_dataset,
    exclude_run_from_dataset,
    get_blocklist_path,
    get_dataset_stats,
    include_run_in_dataset,
    list_included_runs,
)
from spark_cli.train.synth import generate_synthetic_episodes

cli_runner = CliRunner()


def _setup_spark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    return get_spark_home()


def _write_fake_run(
    spark_home: Path,
    run_id: str,
    *,
    recipe: str,
    task: str,
    url: str = "http://127.0.0.1:8080/mock/form",
    success: bool = True,
    steps: list[dict[str, object]] | None = None,
) -> Path:
    rdir = spark_home / "runs" / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "task.json").write_text(
        json.dumps({"run_id": run_id, "recipe": recipe, "task": task, "url": url}),
        encoding="utf-8",
    )
    (rdir / "result.json").write_text(
        json.dumps({"success": success, "result_text": "Done"}),
        encoding="utf-8",
    )
    if steps is not None:
        with (rdir / "steps.jsonl").open("w", encoding="utf-8") as fh:
            for st in steps:
                fh.write(json.dumps(st) + "\n")
    return rdir


def test_opt_in_whitelist_and_private_source_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify opt-in-only export and strict refusal of Gmail, Classroom, notes, letters, Canva, and non-whitelisted or failed runs."""
    spark_home = _setup_spark(tmp_path, monkeypatch)
    cfg = load_config()

    # Allowed completed run (NOT opted in yet)
    _write_fake_run(
        spark_home,
        "run_form_ok",
        recipe="google-form",
        task="recipe:google-form Create mock survey",
        steps=[
            {
                "step": 1,
                "snapshot_hash": "h1",
                "action": {"action": "type", "id": 1, "text": "Survey Title", "clear": True, "submit": False},
                "result": {"ok": True, "changed": True, "message": "Typed", "new_url": "http://127.0.0.1:8080/mock/form"},
                "snapshot": "<page url='http://127.0.0.1:8080/mock/form'><input id=1 label='Title'></page>",
            }
        ],
    )

    # Without opt-in, build_dataset must NOT export real_opt_in examples
    res_no_optin = build_dataset(
        out_dir=spark_home / "dataset" / "no_optin",
        max_examples=40,
        synth_count=40,
        content_count=10,
        config=cfg,
    )
    assert res_no_optin.counts_by_source.get("real_opt_in", 0) == 0

    # Private / disallowed sources MUST raise PermissionError even with include_run_in_dataset
    for idx, (rec, tsk, url) in enumerate(
        [
            ("gmail-search", "Search unread mails", "https://mail.google.com/mail/u/0/"),
            ("classroom-download", "Download class slides", "https://classroom.google.com/"),
            ("notes", "Ask class notes", "http://127.0.0.1/notes"),
            ("google-doc-letter", "Write formal letter", "https://docs.new/"),
            ("fill-template", "Fill Canva template", "https://www.canva.com/"),
            ("youtube-upload", "Upload videos", "https://studio.youtube.com/"),
        ]
    ):
        rid = f"run_priv_{idx}"
        _write_fake_run(spark_home, rid, recipe=rec, task=tsk, url=url, success=True)
        with pytest.raises(PermissionError):
            include_run_in_dataset(rid, config=cfg)

    # Failed whitelisted run refused
    _write_fake_run(spark_home, "run_form_fail", recipe="google-form", task="recipe:google-form failed", success=False)
    with pytest.raises(ValueError, match="success=False"):
        include_run_in_dataset("run_form_fail", config=cfg)

    # Explicit opt-in + exclude works cleanly
    included = include_run_in_dataset("run_form_ok", config=cfg)
    assert included == ["run_form_ok"]
    assert list_included_runs() == ["run_form_ok"]
    assert exclude_run_from_dataset("run_form_ok") == []


def test_quality_filters_recovery_and_per_action_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify failed/no-op/invalid/safety-denied filtering, recovery tagging, deduplication, and per-action share caps."""
    spark_home = _setup_spark(tmp_path, monkeypatch)
    cfg = load_config()

    _write_fake_run(
        spark_home,
        "run_quality_1",
        recipe="data-scraper",
        task="recipe:data-scraper Scrape mock table",
        steps=[
            # 1. Valid step
            {
                "step": 1,
                "snapshot_hash": "h1",
                "action": {"action": "extract", "what": "text"},
                "result": {"ok": True, "changed": True, "message": "Extracted", "new_url": "http://127.0.0.1/t"},
                "snapshot": "<page url='http://127.0.0.1/t'>Table row 1</page>",
            },
            # 2. No-op click (changed=False) -> dropped
            {
                "step": 2,
                "snapshot_hash": "h2",
                "action": {"action": "click", "id": 9},
                "result": {"ok": True, "changed": False, "message": "No change", "new_url": "http://127.0.0.1/t"},
                "snapshot": "<page url='http://127.0.0.1/t'>Static</page>",
            },
            # 3. Safety gate answered "no" -> dropped
            {
                "step": 3,
                "snapshot_hash": "h3",
                "action": {"action": "click", "id": 12},
                "result": {"ok": True, "changed": True, "message": "Done", "new_url": "http://127.0.0.1/t"},
                "snapshot": "<page url='http://127.0.0.1/t'>Delete button</page>",
            },
            # 4. Invalid action dict -> dropped
            {
                "step": 4,
                "snapshot_hash": "h4",
                "action": "NOT_JSON_ACTION",
                "result": {"ok": True, "changed": True, "message": "Bad"},
            },
            # 5. Failed step -> dropped, sets up step 6 as recovery
            {
                "step": 5,
                "snapshot_hash": "h5",
                "action": {"action": "select", "id": 2, "option": "Wrong"},
                "result": {"ok": False, "changed": False, "message": "Option not found", "new_url": "http://127.0.0.1/t"},
                "snapshot": "<page url='http://127.0.0.1/t'><select id=2>Right</select></page>",
            },
            # 6. Corrected step immediately after failure -> kept as 'recovery'
            {
                "step": 6,
                "snapshot_hash": "h6",
                "action": {"action": "select", "id": 2, "option": "Right"},
                "result": {"ok": True, "changed": True, "message": "Selected Right", "new_url": "http://127.0.0.1/t"},
                "snapshot": "<page url='http://127.0.0.1/t'><select id=2>Right</select></page>",
            },
        ],
    )
    log_audit_event("run_quality_1", "click(id=12)", "CAUTION", "no", "User rejected action at safety gate")
    include_run_in_dataset("run_quality_1", config=cfg)

    res = build_dataset(
        out_dir=spark_home / "dataset" / "filtered_out",
        max_examples=100,
        synth_count=50,
        content_count=12,
        config=cfg,
    )
    assert res.counts_by_source.get("real_opt_in", 0) == 1
    assert res.counts_by_source.get("recovery", 0) == 1
    assert res.card_path.exists()
    assert res.audit.passed is True

    # Test per-action cap stops 'click' from dominating when skewed
    skewed = []
    for i in range(40):
        skewed.append(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"click task {i}"},
                    {"role": "assistant", "content": json.dumps({"action": "click", "id": i})},
                ],
                "meta": {"source": "synthetic", "action_type": "click"},
            }
        )
    for i in range(10):
        skewed.append(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"type task {i}"},
                    {"role": "assistant", "content": json.dumps({"action": "type", "id": i, "text": f"v{i}"})},
                ],
                "meta": {"source": "synthetic", "action_type": "type"},
            }
        )
    for i in range(10):
        skewed.append(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"select task {i}"},
                    {"role": "assistant", "content": json.dumps({"action": "select", "id": i, "option": f"o{i}"})},
                ],
                "meta": {"source": "synthetic", "action_type": "select"},
            }
        )
    capped, cap_stats = _dedupe_and_cap_actions(skewed, max_action_share=0.40, seed=7)
    click_count = sum(1 for r in capped if r["meta"]["action_type"] == "click")
    assert cap_stats["action_cap_removed"] > 0
    assert click_count <= len(capped) * 0.41


def test_audit_catches_planted_pii_tokens_profile_and_blocklist_and_seed_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit must catch planted emails, phones, tokens, profile values, and blocklist hits; seed output must be deterministic & schema-valid."""
    spark_home = _setup_spark(tmp_path, monkeypatch)

    # Determinism & negative behaviors
    s_a = generate_synthetic_episodes(120, seed=99)
    s_b = generate_synthetic_episodes(120, seed=99)
    assert s_a == s_b
    actions_present = {r["meta"]["action_type"] for r in s_a}
    assert {"type", "select", "click", "scroll", "ask_user", "finish"} <= actions_present

    # Build clean dataset first and validate Qwen chat JSONL schema
    export_dir = spark_home / "dataset" / "audit_check"
    build_res = build_dataset(out_dir=export_dir, max_examples=60, synth_count=60, content_count=10)
    assert build_res.audit.passed is True
    for p in (build_res.train_path, build_res.val_path, build_res.content_train_path, build_res.content_val_path):
        lines = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines
        for row in lines:
            assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
            parsed_asst = json.loads(row["messages"][2]["content"])
            assert isinstance(parsed_asst, dict)

    # Plant profile values, blocklist term, email, phone, and API token -> audit MUST FAIL!
    save_user_profile(UserProfile(full_name="Synthetic Sender Name", organization="Secret Labs Org", city="Testopolis"))
    get_blocklist_path().write_text("# confidential\nProjectFalconSecret\n", encoding="utf-8")

    poisoned = export_dir / "train.jsonl"
    with poisoned.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"messages": [{"role": "user", "content": "email test@example.org phone 555-321-9876"}]}) + "\n")
        fh.write(json.dumps({"messages": [{"role": "user", "content": "token " + "ghp" + "_FAKEGITHUBTOKEN99887766"}]}) + "\n")
        fh.write(json.dumps({"messages": [{"role": "user", "content": "name Synthetic Sender Name in ProjectFalconSecret"}]}) + "\n")

    audit_res = audit_dataset(export_dir)
    assert audit_res.passed is False
    rules_found = {h.rule for h in audit_res.hits}
    assert {"email", "phone", "github_token", "user_profile_leak", "blocklist_hit"} <= rules_found

    # CLI commands work cleanly
    cli_audit = cli_runner.invoke(app, ["dataset", "audit", str(export_dir)])
    assert cli_audit.exit_code == 1
    assert "FAILED" in re.sub(r"\x1b\[[0-9;]*m", "", cli_audit.output)

    stats_before = get_dataset_stats(export_dir)
    assert stats_before["total_exported"] > 0
    cli_stats = cli_runner.invoke(app, ["dataset", "stats", "--dir", str(export_dir)])
    assert cli_stats.exit_code == 0
