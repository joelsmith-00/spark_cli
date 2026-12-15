"""Tests for Part 7.5A allowlisted file tools, trash/restore, bulk preview, risk rules, and audit logs."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.agent.actions import (
    ACTION_JSON_SCHEMA,
    FsCopyAction,
    FsFindAction,
    FsListAction,
    FsMoveAction,
    FsReadAction,
    FsTrashAction,
    parse_action,
)
from spark_cli.config import ensure_spark_home
from spark_cli.files.tools import (
    bulk_move,
    bulk_trash,
    copy,
    file_info,
    find,
    list_dir,
    list_trash,
    make_dir,
    move,
    parse_size,
    read_text,
    rename,
    restore,
    trash,
)
from spark_cli.main import app
from spark_cli.safety import add_allowed_root, classify, evaluate_policy, read_audit_log
from spark_cli.safety.policy import DomainPolicy, SafetyMode
from spark_cli.safety.risk import RiskLevel

runner = CliRunner()


def _setup_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Configure isolated HOME and one allowed workspace folder inside tmp_path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    allowed = tmp_path / "workspace"
    allowed.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(allowed))
    return allowed, outside


def test_allowlist_and_escape_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify outside roots, ../ traversal, and symlink escapes are all denied cleanly."""
    allowed, outside = _setup_roots(tmp_path, monkeypatch)
    secret_out = outside / "secret.txt"
    secret_out.write_text("top secret", encoding="utf-8")

    # Outside path denied with friendly CLI hint
    with pytest.raises(PermissionError, match="spark access add"):
        asyncio.run(read_text(secret_out))

    # Relative ../ escape from allowed folder denied
    traversal = allowed / ".." / "outside" / "secret.txt"
    with pytest.raises(PermissionError):
        asyncio.run(read_text(traversal))

    # Symlink inside allowed folder pointing outside denied on direct access and skipped in find()
    escape_link = allowed / "sneaky_link.txt"
    escape_link.symlink_to(secret_out)
    with pytest.raises(PermissionError):
        asyncio.run(read_text(escape_link))
    with pytest.raises(PermissionError):
        asyncio.run(copy(escape_link, allowed / "copy.txt"))

    real_ok = allowed / "notes.txt"
    real_ok.write_text("hello spark", encoding="utf-8")
    listed = asyncio.run(list_dir(allowed))
    assert [e.name for e in listed] == ["notes.txt"]
    found = asyncio.run(find(allowed))
    assert [e.name for e in found] == ["notes.txt"]

    # Audit log recorded both allowed and blocked operations
    audit_entries = read_audit_log(limit=20)
    assert any(e["risk_level"] == "BLOCKED" and e["decision"] == "blocked" for e in audit_entries)
    assert any(e["action"].startswith("fs_find(") and e["decision"] == "allowed" for e in audit_entries)


def test_protected_dirs_denied_even_inside_allowed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protected folders (.ssh, .gnupg, .config, .aws, .spark/profiles) remain denied even inside HOME."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    from spark_cli.safety.paths import AccessPolicy, save_access_policy

    save_access_policy(AccessPolicy(allowed_roots=[str(tmp_path)]))

    for rel in (".ssh/id_rsa", ".gnupg/trustdb.gpg", ".config/app.conf", ".aws/credentials", ".spark/profiles/default/cookies"):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("sensitive", encoding="utf-8")
        with pytest.raises(PermissionError, match="protected directory"):
            asyncio.run(read_text(target))
        with pytest.raises(PermissionError, match="protected directory"):
            asyncio.run(trash(target))


def test_trash_and_restore_roundtrip_no_permanent_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trash moves files to ~/.spark/trash/<date>/ with manifest and restore brings them back."""
    allowed, _ = _setup_roots(tmp_path, monkeypatch)
    sample = allowed / "report.txt"
    sample.write_text("important content", encoding="utf-8")

    trashed = asyncio.run(trash(sample))
    assert not sample.exists()
    assert Path(trashed.trash_path).exists()
    assert "trash" in trashed.trash_path

    in_trash = asyncio.run(list_trash())
    assert len(in_trash) == 1
    assert in_trash[0].id == trashed.id

    restored = asyncio.run(restore(trashed.id))
    assert restored == sample.resolve()
    assert sample.read_text(encoding="utf-8") == "important content"
    assert not Path(trashed.trash_path).exists()
    assert asyncio.run(list_trash()) == []


def test_overwrite_protection_on_copy_move_rename_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing destinations require confirmation before overwriting."""
    allowed, _ = _setup_roots(tmp_path, monkeypatch)
    src = allowed / "a.txt"
    dst = allowed / "b.txt"
    src.write_text("new data", encoding="utf-8")
    dst.write_text("existing data", encoding="utf-8")

    # Non-interactive default refuses overwrite cleanly
    with pytest.raises(FileExistsError):
        asyncio.run(copy(src, dst))
    assert dst.read_text(encoding="utf-8") == "existing data"

    # Declined callback refuses overwrite cleanly
    with pytest.raises(FileExistsError):
        asyncio.run(move(src, dst, confirm_overwrite=lambda _p: False))
    assert src.exists()
    assert dst.read_text(encoding="utf-8") == "existing data"

    # Confirmed callback overwrites cleanly
    copied = asyncio.run(copy(src, dst, confirm_overwrite=lambda _p: True))
    assert copied == dst.resolve()
    assert dst.read_text(encoding="utf-8") == "new data"

    # Rename refuses colliding filename unless confirmed
    c = allowed / "c.txt"
    c.write_text("c data", encoding="utf-8")
    with pytest.raises(FileExistsError):
        asyncio.run(rename(c, "b.txt", overwrite=False))
    renamed = asyncio.run(rename(c, "d.txt"))
    assert renamed.name == "d.txt"
    assert not c.exists()

    # Restore also refuses silently overwriting if file re-appeared unless confirmed
    t_ent = asyncio.run(trash(renamed))
    renamed.write_text("recreated", encoding="utf-8")
    with pytest.raises(FileExistsError):
        asyncio.run(restore(t_ent.id))
    asyncio.run(restore(t_ent.id, confirm_overwrite=lambda _p: True))
    assert renamed.read_text(encoding="utf-8") == "c data"


def test_bulk_move_and_trash_require_preview_confirm_over_3_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bulk actions touching >3 files show a preview table and abort if declined."""
    allowed, _ = _setup_roots(tmp_path, monkeypatch)
    src_files: list[Path] = []
    for i in range(4):
        f = allowed / f"item_{i}.txt"
        f.write_text(f"payload {i}", encoding="utf-8")
        src_files.append(f)

    target_dir = asyncio.run(make_dir(allowed / "archive"))
    seen_counts: list[int] = []

    def _deny(items, _op):
        seen_counts.append(len(items))
        return False

    with pytest.raises(PermissionError, match="cancelled"):
        asyncio.run(bulk_move(src_files, target_dir, confirm_bulk=_deny))
    assert seen_counts == [4]
    assert all(f.exists() for f in src_files)

    # Approving executes all 4 moves
    moved = asyncio.run(bulk_move(src_files, target_dir, confirm_bulk=lambda items, _op: len(items) == 4))
    assert len(moved) == 4
    assert all((target_dir / f"item_{i}.txt").exists() for i in range(4))

    # Bulk trash on 4 files also asks preview confirmation
    trashed = asyncio.run(bulk_trash(moved, confirm_bulk=lambda items, op: op == "trash" and len(items) == 4))
    assert len(trashed) == 4
    assert all(not p.exists() for p in moved)


def test_find_filters_read_text_limit_and_video_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify extension/size filters, bounded read_text, and ffprobe duration lookup."""
    allowed, _ = _setup_roots(tmp_path, monkeypatch)
    big = allowed / "clip.mp4"
    big.write_bytes(b"0" * 2048)
    small = allowed / "tiny.mp4"
    small.write_bytes(b"0" * 100)
    doc = allowed / "readme.txt"
    doc.write_text("line1\nline2\nline3", encoding="utf-8")

    assert parse_size("10MB") == 10 * 1024 * 1024
    matched = asyncio.run(find(allowed, ext="mp4", min_size="1KB"))
    assert [m.name for m in matched] == ["clip.mp4"]

    limited = asyncio.run(read_text(doc, max_bytes=5))
    assert limited.startswith("line1")
    assert "[truncated" in limited

    fake_proc = subprocess.CompletedProcess(args=["ffprobe"], returncode=0, stdout="12.5\n", stderr="")
    with patch("spark_cli.files.tools.shutil.which", return_value="/usr/bin/ffprobe"):
        with patch("spark_cli.files.tools.subprocess.run", return_value=fake_proc):
            info = asyncio.run(file_info(big))
    assert info.duration_s == pytest.approx(12.5)
    assert info.duration_human == "0:12"


def test_fs_agent_actions_schema_and_stage6_risk_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fs_* actions parse via schema and classify SAFE/CAUTION/DANGEROUS/BLOCKED properly."""
    allowed, outside = _setup_roots(tmp_path, monkeypatch)
    schema_str = json.dumps(ACTION_JSON_SCHEMA)
    for name in ("fs_list", "fs_find", "fs_read", "fs_copy", "fs_move", "fs_trash"):
        assert name in schema_str

    f_in = allowed / "doc.txt"
    f_in.write_text("hi", encoding="utf-8")
    f_out = outside / "nope.txt"

    assert classify(parse_action(json.dumps({"action": "fs_list", "path": str(allowed)}))).level == RiskLevel.SAFE
    assert classify(FsFindAction(path=str(allowed), ext="txt")).level == RiskLevel.SAFE
    assert classify(FsReadAction(path=str(f_in))).level == RiskLevel.SAFE
    assert classify(FsCopyAction(src=str(f_in), dst=str(allowed / "doc2.txt"))).level == RiskLevel.CAUTION
    assert classify(FsMoveAction(src=str(f_in), dst=str(allowed / "doc2.txt"))).level == RiskLevel.CAUTION
    assert classify(FsTrashAction(path=str(f_in))).level == RiskLevel.DANGEROUS

    # Outside allowed root -> BLOCKED even in YOLO mode!
    blk = classify(FsTrashAction(path=str(f_out)))
    assert blk.level == RiskLevel.BLOCKED
    yolo_decision = evaluate_policy(
        risk=blk,
        url="",
        policy=DomainPolicy(),
        mode="yolo",
        remembered_caution_kinds=set(),
    )
    assert yolo_decision.decision == "block"


def test_cli_files_commands_and_access_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `spark files` CLI commands and friendly `spark access add` hint on denied folders."""
    allowed, outside = _setup_roots(tmp_path, monkeypatch)
    f = allowed / "demo.txt"
    f.write_text("cli body", encoding="utf-8")

    res_ls = runner.invoke(app, ["files", "ls", str(allowed)])
    assert res_ls.exit_code == 0
    assert "demo.txt" in res_ls.stdout

    res_denied = runner.invoke(app, ["files", "ls", str(outside)])
    assert res_denied.exit_code == 1
    assert "spark access add" in res_denied.stdout

    res_trash = runner.invoke(app, ["files", "trash", str(f), "--yes"])
    assert res_trash.exit_code == 0
    assert not f.exists()

    res_tlist = runner.invoke(app, ["files", "trash-list"])
    assert res_tlist.exit_code == 0
    assert "demo.txt" in res_tlist.stdout
