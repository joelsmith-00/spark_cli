"""Stage 15D tests: truncated allowlist errors, interactive [y/n] allowlist flow, prune, and accept cleanup."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import re
from typing import Any

import pymupdf
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.accept import run_acceptance_suite
from spark_cli.config import ensure_spark_home
from spark_cli.main import app
from spark_cli.safety.paths import (
    AccessPolicy,
    OutsideAllowedRootsError,
    add_allowed_root,
    check_path,
    find_prunable_allowed_roots,
    get_access_toml_path,
    list_allowed_roots,
    save_access_policy,
)
from spark_cli.ui.session import InteractiveSession

cli_runner = CliRunner()


def _create_sample_flat_form_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(pymupdf.Point(54, 60), "Sample Form", fontsize=14, fontname="hebo")
    pg.insert_text(pymupdf.Point(54, 110), "Name: _______________________", fontsize=11, fontname="helv")
    pg.insert_text(pymupdf.Point(54, 150), "Email: ______________________", fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


def test_check_path_error_caps_roots_at_five_and_suggests_access_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permission error shows at most 5 roots, '+N more', and suggests `spark access list`."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    for idx in range(8):
        d = tmp_path / f"root_{idx}"
        d.mkdir()
        add_allowed_root(str(d))

    outside_dir = tmp_path / "other_folder"
    outside_dir.mkdir()
    outside_file = outside_dir / "doc.pdf"
    outside_file.write_bytes(b"%PDF-1.4")

    roots = list_allowed_roots()
    expected_extra = len(roots) - 5
    assert expected_extra > 0

    with pytest.raises(OutsideAllowedRootsError) as exc_info:
        check_path(outside_file, mode="read")

    msg = str(exc_info.value)
    assert f"+{expected_extra} more" in msg
    assert "spark access list" in msg
    assert str(outside_dir.resolve()) in msg
    assert roots[0] in msg
    assert roots[4] in msg
    assert roots[-1] not in msg


def test_access_prune_cli_lists_confirms_and_removes_missing_and_tmp_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark access prune` removes missing & /tmp roots after confirmation, keeping valid folders."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    keep_dir = Path(__file__).resolve().parent
    missing_dir = keep_dir / "_nonexistent_stage15d_missing_dir"
    tmp_real = Path("/tmp/spark_stage15d_prune_test_dir")
    tmp_real.mkdir(parents=True, exist_ok=True)

    try:
        save_access_policy(
            AccessPolicy(allowed_roots=[str(keep_dir), str(missing_dir), str(tmp_real)])
        )

        # Declining confirmation changes nothing
        res_no = cli_runner.invoke(app, ["access", "prune"], input="n\n")
        assert res_no.exit_code == 0
        assert "Aborted prune" in res_no.output
        assert len(find_prunable_allowed_roots()) == 2

        # Confirming removes missing + /tmp roots and reports before/after counts
        res_yes = cli_runner.invoke(app, ["access", "prune"], input="y\n")
        assert res_yes.exit_code == 0
        plain_yes = re.sub(r"\x1b\[[0-9;]*m", "", res_yes.output)
        assert "Before: 3 -> After: 1" in plain_yes
        assert str(keep_dir.resolve()) in list_allowed_roots()
        assert str(tmp_real.resolve()) not in list_allowed_roots()
        assert str(missing_dir.resolve()) not in list_allowed_roots()
        assert find_prunable_allowed_roots() == []
    finally:
        if tmp_real.exists():
            tmp_real.rmdir()


def test_interactive_session_yn_adds_folder_and_continues_fill_pdf_without_retyping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interactive [y/n] prompt on outside folder adds it on 'y' and completes the SAME task."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    allowed_home = tmp_path / "AllowedBase"
    allowed_home.mkdir()
    add_allowed_root(str(allowed_home))

    ext_dir = tmp_path / "Downloads"
    ext_dir.mkdir()
    sample_pdf = ext_dir / "v2.pdf"
    _create_sample_flat_form_pdf(sample_pdf)

    prompts_seen: list[str] = []

    def _fake_input(prompt: str = "") -> str:
        prompts_seen.append(prompt)
        if "is not allowed yet. Add it now? [y/n]" in prompt:
            return "y"
        return "y"

    monkeypatch.setattr("builtins.input", _fake_input)

    out_buf = StringIO()
    con = Console(file=out_buf, force_terminal=False, no_color=True)
    sess = InteractiveSession(console=con, input_fn=_fake_input)

    out_pdf = ext_dir / "v2-filled.pdf"
    keep_going = sess.handle_line(
        f'/fill-pdf --ref "{sample_pdf}" --text "Name: Test Person; Email: test@example.com" --out "{out_pdf}" --yes'
    )
    assert keep_going is True
    assert any(f"{ext_dir.resolve()} is not allowed yet. Add it now? [y/n]" in p for p in prompts_seen)
    assert str(ext_dir.resolve()) in list_allowed_roots()
    assert out_pdf.exists()


def test_interactive_session_nl_task_yn_recovers_and_completes_without_retyping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Natural-language task raising OutsideAllowedRootsError prompts [y/n] and resumes on 'y'."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()
    (tmp_path / ".spark" / "config.toml").write_text(
        'provider = "fake"\n',
        encoding="utf-8",
    )

    ext_dir = tmp_path / "Downloads"
    ext_dir.mkdir()
    memo = ext_dir / "v2.txt"
    memo.write_text("Test Person summary content.\n", encoding="utf-8")

    prompts_seen: list[str] = []

    def _fake_input(prompt: str = "") -> str:
        prompts_seen.append(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", _fake_input)
    out_buf = StringIO()
    con = Console(file=out_buf, force_terminal=False, no_color=True)
    sess = InteractiveSession(console=con, input_fn=_fake_input)

    keep_going = sess.handle_line(f'search files in "{ext_dir}" for summary')
    assert keep_going is True
    assert any(f"{ext_dir.resolve()} is not allowed yet. Add it now? [y/n]" in p for p in prompts_seen)
    assert str(ext_dir.resolve()) in list_allowed_roots()
    assert "v2.txt" in out_buf.getvalue() or "Search Results" in out_buf.getvalue() or "Added allowed root" in out_buf.getvalue()


def test_interactive_session_yn_cancel_and_at_mention_and_blocks_sensitive_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Answering 'n' declines adding; @path prompts [y/n] when outside; ~/.ssh never prompts [y/n]."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    dl = tmp_path / "Downloads"
    dl.mkdir()
    note = dl / "memo.txt"
    note.write_text("hello world", encoding="utf-8")

    # 1. Declining [y/n] leaves allowlist unchanged
    prompts_no: list[str] = []
    out_buf = StringIO()
    con = Console(file=out_buf, force_terminal=False, no_color=True)
    sess_no = InteractiveSession(
        console=con,
        input_fn=lambda p: (prompts_no.append(p), "n")[1],
    )
    sess_no.handle_line(f'/pdf-analyze "{note}"')
    assert len(prompts_no) == 1
    assert "is not allowed yet. Add it now? [y/n]" in prompts_no[0]
    assert str(dl.resolve()) not in list_allowed_roots()

    # 2. @path attachment adds on 'y' and proceeds to run_task
    called_tasks: list[str] = []
    monkeypatch.setattr(
        "spark_cli.ui.session.InteractiveSession.handle_task_input",
        lambda self, cmd: (called_tasks.append(cmd), True)[1],
    )
    prompts_yes: list[str] = []
    sess_yes = InteractiveSession(
        console=con,
        input_fn=lambda p: (prompts_yes.append(p), "y")[1],
    )
    sess_yes.handle_line(f"summarize @{note}")
    assert len(prompts_yes) == 1
    assert str(note.resolve()) in called_tasks[0]
    assert str(dl.resolve()) in list_allowed_roots()

    # 3. Protected ~/.ssh path NEVER triggers [y/n] add prompt
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    ssh_key = ssh_dir / "id_rsa"
    ssh_key.write_text("PRIVATE", encoding="utf-8")
    prompts_ssh: list[str] = []
    sess_ssh = InteractiveSession(
        console=con,
        input_fn=lambda p: (prompts_ssh.append(p), "y")[1],
    )
    sess_ssh.handle_line(f"read @{ssh_key}")
    assert prompts_ssh == []
    assert "protected directory" in out_buf.getvalue()


def test_accept_suite_leaves_access_toml_unchanged_even_on_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark accept` leaves access.toml untouched after normal runs, list-only, and crashes."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    ensure_spark_home()

    keep = tmp_path / "RealDocs"
    keep.mkdir()
    add_allowed_root(str(keep))
    before_bytes = get_access_toml_path().read_bytes()
    before_roots = list(list_allowed_roots())

    buf = StringIO()
    con = Console(file=buf, no_color=True)

    # 1. --list path leaves access.toml unchanged
    ok_list, _, _ = run_acceptance_suite(
        features=["office"],
        mock_only=True,
        list_only=True,
        console=con,
    )
    assert ok_list is True
    assert get_access_toml_path().read_bytes() == before_bytes

    # 2. Normal mock suite leaves access.toml unchanged
    ok_run, _, _ = run_acceptance_suite(
        features=["office"],
        repeat=1,
        mock_only=True,
        pty_runner=lambda turns, **_kw: (0, "ok"),
        console=con,
    )
    assert len(list_allowed_roots()) == len(before_roots)
    assert get_access_toml_path().read_bytes() == before_bytes

    # 3. Simulated crash / KeyboardInterrupt inside runner leaves access.toml unchanged
    def _crashing_pty(*_args: Any, **_kwargs: Any) -> tuple[int, str]:
        raise KeyboardInterrupt("simulated ctrl+c")

    with pytest.raises(KeyboardInterrupt):
        run_acceptance_suite(
            features=["office"],
            repeat=1,
            mock_only=True,
            pty_runner=_crashing_pty,
            console=con,
        )
    assert get_access_toml_path().read_bytes() == before_bytes
    assert list_allowed_roots() == before_roots
