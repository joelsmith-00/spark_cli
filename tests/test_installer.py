"""Stage 18A tests: install.sh dry-run/RAM/Python/idempotency/uninstall, AI prompt guardrails, and spark update."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home
from spark_cli.main import app
from spark_cli.updater import apply_update, check_for_updates, parse_semver

cli_runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALL_SH = REPO_ROOT / "install.sh"


def _make_mock_python(bin_dir: Path, version_str: str) -> Path:
    py = bin_dir / "mock_python3"
    py.write_text(
        f"""#!/usr/bin/env bash
if [ "${{1:-}}" = "-c" ]; then
    echo "{version_str}"
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return py


def test_install_sh_syntax_dry_run_os_branches_and_ram_tiers(tmp_path: Path) -> None:
    """bash -n passes; --dry-run tests apt/dnf/brew and RAM->model table without writing files."""
    syn = subprocess.run(["bash", "-n", str(INSTALL_SH)], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr

    home_dir = tmp_path / "home"
    home_dir.mkdir()
    cases = [
        ("Linux", "apt", "6", "qwen2.5:3b-instruct", "qwen2.5:1.5b-instruct"),
        ("Linux", "dnf", "12", "qwen2.5:7b-instruct", "qwen2.5:1.5b-instruct"),
        ("Darwin", "brew", "24", "qwen2.5:14b-instruct", "qwen2.5:3b-instruct"),
    ]
    for os_name, pkg_mgr, ram_gb, exp_main, exp_fast in cases:
        env = os.environ.copy()
        env.update(
            {
                "HOME": str(home_dir),
                "SPARK_HOME": str(home_dir / ".spark"),
                "SPARK_MOCK_OS": os_name,
                "SPARK_MOCK_PKG_MGR": pkg_mgr,
                "SPARK_MOCK_RAM_GB": ram_gb,
            }
        )
        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--dry-run"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert exp_main in res.stdout
        assert exp_fast in res.stdout
        assert "nomic-embed-text" in res.stdout
        assert "Dry run complete" in res.stdout
        assert not (home_dir / ".local").exists()
        assert not (home_dir / ".spark").exists()


def test_install_sh_refuses_python_below_3_11(tmp_path: Path) -> None:
    """Installer refuses Python < 3.11 cleanly with OS-specific command and never installs Python."""
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    old_py = _make_mock_python(mock_bin, "3.10")

    for pkg_mgr, expected_cmd in (
        ("apt", "sudo apt install -y python3.11"),
        ("dnf", "sudo dnf install -y python3.11"),
        ("brew", "brew install python@3.11"),
    ):
        env = os.environ.copy()
        env.update(
            {
                "HOME": str(home_dir),
                "SPARK_HOME": str(home_dir / ".spark"),
                "SPARK_PYTHON": str(old_py),
                "SPARK_MOCK_OS": "Darwin" if pkg_mgr == "brew" else "Linux",
                "SPARK_MOCK_PKG_MGR": pkg_mgr,
            }
        )
        res = subprocess.run(
            ["bash", str(INSTALL_SH), "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert "3.11" in res.stderr
        assert expected_cmd in res.stderr


def test_install_sh_idempotent_and_safe_uninstall(tmp_path: Path) -> None:
    """Simulated install creates venv + launcher idempotently; --uninstall preserves ~/.spark & workspace unless asked."""
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    install_dir = tmp_path / "custom_install"
    venv_bin = install_dir / "venv" / "bin"
    venv_bin.mkdir(parents=True)

    # Pre-seed a fast mock venv (avoids downloading packages offline) with stub python, playwright, and spark
    fake_py = venv_bin / "python"
    fake_py.write_text(
        """#!/usr/bin/env bash
if [ "${1:-}" = "-c" ]; then
    mkdir -p "${SPARK_HOME:-${HOME}/.spark}"
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_py.chmod(fake_py.stat().st_mode | stat.S_IEXEC)

    fake_pw = venv_bin / "playwright"
    fake_pw.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_pw.chmod(fake_pw.stat().st_mode | stat.S_IEXEC)

    fake_spark = venv_bin / "spark"
    fake_spark.write_text("#!/usr/bin/env bash\necho \"MOCK_SPARK $*\"\nexit 0\n", encoding="utf-8")
    fake_spark.chmod(fake_spark.stat().st_mode | stat.S_IEXEC)

    work_repo = tmp_path / "repo"
    work_repo.mkdir()
    shutil.copy2(INSTALL_SH, work_repo / "install.sh")
    (work_repo / "pyproject.toml").write_text("[project]\nname='spark_cli'\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "HOME": str(home_dir),
            "SPARK_HOME": str(home_dir / ".spark"),
            "PATH": f"{home_dir / '.local' / 'bin'}:{os.environ.get('PATH', '')}",
        }
    )

    # 1st run (reuses pre-seeded venv cleanly) + 2nd run idempotently
    for _ in range(2):
        res = subprocess.run(
            ["bash", str(work_repo / "install.sh"), "--yes", "--no-ollama", "--no-optional", "--dir", str(install_dir)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout
        assert (home_dir / ".local" / "bin" / "spark").is_file()
        assert (home_dir / ".spark" / "install.log").is_file()

    # Seed user data in ~/.spark & workspace to prove --uninstall --yes NEVER deletes user data silently
    ws_dir = home_dir / "Videos" / "spark"
    ws_dir.mkdir(parents=True)
    (ws_dir / "keep_me.txt").write_text("user data", encoding="utf-8")
    (home_dir / ".spark" / "config.toml").write_text('model = "qwen2.5:3b-instruct"\n', encoding="utf-8")

    res_un = subprocess.run(
        ["bash", str(work_repo / "install.sh"), "--uninstall", "--yes", "--dir", str(install_dir)],
        env=env,
        input="",
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_un.returncode == 0, res_un.stderr
    assert not install_dir.exists()
    assert not (home_dir / ".local" / "bin" / "spark").exists()
    assert (home_dir / ".spark" / "config.toml").is_file()
    assert (ws_dir / "keep_me.txt").is_file()


def test_ai_install_prompt_agents_llms_and_docs_guardrails() -> None:
    """Verify docs/INSTALL_WITH_AI.md, AGENTS.md, llms.txt, WINDOWS.md, and PROJECT_STRUCTURE.md exist with guardrails."""
    ai_doc = REPO_ROOT / "docs" / "INSTALL_WITH_AI.md"
    agents_doc = REPO_ROOT / "AGENTS.md"
    llms_doc = REPO_ROOT / "llms.txt"
    win_doc = REPO_ROOT / "docs" / "WINDOWS.md"
    struct_doc = REPO_ROOT / "docs" / "PROJECT_STRUCTURE.md"

    for doc in (ai_doc, agents_doc, llms_doc, win_doc, struct_doc):
        assert doc.is_file(), f"Missing doc: {doc}"

    ai_txt = ai_doc.read_text(encoding="utf-8")
    for required in (
        "REPO_URL",
        "install.sh",
        "--dry-run",
        "sudo",
        "Ollama",
        "spark login google",
        "~/.local/share/spark-cli",
        "~/.spark",
        "~/.local/bin",
        "~/Videos/spark",
        "spark selftest",
        "spark doctor",
        "passwords",
        "tokens",
        "stop immediately",
        "checklist",
    ):
        assert required.lower() in ai_txt.lower(), f"Missing guardrail phrase '{required}' in INSTALL_WITH_AI.md"

    assert "WSL2" in win_doc.read_text(encoding="utf-8")
    assert "untested" in win_doc.read_text(encoding="utf-8").lower()


def test_updater_version_check_and_interactive_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spark version --check and spark update use mocked GitHub API and never auto-update without consent."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("SPARK_REPO_URL", "https://github.com/example-org/spark-demo")
    ensure_spark_home()

    assert parse_semver("v1.2.3") == (1, 2, 3)

    fake_release_newer = {
        "tag_name": "v9.9.0",
        "html_url": "https://github.com/example-org/spark-demo/releases/tag/v9.9.0",
        "zipball_url": "https://github.com/example-org/spark-demo/archive/v9.9.0.zip",
        "body": "## Highlights\n- Improved installer and safety checks",
    }

    chk = check_for_updates(
        repo_url="https://github.com/example-org/spark-demo",
        current_version="1.0.0",
        fetch_fn=lambda _url: fake_release_newer,
    )
    assert chk.update_available is True
    assert chk.release is not None and chk.release.tag_name == "v9.9.0"

    # CLI `spark version --check`
    with patch("spark_cli.updater._default_fetch_release", return_value=fake_release_newer):
        res_ver = cli_runner.invoke(app, ["version", "--check"])
    assert res_ver.exit_code == 0
    plain_ver = re.sub(r"\x1b\[[0-9;]*m", "", res_ver.output)
    assert "Update available: v9.9.0" in plain_ver

    # CLI `spark update` declined -> apply_update must NOT run
    with (
        patch("spark_cli.updater._default_fetch_release", return_value=fake_release_newer),
        patch("spark_cli.updater.apply_update", side_effect=AssertionError("Must not update when declined!")) as _m,
        patch("builtins.input", return_value="n"),
    ):
        res_no = cli_runner.invoke(app, ["update"])
    assert res_no.exit_code == 0
    plain_no = re.sub(r"\x1b\[[0-9;]*m", "", res_no.output)
    assert "Improved installer and safety checks" in plain_no
    assert "Update cancelled" in plain_no

    # CLI `spark update --yes` applies update via mocked subprocess
    calls: list[list[str]] = []

    def _mock_run(cmd, **_kw):  # type: ignore[no-untyped-def]
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    ok, msg = apply_update(chk.release, checkout_dir=REPO_ROOT, runner=_mock_run)
    assert ok is True
    assert "v9.9.0" in msg
    assert any(c[:2] == ["git", "pull"] for c in calls)
    assert any("pip" in c for c in calls)

    # CLI `spark update --check` shows update available without touching files or prompting
    with (
        patch("spark_cli.updater._default_fetch_release", return_value=fake_release_newer),
        patch("spark_cli.updater.apply_update", side_effect=AssertionError("Must not update on --check!")) as _m2,
    ):
        res_chk = cli_runner.invoke(app, ["update", "--check"])
    assert res_chk.exit_code == 0
    plain_chk = re.sub(r"\x1b\[[0-9;]*m", "", res_chk.output)
    assert "v99.0.0" in plain_chk or "v9.9.0" in plain_chk
    assert "Check-only mode" in plain_chk
