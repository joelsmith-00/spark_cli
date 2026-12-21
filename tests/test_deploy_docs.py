"""Tests verifying Stage 19D GitHub workflows and deployment guide privacy/validity."""

from __future__ import annotations

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def test_github_workflows_valid_yaml_and_pages_config() -> None:
    """pages.yml, install-test.yml, and ci.yml parse cleanly and configure safe triggers/permissions."""
    pages = yaml.safe_load((WORKFLOWS / "pages.yml").read_text(encoding="utf-8"))
    assert pages["permissions"]["pages"] == "write"
    assert pages["permissions"]["id-token"] == "write"
    deploy_steps = pages["jobs"]["deploy"]["steps"]
    assert any("upload-pages-artifact" in str(s.get("uses", "")) for s in deploy_steps)
    assert any("deploy-pages" in str(s.get("uses", "")) for s in deploy_steps)

    install_wf = yaml.safe_load((WORKFLOWS / "install-test.yml").read_text(encoding="utf-8"))
    assert "fresh-install" in install_wf["jobs"]
    assert "python-matrix" in install_wf["jobs"]
    assert install_wf["jobs"]["python-matrix"]["strategy"]["matrix"]["python-version"] == ["3.11", "3.12"]

    ci_wf = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    assert "test-and-audit" in ci_wf["jobs"]


def test_deploy_site_doc_exists_and_passes_audit() -> None:
    """docs/DEPLOY_SITE.md covers Pages/visibility checklist and contains zero personal info."""
    from spark_cli.audit_repo import audit_repository

    deploy_doc = ROOT / "docs" / "DEPLOY_SITE.md"
    assert deploy_doc.is_file()
    txt = deploy_doc.read_text(encoding="utf-8")
    assert "GitHub Pages" in txt
    assert "GitHub Actions" in txt
    assert "site/config.js" in txt
    assert "Public" in txt

    rep = audit_repository(ROOT, include_history=False)
    assert rep.passed is True, f"Repo audit failed: {rep.tree_findings}"
