"""Tests verifying Stage 19C README links, animated SVGs, badge generation, and privacy."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
ASSETS_DIR = ROOT / "docs" / "assets"
BADGES_DIR = ASSETS_DIR / "badges"


def test_readme_assets_exist_valid_xml_and_under_budget() -> None:
    """Every SVG referenced by README exists, parses as valid XML, and demo.svg is < 80 KB."""
    expected_svgs = [
        ASSETS_DIR / "banner-dark.svg",
        ASSETS_DIR / "banner-light.svg",
        ASSETS_DIR / "banner.svg",
        ASSETS_DIR / "demo.svg",
        ASSETS_DIR / "flow.svg",
    ]
    for path in expected_svgs:
        assert path.is_file(), f"Missing SVG asset: {path}"
        raw = path.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")
        assert "@keyframes" in raw, f"Missing CSS animation keyframes in {path.name}"
        assert "prefers-reduced-motion" in raw, f"Missing prefers-reduced-motion media query in {path.name}"
        assert "<script" not in raw.lower()
        stripped_ns = raw.replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in stripped_ns.lower() and "http://" not in stripped_ns.lower()

    demo_size = (ASSETS_DIR / "demo.svg").stat().st_size
    assert demo_size < 80 * 1024, f"demo.svg exceeds 80 KB limit: {demo_size} bytes"


def test_readme_custom_badges_and_generator(tmp_path: Path) -> None:
    """Badge generator produces clean local SVG shields matching docs/assets/badges/."""
    from scripts.make_badges import BADGE_SPECS, build_all_badges

    generated = build_all_badges(tmp_path)
    assert len(generated) == len(BADGE_SPECS)

    for slug, _label, _msg, _color, _fg in BADGE_SPECS:
        committed = BADGES_DIR / f"{slug}.svg"
        fresh = tmp_path / f"{slug}.svg"
        assert committed.is_file(), f"Missing badge SVG: {committed}"
        raw = committed.read_text(encoding="utf-8")
        ET.fromstring(raw)
        assert raw == fresh.read_text(encoding="utf-8")
        assert "shields.io" not in raw.lower()


def test_readme_relative_links_and_privacy() -> None:
    """Every markdown/HTML local link in README resolves cleanly and contains zero personal data."""
    text = README.read_text(encoding="utf-8")

    # No external shields.io links or audit findings
    assert "shields.io" not in text.lower()
    from spark_cli.audit_repo import audit_repository

    rep = audit_repository(ROOT, include_history=False)
    assert rep.passed is True, f"Repo audit failed: {rep.tree_findings}"

    # Extract markdown links and srcset/src references
    md_targets = re.findall(r"\]\(([^)]+)\)", text)
    html_targets = re.findall(r'(?:src|srcset)="([^"]+)"', text)
    for target in md_targets + html_targets:
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = target.split("#", 1)[0].strip()
        assert (ROOT / clean).exists(), f"Broken local link/asset in README.md: {target}"


def test_make_badges_cli_entrypoint() -> None:
    """Running scripts/make_badges.py cleanly exits 0 without external dependencies."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_badges.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Generated 6 badge(s)" in proc.stdout
