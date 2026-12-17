"""Stage 18B tests: static website integrity, no-CDN/no-PII checks, AI prompt sync, HTML validation, and weight."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re

from spark_cli.audit_repo import audit_repository

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
DOCS_AI = REPO_ROOT / "docs" / "INSTALL_WITH_AI.md"
INSTALL_SH = REPO_ROOT / "install.sh"
README_MD = REPO_ROOT / "README.md"
PAGES_WF = REPO_ROOT / ".github" / "workflows" / "pages.yml"

_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"})


class _ValidatingHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.srcs: list[str] = []
        self.errors: list[str] = []
        self.capture_ai_prompt = False
        self.ai_prompt_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag not in _VOID_TAGS:
            self.stack.append(tag)
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if tag == "code" and attr_map.get("id") == "ai-prompt-text":
            self.capture_ai_prompt = True
        if "href" in attr_map and attr_map["href"]:
            self.hrefs.append(attr_map["href"])
        if "src" in attr_map and attr_map["src"]:
            self.srcs.append(attr_map["src"])

    def handle_endtag(self, tag: str) -> None:
        if tag == "code" and self.capture_ai_prompt:
            self.capture_ai_prompt = False
        if tag in _VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"Unexpected closing tag </{tag}> (stack tail: {self.stack[-3:]})")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self.capture_ai_prompt:
            self.ai_prompt_chunks.append(data)


def _extract_canonical_ai_prompt() -> str:
    txt = DOCS_AI.read_text(encoding="utf-8")
    start = txt.index("```text\n") + len("```text\n")
    end = txt.index("\n```", start)
    return txt[start:end].strip()


def test_site_files_weight_links_no_cdn_and_html_validity() -> None:
    """site/ has valid HTML5 structure, zero external CDN/tracker URLs, all links resolve, and size < 300 KB."""
    assert SITE_DIR.is_dir()
    for name in ("index.html", "styles.css", "app.js", "config.js", "version.json", "ai-prompt.txt", "404.html", "robots.txt", "sitemap.xml"):
        assert (SITE_DIR / name).is_file(), f"Missing site/{name}"
    assert PAGES_WF.is_file()

    pages_txt = PAGES_WF.read_text(encoding="utf-8")
    for act in ("actions/configure-pages", "actions/upload-pages-artifact", "actions/deploy-pages"):
        assert act in pages_txt

    total_bytes = sum(p.stat().st_size for p in SITE_DIR.rglob("*") if p.is_file())
    assert total_bytes < 300 * 1024, f"site/ too heavy: {total_bytes} bytes"

    ver_data = json.loads((SITE_DIR / "version.json").read_text(encoding="utf-8"))
    assert "version" in ver_data and ver_data["version"]
    cfg_txt = (SITE_DIR / "config.js").read_text(encoding="utf-8")
    assert "AUTHOR_NAME" in cfg_txt and "REPO_URL" in cfg_txt and "VERSION" in cfg_txt

    index_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    parser = _ValidatingHTMLParser()
    parser.feed(index_html)
    parser.close()
    assert not parser.errors, parser.errors
    assert not parser.stack, f"Unclosed tags remaining: {parser.stack}"

    # Validate 404.html too
    p404 = _ValidatingHTMLParser()
    p404.feed((SITE_DIR / "404.html").read_text(encoding="utf-8"))
    p404.close()
    assert not p404.errors and not p404.stack

    # Verify all local anchors and local files resolve
    for href in parser.hrefs:
        if href.startswith("#"):
            assert href[1:] in parser.ids, f"Broken anchor {href}"
        elif href.startswith("./"):
            assert (SITE_DIR / href[2:]).is_file(), f"Missing relative href {href}"
        elif href.startswith(("http://", "https://")):
            assert re.match(r"^https://(?:github\.com|raw\.githubusercontent\.com)/OWNER/spark_cli", href), (
                f"Unexpected external URL in href: {href}"
            )
    for src in parser.srcs:
        assert not src.startswith(("http://", "https://", "//")), f"External script/asset banned: {src}"
        if src.startswith("./"):
            assert (SITE_DIR / src[2:]).is_file(), f"Missing local src {src}"

    # Scan all site text files for disallowed URLs or PII
    combined_site = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in SITE_DIR.rglob("*") if p.is_file())
    all_urls = re.findall(r"https?://[^\s'\"<>`)]+", combined_site)
    for u in all_urls:
        assert (
            "github.com/OWNER/spark_cli" in u
            or "raw.githubusercontent.com/OWNER/spark_cli" in u
            or "sitemaps.org/schemas/sitemap" in u
            or "https://example.com" in u
        ), f"Disallowed external URL found in site/: {u}"

    rep = audit_repository(SITE_DIR, include_history=False)
    assert rep.passed is True, rep.tree_findings


def test_site_ai_prompt_flags_and_reduced_motion_match_repo() -> None:
    """Site AI prompt matches docs/INSTALL_WITH_AI.md, install flags match install.sh, and reduced-motion CSS exists."""
    canonical = _extract_canonical_ai_prompt()
    site_prompt_txt = (SITE_DIR / "ai-prompt.txt").read_text(encoding="utf-8").strip()
    assert site_prompt_txt == canonical

    parser = _ValidatingHTMLParser()
    parser.feed((SITE_DIR / "index.html").read_text(encoding="utf-8"))
    parser.close()
    inline_prompt = "".join(parser.ai_prompt_chunks).strip()
    assert inline_prompt == canonical

    install_sh = INSTALL_SH.read_text(encoding="utf-8")
    readme = README_MD.read_text(encoding="utf-8")
    index_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")

    for flag in ("--yes", "--dry-run", "--dir", "--no-ollama", "--no-optional", "--model", "--uninstall"):
        assert flag in install_sh
        assert flag in index_html

    for cmd in ("spark selftest", "spark doctor", "spark setup", "spark login google", "spark workspace init"):
        assert cmd in index_html
        assert cmd in readme or cmd.replace("spark ", "") in readme

    styles_css = (SITE_DIR / "styles.css").read_text(encoding="utf-8")
    app_js = (SITE_DIR / "app.js").read_text(encoding="utf-8")
    assert "prefers-reduced-motion" in styles_css
    assert "prefers-reduced-motion" in app_js
