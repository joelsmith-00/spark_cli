"""Repository hygiene, secret, personal-data, size, junk, and git-history auditor (Stage 10A)."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from typing import Optional, Sequence

from pydantic import BaseModel, Field

MAX_REPO_FILE_BYTES = 2 * 1024 * 1024  # 2 MB

_SKIP_SCAN_DIRS = frozenset({".git", ".venv", "venv", "env", "node_modules", ".mypy_cache", ".ruff_cache"})
_JUNK_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", "outputs", "downloads", "screenshots", ".spark"})
_JUNK_EXTENSIONS = frozenset({".gguf", ".safetensors", ".jsonl", ".swp", ".swo", ".bak", ".orig"})
_STRAY_FILENAMES = frozenset({".DS_Store", "Thumbs.db"})

# Patterns constructed cleanly without emitting literal secret prefixes in source
_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_token", re.compile(r"\b" + "ghp" + r"_[A-Za-z0-9_]{8,}\b")),
    ("api_key_sk", re.compile(r"\b" + "sk" + r"-(?:proj-|live-|test-)?[A-Za-z0-9_-]{8,}\b")),
    ("google_api_key", re.compile(r"\b" + "AI" + r"za[0-9A-Za-z_-]{10,}\b")),
    ("aws_access_key", re.compile(r"\b" + "AK" + r"IA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\b" + "xo" + r"x[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._+/=-]{16,}", re.I)),
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

_PRIVACY_TERMS: tuple[tuple[str, str], ...] = (
    ("personal_email_domain", "@" + "karunya"),
    ("personal_username", "joel" + "smith"),
    ("personal_reg_id", "URK" + "24"),
    ("private_canva_link", "canva.com/" + "design"),
    ("private_docs_link", "docs.google.com/" + "document/d/"),
)


class RepoAuditFinding(BaseModel):
    """Single finding detected in the working tree, tracked files, or git history."""

    location: str
    category: str
    detail: str


class RepoAuditReport(BaseModel):
    """Complete result returned by ``audit_repository``."""

    repo_root: str
    passed: bool
    files_scanned: int
    tree_findings: list[RepoAuditFinding] = Field(default_factory=list)
    history_findings: list[RepoAuditFinding] = Field(default_factory=list)


def _git_tracked_files(root: Path) -> set[str]:
    if not (root / ".git").exists():
        return set()
    try:
        out = subprocess.check_output(
            ["git", "ls-files"],
            cwd=str(root),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return {ln.strip() for ln in out.splitlines() if ln.strip()}
    except Exception:
        return set()


def _git_ignored_paths(root: Path, rel_paths: Sequence[str]) -> set[str]:
    if not (root / ".git").exists() or not rel_paths:
        return set()
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            cwd=str(root),
            input="\n".join(rel_paths),
            text=True,
            capture_output=True,
            check=False,
        )
        return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}
    except Exception:
        return set()


def _scan_git_history_tokens(root: Path) -> list[RepoAuditFinding]:
    """Scan full `git log -p` history cleanly and report token-like hits without rewriting history."""
    if not (root / ".git").exists():
        return []
    try:
        log_out = subprocess.check_output(
            ["git", "log", "-p", "--no-color"],
            cwd=str(root),
            text=True,
            errors="ignore",
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    findings: list[RepoAuditFinding] = []
    seen: set[tuple[str, str, str]] = set()
    commit_cur = ""
    file_cur = ""
    for line in log_out.splitlines():
        if line.startswith("commit "):
            commit_cur = line.split()[1][:8]
        elif line.startswith("+++ b/"):
            file_cur = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            for label, pat in _TOKEN_PATTERNS:
                m = pat.search(line)
                if m:
                    key = (commit_cur, file_cur, label)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            RepoAuditFinding(
                                location=f"{commit_cur}:{file_cur}",
                                category=f"history:{label}",
                                detail=f"Matched {label} pattern in historical commit",
                            )
                        )
    return findings


def audit_repository(
    repo_root: Optional[str | Path] = None,
    *,
    include_history: bool = True,
    strict_history: bool = False,
    extra_privacy_terms: Sequence[str] = (),
) -> RepoAuditReport:
    """Scan working tree, tracked files, and optional git history for secrets, PII, large files, stray/junk artifacts."""
    root = Path(repo_root or Path.cwd()).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository root does not exist: {root}")

    tracked = _git_tracked_files(root)
    tree_findings: list[RepoAuditFinding] = []
    candidate_rels: list[str] = []

    for item in sorted(root.rglob("*")):
        rel = item.relative_to(root).as_posix()
        parts = item.relative_to(root).parts
        if any(p in _SKIP_SCAN_DIRS for p in parts):
            continue
        if item.is_dir():
            if item.name in _JUNK_DIR_NAMES:
                # Only flag tracked junk or unignored junk dir below
                if any(t == rel or t.startswith(rel + "/") for t in tracked):
                    tree_findings.append(
                        RepoAuditFinding(location=rel, category="tracked_junk_dir", detail="Directory should not be tracked")
                    )
            continue
        candidate_rels.append(rel)

    untracked_rels = [r for r in candidate_rels if r not in tracked]
    ignored = _git_ignored_paths(root, untracked_rels)

    privacy_checks = list(_PRIVACY_TERMS) + [(f"custom_privacy", t) for t in extra_privacy_terms if t and len(t) >= 3]
    files_scanned = 0

    for rel in candidate_rels:
        is_tracked = rel in tracked
        is_ignored = rel in ignored
        full = root / rel
        parts = Path(rel).parts

        # Stray root/non-ignored artifacts (e.g. '=10.0.0', '.DS_Store', '*.bak')
        if full.name.startswith("=") or full.name in _STRAY_FILENAMES:
            tree_findings.append(
                RepoAuditFinding(location=rel, category="stray_file", detail=f"Stray file '{full.name}' in working tree")
            )
            continue

        # Tracked junk files/directories (.pytest_cache, __pycache__, outputs/, downloads/, screenshots/, *.gguf, *.jsonl)
        if is_tracked and (any(p in _JUNK_DIR_NAMES for p in parts) or full.suffix.lower() in _JUNK_EXTENSIONS):
            tree_findings.append(
                RepoAuditFinding(location=rel, category="tracked_junk", detail="Generated artifact/junk is tracked in git")
            )

        if is_ignored and not is_tracked:
            continue

        # Size limit (> 2 MB) on tracked or non-ignored files
        try:
            size = full.stat().st_size
        except OSError:
            continue
        if size > MAX_REPO_FILE_BYTES:
            mb = round(size / (1024 * 1024), 2)
            tree_findings.append(
                RepoAuditFinding(location=rel, category="large_file", detail=f"File size {mb} MB exceeds 2 MB limit")
            )
            continue

        # Text scan for secrets, personal data, and private links
        try:
            raw = full.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue  # Binary non-text file

        files_scanned += 1
        text = raw.decode("utf-8", errors="ignore")
        low = text.lower()

        for label, pat in _TOKEN_PATTERNS:
            if pat.search(text):
                tree_findings.append(
                    RepoAuditFinding(location=rel, category=f"secret:{label}", detail=f"Detected {label} pattern")
                )

        for label, needle in privacy_checks:
            if needle.lower() in low:
                tree_findings.append(
                    RepoAuditFinding(location=rel, category=f"privacy:{label}", detail=f"Detected restricted term '{needle}'")
                )

    history_findings = _scan_git_history_tokens(root) if include_history else []
    passed = (len(tree_findings) == 0) and (not strict_history or len(history_findings) == 0)

    return RepoAuditReport(
        repo_root=str(root),
        passed=passed,
        files_scanned=files_scanned,
        tree_findings=tree_findings,
        history_findings=history_findings,
    )
