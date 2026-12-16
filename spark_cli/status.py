"""Feature status screen (`spark status` / `/status`) with fast offline checks and read-only live probes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tomllib
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.config import SparkConfig, get_spark_home, load_config
from spark_cli.ui.theme import BLUE, CYAN, DIM_GRAY, GREEN, ORANGE, RED, YELLOW, create_console

FeatureState = Literal["ok", "unverified", "failing", "not_set_up"]

STATE_LABELS: dict[FeatureState, str] = {
    "ok": "✔ OK",
    "unverified": "⚠ Unverified live",
    "failing": "✘ Failing",
    "not_set_up": "○ Not set up",
}

STATE_COLORS: dict[FeatureState, str] = {
    "ok": GREEN,
    "unverified": YELLOW,
    "failing": RED,
    "not_set_up": DIM_GRAY,
}

# Read-only URLs only — never use /create, docs.new, compose, upload, or send triggers.
# Canva live mode is explicitly excluded (blocked by Canva; PPTX offline mode only).
LIVE_PROBE_URLS: dict[str, str] = {
    "google-session": "https://accounts.google.com/?hl=en",
    "google-forms": "https://docs.google.com/forms/u/0/?hl=en",
    "google-docs": "https://docs.google.com/document/u/0/?hl=en",
    "youtube-upload": "https://studio.youtube.com/?hl=en",
    "classroom-downloader": "https://classroom.google.com/?hl=en",
    "gmail-read": "https://mail.google.com/mail/u/0/?hl=en",
}

FEATURE_ALIASES: dict[str, str] = {
    "ollama": "local-model",
    "model": "local-model",
    "browser": "browser-engine",
    "playwright": "browser-engine",
    "google": "google-session",
    "session": "google-session",
    "forms": "google-forms",
    "form": "google-forms",
    "docs": "google-docs",
    "letter": "google-docs",
    "youtube": "youtube-upload",
    "studio": "youtube-upload",
    "classroom": "classroom-downloader",
    "gmail": "gmail-read",
    "mail": "gmail-read",
    "index": "file-index",
    "office": "office-tools",
    "pdf": "office-tools",
    "reference": "doc-from-reference",
    "paper": "guided-paper",
    "guided-paper": "guided-paper",
    "pptx": "pptx-fill-template",
    "fill-template": "pptx-fill-template",
    "safety": "safety-system",
    "queue": "queue-engine",
    "schedule": "scheduler",
    "plugin": "plugins",
    "train": "dataset-train",
    "dataset": "dataset-train",
    "notify": "notifications",
}

DEFAULT_STATUS_TIMEOUT_S: float = 60.0
LIVE_VERIFY_TTL_DAYS: int = 14


def parse_recent_verified_date(
    iso_ts: Optional[str],
    *,
    max_days: int = LIVE_VERIFY_TTL_DAYS,
    now: Optional[datetime] = None,
) -> Optional[str]:
    """Return ``YYYY-MM-DD`` if ``iso_ts`` is a valid timestamp within ``max_days`` days, else None."""
    raw = (iso_ts or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    delta_s = (ref - dt).total_seconds()
    # Allow up to 1 day future tolerance across timezones; enforce <= max_days old
    if delta_s < -86400 or delta_s > (max_days * 86400):
        return None
    return dt.strftime("%Y-%m-%d")


class FeatureStatus(BaseModel):
    """Status entry for one Spark feature."""

    id: str
    name: str
    category: str
    state: FeatureState
    summary: str
    hint: str = ""
    live_probeable: bool = False
    last_live_checked: Optional[str] = None
    source: Literal["offline", "cached_live", "live"] = "offline"


class StatusReport(BaseModel):
    """Structured full report returned by offline/live status checks."""

    generated_at: str
    features: list[FeatureStatus] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    summary_line: str = ""
    workspace_summary: str = ""


def get_status_json_path() -> Path:
    """Return path to ``~/.spark/status.json``."""
    return get_spark_home() / "status.json"


def get_status_debug_dir() -> Path:
    """Return path to ``~/.spark/debug/status/`` for read-only live probe screenshots."""
    return get_spark_home() / "debug" / "status"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _compute_counts(features: list[FeatureStatus]) -> dict[str, int]:
    counts: dict[str, int] = {"ok": 0, "unverified": 0, "failing": 0, "not_set_up": 0}
    for feat in features:
        counts[feat.state] = counts.get(feat.state, 0) + 1
    return counts


def format_summary_line(counts: dict[str, int]) -> str:
    """Format a compact one-line summary from state counts."""
    return (
        f"{counts.get('ok', 0)} OK · "
        f"{counts.get('unverified', 0)} unverified · "
        f"{counts.get('not_set_up', 0)} not set up · "
        f"{counts.get('failing', 0)} failing"
    )


def _read_status_file() -> dict[str, Any]:
    path = get_status_json_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_status_file(payload: dict[str, Any]) -> None:
    from spark_cli.safety.secrets import redact_secrets

    path = get_status_json_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = redact_secrets(json.dumps(payload, indent=2))
    path.write_text(raw + "\n", encoding="utf-8")


def load_cached_live_status() -> dict[str, dict[str, Any]]:
    """Return persisted live probe results from ``~/.spark/status.json``."""
    data = _read_status_file()
    live = data.get("live")
    if not isinstance(live, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for fid, entry in live.items():
        if isinstance(fid, str) and isinstance(entry, dict):
            out[fid] = entry
    return out


def save_cached_status_report(report: StatusReport, *, update_live: bool = False) -> None:
    """Persist compact summary and optional live probe states to ``~/.spark/status.json``."""
    existing = _read_status_file()
    live_map = existing.get("live")
    if not isinstance(live_map, dict):
        live_map = {}

    if update_live:
        from spark_cli.safety.secrets import redact_secrets

        for feat in report.features:
            if feat.source == "live" and feat.id != "gmail-send":
                live_map[feat.id] = {
                    "state": feat.state,
                    "summary": redact_secrets(feat.summary),
                    "hint": redact_secrets(feat.hint),
                    "last_live_checked": feat.last_live_checked or report.generated_at,
                }

    payload = {
        "updated_at": report.generated_at,
        "last_summary": report.summary_line,
        "counts": report.counts,
        "live": live_map,
    }
    _write_status_file(payload)


def get_cached_status_summary() -> str:
    """Return a non-blocking cached one-line summary for the welcome header (never makes live calls)."""
    data = _read_status_file()
    cached = str(data.get("last_summary") or "").strip()
    if cached:
        return cached
    return "19 features tracked · run /status (offline) or /status --live"


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _find_chromium_binary() -> Optional[str]:
    """Detect system Chrome or Playwright Chromium binary quickly without launching a browser."""
    from spark_cli.browser.session import find_system_chrome

    chrome = find_system_chrome()
    if chrome:
        return chrome

    pw_env = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    roots = [Path(pw_env).expanduser()] if pw_env else [Path.home() / ".cache" / "ms-playwright"]
    for root in roots:
        if not root.is_dir():
            continue
        for pat in ("chromium-*", "chromium_headless_shell-*"):
            for cand_dir in sorted(root.glob(pat), reverse=True):
                for bin_rel in (
                    "chrome-linux/chrome",
                    "chrome-linux64/chrome",
                    "chrome-headless-shell-linux64/chrome-headless-shell",
                ):
                    bin_path = cand_dir / bin_rel
                    if bin_path.is_file():
                        return str(bin_path)
    return None


def _check_ollama_fast(cfg: SparkConfig) -> tuple[FeatureState, str, str]:
    import httpx

    host = cfg.ollama_host.rstrip("/")
    try:
        with httpx.Client(timeout=0.6) as client:
            resp = client.get(f"{host}/api/tags")
            if resp.status_code != 200:
                return "failing", f"Ollama HTTP {resp.status_code}", "Run: ollama serve"
            models = [m.get("name", "") for m in resp.json().get("models", []) if isinstance(m, dict)]
            base_cfg = cfg.model.split(":")[0]
            has_model = any(m == cfg.model or m.split(":")[0] == base_cfg for m in models)
            if has_model:
                return "ok", f"Ollama reachable ({cfg.model})", ""
            return "unverified", f"Ollama running; '{cfg.model}' not pulled", f"Run: ollama pull {cfg.model}"
    except Exception:
        return "failing", "Ollama server not running", "Run: ollama serve"


def _check_browser_fast() -> tuple[FeatureState, str, str]:
    if not _module_available("playwright"):
        return "failing", "Playwright package missing", "Install dependencies: pip install playwright"
    bin_path = _find_chromium_binary()
    if bin_path:
        return "ok", f"Browser binary ready ({Path(bin_path).name})", ""
    return "failing", "Chromium / Chrome binary not found", "Run: playwright install chromium"


def _has_saved_profile(cfg: SparkConfig) -> bool:
    prof_dir = get_spark_home() / "profiles" / cfg.profile
    if not prof_dir.is_dir():
        return False
    for marker in (
        prof_dir / "Default" / "Cookies",
        prof_dir / "Default" / "Network" / "Cookies",
        prof_dir / "Default" / "Preferences",
    ):
        if marker.exists():
            return True
    try:
        return any(prof_dir.iterdir())
    except OSError:
        return False


def _check_index_fast() -> tuple[FeatureState, str, str]:
    db_path = get_spark_home() / "index" / "index.db"
    if not db_path.is_file():
        return "not_set_up", "Local file index not built yet", "Run: spark index build"
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
        try:
            row = conn.execute("SELECT COUNT(*) FROM files").fetchone()
            cnt = int(row[0]) if row else 0
        finally:
            conn.close()
        if cnt > 0:
            return "ok", f"{cnt} file(s) indexed", ""
        return "not_set_up", "Index database has 0 files", "Run: spark index build"
    except Exception as exc:
        return "failing", f"Index unreadable: {exc}", "Rebuild with: spark index build"


def _check_safety_fast(cfg: SparkConfig) -> tuple[FeatureState, str, str]:
    try:
        from spark_cli.agent.actions import ClickAction
        from spark_cli.safety.paths import list_allowed_roots
        from spark_cli.safety.risk import RiskLevel, classify

        res = classify(ClickAction(id=1), snapshot=None, url="https://example.test")
        if res.level not in (RiskLevel.SAFE, RiskLevel.CAUTION, RiskLevel.DANGEROUS, RiskLevel.BLOCKED):
            return "failing", "Safety classifier returned invalid level", "Run: spark selftest"
        roots = list_allowed_roots()
        return "ok", f"mode={cfg.safety_mode} · {len(roots)} allowed root(s)", ""
    except Exception as exc:
        return "failing", f"Safety check error: {exc}", "Run: spark selftest"


def _check_queue_fast() -> tuple[FeatureState, str, str]:
    q_dir = get_spark_home() / "queues"
    if not _module_available("spark_cli.queue.engine"):
        return "failing", "Queue engine missing", "Run: spark selftest"
    cnt = 0
    if q_dir.is_dir():
        try:
            cnt = sum(1 for p in q_dir.iterdir() if p.is_dir())
        except OSError:
            cnt = 0
    return "ok", f"Queue engine ready ({cnt} saved queue(s))", ""


def _check_scheduler_fast() -> tuple[FeatureState, str, str]:
    sched_file = get_spark_home() / "schedule.toml"
    if not _module_available("spark_cli.schedule.scheduler"):
        return "failing", "Scheduler module missing", "Run: spark selftest"
    if not sched_file.is_file():
        return "ok", "Scheduler ready (0 jobs configured)", ""
    try:
        data = tomllib.loads(sched_file.read_text(encoding="utf-8"))
        jobs = data.get("schedules") or []
        enabled = sum(1 for j in jobs if isinstance(j, dict) and j.get("enabled", True))
        paused = max(0, len(jobs) - enabled)
        return "ok", f"{enabled} active, {paused} paused schedule(s)", ""
    except Exception as exc:
        return "failing", f"schedule.toml error: {exc}", "Inspect ~/.spark/schedule.toml"


def _check_plugins_fast() -> tuple[FeatureState, str, str]:
    try:
        from spark_cli.plugins.manager import list_plugins

        items = list_plugins()
        enabled = sum(1 for p in items if p.get("enabled"))
        return "ok", f"{enabled}/{len(items)} plugin(s) enabled", ""
    except Exception as exc:
        return "failing", f"Plugins check error: {exc}", "Run: spark plugins list"


def _check_dataset_train_fast() -> tuple[FeatureState, str, str]:
    kit_dir = Path(__file__).resolve().parent / "train" / "kit"
    if not kit_dir.is_dir():
        return "failing", "Training kit templates missing", "Reinstall spark-cli package"
    ds_dir = get_spark_home() / "dataset"
    ds_count = 0
    if ds_dir.is_dir():
        try:
            ds_count = sum(1 for p in ds_dir.rglob("*.jsonl"))
        except OSError:
            ds_count = 0
    if ds_count > 0:
        return "ok", f"Kit ready ({ds_count} JSONL export file(s))", ""
    return "ok", "Train kit & redaction audit ready (no local exports yet)", ""


def _check_notify_fast() -> tuple[FeatureState, str, str]:
    notify_file = get_spark_home() / "notify.toml"
    desktop = True
    telegram = False
    if notify_file.is_file():
        try:
            data = tomllib.loads(notify_file.read_text(encoding="utf-8"))
            desktop = bool(data.get("desktop_enabled", True))
            telegram = bool(data.get("telegram_enabled", False))
        except Exception as exc:
            return "failing", f"notify.toml parse error: {exc}", "Check ~/.spark/notify.toml"
    return "ok", f"desktop={'on' if desktop else 'off'}, telegram={'on' if telegram else 'off'}", ""


def _apply_cached_live(
    feature_id: str,
    offline_state: FeatureState,
    offline_summary: str,
    offline_hint: str,
    cached: dict[str, dict[str, Any]],
) -> tuple[FeatureState, str, str, Optional[str], Literal["offline", "cached_live"]]:
    entry = cached.get(feature_id)
    if offline_state == "failing" or not isinstance(entry, dict):
        return offline_state, offline_summary, offline_hint, None, "offline"
    c_state = entry.get("state")
    if c_state not in ("ok", "unverified", "failing", "not_set_up"):
        return offline_state, offline_summary, offline_hint, None, "offline"
    ts = str(entry.get("last_live_checked") or "").strip() or None
    if c_state == "ok" and parse_recent_verified_date(ts) is None:
        return offline_state, offline_summary, offline_hint, None, "offline"
    summary = str(entry.get("summary") or offline_summary)
    hint = str(entry.get("hint") or "")
    return c_state, summary, hint, ts, "cached_live"


def _apply_recent_verified_badge(feat: FeatureStatus, cached: dict[str, dict[str, Any]]) -> FeatureStatus:
    """Attach recent verified timestamp onto offline-healthy features when verified within 14 days."""
    if feat.state != "ok" or feat.id == "gmail-send":
        return feat
    entry = cached.get(feat.id)
    if not isinstance(entry, dict) or entry.get("state") != "ok":
        return feat
    ts = str(entry.get("last_live_checked") or "").strip()
    if parse_recent_verified_date(ts) is not None:
        feat.last_live_checked = ts
        feat.source = "cached_live"
    return feat


def collect_offline_status(cfg: Optional[SparkConfig] = None) -> StatusReport:
    """Run all 19 fast offline feature checks (<5s total) merged with cached live state."""
    config = cfg or load_config()
    cached_live = load_cached_live_status()
    now_iso = _utc_now_iso()

    model_state, model_sum, model_hint = _check_ollama_fast(config)
    browser_state, browser_sum, browser_hint = _check_browser_fast()
    has_prof = _has_saved_profile(config)

    features: list[FeatureStatus] = [
        _apply_recent_verified_badge(
            FeatureStatus(
                id="local-model",
                name="Local model",
                category="Core",
                state=model_state,
                summary=model_sum,
                hint=model_hint,
            ),
            cached_live,
        ),
        _apply_recent_verified_badge(
            FeatureStatus(
                id="browser-engine",
                name="Browser engine",
                category="Core",
                state=browser_state,
                summary=browser_sum,
                hint=browser_hint,
            ),
            cached_live,
        ),
    ]

    # Google Session & Live-probeable web features
    sess_off_state: FeatureState = "unverified" if has_prof else "not_set_up"
    sess_off_sum = (
        f"Profile '{config.profile}' present (unverified live)"
        if has_prof
        else f"Profile '{config.profile}' has no saved session"
    )
    sess_off_hint = "Run /status --live google-session" if has_prof else "run spark login google"
    st, sm, hn, ts, src = _apply_cached_live("google-session", sess_off_state, sess_off_sum, sess_off_hint, cached_live)
    features.append(
        FeatureStatus(
            id="google-session",
            name="Google session",
            category="Google & Web",
            state=st,
            summary=sm,
            hint=hn,
            live_probeable=True,
            last_live_checked=ts,
            source=src,
        )
    )

    web_specs = (
        ("google-forms", "Google Forms builder", "spark_cli.recipes.forms.builder", "Forms recipe & Playwright ready"),
        ("google-docs", "Google Docs letters", "spark_cli.docs.letters.google_docs", "Google Docs recipe ready"),
        ("youtube-upload", "YouTube upload", "spark_cli.recipes.youtube_upload", "YouTube Studio recipe ready"),
        ("classroom-downloader", "Classroom downloader", "spark_cli.classroom.downloader", "Classroom downloader ready"),
        ("gmail-read", "Gmail read", "spark_cli.mail.reader", "Gmail reader ready"),
    )
    for fid, fname, mod_name, ready_msg in web_specs:
        if browser_state == "failing":
            off_s: FeatureState = "failing"
            off_sum = "Browser engine missing"
            off_h = browser_hint
        elif not _module_available(mod_name):
            off_s = "failing"
            off_sum = f"Module {mod_name} missing"
            off_h = "Reinstall spark-cli package"
        else:
            off_s = "unverified"
            off_sum = f"{ready_msg} (offline)"
            off_h = f"Run /status --live {fid}"
        st, sm, hn, ts, src = _apply_cached_live(fid, off_s, off_sum, off_h, cached_live)
        features.append(
            FeatureStatus(
                id=fid,
                name=fname,
                category="Google & Web",
                state=st,
                summary=sm,
                hint=hn,
                live_probeable=True,
                last_live_checked=ts,
                source=src,
            )
        )

    # Gmail send is strictly manual — never auto-probed or overwritten by cache
    features.append(
        FeatureStatus(
            id="gmail-send",
            name="Gmail send",
            category="Google & Web",
            state="unverified",
            summary="manual: never auto-tested",
            hint="Interactive draft/send confirmation only",
            live_probeable=False,
        )
    )

    # Files & Office
    idx_s, idx_sum, idx_h = _check_index_fast()
    idx_st, idx_sm, idx_hn, idx_ts, idx_src = _apply_cached_live(
        "file-index", idx_s, idx_sum, idx_h, cached_live
    )
    features.append(
        FeatureStatus(
            id="file-index",
            name="File index",
            category="Files & Office",
            state=idx_st if idx_st == "ok" else idx_s,
            summary=idx_sm if idx_st == "ok" else idx_sum,
            hint=idx_hn if idx_st == "ok" else idx_h,
            last_live_checked=idx_ts if idx_st == "ok" else None,
            source=idx_src if idx_st == "ok" else "offline",
        )
    )

    office_deps_ok = all(_module_available(m) for m in ("docx", "pptx", "pypdf"))
    has_pymupdf = _module_available("pymupdf")
    has_tesseract = bool(shutil.which("tesseract")) and _module_available("pytesseract")
    has_libreoffice = bool(shutil.which("libreoffice") or shutil.which("soffice"))
    pdf_engine_txt = "PyMuPDF" if has_pymupdf else ("pdfplumber" if _module_available("pdfplumber") else "pypdf-fallback")
    ocr_txt = "OCR: ready" if has_tesseract else "OCR: install tesseract"
    lo_txt = "LO: yes" if has_libreoffice else "LO: missing"
    features.append(
        _apply_recent_verified_badge(
            FeatureStatus(
                id="office-tools",
                name="Office / PDF tools",
                category="Files & Office",
                state="ok" if office_deps_ok else "failing",
                summary=(
                    f"DOCX, PPTX, PDF ({pdf_engine_txt}, {lo_txt}, {ocr_txt})"
                )
                if office_deps_ok
                else "Missing docx/pptx/pypdf",
                hint="" if office_deps_ok else "Reinstall office dependencies",
            ),
            cached_live,
        )
    )

    ref_ok = office_deps_ok and _module_available("spark_cli.office.template_builder")
    features.append(
        _apply_recent_verified_badge(
            FeatureStatus(
                id="doc-from-reference",
                name="Doc-from-reference",
                category="Files & Office",
                state="ok" if ref_ok else "failing",
                summary="Style extraction & builder ready" if ref_ok else "Template builder dependencies missing",
                hint="" if ref_ok else "Check spark_cli.office.template_builder",
            ),
            cached_live,
        )
    )

    pptx_ok = _module_available("pptx") and _module_available("spark_cli.office.fill_template")
    features.append(
        _apply_recent_verified_badge(
            FeatureStatus(
                id="pptx-fill-template",
                name="PPTX fill-template",
                category="Files & Office",
                state="ok" if pptx_ok else "failing",
                summary="PPTX template mode ready (Canva live blocked -> export .pptx)" if pptx_ok else "fill_template unavailable",
                hint="" if pptx_ok else "Reinstall python-pptx",
                live_probeable=False,
            ),
            cached_live,
        )
    )

    gp_ok = (
        office_deps_ok
        and _module_available("spark_cli.paper")
        and _module_available("spark_cli.pdfx.fidelity")
        and _module_available("pymupdf")
    )
    lo_avail = bool(shutil.which("libreoffice") or shutil.which("soffice"))
    features.append(
        _apply_recent_verified_badge(
            FeatureStatus(
                id="guided-paper",
                name="Guided Paper Writer",
                category="Files & Office",
                state="ok" if gp_ok else "unverified",
                summary=(
                    "Analyze + guided collection + Docs builder + fidelity check ready"
                    + ("" if lo_avail else " (LibreOffice optional)")
                    if gp_ok
                    else "Install [pdf] extras for full PDF layout analysis/fidelity"
                ),
                hint="" if gp_ok else 'pip install "spark_cli[pdf]"',
            ),
            cached_live,
        )
    )

    # Safety & Automation
    saf_s, saf_sum, saf_h = _check_safety_fast(config)
    q_s, q_sum, q_h = _check_queue_fast()
    sch_s, sch_sum, sch_h = _check_scheduler_fast()
    pl_s, pl_sum, pl_h = _check_plugins_fast()
    ds_s, ds_sum, ds_h = _check_dataset_train_fast()
    nt_s, nt_sum, nt_h = _check_notify_fast()

    features.extend(
        [
            _apply_recent_verified_badge(
                FeatureStatus(id="safety-system", name="Safety system", category="Safety & Automation", state=saf_s, summary=saf_sum, hint=saf_h),
                cached_live,
            ),
            _apply_recent_verified_badge(
                FeatureStatus(id="queue-engine", name="Queue engine", category="Safety & Automation", state=q_s, summary=q_sum, hint=q_h),
                cached_live,
            ),
            _apply_recent_verified_badge(
                FeatureStatus(id="scheduler", name="Scheduler", category="Safety & Automation", state=sch_s, summary=sch_sum, hint=sch_h),
                cached_live,
            ),
            _apply_recent_verified_badge(
                FeatureStatus(id="plugins", name="Plugins", category="Safety & Automation", state=pl_s, summary=pl_sum, hint=pl_h),
                cached_live,
            ),
            _apply_recent_verified_badge(
                FeatureStatus(id="dataset-train", name="Dataset / Train kit", category="Safety & Automation", state=ds_s, summary=ds_sum, hint=ds_h),
                cached_live,
            ),
            _apply_recent_verified_badge(
                FeatureStatus(id="notifications", name="Notifications", category="Safety & Automation", state=nt_s, summary=nt_sum, hint=nt_h),
                cached_live,
            ),
        ]
    )

    counts = _compute_counts(features)
    from spark_cli.workspace.manager import format_workspace_summary_line

    report = StatusReport(
        generated_at=now_iso,
        features=features,
        counts=counts,
        summary_line=format_summary_line(counts),
        workspace_summary=format_workspace_summary_line(config),
    )
    return report


def resolve_live_targets(requested: Optional[list[str]]) -> list[str]:
    """Normalize requested feature IDs/aliases to ordered probeable feature IDs."""
    if not requested:
        return list(LIVE_PROBE_URLS.keys())

    targets: list[str] = []
    for raw in requested:
        key = raw.strip().lower().lstrip("/")
        if not key:
            continue
        fid = FEATURE_ALIASES.get(key, key)
        if fid == "gmail-send":
            # Explicitly manual; allow selecting it without crashing so report keeps "manual: never auto-tested"
            continue
        if fid not in LIVE_PROBE_URLS:
            valid = ", ".join(LIVE_PROBE_URLS.keys())
            raise ValueError(f"Feature '{raw}' does not support live probes. Probeable features: {valid}")
        if fid not in targets:
            targets.append(fid)
    return targets


def _classify_live_page(feature_id: str, final_url: str, body_text: str) -> tuple[FeatureState, str, str]:
    """Classify read-only loaded page strictly without clicking, typing, or calling wait_for_human."""
    url_low = (final_url or "").lower()
    txt_low = (body_text or "").lower()

    if any(tok in url_low for tok in ("/signin", "/servicelogin", "/captcha", "/2fa")) or (
        "accounts.google.com/v3/signin" in url_low
    ):
        return "not_set_up", "Sign-in / verification required (stopped cleanly)", "run spark login google"

    captcha_markers = ("verify it's you", "unusual traffic", "i'm not a robot", "captcha verification", "2-step verification")
    if any(m in txt_low for m in captcha_markers):
        return "not_set_up", "Captcha / verification prompt encountered", "run spark login google"

    signin_markers = ("sign in to continue", "choose an account", "email or phone", "spark mock google login")
    if any(m in txt_low for m in signin_markers):
        return "not_set_up", "Not signed in to Google", "run spark login google"

    if feature_id == "google-session" and "accounts.google.com" in url_low and "google account" not in txt_low:
        return "not_set_up", "Google login page reached (not signed in)", "run spark login google"

    return "ok", "Live read-only check passed", ""


async def _probe_single_feature(
    feature_id: str,
    probe_url: str,
    cfg: SparkConfig,
    debug_dir: Path,
    timeout_s: float,
) -> tuple[FeatureState, str, str]:
    from spark_cli.browser.session import BrowserSession

    screenshot_path = debug_dir / f"{feature_id}.png"

    async def _run() -> tuple[FeatureState, str, str]:
        async with BrowserSession(
            profile=cfg.profile,
            headless=True,
            downloads_dir=cfg.downloads_dir,
            config=cfg,
        ) as sess:
            await sess.goto(probe_url)
            final_url = sess.page.url
            try:
                body_text = await sess.page.inner_text("body")
            except Exception:
                body_text = ""
            try:
                await sess.page.screenshot(path=str(screenshot_path), full_page=False)
            except Exception:
                pass
            return _classify_live_page(feature_id, final_url, body_text)

    try:
        return await asyncio.wait_for(_run(), timeout=timeout_s)
    except asyncio.TimeoutError:
        return "failing", f"Timed out after {timeout_s:.0f}s during read-only check", "Check network or run spark login google"
    except Exception as exc:
        from spark_cli.safety.secrets import redact_secrets

        msg = redact_secrets(str(exc)).splitlines()[0][:120]
        return "failing", f"Probe failed: {msg}", "Run spark doctor to inspect browser state"


async def run_live_status_probes(
    requested_features: Optional[list[str]] = None,
    *,
    cfg: Optional[SparkConfig] = None,
    probe_urls: Optional[dict[str, str]] = None,
    timeout_s: float = DEFAULT_STATUS_TIMEOUT_S,
) -> StatusReport:
    """Run read-only live browser probes for selected features (no mutations, no wait_for_human)."""
    config = cfg or load_config()
    report = collect_offline_status(config)
    targets = resolve_live_targets(requested_features)

    debug_dir = get_status_debug_dir()
    debug_dir.mkdir(parents=True, exist_ok=True)
    url_map = dict(LIVE_PROBE_URLS)
    if probe_urls:
        url_map.update(probe_urls)

    feat_by_id = {f.id: f for f in report.features}
    now_iso = _utc_now_iso()

    for fid in targets:
        target_url = url_map[fid]
        state, summary, hint = await _probe_single_feature(fid, target_url, config, debug_dir, timeout_s)
        feat = feat_by_id.get(fid)
        if feat is not None:
            feat.state = state
            feat.summary = summary
            feat.hint = hint
            feat.last_live_checked = now_iso
            feat.source = "live"

    report.generated_at = now_iso
    report.counts = _compute_counts(report.features)
    report.summary_line = format_summary_line(report.counts)
    save_cached_status_report(report, update_live=True)
    return report


def render_status_report(report: StatusReport, console: Optional[Console] = None) -> None:
    """Render grouped Rich status table and summary line."""
    con = console or create_console()
    table = Table(
        title=f"[bold {CYAN}]Spark Feature Status[/]",
        box=box.ROUNDED,
        border_style=BLUE,
        header_style=f"bold {YELLOW}",
        padding=(0, 1),
        title_justify="left",
    )
    table.add_column("Group", style=DIM_GRAY, no_wrap=True)
    table.add_column("Feature", style="bold", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details")

    last_cat = ""
    for feat in report.features:
        cat_cell = feat.category if feat.category != last_cat else ""
        last_cat = feat.category
        color = STATE_COLORS.get(feat.state, DIM_GRAY)
        label_txt = STATE_LABELS[feat.state]
        if feat.state == "ok":
            v_date = parse_recent_verified_date(feat.last_live_checked)
            if v_date:
                label_txt = f"✔ OK (verified {v_date})"
        status_cell = f"[{color}]{label_txt}[/{color}]"
        detail_parts = [feat.summary]
        if feat.hint:
            detail_parts.append(f"[{DIM_GRAY}]({feat.hint})[/{DIM_GRAY}]")
        table.add_row(cat_cell, feat.name, status_cell, " ".join(detail_parts))

    con.print(table)
    cfg_now = load_config()
    ws_line = report.workspace_summary
    if not ws_line:
        from spark_cli.workspace.manager import format_workspace_summary_line

        ws_line = format_workspace_summary_line(cfg_now)
    limits_line = (
        f"[bold]Background jobs:[/bold] max_workers={cfg_now.max_workers} (cap 3) · "
        f"model_slots={cfg_now.parallel_model_slots} · min_free_ram={cfg_now.min_free_ram_mb} MB · "
        f"actions/min={cfg_now.actions_per_minute}"
    )
    con.print(
        Panel(
            f"[bold]Summary:[/bold] {report.summary_line}\n"
            f"[bold]{ws_line}[/bold]\n"
            f"{limits_line}\n"
            f"[{DIM_GRAY}]Tip: pass `--live \\[feature ...]` for read-only browser verification "
            f"(saves 1 screenshot per check to ~/.spark/debug/status/; Canva & Gmail-send excluded).[/{DIM_GRAY}]",
            box=box.ROUNDED,
            border_style=ORANGE,
        )
    )
