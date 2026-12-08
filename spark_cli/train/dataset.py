"""Privacy-first opt-in dataset builder, quality filter, per-action capper, and audit gate (Stage 9A)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from spark_cli.agent.prompts import SYSTEM_PROMPT, build_step_prompt
from spark_cli.agent.planner import Plan
from spark_cli.agent.snapshot import Snapshot
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.docs.profile import load_user_profile
from spark_cli.safety.audit import log_audit_event, read_audit_log
from spark_cli.safety.secrets import (
    _RE_AIZA_TOKEN,
    _RE_BEARER,
    _RE_CARD_DIGITS,
    _RE_EMAIL,
    _RE_GITHUB_TOKEN,
    _RE_PHONE,
    _RE_SK_TOKEN,
    _RE_SSN,
    _looks_like_card_number,
    redact_secrets,
    scan_text_for_secrets,
)
from spark_cli.train.synth import generate_synthetic_content_examples, generate_synthetic_episodes

DENIED_PRIVATE_SOURCES: tuple[str, ...] = (
    "gmail",
    "mail",
    "send-files",
    "gmail-send-files",
    "gmail-search",
    "classroom",
    "classroom-download",
    "notes",
    "index",
    "where",
    "ask-files",
    "folder-summary",
    "letter",
    "google-doc-letter",
    "doc-from-reference",
    "paper-from-template",
    "fill-template",
    "canva",
    "summarize-document",
    "fix-document",
    "make-slides",
    "excel-from-text",
    "office",
    "profile",
    "user_profile",
)

_DENIED_URL_DOMAINS: tuple[str, ...] = (
    "mail.google.com",
    "classroom.google.com",
    "drive.google.com",
    "docs.google.com",
    "canva.com",
)

_BUILTIN_PRIVACY_TOKENS: tuple[str, ...] = (
    "@karunya",
    "joelsmith",
    "URK24",
    "canva.com/design",
    "DAHdH",
)


class DatasetAuditHit(BaseModel):
    """Single privacy or blocklist violation detected inside a candidate dataset record."""

    file: str
    line_no: int
    rule: str
    sample: str


class DatasetAuditResult(BaseModel):
    """Outcome of running the strict privacy & blocklist audit over exported JSONL files."""

    passed: bool
    files_scanned: int
    records_scanned: int
    hits: list[DatasetAuditHit] = Field(default_factory=list)


@dataclass
class BuildResult:
    """Structured result returned by ``build_dataset``."""

    out_dir: Path
    train_path: Path
    val_path: Path
    content_train_path: Path
    content_val_path: Path
    card_path: Path
    audit: DatasetAuditResult
    total_examples: int
    train_count: int
    val_count: int
    content_count: int
    counts_by_source: dict[str, int] = field(default_factory=dict)
    counts_by_action: dict[str, int] = field(default_factory=dict)


def _manifest_path() -> Path:
    ensure_spark_home()
    return get_spark_home() / "dataset" / "included_runs.json"


def _default_export_dir() -> Path:
    ensure_spark_home()
    return get_spark_home() / "dataset" / "export"


def get_blocklist_path() -> Path:
    ensure_spark_home()
    return get_spark_home() / "dataset_blocklist.txt"


def _load_blocklist_terms() -> list[str]:
    path = get_blocklist_path()
    if not path.exists():
        return []
    terms: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        terms.append(clean)
    return terms


def _load_profile_terms() -> list[str]:
    prof = load_user_profile()
    vals = [prof.full_name, prof.designation, prof.organization, prof.phone, prof.city]
    return [v.strip() for v in vals if v and len(v.strip()) >= 3]


def _extract_run_recipe(task_meta: dict[str, Any]) -> str:
    explicit = str(task_meta.get("recipe") or "").strip().lower()
    if explicit:
        return explicit
    task_str = str(task_meta.get("task") or "").strip()
    m = re.match(r"^recipe:([a-z0-9_-]+)\b", task_str, re.I)
    if m:
        return m.group(1).lower()
    return ""


def _assert_run_allowed_for_dataset(run_id: str, config: Optional[SparkConfig] = None) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Enforce opt-in whitelist, private-source denials, and completed success state."""
    cfg = config or load_config()
    run_dir = get_spark_home() / "runs" / run_id
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Run '{run_id}' not found in {get_spark_home() / 'runs'}.")

    task_meta = json.loads((run_dir / "task.json").read_text(encoding="utf-8")) if (run_dir / "task.json").exists() else {}
    res_meta = json.loads((run_dir / "result.json").read_text(encoding="utf-8")) if (run_dir / "result.json").exists() else {}

    recipe_name = _extract_run_recipe(task_meta)
    task_text = str(task_meta.get("task") or "")
    url_text = str(task_meta.get("url") or task_meta.get("start_url") or "")
    combined_meta = f"{recipe_name} {task_text} {url_text}".lower()

    # Hard deny private recipes/domains regardless of config
    for denied in DENIED_PRIVATE_SOURCES:
        if recipe_name == denied or re.search(rf"\b{re.escape(denied)}\b", combined_meta):
            log_audit_event(
                "dataset",
                f"include_run({run_id})",
                "BLOCKED",
                "blocked",
                f"Denied private source token '{denied}' cannot enter training dataset.",
            )
            raise PermissionError(
                f"Run '{run_id}' touches blocked private source ('{denied}') and can NEVER be included in datasets."
            )

    for domain in _DENIED_URL_DOMAINS:
        if domain in url_text.lower():
            raise PermissionError(
                f"Run '{run_id}' uses private domain '{domain}' and cannot be included in datasets."
            )

    allow_set = {r.strip().lower() for r in cfg.dataset_allow_recipes if r.strip()}
    if not recipe_name or recipe_name not in allow_set:
        raise PermissionError(
            f"Run '{run_id}' (recipe={recipe_name or 'none'}) is not on dataset_allow_recipes whitelist ({sorted(allow_set)})."
        )

    if not bool(res_meta.get("success", False)):
        raise ValueError(
            f"Run '{run_id}' did not finish successfully (success=False) and cannot be included."
        )

    return run_dir, task_meta, res_meta


def list_included_runs() -> list[str]:
    """Return sorted list of explicitly opted-in run IDs."""
    mpath = _manifest_path()
    if not mpath.exists():
        return []
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("runs"), list):
            return sorted({str(x).strip() for x in data["runs"] if str(x).strip()})
    except Exception:
        pass
    return []


def _save_included_runs(runs: list[str]) -> None:
    mpath = _manifest_path()
    mpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "runs": sorted({str(r).strip() for r in runs if str(r).strip()}),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    tmp = mpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(mpath)


def include_run_in_dataset(run_id: str, *, config: Optional[SparkConfig] = None) -> list[str]:
    """Explicitly opt-in an allowlisted successful run for dataset export."""
    _assert_run_allowed_for_dataset(run_id, config=config)
    cur = list_included_runs()
    if run_id not in cur:
        cur.append(run_id)
        _save_included_runs(cur)
    log_audit_event("dataset", f"include_run({run_id})", "SAFE", "allowed", "Explicit opt-in added.")
    return list_included_runs()


def exclude_run_from_dataset(run_id: str) -> list[str]:
    """Remove a run ID from the dataset opt-in manifest."""
    cur = [r for r in list_included_runs() if r != run_id]
    _save_included_runs(cur)
    log_audit_event("dataset", f"exclude_run({run_id})", "SAFE", "allowed", "Opt-in removed.")
    return cur


def _scrub_privacy_text(text: str, *, profile_terms: list[str], block_terms: list[str]) -> str:
    cleaned = redact_secrets(text or "")
    for term in profile_terms:
        cleaned = re.sub(re.escape(term), "[USER_PROFILE]", cleaned, flags=re.I)
    for term in block_terms:
        cleaned = re.sub(re.escape(term), "[BLOCKED]", cleaned, flags=re.I)
    return cleaned


def _load_step_snapshots_index() -> dict[tuple[str, int], str]:
    """Load recorded snapshot prompts keyed by (run_id, step_num) from ~/.spark/dataset/steps.jsonl."""
    path = get_spark_home() / "dataset" / "steps.jsonl"
    out: dict[tuple[str, int], str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            rid = str(rec.get("run_id") or "")
            st = int(rec.get("step") or 0)
            snap = str(rec.get("snapshot") or "")
            if rid and st > 0 and snap:
                out[(rid, st)] = snap
        except Exception:
            continue
    return out


def _normalize_action_json(action_obj: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if not isinstance(action_obj, dict):
        return None, None
    act = str(action_obj.get("action") or "").strip().lower()
    if not act:
        return None, None
    return action_obj, act


def _extract_real_run_examples(
    *,
    config: SparkConfig,
    profile_terms: list[str],
    block_terms: list[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract filtered, redacted chat examples strictly from opted-in allowlisted successful runs."""
    included = list_included_runs()
    if not included:
        return [], {}

    snap_index = _load_step_snapshots_index()
    examples: list[dict[str, Any]] = []
    filter_stats: dict[str, int] = Counter()

    for run_id in included:
        try:
            run_dir, task_meta, _res_meta = _assert_run_allowed_for_dataset(run_id, config=config)
        except Exception:
            filter_stats["rejected_runs"] += 1
            continue

        steps_file = run_dir / "steps.jsonl"
        if not steps_file.exists():
            continue

        raw_steps: list[dict[str, Any]] = []
        for line in steps_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                raw_steps.append(json.loads(line))
            except Exception:
                filter_stats["dropped_invalid_json"] += 1

        # Identify actions rejected ("no" / denied / cancelled / blocked) in Stage 6 audit log
        denied_actions: set[str] = set()
        for au in read_audit_log(run_id=run_id):
            if str(au.get("decision") or "").lower() in ("no", "denied", "cancelled", "blocked"):
                denied_actions.add(str(au.get("action") or ""))

        plan = Plan(
            subgoals=list(task_meta.get("plan") or [str(task_meta.get("task") or "Complete task")]),
            start_url=task_meta.get("start_url") or task_meta.get("url"),
        )
        task_str = str(task_meta.get("task") or "")

        prev_sig: Optional[tuple[str, str]] = None
        for idx, st in enumerate(raw_steps):
            step_no = int(st.get("step") or (idx + 1))
            act_obj, act_type = _normalize_action_json(st.get("action"))
            if act_obj is None or act_type is None:
                filter_stats["dropped_invalid_json"] += 1
                continue

            res = st.get("result") or {}
            ok = bool(res.get("ok", False))
            changed = bool(res.get("changed", True))

            if any(act_type in da.lower() and str(act_obj.get("id", "")) in da for da in denied_actions):
                filter_stats["dropped_safety_denied"] += 1
                continue

            if not ok:
                filter_stats["dropped_failed_steps"] += 1
                continue

            # Drop no-op interactive actions or exact immediate repeats
            if not changed and act_type in ("click", "type", "select"):
                filter_stats["dropped_noop_steps"] += 1
                continue

            snap_hash = str(st.get("snapshot_hash") or "")
            cur_sig = (snap_hash, json.dumps(act_obj, sort_keys=True))
            if cur_sig == prev_sig:
                filter_stats["dropped_repeat_steps"] += 1
                continue
            prev_sig = cur_sig

            # Check whether immediate predecessor failed -> tag as recovery example
            is_recovery = False
            warning_txt: Optional[str] = None
            if idx > 0:
                prev_st = raw_steps[idx - 1]
                prev_res = prev_st.get("result") or {}
                if not bool(prev_res.get("ok", True)):
                    is_recovery = True
                    warning_txt = f"Previous action failed ({prev_res.get('message', 'error')}); provide corrected action."

            snap_txt = str(st.get("snapshot") or snap_index.get((run_id, step_no)) or "")
            if not snap_txt:
                snap_obj = Snapshot(
                    title=str(task_meta.get("recipe") or "Task"),
                    url=str(res.get("new_url") or task_meta.get("url") or "http://127.0.0.1/"),
                    visible_text=str(st.get("prompt") or res.get("message") or ""),
                )
                user_prompt = build_step_prompt(task_str, plan, snap_obj, warning=warning_txt)
            else:
                user_prompt = (
                    f"CURRENT SUB-GOAL: {plan.current_subgoal() or task_str}\n\n"
                    f"TASK: {task_str}\n\n"
                    + (f"WARNING: {warning_txt}\n\n" if warning_txt else "")
                    + snap_txt
                )

            clean_user = _scrub_privacy_text(user_prompt, profile_terms=profile_terms, block_terms=block_terms)
            clean_assistant = _scrub_privacy_text(
                json.dumps(act_obj, separators=(",", ":")),
                profile_terms=profile_terms,
                block_terms=block_terms,
            )

            # Skip if redaction replaced typed text when action is no longer faithful
            src_label = "recovery" if is_recovery else "real_opt_in"
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": clean_user},
                        {"role": "assistant", "content": clean_assistant},
                    ],
                    "meta": {
                        "source": src_label,
                        "run_id": run_id,
                        "action_type": act_type,
                    },
                }
            )
            filter_stats[f"kept_{src_label}"] += 1

    return examples, dict(filter_stats)


def _dedupe_and_cap_actions(
    records: list[dict[str, Any]],
    *,
    max_examples: int = 0,
    max_action_share: float = 0.40,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate near-identical pairs and cap dominant action share so `click` never dominates."""
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    dupes_removed = 0

    for rec in records:
        msgs = rec.get("messages") or []
        user_txt = str(msgs[1]["content"]) if len(msgs) >= 2 else ""
        asst_txt = str(msgs[2]["content"]) if len(msgs) >= 3 else ""
        norm_key = hashlib.sha256(
            (" ".join(user_txt.split()) + "\n" + " ".join(asst_txt.split())).encode("utf-8")
        ).hexdigest()
        if norm_key in seen:
            dupes_removed += 1
            continue
        seen.add(norm_key)
        deduped.append(rec)

    rng = random.Random(seed)
    rng.shuffle(deduped)

    # Group by action_type
    by_action: dict[str, list[dict[str, Any]]] = {}
    for rec in deduped:
        act = str((rec.get("meta") or {}).get("action_type") or "other")
        by_action.setdefault(act, []).append(rec)

    # Iteratively enforce max_action_share when multiple action classes exist
    capped_removed = 0
    if len(by_action) >= 3 and max_action_share < 1.0:
        while True:
            total_now = sum(len(v) for v in by_action.values())
            if total_now < 10:
                break
            max_allowed = max(1, int(math.floor(max_action_share * total_now)))
            changed_pass = False
            for act, items in by_action.items():
                if len(items) > max_allowed:
                    drop_n = len(items) - max_allowed
                    by_action[act] = items[:max_allowed]
                    capped_removed += drop_n
                    changed_pass = True
            if not changed_pass:
                break

    combined: list[dict[str, Any]] = []
    for items in by_action.values():
        combined.extend(items)
    rng.shuffle(combined)

    if max_examples > 0 and len(combined) > max_examples:
        # Take balanced proportional slice up to max_examples while respecting cap
        combined = combined[:max_examples]

    return combined, {"deduped_removed": dupes_removed, "action_cap_removed": capped_removed}


def audit_dataset(
    dataset_dir: str | Path,
    *,
    extra_blocklist_terms: Optional[list[str]] = None,
) -> DatasetAuditResult:
    """Scan all exported JSONL files for emails, phones, tokens, card digits, profile values, and blocklist terms."""
    dpath = Path(dataset_dir).expanduser().resolve()
    if not dpath.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dpath}")

    profile_terms = _load_profile_terms()
    block_terms = _load_blocklist_terms() + list(extra_blocklist_terms or [])
    jsonl_files = sorted(dpath.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in {dpath}")

    hits: list[DatasetAuditHit] = []
    records_scanned = 0

    for jfile in jsonl_files:
        for line_no, raw_line in enumerate(jfile.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if not raw_line.strip():
                continue
            records_scanned += 1
            for match in _RE_EMAIL.finditer(raw_line):
                hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="email", sample=match.group(0)[:40]))
            for match in _RE_PHONE.finditer(raw_line):
                hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="phone", sample=match.group(0)[:40]))
            for match in _RE_SSN.finditer(raw_line):
                hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="ssn", sample=match.group(0)[:40]))
            for label, pat in (
                ("github_token", _RE_GITHUB_TOKEN),
                ("openai_token", _RE_SK_TOKEN),
                ("google_api_key", _RE_AIZA_TOKEN),
                ("bearer_token", _RE_BEARER),
            ):
                for m in pat.finditer(raw_line):
                    hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule=label, sample=m.group(0)[:24]))
            for m in _RE_CARD_DIGITS.finditer(raw_line):
                if _looks_like_card_number(m.group(0)):
                    hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="card_digits", sample="****"))
            for found in scan_text_for_secrets(raw_line):
                if not any(h.line_no == line_no and h.file == jfile.name and h.rule == found for h in hits):
                    if found not in ("email", "phone", "ssn", "card"):
                        hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule=f"secret:{found}", sample="[matched]"))

            low = raw_line.lower()
            for tok in _BUILTIN_PRIVACY_TOKENS:
                if tok.lower() in low:
                    hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="builtin_privacy_token", sample=tok))
            for term in profile_terms:
                if term.lower() in low:
                    hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="user_profile_leak", sample="[profile_term]"))
            for term in block_terms:
                if term.lower() in low:
                    hits.append(DatasetAuditHit(file=jfile.name, line_no=line_no, rule="blocklist_hit", sample=term[:24]))

    return DatasetAuditResult(
        passed=(len(hits) == 0),
        files_scanned=len(jsonl_files),
        records_scanned=records_scanned,
        hits=hits,
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_dataset_card(
    card_path: Path,
    *,
    total_examples: int,
    train_count: int,
    val_count: int,
    content_count: int,
    counts_by_source: dict[str, int],
    counts_by_action: dict[str, int],
    filter_stats: dict[str, int],
    audit: DatasetAuditResult,
    max_action_share: float,
    seed: int,
) -> None:
    lines = [
        "# Spark Fine-Tuning Dataset Card",
        "",
        f"- **Generated:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Seed:** {seed}",
        f"- **Total Action Examples:** {total_examples} (train={train_count}, val={val_count})",
        f"- **Content-Generation Examples:** {content_count}",
        f"- **Max Action Share Cap:** {int(max_action_share * 100)}%",
        f"- **Privacy Audit Result:** {'PASSED' if audit.passed else 'FAILED'} "
        f"(files={audit.files_scanned}, records={audit.records_scanned}, hits={len(audit.hits)})",
        "",
        "## Sources",
        "",
    ]
    for src, cnt in sorted(counts_by_source.items()):
        lines.append(f"- `{src}`: {cnt}")
    lines.extend(["", "## Action Distribution", ""])
    for act, cnt in sorted(counts_by_action.items()):
        pct = round((cnt / max(1, total_examples)) * 100, 1)
        lines.append(f"- `{act}`: {cnt} ({pct}%)")
    lines.extend(
        [
            "",
            "## Quality & Privacy Filters Applied",
            "",
            "- Explicit opt-in per real run (`spark dataset include <run_id>`), restricted to `dataset_allow_recipes`.",
            "- Hard refusal of Gmail, Classroom, class notes, file index, letters/user profile, Canva, and personal documents.",
            "- Dropped steps from failed runs, `ok=False` steps (unless paired with immediate corrected recovery step), no-ops, invalid JSON, and safety-gate rejections.",
            "- Deduplicated near-identical `(prompt, action)` pairs and capped dominant action shares.",
            f"- Filter diagnostics: {json.dumps(filter_stats)}",
            "",
        ]
    )
    card_path.write_text("\n".join(lines), encoding="utf-8")


def build_dataset(
    *,
    out_dir: Optional[str | Path] = None,
    max_examples: int = 2000,
    synth_count: int = 2000,
    content_count: int = 200,
    val_split: float = 0.05,
    max_action_share: float = 0.40,
    seed: int = 42,
    config: Optional[SparkConfig] = None,
) -> BuildResult:
    """Build chat-format train/val JSONL + content-gen JSONL, write dataset card, and enforce strict audit."""
    cfg = config or load_config()
    target_dir = Path(out_dir).expanduser().resolve() if out_dir else _default_export_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    profile_terms = _load_profile_terms()
    block_terms = _load_blocklist_terms()

    real_examples, real_filters = _extract_real_run_examples(
        config=cfg,
        profile_terms=profile_terms,
        block_terms=block_terms,
    )
    synth_budget = max(0, min(int(synth_count), max(0, max_examples - len(real_examples))) if max_examples > 0 else int(synth_count))
    synth_examples = generate_synthetic_episodes(synth_budget, seed=seed)

    combined, cap_stats = _dedupe_and_cap_actions(
        [*real_examples, *synth_examples],
        max_examples=max_examples,
        max_action_share=max_action_share,
        seed=seed,
    )
    all_filter_stats = {**real_filters, **cap_stats}

    if not combined:
        raise ValueError("No valid training examples remained after quality/privacy filtering.")

    n_val = max(1, int(round(len(combined) * val_split))) if len(combined) >= 2 and val_split > 0 else 0
    if n_val >= len(combined):
        n_val = max(0, len(combined) - 1)
    val_records = combined[:n_val]
    train_records = combined[n_val:]

    content_all = generate_synthetic_content_examples(content_count, seed=seed)
    c_val_n = max(1, int(round(len(content_all) * val_split))) if len(content_all) >= 2 and val_split > 0 else 0
    content_val = content_all[:c_val_n]
    content_train = content_all[c_val_n:]

    train_path = target_dir / "train.jsonl"
    val_path = target_dir / "val.jsonl"
    c_train_path = target_dir / "content_train.jsonl"
    c_val_path = target_dir / "content_val.jsonl"
    card_path = target_dir / "dataset_card.md"

    _write_jsonl(train_path, train_records)
    _write_jsonl(val_path, val_records)
    _write_jsonl(c_train_path, content_train)
    _write_jsonl(c_val_path, content_val)

    audit = audit_dataset(target_dir)
    if not audit.passed:
        # Remove failed export files immediately so unsafe datasets cannot linger
        for p in (train_path, val_path, c_train_path, c_val_path):
            if p.exists():
                p.unlink()
        sample_desc = "; ".join(f"{h.file}:{h.line_no}({h.rule})" for h in audit.hits[:5])
        log_audit_event("dataset", "dataset_build", "BLOCKED", "failed", f"Audit hits: {sample_desc}")
        raise ValueError(f"Dataset privacy audit FAILED ({len(audit.hits)} hits): {sample_desc}")

    src_counts = dict(Counter(str((r.get("meta") or {}).get("source") or "unknown") for r in combined))
    act_counts = dict(Counter(str((r.get("meta") or {}).get("action_type") or "unknown") for r in combined))

    _write_dataset_card(
        card_path,
        total_examples=len(combined),
        train_count=len(train_records),
        val_count=len(val_records),
        content_count=len(content_all),
        counts_by_source=src_counts,
        counts_by_action=act_counts,
        filter_stats=all_filter_stats,
        audit=audit,
        max_action_share=max_action_share,
        seed=seed,
    )

    log_audit_event(
        "dataset",
        "dataset_build",
        "SAFE",
        "allowed",
        f"examples={len(combined)}, content={len(content_all)}, audit=PASSED",
    )
    return BuildResult(
        out_dir=target_dir,
        train_path=train_path,
        val_path=val_path,
        content_train_path=c_train_path,
        content_val_path=c_val_path,
        card_path=card_path,
        audit=audit,
        total_examples=len(combined),
        train_count=len(train_records),
        val_count=len(val_records),
        content_count=len(content_all),
        counts_by_source=src_counts,
        counts_by_action=act_counts,
    )


def get_dataset_stats(dataset_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Return counts of opted-in runs and built examples broken down by source and action type."""
    target_dir = Path(dataset_dir).expanduser().resolve() if dataset_dir else _default_export_dir()
    included = list_included_runs()
    by_source: Counter[str] = Counter()
    by_action: Counter[str] = Counter()
    files_present: list[str] = []

    for fname in ("train.jsonl", "val.jsonl", "content_train.jsonl", "content_val.jsonl"):
        fpath = target_dir / fname
        if not fpath.exists():
            continue
        files_present.append(fname)
        for line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                meta = rec.get("meta") or {}
                by_source[str(meta.get("source") or "unknown")] += 1
                by_action[str(meta.get("action_type") or "unknown")] += 1
            except Exception:
                continue

    return {
        "dataset_dir": str(target_dir),
        "included_runs": included,
        "included_runs_count": len(included),
        "total_exported": sum(by_source.values()),
        "by_source": dict(by_source),
        "by_action": dict(by_action),
        "files": files_present,
    }
