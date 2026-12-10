"""Run logging and fine-tuning dataset persistence for Spark CLI."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Optional
import uuid

from spark_cli.agent.actions import ActionResult, SparkAction, TypeAction
from spark_cli.agent.memory import redact_action_dict, redact_prompt_secrets
from spark_cli.agent.planner import Plan
from spark_cli.agent.snapshot import Snapshot, estimate_tokens
from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.safety.secrets import redact_secrets, scan_text_for_secrets


def generate_run_id() -> str:
    """Create a sortable unique run identifier."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{stamp}_{suffix}"


class RunLogger:
    """Persists task metadata, step logs, screenshots, final result, and dataset pairs."""

    def __init__(
        self,
        task: str,
        url: Optional[str],
        provider_name: str,
        model_name: str,
        run_id: Optional[str] = None,
    ) -> None:
        ensure_spark_home()
        spark_home = get_spark_home()
        self.run_id = run_id or generate_run_id()
        self.run_dir = spark_home / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.task_file = self.run_dir / "task.json"
        self.steps_file = self.run_dir / "steps.jsonl"
        self.result_file = self.run_dir / "result.json"

        self.dataset_dir = spark_home / "dataset"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_file = self.dataset_dir / "steps.jsonl"

        self.started_at = datetime.now().isoformat(timespec="seconds")
        safe_task = redact_secrets(task)
        self._task_meta: dict[str, Any] = {
            "run_id": self.run_id,
            "task": safe_task,
            "url": url,
            "provider": provider_name,
            "model": model_name,
            "started_at": self.started_at,
            "plan": [],
        }
        self._write_task_meta()

    def _write_task_meta(self) -> None:
        self.task_file.write_text(
            json.dumps(self._task_meta, indent=2), encoding="utf-8"
        )

    def set_plan(self, plan: Plan) -> None:
        """Record the generated sub-goal plan into task.json."""
        self._task_meta["plan"] = plan.subgoals
        self._task_meta["start_url"] = plan.start_url
        self._write_task_meta()

    def log_step(
        self,
        step_num: int,
        snapshot: Snapshot,
        prompt_text: str,
        raw_output: str,
        action: Optional[SparkAction],
        result: ActionResult,
        duration_s: float,
        screenshot_jpeg: Optional[bytes] = None,
    ) -> None:
        """Append a single step entry to steps.jsonl and save step screenshot."""
        redacted_action: Optional[dict[str, Any]] = None
        safe_raw_output = redact_secrets(raw_output)
        thought: Optional[str] = None
        if action is not None:
            redacted_action = redact_action_dict(action, snapshot)
            raw_thought = getattr(action, "thought", None)
            thought = redact_secrets(raw_thought) if raw_thought else None
            if (
                isinstance(action, TypeAction)
                and redacted_action.get("text") == "[REDACTED]"
                and action.text
            ):
                safe_raw_output = safe_raw_output.replace(action.text, "[REDACTED]")

        shot_name: Optional[str] = None
        if screenshot_jpeg:
            shot_name = f"step_{step_num:03d}.jpg"
            (self.run_dir / shot_name).write_bytes(screenshot_jpeg)

        entry = {
            "step": step_num,
            "snapshot_hash": snapshot.content_hash,
            "prompt_tokens": estimate_tokens(prompt_text),
            "raw_output": safe_raw_output,
            "thought": thought,
            "action": redacted_action,
            "result": {
                "ok": result.ok,
                "message": redact_secrets(result.message),
                "new_url": result.new_url,
                "changed": result.changed,
            },
            "duration_s": round(duration_s, 3),
            "screenshot": shot_name,
        }

        with open(self.steps_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        if result.ok and redacted_action is not None:
            dataset_entry = {
                "run_id": self.run_id,
                "step": step_num,
                "snapshot": redact_prompt_secrets(snapshot.to_prompt()),
                "action": redacted_action,
            }
            with open(self.dataset_file, "a", encoding="utf-8") as df:
                df.write(json.dumps(dataset_entry) + "\n")

    def save_result(
        self,
        success: bool,
        result_text: str,
        steps: int,
        final_url: Optional[str],
        files: list[str],
        duration_s: float,
        *,
        loop_completed: bool = False,
    ) -> None:
        """Write final run summary to result.json."""
        payload = {
            "run_id": self.run_id,
            "success": success,
            "result_text": redact_secrets(result_text),
            "steps": steps,
            "final_url": final_url,
            "files": files,
            "duration_s": round(duration_s, 3),
            "loop_completed": bool(loop_completed),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.result_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_since_cutoff(since: str) -> Optional[datetime]:
    """Parse '--since' values like '24h', '7d', '2026-12-01', or ISO timestamps."""
    from datetime import timedelta

    raw = since.strip()
    if not raw:
        return None
    low = raw.lower()
    if low.endswith(("h", "d", "m", "w")) and low[:-1].isdigit():
        qty = int(low[:-1])
        unit = low[-1]
        delta_map = {
            "m": timedelta(minutes=qty),
            "h": timedelta(hours=qty),
            "d": timedelta(days=qty),
            "w": timedelta(weeks=qty),
        }
        return datetime.now() - delta_map[unit]
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def list_runs(
    limit: int = 20,
    *,
    success: Optional[bool] = None,
    since: Optional[str] = None,
    recipe: Optional[str] = None,
    search: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return metadata for recent runs under ~/.spark/runs/ ordered newest first."""
    ensure_spark_home()
    runs_dir = get_spark_home() / "runs"
    if not runs_dir.exists():
        return []

    cutoff = _parse_since_cutoff(since) if since else None
    recipe_filter = recipe.strip().lower() if recipe else None
    search_filter = search.strip().lower() if search else None

    records: list[dict[str, Any]] = []
    dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )

    for rdir in dirs:
        task_path = rdir / "task.json"
        res_path = rdir / "result.json"
        task_data: dict[str, Any] = {}
        res_data: dict[str, Any] = {}
        try:
            if task_path.exists():
                task_data = json.loads(task_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        try:
            if res_path.exists():
                res_data = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception:
            pass

        rec_success = res_data.get("success")
        if success is True and rec_success is not True:
            continue
        if success is False and rec_success is not False:
            continue

        started_str = str(task_data.get("started_at", ""))
        if cutoff is not None:
            try:
                started_dt = datetime.fromisoformat(started_str)
                if started_dt < cutoff:
                    continue
            except ValueError:
                continue

        task_str = str(task_data.get("task", "(unknown)"))
        rec_recipe = ""
        if task_str.lower().startswith("recipe:"):
            rec_recipe = task_str.split(":", 1)[1].strip().split()[0].lower()
        elif task_data.get("recipe"):
            rec_recipe = str(task_data.get("recipe")).strip().lower()

        if recipe_filter and recipe_filter not in rec_recipe:
            continue

        result_text = str(res_data.get("result_text", ""))
        url_str = str(res_data.get("final_url") or task_data.get("url") or "")
        if search_filter:
            haystack = " ".join([rdir.name, task_str, result_text, url_str, rec_recipe]).lower()
            if search_filter not in haystack:
                continue

        records.append(
            {
                "run_id": rdir.name,
                "date": started_str,
                "task": task_str,
                "recipe": rec_recipe or None,
                "url": url_str,
                "result_text": redact_secrets(result_text),
                "success": rec_success,
                "steps": res_data.get("steps", 0),
                "duration_s": res_data.get("duration_s", 0.0),
                "run_dir": str(rdir),
            }
        )
        if limit > 0 and len(records) >= limit:
            break

    return records


def load_run(run_id: str) -> dict[str, Any]:
    """Load task, steps, and result for a given run_id."""
    runs_dir = get_spark_home() / "runs"
    rdir = runs_dir / run_id
    if not rdir.exists() or not rdir.is_dir():
        raise FileNotFoundError(f"Run '{run_id}' not found in {runs_dir}.")

    task_data: dict[str, Any] = {}
    result_data: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []

    if (rdir / "task.json").exists():
        task_data = json.loads((rdir / "task.json").read_text(encoding="utf-8"))
    if (rdir / "result.json").exists():
        result_data = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
    if (rdir / "steps.jsonl").exists():
        for line in (rdir / "steps.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                steps.append(json.loads(line))

    return {
        "run_id": run_id,
        "run_dir": str(rdir),
        "task": task_data,
        "steps": steps,
        "result": result_data,
    }


def export_run(
    run_id: str,
    fmt: str = "md",
    out_path: Optional[Path] = None,
) -> str:
    """Export a saved run's details, steps, and audit log as Markdown or JSON (secrets redacted)."""
    from spark_cli.safety.audit import read_audit_log

    data = load_run(run_id)
    audit_entries = read_audit_log(run_id=run_id)
    fmt_clean = fmt.strip().lower()
    if fmt_clean not in ("md", "json"):
        raise ValueError(f"Unsupported export format '{fmt}'. Use 'md' or 'json'.")

    safe_payload = {
        "run_id": data["run_id"],
        "task": data.get("task", {}),
        "result": data.get("result", {}),
        "steps": data.get("steps", []),
        "audit": audit_entries,
    }
    safe_json = redact_secrets(json.dumps(safe_payload, indent=2, default=str))

    if fmt_clean == "json":
        rendered = safe_json
    else:
        t = safe_payload["task"]
        r = safe_payload["result"]
        lines = [
            f"# Spark Run `{run_id}`",
            "",
            f"- **Task:** {redact_secrets(str(t.get('task', '')))}",
            f"- **URL:** {redact_secrets(str(t.get('url', '') or ''))}",
            f"- **Provider / Model:** `{t.get('provider', '')}` / `{t.get('model', '')}`",
            f"- **Started:** `{t.get('started_at', '')}`",
            f"- **Success:** `{r.get('success')}`",
            f"- **Steps:** `{r.get('steps', len(safe_payload['steps']))}`",
            f"- **Duration:** `{r.get('duration_s', 0)}s`",
            f"- **Final URL:** `{redact_secrets(str(r.get('final_url') or ''))}`",
            f"- **Result:** {redact_secrets(str(r.get('result_text', '')))}",
            "",
            "## Steps",
            "",
        ]
        for st in safe_payload["steps"]:
            act = st.get("action") or {}
            res = st.get("result") or {}
            act_name = act.get("action", "note")
            ok_mark = "OK" if res.get("ok") else "FAIL"
            lines.append(
                f"- **Step {st.get('step')}** [`{act_name}` | {ok_mark} | {st.get('duration_s', 0)}s]: "
                f"{redact_secrets(str(res.get('message', '')))}"
            )
        if audit_entries:
            lines.extend(["", "## Safety & Audit Decisions", ""])
            for au in audit_entries:
                lines.append(
                    f"- `{au.get('time', '')}` [{au.get('risk_level', '')}] "
                    f"**{au.get('decision', '')}**: {redact_secrets(str(au.get('action', '')))} "
                    f"({redact_secrets(str(au.get('reason', '')))})"
                )
        rendered = "\n".join(lines) + "\n"

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    return rendered


def build_replay_plan(run_id: str) -> list[dict[str, Any]]:
    """Inspect a saved run and build a safety-checked step replay plan (never replays secrets)."""
    from spark_cli.agent.actions import parse_action
    from spark_cli.safety.risk import classify

    data = load_run(run_id)
    task_obj = data.get("task", {})
    task_str = str(task_obj.get("task", "") if isinstance(task_obj, dict) else task_obj)
    recipe_str = str(task_obj.get("recipe", "") if isinstance(task_obj, dict) else "")
    if any(k in f"{task_str} {recipe_str}".lower() for k in ("gmail-send-files", "send-files", "gmail_send")):
        raise PermissionError("Refused: `gmail-send-files` runs can NEVER be replayed.")
    init_url = data.get("task", {}).get("url")
    plan_items: list[dict[str, Any]] = []

    if init_url:
        plan_items.append(
            {
                "step": 0,
                "action": {"action": "goto", "url": init_url},
                "risk": RiskLevel_name_and_reason("goto", init_url, task_str),
                "skip_reason": None,
                "label_hint": None,
            }
        )

    for st in data.get("steps", []):
        act_raw = st.get("action")
        if not isinstance(act_raw, dict):
            continue
        act_type = str(act_raw.get("action") or "")
        if act_type in ("finish", "ask_user"):
            continue

        label_hint = act_raw.get("label")
        act_clean = {
            k: v
            for k, v in act_raw.items()
            if k not in ("label", "field", "element")
        }

        skip_reason: Optional[str] = None
        if act_type == "type":
            txt = str(act_clean.get("text") or "")
            if txt == "[REDACTED]" or scan_text_for_secrets(txt):
                skip_reason = "Sensitive/redacted secret input is never replayed."

        risk_level = "SAFE"
        risk_reason = "Replay action"
        try:
            parsed = parse_action(json.dumps(act_clean))
            risk = classify(parsed, task=task_str, url=st.get("result", {}).get("new_url") or init_url)
            risk_level = risk.level.value
            risk_reason = risk.reason
            if risk.level.value == "BLOCKED" and skip_reason is None:
                skip_reason = f"Blocked by safety classifier: {risk.reason}"
        except Exception as exc:
            if skip_reason is None:
                skip_reason = f"Unreplayable recorded step: {exc}"

        plan_items.append(
            {
                "step": st.get("step"),
                "action": act_clean,
                "risk": {"level": risk_level, "reason": risk_reason},
                "skip_reason": skip_reason,
                "label_hint": label_hint,
            }
        )

    return plan_items


def RiskLevel_name_and_reason(kind: str, url: str, task_str: str) -> dict[str, str]:
    from spark_cli.agent.actions import GotoAction
    from spark_cli.safety.risk import classify

    risk = classify(GotoAction(url=url), task=task_str, url=url)
    return {"level": risk.level.value, "reason": risk.reason}


async def replay_run(
    run_id: str,
    *,
    dry_run: bool = False,
    headless: Optional[bool] = None,
    yolo: bool = False,
    console: Optional[Any] = None,
    session: Optional[Any] = None,
) -> dict[str, Any]:
    """Replay safe non-secret actions from a recorded run (supports --dry-run)."""
    from spark_cli.agent.actions import parse_action
    from spark_cli.agent.executor import execute
    from spark_cli.agent.snapshot import take_snapshot
    from spark_cli.browser.session import BrowserSession
    from spark_cli.config import load_config
    from spark_cli.safety.audit import is_stop_requested, log_audit_event
    from spark_cli.safety.confirm import ask_action_confirmation
    from spark_cli.safety.policy import (
        evaluate_policy,
        is_denied_url,
        load_domain_policy,
        resolve_effective_mode,
    )
    from spark_cli.safety.risk import RiskLevel, classify
    from spark_cli.ui.theme import GREEN, RED, create_console

    out_console = console or create_console()
    plan_items = build_replay_plan(run_id)
    if dry_run:
        return {
            "run_id": run_id,
            "dry_run": True,
            "executed": 0,
            "skipped": sum(1 for item in plan_items if item.get("skip_reason")),
            "failed": 0,
            "steps": plan_items,
        }

    cfg = load_config()
    domain_policy = load_domain_policy()
    effective_mode = resolve_effective_mode(cfg, domain_policy, yolo=yolo)
    effective_headless = cfg.headless if headless is None else headless
    replay_audit_id = f"replay_{run_id}"
    data = load_run(run_id)
    task_obj = data.get("task", {})
    task_str = str(task_obj.get("task", "") if isinstance(task_obj, dict) else task_obj)
    recipe_str = str(task_obj.get("recipe", "") if isinstance(task_obj, dict) else "")
    if any(k in f"{task_str} {recipe_str}".lower() for k in ("gmail-send-files", "send-files", "gmail_send")):
        raise PermissionError("Refused: `gmail-send-files` runs can NEVER be replayed.")

    owns_session = session is None
    active_session = session or BrowserSession(
        profile=cfg.profile,
        headless=effective_headless,
        downloads_dir=cfg.downloads_dir,
        config=cfg,
    )

    executed = 0
    skipped = 0
    failed = 0
    step_logs: list[dict[str, Any]] = []
    remembered_caution: set[str] = set()

    try:
        if owns_session:
            await active_session.start()

        for item in plan_items:
            if is_stop_requested():
                out_console.print(f"[{RED}]STOP file present; halting replay.[/]")
                break

            if item.get("skip_reason"):
                skipped += 1
                step_logs.append(
                    {"step": item["step"], "status": "skipped", "reason": item["skip_reason"]}
                )
                log_audit_event(
                    replay_audit_id,
                    f"replay step {item['step']}",
                    item["risk"]["level"],
                    "skipped",
                    item["skip_reason"],
                )
                continue

            act_dict = dict(item["action"])
            snap = await take_snapshot(active_session.page, include_screenshot=False)

            # Re-resolve dynamic element ID by recorded label if ID changed
            if "id" in act_dict and item.get("label_hint"):
                hint_low = str(item["label_hint"]).strip().lower()
                cur_el = next((e for e in snap.elements if e.id == act_dict["id"]), None)
                if cur_el is None or (cur_el.label or "").strip().lower() != hint_low:
                    matched = next(
                        (e for e in snap.elements if hint_low and hint_low in (e.label or "").lower()),
                        None,
                    )
                    if matched is not None:
                        act_dict["id"] = matched.id

            action_obj = parse_action(json.dumps(act_dict))
            cur_url = snap.url
            if getattr(action_obj, "action", "") == "goto" and is_denied_url(
                getattr(action_obj, "url", ""), domain_policy
            ):
                skipped += 1
                reason = "URL blocked by deny_domains."
                log_audit_event(replay_audit_id, f"goto {action_obj.url}", RiskLevel.BLOCKED.value, "blocked", reason)
                step_logs.append({"step": item["step"], "status": "blocked", "reason": reason})
                continue

            risk = classify(action_obj, snapshot=snap, task=task_str, url=cur_url)
            policy_res = evaluate_policy(
                risk,
                url=cur_url,
                policy=domain_policy,
                mode=effective_mode,
                remembered_caution_kinds=remembered_caution,
            )
            if policy_res.decision == "block":
                skipped += 1
                log_audit_event(replay_audit_id, action_obj.action, risk.level.value, "blocked", policy_res.reason, url=cur_url)
                step_logs.append({"step": item["step"], "status": "blocked", "reason": policy_res.reason})
                continue
            if policy_res.decision == "ask":
                choice = await asyncio.to_thread(
                    ask_action_confirmation,
                    risk,
                    action_obj,
                    snap,
                    task=task_str,
                    url=cur_url,
                    console=out_console,
                )
                if choice == "s":
                    break
                if choice == "n":
                    skipped += 1
                    log_audit_event(replay_audit_id, action_obj.action, risk.level.value, "denied", risk.reason, url=cur_url)
                    step_logs.append({"step": item["step"], "status": "denied", "reason": risk.reason})
                    continue
                if choice == "a" and risk.level == RiskLevel.CAUTION:
                    remembered_caution.add(risk.kind)

            res = await execute(
                action_obj,
                active_session,
                snap,
            )
            if res.ok:
                executed += 1
                step_logs.append({"step": item["step"], "status": "ok", "message": res.message})
                out_console.print(f"[{GREEN}]✔[/] Step {item['step']} ({action_obj.action}): {res.message}")
            else:
                failed += 1
                step_logs.append({"step": item["step"], "status": "failed", "message": res.message})
                out_console.print(f"[{RED}]✘[/] Step {item['step']} ({action_obj.action}): {res.message}")

    finally:
        if owns_session:
            await active_session.close()

    return {
        "run_id": run_id,
        "dry_run": False,
        "executed": executed,
        "skipped": skipped,
        "failed": failed,
        "steps": step_logs,
    }
