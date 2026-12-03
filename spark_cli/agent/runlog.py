"""Run logging and fine-tuning dataset persistence for Spark CLI."""

from __future__ import annotations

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
        safe_task = redact_secrets(task) if scan_text_for_secrets(task) else task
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
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.result_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    """Return metadata for recent runs under ~/.spark/runs/ ordered newest first."""
    ensure_spark_home()
    runs_dir = get_spark_home() / "runs"
    if not runs_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )

    for rdir in dirs[:limit]:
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

        records.append(
            {
                "run_id": rdir.name,
                "date": task_data.get("started_at", ""),
                "task": task_data.get("task", "(unknown)"),
                "success": res_data.get("success"),
                "steps": res_data.get("steps", 0),
                "duration_s": res_data.get("duration_s", 0.0),
                "run_dir": str(rdir),
            }
        )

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
