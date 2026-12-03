"""Recipe execution progress persistence (~/.spark/runs/<run_id>/progress.json)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class RecipeStepProgress(BaseModel):
    """Per-step completion record stored in progress.json."""

    step_index: int
    name: str
    status: Literal["pending", "running", "done", "failed"] = "pending"
    attempts: int = 0
    used_fallback: bool = False
    message: str = ""
    duration_s: float = 0.0


class RecipeProgress(BaseModel):
    """Resumable recipe progress state written to progress.json after every step."""

    run_id: str
    recipe_name: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    step_names: list[str] = Field(default_factory=list)
    completed_steps: list[int] = Field(default_factory=list)
    current_step: int = 0
    steps: list[RecipeStepProgress] = Field(default_factory=list)
    outputs: dict[str, Any] = Field(default_factory=dict)
    status: Literal["running", "completed", "failed", "stopped"] = "running"
    updated_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )


def save_progress(run_dir: Path, progress: RecipeProgress) -> Path:
    """Write ``progress.json`` atomically to ``run_dir`` after a step."""
    run_dir.mkdir(parents=True, exist_ok=True)
    progress.updated_at = datetime.now().isoformat(timespec="seconds")
    target = run_dir / "progress.json"
    target.write_text(progress.model_dump_json(indent=2), encoding="utf-8")
    return target


def load_progress(run_dir: Path) -> Optional[RecipeProgress]:
    """Load ``progress.json`` from ``run_dir`` if present and valid."""
    target = run_dir / "progress.json"
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return RecipeProgress(**data)
    except Exception:
        return None
