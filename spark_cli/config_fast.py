"""Lightweight stdlib-only config loader for instant interactive CLI startup (<2ms, no Pydantic import)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import tomllib
from typing import Any


def get_spark_home_fast() -> Path:
    """Resolve ~/.spark or $SPARK_HOME without importing Pydantic."""
    override = os.environ.get("SPARK_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".spark").resolve()


def get_config_path_fast() -> Path:
    """Return path to ~/.spark/config.toml without importing Pydantic."""
    return get_spark_home_fast() / "config.toml"


@dataclass(frozen=True)
class FastSparkConfig:
    """Read-only fast config mirror matching SparkConfig defaults cleanly."""

    provider: str = "ollama"
    model: str = "qwen2.5:7b-instruct"
    embed_model: str = "nomic-embed-text"
    ollama_host: str = "http://localhost:11434"
    headless: bool = False
    max_steps: int = 40
    yolo: bool = False
    safe_mode: bool = True
    safety_mode: str = "normal"
    profile: str = "default"
    browser_channel: str = "auto"
    viewport: str = "1280x800"
    lite_mode: bool = False
    downloads_dir: str = "./downloads"
    screenshots_dir: str = "~/.spark/screenshots"
    auto_report: bool = False
    theme: str = "dark"
    animation: bool = True
    logo: str = "big"
    fast_model: str = ""
    keep_alive: str = "30m"
    snapshot_max_tokens: int = 1200
    history_steps: int = 3
    action_num_predict: int = 200
    num_ctx: int = 3072
    max_workers: int = 2
    parallel_model_slots: int = 1
    min_free_ram_mb: int = 1200
    actions_per_minute: int = 60

    def model_copy(self, *, update: dict[str, Any] | None = None) -> "FastSparkConfig":
        """Return an updated copy compatible with Pydantic's ``model_copy``."""
        if not update:
            return self
        valid = {k: v for k, v in update.items() if hasattr(self, k)}
        return replace(self, **valid)

    def model_dump(self) -> dict[str, Any]:
        """Return a dict representation compatible with Pydantic's ``model_dump``."""
        return asdict(self)


def load_config_fast() -> FastSparkConfig:
    """Load config.toml via stdlib tomllib only (never creates files or imports Pydantic)."""
    cfg_path = get_config_path_fast()
    if not cfg_path.is_file():
        return FastSparkConfig()
    try:
        raw: dict[str, Any] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        allowed = FastSparkConfig.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in allowed}
        return FastSparkConfig(**filtered)
    except Exception:
        return FastSparkConfig()
