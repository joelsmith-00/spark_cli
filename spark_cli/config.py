"""Configuration management for Spark CLI.

Handles loading, validating, and persisting user configuration stored in
~/.spark/config.toml, as well as initializing required directory structures.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, ClassVar, Literal
import tomllib

from pydantic import BaseModel, Field
import tomli_w


class SparkConfig(BaseModel):
    """Configuration model for Spark CLI settings."""

    provider: str = Field(
        default="ollama",
        description="LLM provider name (e.g., ollama, gemini, anthropic, openai).",
    )
    model: str = Field(
        default="qwen2.5:7b-instruct",
        description="Default model identifier to use with the provider.",
    )
    embed_model: str = Field(
        default="nomic-embed-text",
        description="Default embedding model identifier to use.",
    )
    ollama_host: str = Field(
        default="http://localhost:11434",
        description="Base URL for local Ollama server.",
    )
    headless: bool = Field(
        default=False,
        description="Whether to run the browser in headless mode by default.",
    )
    max_steps: int = Field(
        default=40,
        ge=1,
        description="Maximum execution steps allowed per task run.",
    )
    max_minutes: int = Field(
        default=15,
        ge=1,
        description="Maximum wall-clock minutes allowed per task run.",
    )
    max_tabs: int = Field(
        default=6,
        ge=1,
        description="Maximum simultaneously open browser tabs per task run.",
    )
    max_downloads_per_run: int = Field(
        default=10,
        ge=1,
        description="Maximum files downloaded during a single task run.",
    )
    safe_mode: bool = Field(
        default=True,
        description="Whether safe mode is enabled (requires confirmation on sensitive actions).",
    )
    safety_mode: Literal["strict", "normal", "yolo"] = Field(
        default="normal",
        description="Safety policy mode: strict | normal | yolo.",
    )
    recipe_match_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Minimum score (0.0-1.0) required to auto-route a task to a recipe.",
    )
    profile: str = Field(
        default="default",
        description="Default browser profile name.",
    )
    browser_channel: str = Field(
        default="auto",
        description="Browser channel preference (auto, chrome, chromium).",
    )
    viewport: str = Field(
        default="1280x800",
        description="Default browser viewport dimensions (WxH).",
    )
    lite_mode: bool = Field(
        default=False,
        description="Block images, fonts, and media to reduce memory usage.",
    )
    downloads_dir: str = Field(
        default="./downloads",
        description="Directory where browser downloads are saved.",
    )
    screenshots_dir: str = Field(
        default="~/.spark/screenshots",
        description="Directory where browser screenshots are saved.",
    )
    auto_report: bool = Field(
        default=False,
        description="Automatically generate a self-contained HTML report after runs complete.",
    )
    index_exclude: list[str] = Field(
        default_factory=list,
        description="Additional glob/filename patterns whose content is excluded from local file indexing.",
    )
    dataset_allow_recipes: list[str] = Field(
        default_factory=lambda: ["page-summarizer", "data-scraper", "google-form"],
        description="Whitelist of non-private recipes permitted for opt-in fine-tuning dataset export.",
    )
    theme: Literal["dark", "light", "mono"] = Field(
        default="dark",
        description="UI color theme (dark, light, mono).",
    )
    animation: bool = Field(
        default=True,
        description="Enable subtle running animation on welcome, dashboard, and status bar (TTY only).",
    )
    logo: Literal["big", "slim", "line"] = Field(
        default="big",
        description="Welcome logo style variant (big, slim, line).",
    )
    fast_model: str = Field(
        default="",
        description="Optional smaller/faster Ollama model for planning, verification, and routing.",
    )
    keep_alive: str = Field(
        default="30m",
        description="Duration Ollama keeps loaded models warm in memory between requests.",
    )
    snapshot_max_tokens: int = Field(
        default=1200,
        ge=200,
        description="Default maximum token budget for page snapshot in step prompts.",
    )
    history_steps: int = Field(
        default=3,
        ge=0,
        description="Number of recent action steps included in step prompts.",
    )
    action_num_predict: int = Field(
        default=200,
        ge=32,
        description="Maximum tokens generated per browser action step.",
    )
    num_ctx: int = Field(
        default=3072,
        ge=1024,
        description="Default Ollama context window size for agent action calls.",
    )
    max_workers: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Maximum concurrent background jobs (hard cap 3).",
    )
    parallel_model_slots: int = Field(
        default=1,
        ge=1,
        le=2,
        description="Concurrent LLM generation slots across jobs (1 shared, 2 only with fast_model).",
    )
    min_free_ram_mb: int = Field(
        default=1200,
        ge=256,
        description="Minimum available RAM in MB required per additional background worker.",
    )
    actions_per_minute: int = Field(
        default=60,
        ge=1,
        description="Global browser action rate limit per minute across background jobs.",
    )
    pdf_fidelity_warn: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        description="Warn if cloned PDF layout fidelity score drops below this threshold.",
    )
    workspace: str = Field(
        default="~/Videos/spark",
        description="Default Spark workspace root folder path.",
    )
    workspace_watch: bool = Field(
        default=False,
        description="Optional background polling watch on Spark workspace (indexes new files only).",
    )
    classroom_dest: str = Field(
        default="",
        description="Optional destination override for Classroom downloads (defaults to <workspace>/notes when initialized).",
    )
    mail_dest: str = Field(
        default="",
        description="Optional destination override for downloaded mail attachments (defaults to <workspace>/mail when initialized).",
    )
    workspace_outputs_dir: str = Field(
        default="",
        description="Optional override for generated outputs (defaults to <workspace>/outputs when initialized).",
    )

    REQUIRED_SUBDIRECTORIES: ClassVar[tuple[str, ...]] = (
        "runs",
        "profiles",
        "memory",
        "plugins",
        "rag",
        "screenshots",
        "snapshots",
        "dataset",
        "trash",
        "recipes",
        "outputs",
        "reports",
        "chats",
        "jobs",
        "index",
        "train",
        "eval",
    )


def parse_viewport(viewport_str: str) -> tuple[int, int]:
    """Parse a 'WIDTHxHEIGHT' viewport string into (width, height) integers."""
    cleaned = viewport_str.strip().lower()
    if "x" not in cleaned:
        raise ValueError(
            f"Invalid viewport '{viewport_str}'. Expected format WIDTHxHEIGHT (e.g. 1280x800)."
        )
    parts = cleaned.split("x", maxsplit=1)
    try:
        width = int(parts[0].strip())
        height = int(parts[1].strip())
    except ValueError as err:
        raise ValueError(
            f"Invalid viewport '{viewport_str}'. Expected integers WIDTHxHEIGHT (e.g. 1280x800)."
        ) from err
    if width < 100 or height < 100:
        raise ValueError(
            f"Invalid viewport '{viewport_str}'. Width and height must be >= 100."
        )
    return width, height


def get_screenshots_dir(config: SparkConfig | None = None) -> Path:
    """Resolve the screenshots output directory, honoring SPARK_HOME for the default path."""
    cfg = config or load_config()
    if cfg.screenshots_dir in ("", "~/.spark/screenshots"):
        return get_spark_home() / "screenshots"
    return Path(cfg.screenshots_dir).expanduser().resolve()


def get_snapshots_dir() -> Path:
    """Return the snapshots output directory under SPARK_HOME."""
    ensure_spark_home()
    return get_spark_home() / "snapshots"


def get_recipes_dir() -> Path:
    """Return the user recipes directory (~/.spark/recipes)."""
    ensure_spark_home()
    return get_spark_home() / "recipes"


def get_outputs_dir() -> Path:
    """Return the saved recipe outputs directory (~/.spark/outputs)."""
    ensure_spark_home()
    return get_spark_home() / "outputs"


def get_spark_home() -> Path:
    """Return the Spark home directory path.

    Honors the SPARK_HOME environment variable if set; otherwise defaults
    to ~/.spark in the current user's home directory.
    """
    env_home = os.environ.get("SPARK_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".spark").expanduser().resolve()


def get_config_path() -> Path:
    """Return the path to config.toml in the Spark home directory."""
    return get_spark_home() / "config.toml"


def ensure_spark_home() -> Path:
    """Ensure ~/.spark and its subfolders (runs, profiles, memory, plugins) exist.

    If config.toml does not exist, initialize it with default values.
    Returns the resolved Path to the Spark home directory.
    """
    spark_home = get_spark_home()
    spark_home.mkdir(parents=True, exist_ok=True)

    for subfolder in SparkConfig.REQUIRED_SUBDIRECTORIES:
        (spark_home / subfolder).mkdir(parents=True, exist_ok=True)

    config_path = get_config_path()
    if not config_path.exists():
        default_config = SparkConfig()
        save_config(default_config)

    return spark_home


def load_config() -> SparkConfig:
    """Load configuration from ~/.spark/config.toml.

    If the configuration file or directory does not exist, they will be
    created with default settings.
    """
    ensure_spark_home()
    config_path = get_config_path()

    try:
        with open(config_path, "rb") as f:
            data = tomllib.load(f)
        return SparkConfig(**data)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load configuration from {config_path}: {exc}"
        ) from exc


def save_config(config: SparkConfig) -> None:
    """Save the given SparkConfig instance to ~/.spark/config.toml."""
    spark_home = get_spark_home()
    spark_home.mkdir(parents=True, exist_ok=True)
    config_path = get_config_path()

    data = config.model_dump()
    toml_bytes = tomli_w.dumps(data)
    config_path.write_text(toml_bytes, encoding="utf-8")


def parse_and_cast_value(key: str, raw_value: str) -> Any:
    """Parse and validate a raw string value for a given configuration key.

    Args:
        key: The configuration attribute name.
        raw_value: The string value passed from the CLI.

    Returns:
        The cast value matching the target field type.

    Raises:
        KeyError: If key is not a recognized configuration attribute.
        ValueError: If raw_value cannot be converted to the required type.
    """
    if key not in SparkConfig.model_fields:
        valid_keys = ", ".join(sorted(SparkConfig.model_fields.keys()))
        raise KeyError(
            f"Unknown configuration key '{key}'. Valid keys are: {valid_keys}"
        )

    field_info = SparkConfig.model_fields[key]
    expected_type = field_info.annotation

    if expected_type is bool:
        normalized = raw_value.strip().lower()
        if normalized in ("true", "1", "yes", "y", "t", "on"):
            return True
        if normalized in ("false", "0", "no", "n", "f", "off"):
            return False
        raise ValueError(
            f"Invalid boolean value '{raw_value}' for key '{key}'. "
            "Use 'true' or 'false'."
        )

    if expected_type is int:
        try:
            val = int(raw_value.strip())
            if val < 1:
                raise ValueError(f"Key '{key}' must be an integer >= 1.")
            return val
        except ValueError as err:
            if "must be an integer" in str(err):
                raise
            raise ValueError(
                f"Invalid integer value '{raw_value}' for key '{key}'."
            ) from err

    if key == "index_exclude":
        import json

        cleaned_str = raw_value.strip()
        if cleaned_str.startswith("["):
            try:
                parsed = json.loads(cleaned_str)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception as err:
                raise ValueError(f"Invalid list for 'index_exclude': {err}") from err
        return [item.strip() for item in cleaned_str.split(",") if item.strip()]

    cleaned = raw_value.strip()
    if key == "browser_channel":
        lowered = cleaned.lower()
        if lowered not in ("auto", "chrome", "chromium"):
            raise ValueError(
                f"Invalid browser_channel '{raw_value}'. Use 'auto', 'chrome', or 'chromium'."
            )
        return lowered

    if key == "theme":
        lowered = cleaned.lower()
        if lowered not in ("dark", "light", "mono"):
            raise ValueError(
                f"Invalid theme '{raw_value}'. Use 'dark', 'light', or 'mono'."
            )
        return lowered

    if key == "logo":
        lowered = cleaned.lower()
        if lowered not in ("big", "slim", "line"):
            raise ValueError(
                f"Invalid logo '{raw_value}'. Use 'big', 'slim', or 'line'."
            )
        return lowered

    if key == "viewport":
        w, h = parse_viewport(cleaned)
        return f"{w}x{h}"

    return cleaned


def set_config_value(key: str, raw_value: str) -> tuple[SparkConfig, Any]:
    """Update a single configuration key with a new value and save to disk.

    Args:
        key: Configuration setting name.
        raw_value: String representation of the new value.

    Returns:
        Tuple of (updated SparkConfig, converted typed value).
    """
    typed_value = parse_and_cast_value(key, raw_value)
    current_config = load_config()
    updated_dict = current_config.model_dump()
    updated_dict[key] = typed_value
    new_config = SparkConfig(**updated_dict)
    save_config(new_config)
    return new_config, typed_value
