"""Base models and abstract Recipe interface for Spark CLI (Stage 7A)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field
from rich.console import Console

from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig
from spark_cli.providers.base import BaseProvider


class RecipeInput(BaseModel):
    """Typed parameter definition for a Spark recipe."""

    name: str
    type: Literal["str", "int", "bool", "path"] = "str"
    description: str = ""
    default: Optional[Any] = None
    required: bool = True

    def coerce(self, raw_value: Any) -> Any:
        """Convert a CLI string or JSON value into the declared input type."""
        if raw_value is None:
            return self.default
        if self.type == "bool":
            if isinstance(raw_value, bool):
                return raw_value
            low = str(raw_value).strip().lower()
            if low in ("true", "1", "yes", "y", "on"):
                return True
            if low in ("false", "0", "no", "n", "off"):
                return False
            raise ValueError(f"Invalid boolean for '{self.name}': {raw_value!r}")
        if self.type == "int":
            return int(raw_value)
        return str(raw_value).strip()


class RecipeResult(BaseModel):
    """Structured result returned by executing a Spark recipe."""

    success: bool
    recipe_name: str
    message: str
    outputs: dict[str, Any] = Field(default_factory=dict)
    files: list[str] = Field(default_factory=list)
    steps_run: int = 0
    run_id: str = ""
    run_dir: Optional[str] = None
    duration_s: float = 0.0


class Recipe(ABC):
    """Abstract base class for built-in and YAML-defined Spark recipes."""

    name: str
    description: str
    keywords: list[str]
    inputs: list[RecipeInput]
    source: Literal["builtin", "user"] = "builtin"

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        """Return ordered step names for progress tracking and dashboard PLAN panel."""
        return [self.description or self.name]

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate, coerce, and apply defaults to recipe inputs."""
        resolved: dict[str, Any] = {}
        for inp in self.inputs:
            if inp.name in raw_inputs and raw_inputs[inp.name] is not None and str(raw_inputs[inp.name]).strip() != "":
                resolved[inp.name] = inp.coerce(raw_inputs[inp.name])
            elif inp.default is not None:
                resolved[inp.name] = inp.default
            elif not inp.required:
                resolved[inp.name] = None
            else:
                raise ValueError(f"Missing required recipe input: '{inp.name}'")
        return resolved

    @abstractmethod
    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """Use the LLM (strict JSON) to produce structured content/spec before/during execution."""
        ...

    @abstractmethod
    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        """Deterministically execute recipe browser steps with safety checks and fallback."""
        ...

    async def verify(
        self,
        result: RecipeResult,
        session: BrowserSession,
    ) -> bool:
        """Post-execution verification hook ensuring reported output artifacts exist."""
        if not result.success:
            return False
        from pathlib import Path

        for fpath in result.files:
            if not fpath:
                continue
            p = Path(fpath)
            if not p.is_file() or p.stat().st_size == 0:
                return False
        return True
