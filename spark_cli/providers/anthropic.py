"""Anthropic Claude provider stub for Spark CLI.

Active only when ANTHROPIC_API_KEY is configured.
"""

from __future__ import annotations

import os
from typing import Any, Optional
from spark_cli.providers.base import BaseProvider


class AnthropicProvider(BaseProvider):
    """Provider for Anthropic Claude API."""

    def __init__(self, model: str = "claude-3-5-sonnet", api_key: Optional[str] = None) -> None:
        """Initialize the Anthropic provider."""
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "Anthropic provider requires ANTHROPIC_API_KEY. "
                "Set it in .env or run with local provider 'ollama'."
            )

    @property
    def name(self) -> str:
        """Provider name."""
        return "anthropic"

    @property
    def supports_vision(self) -> bool:
        """Claude 3 and 3.5 support vision inputs."""
        return True

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        """Stub for Anthropic chat completion."""
        return "Anthropic cloud execution not implemented in Stage 2 local mode."

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Stub for Anthropic embeddings."""
        return [[0.0] * 1024 for _ in texts]
