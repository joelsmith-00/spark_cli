"""OpenAI provider stub for Spark CLI.

Active only when OPENAI_API_KEY is configured.
"""

from __future__ import annotations

import os
from typing import Any, Optional
from spark_cli.providers.base import BaseProvider


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI API."""

    def __init__(self, model: str = "gpt-4o", api_key: Optional[str] = None) -> None:
        """Initialize the OpenAI provider."""
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "OpenAI provider requires OPENAI_API_KEY. "
                "Set it in .env or run with local provider 'ollama'."
            )

    @property
    def name(self) -> str:
        """Provider name."""
        return "openai"

    @property
    def supports_vision(self) -> bool:
        """GPT-4o and GPT-4-turbo support vision inputs."""
        return True

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        """Stub for OpenAI chat completion."""
        return "OpenAI cloud execution not implemented in Stage 2 local mode."

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Stub for OpenAI embeddings."""
        return [[0.0] * 1536 for _ in texts]
