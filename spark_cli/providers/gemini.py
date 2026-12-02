"""Google Gemini provider stub for Spark CLI.

Active only when GEMINI_API_KEY is configured.
"""

from __future__ import annotations

import os
from typing import Any, Optional
from spark_cli.providers.base import BaseProvider


class GeminiProvider(BaseProvider):
    """Provider for Google Gemini API."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None) -> None:
        """Initialize the Gemini provider."""
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "Gemini provider requires GEMINI_API_KEY. "
                "Set it in .env or run with local provider 'ollama'."
            )

    @property
    def name(self) -> str:
        """Provider name."""
        return "gemini"

    @property
    def supports_vision(self) -> bool:
        """Gemini 1.5 and 2.x support vision inputs."""
        return True

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        """Stub for Gemini chat completion."""
        # Cloud provider stub for Stage 2
        return "Gemini cloud execution not implemented in Stage 2 local mode."

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Stub for Gemini embeddings."""
        return [[0.0] * 768 for _ in texts]
