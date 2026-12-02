"""Base abstraction for LLM providers in Spark CLI.

Defines the interface for chat completion, structured JSON enforcement,
embeddings, and vision support.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseProvider(ABC):
    """Abstract interface that all Spark model providers must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier name (e.g. 'ollama', 'gemini')."""
        ...

    @property
    @abstractmethod
    def supports_vision(self) -> bool:
        """Indicates whether this provider and model support image inputs."""
        ...

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        """Execute a chat completion.

        Args:
            messages: List of message dictionaries with 'role' and 'content'.
            json_schema: Optional JSON schema dictionary to constrain model output.

        Returns:
            The raw string content returned by the LLM (guaranteed valid JSON if schema provided).
        """
        ...

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        """Execute a chat completion constrained to a JSON schema.

        Args:
            messages: List of message dictionaries with 'role' and 'content'.
            schema: JSON schema dictionary passed to structured output enforcement.
            temperature: Sampling temperature (default 0.1 for deterministic actions).

        Returns:
            Raw JSON string conforming to ``schema``.
        """
        return self.chat(messages, json_schema=schema)

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for a batch of text strings.

        Args:
            texts: List of text strings to embed.

        Returns:
            A list of float vector embeddings, one per input text.
        """
        ...
