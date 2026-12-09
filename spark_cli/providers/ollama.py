"""Ollama local LLM provider implementation for Spark CLI.

Communicates with the Ollama HTTP API using httpx, supporting structured JSON schema
enforcement, automatic retry on invalid JSON, streaming, and embeddings.
"""

from __future__ import annotations

import json
from typing import Any, Generator, Optional
import httpx

from spark_cli.providers.base import BaseProvider


class OllamaError(RuntimeError):
    """Base exception for Ollama provider errors."""
    pass


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama server is unreachable."""
    pass


class OllamaProvider(BaseProvider):
    """Provider for local LLM inference via Ollama."""

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        embed_model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        timeout: float = 90.0,
    ) -> None:
        """Initialize the Ollama provider.

        Args:
            model: Name of the chat model (e.g., qwen2.5:7b-instruct).
            embed_model: Name of the embedding model (e.g., nomic-embed-text).
            host: HTTP URL for the Ollama server.
            timeout: Request timeout in seconds.
        """
        self.model = model
        self.embed_model = embed_model
        self.host = host.rstrip("/")
        self.timeout = timeout

    @property
    def name(self) -> str:
        """Provider name."""
        return "ollama"

    @property
    def supports_vision(self) -> bool:
        """Check if active model supports vision inputs."""
        vision_keywords = ("vl", "vision", "llava", "bakllava", "moondream")
        return any(k in self.model.lower() for k in vision_keywords)

    def _get_client(self) -> httpx.Client:
        """Create an HTTP client configured with timeout."""
        return httpx.Client(base_url=self.host, timeout=self.timeout)

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
        max_retries: int = 3,
        temperature: float = 0.1,
        num_ctx: int = 3072,
        keep_alive: str = "30m",
        max_tokens: Optional[int] = None,
    ) -> str:
        """Execute chat completion with optional JSON schema enforcement and retry logic.

        Args:
            messages: List of conversation messages.
            json_schema: Optional JSON schema dictionary to constrain model output.
            max_retries: Maximum attempts to retry when output fails JSON parsing (max 3).
            temperature: Sampling temperature (default 0.1).
            num_ctx: Context window size for Ollama (default 4096).
            keep_alive: Duration Ollama keeps model loaded in memory (default '10m').

        Returns:
            The raw text or JSON string content.

        Raises:
            OllamaConnectionError: If the Ollama server is unreachable.
            OllamaError: If Ollama returns an HTTP error.
            ValueError: If valid JSON cannot be produced within max_retries.
        """
        conversation = list(messages)
        last_response = ""

        # Format option for Ollama: passes either schema dict or "json" flag
        format_param: Optional[Any] = json_schema if json_schema is not None else None

        for attempt in range(1, max_retries + 1):
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": conversation,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {
                    "num_ctx": num_ctx,
                    "temperature": temperature,
                    **({"num_predict": max_tokens} if max_tokens is not None else {}),
                },
            }
            if format_param is not None:
                payload["format"] = format_param

            try:
                with self._get_client() as client:
                    resp = client.post("/api/chat", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    last_response = data.get("message", {}).get("content", "").strip()

            except (httpx.ConnectError, httpx.ConnectTimeout) as err:
                raise OllamaConnectionError(
                    "Ollama is not running. Run: ollama serve"
                ) from err
            except httpx.HTTPStatusError as err:
                if err.response.status_code == 404:
                    raise OllamaError(
                        f"Model '{self.model}' not found on Ollama server. "
                        f"Run: ollama pull {self.model}"
                    ) from err
                raise OllamaError(
                    f"Ollama HTTP error {err.response.status_code}: {err.response.text}"
                ) from err
            except Exception as err:
                raise OllamaError(f"Unexpected error communicating with Ollama: {err}") from err

            # If no JSON schema is required, return immediately
            if json_schema is None:
                return last_response

            # Validate that the response is valid JSON
            try:
                json.loads(last_response)
                return last_response
            except json.JSONDecodeError as json_err:
                if attempt == max_retries:
                    raise ValueError(
                        f"Failed to produce valid JSON after {max_retries} attempts. "
                        f"Last output: {last_response!r}. Error: {json_err}"
                    ) from json_err

                # Retry: append assistant response and correction prompt
                conversation.append({"role": "assistant", "content": last_response})
                conversation.append({
                    "role": "user",
                    "content": "Your last output was invalid JSON, fix it. Output valid JSON only, with no commentary.",
                })

        return last_response

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        num_ctx: int = 3072,
        keep_alive: str = "30m",
    ) -> str:
        """Execute structured JSON chat completion using Ollama's ``format`` parameter."""
        return self.chat(
            messages=messages,
            json_schema=schema,
            max_retries=3,
            temperature=temperature,
            num_ctx=num_ctx,
            keep_alive=keep_alive,
            max_tokens=max_tokens,
        )

    def warmup(self, keep_alive: str = "30m", timeout: float = 5.0) -> bool:
        """Send a minimal request to keep the model hot in memory; returns True on success."""
        try:
            with httpx.Client(base_url=self.host, timeout=timeout) as client:
                resp = client.post(
                    "/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                        "keep_alive": keep_alive,
                        "options": {"num_predict": 1, "num_ctx": 512},
                    },
                )
                return resp.status_code == 200
        except Exception:
            return False

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
    ) -> Generator[str, None, None]:
        """Stream chat tokens from Ollama.

        Args:
            messages: List of conversation messages.

        Yields:
            Token text chunks as received from Ollama.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }

        try:
            with httpx.stream(
                "POST",
                f"{self.host}/api/chat",
                json=payload,
                timeout=self.timeout,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
        except (httpx.ConnectError, httpx.ConnectTimeout) as err:
            raise OllamaConnectionError("Ollama is not running. Run: ollama serve") from err
        except Exception as err:
            raise OllamaError(f"Error streaming from Ollama: {err}") from err

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings using Ollama embedding model.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors.

        Raises:
            OllamaConnectionError: If Ollama is unreachable.
            OllamaError: If embedding generation fails.
        """
        if not texts:
            return []

        # Try /api/embed (Ollama batch endpoint) first
        try:
            with self._get_client() as client:
                resp = client.post(
                    "/api/embed",
                    json={"model": self.embed_model, "input": texts},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    embeddings = data.get("embeddings")
                    if embeddings is not None:
                        return embeddings

                # Fallback to single-item /api/embeddings endpoint
                results: list[list[float]] = []
                for text in texts:
                    single_resp = client.post(
                        "/api/embeddings",
                        json={"model": self.embed_model, "prompt": text},
                    )
                    single_resp.raise_for_status()
                    results.append(single_resp.json()["embedding"])
                return results

        except (httpx.ConnectError, httpx.ConnectTimeout) as err:
            raise OllamaConnectionError("Ollama is not running. Run: ollama serve") from err
        except httpx.HTTPStatusError as err:
            if err.response.status_code == 404:
                raise OllamaError(
                    f"Embedding model '{self.embed_model}' not found on Ollama server. "
                    f"Run: ollama pull {self.embed_model}"
                ) from err
            raise OllamaError(f"Ollama embedding error: {err.response.text}") from err
        except Exception as err:
            raise OllamaError(f"Failed to generate embeddings: {err}") from err
