"""Provider factory for Spark CLI.

Selects and instantiates the configured LLM provider, providing automatic
fallback to local Ollama when cloud API keys are missing.
"""

from __future__ import annotations

import os
import warnings
from typing import Optional
from rich.console import Console

from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.anthropic import AnthropicProvider
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.gemini import GeminiProvider
from spark_cli.providers.ollama import OllamaProvider
from spark_cli.providers.openai import OpenAIProvider

console = Console(stderr=True)


def get_provider(
    config: Optional[SparkConfig] = None,
    warn_on_fallback: bool = True,
) -> BaseProvider:
    """Instantiate the active LLM provider based on configuration.

    If a cloud provider is selected but its corresponding API key is not set,
    it emits a warning and gracefully falls back to the local Ollama provider.

    Args:
        config: Optional configuration instance. If omitted, loaded from ~/.spark/config.toml.
        warn_on_fallback: Whether to print a warning when falling back to Ollama.

    Returns:
        An instance of BaseProvider.
    """
    cfg = config or load_config()
    target_provider = (cfg.provider or "ollama").lower().strip()

    if target_provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if key:
            return GeminiProvider(model=cfg.model, api_key=key)
        if warn_on_fallback:
            console.print(
                "[yellow]⚡ Warning: GEMINI_API_KEY is missing. Falling back to local Ollama.[/yellow]"
            )
        return OllamaProvider(
            model="qwen2.5:7b-instruct",
            embed_model=cfg.embed_model,
            host=cfg.ollama_host,
        )

    if target_provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if key:
            return AnthropicProvider(model=cfg.model, api_key=key)
        if warn_on_fallback:
            console.print(
                "[yellow]⚡ Warning: ANTHROPIC_API_KEY is missing. Falling back to local Ollama.[/yellow]"
            )
        return OllamaProvider(
            model="qwen2.5:7b-instruct",
            embed_model=cfg.embed_model,
            host=cfg.ollama_host,
        )

    if target_provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if key:
            return OpenAIProvider(model=cfg.model, api_key=key)
        if warn_on_fallback:
            console.print(
                "[yellow]⚡ Warning: OPENAI_API_KEY is missing. Falling back to local Ollama.[/yellow]"
            )
        return OllamaProvider(
            model="qwen2.5:7b-instruct",
            embed_model=cfg.embed_model,
            host=cfg.ollama_host,
        )

    # Default to Ollama local provider
    return OllamaProvider(
        model=cfg.model,
        embed_model=cfg.embed_model,
        host=cfg.ollama_host,
    )


def get_fast_provider(
    config: Optional[SparkConfig] = None,
    fallback: Optional[BaseProvider] = None,
) -> Optional[BaseProvider]:
    """Return a fast provider for planning/verification/routing when ``fast_model`` is configured."""
    cfg = config or load_config()
    fast_name = str(getattr(cfg, "fast_model", "") or "").strip()
    if not fast_name:
        return fallback
    if fallback is not None and getattr(fallback, "name", "") != "ollama":
        return fallback
    fast_cfg = cfg.model_copy(update={"model": fast_name})
    return get_provider(fast_cfg, warn_on_fallback=False)
