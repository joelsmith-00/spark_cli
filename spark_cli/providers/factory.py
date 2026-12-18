"""Provider factory for Spark CLI.

Selects and instantiates the configured LLM provider, providing automatic
fallback to local Ollama when cloud API keys are missing.
"""

from __future__ import annotations

import os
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


_FAST_MODEL_RAM_NOTED = False


def get_fast_provider(
    config: Optional[SparkConfig] = None,
    fallback: Optional[BaseProvider] = None,
    *,
    check_low_ram: bool = False,
) -> Optional[BaseProvider]:
    """Return a fast provider for planning/verification/routing when ``fast_model`` is configured."""
    global _FAST_MODEL_RAM_NOTED
    cfg = config or load_config()
    fast_name = str(getattr(cfg, "fast_model", "") or "").strip()
    if not fast_name:
        return fallback
    if fallback is not None and getattr(fallback, "name", "") != "ollama":
        return fallback
    if check_low_ram:
        try:
            import httpx
            import psutil

            vm = psutil.virtual_memory()
            total_gb = vm.total / (1024.0**3)
            avail_mb = vm.available / (1024.0**2)
            # Only disable fast_model on <8 GB machines when memory is tight or max-loaded limit would evict main
            max_loaded = str(os.environ.get("OLLAMA_MAX_LOADED_MODELS") or "").strip()
            both_loaded = False
            try:
                r = httpx.get(f"{cfg.ollama_host.rstrip('/')}/api/ps", timeout=1.0)
                if r.status_code == 200:
                    names = [str(m.get("name") or "") for m in (r.json().get("models") or [])]
                    main_ok = any(n.startswith(cfg.model) for n in names)
                    fast_ok = any(n.startswith(fast_name) for n in names)
                    both_loaded = main_ok and fast_ok
            except Exception:
                pass
            if total_gb < 8.0 and (max_loaded == "1" or (not both_loaded and avail_mb < 1600.0)):
                if not _FAST_MODEL_RAM_NOTED:
                    _FAST_MODEL_RAM_NOTED = True
                    console.print(
                        "[yellow]ℹ Note: Low RAM (<8 GB): keeping main model resident and skipping fast_model to avoid eviction.[/yellow]"
                    )
                return fallback
        except Exception:
            pass
    fast_cfg = cfg.model_copy(update={"model": fast_name})
    return get_provider(fast_cfg, warn_on_fallback=False)
