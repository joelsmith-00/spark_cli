"""Unit tests for local and cloud LLM providers, JSON retry logic, and fallback."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
import httpx
import pytest

from spark_cli.config import SparkConfig
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.providers.gemini import GeminiProvider
from spark_cli.providers.ollama import (
    OllamaConnectionError,
    OllamaError,
    OllamaProvider,
)


def test_ollama_chat_success() -> None:
    """Verify OllamaProvider.chat calls API and returns message content."""
    provider = OllamaProvider(model="qwen2.5:7b-instruct")

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "message": {"role": "assistant", "content": "Hello, I am Spark!"}
    }
    mock_resp.raise_for_status.return_value = None

    with patch.object(httpx.Client, "post", return_value=mock_resp) as mock_post:
        output = provider.chat([{"role": "user", "content": "Hello"}])
        assert output == "Hello, I am Spark!"
        assert mock_post.called
        call_kwargs = mock_post.call_args[1]
        assert call_kwargs["json"]["model"] == "qwen2.5:7b-instruct"


def test_ollama_json_schema_valid_first_try() -> None:
    """Verify valid JSON output is returned directly when JSON schema is specified."""
    provider = OllamaProvider()
    valid_json = json.dumps({"action": "navigate", "url": "https://example.com"})

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "message": {"role": "assistant", "content": valid_json}
    }
    mock_resp.raise_for_status.return_value = None

    schema = {"type": "object", "properties": {"action": {"type": "string"}}}
    with patch.object(httpx.Client, "post", return_value=mock_resp):
        output = provider.chat(
            [{"role": "user", "content": "Give me an action"}],
            json_schema=schema,
        )
        assert json.loads(output) == {"action": "navigate", "url": "https://example.com"}


def test_ollama_json_retry_on_invalid_output() -> None:
    """Verify automatic retry with correction prompt when model output is invalid JSON."""
    provider = OllamaProvider()

    # First attempt: invalid JSON string. Second attempt: valid JSON string.
    resp_invalid = MagicMock(spec=httpx.Response)
    resp_invalid.status_code = 200
    resp_invalid.json.return_value = {
        "message": {"role": "assistant", "content": "Sure, here is your action: {bad json..."}
    }
    resp_invalid.raise_for_status.return_value = None

    valid_json = json.dumps({"action": "click", "selector": "#submit"})
    resp_valid = MagicMock(spec=httpx.Response)
    resp_valid.status_code = 200
    resp_valid.json.return_value = {
        "message": {"role": "assistant", "content": valid_json}
    }
    resp_valid.raise_for_status.return_value = None

    mock_post = MagicMock(side_effect=[resp_invalid, resp_valid])

    schema = {"type": "object", "properties": {"action": {"type": "string"}}}
    with patch.object(httpx.Client, "post", mock_post):
        output = provider.chat(
            [{"role": "user", "content": "Click the submit button"}],
            json_schema=schema,
        )
        assert json.loads(output) == {"action": "click", "selector": "#submit"}
        assert mock_post.call_count == 2

        # Verify retry message was sent
        second_call_payload = mock_post.call_args_list[1][1]["json"]
        messages = second_call_payload["messages"]
        assert any("invalid JSON" in m.get("content", "") for m in messages)


def test_ollama_json_retry_exhaustion_raises() -> None:
    """Verify ValueError is raised if model fails to produce valid JSON after 3 attempts."""
    provider = OllamaProvider()

    bad_resp = MagicMock(spec=httpx.Response)
    bad_resp.status_code = 200
    bad_resp.json.return_value = {
        "message": {"role": "assistant", "content": "Not JSON at all"}
    }
    bad_resp.raise_for_status.return_value = None

    schema = {"type": "object"}
    with patch.object(httpx.Client, "post", return_value=bad_resp):
        with pytest.raises(ValueError, match="Failed to produce valid JSON after 3 attempts"):
            provider.chat(
                [{"role": "user", "content": "test"}],
                json_schema=schema,
                max_retries=3,
            )


def test_ollama_connection_error_handling() -> None:
    """Verify friendly error message when Ollama server is unreachable."""
    provider = OllamaProvider(host="http://localhost:11434")

    with patch.object(httpx.Client, "post", side_effect=httpx.ConnectError("Connection refused")):
        with pytest.raises(OllamaConnectionError, match="Ollama is not running. Run: ollama serve"):
            provider.chat([{"role": "user", "content": "ping"}])


def test_ollama_embed_batch() -> None:
    """Verify OllamaProvider.embed extracts vectors from /api/embed."""
    provider = OllamaProvider(embed_model="nomic-embed-text")

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    }

    with patch.object(httpx.Client, "post", return_value=mock_resp):
        vectors = provider.embed(["hello", "world"])
        assert len(vectors) == 2
        assert vectors[0] == [0.1, 0.2, 0.3]


# ============================================================================
# Cloud to Local Fallback Tests
# ============================================================================


def test_factory_cloud_fallback_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify factory falls back to Ollama with a warning when cloud key is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Gemini fallback
    cfg_gemini = SparkConfig(provider="gemini", model="gemini-2.5-flash")
    prov1 = get_provider(cfg_gemini, warn_on_fallback=False)
    assert isinstance(prov1, OllamaProvider)
    assert prov1.name == "ollama"

    # Anthropic fallback
    cfg_anthropic = SparkConfig(provider="anthropic", model="claude-3-5-sonnet")
    prov2 = get_provider(cfg_anthropic, warn_on_fallback=False)
    assert isinstance(prov2, OllamaProvider)

    # OpenAI fallback
    cfg_openai = SparkConfig(provider="openai", model="gpt-4o")
    prov3 = get_provider(cfg_openai, warn_on_fallback=False)
    assert isinstance(prov3, OllamaProvider)


def test_factory_cloud_provider_when_key_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cloud provider is returned when its API key is set."""
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_key_123")

    cfg = SparkConfig(provider="gemini", model="gemini-2.5-flash")
    prov = get_provider(cfg)
    assert isinstance(prov, GeminiProvider)
    assert prov.name == "gemini"
    assert prov.api_key == "test_gemini_key_123"
