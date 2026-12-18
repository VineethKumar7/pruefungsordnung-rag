# Tests for the LLM client (src/po_rag/llm.py) with a MOCKED OpenAI SDK client: no network,
# no API key. They check what we send (model, messages, temperature) and how replies and SDK
# errors are mapped, plus that config switches provider without code changes.

from __future__ import annotations  # Modern type hints.

from types import SimpleNamespace  # Minimal stand-in for the SDK's response objects.
from unittest.mock import MagicMock  # Records calls to chat.completions.create.

import pytest
from openai import OpenAIError  # Base class of all SDK errors.

from po_rag.config import Settings, load_settings
from po_rag.llm import LOCAL_PLACEHOLDER_KEY, ChatMessage, LLMClient, LLMError


def _mock_sdk(reply: str | None) -> MagicMock:
    """Build a mock OpenAI client whose chat.completions.create returns `reply`."""
    sdk = MagicMock()
    message = SimpleNamespace(content=reply)  # Same attribute path as the real response.
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message)]
    )
    return sdk


MESSAGES = [ChatMessage("system", "Sei kurz."), ChatMessage("user", "Frage?")]


def test_complete_sends_model_messages_and_temperature() -> None:
    """The client passes model, messages in SDK shape and temperature, and strips the reply."""
    sdk = _mock_sdk("  Zwei Mal [1].  ")
    client = LLMClient(base_url="http://x/v1", model="m1", temperature=0.0, client=sdk)
    assert client.complete(MESSAGES) == "Zwei Mal [1]."
    sdk.chat.completions.create.assert_called_once_with(
        model="m1",
        messages=[
            {"role": "system", "content": "Sei kurz."},
            {"role": "user", "content": "Frage?"},
        ],
        temperature=0.0,
    )


def test_temperature_none_is_not_sent() -> None:
    """temperature=None omits the parameter (some reasoning models reject it)."""
    sdk = _mock_sdk("ok")
    LLMClient(base_url="http://x/v1", model="m", temperature=None, client=sdk).complete(MESSAGES)
    assert "temperature" not in sdk.chat.completions.create.call_args.kwargs


@pytest.mark.parametrize("reply", [None, "", "   "])
def test_empty_reply_raises(reply: str | None) -> None:
    """An empty or missing reply is an error, not an empty answer."""
    client = LLMClient(base_url="http://x/v1", model="m", client=_mock_sdk(reply))
    with pytest.raises(LLMError, match="empty"):
        client.complete(MESSAGES)


def test_sdk_error_is_wrapped() -> None:
    """SDK errors become LLMError (the API maps that to 502)."""
    sdk = MagicMock()
    sdk.chat.completions.create.side_effect = OpenAIError("connection refused")
    client = LLMClient(base_url="http://x/v1", model="m", client=sdk)
    with pytest.raises(LLMError, match="OpenAIError"):
        client.complete(MESSAGES)


def test_from_settings_configures_real_sdk_client() -> None:
    """Provider switch is config only: base_url, key, timeout end up in the SDK client."""
    cfg = load_settings(
        {
            "PO_RAG_LLM_BASE_URL": "https://my-res.openai.azure.com/openai/v1/",
            "PO_RAG_LLM_MODEL": "gpt-4o-mini-deploy",
            "PO_RAG_LLM_API_KEY": "sk-test",
            "PO_RAG_LLM_TIMEOUT_S": "12.5",
        }
    )
    client = LLMClient.from_settings(cfg)
    assert client.model_name == "gpt-4o-mini-deploy"
    assert str(client._client.base_url) == "https://my-res.openai.azure.com/openai/v1/"
    assert client._client.api_key == "sk-test"
    assert client._client.timeout == 12.5


def test_local_server_gets_placeholder_key() -> None:
    """Without a key (local Ollama/vLLM) the SDK still starts, with a placeholder key."""
    client = LLMClient.from_settings(Settings())
    assert client._client.api_key == LOCAL_PLACEHOLDER_KEY
    assert "localhost:11434" in str(client._client.base_url)


def test_api_key_not_in_settings_repr() -> None:
    """The key never shows up when Settings is printed or logged."""
    assert "sk-secret" not in repr(Settings(llm_api_key="sk-secret"))


def test_llm_settings_validation() -> None:
    """Bad numbers fail at startup; empty temperature means "omit"."""
    assert load_settings({"PO_RAG_LLM_TEMPERATURE": ""}).llm_temperature is None
    with pytest.raises(ValueError):
        load_settings({"PO_RAG_TOP_K": "0"})
    with pytest.raises(ValueError):
        load_settings({"PO_RAG_LLM_TIMEOUT_S": "-1"})
