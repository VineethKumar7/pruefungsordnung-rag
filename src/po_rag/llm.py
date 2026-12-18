# The ONE place where the project talks to a large language model. Sits between the answer
# service (po_rag.answer) and any OpenAI-compatible HTTP API: OpenAI, Azure OpenAI (v1
# endpoint) or a local server such as Ollama, vLLM or llama.cpp. Switching provider is a
# config change (base_url, model, api_key), never a code change. Everything above this file
# only sees the small ChatModel protocol, so tests use a fake and never hit the network.

from __future__ import annotations  # Modern type hints.

from dataclasses import dataclass  # Message record.
from typing import Any, Literal, Protocol  # Interface for the answer service.

from openai import OpenAI, OpenAIError  # Official SDK; speaks the same API to all providers.

from po_rag.config import Settings  # base_url / model / key / timeout / temperature.

# Local servers ignore the key, but the SDK refuses to start without one (it would fall back
# to OPENAI_API_KEY and raise if that is unset). A visible placeholder avoids that.
LOCAL_PLACEHOLDER_KEY = "not-needed"


class LLMError(RuntimeError):
    """Raised when the LLM call fails (network, auth, timeout, empty reply).

    Why a project-level error: the API layer maps it to HTTP 502 without knowing which SDK or
    provider is behind it, and the SDK's own exception types stay inside this module.
    """


@dataclass(frozen=True)
class ChatMessage:
    """One chat message: role ("system" or "user") and its text."""

    role: Literal["system", "user"]
    content: str


class ChatModel(Protocol):
    """What the answer service needs from an LLM: messages in, reply text out.

    Implemented by LLMClient (real calls) and by fakes in tests. model_name is reported in
    the /ask response so a reader knows which model wrote the answer.
    """

    model_name: str

    def complete(self, messages: list[ChatMessage]) -> str:
        """Return the assistant reply for the messages. Raises LLMError on failure."""
        ...


class LLMClient:
    """Thin wrapper around the OpenAI SDK's chat completions endpoint.

    Why a wrapper and not the SDK everywhere: one place for timeouts, retries, temperature and
    error mapping; the rest of the code depends on ChatModel, not on `openai`.
    Inputs: base_url, model, api_key (empty -> placeholder for local servers), timeout_s,
    temperature (None -> parameter not sent; some reasoning models reject it), max_retries
    (SDK retries on 429/5xx/connection errors with backoff), and an optional pre-built `client`
    (tests inject a mock here). What can go wrong: wrong base_url or key -> LLMError on the
    first call, not at construction (the SDK does not connect until a request is made).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 60.0,
        temperature: float | None = 0.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        self.model_name = model  # For ChatModel and for the API response.
        self.temperature = temperature  # Kept so complete() can decide whether to send it.
        # Build the SDK client unless a test passed one. `Any` because a mock is not an OpenAI.
        self._client: Any = client or OpenAI(
            base_url=base_url,  # The only thing that differs between providers.
            api_key=api_key or LOCAL_PLACEHOLDER_KEY,  # Empty key -> local-server placeholder.
            timeout=timeout_s,  # Per-request timeout in seconds.
            max_retries=max_retries,  # Built-in exponential backoff on transient errors.
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> LLMClient:
        """Build the client from Settings (PO_RAG_LLM_* env vars). Output: an LLMClient."""
        return cls(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            timeout_s=settings.llm_timeout_s,
            temperature=settings.llm_temperature,
        )

    def complete(self, messages: list[ChatMessage]) -> str:
        """Send the messages to /chat/completions and return the reply text.

        Input: ordered messages (system first). Output: the stripped reply text.
        What can go wrong: any SDK error (auth, timeout, 4xx/5xx after retries) or an empty
        reply is re-raised as LLMError with a short message that contains no API key.
        """
        kwargs: dict[str, Any] = {
            "model": self.model_name,  # Model name, or the deployment name on Azure.
            "messages": [{"role": m.role, "content": m.content} for m in messages],  # SDK shape.
        }
        if self.temperature is not None:  # Only send it when configured (see class docstring).
            kwargs["temperature"] = self.temperature
        try:
            response = self._client.chat.completions.create(**kwargs)  # The actual HTTP call.
        except OpenAIError as exc:  # Base class of every SDK error (connection, status, ...).
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
        choices = response.choices  # One choice, since we never ask for n > 1.
        content = choices[0].message.content if choices else None  # None on refusals/tools.
        if not content or not content.strip():  # An empty answer is useless to the user.
            raise LLMError("LLM returned an empty reply")
        return str(content).strip()
