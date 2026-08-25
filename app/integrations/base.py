"""Provider-agnostic inference contract.

This module is the seam that keeps the rest of the application ignorant of any
particular inference dialect. Services talk to :class:`InferenceProvider`; only
``app.integrations.llama_cpp`` knows what an OpenAI chat payload looks like, so
an Ollama- or vLLM-native provider can be added later without touching the UI
or the service layer.

Nothing here may import Qt: the whole package must stay usable from a plain
asyncio worker (and from unit tests) with no GUI attached.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Final

from app.constants import ApiType
from app.models.model_config import (
    ConnectionTestReport,
    ModelCapabilities,
    ModelServerConfig,
)

__all__ = [
    "InferenceError",
    "InferenceResponse",
    "InferenceProvider",
    "create_provider",
]


#: API dialects this build actually has a provider for. Kept explicit rather
#: than derived from ``ApiType`` so the "unsupported" message below cannot
#: start claiming support for a dialect that was added to the enum but has no
#: implementation behind it.
_SUPPORTED_API_TYPES: Final[tuple[ApiType, ...]] = (ApiType.OPENAI_COMPATIBLE,)


class InferenceError(Exception):
    """A request to an inference server failed in a way the user must see.

    The message is written for a human staring at a dialog, never for a
    developer reading a stack trace: it names the address, the status code and
    what to try next. ``detail`` carries the server's own (truncated) error
    body so the AI panel can show it verbatim without re-deriving it.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail
        #: True when simply trying again has a realistic chance of working
        #: (transient socket failure, 429, 502/503). Never set for a 400.
        self.retryable = retryable

    def __str__(self) -> str:
        if self.detail:
            return f"{self.message}\nServer said: {self.detail}"
        return self.message


@dataclass(slots=True)
class InferenceResponse:
    """One completed (non-streamed) model response.

    ``raw`` keeps the decoded JSON body so callers can inspect vendor-specific
    extras (timings, slot ids, logprobs) without this dataclass having to grow
    a field for every server flavour.
    """

    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    duration_seconds: float = 0.0
    finish_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int | None:
        """Combined token count, or ``None`` when the server reported none."""
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def truncated(self) -> bool:
        """True when generation stopped because ``max_tokens`` was reached.

        A truncated answer is the single most common cause of unparsable JSON,
        so callers surface this rather than blaming the model's formatting.
        """
        return self.finish_reason == "length"

    def summary(self) -> str:
        """One-line description for the history table (never includes text)."""
        tokens = self.total_tokens
        token_text = f"{tokens} tokens" if tokens is not None else "token count unknown"
        return f"{self.model} · {self.duration_seconds:.1f}s · {token_text}"


class InferenceProvider(ABC):
    """Everything the application is allowed to ask an inference server to do.

    Implementations own their transport and must be closed with :meth:`aclose`.
    All methods are coroutines: the service layer runs them on a worker thread's
    event loop so the GUI thread never blocks on a socket.
    """

    def __init__(self, config: ModelServerConfig) -> None:
        self._config = config

    @property
    def config(self) -> ModelServerConfig:
        return self._config

    @property
    def name(self) -> str:
        return self._config.name

    @abstractmethod
    async def test_connection(self) -> ConnectionTestReport:
        """Probe the server and describe every step, pass or fail.

        Must never raise: a failure is reported as a failing step so the dialog
        can show the whole ladder at once.
        """

    @abstractmethod
    async def get_capabilities(self, *, force: bool = False) -> ModelCapabilities:
        """Return cached capabilities, re-probing when ``force`` is set."""

    @abstractmethod
    async def analyze_text(
        self,
        system: str,
        user: str,
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> InferenceResponse:
        """Run a text-only completion.

        Raises:
            InferenceError: on any transport or server-side failure.
        """

    @abstractmethod
    async def analyze_image(
        self,
        system: str,
        user: str,
        image_data_uri: str,
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> InferenceResponse:
        """Run a completion with one image attached.

        Raises:
            InferenceError: on failure, including a refusal to send pixels to a
                server whose capabilities say vision is unavailable.
        """

    @abstractmethod
    async def aclose(self) -> None:
        """Release the transport. Safe to call more than once."""

    async def __aenter__(self) -> "InferenceProvider":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()


def create_provider(config: ModelServerConfig) -> InferenceProvider:
    """Build the provider that speaks ``config.api_type``.

    Imported lazily so that ``app.integrations.base`` stays importable even if a
    concrete provider's optional dependency is missing.

    Raises:
        InferenceError: for an api_type this build cannot speak.
    """
    if config.api_type is ApiType.OPENAI_COMPATIBLE:
        from app.integrations.llama_cpp.client import LlamaCppOpenAIProvider

        return LlamaCppOpenAIProvider(config)

    supported = ", ".join(sorted(t.value for t in _SUPPORTED_API_TYPES))
    raise InferenceError(
        f"No inference provider is registered for API type "
        f"'{getattr(config.api_type, 'value', config.api_type)}'. "
        f"This build supports: {supported}."
    )
