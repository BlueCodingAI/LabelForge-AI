"""httpx-based provider for llama.cpp and every other OpenAI-compatible server.

Design notes that matter when reading this file:

* The transport is created lazily and re-created whenever the running event loop
  changes, because the Qt service layer may drive each request from a
  short-lived loop on a worker thread; an ``httpx.AsyncClient`` holds connections
  bound to the loop that created them.
* JSON-constrained generation is negotiated at runtime. A server that answers
  400 to ``response_format: json_schema`` gets the same request again with
  ``json_object``, then with nothing at all. Failing that ladder silently would
  cost the user a whole batch run.
* Nothing here logs a payload. Only its size, the endpoint and the shape.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Final

import httpx

from app.constants import CapabilityState
from app.integrations.base import InferenceError, InferenceProvider, InferenceResponse
from app.integrations.llama_cpp.capability_detector import (
    STEP_MODEL,
    STEP_OPENAI,
    STEP_REACHABLE,
    STEP_TEXT,
    STEP_VISION,
    ModelCapabilityDetector,
    describe_transport_error,
    error_body_text,
)
from app.integrations.llama_cpp.request_builder import (
    JsonMode,
    build_chat_payload,
    downgrade_json_mode,
    estimate_payload_bytes,
    human_bytes,
    summarize_payload,
)
from app.models.model_config import (
    ConnectionTestReport,
    ConnectionTestStep,
    ModelCapabilities,
    ModelServerConfig,
)
from app.utils.logging import get_logger

__all__ = ["LlamaCppOpenAIProvider"]

_log = get_logger(__name__)

#: Statuses worth one automatic retry: the server is up but momentarily unable
#: to serve (model still loading, slot queue full, proxy hiccup).
_RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 502, 503, 504})

#: Seconds to wait before that single retry when the server gives no hint.
_RETRY_BACKOFF_SECONDS: Final[float] = 1.5

#: Never honour an absurd ``Retry-After``; the user is watching a progress bar.
_MAX_RETRY_AFTER_SECONDS: Final[float] = 10.0

#: Server complaints that are *not* about ``response_format`` and therefore must
#: not trigger a walk down the JSON ladder.
_CONTEXT_ERROR_MARKERS: Final[tuple[str, ...]] = (
    "context",
    "n_ctx",
    "too long",
    "exceed",
    "kv cache",
    "out of memory",
)


class LlamaCppOpenAIProvider(InferenceProvider):
    """Talks ``/v1/chat/completions`` to llama.cpp, vLLM, Ollama or a proxy."""

    def __init__(
        self,
        config: ModelServerConfig,
        *,
        detector: ModelCapabilityDetector | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config)
        self._detector = detector or ModelCapabilityDetector()
        self._client = client
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._owns_client = client is None
        self._closed = False

    # -- transport ----------------------------------------------------------

    def _http(self) -> httpx.AsyncClient:
        """The shared client, rebuilt if closed or bound to a stale loop."""
        if self._closed:
            raise InferenceError(
                f"The connection to '{self._config.name}' has already been closed."
            )
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:  # constructed outside a loop; bind on first use
            loop = None
        stale = (
            self._client is None
            or self._client.is_closed
            or (self._owns_client and loop is not None and self._client_loop is not loop)
        )
        if stale:
            if self._client is not None and self._owns_client:
                # The old loop is gone; its transport cannot be awaited shut.
                # Dropping the reference is the only safe move here.
                _log.debug("Rebuilding HTTP client for %s (event loop changed)", self.name)
            self._client = self._build_client()
            self._client_loop = loop
            self._owns_client = True
        return self._client

    def _build_client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(
            self._config.timeout_seconds,
            connect=min(10.0, self._config.timeout_seconds),
        )
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(self._config.auth_headers())
        return httpx.AsyncClient(
            timeout=timeout,
            verify=self._config.verify_tls,
            headers=headers,
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        """Close the transport. Safe to call twice and from any loop."""
        self._closed = True
        client, self._client = self._client, None
        if client is None or not self._owns_client:
            return
        try:
            await client.aclose()
        except Exception as exc:  # noqa: BLE001 - shutdown must never raise
            _log.debug("Ignoring error while closing HTTP client: %s", exc)

    # -- capabilities -------------------------------------------------------

    async def get_capabilities(self, *, force: bool = False) -> ModelCapabilities:
        """Cached capability probe (see :class:`ModelCapabilityDetector`)."""
        try:
            return await self._detector.detect(self._http(), self._config, force=force)
        except InferenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - detection must not raise upward
            message = describe_transport_error(exc, self._config.base_url)
            _log.debug("Capability detection failed for %s: %s", self.name, message)
            return ModelCapabilities.disconnected(message)

    async def test_connection(self) -> ConnectionTestReport:
        """Run the full probe ladder and report every step, pass or fail.

        Always forces a fresh probe: the user clicks this button precisely
        because they just changed something on the server.
        """
        started = time.monotonic()
        try:
            capabilities, steps = await self._detector.detect_with_steps(
                self._http(), self._config, force=True
            )
        except Exception as exc:  # noqa: BLE001 - a test button never throws
            message = (
                exc.message
                if isinstance(exc, InferenceError)
                else describe_transport_error(exc, self._config.base_url)
            )
            _log.debug("Connection test failed for %s: %s", self.name, message)
            steps = [ConnectionTestStep(name=STEP_REACHABLE, ok=False, detail=message)]
            steps += [
                ConnectionTestStep(
                    name=name, ok=False, skipped=True, detail="Server not reachable"
                )
                for name in (STEP_OPENAI, STEP_MODEL, STEP_TEXT, STEP_VISION)
            ]
            capabilities = ModelCapabilities.disconnected(message)

        return ConnectionTestReport(
            server_name=self._config.name,
            base_url=self._config.base_url,
            steps=steps,
            capabilities=capabilities,
            duration_seconds=time.monotonic() - started,
        )

    # -- inference ----------------------------------------------------------

    async def analyze_text(
        self,
        system: str,
        user: str,
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> InferenceResponse:
        """Text-only completion."""
        return await self._complete(
            system,
            user,
            image_data_uri=None,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
        )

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
        """Completion with one image attached.

        Refuses up front when capabilities say the endpoint has no vision: a
        text-only llama.cpp answers an image payload with a 500 and, on some
        builds, wedges the slot until restart.
        """
        if not image_data_uri:
            raise InferenceError(
                "No image data was supplied for an image analysis request."
            )

        capabilities = await self.get_capabilities()
        if capabilities.vision is CapabilityState.NO:
            raise InferenceError(
                f"'{self._config.name}' cannot accept images - "
                f"{_vision_reason(capabilities)} "
                f"Run a text-only analysis, load a multimodal model (with its "
                f"mmproj file), or force vision on in the server settings if you "
                f"are sure detection is wrong."
            )

        return await self._complete(
            system,
            user,
            image_data_uri=image_data_uri,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def _complete(
        self,
        system: str,
        user: str,
        *,
        image_data_uri: str | None,
        json_schema: dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
    ) -> InferenceResponse:
        """Send one completion, negotiating the JSON mode downward on 400."""
        url = self._config.endpoint("chat/completions")
        model = await self._resolve_model()
        mode: JsonMode | None = self._initial_json_mode(json_schema)
        started = time.monotonic()
        last_error: InferenceError | None = None

        while mode is not None:
            payload = build_chat_payload(
                self._config,
                system,
                user,
                image_data_uri=image_data_uri,
                json_schema=json_schema,
                json_mode=mode,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
            )
            if _log.isEnabledFor(logging.DEBUG):
                # summarize_payload walks the whole payload, base64 frame
                # included; never pay for that when the log is not listening.
                _log.debug("POST %s [%s]", url, summarize_payload(payload))

            response = await self._post_with_retry(url, payload)
            if response.status_code == 200:
                return self._parse_completion(response, model, time.monotonic() - started)

            if response.status_code == 400:
                body = error_body_text(response)
                if _is_context_overflow(body):
                    raise InferenceError(
                        f"The request was too large for the model's context window. "
                        f"Reduce max tokens, shorten the prompt, or lower the image "
                        f"resolution (sent {human_bytes(estimate_payload_bytes(payload))}).",
                        status_code=400,
                        detail=body,
                    )
                next_mode = downgrade_json_mode(mode)
                if next_mode is not None:
                    _log.debug(
                        "%s rejected json mode %r (%s); retrying with %r",
                        self.name,
                        mode,
                        body[:120],
                        next_mode,
                    )
                    last_error = InferenceError(
                        f"The server rejected structured-output mode '{mode}'.",
                        status_code=400,
                        detail=body,
                    )
                    mode = next_mode
                    continue

            raise self._error_for(response, url)

        # Only reachable if the ladder was exhausted, which the loop above turns
        # into a raise; kept so the function has no implicit ``None`` return.
        raise last_error or InferenceError(
            f"'{self._config.name}' rejected the request in every supported "
            f"structured-output mode."
        )

    def _initial_json_mode(self, json_schema: dict[str, Any] | None) -> JsonMode:
        """Where to start on the ladder, informed by the last probe."""
        if json_schema is None:
            return "none"
        known = self._detector.json_mode_for(self._config)
        return known or "schema"

    async def _resolve_model(self) -> str:
        """The model id to send.

        An explicit ``model_id`` always wins. Otherwise the discovered one is
        used, because vLLM and Ollama reject a request whose model they do not
        recognise, while llama.cpp ignores the field entirely.
        """
        if self._config.model_id:
            return self._config.model_id
        capabilities = self._detector.cached(self._config)
        if capabilities is None:
            capabilities = await self.get_capabilities()
        return capabilities.model_name or ""

    # -- HTTP ---------------------------------------------------------------

    async def _post_with_retry(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        """POST with exactly one retry for a transient failure.

        One retry, not a backoff loop: these requests take tens of seconds and a
        user waiting on a dialog would rather see the error than a third attempt.
        """
        attempt = 0
        while True:
            try:
                response = await self._http().post(url, json=payload)
            except InferenceError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                message = describe_transport_error(
                    exc, url, timeout=self._config.timeout_seconds
                )
                retryable = isinstance(
                    exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ProxyError)
                )
                if retryable and attempt == 0:
                    attempt += 1
                    _log.debug("Retrying %s after transport error: %s", url, exc)
                    await asyncio.sleep(_RETRY_BACKOFF_SECONDS)
                    continue
                raise InferenceError(message, retryable=retryable) from exc

            if response.status_code in _RETRYABLE_STATUS and attempt == 0:
                attempt += 1
                delay = _retry_after_seconds(response) or _RETRY_BACKOFF_SECONDS
                _log.debug(
                    "Retrying %s in %.1fs after HTTP %s", url, delay, response.status_code
                )
                await asyncio.sleep(delay)
                continue
            return response

    def _error_for(self, response: httpx.Response, url: str) -> InferenceError:
        """Build the final, user-facing error for a failed request."""
        status = response.status_code
        body = error_body_text(response)
        retryable = status in _RETRYABLE_STATUS

        if status in (401, 403):
            message = (
                f"Authentication failed ({status}) - check the API key for "
                f"'{self._config.name}'."
            )
        elif status == 404:
            message = (
                f"Endpoint not found (404) - the server may not expose an "
                f"OpenAI-compatible API at {url}. Check the base URL "
                f"(it should usually end in /v1)."
            )
        elif status == 413:
            message = (
                "The server refused the request as too large (413). Reduce the "
                "image resolution in the AI settings."
            )
        elif status == 429:
            message = (
                f"'{self._config.name}' is rate-limiting requests (429). Lower the "
                f"batch concurrency and try again."
            )
        elif status in (502, 503, 504):
            message = (
                f"'{self._config.name}' is not ready ({status}). llama.cpp reports "
                f"this while a model is loading - wait a moment and retry."
            )
        elif status >= 500:
            message = (
                f"The inference server failed with HTTP {status}. Check the "
                f"llama.cpp console for the cause."
            )
        elif status == 400:
            message = (
                f"'{self._config.name}' rejected the request (400). The prompt, the "
                f"model name or an entry in the extra request body is not accepted "
                f"by this server."
            )
        else:
            message = f"The request was rejected with HTTP {status}."

        return InferenceError(message, status_code=status, detail=body or None, retryable=retryable)

    # -- response -----------------------------------------------------------

    def _parse_completion(
        self, response: httpx.Response, model: str, duration: float
    ) -> InferenceResponse:
        """Read ``choices[0].message.content`` out of a 200 response."""
        try:
            body = response.json()
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(
                f"'{self._config.name}' returned a non-JSON body for a successful "
                f"request. The address may point at something other than an "
                f"inference server.",
                status_code=response.status_code,
                detail=(response.text or "")[:500],
            ) from exc

        if not isinstance(body, dict):
            raise InferenceError(
                f"Unexpected response shape from '{self._config.name}': expected a "
                f"JSON object, got {type(body).__name__}.",
                detail=str(body)[:500],
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            error = body.get("error")
            detail = None
            if isinstance(error, dict):
                detail = str(error.get("message") or error)[:500]
            elif error:
                detail = str(error)[:500]
            raise InferenceError(
                f"'{self._config.name}' returned no completion choices.",
                detail=detail,
            )

        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        text = _content_text(message.get("content"))
        if not text:
            # Some builds put the answer in the legacy ``text`` field.
            text = _content_text(choice.get("text"))

        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        result = InferenceResponse(
            text=text,
            model=str(body.get("model") or model or self._config.model_id or ""),
            prompt_tokens=_as_int(usage.get("prompt_tokens")),
            completion_tokens=_as_int(usage.get("completion_tokens")),
            duration_seconds=duration,
            finish_reason=(
                str(choice.get("finish_reason")) if choice.get("finish_reason") else None
            ),
            raw=body,
        )
        _log.debug(
            "Response from %s: %s chars, %s",
            self.name,
            len(result.text),
            result.summary(),
        )
        if result.is_empty:
            raise InferenceError(
                f"'{self._config.name}' returned an empty message"
                + (
                    " because it hit the token limit. Raise max tokens."
                    if result.truncated
                    else ". Try a different prompt or model."
                ),
                detail=result.finish_reason,
            )
        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _vision_reason(capabilities: ModelCapabilities) -> str:
    """The vision-specific sentence out of a capability summary.

    ``ModelCapabilities.detail`` is a multi-line block (server kind, then
    ``Vision:`` and ``JSON:`` lines). Splicing all of it into a one-sentence
    refusal produced a message that opened with the server kind and then broke
    across lines, so only the vision line is quoted back to the user.
    """
    for line in (capabilities.detail or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("vision:"):
            reason = stripped.split(":", 1)[1].strip()
            if reason:
                return reason if reason.endswith(".") else f"{reason}."
    if capabilities.error:
        error = capabilities.error.strip()
        return error if error.endswith(".") else f"{error}."
    return "the server rejected an image probe."


def _content_text(content: Any) -> str:
    """Flatten ``message.content``.

    The OpenAI spec says a string, but several llama.cpp and vLLM builds answer
    with the multipart array form (``[{"type": "text", "text": ...}]``) when the
    request used it, so both are accepted.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                value = part.get("text")
                if isinstance(value, str):
                    parts.append(value)
        return "".join(parts)
    if isinstance(content, dict):
        value = content.get("text")
        return value if isinstance(value, str) else ""
    return str(content)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Honour a sane ``Retry-After`` header, ignore an insane one."""
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


def _is_context_overflow(body: str) -> bool:
    """True when a 400 is about size, not about ``response_format``.

    Walking down the JSON ladder cannot fix an oversized prompt, and doing so
    would send the same huge payload three times.
    """
    lowered = body.lower()
    if any(marker in lowered for marker in ("response_format", "json_schema", "grammar")):
        return False
    return any(marker in lowered for marker in _CONTEXT_ERROR_MARKERS)
