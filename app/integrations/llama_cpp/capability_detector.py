"""Work out what an OpenAI-compatible endpoint can actually do.

The application must decide, before it spends a 30-second request, whether a
server can see pixels, whether it honours JSON-Schema grammars, and how big its
context is. None of that is discoverable from a single endpoint, and llama.cpp
in particular reports it in three different places depending on the build.

The probe ladder below is therefore deliberately tolerant: every step may fail
without invalidating the others, and a step whose answer is unclear reports
``UNKNOWN``. It never guesses ``YES`` - sending an image to a text-only server
produces a confusing 500 and burns a slot, so an unproven vision capability is
treated as "ask, do not assume".

This module is Qt-free and depends only on httpx plus the model layer.
"""

from __future__ import annotations

import asyncio
import base64
import re
import struct
import time
import zlib
from typing import Any, Final
from urllib.parse import urlsplit

import httpx

from app.constants import CapabilityState
from app.integrations.llama_cpp.request_builder import JsonMode, build_chat_payload
from app.models.annotation import utc_now
from app.models.model_config import (
    ConnectionTestStep,
    ModelCapabilities,
    ModelServerConfig,
)
from app.utils.logging import get_logger

__all__ = [
    "ModelCapabilityDetector",
    "DEFAULT_CAPABILITY_TTL_SECONDS",
    "STEP_REACHABLE",
    "STEP_OPENAI",
    "STEP_MODEL",
    "STEP_TEXT",
    "STEP_VISION",
    "describe_transport_error",
    "error_body_text",
    "tiny_probe_image_data_uri",
]

_log = get_logger(__name__)

#: Capabilities go stale when the user restarts llama.cpp with another model,
#: which happens constantly during dataset work - but re-probing on every
#: request would add four round-trips per annotation. Five minutes is the
#: compromise; "Test Connection" always forces a fresh probe.
DEFAULT_CAPABILITY_TTL_SECONDS: Final[float] = 300.0

#: Step names are part of the UI contract (spec 36) - do not reword.
STEP_REACHABLE: Final[str] = "Server reachable"
STEP_OPENAI: Final[str] = "OpenAI-compatible endpoint detected"
STEP_MODEL: Final[str] = "Model discovered"
STEP_TEXT: Final[str] = "Text request successful"
STEP_VISION: Final[str] = "Vision request supported"

#: Seconds allowed for a metadata GET; these endpoints answer instantly or not
#: at all, so waiting out the full generation timeout only annoys the user.
_METADATA_TIMEOUT: Final[float] = 10.0

#: Seconds allowed for a 1-token probe completion. A cold model still has to be
#: loaded into VRAM, so this is generous but bounded.
_PROBE_TIMEOUT: Final[float] = 45.0

#: Substrings that mark a rejection as "this build cannot do images" rather
#: than "your request was malformed".
_VISION_REJECTION_MARKERS: Final[tuple[str, ...]] = (
    "image",
    "multimodal",
    "mmproj",
    "vision",
    "not supported",
    "unsupported",
    "clip",
    "mtmd",
)

#: Weak, name-only hints. These never establish vision on their own - they only
#: explain the guess in the detail line and are always confirmed by a probe.
_VISION_NAME_PATTERNS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"qwen.*vl",
        r"llava",
        r"minicpm-?v",
        r"gemma-?3",
        r"internvl",
        r"moondream",
        r"pixtral",
        r"phi-.*vision",
        r"llama-?3\.2-.*vision",
        r"smolvlm",
        r"idefics",
        r"cogvlm",
        r"bakllava",
        r"nanollava",
        r"glm-?4v",
        r"molmo",
        r"florence",
        r"paligemma",
    )
)

#: Chat-template fragments that only exist in a multimodal template.
_VISION_TEMPLATE_MARKERS: Final[tuple[str, ...]] = (
    "<image>",
    "<|image|>",
    "image_pad",
    "vision_start",
    "<start_of_image>",
    "<|vision_start|>",
    "image_placeholder",
)

_TINY_PNG_DATA_URI: str | None = None


# ---------------------------------------------------------------------------
# Probe image
# ---------------------------------------------------------------------------


def _build_tiny_png(size: int = 8, colour: tuple[int, int, int] = (128, 128, 128)) -> bytes:
    """Encode a solid-colour truecolour PNG with zlib + struct.

    Pillow could do this in one line, but this package must stay importable
    without an imaging stack (it is also used from headless tests), and the file
    is ~70 bytes of well-understood format.
    """

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    # width, height, bit depth 8, colour type 2 (RGB), deflate, no filter, no interlace
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(colour) * size  # leading 0 = "no filter" for the scanline
    pixels = zlib.compress(row * size, 9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


def tiny_probe_image_data_uri() -> str:
    """A cached 8x8 grey PNG as a ``data:`` URI, used for the vision probe."""
    global _TINY_PNG_DATA_URI
    if _TINY_PNG_DATA_URI is None:
        encoded = base64.b64encode(_build_tiny_png()).decode("ascii")
        _TINY_PNG_DATA_URI = f"data:image/png;base64,{encoded}"
    return _TINY_PNG_DATA_URI


# ---------------------------------------------------------------------------
# Diagnostics shared with the client
# ---------------------------------------------------------------------------


def _origin(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme and parts.netloc:
        return f"{parts.scheme}://{parts.netloc}"
    return url


def _host(url: str) -> str:
    return urlsplit(url).hostname or url


def describe_transport_error(
    exc: BaseException, url: str, *, timeout: float | None = None
) -> str:
    """Turn an httpx failure into a sentence the user can act on.

    Every branch names the address and the next thing to try; "Something went
    wrong" is never an acceptable answer for a networked feature the user has to
    configure themselves.
    """
    text = str(exc).lower()

    if isinstance(exc, httpx.ConnectTimeout):
        return (
            f"Timed out connecting to {_origin(url)} - the address may be wrong "
            f"or blocked by a firewall."
        )
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout)):
        seconds = f"{timeout:.0f}s" if timeout else "the configured timeout"
        return (
            f"Timed out after {seconds} waiting for {url}. Increase the timeout, "
            f"reduce max tokens, or use a smaller image."
        )
    if isinstance(exc, httpx.TimeoutException):
        seconds = f"{timeout:.0f}s" if timeout else "the configured timeout"
        return f"Timed out after {seconds} talking to {url}."

    if isinstance(exc, httpx.ProxyError):
        return (
            f"The HTTP proxy refused the connection to {_origin(url)}. Local "
            f"servers usually need to be excluded from the proxy (NO_PROXY)."
        )
    if isinstance(exc, httpx.UnsupportedProtocol):
        return f"Unsupported address {url!r} - it must start with http:// or https://."
    if isinstance(exc, httpx.InvalidURL):
        return f"{url!r} is not a valid URL."

    if isinstance(exc, httpx.ConnectError):
        if any(
            marker in text
            for marker in (
                "getaddrinfo",
                "name or service not known",
                "nodename nor servname",
                "temporary failure in name resolution",
                "11001",
                "no address associated",
            )
        ):
            return (
                f"Cannot resolve host '{_host(url)}' - check the address for a "
                f"typo, or use the machine's IP address."
            )
        if any(marker in text for marker in ("ssl", "certificate", "tls", "handshake")):
            return (
                f"TLS handshake failed with {_origin(url)}: {exc}. For a "
                f"self-signed certificate, turn off certificate verification in "
                f"the server settings."
            )
        return (
            f"Connection refused - nothing is listening on {_origin(url)}. "
            f"Is llama.cpp running?"
        )

    if isinstance(exc, httpx.RemoteProtocolError):
        return (
            f"{_origin(url)} closed the connection unexpectedly. The server may "
            f"have crashed or run out of memory mid-request; check its console."
        )
    if isinstance(exc, httpx.TransportError):
        return f"Network error talking to {url}: {exc}"
    return f"Unexpected error talking to {url}: {exc}"


def error_body_text(response: httpx.Response, *, limit: int = 500) -> str:
    """The server's own error message, unwrapped and truncated.

    OpenAI-compatible servers bury the useful line in ``{"error": {"message":
    ...}}``; llama.cpp sometimes answers with a bare string or plain text. All
    three are reduced to one short line so it can go straight into a dialog.
    """
    message = ""
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 - plain text or HTML error pages
        body = None

    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            for key in ("message", "msg", "detail", "type"):
                value = error.get(key)
                if isinstance(value, str) and value.strip():
                    message = value.strip()
                    break
        elif isinstance(error, str):
            message = error.strip()
        if not message:
            for key in ("message", "detail", "msg"):
                value = body.get(key)
                if isinstance(value, str) and value.strip():
                    message = value.strip()
                    break
    elif isinstance(body, str):
        message = body.strip()

    if not message:
        try:
            message = (response.text or "").strip()
        except Exception:  # noqa: BLE001
            message = ""

    message = " ".join(message.split())
    if len(message) > limit:
        message = message[: limit - 1] + "…"
    return message


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class ModelCapabilityDetector:
    """Probes an endpoint and caches the answer per ``(base_url, model_id)``.

    One detector is shared by a provider instance; it holds no transport of its
    own so the caller controls connection pooling, timeouts and TLS.
    """

    def __init__(self, *, ttl_seconds: float = DEFAULT_CAPABILITY_TTL_SECONDS) -> None:
        self._ttl = max(0.0, float(ttl_seconds))
        self._cache: dict[tuple[str, str], tuple[float, ModelCapabilities]] = {}
        self._steps: dict[tuple[str, str], list[ConnectionTestStep]] = {}
        self._json_modes: dict[tuple[str, str], JsonMode] = {}
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_lock(self) -> asyncio.Lock:
        """A lock bound to the *current* event loop.

        The Qt service layer may run each request on a short-lived loop in a
        worker thread; an ``asyncio.Lock`` created on a dead loop raises as soon
        as it is awaited, so it is rebuilt whenever the loop changes.
        """
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    # -- cache --------------------------------------------------------------

    @staticmethod
    def _key(config: ModelServerConfig) -> tuple[str, str]:
        return (config.base_url, config.model_id)

    def cached(self, config: ModelServerConfig) -> ModelCapabilities | None:
        """Unexpired cached capabilities, or ``None``."""
        entry = self._cache.get(self._key(config))
        if entry is None:
            return None
        stamped, capabilities = entry
        if (time.monotonic() - stamped) > self._ttl:
            return None
        return capabilities

    def invalidate(self, config: ModelServerConfig | None = None) -> None:
        """Drop cached results for one server, or for all of them."""
        if config is None:
            self._cache.clear()
            self._steps.clear()
            self._json_modes.clear()
            return
        key = self._key(config)
        self._cache.pop(key, None)
        self._steps.pop(key, None)
        self._json_modes.pop(key, None)

    def json_mode_for(self, config: ModelServerConfig) -> JsonMode | None:
        """The strongest JSON constraint this server accepted while probing.

        ``None`` when the server has not been probed yet, in which case the
        client simply starts at the top of the ladder and walks down.
        """
        return self._json_modes.get(self._key(config))

    # -- probing ------------------------------------------------------------

    async def detect(
        self,
        client: httpx.AsyncClient,
        config: ModelServerConfig,
        *,
        force: bool = False,
    ) -> ModelCapabilities:
        """Return capabilities for ``config``, probing when the cache is cold."""
        capabilities, _steps = await self.detect_with_steps(client, config, force=force)
        return capabilities

    async def detect_with_steps(
        self,
        client: httpx.AsyncClient,
        config: ModelServerConfig,
        *,
        force: bool = False,
    ) -> tuple[ModelCapabilities, list[ConnectionTestStep]]:
        """Probe (or reuse) and also return the per-step report.

        ``test_connection`` needs the individual diagnostics, and re-running the
        four probes just to build them would double the round-trips.
        """
        key = self._key(config)
        async with self._get_lock():
            if not force:
                cached = self.cached(config)
                if cached is not None:
                    return cached, list(self._steps.get(key, []))
            capabilities, steps, json_mode = await self._probe(client, config)
            self._cache[key] = (time.monotonic(), capabilities)
            self._steps[key] = steps
            if json_mode is not None:
                self._json_modes[key] = json_mode
            return capabilities, list(steps)

    async def _probe(
        self, client: httpx.AsyncClient, config: ModelServerConfig
    ) -> tuple[ModelCapabilities, list[ConnectionTestStep], JsonMode | None]:
        """Run the whole ladder. Never raises."""
        steps: list[ConnectionTestStep] = []
        models_url = config.endpoint("models")

        # --- 1. reachability + model list -----------------------------------
        started = time.monotonic()
        response, transport_error = await self._get(client, models_url)
        elapsed_ms = (time.monotonic() - started) * 1000.0

        if response is None:
            message = transport_error or f"Could not reach {models_url}"
            steps.append(ConnectionTestStep(name=STEP_REACHABLE, ok=False, detail=message))
            for name in (STEP_OPENAI, STEP_MODEL, STEP_TEXT, STEP_VISION):
                steps.append(
                    ConnectionTestStep(
                        name=name, ok=False, skipped=True, detail="Server not reachable"
                    )
                )
            return ModelCapabilities.disconnected(message), steps, None

        props = await self._fetch_props(client, config)
        health = await self._fetch_health(client, config)
        reach_detail = f"{_origin(models_url)} answered in {elapsed_ms:.0f} ms"
        if isinstance(health, dict) and health.get("status"):
            reach_detail += f" (health: {health['status']})"
        steps.append(ConnectionTestStep(name=STEP_REACHABLE, ok=True, detail=reach_detail))

        # --- 2. OpenAI-compatible endpoint ----------------------------------
        available: list[str] = []
        models_body = _safe_json(response)
        if response.status_code == 200:
            available = _parse_model_ids(models_body)
            if available or _looks_like_model_list(models_body):
                steps.append(
                    ConnectionTestStep(
                        name=STEP_OPENAI,
                        ok=True,
                        detail=f"GET {models_url} listed {len(available)} model(s)",
                    )
                )
            else:
                detail = (
                    f"{models_url} returned 200 but not a model list. "
                    f"Is this an OpenAI-compatible server?"
                )
                steps.append(ConnectionTestStep(name=STEP_OPENAI, ok=False, detail=detail))
                for name in (STEP_MODEL, STEP_TEXT, STEP_VISION):
                    steps.append(
                        ConnectionTestStep(
                            name=name,
                            ok=False,
                            skipped=True,
                            detail="No OpenAI-compatible endpoint",
                        )
                    )
                return self._failed(config, detail, props, available), steps, None
        else:
            detail = _describe_status(response, models_url, config)
            steps.append(ConnectionTestStep(name=STEP_OPENAI, ok=False, detail=detail))
            for name in (STEP_MODEL, STEP_TEXT, STEP_VISION):
                steps.append(
                    ConnectionTestStep(
                        name=name,
                        ok=False,
                        skipped=True,
                        detail="No OpenAI-compatible endpoint",
                    )
                )
            return self._failed(config, detail, props, available), steps, None

        # --- 3. model selection ---------------------------------------------
        model_id, model_detail, model_ok = _select_model(config, available)
        steps.append(
            ConnectionTestStep(name=STEP_MODEL, ok=model_ok, detail=model_detail)
        )

        context_length = _extract_context_length(props)
        server_kind = _detect_server_kind(props, models_body)

        # --- 4. text capability ----------------------------------------------
        text_state, text_detail = await self._probe_text(client, config, model_id)
        steps.append(
            ConnectionTestStep(
                name=STEP_TEXT, ok=text_state is CapabilityState.YES, detail=text_detail
            )
        )

        # --- 5. vision capability --------------------------------------------
        # A server that cannot answer a 1-token text prompt will not answer an
        # image one either; probing anyway would burn another full timeout on a
        # hung server and make "Test Connection" take minutes.
        vision_state, vision_detail = await self._probe_vision(
            client,
            config,
            model_id,
            props,
            allow_probe=text_state is CapabilityState.YES,
        )
        steps.append(
            ConnectionTestStep(
                name=STEP_VISION,
                ok=vision_state is CapabilityState.YES,
                detail=vision_detail,
                skipped=vision_state is CapabilityState.UNKNOWN,
            )
        )

        # --- 6. JSON constraint support ---------------------------------------
        if text_state is CapabilityState.YES:
            json_state, json_mode, json_detail = await self._probe_json(
                client, config, model_id
            )
        else:
            json_state, json_mode, json_detail = (
                CapabilityState.UNKNOWN,
                None,
                "Not probed - the model did not answer a plain text request",
            )

        capabilities = ModelCapabilities(
            connected=True,
            model_name=model_id or None,
            available_models=available,
            text=text_state,
            vision=vision_state,
            json_schema_support=json_state,
            context_length=context_length,
            server_kind=server_kind,
            detail=_summarise(
                server_kind, model_id, context_length, vision_detail, json_detail
            ),
            error=None,
            probed_at=utc_now(),
        )
        _log.debug(
            "Capabilities for %s: text=%s vision=%s json=%s ctx=%s",
            config.base_url,
            text_state.value,
            vision_state.value,
            json_state.value,
            context_length,
        )
        return capabilities, steps, json_mode

    # -- individual probes ---------------------------------------------------

    async def _probe_text(
        self, client: httpx.AsyncClient, config: ModelServerConfig, model_id: str
    ) -> tuple[CapabilityState, str]:
        """A one-token completion: the cheapest proof the model actually runs."""
        payload = build_chat_payload(
            config,
            "",
            "ping",
            json_mode="none",
            temperature=0.0,
            max_tokens=1,
            model=model_id,
        )
        response, error = await self._post(client, config.endpoint("chat/completions"), payload)
        if response is None:
            return CapabilityState.UNKNOWN, error or "No response"
        if response.status_code == 200:
            return CapabilityState.YES, "The model answered a 1-token test prompt"
        return (
            CapabilityState.NO,
            _describe_status(response, config.endpoint("chat/completions"), config),
        )

    async def _probe_vision(
        self,
        client: httpx.AsyncClient,
        config: ModelServerConfig,
        model_id: str,
        props: dict[str, Any] | None,
        *,
        allow_probe: bool = True,
    ) -> tuple[CapabilityState, str]:
        """Decide whether the endpoint accepts image parts.

        Order matters: an explicit override wins, then free evidence from
        ``/props``, then - and only then - a real request. Model-name patterns
        are never enough on their own.
        """
        if config.force_vision is True:
            return CapabilityState.YES, "Forced on in the server settings (detection skipped)"
        if config.force_vision is False:
            return CapabilityState.NO, "Forced off in the server settings (detection skipped)"

        hint = _props_vision_hint(props)
        if hint:
            return CapabilityState.YES, hint

        name_hint = _name_suggests_vision(model_id) or _name_suggests_vision(
            str((props or {}).get("model_path", ""))
        )

        if not allow_probe:
            suffix = " Model name suggests a vision model." if name_hint else ""
            return (
                CapabilityState.UNKNOWN,
                f"Not probed - the model did not answer a plain text request.{suffix}",
            )

        payload = build_chat_payload(
            config,
            "",
            "What colour is this image? Answer in one word.",
            image_data_uri=tiny_probe_image_data_uri(),
            json_mode="none",
            temperature=0.0,
            max_tokens=1,
            model=model_id,
        )
        response, error = await self._post(
            client, config.endpoint("chat/completions"), payload
        )
        if response is None:
            suffix = " Model name suggests a vision model." if name_hint else ""
            return CapabilityState.UNKNOWN, f"Probe inconclusive: {error}.{suffix}"

        if response.status_code == 200:
            return CapabilityState.YES, "The server accepted an 8x8 test image"

        body = error_body_text(response)
        lowered = body.lower()
        if response.status_code in (400, 404, 415, 500, 501) and any(
            marker in lowered for marker in _VISION_REJECTION_MARKERS
        ):
            return (
                CapabilityState.NO,
                f"The server rejected an image payload (HTTP {response.status_code}): "
                f"{body or 'no detail'}. Text-only analysis will still work.",
            )
        suffix = " Model name suggests a vision model." if name_hint else ""
        return (
            CapabilityState.UNKNOWN,
            f"Image probe returned HTTP {response.status_code}: "
            f"{body or 'no detail'}.{suffix}",
        )

    async def _probe_json(
        self, client: httpx.AsyncClient, config: ModelServerConfig, model_id: str
    ) -> tuple[CapabilityState, JsonMode | None, str]:
        """Find the strongest ``response_format`` the server tolerates."""
        url = config.endpoint("chat/completions")
        probe_schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }
        payload = build_chat_payload(
            config,
            "",
            'Reply with {"ok": true}',
            json_schema=probe_schema,
            json_mode="schema",
            temperature=0.0,
            max_tokens=1,
            model=model_id,
        )
        response, error = await self._post(client, url, payload)
        if response is not None and response.status_code == 200:
            return CapabilityState.YES, "schema", "JSON-Schema constrained output supported"

        first_detail = (
            error_body_text(response) if response is not None else (error or "no response")
        )

        payload = build_chat_payload(
            config,
            "",
            'Reply with {"ok": true}',
            json_mode="object",
            temperature=0.0,
            max_tokens=1,
            model=model_id,
        )
        response, error = await self._post(client, url, payload)
        if response is not None and response.status_code == 200:
            return (
                CapabilityState.NO,
                "object",
                f"JSON-object mode only (schema mode rejected: {first_detail or 'no detail'})",
            )

        return (
            CapabilityState.NO,
            "none",
            "No server-side JSON constraint; the prompt must carry the format",
        )

    # -- HTTP helpers --------------------------------------------------------

    async def _get(
        self, client: httpx.AsyncClient, url: str, *, timeout: float = _METADATA_TIMEOUT
    ) -> tuple[httpx.Response | None, str | None]:
        try:
            return await client.get(url, timeout=timeout), None
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            return None, describe_transport_error(exc, url, timeout=timeout)

    async def _post(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        *,
        timeout: float = _PROBE_TIMEOUT,
    ) -> tuple[httpx.Response | None, str | None]:
        try:
            return await client.post(url, json=payload, timeout=timeout), None
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            return None, describe_transport_error(exc, url, timeout=timeout)

    async def _fetch_props(
        self, client: httpx.AsyncClient, config: ModelServerConfig
    ) -> dict[str, Any] | None:
        """llama.cpp's native ``/props``; absent on every other server."""
        response, _error = await self._get(client, config.native_endpoint("props"))
        if response is None or response.status_code != 200:
            return None
        body = _safe_json(response)
        return body if isinstance(body, dict) else None

    async def _fetch_health(
        self, client: httpx.AsyncClient, config: ModelServerConfig
    ) -> dict[str, Any] | None:
        response, _error = await self._get(client, config.native_endpoint("health"))
        if response is None:
            return None
        body = _safe_json(response)
        return body if isinstance(body, dict) else None

    def _failed(
        self,
        config: ModelServerConfig,
        message: str,
        props: dict[str, Any] | None,
        available: list[str],
    ) -> ModelCapabilities:
        """Capabilities for a server we reached but could not use."""
        return ModelCapabilities(
            connected=False,
            model_name=config.model_id or None,
            available_models=available,
            context_length=_extract_context_length(props),
            server_kind=_detect_server_kind(props, None),
            detail=message,
            error=message,
            probed_at=utc_now(),
        )


# ---------------------------------------------------------------------------
# Body interpretation
# ---------------------------------------------------------------------------


def _safe_json(response: httpx.Response | None) -> Any:
    if response is None:
        return None
    try:
        return response.json()
    except Exception:  # noqa: BLE001
        return None


def _looks_like_model_list(body: Any) -> bool:
    if isinstance(body, dict):
        return isinstance(body.get("data"), list) or isinstance(body.get("models"), list)
    return isinstance(body, list)


def _parse_model_ids(body: Any) -> list[str]:
    """Pull model ids out of an OpenAI ``/models`` response.

    Tolerates the three shapes seen in practice: ``{"data": [{"id": ...}]}``,
    ``{"models": [...]}`` and a bare array of ids.
    """
    entries: Any = None
    if isinstance(body, dict):
        for key in ("data", "models"):
            if isinstance(body.get(key), list):
                entries = body[key]
                break
    elif isinstance(body, list):
        entries = body
    if not isinstance(entries, list):
        return []

    ids: list[str] = []
    for entry in entries:
        if isinstance(entry, str) and entry.strip():
            ids.append(entry.strip())
        elif isinstance(entry, dict):
            for key in ("id", "name", "model"):
                value = entry.get(key)
                if isinstance(value, str) and value.strip():
                    ids.append(value.strip())
                    break
    return ids


def _select_model(
    config: ModelServerConfig, available: list[str]
) -> tuple[str, str, bool]:
    """Choose the model id to send, preferring the configured one."""
    if config.model_id:
        if config.model_id in available:
            return config.model_id, f"Using configured model '{config.model_id}'", True
        listed = ", ".join(available[:5]) if available else "none"
        return (
            config.model_id,
            f"Configured model '{config.model_id}' was not in the server's list "
            f"(available: {listed}); it will be sent anyway",
            True,
        )
    if available:
        return (
            available[0],
            f"Using '{available[0]}'"
            + (f" (+{len(available) - 1} more available)" if len(available) > 1 else ""),
            True,
        )
    return "", "The server reported no loaded model", False


def _extract_context_length(props: dict[str, Any] | None) -> int | None:
    """Find ``n_ctx`` wherever this llama.cpp build decided to put it."""
    if not isinstance(props, dict):
        return None
    for key in ("n_ctx", "context_length", "n_ctx_train"):
        value = _find_key(props, key, max_depth=4)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, float) and value > 0:
            return int(value)
    return None


def _find_key(node: Any, key: str, *, max_depth: int = 3) -> Any:
    """Breadth-limited search for ``key`` anywhere in a nested mapping."""
    if max_depth < 0 or not isinstance(node, dict):
        return None
    if key in node:
        return node[key]
    for value in node.values():
        if isinstance(value, dict):
            found = _find_key(value, key, max_depth=max_depth - 1)
            if found is not None:
                return found
    return None


def _detect_server_kind(props: dict[str, Any] | None, models_body: Any) -> str:
    """Best-effort server identification, used for display and for hints."""
    if isinstance(props, dict) and any(
        key in props
        for key in ("default_generation_settings", "chat_template", "build_info", "total_slots")
    ):
        build = props.get("build_info")
        return f"llama.cpp ({build})" if isinstance(build, str) and build else "llama.cpp"

    owners: set[str] = set()
    entries = models_body.get("data") if isinstance(models_body, dict) else None
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict):
                owner = entry.get("owned_by")
                if isinstance(owner, str) and owner:
                    owners.add(owner.lower())
    for candidate in ("llamacpp", "llama.cpp", "vllm", "ollama", "openai"):
        if candidate in owners:
            return candidate
    return "openai-compatible"


def _props_vision_hint(props: dict[str, Any] | None) -> str | None:
    """Free, request-free evidence that the server has a vision projector."""
    if not isinstance(props, dict):
        return None

    modalities = props.get("modalities")
    if isinstance(modalities, dict) and modalities.get("vision") is True:
        return "/props reports a vision modality"

    for key in ("mmproj", "mmproj_path", "mm_proj", "multimodal_projector"):
        value = _find_key(props, key, max_depth=3)
        if value:
            return "/props reports a multimodal projector (mmproj)"

    template = props.get("chat_template")
    if isinstance(template, str) and any(
        marker in template for marker in _VISION_TEMPLATE_MARKERS
    ):
        return "The server's chat template contains image placeholders"
    return None


def _name_suggests_vision(name: str) -> bool:
    """Weak heuristic on the model name; never trusted on its own."""
    if not name:
        return False
    return any(pattern.search(name) for pattern in _VISION_NAME_PATTERNS)


def _describe_status(
    response: httpx.Response, url: str, config: ModelServerConfig
) -> str:
    """Actionable message for a non-2xx response."""
    status = response.status_code
    body = error_body_text(response)
    if status in (401, 403):
        which = "an API key" if not config.api_key else "the API key"
        return f"Authentication failed ({status}) - check {which} for '{config.name}'."
    if status == 404:
        return (
            f"Endpoint not found (404) - the server may not expose an "
            f"OpenAI-compatible API at {url}. Check the base URL "
            f"(it should usually end in /v1)."
        )
    if status == 429:
        return f"The server is rate-limiting requests (429). {body}".strip()
    if status in (502, 503, 504):
        return (
            f"The server is not ready ({status}) - llama.cpp reports this while a "
            f"model is still loading. {body}".strip()
        )
    if status >= 500:
        return f"The server failed with HTTP {status}: {body or 'no detail'}"
    return f"HTTP {status}: {body or 'no detail'}"


def _summarise(
    server_kind: str | None,
    model_id: str,
    context_length: int | None,
    vision_detail: str,
    json_detail: str,
) -> str:
    """Human-readable one-paragraph summary for the capability panel."""
    parts: list[str] = []
    if server_kind:
        parts.append(server_kind)
    if model_id:
        parts.append(model_id)
    if context_length:
        parts.append(f"{context_length} token context")
    head = " · ".join(parts)
    return f"{head}\nVision: {vision_detail}\nJSON: {json_detail}" if head else (
        f"Vision: {vision_detail}\nJSON: {json_detail}"
    )
