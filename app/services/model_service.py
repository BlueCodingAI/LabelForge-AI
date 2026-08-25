"""Qt-side asynchronous bridge to the inference providers.

The providers in :mod:`app.integrations` are ``async`` and Qt-free. The GUI is
synchronous and single-threaded. This module is the seam between the two.

Design decisions that are load-bearing:

* **One event loop for the whole session.** A single :class:`QThread` hosts a
  persistent ``asyncio`` loop; coroutines are handed to it with
  :func:`asyncio.run_coroutine_threadsafe`. Calling ``asyncio.run()`` per
  request would tear down (and re-handshake) the httpx connection pool on every
  button press, which on a busy llama.cpp server costs more than the inference.
* **Nothing touching a socket or a JPEG runs on the GUI thread.** Image
  encoding happens in the loop's default executor, inside the request pipeline,
  so ``analyze_image`` returns a request id immediately.
* **Results travel back as queued signals.** Every public signal is emitted
  from the GUI thread, so slots can touch widgets without re-marshalling.
* **The service never applies a suggestion.** It parses and reports; staging a
  diff and calling :meth:`DatasetService.apply_suggestion` is the UI's job
  after a human has looked at it.

Layering: PyQt6.QtCore only. No QtWidgets, no ``app.ui``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Coroutine, Iterable, Sequence

from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal, pyqtSlot

from app.constants import (
    DEFAULT_BATCH_CONCURRENCY,
    MAX_BATCH_CONCURRENCY,
    AnalysisMode,
    AuthorKind,
    FieldType,
    PromptKind,
)
from app.integrations.base import (
    InferenceError,
    InferenceProvider,
    InferenceResponse,
    create_provider,
)
from app.integrations.llama_cpp.request_builder import build_prompt_variables
from app.integrations.llama_cpp.response_parser import (
    ParsedSuggestion,
    parse_annotation_response,
    parse_consistency_response,
    parse_text_improvement,
)
from app.models.annotation import Annotation, new_id
from app.models.dataset import ImageRecord
from app.models.model_config import (
    AIHistoryEntry,
    ConnectionTestReport,
    ConnectionTestStep,
    ModelCapabilities,
    ModelServerConfig,
    PromptLibrary,
    PromptTemplate,
    default_prompt_library,
)
from app.models.schema import DatasetSchema
from app.settings import Settings
from app.utils.image_utils import encode_image_data_uri
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "AsyncRunner",
    "ParseMode",
    "AnalysisRequest",
    "AnalysisResult",
    "BatchOptions",
    "ModelService",
    "build_history_entry",
    "filter_batch_records",
    "DEFAULT_IMAGE_MAX_EDGE",
    "DEFAULT_CROP_MAX_EDGE",
    "DEFAULT_IMAGE_QUALITY",
]

# ---------------------------------------------------------------------------
# Tunables
#
# These are the fallbacks used when the preference store cannot be read; the
# live values come from ``Settings.vision_max_edge`` / ``vision_jpeg_quality``,
# which the Settings dialog edits.
# ---------------------------------------------------------------------------

#: Longest edge (px) of a full-image payload. 1536 keeps a 4K photo under
#: ~300 kB of base64 while staying above the 1120 px tile size most vision
#: encoders use.
DEFAULT_IMAGE_MAX_EDGE: int = 1536

#: Crops are already zoomed in; upscaling a 200 px box to 1536 wastes tokens.
DEFAULT_CROP_MAX_EDGE: int = 896

DEFAULT_IMAGE_QUALITY: int = 85

#: Padding added around a bounding box when cropping, so the model still sees
#: enough context to judge occlusion and surroundings.
_CROP_PADDING_RATIO: float = 0.15
_CROP_PADDING_MIN_PX: float = 12.0

#: How long ``shutdown()`` waits for in-flight HTTP to unwind before giving up.
_PROVIDER_CLOSE_TIMEOUT: float = 3.0

#: Response schema for the consistency-check template. The annotation schema
#: does not describe ``{"issues": [...]}``, and sending the wrong schema to a
#: grammar-constrained server produces confidently wrong output.
_CONSISTENCY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "object_index": {"type": "integer"},
                    "field": {"type": "string"},
                    "severity": {"type": "string", "enum": ["error", "warning", "info"]},
                    "message": {"type": "string"},
                },
                "required": ["message"],
            },
        }
    },
    "required": ["issues"],
}


# ---------------------------------------------------------------------------
# Background event loop
# ---------------------------------------------------------------------------


def _new_event_loop() -> asyncio.AbstractEventLoop:
    """Create the loop the worker thread will own.

    On Windows the default ``ProactorEventLoop`` keeps overlapped I/O
    structures alive past ``close()``; tearing one down at application exit
    prints "still has pending operation at deallocation, the process may crash"
    and occasionally does exactly that. Nothing here needs the proactor - the
    providers speak plain TCP and never spawn a subprocess - so the selector
    loop is both sufficient and quiet.
    """
    if sys.platform == "win32":
        selector_loop = getattr(asyncio, "SelectorEventLoop", None)
        if selector_loop is not None:
            return selector_loop()
    return asyncio.new_event_loop()


def _drain_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Cancel everything still scheduled and let it unwind before closing.

    Closing a loop with live tasks leaks the httpx transports they hold, which
    on Windows surfaces as ``ResourceWarning`` noise and occasionally a hung
    interpreter exit.
    """
    try:
        pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        shutdown_executor = getattr(loop, "shutdown_default_executor", None)
        if shutdown_executor is not None:
            loop.run_until_complete(shutdown_executor())
    except Exception:  # noqa: BLE001 - teardown must never raise
        logger.debug("Error while draining the background asyncio loop", exc_info=True)


class _LoopThread(QThread):
    """A QThread whose only job is to own one ``asyncio`` event loop."""

    def __init__(self, runner: "AsyncRunner") -> None:
        super().__init__()
        self._runner = runner

    def run(self) -> None:
        loop = _new_event_loop()
        asyncio.set_event_loop(loop)
        self._runner._attach_loop(loop)
        try:
            loop.run_forever()
        except BaseException:  # noqa: BLE001 - a dead loop must be diagnosable
            logger.exception("Background asyncio loop stopped unexpectedly")
        finally:
            self._runner._detach_loop()
            _drain_loop(loop)
            asyncio.set_event_loop(None)
            loop.close()


class AsyncRunner(QObject):
    """Owns a background ``asyncio`` loop for the lifetime of the app.

    Thread-safe: :meth:`submit` and :meth:`call_soon` may be called from any
    thread. The loop itself is never touched from the GUI thread except through
    ``call_soon_threadsafe``.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: _LoopThread | None = None
        self._ready = threading.Event()
        self._lock = threading.RLock()
        self._closed = False

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Start the loop thread. Idempotent.

        Raises:
            RuntimeError: if the runner was already shut down, or the loop
                failed to come up within ten seconds.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "The inference worker has been shut down and cannot be restarted."
                )
            if self._thread is not None and self._thread.isRunning():
                return
            self._ready.clear()
            thread = _LoopThread(self)
            thread.setObjectName("vlm-inference-loop")
            self._thread = thread
            thread.start()
        if not self._ready.wait(10.0):
            raise RuntimeError(
                "The background inference thread did not start within 10 seconds."
            )

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self._loop

    @property
    def is_running(self) -> bool:
        loop = self._loop
        thread = self._thread
        return (
            loop is not None
            and not loop.is_closed()
            and thread is not None
            and thread.isRunning()
        )

    # -- submission ---------------------------------------------------------

    def submit(self, coro: Coroutine[Any, Any, Any]) -> concurrent.futures.Future:
        """Schedule ``coro`` on the background loop.

        The returned :class:`concurrent.futures.Future` is never marked running,
        so ``future.cancel()`` genuinely cancels the underlying task rather than
        merely discarding its result.
        """
        try:
            self.start()
            loop = self._loop
            if loop is None or loop.is_closed():
                raise RuntimeError("The background inference loop is not running.")
            return asyncio.run_coroutine_threadsafe(coro, loop)
        except BaseException:
            coro.close()
            raise

    def call_soon(self, callback: Any, *args: Any) -> bool:
        """Run ``callback`` inside the loop thread. False when the loop is gone."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return False
        try:
            loop.call_soon_threadsafe(callback, *args)
            return True
        except RuntimeError:
            return False

    # -- shutdown -----------------------------------------------------------

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop the loop and join the thread. Safe to call more than once.

        The thread object is kept alive if the join fails, because destroying a
        running QThread makes Qt print "QThread: Destroyed while thread is still
        running" and then abort the process.
        """
        with self._lock:
            self._closed = True
            thread = self._thread
            loop = self._loop
        if thread is None:
            return
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread.wait(max(0, int(timeout * 1000))):
            with self._lock:
                if self._thread is thread:
                    self._thread = None
        else:
            logger.error(
                "Background inference thread did not stop within %.1fs; "
                "keeping it alive to avoid a Qt abort.",
                timeout,
            )

    # -- called from the loop thread ---------------------------------------

    def _attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._ready.set()

    def _detach_loop(self) -> None:
        self._loop = None


# ---------------------------------------------------------------------------
# Request / result records
# ---------------------------------------------------------------------------


class ParseMode(str, Enum):
    """How a model answer should be read back.

    The same transport serves three very different shapes: a list of annotation
    objects, an audit report, and a lump of rewritten prose. Choosing the parser
    up front is what lets the AI panel stage the right kind of review UI.
    """

    ANNOTATIONS = "annotations"
    CONSISTENCY = "consistency"
    TEXT = "text"


@dataclass(slots=True)
class AnalysisRequest:
    """One unit of work handed to the background loop.

    Model objects are deep-copied into this record on the GUI thread, so the
    worker reads a stable snapshot even if the user keeps editing while the
    request is in flight.
    """

    id: str
    image_id: str
    image_name: str
    kind: PromptKind
    template: PromptTemplate
    server: ModelServerConfig
    analysis_mode: AnalysisMode
    annotation_id: str | None = None
    custom_instruction: str = ""
    #: Never logged and never stored in history: a full data URI is megabytes.
    image_data_uri: str | None = field(default=None, repr=False)
    crop_bbox: tuple[float, float, float, float] | None = None

    # -- context the worker needs (beyond the minimum contract) -------------
    schema: DatasetSchema | None = None
    record: ImageRecord | None = None
    annotation: Annotation | None = None
    image_path: Path | None = None
    image_width: int = 0
    image_height: int = 0
    parse_mode: ParseMode = ParseMode.ANNOTATIONS
    text_field: str | None = None
    max_edge: int = DEFAULT_IMAGE_MAX_EDGE
    jpeg_quality: int = DEFAULT_IMAGE_QUALITY
    image_bytes: int = 0
    prompt_chars: int = 0
    batch_id: str | None = None

    @property
    def wants_image(self) -> bool:
        """True when the caller asked for pixels (vision may still be absent)."""
        return self.analysis_mode is AnalysisMode.IMAGE_AND_TEXT

    @property
    def description(self) -> str:
        """Short human label for the status bar and the request list."""
        name = self.image_name or "current image"
        return f"{self.template.name} · {name}"


@dataclass(slots=True)
class AnalysisResult:
    """Outcome of one :class:`AnalysisRequest`, delivered on the GUI thread."""

    request_id: str
    image_id: str
    ok: bool
    analysis_mode: AnalysisMode
    suggestion: Any | None
    raw_text: str = ""
    error: str | None = None
    duration_seconds: float = 0.0
    model_name: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    # -- context the AI panel needs to stage a review ----------------------
    annotation_id: str | None = None
    image_name: str = ""
    template_name: str = ""
    kind: PromptKind = PromptKind.CUSTOM
    parse_mode: ParseMode = ParseMode.ANNOTATIONS
    warnings: list[str] = field(default_factory=list)
    cancelled: bool = False
    text_field: str | None = None
    image_bytes: int = 0
    prompt_chars: int = 0
    batch_id: str | None = None

    # -- typed views over ``suggestion`` -----------------------------------

    @property
    def suggested_annotations(self) -> list[Annotation]:
        """Parsed annotations, or an empty list for non-annotation results."""
        if self.parse_mode is not ParseMode.ANNOTATIONS:
            return []
        annotations = getattr(self.suggestion, "annotations", None)
        return list(annotations) if isinstance(annotations, list) else []

    @property
    def objects_suggested(self) -> int:
        return len(self.suggested_annotations)

    @property
    def issues(self) -> list[dict[str, Any]]:
        """Consistency findings, or an empty list for other result kinds."""
        if self.parse_mode is not ParseMode.CONSISTENCY:
            return []
        return list(self.suggestion) if isinstance(self.suggestion, list) else []

    @property
    def text_updates(self) -> dict[str, str]:
        """``{field: rewritten_text}`` for rewrite/summarise helpers."""
        if self.parse_mode is not ParseMode.TEXT:
            return {}
        return dict(self.suggestion) if isinstance(self.suggestion, dict) else {}

    @property
    def status(self) -> str:
        """Value stored in :class:`AIHistoryEntry.status`."""
        if self.cancelled:
            return "cancelled"
        return "ok" if self.ok else "error"


@dataclass(slots=True)
class BatchOptions:
    """Filtering and pacing for a whole-dataset run."""

    only_unannotated: bool = False
    only_missing_fields: bool = False

    #: "Do not replace human-reviewed values" - on by default, because the most
    #: expensive mistake this application can make is overwriting curated data.
    skip_human_reviewed: bool = True

    concurrency: int = DEFAULT_BATCH_CONCURRENCY
    stop_on_error: bool = False

    @property
    def effective_concurrency(self) -> int:
        return max(1, min(int(self.concurrency), MAX_BATCH_CONCURRENCY))


@dataclass
class _InFlight:
    """Bookkeeping for a queued or running request."""

    request: AnalysisRequest
    future: concurrent.futures.Future | None = None
    task: Any = None  # asyncio.Task, only ever touched from the loop thread
    cancelled: bool = False

    #: Set once a result has been handed to the GUI thread. Cancelling a batch
    #: races the queued delivery, and a request must never be reported twice.
    emitted: bool = False


# ---------------------------------------------------------------------------
# Batch filtering (public so the batch dialog can preview the count)
# ---------------------------------------------------------------------------


def _is_human_reviewed(record: ImageRecord) -> bool:
    """True when a human has explicitly signed off on this image.

    "Reviewed" deliberately means a sign-off - a settled review state, the
    provenance ``reviewed`` flag, or a human correcting an AI suggestion - and
    *not* merely "a human typed this". Counting plain human authorship would
    make a batch run over a hand-annotated dataset silently process nothing,
    which is the single most confusing thing this option could do. Users who
    want to leave every annotated image alone have ``only_unannotated``.

    An image with no annotations is never "reviewed": there is nothing to
    protect, which is what makes this option safe to leave on by default.
    """
    if record.review_state.is_settled:
        return True
    if not record.annotations:
        return False
    return all(
        annotation.review_state.is_settled
        or annotation.provenance.reviewed
        or annotation.provenance.last_modified_by is AuthorKind.AI_THEN_HUMAN
        for annotation in record.annotations
    )


def _missing_field_names(
    schema: DatasetSchema, annotations: Sequence[Annotation]
) -> list[str]:
    """Schema fields that are absent or empty in at least one annotation."""
    missing: list[str] = []
    for definition in schema.fields:
        if definition.type is FieldType.BBOX:
            continue
        for annotation in annotations:
            value = annotation.get_field(definition.name)
            if value is None or value == "" or value == [] or value == {}:
                missing.append(definition.name)
                break
    return missing


def _has_missing_fields(record: ImageRecord, schema: DatasetSchema) -> bool:
    if not record.annotations:
        return True
    return bool(_missing_field_names(schema, record.annotations))


def filter_batch_records(
    records: Iterable[ImageRecord], schema: DatasetSchema, options: BatchOptions
) -> list[ImageRecord]:
    """Apply :class:`BatchOptions` up front, before anything is queued.

    Doing this here (rather than skipping inside the worker) keeps
    ``batchProgress`` totals honest: the progress bar counts only work that will
    actually happen.
    """
    selected: list[ImageRecord] = []
    for record in records:
        if record.load_error:
            continue
        if options.only_unannotated and record.is_annotated:
            continue
        if options.only_missing_fields and not _has_missing_fields(record, schema):
            continue
        if options.skip_human_reviewed and _is_human_reviewed(record):
            continue
        selected.append(record)
    return selected


# ---------------------------------------------------------------------------
# AI history
# ---------------------------------------------------------------------------


def build_history_entry(
    request: AnalysisRequest, result: AnalysisResult
) -> AIHistoryEntry:
    """Summarise one request/response pair for the history table.

    Deliberately records *sizes and names only*: no data URI, no rendered
    prompt, no response body. The history is serialised into the project file
    and shared with collaborators.
    """
    return AIHistoryEntry(
        image_name=request.image_name,
        image_id=request.image_id,
        model_name=result.model_name or request.server.model_id or request.server.name,
        template_name=request.template.name,
        analysis_mode=result.analysis_mode,
        duration_seconds=round(result.duration_seconds, 3),
        status=result.status,
        objects_suggested=result.objects_suggested,
        error=result.error,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _config_fingerprint(config: ModelServerConfig) -> tuple[Any, ...]:
    """Everything that invalidates a cached provider/HTTP client.

    The sampling knobs belong here as much as the address does: a provider
    keeps its own copy of the config and reads ``temperature``/``max_tokens``/
    ``extra_body`` from it while building every payload. Leaving them out would
    pin a cached provider to the values the preset had when it was first used,
    so "raise Max tokens" - the fix this very module suggests for a truncated
    or empty answer - would do nothing until the next restart.
    """
    return (
        config.base_url,
        config.api_type,
        config.api_key,
        config.model_id,
        config.timeout_seconds,
        config.verify_tls,
        config.force_vision,
        config.temperature,
        config.max_tokens,
        config.extra_body,
    )


def _crop_box(
    annotation: Annotation, width: int, height: int
) -> tuple[float, float, float, float] | None:
    """Padded crop around an annotation's box, clamped to the image."""
    box = annotation.bbox
    if box is None:
        return None
    pad = max(_CROP_PADDING_MIN_PX, max(box.width, box.height) * _CROP_PADDING_RATIO)
    x1 = box.x1 - pad
    y1 = box.y1 - pad
    x2 = box.x2 + pad
    y2 = box.y2 + pad
    if width > 0:
        x1 = max(0.0, x1)
        x2 = min(float(width), x2)
    else:
        x1 = max(0.0, x1)
    if height > 0:
        y1 = max(0.0, y1)
        y2 = min(float(height), y2)
    else:
        y1 = max(0.0, y1)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return (x1, y1, x2, y2)


def _failed_report(config: ModelServerConfig, message: str) -> ConnectionTestReport:
    """A report object for a failure that happened before the provider ran."""
    return ConnectionTestReport(
        server_name=config.name,
        base_url=config.base_url,
        steps=[ConnectionTestStep(name="Start connection test", ok=False, detail=message)],
        capabilities=ModelCapabilities.disconnected(message),
    )


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------


class ModelService(QObject):
    """Async inference, cancellation and batch queueing for the GUI.

    All public signals are emitted on the thread that owns this object (the GUI
    thread); worker results are marshalled across with queued private signals.
    """

    capabilitiesChanged = pyqtSignal(str, object)   # server_id, ModelCapabilities
    connectionTested = pyqtSignal(str, object)      # server_id, ConnectionTestReport
    requestStarted = pyqtSignal(str, str)           # request_id, description
    requestFinished = pyqtSignal(object)            # AnalysisResult
    requestFailed = pyqtSignal(str, str)            # request_id, message (not on cancel)
    batchProgress = pyqtSignal(int, int, str)       # done, total, current image
    batchFinished = pyqtSignal(int, int)            # succeeded, failed
    busyChanged = pyqtSignal(bool)

    # -- private marshalling signals (worker thread -> GUI thread) ---------
    _resultReady = pyqtSignal(object)
    _capabilityReady = pyqtSignal(str, object)
    _connectionReady = pyqtSignal(str, object)
    _startedReady = pyqtSignal(str, str)
    _batchProgressReady = pyqtSignal(int, int, str)
    _batchDoneReady = pyqtSignal(int, int)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        runner: AsyncRunner | None = None,
        settings: Settings | None = None,
    ) -> None:
        super().__init__(parent)
        self._runner = runner if runner is not None else AsyncRunner(self)
        self._lock = threading.RLock()
        #: Resolved lazily: constructing one touches QSettings, and a service
        #: that never runs a request should never write to the registry.
        self._settings: Settings | None = settings

        self._active_server: ModelServerConfig | None = None
        self._library: PromptLibrary = default_prompt_library()

        self._providers: dict[str, tuple[tuple[Any, ...], InferenceProvider]] = {}
        self._provider_lock = asyncio.Lock()
        self._capabilities: dict[str, ModelCapabilities] = {}

        self._pending: dict[str, _InFlight] = {}
        self._busy = False

        self._batch_future: concurrent.futures.Future | None = None
        self._batch_task: Any = None
        self._batch_total = 0
        self._batch_active = False

        self._shutting_down = False

        queued = Qt.ConnectionType.QueuedConnection
        self._resultReady.connect(self._on_result_ready, queued)
        self._capabilityReady.connect(self._on_capability_ready, queued)
        self._connectionReady.connect(self._on_connection_ready, queued)
        self._startedReady.connect(self._on_started_ready, queued)
        self._batchProgressReady.connect(self._on_batch_progress_ready, queued)
        self._batchDoneReady.connect(self._on_batch_done_ready, queued)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def active_server(self) -> ModelServerConfig | None:
        """The server new requests are sent to, or ``None`` when unconfigured."""
        return self._active_server

    def set_active_server(self, config: ModelServerConfig | None) -> None:
        """Point the service at a server preset.

        A changed address/key/timeout invalidates the cached provider lazily on
        next use, so switching servers never blocks the GUI thread on a socket.
        """
        self._active_server = config
        if config is not None:
            logger.info("Active inference server: %s", config.describe())

    @property
    def prompt_library(self) -> PromptLibrary:
        return self._library

    def set_prompt_library(self, library: PromptLibrary | None) -> None:
        """Install the project's editable prompt templates."""
        self._library = library if library is not None else default_prompt_library()

    def capabilities(self, server_id: str | None = None) -> ModelCapabilities | None:
        """Last known capabilities for a server (the active one by default)."""
        key = server_id or (self._active_server.id if self._active_server else None)
        if not key:
            return None
        with self._lock:
            return self._capabilities.get(key)

    def template_for(self, kind: PromptKind) -> PromptTemplate | None:
        """The project's template for ``kind``, falling back to the built-in."""
        template = self._library.for_kind(kind)
        if template is not None:
            return template
        return default_prompt_library().for_kind(kind)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return bool(self._pending) or self._batch_active

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def batch_total(self) -> int:
        """Number of images queued by the current (or last) batch run."""
        return self._batch_total

    @property
    def batch_active(self) -> bool:
        return self._batch_active

    # ------------------------------------------------------------------
    # Connection / capabilities
    # ------------------------------------------------------------------

    def test_connection(self, config: ModelServerConfig) -> None:
        """Run the full probe ladder; emits :attr:`connectionTested`."""
        snapshot = config.model_copy(deep=True)
        try:
            self._runner.submit(self._test_connection_task(snapshot))
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.error("Could not start connection test: %s", exc)
            self._connectionReady.emit(snapshot.id, _failed_report(snapshot, str(exc)))

    def detect_capabilities(
        self, config: ModelServerConfig, force: bool = False
    ) -> None:
        """Probe (or re-probe) what a server can do; emits ``capabilitiesChanged``.

        A cached answer is re-emitted synchronously so a freshly opened panel
        fills in without another round trip.
        """
        if not force:
            cached = self.capabilities(config.id)
            if cached is not None:
                self.capabilitiesChanged.emit(config.id, cached)
                return
        snapshot = config.model_copy(deep=True)
        try:
            self._runner.submit(self._detect_capabilities_task(snapshot, force))
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not start capability detection: %s", exc)
            caps = ModelCapabilities.disconnected(str(exc))
            self._capabilityReady.emit(snapshot.id, caps)

    # ------------------------------------------------------------------
    # Single requests
    # ------------------------------------------------------------------

    def analyze_image(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        template: PromptTemplate,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
        crop_to_bbox: bool = False,
    ) -> str:
        """Analyse an image, falling back to text-only when vision is absent.

        Returns the request id immediately; the image is read and encoded on the
        worker thread. The result carries the mode that was actually used, so
        the UI can label a downgraded run "TEXT-ONLY ANALYSIS".
        """
        return self._start(
            record,
            schema,
            template,
            annotation=annotation,
            custom_instruction=custom_instruction,
            wants_image=True,
            crop_to_bbox=crop_to_bbox,
            parse_mode=ParseMode.ANNOTATIONS,
        )

    def analyze_text(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        template: PromptTemplate,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
    ) -> str:
        """Analyse the annotation JSON only; no pixels are ever sent."""
        return self._start(
            record,
            schema,
            template,
            annotation=annotation,
            custom_instruction=custom_instruction,
            wants_image=False,
            parse_mode=ParseMode.ANNOTATIONS,
        )

    # ------------------------------------------------------------------
    # AI panel convenience wrappers
    # ------------------------------------------------------------------

    def improve_analysis(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        field_name: str = "analysis",
        custom_instruction: str = "",
    ) -> str:
        """Tighten the free-text reasoning without inventing new claims."""
        instruction = (
            f"Rewrite the '{field_name}' text so it is clearer, more specific and "
            f"free of filler. Preserve every factual claim it already makes, do "
            f"not add observations that are not already present, and do not "
            f"contradict the structured fields. Return the rewritten value as "
            f'{{"{field_name}": "..."}}.'
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.REASONING_IMPROVEMENT),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=False,
            parse_mode=ParseMode.TEXT,
            text_field=field_name,
        )

    def normalize_json(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
    ) -> str:
        """Re-shape an annotation onto the schema without changing its meaning."""
        instruction = (
            "Normalise the annotation to the schema above: correct value types, "
            "map free-text values onto the allowed choices where an obvious "
            "match exists, and drop keys whose value is empty. Do not change any "
            "factual content, do not remove keys the schema does not mention, "
            "and do not alter the bbox."
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.CUSTOM),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=False,
            parse_mode=ParseMode.ANNOTATIONS,
        )

    def check_consistency(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
    ) -> str:
        """Audit an annotation for internal contradictions (text-only)."""
        instruction = (
            "Report only contradictions you can demonstrate from the values "
            "shown: a field that disagrees with the free-text reasoning, a score "
            "that disagrees with a label, or a required field left empty. Report "
            "an empty issues list when the annotation is coherent."
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.CONSISTENCY_CHECK),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=False,
            parse_mode=ParseMode.CONSISTENCY,
        )

    def suggest_metadata(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
    ) -> str:
        """Fill empty fields, looking at the image when the server can."""
        annotations = [annotation] if annotation is not None else record.annotations
        missing = _missing_field_names(schema, annotations) if annotations else []
        listed = ", ".join(missing) if missing else "any field that is still empty"
        instruction = (
            f"Fill in only these currently empty fields: {listed}. Leave every "
            f"populated field exactly as it is, and keep the bbox unchanged."
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.METADATA_COMPLETION),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=True,
            parse_mode=ParseMode.ANNOTATIONS,
        )

    def rewrite_description(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        field_name: str = "description",
        tone: str = "neutral and factual",
        custom_instruction: str = "",
    ) -> str:
        """Rewrite one prose field in a requested tone, preserving its content."""
        instruction = (
            f"Rewrite the '{field_name}' field in a {tone} register suitable for "
            f"a training caption. Keep every fact, drop hedging and repetition, "
            f'and return {{"{field_name}": "..."}} only.'
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.REASONING_IMPROVEMENT),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=False,
            parse_mode=ParseMode.TEXT,
            text_field=field_name,
        )

    def validate_reasoning(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
    ) -> str:
        """Check the reasoning against the pixels (or, if no vision, the fields)."""
        instruction = (
            "Check whether the free-text reasoning is actually supported. Flag "
            "every claim that the image or the structured fields do not back up, "
            "and flag structured fields the reasoning contradicts. If no image "
            "was supplied, say so in the message rather than pretending to have "
            "seen one."
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.CONSISTENCY_CHECK),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=True,
            parse_mode=ParseMode.CONSISTENCY,
        )

    def summarize_annotation(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        field_name: str = "summary",
        max_sentences: int = 2,
        custom_instruction: str = "",
    ) -> str:
        """Condense an annotation into a short caption-style summary."""
        instruction = (
            f"Summarise the annotation below in at most {max_sentences} "
            f"sentence(s), using only information already present in it. Return "
            f'{{"{field_name}": "..."}} and nothing else.'
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.CUSTOM),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=False,
            parse_mode=ParseMode.TEXT,
            text_field=field_name,
        )

    def generate_missing_fields(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        annotation: Annotation | None = None,
        custom_instruction: str = "",
    ) -> str:
        """Complete required fields that are still empty, image included if possible."""
        annotations = [annotation] if annotation is not None else record.annotations
        missing = _missing_field_names(schema, annotations) if annotations else []
        required = [
            name
            for name in missing
            if (definition := schema.get(name)) is not None and definition.required
        ]
        target = required or missing
        listed = ", ".join(target) if target else "any required field that is empty"
        instruction = (
            f"These fields are required by the schema but are still empty: "
            f"{listed}. Provide a value for each of them. Where the evidence is "
            f"insufficient, use the schema's unknown/uncertain option rather "
            f"than guessing. Change nothing else."
        )
        return self._start(
            record,
            schema,
            self.template_for(PromptKind.METADATA_COMPLETION),
            annotation=annotation,
            custom_instruction=_join_instructions(instruction, custom_instruction),
            wants_image=True,
            parse_mode=ParseMode.ANNOTATIONS,
        )

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel(self, request_id: str) -> bool:
        """Cancel one in-flight request. Returns False if it is already done.

        Both handles are used: cancelling the ``concurrent.futures`` future
        stops a request that has not started yet, and cancelling the asyncio
        task aborts one that is already waiting on the socket.
        """
        with self._lock:
            inflight = self._pending.get(request_id)
            if inflight is None:
                return False
            inflight.cancelled = True
            future = inflight.future
            task = inflight.task
        if future is not None:
            future.cancel()
        if task is not None:
            self._runner.call_soon(task.cancel)
        return True

    def cancel_all(self) -> int:
        """Cancel every request and any running batch. Returns how many."""
        self.cancel_batch()
        with self._lock:
            request_ids = list(self._pending)
        cancelled = 0
        for request_id in request_ids:
            if self.cancel(request_id):
                cancelled += 1
        return cancelled

    def cancel_batch(self) -> bool:
        """Stop a batch run; queued items are reported as cancelled."""
        future = self._batch_future
        task = self._batch_task
        if future is None and task is None:
            return False
        if future is not None:
            future.cancel()
        if task is not None:
            self._runner.call_soon(task.cancel)
        return True

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def start_batch(
        self,
        records: Sequence[ImageRecord],
        schema: DatasetSchema,
        template: PromptTemplate | None,
        options: BatchOptions | None = None,
    ) -> None:
        """Queue a whole-dataset run.

        Filtering happens here, so ``batchProgress`` totals reflect real work.
        Results arrive one at a time through :attr:`requestFinished` for the UI
        to stage into its diff/preview flow; nothing is applied automatically.
        """
        if self._batch_active:
            logger.warning("A batch is already running; ignoring the new request.")
            return

        opts = options if options is not None else BatchOptions()
        server = self._active_server
        if server is None:
            self._fail_later(new_id(), _NO_SERVER_MESSAGE)
            self.batchFinished.emit(0, 0)
            return
        if template is None:
            self._fail_later(new_id(), _NO_TEMPLATE_MESSAGE)
            self.batchFinished.emit(0, 0)
            return

        selected = filter_batch_records(records, schema, opts)
        if not selected:
            self._batch_total = 0
            self.batchProgress.emit(0, 0, "")
            self.batchFinished.emit(0, 0)
            return

        batch_id = new_id()
        schema_snapshot = schema.model_copy(deep=True)
        template_snapshot = template.model_copy(deep=True)
        server_snapshot = server.model_copy(deep=True)
        wants_image = bool(template_snapshot.requires_vision)

        requests: list[AnalysisRequest] = []
        for record in selected:
            requests.append(
                self._make_request(
                    record=record,
                    schema=schema_snapshot,
                    template=template_snapshot,
                    server=server_snapshot,
                    annotation=None,
                    custom_instruction="",
                    wants_image=wants_image,
                    crop_to_bbox=False,
                    parse_mode=ParseMode.ANNOTATIONS,
                    text_field=None,
                    batch_id=batch_id,
                )
            )

        with self._lock:
            for request in requests:
                self._pending[request.id] = _InFlight(request=request)
            self._batch_total = len(requests)
            self._batch_active = True

        self._sync_busy()
        self.batchProgress.emit(0, len(requests), requests[0].image_name)

        try:
            self._batch_future = self._runner.submit(self._batch_task_coro(requests, opts))
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.error("Could not start batch run: %s", exc)
            with self._lock:
                for request in requests:
                    self._pending.pop(request.id, None)
                self._batch_active = False
                self._batch_future = None
            self._sync_busy()
            self.requestFailed.emit(batch_id, f"Could not start the batch run: {exc}")
            self.batchFinished.emit(0, len(requests))

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self, timeout: float = 5.0) -> None:
        """Cancel everything, close the providers and stop the loop thread.

        The main window calls this from ``closeEvent``; it must leave no running
        QThread behind for Qt to complain about.
        """
        if self._shutting_down:
            return
        self._shutting_down = True
        try:
            self.cancel_all()
        except Exception:  # noqa: BLE001
            logger.debug("Error while cancelling requests during shutdown", exc_info=True)

        if self._runner.is_running:
            try:
                future = self._runner.submit(self._close_providers())
                future.result(timeout=min(timeout, _PROVIDER_CLOSE_TIMEOUT))
            except concurrent.futures.TimeoutError:
                logger.warning("Timed out closing inference connections; continuing.")
            except Exception:  # noqa: BLE001 - shutdown must not raise
                logger.debug("Error while closing inference providers", exc_info=True)

        self._runner.shutdown(timeout)
        with self._lock:
            self._pending.clear()
            self._batch_active = False
        self._batch_future = None
        self._batch_task = None
        # Queued results can no longer arrive, so clear any busy indicator the
        # UI is still showing rather than leaving a spinner up until exit.
        self._sync_busy()

    # ==================================================================
    # Internals - GUI thread
    # ==================================================================

    def _start(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        template: PromptTemplate | None,
        *,
        annotation: Annotation | None,
        custom_instruction: str,
        wants_image: bool,
        parse_mode: ParseMode,
        crop_to_bbox: bool = False,
        text_field: str | None = None,
    ) -> str:
        """Snapshot the inputs, queue the coroutine and return the request id."""
        request_id = new_id()

        server = self._active_server
        if server is None:
            self._fail_later(request_id, _NO_SERVER_MESSAGE, image_id=record.id)
            return request_id
        if template is None:
            self._fail_later(request_id, _NO_TEMPLATE_MESSAGE, image_id=record.id)
            return request_id

        request = self._make_request(
            record=record,
            schema=schema.model_copy(deep=True),
            template=template.model_copy(deep=True),
            server=server.model_copy(deep=True),
            annotation=annotation,
            custom_instruction=custom_instruction,
            wants_image=wants_image,
            crop_to_bbox=crop_to_bbox,
            parse_mode=parse_mode,
            text_field=text_field,
            request_id=request_id,
        )

        with self._lock:
            self._pending[request.id] = _InFlight(request=request)
        self._sync_busy()
        self.requestStarted.emit(request.id, request.description)

        try:
            future = self._runner.submit(self._analysis_entry(request))
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.error("Could not queue inference request: %s", exc)
            with self._lock:
                self._pending.pop(request.id, None)
            self._sync_busy()
            self._fail_later(
                request.id,
                f"Could not start the request: {exc}",
                image_id=record.id,
                request=request,
            )
            return request.id

        with self._lock:
            inflight = self._pending.get(request.id)
            if inflight is not None:
                inflight.future = future
                if inflight.cancelled:
                    future.cancel()
        return request.id

    def _image_limits(self) -> tuple[int, int]:
        """``(max_edge, jpeg_quality)`` for the next image payload.

        Read per request rather than cached, so the Settings dialog's vision
        payload spinboxes take effect on the next analysis instead of after a
        restart. Falls back to the module defaults if the store is unreadable -
        an unwritable registry hive must not stop an analysis.
        """
        settings = self._settings
        if settings is None:
            try:
                settings = Settings.instance()
            except Exception:  # noqa: BLE001 - preferences are never load-bearing
                logger.debug("Could not open the settings store", exc_info=True)
                return DEFAULT_IMAGE_MAX_EDGE, DEFAULT_IMAGE_QUALITY
            self._settings = settings
        try:
            return int(settings.vision_max_edge), int(settings.vision_jpeg_quality)
        except Exception:  # noqa: BLE001
            logger.debug("Could not read the vision payload settings", exc_info=True)
            return DEFAULT_IMAGE_MAX_EDGE, DEFAULT_IMAGE_QUALITY

    def _make_request(
        self,
        *,
        record: ImageRecord,
        schema: DatasetSchema,
        template: PromptTemplate,
        server: ModelServerConfig,
        annotation: Annotation | None,
        custom_instruction: str,
        wants_image: bool,
        crop_to_bbox: bool,
        parse_mode: ParseMode,
        text_field: str | None,
        request_id: str | None = None,
        batch_id: str | None = None,
    ) -> AnalysisRequest:
        """Deep-copy the model objects the worker will read."""
        record_snapshot = record.model_copy(deep=True)
        annotation_snapshot = (
            annotation.model_copy(deep=True) if annotation is not None else None
        )

        crop: tuple[float, float, float, float] | None = None
        if crop_to_bbox and annotation_snapshot is not None:
            crop = _crop_box(annotation_snapshot, record.width, record.height)

        max_edge, jpeg_quality = self._image_limits()
        if crop:
            # A crop is already zoomed in, so never upscale it past the crop
            # budget - but still honour a user who has capped payloads lower.
            max_edge = min(DEFAULT_CROP_MAX_EDGE, max_edge)

        return AnalysisRequest(
            id=request_id or new_id(),
            image_id=record.id,
            image_name=record.file_name,
            kind=template.kind,
            template=template,
            server=server,
            analysis_mode=(
                AnalysisMode.IMAGE_AND_TEXT if wants_image else AnalysisMode.TEXT_ONLY
            ),
            annotation_id=annotation_snapshot.id if annotation_snapshot else None,
            custom_instruction=custom_instruction,
            crop_bbox=crop,
            schema=schema,
            record=record_snapshot,
            annotation=annotation_snapshot,
            image_path=record.file_path,
            image_width=record.width,
            image_height=record.height,
            parse_mode=parse_mode,
            text_field=text_field,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            batch_id=batch_id,
        )

    def _fail_later(
        self,
        request_id: str,
        message: str,
        *,
        image_id: str = "",
        request: AnalysisRequest | None = None,
    ) -> None:
        """Report a pre-flight failure on the next event-loop turn.

        Deferring means a caller that connects its slots right after calling
        ``analyze_image`` still sees the failure.
        """
        result = AnalysisResult(
            request_id=request_id,
            image_id=image_id or (request.image_id if request else ""),
            ok=False,
            analysis_mode=(
                request.analysis_mode if request else AnalysisMode.TEXT_ONLY
            ),
            suggestion=None,
            error=message,
            image_name=request.image_name if request else "",
            template_name=request.template.name if request else "",
            kind=request.kind if request else PromptKind.CUSTOM,
            parse_mode=request.parse_mode if request else ParseMode.ANNOTATIONS,
            batch_id=request.batch_id if request else None,
        )
        QTimer.singleShot(0, lambda: self._deliver_result(result))

    def _sync_busy(self) -> None:
        with self._lock:
            busy = bool(self._pending) or self._batch_active
        if busy != self._busy:
            self._busy = busy
            self.busyChanged.emit(busy)

    def _deliver_result(self, result: AnalysisResult) -> None:
        """Single exit point for every finished request (GUI thread)."""
        with self._lock:
            self._pending.pop(result.request_id, None)
        self._sync_busy()
        if not result.ok and result.error and not result.cancelled:
            # A cancellation is not a failure. Cancelling a 200-image batch
            # would otherwise fire 200 "Analysis failed" alerts for something
            # the user just asked for; ``requestFinished`` still carries the
            # ``cancelled`` flag for anything that needs to know.
            self.requestFailed.emit(result.request_id, result.error)
        self.requestFinished.emit(result)

    # -- queued slots ---------------------------------------------------

    @pyqtSlot(object)
    def _on_result_ready(self, result: Any) -> None:
        try:
            if isinstance(result, AnalysisResult):
                self._deliver_result(result)
        except Exception:  # noqa: BLE001 - a slot must never raise
            logger.exception("Failed to deliver an inference result")

    @pyqtSlot(str, object)
    def _on_capability_ready(self, server_id: str, capabilities: Any) -> None:
        try:
            if isinstance(capabilities, ModelCapabilities):
                self.capabilitiesChanged.emit(server_id, capabilities)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to publish capabilities for %s", server_id)

    @pyqtSlot(str, object)
    def _on_connection_ready(self, server_id: str, report: Any) -> None:
        try:
            if isinstance(report, ConnectionTestReport):
                self._store_capabilities(server_id, report.capabilities, emit=False)
                self.connectionTested.emit(server_id, report)
                self.capabilitiesChanged.emit(server_id, report.capabilities)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to publish a connection report for %s", server_id)

    @pyqtSlot(str, str)
    def _on_started_ready(self, request_id: str, description: str) -> None:
        self.requestStarted.emit(request_id, description)

    @pyqtSlot(int, int, str)
    def _on_batch_progress_ready(self, done: int, total: int, image_name: str) -> None:
        self.batchProgress.emit(done, total, image_name)

    @pyqtSlot(int, int)
    def _on_batch_done_ready(self, succeeded: int, failed: int) -> None:
        with self._lock:
            self._batch_active = False
        self._batch_future = None
        self._batch_task = None
        self._sync_busy()
        self.batchFinished.emit(succeeded, failed)

    # ==================================================================
    # Internals - loop thread
    # ==================================================================

    def _store_capabilities(
        self, server_id: str, capabilities: ModelCapabilities, *, emit: bool = True
    ) -> None:
        """Cache a probe result; safe from either thread."""
        with self._lock:
            self._capabilities[server_id] = capabilities
        if emit:
            self._capabilityReady.emit(server_id, capabilities)

    def _emit_result(self, result: AnalysisResult) -> None:
        """Hand one result to the GUI thread, at most once per request.

        Cancelling a batch can reach the same request from two directions - the
        item's own ``CancelledError`` and the batch's cleanup sweep - because
        the pending set is only pruned once the queued signal lands.
        """
        with self._lock:
            inflight = self._pending.get(result.request_id)
            if inflight is not None:
                if inflight.emitted:
                    return
                inflight.emitted = True
        self._resultReady.emit(result)

    def _register_task(self, request_id: str, task: Any) -> bool:
        """Attach the running asyncio task so ``cancel`` can reach it.

        Returns False when the request was cancelled while it sat in the queue.
        """
        with self._lock:
            inflight = self._pending.get(request_id)
            if inflight is None:
                return False
            inflight.task = task
            return not inflight.cancelled

    async def _provider_for(self, config: ModelServerConfig) -> InferenceProvider:
        """Cached provider per server id, rebuilt when the config changes.

        Reusing the provider is what keeps the httpx connection pool (and the
        capability cache inside it) alive between requests.
        """
        fingerprint = _config_fingerprint(config)
        async with self._provider_lock:
            entry = self._providers.get(config.id)
            if entry is not None and entry[0] == fingerprint:
                return entry[1]
            if entry is not None:
                await self._close_provider(entry[1])
                # The cached probe describes the preset as it was *before* this
                # edit. Keeping it would let a stale "vision: yes" send pixels
                # to an address that no longer accepts them, so the next
                # request re-probes instead.
                with self._lock:
                    self._capabilities.pop(config.id, None)
            provider = create_provider(config)
            self._providers[config.id] = (fingerprint, provider)
            return provider

    async def _close_provider(self, provider: InferenceProvider) -> None:
        try:
            await provider.aclose()
        except Exception:  # noqa: BLE001 - closing must never raise
            logger.debug("Error while closing provider %s", provider.name, exc_info=True)

    async def _close_providers(self) -> None:
        async with self._provider_lock:
            providers = [entry[1] for entry in self._providers.values()]
            self._providers.clear()
        for provider in providers:
            await self._close_provider(provider)

    async def _test_connection_task(self, config: ModelServerConfig) -> None:
        try:
            provider = await self._provider_for(config)
            report = await provider.test_connection()
        except InferenceError as exc:
            report = _failed_report(config, str(exc))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the test button never throws
            logger.debug("Connection test failed for %s", config.name, exc_info=True)
            report = _failed_report(config, f"Connection test failed: {exc}")
        self._connectionReady.emit(config.id, report)

    async def _detect_capabilities_task(
        self, config: ModelServerConfig, force: bool
    ) -> None:
        try:
            provider = await self._provider_for(config)
            capabilities = await provider.get_capabilities(force=force)
        except InferenceError as exc:
            capabilities = ModelCapabilities.disconnected(str(exc))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Capability probe failed for %s", config.name, exc_info=True)
            capabilities = ModelCapabilities.disconnected(
                f"Could not probe '{config.name}': {exc}"
            )
        self._store_capabilities(config.id, capabilities)

    async def _analysis_entry(self, request: AnalysisRequest) -> AnalysisResult:
        """Task wrapper: tracks the task, emits exactly one result."""
        task = asyncio.current_task()
        if not self._register_task(request.id, task):
            result = _cancelled_result(request, 0.0)
            self._emit_result(result)
            return result

        started = time.perf_counter()
        try:
            result = await self._run_analysis(request)
        except asyncio.CancelledError:
            self._emit_result(_cancelled_result(request, time.perf_counter() - started))
            raise
        except InferenceError as exc:
            result = _error_result(request, str(exc), time.perf_counter() - started)
        except OSError as exc:
            result = _error_result(
                request,
                f"Could not read '{request.image_name}': {exc}",
                time.perf_counter() - started,
            )
        except Exception as exc:  # noqa: BLE001 - one bad request must not kill the loop
            logger.exception("Inference request failed for %s", request.image_name)
            result = _error_result(
                request,
                f"Unexpected failure while analysing '{request.image_name}': {exc}",
                time.perf_counter() - started,
            )
        self._emit_result(result)
        return result

    async def _run_analysis(self, request: AnalysisRequest) -> AnalysisResult:
        """The actual pipeline: capabilities -> encode -> render -> call -> parse."""
        started = time.perf_counter()
        provider = await self._provider_for(request.server)
        mode = await self._resolve_mode(provider, request)

        image_data_uri: str | None = None
        if mode is AnalysisMode.IMAGE_AND_TEXT:
            image_data_uri = await self._encode_image(request)
            request.image_data_uri = image_data_uri

        schema = request.schema
        record = request.record
        if schema is None or record is None:  # pragma: no cover - guarded by _start
            raise InferenceError(
                "The request is missing its dataset schema or image record."
            )

        variables = build_prompt_variables(
            schema, record, request.annotation, request.custom_instruction
        )
        system, user = request.template.render(variables)
        request.prompt_chars = len(system) + len(user)
        json_schema = self._json_schema_for(request, schema)

        if mode is AnalysisMode.IMAGE_AND_TEXT and image_data_uri:
            response = await provider.analyze_image(
                system, user, image_data_uri, json_schema=json_schema
            )
        else:
            mode = AnalysisMode.TEXT_ONLY
            response = await provider.analyze_text(system, user, json_schema=json_schema)

        elapsed = time.perf_counter() - started
        return self._parse_response(request, response, mode, elapsed)

    async def _resolve_mode(
        self, provider: InferenceProvider, request: AnalysisRequest
    ) -> AnalysisMode:
        """Decide between image+text and text-only for this request.

        Auto-fallback lives here rather than in the UI so that every entry point
        - button, keyboard shortcut, batch run - degrades the same way.
        """
        if not request.wants_image:
            return AnalysisMode.TEXT_ONLY
        if request.image_path is None:
            return AnalysisMode.TEXT_ONLY

        capabilities = self.capabilities(request.server.id)
        if capabilities is None or not capabilities.connected:
            capabilities = await provider.get_capabilities()
            self._store_capabilities(request.server.id, capabilities)

        if capabilities.supports_vision:
            return AnalysisMode.IMAGE_AND_TEXT

        logger.info(
            "Vision unavailable on '%s'; falling back to text-only for %s",
            request.server.name,
            request.image_name,
        )
        return AnalysisMode.TEXT_ONLY

    async def _encode_image(self, request: AnalysisRequest) -> str:
        """Read and JPEG-encode the image in the loop's executor.

        Decoding a 40-megapixel scan takes seconds; doing it inside the
        coroutine would stall every other queued request on the same loop.
        """
        path = request.image_path
        if path is None:
            raise InferenceError("This image record has no file path.")

        loop = asyncio.get_running_loop()

        def encode() -> tuple[str, int]:
            return encode_image_data_uri(
                path,
                max_edge=request.max_edge,
                quality=request.jpeg_quality,
                crop=request.crop_bbox,
            )

        try:
            data_uri, byte_length = await loop.run_in_executor(None, encode)
        except FileNotFoundError as exc:
            raise InferenceError(
                f"Image file not found: {path}. It may have been moved or renamed "
                f"since it was imported."
            ) from exc
        except OSError as exc:
            raise InferenceError(
                f"Could not read '{request.image_name}': {exc}. The file may be "
                f"corrupt or in an unsupported format."
            ) from exc
        request.image_bytes = byte_length
        return data_uri

    def _json_schema_for(
        self, request: AnalysisRequest, schema: DatasetSchema
    ) -> dict[str, Any] | None:
        """Response schema matching the parser that will read the answer."""
        if request.parse_mode is ParseMode.CONSISTENCY:
            return _CONSISTENCY_JSON_SCHEMA if request.template.expects_json else None
        if request.parse_mode is ParseMode.TEXT:
            # Prose is an acceptable answer here; constraining it to the
            # annotation schema makes servers emit empty objects instead.
            return None
        return schema.response_json_schema() if request.template.expects_json else None

    def _parse_response(
        self,
        request: AnalysisRequest,
        response: InferenceResponse,
        mode: AnalysisMode,
        elapsed: float,
    ) -> AnalysisResult:
        """Turn a raw completion into a typed, reviewable result."""
        model_name = response.model or request.server.model_id or request.server.name
        duration = response.duration_seconds or elapsed
        warnings: list[str] = []
        if response.truncated:
            warnings.append(
                "The model stopped at its token limit; the answer is probably "
                "incomplete. Raise 'Max tokens' in the server settings."
            )

        suggestion: Any
        ok: bool
        error: str | None = None

        if request.parse_mode is ParseMode.ANNOTATIONS:
            parsed: ParsedSuggestion = parse_annotation_response(
                response.text,
                request.schema,  # type: ignore[arg-type] - validated in _run_analysis
                image_width=request.image_width,
                image_height=request.image_height,
                model_name=model_name,
            )
            suggestion = parsed
            ok = bool(parsed.ok)
            warnings.extend(parsed.warnings)
            if not ok:
                error = (
                    "; ".join(parsed.warnings)
                    or "The model's answer could not be read as annotation JSON."
                )
        elif request.parse_mode is ParseMode.CONSISTENCY:
            suggestion = parse_consistency_response(response.text)
            ok = True
        else:
            field_name = request.text_field or "text"
            suggestion = parse_text_improvement(response.text, field_name)
            ok = bool(suggestion)
            if not ok:
                error = "The model returned no text to apply."

        if response.is_empty and not ok and error is None:
            error = (
                f"'{model_name}' returned an empty answer. Try raising 'Max tokens' "
                f"or simplifying the prompt."
            )

        return AnalysisResult(
            request_id=request.id,
            image_id=request.image_id,
            ok=ok,
            analysis_mode=mode,
            suggestion=suggestion,
            raw_text=response.text,
            error=error,
            duration_seconds=duration,
            model_name=model_name,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            annotation_id=request.annotation_id,
            image_name=request.image_name,
            template_name=request.template.name,
            kind=request.kind,
            parse_mode=request.parse_mode,
            warnings=warnings,
            text_field=request.text_field,
            image_bytes=request.image_bytes,
            prompt_chars=request.prompt_chars,
            batch_id=request.batch_id,
        )

    # -- batch coroutine ------------------------------------------------

    async def _batch_task_coro(
        self, requests: list[AnalysisRequest], options: BatchOptions
    ) -> None:
        """Run the queued requests, honouring concurrency and stop-on-error."""
        self._batch_task = asyncio.current_task()
        total = len(requests)
        semaphore = asyncio.Semaphore(options.effective_concurrency)
        completed = 0
        succeeded = 0
        failed = 0
        stopped = False

        #: Requests that reached ``_analysis_entry`` and therefore already have
        #: exactly one result on its way to the GUI thread. The pending set
        #: cannot answer this: it is pruned by the queued delivery slot, so a
        #: request that finished normally is gone from it by the time the
        #: cleanup sweep below runs.
        handled: set[str] = set()

        async def run_one(request: AnalysisRequest) -> None:
            nonlocal completed, succeeded, failed, stopped
            async with semaphore:
                if stopped:
                    return
                self._batchProgressReady.emit(completed, total, request.image_name)
                self._startedReady.emit(request.id, request.description)
                # Entering the coroutine is what guarantees a result; a
                # cancellation can only land at the first suspension point
                # inside it, and every exit path there emits.
                handled.add(request.id)
                try:
                    result = await self._analysis_entry(request)
                except asyncio.CancelledError:
                    # The item already reported itself as cancelled on its way
                    # out, but the cleanup sweep below will skip it because it
                    # is in ``handled``. Count it here so that
                    # ``succeeded + failed == total`` still holds for a run the
                    # user stopped half-way through.
                    failed += 1
                    raise
                completed += 1
                if result.ok:
                    succeeded += 1
                else:
                    failed += 1
                    if options.stop_on_error:
                        stopped = True
                        logger.warning(
                            "Stopping batch after a failure on %s: %s",
                            request.image_name,
                            result.error,
                        )
                self._batchProgressReady.emit(completed, total, request.image_name)

        try:
            await asyncio.gather(*(run_one(request) for request in requests))
        except asyncio.CancelledError:
            logger.info("Batch run cancelled after %d/%d images", completed, total)
            raise
        finally:
            # Anything never started (cancelled, or skipped by stop-on-error)
            # must still be reported, or it would sit in the pending set for
            # ever and leave the busy flag stuck on. Skipped items count as
            # failures so that succeeded + failed == total and a progress
            # dialog can reconcile its own arithmetic.
            for request in requests:
                if request.id not in handled:
                    failed += 1
                    self._emit_result(_cancelled_result(request, 0.0))
            self._batchDoneReady.emit(succeeded, failed)


# ---------------------------------------------------------------------------
# Message constants and small builders
# ---------------------------------------------------------------------------

_NO_SERVER_MESSAGE = (
    "No inference server is selected. Add or choose one in Model Manager "
    "before running an analysis."
)

_NO_TEMPLATE_MESSAGE = (
    "No prompt template is available for this action. Restore the built-in "
    "templates from Prompt Manager."
)


def _join_instructions(built_in: str, extra: str) -> str:
    """Append the user's own instruction after the button's own wording."""
    extra = (extra or "").strip()
    return f"{built_in}\n\n{extra}" if extra else built_in


def _cancelled_result(request: AnalysisRequest, elapsed: float) -> AnalysisResult:
    return AnalysisResult(
        request_id=request.id,
        image_id=request.image_id,
        ok=False,
        analysis_mode=request.analysis_mode,
        suggestion=None,
        error="Cancelled.",
        duration_seconds=elapsed,
        cancelled=True,
        annotation_id=request.annotation_id,
        image_name=request.image_name,
        template_name=request.template.name,
        kind=request.kind,
        parse_mode=request.parse_mode,
        text_field=request.text_field,
        batch_id=request.batch_id,
    )


def _error_result(
    request: AnalysisRequest, message: str, elapsed: float
) -> AnalysisResult:
    return AnalysisResult(
        request_id=request.id,
        image_id=request.image_id,
        ok=False,
        analysis_mode=request.analysis_mode,
        suggestion=None,
        error=message,
        duration_seconds=elapsed,
        annotation_id=request.annotation_id,
        image_name=request.image_name,
        template_name=request.template.name,
        kind=request.kind,
        parse_mode=request.parse_mode,
        text_field=request.text_field,
        image_bytes=request.image_bytes,
        prompt_chars=request.prompt_chars,
        batch_id=request.batch_id,
    )
