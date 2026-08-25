"""Pixmap supply for the browser, the canvas and the crop viewer.

A 20,000-image dataset only stays responsive if three rules are obeyed:

* **Nothing decodes on the GUI thread.** Decoding happens in a private
  :class:`QThreadPool`; the worker stops at raw RGB bytes.
* **QPixmap is only ever constructed on the GUI thread.** Qt raster pixmaps
  are not safe to create off the main thread (a hard crash on some platforms,
  silent corruption on others), so workers hand back
  ``(bytes, width, height, bytes_per_line, format)`` and the main-thread slot
  performs the ``QImage`` -> ``QPixmap`` conversion.
* **Caches are bounded.** Thumbnails are cheap and kept in bulk; full-size
  pixmaps are enormous (a 40 MP image is ~160 MB as ARGB32) so only a handful
  are retained and they are evicted aggressively.

Cache keys embed the modification time of the file, so an image edited outside
the application re-renders on the next request instead of showing a stale
preview.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Sequence

from PIL import Image
from PyQt6.QtCore import (
    QObject,
    QPointF,
    QRect,
    QRectF,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPixmapCache,
    QPolygonF,
)

from app.constants import PIXMAP_CACHE_KB, THUMBNAIL_CACHE_LIMIT, THUMBNAIL_SIZE
from app.models.annotation import BBox
from app.models.dataset import ImageRecord
from app.utils.image_utils import (
    load_image,
    load_thumbnail,
    pil_to_qimage_args,
    probe_image,
)
from app.utils.logging import get_logger
from app.utils.paths import normalise_key, safe_long_path

__all__ = [
    "CacheKey",
    "DEFAULT_CROP_MAX_EDGE",
    "DEFAULT_FULL_IMAGE_LIMIT",
    "ImageService",
    "MIN_THUMBNAIL_LIMIT",
]

logger = get_logger(__name__)

#: Discriminates the two kinds of work a decode task can perform.
_KIND_THUMBNAIL: Final[str] = "thumbnail"
_KIND_FULL: Final[str] = "full"

#: Full-resolution pixmaps are huge; keeping more than a few defeats the point.
DEFAULT_FULL_IMAGE_LIMIT: Final[int] = 4

#: Smallest useful thumbnail cache; below this, scrolling thrashes the disk.
MIN_THUMBNAIL_LIMIT: Final[int] = 16

#: Remembered decode failures, so scrolling back does not re-hit a dead file.
_FAILURE_MEMORY: Final[int] = 512

#: Canonical path keys retained. ``normalise_key`` resolves against the disk
#: (~80 us per call on Windows) and the browser asks for one per visible row on
#: every repaint, so the result is memoised rather than recomputed.
_PATH_KEY_MEMORY: Final[int] = 8192

#: Guard against a caller asking for a crop so large it stalls the compositor.
DEFAULT_CROP_MAX_EDGE: Final[int] = 2048

#: Cache key: ``("t", path_key, size, mtime)`` or ``("f", path_key, mtime)``.
CacheKey = tuple[Any, ...]


def _failure_key(kind: str, path_key: str, mtime: float) -> CacheKey:
    """Key under which a decode failure is remembered.

    Deliberately size-independent: a file that will not decode fails at every
    thumbnail size, and re-reading it once per size would put the browser back
    on the disk for every zoom level. Thumbnail and full-image failures stay
    separate, because a huge image can fail at full resolution while its
    draft-mode thumbnail decodes perfectly well.
    """
    return ("!t" if kind == _KIND_THUMBNAIL else "!f", path_key, mtime)


def _failure_key_for(cache_key: CacheKey) -> CacheKey:
    """Failure key matching a cache key produced by a request method."""
    if cache_key and cache_key[0] == "t":
        return ("!t", cache_key[1], cache_key[3])
    return ("!f", cache_key[1], cache_key[2])


# ---------------------------------------------------------------------------
# Worker plumbing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _DecodeResult:
    """Everything the GUI thread needs to finish a decode.

    ``data`` is the raw pixel buffer produced by Pillow. It must stay
    referenced until the ``QImage`` built on top of it has been copied, which
    is why it travels as a field of this object rather than as a bare pointer.
    """

    kind: str
    key: CacheKey
    generation: int
    data: bytes | None
    width: int
    height: int
    bytes_per_line: int
    fmt: str
    error: str | None


class _DecodeRelay(QObject):
    """Long-lived signal hub owned by the service.

    Workers cannot own the signal themselves: a :class:`QRunnable` is deleted
    as soon as ``run()`` returns, which would race the queued delivery of its
    own result. The relay lives as long as the service does, so the queued
    connection always has a valid receiver.
    """

    decoded = pyqtSignal(object)  # _DecodeResult


class _DecodeTask(QRunnable):
    """Decodes one image with Pillow, entirely off the GUI thread."""

    def __init__(
        self,
        relay: _DecodeRelay,
        kind: str,
        key: CacheKey,
        path: Path,
        size: int,
        generation: int,
    ) -> None:
        super().__init__()
        self._relay = relay
        self._kind = kind
        self._key = key
        self._path = path
        self._size = size
        self._generation = generation
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D102 - QRunnable entry point
        result = self._decode()
        try:
            self._relay.decoded.emit(result)
        except RuntimeError:
            # The relay was destroyed while we were decoding (app shutting
            # down). Dropping the result is the correct behaviour.
            logger.debug("decode result discarded: relay gone (%s)", self._path.name)

    def _decode(self) -> _DecodeResult:
        try:
            if self._kind == _KIND_THUMBNAIL:
                image = load_thumbnail(self._path, self._size)
            else:
                image = _load_full(self._path)
            if image is None:
                return self._failure(_describe_load_failure(self._path))
            data, width, height, bytes_per_line, fmt = pil_to_qimage_args(image)
        except MemoryError:
            return self._failure(
                f"Not enough memory to decode {self._path.name} - "
                "close other applications or use a smaller image."
            )
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the pool
            logger.debug("decode failed for %s: %s", self._path, exc)
            return self._failure(_describe_load_failure(self._path))
        return _DecodeResult(
            kind=self._kind,
            key=self._key,
            generation=self._generation,
            data=data,
            width=width,
            height=height,
            bytes_per_line=bytes_per_line,
            fmt=fmt,
            error=None,
        )

    def _failure(self, message: str) -> _DecodeResult:
        return _DecodeResult(
            kind=self._kind,
            key=self._key,
            generation=self._generation,
            data=None,
            width=0,
            height=0,
            bytes_per_line=0,
            fmt="",
            error=message,
        )


def _load_full(path: Path) -> Image.Image | None:
    """Full-resolution load that reports failure by returning ``None``."""
    try:
        return load_image(path, mode="RGB")
    except Exception:  # noqa: BLE001 - Pillow raises assorted exception types
        return None


def _describe_load_failure(path: Path) -> str:
    """Actionable one-liner explaining why an image would not load."""
    try:
        exists = path.exists()
    except OSError:
        exists = False
    if not exists:
        return f"Image file not found: {path}"
    if not os.access(safe_long_path(path), os.R_OK):
        return f"Cannot read {path.name} - check file permissions."
    info = probe_image(path)
    if info.error:
        return f"Cannot decode {path.name}: {info.error}"
    return (
        f"Cannot decode {path.name} - the file may be truncated or in an "
        "unsupported format."
    )


def _mtime(path: Path) -> float:
    """Modification time used in cache keys; ``0.0`` when unavailable."""
    try:
        return os.stat(safe_long_path(path)).st_mtime
    except OSError:
        return 0.0


def _pixmap_from_result(result: _DecodeResult) -> QPixmap | None:
    """Convert raw worker output into a pixmap. GUI thread only.

    ``QImage`` wraps the byte buffer without taking ownership, so the copy is
    mandatory: it detaches the pixels before ``data`` becomes collectable.
    """
    if result.data is None or result.width <= 0 or result.height <= 0:
        return None
    fmt = (
        QImage.Format.Format_RGBA8888
        if result.fmt == "RGBA8888"
        else QImage.Format.Format_RGB888
    )
    data = result.data  # keep a strong reference for the lifetime of the QImage
    image = QImage(data, result.width, result.height, result.bytes_per_line, fmt)
    if image.isNull():
        return None
    owned = image.copy()
    del image
    pixmap = QPixmap.fromImage(owned)
    return None if pixmap.isNull() else pixmap


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class ImageService(QObject):
    """Bounded pixmap caches plus background decoding.

    All public methods must be called from the GUI thread except
    :meth:`load_pil`, which is explicitly the off-thread entry point for the
    AI and export paths.
    """

    thumbnailReady = pyqtSignal(str, object)  # image_id, QPixmap
    fullImageReady = pyqtSignal(str, object)  # image_id, QPixmap
    loadFailed = pyqtSignal(str, str)  # image_id, actionable message

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        thumbnail_limit: int = THUMBNAIL_CACHE_LIMIT,
        full_image_limit: int = DEFAULT_FULL_IMAGE_LIMIT,
        max_threads: int | None = None,
    ) -> None:
        super().__init__(parent)

        self._thumbnail_cache: OrderedDict[CacheKey, QPixmap] = OrderedDict()
        self._full_cache: OrderedDict[CacheKey, QPixmap] = OrderedDict()
        self._failures: OrderedDict[CacheKey, str] = OrderedDict()
        #: (image id, failure key) pairs already reported, so a delegate that
        #: repaints a broken row does not re-emit ``loadFailed`` every frame.
        self._reported: OrderedDict[tuple[str, CacheKey], None] = OrderedDict()
        self._placeholders: OrderedDict[tuple[int, str, str], QPixmap] = OrderedDict()
        #: Memoised ``normalise_key`` results, keyed by the raw path string.
        self._path_keys: OrderedDict[str, str] = OrderedDict()

        #: key -> image ids awaiting that key; doubles as the in-flight registry.
        self._inflight: dict[CacheKey, set[str]] = {}
        #: image id -> cache keys it has touched, so ``evict`` can find them.
        self._keys_by_image: dict[str, set[CacheKey]] = {}

        self._thumbnail_limit = max(MIN_THUMBNAIL_LIMIT, int(thumbnail_limit))
        self._full_limit = max(1, int(full_image_limit))
        self._hits = 0
        self._misses = 0
        self._generation = 0
        self._shutdown = False

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(_resolve_thread_count(max_threads))
        self._pool.setObjectName("ImageServiceDecodePool")

        self._relay = _DecodeRelay(self)
        self._relay.decoded.connect(
            self._on_decoded, Qt.ConnectionType.QueuedConnection
        )

        # Qt's implicit pixmap cache backs QPixmap.scaled() and friends; sizing
        # it once here keeps the canvas from constantly re-uploading textures.
        try:
            QPixmapCache.setCacheLimit(PIXMAP_CACHE_KB)
        except Exception as exc:  # noqa: BLE001 - never fatal, only a hint to Qt
            logger.debug("could not set QPixmapCache limit: %s", exc)

    # ------------------------------------------------------------------
    # Thumbnails
    # ------------------------------------------------------------------

    def request_thumbnail(
        self, record: ImageRecord, size: int = THUMBNAIL_SIZE
    ) -> QPixmap | None:
        """Return a cached thumbnail, or schedule one and return ``None``.

        Callers (list delegates) must treat ``None`` as "draw a placeholder for
        now" and repaint when :attr:`thumbnailReady` arrives.
        """
        if self._shutdown or record is None:
            return None
        edge = int(size) if size and size > 0 else THUMBNAIL_SIZE
        path = Path(record.file_path)
        path_key = self._path_key(path)
        mtime = _mtime(path)
        key: CacheKey = ("t", path_key, edge, mtime)

        cached = self._thumbnail_cache.get(key)
        if cached is not None:
            self._thumbnail_cache.move_to_end(key)
            self._hits += 1
            self._remember_key(record.id, key)
            return cached

        self._misses += 1
        if self._report_known_failure(
            record.id, _failure_key(_KIND_THUMBNAIL, path_key, mtime)
        ):
            return None
        self._enqueue(_KIND_THUMBNAIL, key, record.id, path, edge, priority=0)
        return None

    def prefetch(
        self,
        records: Sequence[ImageRecord],
        size: int = THUMBNAIL_SIZE,
        *,
        limit: int = 256,
    ) -> int:
        """Warm the cache for a window of rows around the viewport.

        Scheduled at negative priority so a thumbnail the user is actually
        looking at always jumps ahead of speculative work. Returns the number
        of decodes queued.
        """
        if self._shutdown or not records:
            return 0
        edge = int(size) if size and size > 0 else THUMBNAIL_SIZE
        queued = 0
        for record in records:
            if queued >= limit:
                break
            if record is None:
                continue
            path = Path(record.file_path)
            path_key = self._path_key(path)
            mtime = _mtime(path)
            key: CacheKey = ("t", path_key, edge, mtime)
            if key in self._thumbnail_cache:
                self._thumbnail_cache.move_to_end(key)
                continue
            if key in self._inflight:
                continue
            if _failure_key(_KIND_THUMBNAIL, path_key, mtime) in self._failures:
                continue
            self._enqueue(_KIND_THUMBNAIL, key, record.id, path, edge, priority=-1)
            queued += 1
        return queued

    # ------------------------------------------------------------------
    # Full images
    # ------------------------------------------------------------------

    def request_full_image(self, record: ImageRecord) -> QPixmap | None:
        """Return the cached full-resolution pixmap, or schedule a decode."""
        if self._shutdown or record is None:
            return None
        path = Path(record.file_path)
        path_key = self._path_key(path)
        mtime = _mtime(path)
        key: CacheKey = ("f", path_key, mtime)

        cached = self._full_cache.get(key)
        if cached is not None:
            self._full_cache.move_to_end(key)
            self._hits += 1
            self._remember_key(record.id, key)
            return cached

        self._misses += 1
        if self._report_known_failure(record.id, _failure_key(_KIND_FULL, path_key, mtime)):
            return None
        self._enqueue(_KIND_FULL, key, record.id, path, 0, priority=1)
        return None

    def load_pil(self, record: ImageRecord, *, mode: str = "RGB") -> Image.Image | None:
        """Synchronous Pillow load for the AI, crop and export paths.

        This blocks, so callers must already be on a worker thread. Returns
        ``None`` (never raises) so batch loops can skip a bad file.
        """
        if record is None:
            return None
        path = Path(record.file_path)
        try:
            return load_image(path, mode=mode)
        except Exception as exc:  # noqa: BLE001 - callers want a skip, not a crash
            logger.warning("PIL load failed for %s: %s", path, exc)
            return None

    # ------------------------------------------------------------------
    # Crops
    # ------------------------------------------------------------------

    def crop_pixmap(
        self,
        record: ImageRecord,
        bbox: BBox,
        scale: float = 1.0,
        *,
        padding: float = 0.0,
        max_edge: int = DEFAULT_CROP_MAX_EDGE,
    ) -> QPixmap | None:
        """Zoomed crop of ``bbox`` for the crop viewer.

        Uses the cached full pixmap when one is available (free, and keeps the
        GUI thread out of the decoder); otherwise falls back to a Pillow load of
        this one image. ``padding`` is a fraction of the longest box edge added
        on every side so the object can be seen in context.
        """
        if self._shutdown or record is None or bbox is None:
            return None

        path = Path(record.file_path)
        key: CacheKey = ("f", self._path_key(path), _mtime(path))
        source = self._full_cache.get(key)

        if source is not None:
            self._full_cache.move_to_end(key)
            rect = _crop_rect(bbox, source.width(), source.height(), padding)
            if rect is None:
                return None
            cropped = source.copy(rect)
        else:
            image = self.load_pil(record)
            if image is None:
                return None
            rect = _crop_rect(bbox, image.width, image.height, padding)
            if rect is None:
                return None
            region = image.crop(
                (rect.left(), rect.top(), rect.right() + 1, rect.bottom() + 1)
            )
            cropped = _pixmap_from_pil(region)
            if cropped is None:
                return None

        factor = float(scale) if scale and scale > 0 else 1.0
        target_w = max(1, int(round(cropped.width() * factor)))
        target_h = max(1, int(round(cropped.height() * factor)))
        longest = max(target_w, target_h)
        if max_edge > 0 and longest > max_edge:
            shrink = max_edge / float(longest)
            target_w = max(1, int(round(target_w * shrink)))
            target_h = max(1, int(round(target_h * shrink)))
        if (target_w, target_h) == (cropped.width(), cropped.height()):
            return cropped
        return cropped.scaled(
            target_w,
            target_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    # ------------------------------------------------------------------
    # Placeholder
    # ------------------------------------------------------------------

    def placeholder_pixmap(self, size: int, tokens_bg: str, tokens_fg: str) -> QPixmap:
        """A framed "no image" glyph, themed by the caller's design tokens.

        Never returns an empty white square: an unfilled pixmap in a dark theme
        reads as a rendering bug rather than as a missing file.
        """
        edge = max(8, int(size) if size else THUMBNAIL_SIZE)
        bg_text = str(tokens_bg or "#202430")
        fg_text = str(tokens_fg or "#8b93a7")
        cache_key = (edge, bg_text, fg_text)
        cached = self._placeholders.get(cache_key)
        if cached is not None:
            self._placeholders.move_to_end(cache_key)
            return cached

        background = QColor(bg_text)
        if not background.isValid():
            background = QColor("#202430")
        foreground = QColor(fg_text)
        if not foreground.isValid():
            foreground = QColor("#8b93a7")

        pixmap = QPixmap(edge, edge)
        pixmap.fill(QColor(0, 0, 0, 0))
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            radius = max(2.0, edge * 0.10)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(background)
            painter.drawRoundedRect(QRectF(0.0, 0.0, float(edge), float(edge)), radius, radius)

            border = QColor(foreground)
            border.setAlpha(90)
            pen = QPen(border)
            pen.setWidthF(max(1.0, edge / 48.0))
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            inset = pen.widthF()
            painter.drawRoundedRect(
                QRectF(inset, inset, edge - 2 * inset, edge - 2 * inset),
                radius,
                radius,
            )

            glyph = QColor(foreground)
            glyph.setAlpha(150)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glyph)
            # Sun.
            painter.drawEllipse(QRectF(edge * 0.62, edge * 0.20, edge * 0.14, edge * 0.14))
            # Two overlapping mountains -> unmistakably "image".
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(edge * 0.16, edge * 0.74),
                        QPointF(edge * 0.40, edge * 0.42),
                        QPointF(edge * 0.62, edge * 0.74),
                    ]
                )
            )
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(edge * 0.48, edge * 0.74),
                        QPointF(edge * 0.66, edge * 0.52),
                        QPointF(edge * 0.86, edge * 0.74),
                    ]
                )
            )
        finally:
            painter.end()

        self._placeholders[cache_key] = pixmap
        while len(self._placeholders) > 24:
            self._placeholders.popitem(last=False)
        return pixmap

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def clear_cache(self) -> None:
        """Drop every cached pixmap and abandon in-flight decodes.

        Called on project switch: the old dataset's pixmaps are dead weight and
        their results must not land in the new project's caches.
        """
        self._generation += 1
        self._thumbnail_cache.clear()
        self._full_cache.clear()
        self._failures.clear()
        self._reported.clear()
        self._path_keys.clear()
        self._keys_by_image.clear()
        self._inflight.clear()
        self._pool.clear()
        try:
            QPixmapCache.clear()
        except Exception as exc:  # noqa: BLE001
            logger.debug("QPixmapCache.clear failed: %s", exc)

    def evict(self, image_id: str) -> int:
        """Forget everything cached for one image; returns entries removed."""
        keys = self._keys_by_image.pop(image_id, set())
        removed = 0
        for key in keys:
            if self._thumbnail_cache.pop(key, None) is not None:
                removed += 1
            if self._full_cache.pop(key, None) is not None:
                removed += 1
            if self._failures.pop(key, None) is not None:
                removed += 1
            # Re-report the failure if this image is requested again: eviction
            # is the caller saying "forget what you know about this image".
            self._reported.pop((image_id, key), None)
            waiters = self._inflight.get(key)
            if waiters is not None:
                waiters.discard(image_id)
                if not waiters:
                    self._inflight.pop(key, None)
        return removed

    def cache_stats(self) -> dict[str, Any]:
        """Numbers for the statistics panel and for diagnosing slow scrolling."""
        lookups = self._hits + self._misses
        return {
            "thumbnails": len(self._thumbnail_cache),
            "thumbnail_limit": self._thumbnail_limit,
            "thumbnail_bytes": _approx_bytes(self._thumbnail_cache.values()),
            "full_images": len(self._full_cache),
            "full_image_limit": self._full_limit,
            "full_image_bytes": _approx_bytes(self._full_cache.values()),
            "pending": len(self._inflight),
            "failures": len(self._failures),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / lookups, 4) if lookups else 0.0,
            "active_threads": self._pool.activeThreadCount(),
            "max_threads": self._pool.maxThreadCount(),
            "qt_pixmap_cache_kb": QPixmapCache.cacheLimit(),
        }

    def set_thumbnail_limit(self, limit: int) -> None:
        """Resize the thumbnail cache (settings dialog: memory budget)."""
        self._thumbnail_limit = max(MIN_THUMBNAIL_LIMIT, int(limit))
        self._trim(self._thumbnail_cache, self._thumbnail_limit)

    def set_full_image_limit(self, limit: int) -> None:
        """Resize the full-pixmap cache. Keep this small - each entry is huge."""
        self._full_limit = max(1, int(limit))
        self._trim(self._full_cache, self._full_limit)

    @property
    def thumbnail_limit(self) -> int:
        return self._thumbnail_limit

    @property
    def is_shut_down(self) -> bool:
        return self._shutdown

    def shutdown(self, *, timeout_ms: int = 5000) -> None:
        """Stop accepting work and wait for the pool.

        Called from the application's ``aboutToQuit`` handler: without the wait,
        Qt destroys the thread pool while a decode is still running and prints
        "QThread: Destroyed while thread is still running".
        """
        if self._shutdown:
            return
        self._shutdown = True
        self._generation += 1
        self._inflight.clear()
        self._pool.clear()
        if not self._pool.waitForDone(int(timeout_ms)):
            logger.warning(
                "image decode pool still busy after %d ms; abandoning workers",
                timeout_ms,
            )
        try:
            self._relay.decoded.disconnect(self._on_decoded)
        except TypeError:
            pass
        self._thumbnail_cache.clear()
        self._full_cache.clear()
        self._failures.clear()
        self._reported.clear()
        self._path_keys.clear()
        self._keys_by_image.clear()
        self._placeholders.clear()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _enqueue(
        self,
        kind: str,
        key: CacheKey,
        image_id: str,
        path: Path,
        size: int,
        *,
        priority: int,
    ) -> None:
        """Schedule a decode, coalescing duplicate requests for the same key."""
        self._remember_key(image_id, key)
        waiters = self._inflight.get(key)
        if waiters is not None:
            waiters.add(image_id)
            return
        self._inflight[key] = {image_id}
        task = _DecodeTask(self._relay, kind, key, path, size, self._generation)
        self._pool.start(task, priority)

    def _path_key(self, path: Path) -> str:
        """Memoised :func:`normalise_key`.

        ``normalise_key`` resolves the path against the filesystem, which costs
        far more than the ``os.stat`` beside it; the browser needs one key per
        visible row per repaint, so recomputing it would put the paint path
        back on the disk. The canonical form of a path string does not change
        while the app runs. Only the *mtime* half of a cache key is still read
        live, which is what makes an externally edited image re-render.
        """
        raw = str(path)
        cached = self._path_keys.get(raw)
        if cached is not None:
            self._path_keys.move_to_end(raw)
            return cached
        key = normalise_key(path)
        self._path_keys[raw] = key
        while len(self._path_keys) > _PATH_KEY_MEMORY:
            self._path_keys.popitem(last=False)
        return key

    def _report_known_failure(self, image_id: str, key: CacheKey) -> bool:
        """Re-emit a remembered failure without touching the disk again.

        Returns ``True`` whenever the failure is known, so the caller stops -
        but the signal goes out at most once per image and failure, because
        this is reached from a delegate's paint path and a broken row repaints
        continuously (hover, selection, scrolling). Re-emitting every frame
        would flood the event queue and re-raise the same toast forever. The
        failure key embeds the file's mtime, so replacing the broken file makes
        it reportable again, as do ``evict`` and ``clear_cache``.

        The emission is deferred through the event loop so a synchronous slot
        cannot re-enter the view that is mid-paint.
        """
        message = self._failures.get(key)
        if message is None:
            return False
        self._failures.move_to_end(key)
        if self._mark_reported(image_id, key):
            QTimer.singleShot(0, lambda: self._emit_failed(image_id, message))
        return True

    def _mark_reported(self, image_id: str, key: CacheKey) -> bool:
        """Record that ``image_id`` has been told about ``key``.

        Returns ``False`` when it already had been.
        """
        pair = (image_id, key)
        if pair in self._reported:
            return False
        self._reported[pair] = None
        while len(self._reported) > _FAILURE_MEMORY:
            self._reported.popitem(last=False)
        return True

    def _emit_failed(self, image_id: str, message: str) -> None:
        if self._shutdown:
            return
        try:
            self.loadFailed.emit(image_id, message)
        except RuntimeError:  # pragma: no cover - service deleted mid-flight
            pass

    @pyqtSlot(object)
    def _on_decoded(self, payload: object) -> None:
        """Finish a decode on the GUI thread. Must never raise."""
        try:
            if not isinstance(payload, _DecodeResult):
                return
            if self._shutdown or payload.generation != self._generation:
                # Stale result from a previous project. Leave ``_inflight``
                # alone: a fresh request for the same key may already be
                # queued behind it, and stealing its waiters would strand it.
                return
            waiters = self._inflight.pop(payload.key, set())

            if payload.error is not None:
                self._remember_failure(payload.key, waiters, payload.error)
                for image_id in sorted(waiters):
                    self.loadFailed.emit(image_id, payload.error)
                return

            pixmap = _pixmap_from_result(payload)
            if pixmap is None:
                message = (
                    f"Decoded {payload.width}x{payload.height} pixels but could "
                    "not build a pixmap - the image may be too large for this "
                    "machine's graphics memory."
                )
                self._remember_failure(payload.key, waiters, message)
                for image_id in sorted(waiters):
                    self.loadFailed.emit(image_id, message)
                return

            if payload.kind == _KIND_THUMBNAIL:
                self._thumbnail_cache[payload.key] = pixmap
                self._trim(self._thumbnail_cache, self._thumbnail_limit)
                signal = self.thumbnailReady
            else:
                self._full_cache[payload.key] = pixmap
                self._trim(self._full_cache, self._full_limit)
                signal = self.fullImageReady

            for image_id in sorted(waiters):
                signal.emit(image_id, pixmap)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise into Qt
            logger.exception("image decode delivery failed: %s", exc)

    def _remember_failure(
        self, cache_key: CacheKey, waiters: set[str], message: str
    ) -> None:
        """Remember a decode failure so the same dead file is not re-read."""
        key = _failure_key_for(cache_key)
        self._failures[key] = message
        for image_id in waiters:
            self._remember_key(image_id, key)
            # The waiters are about to be told directly; recording it here is
            # what stops the next repaint from telling them a second time.
            self._mark_reported(image_id, key)
        while len(self._failures) > _FAILURE_MEMORY:
            self._failures.popitem(last=False)

    def _remember_key(self, image_id: str, key: CacheKey) -> None:
        keys = self._keys_by_image.get(image_id)
        if keys is None:
            keys = set()
            self._keys_by_image[image_id] = keys
        keys.add(key)
        # The index exists only so ``evict`` can find keys by image id; rebuild
        # it from the live caches whenever it drifts far past the cache itself.
        if len(self._keys_by_image) > 4 * self._thumbnail_limit:
            self._prune_key_index()

    def _prune_key_index(self) -> None:
        live: set[CacheKey] = set(self._thumbnail_cache)
        live.update(self._full_cache)
        live.update(self._failures)
        live.update(self._inflight)
        pruned: dict[str, set[CacheKey]] = {}
        for image_id, keys in self._keys_by_image.items():
            remaining = keys & live
            if remaining:
                pruned[image_id] = remaining
        self._keys_by_image = pruned

    @staticmethod
    def _trim(cache: OrderedDict[CacheKey, QPixmap], limit: int) -> None:
        while len(cache) > limit:
            cache.popitem(last=False)


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------


def _resolve_thread_count(requested: int | None) -> int:
    """Decode threads: enough to hide IO latency, few enough to stay polite."""
    if requested is not None and requested > 0:
        return int(requested)
    cpus = os.cpu_count() or 2
    return max(2, min(4, cpus))


def _approx_bytes(pixmaps: Iterable[QPixmap]) -> int:
    """Rough resident size of a pixmap collection (4 bytes per pixel)."""
    total = 0
    for pixmap in pixmaps:
        total += pixmap.width() * pixmap.height() * 4
    return total


def _crop_rect(bbox: BBox, width: int, height: int, padding: float) -> QRect | None:
    """Integer, in-bounds crop rectangle for ``bbox`` with optional context."""
    if width <= 0 or height <= 0:
        return None
    box = bbox.clamped(width, height)
    pad = max(0.0, float(padding)) * max(box.width, box.height)
    left = int(max(0.0, box.x1 - pad))
    top = int(max(0.0, box.y1 - pad))
    right = int(min(float(width), box.x2 + pad))
    bottom = int(min(float(height), box.y2 + pad))
    span_w = max(1, right - left)
    span_h = max(1, bottom - top)
    if left + span_w > width:
        span_w = max(1, width - left)
    if top + span_h > height:
        span_h = max(1, height - top)
    return QRect(left, top, span_w, span_h)


def _pixmap_from_pil(image: Image.Image) -> QPixmap | None:
    """GUI-thread conversion of an in-memory PIL image."""
    data, width, height, bytes_per_line, fmt = pil_to_qimage_args(image)
    return _pixmap_from_result(
        _DecodeResult(
            kind=_KIND_FULL,
            key=(),
            generation=0,
            data=data,
            width=width,
            height=height,
            bytes_per_line=bytes_per_line,
            fmt=fmt,
            error=None,
        )
    )
