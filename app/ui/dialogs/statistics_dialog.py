"""Dataset statistics dashboard (spec sections 25 and 43).

Three tabs -- Overview, Distributions, Duplicates -- over one
:class:`~app.models.dataset.DatasetStatistics` snapshot computed off the GUI
thread by :class:`~app.services.statistics_service.StatisticsService`.

Everything that costs real time (statistics, SHA-256 hashing, perceptual
hashing, thumbnail decoding) runs on the global thread pool and reports back
through queued signals, so the dialog stays interactive on a dataset with
50,000 images.

Chart painting reads :class:`~app.ui.theme.DesignTokens` directly because QSS
cannot express a bar chart; nothing here hard-codes a colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from PyQt6.QtCore import (
    QObject,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFontMetrics,
    QImage,
    QMouseEvent,
    QPainter,
    QPixmap,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import Severity
from app.models.dataset import DatasetStatistics, ImageRecord
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens, label_color, mix
from app.ui.widgets.common import (
    Badge,
    Card,
    ElidedLabel,
    EmptyState,
    KeyValueRow,
    SectionHeader,
    StatCard,
    set_property,
)
from app.utils.image_utils import load_thumbnail, pil_to_qimage_args
from app.utils.logging import get_logger, log_exception

if TYPE_CHECKING:  # pragma: no cover - the service module is written in parallel
    from app.services.statistics_service import (  # noqa: F401
        DuplicateGroup,
        StatisticsService,
    )

__all__ = ["StatisticsDialog", "DistributionChart"]

logger = get_logger(__name__)

#: Bars beyond this are folded into a "+ N more values" line.
_MAX_BARS = 24

#: Duplicate groups are rendered a page at a time; a pathological dataset can
#: produce thousands of them and building every card would stall the dialog.
_GROUP_PAGE = 40

#: Thumbnails shown per duplicate group before the tail is summarised.
_TILES_PER_GROUP = 8

_THUMB_SIZE = 64

#: Kept as constants because ``_apply_duplicate_running_state`` swaps in a
#: "nothing to compare" tip on an empty project and must be able to put the
#: real explanation back once images exist again.
_EXACT_TIP = (
    "Hash every image with SHA-256 and group byte-identical files.\n"
    "Hashes are cached on the record, so a second run is fast."
)
_PERCEPTUAL_TIP = (
    "Group visually similar images using a perceptual hash.\n"
    "Catches re-encodes, crops and resizes that SHA-256 misses."
)
_NO_IMAGES_TIP = "The project has no images to compare."


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _transparent(widget: QWidget) -> QWidget:
    """Let a plain container show the card behind it.

    The global sheet gives every ``QWidget`` the base background, which would
    punch a dark rectangle through a card. Cards, labels and frames opt out via
    their own rules; bare containers need this.
    """
    widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    return widget


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def _fmt_number(value: Any) -> str:
    """Human-readable number that keeps precision for small floats."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if number != number or number in (float("inf"), float("-inf")):  # NaN / inf
        return "-"
    if number == int(number) and abs(number) < 1e15:
        return f"{int(number):,}"
    if abs(number) >= 1000:
        return f"{number:,.1f}"
    return f"{number:,.3f}".rstrip("0").rstrip(".")


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or singular + "s")
    return f"{count:,} {word}"


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute off a service-owned object without trusting its shape."""
    value = getattr(obj, name, default)
    return default if value is None else value


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ThumbPayload:
    """Raw thumbnail pixels plus geometry.

    ``data`` must stay referenced until the ``QImage`` built on it is copied,
    which is why it travels as a field rather than a bare pointer.
    """

    generation: int
    image_id: str
    data: bytes | None
    width: int
    height: int
    bytes_per_line: int
    fmt: str


class _WorkerRelay(QObject):
    """Long-lived signal hub owned by the dialog.

    A :class:`QRunnable` is destroyed the moment ``run()`` returns, which would
    race the queued delivery of its own result; the relay outlives every task.
    """

    duplicatesReady = pyqtSignal(str, object)  # kind, list[DuplicateGroup]
    duplicatesFailed = pyqtSignal(str, str)  # kind, message
    duplicateProgress = pyqtSignal(int, int)  # done, total
    thumbnailReady = pyqtSignal(object)  # _ThumbPayload


class _Cancelled(Exception):
    """Raised from the progress callback to unwind a cancelled scan."""


class _DuplicateTask(QRunnable):
    """Runs one duplicate scan on the thread pool.

    The scan functions are synchronous by contract, so cancellation is
    cooperative: the progress callback raises once the user hits Cancel, which
    unwinds the (read-only) scan immediately.
    """

    def __init__(
        self,
        relay: _WorkerRelay,
        kind: str,
        work: Callable[[Callable[..., None]], Any],
        is_cancelled: Callable[[], bool],
    ) -> None:
        super().__init__()
        self._relay = relay
        self._kind = kind
        self._work = work
        self._is_cancelled = is_cancelled
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D102 - QRunnable entry point
        try:
            groups = self._work(self._progress)
        except _Cancelled:
            self._emit("duplicatesFailed", self._kind, "")
            return
        except Exception as exc:  # noqa: BLE001 - a worker must never crash the pool
            logger.exception("duplicate scan failed (%s)", self._kind)
            self._emit("duplicatesFailed", self._kind, str(exc))
            return
        self._emit("duplicatesReady", self._kind, list(groups or ()))

    def _progress(self, *args: Any) -> None:
        if self._is_cancelled():
            raise _Cancelled
        done, total = 0, 0
        numbers = [a for a in args if isinstance(a, int)]
        if numbers:
            done = numbers[0]
            total = numbers[1] if len(numbers) > 1 else 0
        self._emit("duplicateProgress", done, total)

    def _emit(self, signal_name: str, *args: Any) -> None:
        # The signal is looked up *inside* the guard: if the dialog (and with
        # it the relay) was destroyed mid-scan, even reading the attribute
        # raises RuntimeError, which would escape ``run()`` on the pool thread.
        try:
            getattr(self._relay, signal_name).emit(*args)
        except RuntimeError:
            # The dialog closed mid-scan; dropping the result is correct.
            logger.debug("duplicate scan result discarded: relay gone")


class _ThumbnailTask(QRunnable):
    """Decodes duplicate-group thumbnails with Pillow, off the GUI thread."""

    def __init__(
        self,
        relay: _WorkerRelay,
        generation: int,
        targets: Sequence[tuple[str, Path]],
        size: int = _THUMB_SIZE,
    ) -> None:
        super().__init__()
        self._relay = relay
        self._generation = generation
        self._targets = list(targets)
        self._size = size
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D102 - QRunnable entry point
        for image_id, path in self._targets:
            payload = self._decode(image_id, path)
            try:
                self._relay.thumbnailReady.emit(payload)
            except RuntimeError:
                logger.debug("thumbnail discarded: relay gone")
                return

    def _decode(self, image_id: str, path: Path) -> _ThumbPayload:
        try:
            image = load_thumbnail(path, self._size)
            if image is None:
                raise ValueError("unreadable")
            data, width, height, bytes_per_line, fmt = pil_to_qimage_args(image)
        except Exception:  # noqa: BLE001 - one bad file must not stop the batch
            return _ThumbPayload(self._generation, image_id, None, 0, 0, 0, "")
        return _ThumbPayload(
            self._generation, image_id, data, width, height, bytes_per_line, fmt
        )


def _pixmap_from_payload(payload: _ThumbPayload) -> QPixmap | None:
    """GUI-thread conversion. The copy detaches the pixels before ``data`` dies."""
    if payload.data is None or payload.width <= 0 or payload.height <= 0:
        return None
    fmt = (
        QImage.Format.Format_RGBA8888
        if payload.fmt == "RGBA8888"
        else QImage.Format.Format_RGB888
    )
    data = payload.data  # strong reference for the lifetime of the QImage
    image = QImage(data, payload.width, payload.height, payload.bytes_per_line, fmt)
    if image.isNull():
        return None
    owned = image.copy()
    del image
    pixmap = QPixmap.fromImage(owned)
    return None if pixmap.isNull() else pixmap


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


class DistributionChart(QWidget):
    """A horizontal bar chart for one categorical field.

    Custom-painted because QSS cannot draw a bar and a chart library would be a
    heavy dependency for eight rectangles. Deliberately flat: no gradients, no
    animation, no 3-D -- this is a reading instrument, not decoration.
    """

    barActivated = pyqtSignal(str, str)  # field name, value

    _ROW_HEIGHT = 20
    _ROW_GAP = 8
    _MARGIN = 4
    _VALUE_GAP = 10

    def __init__(
        self,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        field_name: str = "",
        use_label_colors: bool = False,
    ) -> None:
        super().__init__(parent)
        _transparent(self)
        self._tokens = tokens
        self._field_name = field_name
        self._use_label_colors = use_label_colors
        self._entries: list[tuple[str, int]] = []
        self._total = 0
        self._max = 0
        self._hovered = -1
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    # -- content ------------------------------------------------------------

    def set_data(
        self,
        field_name: str,
        entries: Sequence[tuple[str, int]],
        *,
        use_label_colors: bool = False,
        total: int | None = None,
    ) -> None:
        """Replace the bars. ``entries`` need not be sorted."""
        self._field_name = field_name
        self._use_label_colors = use_label_colors
        self._entries = sorted(entries, key=lambda item: (-item[1], str(item[0])))
        self._total = int(total) if total is not None else sum(c for _v, c in self._entries)
        self._max = max((c for _v, c in self._entries), default=0)
        self._hovered = -1
        self.setFixedHeight(self._natural_height())
        self.update()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.update()

    def entry_count(self) -> int:
        return len(self._entries)

    def _natural_height(self) -> int:
        rows = len(self._entries)
        if rows == 0:
            return self._ROW_HEIGHT
        return self._MARGIN * 2 + rows * self._ROW_HEIGHT + (rows - 1) * self._ROW_GAP

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(360, self._natural_height())

    # -- geometry -----------------------------------------------------------

    def _label_width(self) -> int:
        return max(80, min(220, int(self.width() * 0.30)))

    def _value_width(self) -> int:
        metrics = QFontMetrics(self.font())
        return max(96, metrics.horizontalAdvance("8,888,888   100.0%") + 8)

    def _row_rect(self, index: int) -> QRectF:
        top = self._MARGIN + index * (self._ROW_HEIGHT + self._ROW_GAP)
        return QRectF(0, top, self.width(), self._ROW_HEIGHT)

    def _row_at(self, y: int) -> int:
        if not self._entries:
            return -1
        stride = self._ROW_HEIGHT + self._ROW_GAP
        index = int((y - self._MARGIN) // stride)
        if 0 <= index < len(self._entries):
            row_top = self._MARGIN + index * stride
            if row_top <= y <= row_top + self._ROW_HEIGHT:
                return index
        return -1

    # -- painting -----------------------------------------------------------

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        # Intentionally does not call super(): skipping the styled background
        # lets the parent card's surface show through.
        if not self._entries:
            return
        tokens = self._tokens
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            metrics = QFontMetrics(self.font())
            label_width = self._label_width()
            value_width = self._value_width()
            bar_left = label_width + self._VALUE_GAP
            bar_width = max(24, self.width() - bar_left - value_width - self._VALUE_GAP)
            track_color = QColor(mix(tokens.bg_surface, tokens.border, 0.6))
            radius = float(tokens.radius_sm)

            for index, (value, count) in enumerate(self._entries):
                row = self._row_rect(index)
                hovered = index == self._hovered

                painter.setPen(QColor(tokens.text_primary if hovered else tokens.text_secondary))
                painter.drawText(
                    QRectF(0, row.top(), label_width, row.height()),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    metrics.elidedText(str(value), Qt.TextElideMode.ElideRight, label_width),
                )

                track = QRectF(bar_left, row.top() + 3, bar_width, row.height() - 6)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(track_color)
                painter.drawRoundedRect(track, radius, radius)

                fraction = (count / self._max) if self._max else 0.0
                filled = max(2.0, track.width() * max(0.0, min(1.0, fraction)))
                base = (
                    label_color(str(value)) if self._use_label_colors else tokens.accent
                )
                color = QColor(mix(base, tokens.text_primary, 0.20) if hovered else base)
                painter.setBrush(color)
                painter.drawRoundedRect(
                    QRectF(track.left(), track.top(), filled, track.height()),
                    radius,
                    radius,
                )

                percent = (count / self._total * 100.0) if self._total else 0.0
                painter.setPen(QColor(tokens.text_primary if hovered else tokens.text_secondary))
                painter.drawText(
                    QRectF(
                        self.width() - value_width,
                        row.top(),
                        value_width,
                        row.height(),
                    ),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    f"{count:,}   {percent:.1f}%",
                )
        finally:
            painter.end()

    # -- interaction --------------------------------------------------------

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        index = self._row_at(int(event.position().y()))
        if index != self._hovered:
            self._hovered = index
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if index >= 0
                else Qt.CursorShape.ArrowCursor
            )
            self.setToolTip(self._tooltip(index))
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._hovered != -1:
            self._hovered = -1
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            index = self._row_at(int(event.position().y()))
            if 0 <= index < len(self._entries):
                self.barActivated.emit(self._field_name, str(self._entries[index][0]))
        super().mouseReleaseEvent(event)

    def _tooltip(self, index: int) -> str:
        if not (0 <= index < len(self._entries)):
            return ""
        value, count = self._entries[index]
        percent = (count / self._total * 100.0) if self._total else 0.0
        return (
            f"{self._field_name or 'value'} = {value}\n"
            f"{_plural(count, 'object')} — {percent:.1f}% of {self._total:,}\n"
            "Click to copy a filter for this value"
        )


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


class _CardGrid(QWidget):
    """A responsive grid of equal-width cards.

    ``FlowLayout`` cannot be used inside a ``QScrollArea`` because the scroll
    area ignores ``heightForWidth``; recomputing the column count on resize
    gives the same reflow with a height the scroll area understands.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        min_card_width: int = 176,
        spacing: int = 12,
    ) -> None:
        super().__init__(parent)
        _transparent(self)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(spacing)
        self._cards: list[QWidget] = []
        self._min_card_width = min_card_width
        self._columns = 0

    def set_cards(self, cards: Iterable[QWidget]) -> None:
        while self._grid.count():
            self._grid.takeAt(0)
        for card in self._cards:
            card.setParent(None)
            card.deleteLater()
        self._cards = list(cards)
        for card in self._cards:
            card.setParent(self)
            card.show()
        self._columns = 0
        self._reflow()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._reflow()

    def _available_width(self) -> int:
        """Measure the enclosing viewport rather than ourselves.

        Our own width can only grow: once the grid's layout minimum exceeds the
        viewport, the widget never shrinks back, so a column count derived from
        it would ratchet upwards and force a horizontal scrollbar for good.
        """
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                viewport = parent.viewport()
                if viewport is not None:
                    return max(1, viewport.width() - 2)
                break
            parent = parent.parentWidget()
        return max(1, self.width())

    def _reflow(self) -> None:
        if not self._cards:
            return
        spacing = self._grid.spacing()
        available = self._available_width()
        columns = max(1, (available + spacing) // (self._min_card_width + spacing))
        columns = int(min(columns, len(self._cards)))
        if columns == self._columns:
            return
        self._columns = columns
        while self._grid.count():
            self._grid.takeAt(0)
        for index, card in enumerate(self._cards):
            self._grid.addWidget(card, index // columns, index % columns)
        for column in range(max(self._grid.columnCount(), columns)):
            self._grid.setColumnStretch(column, 1 if column < columns else 0)


def _scroll_page() -> tuple[QScrollArea, QWidget, QVBoxLayout]:
    """A vertically scrolling page with a transparent content widget."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    content = _transparent(QWidget())
    layout = QVBoxLayout(content)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(16)
    area.setWidget(content)
    return area, content, layout


def _clear_layout(layout: QVBoxLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget() if item is not None else None
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()


# ---------------------------------------------------------------------------
# Duplicate group card
# ---------------------------------------------------------------------------


class _ThumbTile(QWidget):
    """One image inside a duplicate group: thumbnail plus elided file name."""

    def __init__(
        self,
        image_id: str,
        name: str,
        tooltip: str,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        _transparent(self)
        self.image_id = image_id
        self.setFixedWidth(_THUMB_SIZE + 20)
        self.setToolTip(tooltip)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._thumb = QLabel(self)
        self._thumb.setFixedSize(_THUMB_SIZE + 20, _THUMB_SIZE)
        self._thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb.setPixmap(
            icon("image", size=24, color=tokens.text_muted).pixmap(24, 24)
        )
        layout.addWidget(self._thumb)

        caption = ElidedLabel(name, self)
        caption.setProperty("role", "muted")
        caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(caption)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._thumb.setPixmap(pixmap)


class _DuplicateGroupCard(Card):
    """One duplicate set with its hash and the two actions spec 43 requires."""

    revealRequested = pyqtSignal(str)  # image_id
    removeRequested = pyqtSignal(object)  # the DuplicateGroup

    def __init__(
        self,
        group: Any,
        index: int,
        records: Mapping[str, ImageRecord],
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, margins=(12, 10, 12, 12), spacing=8)
        self.group = group
        self.tiles: list[_ThumbTile] = []

        image_ids = [str(i) for i in _attr(group, "image_ids", []) or []]
        names = [str(n) for n in _attr(group, "image_names", []) or []]
        kind = str(_attr(group, "kind", "duplicate"))
        hash_value = str(_attr(group, "hash_value", ""))
        distance = _attr(group, "distance", None)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        tone = "danger" if kind.lower().startswith("exact") else "warning"
        header.addWidget(Badge(kind.replace("_", " ").upper(), tone, self))

        title = QLabel(f"Group {index}  ·  {_plural(len(image_ids), 'image')}", self)
        title.setProperty("role", "caption")
        header.addWidget(title)

        if distance not in (None, ""):
            header.addWidget(Badge(f"distance {distance}", "info", self))

        digest = ElidedLabel(
            hash_value or "(no hash)", self, mode=Qt.TextElideMode.ElideMiddle
        )
        digest.setProperty("role", "muted")
        digest.setMinimumWidth(96)
        digest.setToolTip(hash_value or "No hash recorded for this group")
        header.addWidget(digest, 1)

        # Button labels stay short so the header still fits when the dialog is
        # docked narrow; the full sentence lives in the tooltip.
        reveal = QPushButton("Reveal", self)
        reveal.setProperty("variant", "ghost")
        reveal.setIcon(icon("search", size=13, color=tokens.text_secondary))
        reveal.setToolTip("Select the first image of this group in the dataset browser")
        reveal.setEnabled(bool(image_ids))
        reveal.clicked.connect(
            lambda: self.revealRequested.emit(image_ids[0]) if image_ids else None
        )
        header.addWidget(reveal)

        removable = max(0, len(image_ids) - 1)
        remove = QPushButton("Remove duplicates", self)
        remove.setProperty("variant", "danger")
        remove.setIcon(icon("delete", size=13, color=tokens.danger))
        remove.setEnabled(removable > 0)
        remove.setToolTip(
            f"Keep the first image and remove the other "
            f"{_plural(removable, 'record')} from the project.\n"
            "No files are deleted from disk."
            if removable
            else "Nothing to remove - this group has a single image."
        )
        remove.clicked.connect(lambda: self.removeRequested.emit(self.group))
        header.addWidget(remove)

        self.add_layout(header)

        strip = _transparent(QWidget(self))
        strip_layout = QHBoxLayout(strip)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        strip_layout.setSpacing(10)

        for position, image_id in enumerate(image_ids[:_TILES_PER_GROUP]):
            name = names[position] if position < len(names) else image_id
            record = records.get(image_id)
            tooltip = str(record.file_path) if record is not None else name
            if position == 0:
                tooltip = f"{tooltip}\n(kept when duplicates are removed)"
            tile = _ThumbTile(image_id, name, tooltip, tokens, strip)
            self.tiles.append(tile)
            strip_layout.addWidget(tile)

        overflow = len(image_ids) - _TILES_PER_GROUP
        if overflow > 0:
            more = QLabel(f"+{overflow:,} more", strip)
            more.setProperty("role", "muted")
            strip_layout.addWidget(more)

        strip_layout.addStretch(1)
        self.add(strip)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class StatisticsDialog(QDialog):
    """Overview / Distributions / Duplicates dashboard for the open project."""

    #: ``(field_name, value)`` -- the browser can turn this into a filter.
    filterRequested = pyqtSignal(str, str)

    #: ``image_id`` -- show this image in the dataset browser.
    revealRequested = pyqtSignal(str)

    #: The freshly computed :class:`DatasetStatistics`, for the caller to cache.
    statisticsReady = pyqtSignal(object)

    def __init__(
        self,
        service: DatasetService,
        statistics_service: Any,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        validation_report: Any = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._statistics_service = statistics_service
        self._tokens = tokens
        self._validation_report = validation_report

        self._stats: DatasetStatistics = DatasetStatistics()
        self._charts: list[DistributionChart] = []
        self._running = False

        self._relay = _WorkerRelay(self)
        self._duplicate_kind = ""
        self._duplicate_running = False
        self._duplicate_cancelled = False
        self._groups: list[Any] = []
        self._shown_groups = 0
        self._group_cards: list[_DuplicateGroupCard] = []
        self._thumb_generation = 0
        self._thumb_cache: dict[str, QPixmap] = {}

        self.setWindowTitle("Dataset Statistics")
        self.setObjectName("StatisticsDialog")
        self.setMinimumSize(880, 600)
        self.resize(1040, 720)
        self.setSizeGripEnabled(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        layout.addWidget(self._build_header())
        layout.addWidget(self._build_progress_strip())

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_overview_tab(), "Overview")
        self._tabs.addTab(self._build_distributions_tab(), "Distributions")
        self._tabs.addTab(self._build_duplicates_tab(), "Duplicates")
        layout.addWidget(self._tabs, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._wire()
        self._render_overview()
        self._render_distributions()
        self._render_duplicates()
        self.refresh()

    # -- construction -------------------------------------------------------

    def _build_header(self) -> QWidget:
        bar = _transparent(QWidget(self))
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)

        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(2)

        title = QLabel("Dataset Statistics", bar)
        title.setProperty("role", "heading")
        text.addWidget(title)

        self._subtitle = QLabel("", bar)
        self._subtitle.setProperty("role", "muted")
        text.addWidget(self._subtitle)
        row.addLayout(text, 1)

        self._refresh_button = QPushButton("Recompute", bar)
        self._refresh_button.setProperty("variant", "primary")
        self._refresh_button.setIcon(
            icon("refresh", size=14, color=self._tokens.accent_text)
        )
        self._refresh_button.setToolTip("Recompute every figure from the current project")
        row.addWidget(self._refresh_button)

        return bar

    def _build_progress_strip(self) -> QWidget:
        strip = _transparent(QWidget(self))
        row = QHBoxLayout(strip)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self._progress_label = QLabel("Computing statistics...", strip)
        self._progress_label.setProperty("role", "muted")
        row.addWidget(self._progress_label)

        self._progress = QProgressBar(strip)
        self._progress.setRange(0, 0)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        row.addWidget(self._progress, 1)

        self._cancel_button = QPushButton("Cancel", strip)
        self._cancel_button.setProperty("variant", "ghost")
        row.addWidget(self._cancel_button)

        strip.setVisible(False)
        self._progress_strip = strip
        return strip

    def _build_overview_tab(self) -> QWidget:
        area, _content, layout = _scroll_page()
        self._overview_grid = _CardGrid(min_card_width=178)
        layout.addWidget(self._overview_grid)

        self._overview_note = QLabel("", area)
        self._overview_note.setProperty("role", "muted")
        self._overview_note.setWordWrap(True)
        layout.addWidget(self._overview_note)
        layout.addStretch(1)
        return area

    def _build_distributions_tab(self) -> QWidget:
        area, _content, layout = _scroll_page()
        self._distribution_layout = layout
        return area

    def _build_duplicates_tab(self) -> QWidget:
        page = _transparent(QWidget(self))
        outer = QVBoxLayout(page)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        controls = Card(page, margins=(12, 10, 12, 10), spacing=8)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self._exact_button = QPushButton("Find Exact Duplicates", page)
        self._exact_button.setIcon(icon("copy", size=14, color=self._tokens.text_secondary))
        self._exact_button.setToolTip(_EXACT_TIP)
        row.addWidget(self._exact_button)

        self._perceptual_button = QPushButton("Find Similar Images", page)
        self._perceptual_button.setIcon(
            icon("image", size=14, color=self._tokens.text_secondary)
        )
        self._perceptual_button.setToolTip(_PERCEPTUAL_TIP)
        row.addWidget(self._perceptual_button)

        algorithm_label = QLabel("Algorithm", page)
        algorithm_label.setProperty("role", "muted")
        row.addWidget(algorithm_label)

        self._algorithm = QComboBox(page)
        self._algorithm.addItem("dHash (gradient)", "dhash")
        self._algorithm.addItem("aHash (average)", "ahash")
        self._algorithm.setToolTip(
            "dHash compares neighbouring pixels and tolerates brightness shifts.\n"
            "aHash compares against the mean and is faster but blunter."
        )
        row.addWidget(self._algorithm)

        threshold_label = QLabel("Max distance", page)
        threshold_label.setProperty("role", "muted")
        row.addWidget(threshold_label)

        self._threshold = QSpinBox(page)
        self._threshold.setRange(0, 32)
        self._threshold.setValue(6)
        self._threshold.setSuffix(" bits")
        self._threshold.setToolTip(
            "Hamming distance between two hashes.\n"
            "0 = identical hash, 6 = visually near-identical, 12+ = loosely similar."
        )
        row.addWidget(self._threshold)
        row.addStretch(1)
        controls.add_layout(row)

        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(0, 0, 0, 0)
        progress_row.setSpacing(8)
        self._duplicate_label = QLabel("Scanning...", page)
        self._duplicate_label.setProperty("role", "muted")
        progress_row.addWidget(self._duplicate_label)
        self._duplicate_progress = QProgressBar(page)
        self._duplicate_progress.setRange(0, 0)
        self._duplicate_progress.setTextVisible(False)
        self._duplicate_progress.setFixedHeight(6)
        progress_row.addWidget(self._duplicate_progress, 1)
        self._duplicate_cancel = QPushButton("Cancel", page)
        self._duplicate_cancel.setProperty("variant", "ghost")
        progress_row.addWidget(self._duplicate_cancel)
        self._duplicate_progress_widget = _transparent(QWidget(page))
        self._duplicate_progress_widget.setLayout(progress_row)
        self._duplicate_progress_widget.setVisible(False)
        controls.add(self._duplicate_progress_widget)

        outer.addWidget(controls)

        self._duplicate_summary = QLabel("", page)
        self._duplicate_summary.setProperty("role", "caption")
        self._duplicate_summary.setWordWrap(True)
        outer.addWidget(self._duplicate_summary)

        area, _content, layout = _scroll_page()
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(10)
        self._duplicate_layout = layout
        outer.addWidget(area, 1)

        return page

    def _wire(self) -> None:
        self._refresh_button.clicked.connect(self.refresh)
        self._cancel_button.clicked.connect(self.cancel)
        self._exact_button.clicked.connect(self._find_exact_duplicates)
        self._perceptual_button.clicked.connect(self._find_perceptual_duplicates)
        self._duplicate_cancel.clicked.connect(self._cancel_duplicates)

        # A new project invalidates both the figures and every duplicate group,
        # whose image ids would otherwise dangle.
        self._service.projectChanged.connect(self._on_project_changed)

        self._relay.duplicatesReady.connect(self._on_duplicates_ready)
        self._relay.duplicatesFailed.connect(self._on_duplicates_failed)
        self._relay.duplicateProgress.connect(self._on_duplicate_progress)
        self._relay.thumbnailReady.connect(self._on_thumbnail_ready)

        for signal_name, slot in (
            ("progress", self._on_progress),
            ("finished", self._on_finished),
            ("failed", self._on_failed),
        ):
            signal = getattr(self._statistics_service, signal_name, None)
            if signal is None:
                logger.warning("statistics service has no %r signal", signal_name)
                continue
            try:
                signal.connect(slot)
            except Exception as exc:  # noqa: BLE001 - keep the dialog usable
                log_exception(logger, f"Could not connect {signal_name}", exc)

    # -- theming ------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Repaint every token-derived colour after a live theme switch."""
        self._tokens = tokens
        self._refresh_button.setIcon(icon("refresh", size=14, color=tokens.accent_text))
        self._exact_button.setIcon(icon("copy", size=14, color=tokens.text_secondary))
        self._perceptual_button.setIcon(
            icon("image", size=14, color=tokens.text_secondary)
        )
        for chart in self._charts:
            chart.set_tokens(tokens)
        self._render_overview()
        self._render_distributions()
        self._render_duplicates()

    # -- statistics ---------------------------------------------------------

    @property
    def statistics(self) -> DatasetStatistics:
        """The most recent snapshot; zeroed until the first run finishes."""
        return self._stats

    @property
    def is_running(self) -> bool:
        return self._running

    def set_validation_report(self, report: Any) -> None:
        """Feed a fresh validation report in; the next run picks it up."""
        self._validation_report = report

    def refresh(self) -> None:
        """Recompute the statistics asynchronously."""
        if self._running:
            return
        runner = getattr(self._statistics_service, "run_async", None)
        if runner is None:
            self._fail("Statistics are unavailable in this build.")
            return
        # The busy state goes up *before* the call: a service that finishes
        # synchronously would otherwise emit ``finished`` first and leave the
        # progress strip stuck on screen afterwards.
        self._running = True
        self._progress.setRange(0, 0)
        self._progress_label.setText("Computing statistics...")
        self._apply_running_state()

        try:
            started = runner(
                self._service.project, validation_report=self._validation_report
            )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            self._running = False
            self._apply_running_state()
            log_exception(logger, "Could not start the statistics run", exc)
            self._fail(f"Could not compute statistics: {exc}")
            return
        if started is False:
            self._running = False
            self._apply_running_state()
            self._fail("A statistics run is already in progress.")

    def cancel(self) -> None:
        """Ask the statistics service to stop."""
        if not self._running:
            return
        self._progress_label.setText("Cancelling...")
        canceller = getattr(self._statistics_service, "cancel", None)
        if canceller is None:
            return
        try:
            canceller()
        except Exception as exc:  # noqa: BLE001
            log_exception(logger, "Could not cancel the statistics run", exc)

    def _apply_running_state(self) -> None:
        self._progress_strip.setVisible(self._running)
        self._refresh_button.setEnabled(not self._running)
        self._cancel_button.setEnabled(self._running)

    def _on_progress(self, done: int, total: int) -> None:
        try:
            if total > 0:
                self._progress.setRange(0, int(total))
                self._progress.setValue(min(int(done), int(total)))
                self._progress_label.setText(f"Computing... {done:,} / {total:,}")
            else:
                self._progress.setRange(0, 0)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Statistics progress update failed", exc)

    def _on_finished(self, stats: Any) -> None:
        self._running = False
        self._apply_running_state()
        try:
            self._stats = stats if isinstance(stats, DatasetStatistics) else DatasetStatistics()
            self._render_overview()
            self._render_distributions()
            self.statisticsReady.emit(self._stats)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not render the statistics", exc)
            self._fail(f"Could not render the statistics: {exc}")

    def _on_failed(self, message: str) -> None:
        self._running = False
        self._apply_running_state()
        self._fail(str(message))

    def _on_project_changed(self, _project: Any) -> None:
        try:
            self._duplicate_cancelled = True
            self._groups = []
            self._shown_groups = 0
            self._thumb_cache.clear()
            self._duplicate_summary.setText("")
            self._render_duplicates()
            self._apply_duplicate_running_state()
            self.refresh()
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not reset the dashboard", exc)

    def _fail(self, message: str) -> None:
        set_property(self._subtitle, "role", "error")
        self._subtitle.setText(message)
        self._service.emit_status(message, Severity.ERROR)

    # -- overview -----------------------------------------------------------

    def _render_overview(self) -> None:
        stats = self._stats
        total = int(_attr(stats, "total_images", 0))
        annotated = int(_attr(stats, "annotated_images", 0))
        objects = int(_attr(stats, "total_annotations", 0))
        errors = int(_attr(stats, "validation_errors", 0))
        warnings = int(_attr(stats, "validation_warnings", 0))
        missing = int(_attr(stats, "missing_files", 0))
        error_images = int(_attr(stats, "error_images", 0))

        def percent_of_images(count: int) -> str:
            return f"{count:,} of {total:,} images ({count / total * 100:.1f}%)" if total else "No images yet"

        specs: list[tuple[str, str, str | None, str]] = [
            ("Total images", _fmt_int(total), None, "Every image record in the project"),
            ("Annotated", _fmt_int(annotated), "success" if annotated else None, percent_of_images(annotated)),
            (
                "Unannotated",
                _fmt_int(_attr(stats, "unannotated_images", 0)),
                "warning" if int(_attr(stats, "unannotated_images", 0)) else None,
                percent_of_images(int(_attr(stats, "unannotated_images", 0))),
            ),
            ("Total objects", _fmt_int(objects), None, "Bounding boxes across the whole dataset"),
            (
                "Objects / image",
                f"{float(_attr(stats, 'average_annotations_per_image', 0.0)):.2f}",
                None,
                "Mean number of objects per image",
            ),
            (
                "Reviewed images",
                _fmt_int(_attr(stats, "reviewed_images", 0)),
                "success" if int(_attr(stats, "reviewed_images", 0)) else None,
                percent_of_images(int(_attr(stats, "reviewed_images", 0))),
            ),
            (
                "Human-edited objects",
                _fmt_int(_attr(stats, "human_edited_annotations", 0)),
                None,
                "Objects a person created or corrected",
            ),
            (
                "AI-generated objects",
                _fmt_int(_attr(stats, "ai_generated_annotations", 0)),
                None,
                "Objects a model produced and a person has not yet edited",
            ),
            (
                "Validation errors",
                _fmt_int(errors),
                "error" if errors else "success",
                "Blocking problems from the last validation run",
            ),
            (
                "Validation warnings",
                _fmt_int(warnings),
                "warning" if warnings else None,
                "Non-blocking problems from the last validation run",
            ),
            (
                "Missing files",
                _fmt_int(missing),
                "error" if missing else None,
                "Records whose image file could not be found on disk",
            ),
            (
                "Images with errors",
                _fmt_int(error_images),
                "error" if error_images else None,
                "Images carrying at least one validation error",
            ),
            (
                "Duplicate groups",
                _fmt_int(_attr(stats, "duplicate_groups", 0)),
                "warning" if int(_attr(stats, "duplicate_groups", 0)) else None,
                "Sets of identical or near-identical images",
            ),
        ]

        cards: list[QWidget] = []
        for label, value, tone, tooltip in specs:
            card = StatCard(label, value, tone=tone)
            card.setToolTip(tooltip)
            cards.append(card)
        self._overview_grid.set_cards(cards)

        project_name = str(getattr(self._service.project, "display_name", "") or "Untitled")
        set_property(self._subtitle, "role", "muted")
        self._subtitle.setText(
            f"{project_name} — {_plural(total, 'image')}, {_plural(objects, 'object')}"
        )

        if total == 0:
            self._overview_note.setText(
                "This project has no images yet. Import a folder to populate the dashboard."
            )
        elif errors or warnings:
            self._overview_note.setText(
                "Validation figures come from the last validation run. "
                "Re-run validation after editing to keep them current."
            )
        else:
            self._overview_note.setText("")
        self._overview_note.setVisible(bool(self._overview_note.text()))

    # -- distributions ------------------------------------------------------

    def _render_distributions(self) -> None:
        layout = self._distribution_layout
        _clear_layout(layout)
        self._charts = []

        stats = self._stats
        distributions: dict[str, dict[str, int]] = dict(
            _attr(stats, "field_distributions", {}) or {}
        )
        review = dict(_attr(stats, "review_distribution", {}) or {})
        numeric: dict[str, dict[str, float]] = dict(
            _attr(stats, "numeric_summaries", {}) or {}
        )
        bbox_summary = dict(_attr(stats, "bbox_area_summary", {}) or {})

        if not (distributions or review or numeric or bbox_summary):
            layout.addWidget(
                EmptyState(
                    "No distributions to show",
                    icon_name="stats",
                    hint=(
                        "Distributions appear once the dataset has annotated fields. "
                        "Import or annotate some images, then recompute."
                    ),
                )
            )
            return

        label_field = str(getattr(self._service.schema, "label_field", "") or "")

        for field_name in sorted(distributions):
            values = distributions[field_name]
            if not values:
                continue
            layout.addWidget(
                self._make_chart_card(
                    field_name,
                    list(values.items()),
                    use_label_colors=(field_name == label_field),
                )
            )

        if review:
            layout.addWidget(
                self._make_chart_card(
                    "review_state",
                    [(str(k).replace("_", " "), int(v)) for k, v in review.items()],
                    use_label_colors=False,
                    title="Review state",
                )
            )

        if numeric:
            layout.addWidget(self._make_numeric_card(numeric))

        if bbox_summary:
            layout.addWidget(self._make_bbox_card(bbox_summary))

        layout.addStretch(1)

    def _make_chart_card(
        self,
        field_name: str,
        entries: Sequence[tuple[str, int]],
        *,
        use_label_colors: bool,
        title: str | None = None,
    ) -> Card:
        card = Card(margins=(14, 12, 14, 14), spacing=8)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        head.addWidget(SectionHeader(title or field_name))
        head.addStretch(1)

        cleaned = [(str(value), int(count)) for value, count in entries]
        total = sum(count for _v, count in cleaned)
        head.addWidget(
            Badge(f"{len(cleaned):,} values · {total:,} objects", "neutral")
        )
        card.add_layout(head)

        ordered = sorted(cleaned, key=lambda item: (-item[1], item[0]))
        shown = ordered[:_MAX_BARS]

        chart = DistributionChart(self._tokens, field_name=field_name)
        chart.set_data(
            field_name, shown, use_label_colors=use_label_colors, total=total
        )
        chart.barActivated.connect(self._on_bar_activated)
        self._charts.append(chart)
        card.add(chart)

        hidden = ordered[_MAX_BARS:]
        if hidden:
            note = QLabel(
                f"+ {len(hidden):,} more values ({sum(c for _v, c in hidden):,} objects) "
                "not shown",
                card,
            )
            note.setProperty("role", "muted")
            card.add(note)

        return card

    def _make_numeric_card(self, numeric: dict[str, dict[str, float]]) -> Card:
        card = Card(margins=(14, 12, 14, 14), spacing=8)
        card.add(SectionHeader("Numeric fields"))

        columns = ["Path", "Min", "Max", "Mean", "Count"]
        table = QTableWidget(len(numeric), len(columns), card)
        table.setHorizontalHeaderLabels(columns)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, len(columns)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)

        for row, path in enumerate(sorted(numeric)):
            summary = numeric[path] or {}
            cells = [
                path,
                _fmt_number(summary.get("min")),
                _fmt_number(summary.get("max")),
                _fmt_number(summary.get("mean")),
                _fmt_number(summary.get("count", summary.get("n"))),
            ]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(
                        int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    )
                table.setItem(row, column, item)

        row_height = max(24, table.verticalHeader().defaultSectionSize())
        table.setFixedHeight(
            table.horizontalHeader().height() + len(numeric) * row_height + 8
        )
        card.add(table)
        return card

    def _make_bbox_card(self, summary: dict[str, float]) -> Card:
        card = Card(margins=(14, 12, 14, 14), spacing=6)
        card.add(SectionHeader("Bounding box area"))
        for key in sorted(summary):
            row = KeyValueRow(
                str(key).replace("_", " ").capitalize(),
                _fmt_number(summary[key]),
                card,
                key_width=140,
            )
            card.add(row)
        note = QLabel("Areas are in pixels² unless the service states otherwise.", card)
        note.setProperty("role", "muted")
        card.add(note)
        return card

    def _on_bar_activated(self, field_name: str, value: str) -> None:
        """Copy a reusable filter and tell the browser what was clicked."""
        try:
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(value)
            self.filterRequested.emit(field_name, value)
            self._service.emit_status(
                f'Copied "{value}" — paste it into the browser search box to '
                f"see every {field_name} = {value}.",
                Severity.INFO,
            )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not copy the filter value", exc)

    # -- duplicates ---------------------------------------------------------

    def _find_exact_duplicates(self) -> None:
        finder = getattr(self._statistics_service, "find_exact_duplicates", None)
        if finder is None:
            self._duplicate_summary.setText("Exact duplicate detection is unavailable.")
            return

        def work(progress_cb: Callable[..., None]) -> Any:
            return finder(
                self._service.project, compute_missing=True, progress_cb=progress_cb
            )

        self._start_duplicate_scan("exact", work, "Hashing images (SHA-256)...")

    def _find_perceptual_duplicates(self) -> None:
        finder = getattr(self._statistics_service, "find_perceptual_duplicates", None)
        if finder is None:
            self._duplicate_summary.setText(
                "Perceptual duplicate detection is unavailable."
            )
            return
        algorithm = str(self._algorithm.currentData() or "dhash")
        threshold = int(self._threshold.value())

        def work(progress_cb: Callable[..., None]) -> Any:
            return finder(
                self._service.project,
                threshold=threshold,
                algorithm=algorithm,
                progress_cb=progress_cb,
            )

        self._start_duplicate_scan(
            "perceptual", work, f"Computing {algorithm} hashes..."
        )

    def _start_duplicate_scan(
        self, kind: str, work: Callable[[Callable[..., None]], Any], message: str
    ) -> None:
        if self._duplicate_running:
            return
        if self._service.image_count == 0:
            self._duplicate_summary.setText(
                "There are no images in this project to compare."
            )
            return
        self._duplicate_kind = kind
        self._duplicate_running = True
        self._duplicate_cancelled = False
        self._duplicate_progress.setRange(0, 0)
        self._duplicate_label.setText(message)
        self._apply_duplicate_running_state()
        try:
            QThreadPool.globalInstance().start(
                _DuplicateTask(
                    self._relay, kind, work, lambda: self._duplicate_cancelled
                )
            )
        except Exception as exc:  # noqa: BLE001 - never strand the busy state
            log_exception(logger, "Could not queue the duplicate scan", exc)
            self._duplicate_running = False
            self._apply_duplicate_running_state()
            self._duplicate_summary.setText(f"Could not start the scan: {exc}")

    def _cancel_duplicates(self) -> None:
        if not self._duplicate_running:
            return
        self._duplicate_cancelled = True
        self._duplicate_label.setText("Cancelling...")
        canceller = getattr(self._statistics_service, "cancel", None)
        if canceller is None:
            return
        try:
            canceller()
        except Exception as exc:  # noqa: BLE001
            log_exception(logger, "Could not cancel the duplicate scan", exc)

    def _apply_duplicate_running_state(self) -> None:
        running = self._duplicate_running
        self._duplicate_progress_widget.setVisible(running)
        no_images = self._service.image_count == 0
        self._exact_button.setEnabled(not running and not no_images)
        self._perceptual_button.setEnabled(not running and not no_images)
        self._algorithm.setEnabled(not running)
        self._threshold.setEnabled(not running)
        self._duplicate_cancel.setEnabled(running)
        # Restore the real explanations once images come back, or the buttons
        # keep claiming the project is empty for the rest of the session.
        self._exact_button.setToolTip(_NO_IMAGES_TIP if no_images else _EXACT_TIP)
        self._perceptual_button.setToolTip(
            _NO_IMAGES_TIP if no_images else _PERCEPTUAL_TIP
        )

    def _on_duplicate_progress(self, done: int, total: int) -> None:
        try:
            if total > 0:
                self._duplicate_progress.setRange(0, int(total))
                self._duplicate_progress.setValue(min(int(done), int(total)))
            else:
                self._duplicate_progress.setRange(0, 0)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Duplicate progress update failed", exc)

    def _on_duplicates_ready(self, kind: str, groups: Any) -> None:
        self._duplicate_running = False
        self._apply_duplicate_running_state()
        try:
            self._groups = list(groups or ())
            self._shown_groups = 0
            self._render_duplicates()
            images = sum(len(_attr(g, "image_ids", []) or []) for g in self._groups)
            if self._groups:
                self._duplicate_summary.setText(
                    f"{_plural(len(self._groups), 'group')} covering "
                    f"{_plural(images, 'image')} ({kind} match)."
                )
            else:
                self._duplicate_summary.setText(
                    f"No {kind} duplicates found across "
                    f"{_plural(self._service.image_count, 'image')}."
                )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not render the duplicate groups", exc)
            self._duplicate_summary.setText(f"Could not render the results: {exc}")

    def _on_duplicates_failed(self, kind: str, message: str) -> None:
        self._duplicate_running = False
        self._apply_duplicate_running_state()
        if not message:
            self._duplicate_summary.setText(f"The {kind} scan was cancelled.")
            return
        self._duplicate_summary.setText(f"The {kind} scan failed: {message}")
        self._service.emit_status(f"Duplicate scan failed: {message}", Severity.ERROR)

    def _render_duplicates(self) -> None:
        layout = self._duplicate_layout
        _clear_layout(layout)
        self._group_cards = []

        if not self._groups:
            layout.addWidget(
                EmptyState(
                    "No duplicate scan yet",
                    icon_name="copy",
                    hint=(
                        "Exact matching hashes every file with SHA-256. "
                        "Similar matching compares perceptual hashes, so it also "
                        "finds re-encoded and resized copies."
                    ),
                )
            )
            return

        self._shown_groups = min(
            max(self._shown_groups, _GROUP_PAGE), len(self._groups)
        )
        records = self._record_index()
        for index, group in enumerate(self._groups[: self._shown_groups], start=1):
            card = _DuplicateGroupCard(group, index, records, self._tokens)
            card.revealRequested.connect(self._on_reveal)
            card.removeRequested.connect(self._on_remove_group)
            self._group_cards.append(card)
            layout.addWidget(card)

        remaining = len(self._groups) - self._shown_groups
        if remaining > 0:
            more = QPushButton(
                f"Show {min(remaining, _GROUP_PAGE):,} more of {remaining:,} groups"
            )
            more.setProperty("variant", "ghost")
            more.clicked.connect(self._show_more_groups)
            layout.addWidget(more)

        layout.addStretch(1)
        self._request_thumbnails(records)

    def _show_more_groups(self) -> None:
        self._shown_groups = min(self._shown_groups + _GROUP_PAGE, len(self._groups))
        self._render_duplicates()

    def _record_index(self) -> dict[str, ImageRecord]:
        """One ``id -> record`` map per render pass.

        ``DatasetService.image_by_id`` rebuilds its index on every call, so
        resolving several hundred tiles one at a time is O(images) each time
        and would stall the GUI thread on a large project.
        """
        return {record.id: record for record in self._service.dataset.images}

    def _request_thumbnails(
        self, records: Mapping[str, ImageRecord] | None = None
    ) -> None:
        """Decode thumbnails for the visible groups only, off the GUI thread."""
        if records is None:
            records = self._record_index()
        self._thumb_generation += 1
        generation = self._thumb_generation
        targets: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for card in self._group_cards:
            for tile in card.tiles:
                cached = self._thumb_cache.get(tile.image_id)
                if cached is not None:
                    tile.set_pixmap(cached)
                    continue
                if tile.image_id in seen:
                    continue
                record = records.get(tile.image_id)
                if record is None:
                    continue
                seen.add(tile.image_id)
                targets.append((tile.image_id, record.file_path))
        if not targets:
            return
        try:
            QThreadPool.globalInstance().start(
                _ThumbnailTask(self._relay, generation, targets)
            )
        except Exception as exc:  # noqa: BLE001 - thumbnails are cosmetic
            log_exception(logger, "Could not queue thumbnail decoding", exc)

    def _on_thumbnail_ready(self, payload: Any) -> None:
        try:
            if not isinstance(payload, _ThumbPayload):
                return
            if payload.generation != self._thumb_generation:
                return
            pixmap = _pixmap_from_payload(payload)
            if pixmap is None:
                return
            self._thumb_cache[payload.image_id] = pixmap
            for card in self._group_cards:
                for tile in card.tiles:
                    if tile.image_id == payload.image_id:
                        tile.set_pixmap(pixmap)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not apply a thumbnail", exc)

    def _on_reveal(self, image_id: str) -> None:
        try:
            self.revealRequested.emit(image_id)
            self._service.set_current_image_id(image_id)
            record = self._service.image_by_id(image_id)
            if record is not None:
                self._service.emit_status(
                    f"Showing {record.file_name} in the dataset browser.", Severity.INFO
                )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not reveal the image", exc, image_id=image_id)

    def _on_remove_group(self, group: Any) -> None:
        """Remove every record after the first, with an explicit confirmation."""
        try:
            image_ids = [str(i) for i in _attr(group, "image_ids", []) or []]
            names = [str(n) for n in _attr(group, "image_names", []) or []]
            if len(image_ids) < 2:
                return

            kept = names[0] if names else image_ids[0]
            doomed_ids = image_ids[1:]
            doomed_names = names[1:] if len(names) > 1 else doomed_ids
            preview = "\n".join(f"  • {n}" for n in doomed_names[:12])
            if len(doomed_names) > 12:
                preview += f"\n  • … and {len(doomed_names) - 12:,} more"

            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Remove duplicate records")
            box.setText(
                f"Remove {_plural(len(doomed_ids), 'image record')} from this project?"
            )
            box.setInformativeText(
                f"{kept} is kept. These records will be removed from the project, "
                "together with any annotations they carry:\n\n"
                f"{preview}\n\n"
                "No files are deleted from disk — only the project's references "
                "to them. This cannot be undone from the edit history."
            )
            box.setStandardButtons(
                QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes
            )
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            remove_button = box.button(QMessageBox.StandardButton.Yes)
            if remove_button is not None:
                remove_button.setText("Remove records")
                remove_button.setProperty("variant", "danger")
            if box.exec() != QMessageBox.StandardButton.Yes:
                return

            removed = sum(1 for image_id in doomed_ids if self._service.remove_image(image_id))
            self._prune_groups(set(doomed_ids))
            self._render_duplicates()
            self._service.emit_status(
                f"Removed {_plural(removed, 'record')} from the project. "
                "No files were deleted from disk.",
                Severity.WARNING,
            )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not remove the duplicate records", exc)
            self._service.emit_status(
                f"Could not remove the duplicate records: {exc}", Severity.ERROR
            )

    def _prune_groups(self, removed_ids: set[str]) -> None:
        """Drop removed records from every group and discard groups of one."""
        surviving: list[Any] = []
        for group in self._groups:
            ids = [str(i) for i in _attr(group, "image_ids", []) or []]
            names = [str(n) for n in _attr(group, "image_names", []) or []]
            keep_positions = [i for i, image_id in enumerate(ids) if image_id not in removed_ids]
            if len(keep_positions) < 2:
                continue
            try:
                group.image_ids = [ids[i] for i in keep_positions]
                if names:
                    group.image_names = [
                        names[i] for i in keep_positions if i < len(names)
                    ]
            except Exception:  # noqa: BLE001 - a frozen group is simply dropped
                if any(image_id in removed_ids for image_id in ids):
                    continue
            surviving.append(group)
        self._groups = surviving
        self._shown_groups = min(self._shown_groups, len(self._groups))

    # -- lifecycle ----------------------------------------------------------

    def reject(self) -> None:  # noqa: D102 - Qt API
        self._stop_work()
        super().reject()

    def accept(self) -> None:  # noqa: D102 - Qt API
        self._stop_work()
        super().accept()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._stop_work()
        super().closeEvent(event)

    def _stop_work(self) -> None:
        """Stop background work so a closed dialog cannot keep the pool busy."""
        self._duplicate_cancelled = True
        self._thumb_generation += 1
        if self._running:
            self.cancel()
