"""Augmentation pipeline editor.

The pipeline is data (:mod:`app.models.augmentation`); this dialog is the only
place a user assembles it. Three things shape the design:

* **Everything is generated from the spec.** The operation list comes from
  :data:`~app.models.augmentation.OP_SPECS` and each parameter control is built
  from that operation's ``(min, max, default, step)`` tuple. Adding an
  operation to the model must never mean editing this file.
* **The preview draws the boxes.** Augmentation fails silently: pixels move,
  boxes stay, and the exported dataset teaches a detector the wrong thing. The
  only way a user can be sure the two moved together is to see the boxes on the
  augmented image, so the before/after views paint them on both.
* **Nothing reaches the project until Apply.** The whole edit happens on a deep
  copy; Cancel is guaranteed to change nothing.

The export flag (``ExportConfig.augment_on_export``) is mirrored from the
master checkbox on Apply, because the export service requires *both* it and an
active pipeline -- a switch labelled "enable augmentation on export" that left
the export untouched would be a lie.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from PIL import Image
from PyQt6.QtCore import (
    QEvent,
    QModelIndex,
    QRect,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import Severity
from app.models.annotation import Annotation, BBox
from app.models.augmentation import (
    OP_SPECS,
    AugmentationKind,
    AugmentationOp,
    AugmentationPipeline,
    default_pipeline,
)
from app.models.dataset import ImageRecord
from app.services.augmentation_service import AugmentationResult, AugmentationService
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens, label_color, with_alpha
from app.ui.widgets.common import (
    Badge,
    Card,
    EmptyState,
    IconButton,
    SectionHeader,
    Separator,
    set_property,
)
from app.utils.image_utils import load_image, pil_to_qimage_args
from app.utils.logging import get_logger, log_exception

logger = get_logger(__name__)

__all__ = ["AugmentationDialog", "edit_augmentation"]


#: Dragging a slider must not re-render per tick.
_PREVIEW_DEBOUNCE_MS = 250

#: The preview works on a downscaled copy so a 40-megapixel scan cannot stall
#: the dialog. Boxes are scaled by the same factor, so what is drawn is still
#: exactly what the export would produce.
_PREVIEW_MAX_EDGE = 700

#: Characters Windows and POSIX both refuse in a file name.
_ILLEGAL_NAME_CHARS = '<>:"/\\|?*'

_ROLE_KIND = int(Qt.ItemDataRole.UserRole)
_ROLE_LABEL = _ROLE_KIND + 1
_ROLE_GEOMETRIC = _ROLE_KIND + 2
_ROLE_PROBABILITY = _ROLE_KIND + 3

_CHECK_SIZE = 15


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _pretty(name: str) -> str:
    """``max_degrees`` -> ``Max degrees`` for a spec-generated caption."""
    return name.replace("_", " ").strip().capitalize()


def _decimals_for(step: float) -> int:
    """How many decimals a spin box needs to show ``step`` exactly."""
    text = f"{float(step):.6f}".rstrip("0")
    if "." not in text:
        return 0
    return min(3, len(text.split(".", 1)[1]))


def _format_number(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}" if decimals else f"{int(round(value))}"


def _is_checked(value: Any) -> bool:
    """Normalise a ``CheckStateRole`` payload, which arrives as a plain int."""
    if isinstance(value, int):
        return value == Qt.CheckState.Checked.value
    return value == Qt.CheckState.Checked


def _pixmap_from_pil(image: Image.Image) -> QPixmap | None:
    """Convert an in-memory PIL image for painting. GUI thread only.

    ``QImage`` wraps the buffer without owning it, so the copy is mandatory:
    it detaches the pixels before ``data`` becomes collectable.
    """
    try:
        data, width, height, bytes_per_line, fmt = pil_to_qimage_args(image)
    except Exception as exc:  # noqa: BLE001 - a preview must never kill the dialog
        logger.debug("preview conversion failed: %s", exc)
        return None
    if width <= 0 or height <= 0:
        return None
    image_format = (
        QImage.Format.Format_RGBA8888
        if fmt == "RGBA8888"
        else QImage.Format.Format_RGB888
    )
    buffer = data  # strong reference for the lifetime of the QImage
    wrapped = QImage(buffer, width, height, bytes_per_line, image_format)
    if wrapped.isNull():
        return None
    owned = wrapped.copy()
    del wrapped
    pixmap = QPixmap.fromImage(owned)
    return None if pixmap.isNull() else pixmap


def _scaled_annotations(
    annotations: Sequence[Annotation], scale_x: float, scale_y: float
) -> list[Annotation]:
    """Copies of ``annotations`` mapped into a downscaled preview image."""
    result: list[Annotation] = []
    for annotation in annotations:
        clone = annotation.model_copy(deep=True)
        box = clone.bbox
        if box is not None:
            clone.bbox = BBox(
                x1=box.x1 * scale_x,
                y1=box.y1 * scale_y,
                x2=box.x2 * scale_x,
                y2=box.y2 * scale_y,
            )
        result.append(clone)
    return result


# ---------------------------------------------------------------------------
# Operation list delegate
# ---------------------------------------------------------------------------


class _OpItemDelegate(QStyledItemDelegate):
    """Paints ``[x] Label   (geometry)  50%`` rows for the operation list.

    A delegate rather than ``setItemWidget`` so that rebuilding the list after
    a reorder cannot leave orphaned widgets behind, and so the check indicator
    matches the one the global stylesheet draws for a real ``QCheckBox``.
    """

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802
        return QSize(200, self._tokens.row_height + 12)

    def _check_rect(self, row: QRect) -> QRect:
        top = row.center().y() - _CHECK_SIZE // 2
        return QRect(row.left() + self._tokens.space_sm, top, _CHECK_SIZE, _CHECK_SIZE)

    def paint(  # noqa: N802 - Qt API
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        t = self._tokens
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = option.rect.adjusted(2, 1, -2, -1)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected or hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t.bg_selected if selected else t.bg_hover))
            painter.drawRoundedRect(rect, t.radius_md, t.radius_md)

        enabled = _is_checked(index.data(Qt.ItemDataRole.CheckStateRole))
        geometric = bool(index.data(_ROLE_GEOMETRIC))
        label = str(index.data(_ROLE_LABEL) or "")
        probability = float(index.data(_ROLE_PROBABILITY) or 0.0)

        # Check indicator, matching QCheckBox::indicator in the global sheet:
        # a 15px rounded square that fills with the accent when checked.
        check = self._check_rect(rect)
        painter.setPen(QPen(QColor(t.accent if enabled else t.border_strong), 1))
        painter.setBrush(QColor(t.accent if enabled else t.bg_input))
        painter.drawRoundedRect(
            QRectF(check).adjusted(0.5, 0.5, -0.5, -0.5), t.radius_sm, t.radius_sm
        )

        pill_font = QFont(option.font)
        pill_font.setPointSize(max(7, t.font_size_xs))
        pill_metrics = QFontMetrics(pill_font)
        pill_height = pill_metrics.height() + 2
        pill_top = rect.center().y() - pill_height // 2

        right = rect.right() - t.space_sm

        # Probability, right-aligned so the column reads as a column.
        prob_text = f"{probability * 100:.0f}%"
        prob_width = pill_metrics.horizontalAdvance("100%") + 2
        painter.setFont(pill_font)
        painter.setPen(QColor(t.text_secondary if enabled else t.text_disabled))
        painter.drawText(
            right - prob_width,
            rect.top(),
            prob_width,
            rect.height(),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
            prob_text,
        )
        right -= prob_width + t.space_sm

        kind_text = "geometry" if geometric else "pixels"
        pill_width = pill_metrics.horizontalAdvance(kind_text) + 2 * t.space_sm
        pill_left = right - pill_width
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.warning_bg if geometric else t.bg_active))
        painter.drawRoundedRect(
            pill_left, pill_top, pill_width, pill_height, t.radius_sm, t.radius_sm
        )
        painter.setPen(QColor(t.warning if geometric else t.text_secondary))
        painter.drawText(
            pill_left,
            pill_top,
            pill_width,
            pill_height,
            int(Qt.AlignmentFlag.AlignCenter),
            kind_text,
        )
        right = pill_left - t.space_xs

        text_left = check.right() + t.space_sm
        available = max(24, right - text_left)
        name_font = QFont(option.font)
        metrics = QFontMetrics(name_font)
        elided = metrics.elidedText(label, Qt.TextElideMode.ElideRight, available)
        painter.setFont(name_font)
        painter.setPen(QColor(t.text_primary if enabled else t.text_muted))
        painter.drawText(
            text_left,
            rect.top(),
            available,
            rect.height(),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            elided,
        )
        painter.restore()

    def editorEvent(  # noqa: N802 - Qt API
        self,
        event: QEvent,
        model: Any,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> bool:
        """Toggle the hand-painted check box on click or Space.

        The base implementation keys off the check rect *it* would have laid
        out; since the indicator is painted here, the hit test has to be too or
        the two would disagree by a few pixels.
        """
        if not (index.flags() & Qt.ItemFlag.ItemIsUserCheckable):
            return False

        toggle = False
        if event.type() == QEvent.Type.MouseButtonRelease:
            button = getattr(event, "button", None)
            position = getattr(event, "position", None)
            if (
                button is not None
                and position is not None
                and button() == Qt.MouseButton.LeftButton
            ):
                row = option.rect.adjusted(2, 1, -2, -1)
                toggle = self._check_rect(row).contains(position().toPoint())
        elif event.type() == QEvent.Type.KeyPress:
            key = getattr(event, "key", None)
            toggle = key is not None and key() in (
                Qt.Key.Key_Space.value,
                Qt.Key.Key_Select.value,
            )

        if not toggle:
            return False
        checked = _is_checked(index.data(Qt.ItemDataRole.CheckStateRole))
        new_state = Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked
        return bool(model.setData(index, new_state, Qt.ItemDataRole.CheckStateRole))


# ---------------------------------------------------------------------------
# Parameter control
# ---------------------------------------------------------------------------


class _ParamRow(QWidget):
    """A slider + spin box pair generated from one ``OpSpec`` parameter.

    The slider works in integer steps of the spec's ``step`` so the two halves
    can never disagree about a value the model would refuse.
    """

    valueChanged = pyqtSignal(str, float)

    def __init__(
        self,
        name: str,
        bounds: tuple[float, float, float, float],
        value: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._ready = False
        self._name = name
        minimum, maximum, default, step = (float(part) for part in bounds)
        if maximum < minimum:
            maximum = minimum
        step = step if step > 0 else max(0.01, (maximum - minimum) / 100.0)

        self._minimum = minimum
        self._maximum = maximum
        self._step = step
        self._decimals = _decimals_for(step)
        self._steps = max(1, int(round((maximum - minimum) / step)))

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        caption = QLabel(_pretty(name), self)
        caption.setProperty("role", "caption")
        caption.setMinimumWidth(88)
        caption.setMaximumWidth(140)
        row.addWidget(caption)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setRange(0, self._steps)
        self._slider.setPageStep(max(1, self._steps // 10))
        row.addWidget(self._slider, 1)

        self._spin = QDoubleSpinBox(self)
        self._spin.setDecimals(self._decimals)
        self._spin.setRange(minimum, maximum)
        self._spin.setSingleStep(step)
        self._spin.setKeyboardTracking(False)
        self._spin.setFixedWidth(84)
        row.addWidget(self._spin)

        hint = (
            f"{_pretty(name)}: {_format_number(minimum, self._decimals)} to "
            f"{_format_number(maximum, self._decimals)}, "
            f"default {_format_number(default, self._decimals)}."
        )
        for widget in (caption, self._slider, self._spin):
            widget.setToolTip(hint)

        self.set_value(value)
        # Wire only once every widget exists: Qt fires valueChanged during
        # construction and a slot reaching a half-built row is a hard abort.
        self._slider.valueChanged.connect(self._on_slider)
        self._spin.valueChanged.connect(self._on_spin)
        self._ready = True

    @property
    def param_name(self) -> str:
        return self._name

    def value(self) -> float:
        return float(self._spin.value())

    def set_value(self, value: float) -> None:
        clamped = min(self._maximum, max(self._minimum, float(value)))
        with QSignalBlocker(self._spin):
            self._spin.setValue(clamped)
        with QSignalBlocker(self._slider):
            self._slider.setValue(self._index_for(clamped))

    def _index_for(self, value: float) -> int:
        index = int(round((value - self._minimum) / self._step))
        return max(0, min(self._steps, index))

    def _value_for(self, index: int) -> float:
        return min(self._maximum, self._minimum + index * self._step)

    def _on_slider(self, index: int) -> None:
        if not self._ready:
            return
        value = self._value_for(index)
        with QSignalBlocker(self._spin):
            self._spin.setValue(value)
        self.valueChanged.emit(self._name, value)

    def _on_spin(self, value: float) -> None:
        if not self._ready:
            return
        with QSignalBlocker(self._slider):
            self._slider.setValue(self._index_for(value))
        self.valueChanged.emit(self._name, float(value))


class _CautionStrip(QWidget):
    """A warning-toned line of guidance, hidden when there is nothing to say.

    The cautions carry the real expertise in this dialog ("avoid a horizontal
    flip when left/right is part of the label"), so they are shown next to the
    control they are about rather than buried in a tooltip.
    """

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self._glyph = QLabel(self)
        self._glyph.setPixmap(icon("warning", size=14, color=tokens.warning).pixmap(14, 14))
        self._glyph.setFixedWidth(16)
        row.addWidget(self._glyph, 0, Qt.AlignmentFlag.AlignTop)

        self._text = QLabel("", self)
        self._text.setProperty("role", "warning")
        self._text.setWordWrap(True)
        row.addWidget(self._text, 1)

        self.setVisible(False)

    def set_text(self, text: str) -> None:
        self._text.setText(text)
        self.setVisible(bool(text))

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._glyph.setPixmap(icon("warning", size=14, color=tokens.warning).pixmap(14, 14))


# ---------------------------------------------------------------------------
# Preview view
# ---------------------------------------------------------------------------


class _BoxedImageView(QWidget):
    """An image with its bounding boxes painted on top.

    Drawing the boxes is the entire point: a preview of augmented *pixels*
    proves nothing, because the failure mode of augmentation is boxes that
    stayed behind. Colours come from :func:`app.ui.theme.label_color` so a box
    here is the same colour as the same box on the canvas.
    """

    def __init__(
        self,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        placeholder: str = "Nothing to show",
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._placeholder = placeholder
        self._pixmap: QPixmap | None = None
        self._boxes: list[tuple[BBox, str, str]] = []
        self._source_size = (0, 0)
        self.setMinimumHeight(140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # -- content ---------------------------------------------------------

    def set_content(
        self,
        image: Image.Image | None,
        annotations: Sequence[Annotation],
        label_field: str,
    ) -> None:
        if image is None:
            self._pixmap = None
            self._boxes = []
            self._source_size = (0, 0)
        else:
            self._pixmap = _pixmap_from_pil(image)
            self._source_size = (image.width, image.height)
            self._boxes = [
                (
                    annotation.bbox,
                    annotation.display_label(label_field),
                    label_color(annotation.display_label(label_field)),
                )
                for annotation in annotations
                if annotation.bbox is not None
            ]
        self.update()

    def clear(self) -> None:
        self.set_content(None, [], "label")

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.update()

    def source_size(self) -> tuple[int, int]:
        return self._source_size

    # -- painting --------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 - Qt API
        t = self._tokens
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            painter.setPen(QPen(QColor(t.border), 1))
            painter.setBrush(QColor(t.canvas_bg))
            painter.drawRoundedRect(frame, t.radius_md, t.radius_md)

            if self._pixmap is None or self._pixmap.isNull():
                painter.setPen(QColor(t.text_muted))
                painter.drawText(
                    self.rect(),
                    int(Qt.AlignmentFlag.AlignCenter),
                    self._placeholder,
                )
                return

            content = QRectF(self.rect()).adjusted(6, 6, -6, -6)
            scale = min(
                content.width() / self._pixmap.width(),
                content.height() / self._pixmap.height(),
            )
            width = self._pixmap.width() * scale
            height = self._pixmap.height() * scale
            target = QRectF(
                content.left() + (content.width() - width) / 2.0,
                content.top() + (content.height() - height) / 2.0,
                width,
                height,
            )
            painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            self._paint_boxes(painter, target, scale)
        finally:
            painter.end()

    def _paint_boxes(self, painter: QPainter, target: QRectF, scale: float) -> None:
        t = self._tokens
        font = QFont(self.font())
        font.setPointSize(max(7, t.font_size_xs))
        metrics = QFontMetrics(font)
        backdrop = with_alpha(t.bg_base, 190)

        for box, label, colour in self._boxes:
            rect = QRectF(
                target.left() + box.x1 * scale,
                target.top() + box.y1 * scale,
                max(1.0, box.width * scale),
                max(1.0, box.height * scale),
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(colour), 2.0))
            painter.drawRect(rect)

            if rect.width() < 34 or not label:
                continue
            text = metrics.elidedText(
                label, Qt.TextElideMode.ElideRight, int(rect.width()) - 4
            )
            text_width = metrics.horizontalAdvance(text) + 6
            text_height = metrics.height() + 2
            top = rect.top() - text_height - 1
            if top < target.top():
                top = rect.top() + 1
            chip = QRectF(rect.left(), top, text_width, text_height)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(backdrop)
            painter.drawRoundedRect(chip, t.radius_sm, t.radius_sm)
            painter.setFont(font)
            painter.setPen(QColor(colour))
            painter.drawText(chip, int(Qt.AlignmentFlag.AlignCenter), text)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class AugmentationDialog(QDialog):
    """Edit the project's augmentation pipeline on a deep copy.

    Only :meth:`_on_apply` writes to the project, so Cancel (and Esc) leave it
    byte-for-byte as it was.
    """

    #: Emitted with the committed :class:`AugmentationPipeline` after Apply.
    pipelineApplied = pyqtSignal(object)

    def __init__(
        self,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        # Guard first: Qt fires toggled/valueChanged while the widgets are
        # still being built, and a slot touching a not-yet-created widget is a
        # hard abort in PyQt rather than a catchable exception.
        self._ready = False
        self._loading = True

        self._service = service
        self._tokens = tokens
        self._applied = False

        pipeline = service.project.augmentation
        self._original: AugmentationPipeline = pipeline.model_copy(deep=True)
        self._edited: AugmentationPipeline = pipeline.model_copy(deep=True)
        self._original_export_flag = bool(
            getattr(service.project.export_config, "augment_on_export", False)
        )

        self._param_rows: list[_ParamRow] = []
        self._source_image: Image.Image | None = None
        self._source_annotations: list[Annotation] = []
        self._source_id: str | None = None
        self._source_error = ""
        self._preview_seed = (
            self._edited.seed
            if self._edited.seed is not None
            else random.randrange(1, 1_000_000)
        )

        self.setWindowTitle("Augmentation")
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(1000, 640)
        self.resize(1280, 800)

        # Timers before the UI: building it wires slots that schedule a redraw.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(_PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self._build_ui()

        self._service.currentImageChanged.connect(self._on_current_image_changed)
        self._service.annotationsChanged.connect(self._on_annotations_changed)

        self._ready = True
        self._loading = False
        self._reload_ui()
        # Paint once immediately: the debounce exists for slider drags, not for
        # the first frame, and an empty pane on open reads as broken.
        self._refresh_preview()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        root.addWidget(self._build_header())

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.addWidget(self._build_operations_pane())
        self._splitter.addWidget(self._build_properties_pane())
        self._splitter.addWidget(self._build_preview_pane())
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setStretchFactor(2, 1)
        self._splitter.setSizes([290, 460, 460])
        root.addWidget(self._splitter, 1)

        root.addWidget(Separator(self))
        root.addLayout(self._build_footer())

    def _build_header(self) -> QWidget:
        card = Card(self, elevated=True, margins=(14, 12, 14, 12), spacing=8)

        top = QHBoxLayout()
        top.setSpacing(10)

        self._header_icon = QLabel(card)
        self._header_icon.setPixmap(
            icon("sliders", size=22, color=self._tokens.accent).pixmap(22, 22)
        )
        self._header_icon.setFixedWidth(24)
        top.addWidget(self._header_icon, 0, Qt.AlignmentFlag.AlignTop)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        heading = QLabel("Augmentation", card)
        heading.setProperty("role", "heading")
        titles.addWidget(heading)
        caption = QLabel(
            "Generate extra training variants on export. Geometric operations "
            "move the bounding boxes with the pixels; check the preview before "
            "you trust a new one.",
            card,
        )
        caption.setProperty("role", "caption")
        caption.setWordWrap(True)
        titles.addWidget(caption)
        top.addLayout(titles, 1)

        self._enable_box = QCheckBox("Enable augmentation on export", card)
        self._enable_box.setToolTip(
            "Off, the export writes the dataset unchanged. On, every image also "
            "produces the variants configured below."
        )
        self._enable_box.toggled.connect(self._on_enabled_toggled)
        top.addWidget(self._enable_box, 0, Qt.AlignmentFlag.AlignTop)
        card.add_layout(top)

        self._summary = QLabel("", card)
        self._summary.setProperty("role", "muted")
        self._summary.setWordWrap(True)
        card.add(self._summary)
        return card

    # -- left ------------------------------------------------------------

    def _build_operations_pane(self) -> QWidget:
        panel = QWidget(self._splitter)
        panel.setMinimumWidth(250)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(6)
        layout.addWidget(SectionHeader("Operations", panel))

        self._list = QListWidget(panel)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self._list.setMouseTracking(True)
        self._list.setToolTip(
            "Operations run top to bottom. Order matters: a crop after a rotate "
            "is not the same picture as a crop before it."
        )
        self._delegate = _OpItemDelegate(self._tokens, self._list)
        self._list.setItemDelegate(self._delegate)
        self._list.currentRowChanged.connect(self._on_current_row_changed)
        self._list.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self._list, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(4)

        self._add_button = QPushButton("Add", panel)
        self._add_button.setIcon(icon("add", size=15))
        self._add_button.setProperty("variant", "primary")
        self._add_menu = QMenu(self._add_button)
        self._add_menu.setToolTipsVisible(True)
        self._add_menu.aboutToShow.connect(self._populate_add_menu)
        self._add_button.setMenu(self._add_menu)
        buttons.addWidget(self._add_button)
        buttons.addStretch(1)

        self._remove_button = IconButton(
            "delete", "Remove the selected operation from the pipeline", panel
        )
        self._remove_button.clicked.connect(self._on_remove_op)
        buttons.addWidget(self._remove_button)

        self._up_button = IconButton("chevron_up", "Run this operation earlier", panel)
        self._up_button.clicked.connect(lambda: self._move_current(-1))
        buttons.addWidget(self._up_button)

        self._down_button = IconButton("chevron_down", "Run this operation later", panel)
        self._down_button.clicked.connect(lambda: self._move_current(1))
        buttons.addWidget(self._down_button)
        layout.addLayout(buttons)
        return panel

    # -- middle ----------------------------------------------------------

    def _build_properties_pane(self) -> QWidget:
        panel = QWidget(self._splitter)
        panel.setMinimumWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(6)
        layout.addWidget(SectionHeader("Properties", panel))

        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget(scroll)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 8, 0)
        body_layout.setSpacing(10)

        self._op_empty = EmptyState(
            "No operation selected",
            body,
            icon_name="sliders",
            hint="Pick an operation on the left to tune how strongly it applies.",
        )
        self._op_empty.setMinimumHeight(150)
        body_layout.addWidget(self._op_empty)

        self._op_card = self._build_op_card(body)
        body_layout.addWidget(self._op_card)

        body_layout.addWidget(self._build_pipeline_card(body))
        body_layout.addStretch(1)

        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        return panel

    def _build_op_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        self._op_title = QLabel("", card)
        self._op_title.setProperty("role", "subheading")
        title_row.addWidget(self._op_title)
        self._op_kind_badge = Badge("pixels", "neutral", card)
        title_row.addWidget(self._op_kind_badge)
        title_row.addStretch(1)
        card.add_layout(title_row)

        self._op_description = QLabel("", card)
        self._op_description.setProperty("role", "muted")
        self._op_description.setWordWrap(True)
        card.add(self._op_description)

        self._op_caution = _CautionStrip(self._tokens, card)
        card.add(self._op_caution)

        card.add(Separator(card))

        self._op_enabled = QCheckBox("Enabled", card)
        self._op_enabled.setToolTip(
            "A disabled operation stays in the pipeline but never runs."
        )
        self._op_enabled.toggled.connect(self._on_op_enabled_toggled)
        card.add(self._op_enabled)

        prob_row = QHBoxLayout()
        prob_row.setSpacing(8)
        prob_caption = QLabel("Probability", card)
        prob_caption.setProperty("role", "caption")
        prob_caption.setMinimumWidth(88)
        prob_caption.setMaximumWidth(140)
        prob_row.addWidget(prob_caption)

        self._prob_slider = QSlider(Qt.Orientation.Horizontal, card)
        self._prob_slider.setRange(0, 100)
        self._prob_slider.setPageStep(10)
        self._prob_slider.valueChanged.connect(self._on_probability_slider)
        prob_row.addWidget(self._prob_slider, 1)

        self._prob_spin = QSpinBox(card)
        self._prob_spin.setRange(0, 100)
        self._prob_spin.setSuffix(" %")
        self._prob_spin.setKeyboardTracking(False)
        self._prob_spin.setFixedWidth(84)
        self._prob_spin.valueChanged.connect(self._on_probability_spin)
        prob_row.addWidget(self._prob_spin)

        hint = "How often this operation fires. The preview always applies it."
        for widget in (prob_caption, self._prob_slider, self._prob_spin):
            widget.setToolTip(hint)
        card.add_layout(prob_row)

        self._params_host = QWidget(card)
        self._params_layout = QVBoxLayout(self._params_host)
        self._params_layout.setContentsMargins(0, 0, 0, 0)
        self._params_layout.setSpacing(6)
        card.add(self._params_host)
        return card

    def _build_pipeline_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)
        card.add(SectionHeader("Pipeline settings", card))

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        # A narrow pane stacks the label above its control rather than forcing
        # the whole card wider than the splitter gave it.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self._variants_spin = QSpinBox(card)
        self._variants_spin.setRange(1, 50)
        self._variants_spin.setKeyboardTracking(False)
        self._variants_spin.setToolTip(
            "Augmented copies generated per source image, each with its own "
            "random draw."
        )
        self._variants_spin.valueChanged.connect(self._on_variants_changed)
        form.addRow("Variants per image", self._variants_spin)

        self._keep_original = QCheckBox("Keep the original", card)
        self._keep_original.setToolTip(
            "Augmentation is meant to enlarge a dataset, not replace it. Turning "
            "this off exports only the generated variants."
        )
        self._keep_original.toggled.connect(self._on_keep_original_toggled)
        form.addRow("Original", self._keep_original)

        visibility_row = QWidget(card)
        visibility_layout = QHBoxLayout(visibility_row)
        visibility_layout.setContentsMargins(0, 0, 0, 0)
        visibility_layout.setSpacing(8)
        self._visibility_slider = QSlider(Qt.Orientation.Horizontal, visibility_row)
        self._visibility_slider.setRange(0, 100)
        self._visibility_slider.setPageStep(5)
        self._visibility_slider.valueChanged.connect(self._on_visibility_slider)
        visibility_layout.addWidget(self._visibility_slider, 1)
        self._visibility_spin = QSpinBox(visibility_row)
        self._visibility_spin.setRange(0, 100)
        self._visibility_spin.setSuffix(" %")
        self._visibility_spin.setKeyboardTracking(False)
        self._visibility_spin.setFixedWidth(84)
        self._visibility_spin.valueChanged.connect(self._on_visibility_spin)
        visibility_layout.addWidget(self._visibility_spin)
        visibility_hint = (
            "A box that keeps less than this fraction of its area after a crop "
            "or a shift is dropped rather than exported as a sliver, which "
            "would teach the model the wrong extent."
        )
        for widget in (self._visibility_slider, self._visibility_spin):
            widget.setToolTip(visibility_hint)
        form.addRow("Minimum visibility", visibility_row)

        self._seed_spin = QSpinBox(card)
        self._seed_spin.setRange(-1, 2_147_483_647)
        self._seed_spin.setSpecialValueText("Random each run")
        self._seed_spin.setKeyboardTracking(False)
        self._seed_spin.setToolTip(
            "A fixed seed makes a re-run of the same export produce exactly the "
            "same variants. Leave it on 'Random each run' for a fresh draw."
        )
        self._seed_spin.valueChanged.connect(self._on_seed_changed)
        form.addRow("Random seed", self._seed_spin)

        self._suffix_edit = QLineEdit(card)
        self._suffix_edit.setPlaceholderText("_aug{index}")
        self._suffix_edit.setToolTip(
            "Appended to the file name of each variant. {index} is the variant "
            "number."
        )
        self._suffix_edit.textEdited.connect(self._on_suffix_edited)
        form.addRow("File name suffix", self._suffix_edit)
        card.add_layout(form)

        self._suffix_example = QLabel("", card)
        self._suffix_example.setProperty("role", "muted")
        self._suffix_example.setWordWrap(True)
        card.add(self._suffix_example)

        self._suffix_warning = _CautionStrip(self._tokens, card)
        card.add(self._suffix_warning)

        self._output_estimate = QLabel("", card)
        self._output_estimate.setProperty("role", "caption")
        self._output_estimate.setWordWrap(True)
        card.add(self._output_estimate)

        self._visibility_note = QLabel(visibility_hint, card)
        self._visibility_note.setProperty("role", "muted")
        self._visibility_note.setWordWrap(True)
        card.add(self._visibility_note)
        return card

    # -- right -----------------------------------------------------------

    def _build_preview_pane(self) -> QWidget:
        panel = QWidget(self._splitter)
        panel.setMinimumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        header.addWidget(SectionHeader("Live preview", panel))
        header.addStretch(1)
        self._reroll_button = QPushButton("Reroll", panel)
        self._reroll_button.setIcon(icon("refresh", size=15))
        self._reroll_button.setToolTip(
            "Draw the random values again. Only the preview changes; the export "
            "uses the pipeline seed."
        )
        self._reroll_button.clicked.connect(self._on_reroll)
        header.addWidget(self._reroll_button)
        layout.addLayout(header)

        self._preview_stack = QStackedWidget(panel)

        self._preview_empty = EmptyState(
            "No image selected",
            self._preview_stack,
            icon_name="image",
            hint=(
                "A preview needs an image: select one in the dataset browser to "
                "see what these operations do to it and to its boxes."
            ),
        )
        self._preview_stack.addWidget(self._preview_empty)

        content = QWidget(self._preview_stack)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(4)

        self._before_caption = QLabel("Before", content)
        self._before_caption.setProperty("role", "caption")
        content_layout.addWidget(self._before_caption)
        self._before_view = _BoxedImageView(
            self._tokens, content, placeholder="No image loaded"
        )
        content_layout.addWidget(self._before_view, 1)

        self._after_caption = QLabel("After", content)
        self._after_caption.setProperty("role", "caption")
        content_layout.addWidget(self._after_caption)
        self._after_view = _BoxedImageView(
            self._tokens, content, placeholder="Nothing applied"
        )
        content_layout.addWidget(self._after_view, 1)

        self._preview_note = QLabel("", content)
        self._preview_note.setProperty("role", "muted")
        self._preview_note.setWordWrap(True)
        content_layout.addWidget(self._preview_note)

        self._preview_warning = _CautionStrip(self._tokens, content)
        content_layout.addWidget(self._preview_warning)

        self._preview_stack.addWidget(content)
        layout.addWidget(self._preview_stack, 1)
        return panel

    def _build_footer(self) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setSpacing(10)

        self._reset_button = QPushButton("Reset to defaults", self)
        self._reset_button.setIcon(icon("undo", size=15))
        self._reset_button.setToolTip(
            "Replace every operation and setting with the conservative starting "
            "pipeline."
        )
        self._reset_button.clicked.connect(self._on_reset)
        footer.addWidget(self._reset_button)
        footer.addStretch(1)

        buttons = QDialogButtonBox(self)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._apply_button = buttons.addButton(
            "Apply", QDialogButtonBox.ButtonRole.AcceptRole
        )
        set_property(self._apply_button, "variant", "primary")
        self._apply_button.setToolTip("Save this pipeline into the project.")
        buttons.accepted.connect(self._on_apply)
        buttons.rejected.connect(self.reject)
        # Enter belongs to the field being typed into, not to "commit".
        for button in buttons.buttons():
            button.setAutoDefault(False)
            button.setDefault(False)
        footer.addWidget(buttons)
        return footer

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette so a live theme switch reaches this dialog."""
        self._tokens = tokens
        self._delegate.set_tokens(tokens)
        self._header_icon.setPixmap(icon("sliders", size=22, color=tokens.accent).pixmap(22, 22))
        for strip in (self._op_caution, self._suffix_warning, self._preview_warning):
            strip.set_tokens(tokens)
        for view in (self._before_view, self._after_view):
            view.set_tokens(tokens)
        for button in (self._remove_button, self._up_button, self._down_button):
            button.refresh_icon()
        # Plain push buttons hold the icon they were given, and the default
        # icon colour follows the theme, so they need re-rendering too.
        self._add_button.setIcon(icon("add", size=15))
        self._reset_button.setIcon(icon("undo", size=15))
        self._reroll_button.setIcon(icon("refresh", size=15))
        viewport = self._list.viewport()
        if viewport is not None:
            viewport.update()

    # ------------------------------------------------------------------
    # Loading the working copy into the widgets
    # ------------------------------------------------------------------

    def _reload_ui(self, *, select_row: int = 0) -> None:
        """Push the whole working copy into the controls."""
        previous = self._loading
        self._loading = True
        try:
            with QSignalBlocker(self._enable_box):
                self._enable_box.setChecked(self._edited.enabled)
            with QSignalBlocker(self._variants_spin):
                self._variants_spin.setValue(self._edited.variants_per_image)
            with QSignalBlocker(self._keep_original):
                self._keep_original.setChecked(self._edited.keep_original)
            percent = int(round(self._edited.min_visibility * 100))
            with QSignalBlocker(self._visibility_slider):
                self._visibility_slider.setValue(percent)
            with QSignalBlocker(self._visibility_spin):
                self._visibility_spin.setValue(percent)
            with QSignalBlocker(self._seed_spin):
                self._seed_spin.setValue(
                    -1 if self._edited.seed is None else int(self._edited.seed)
                )
            with QSignalBlocker(self._suffix_edit):
                self._suffix_edit.setText(self._edited.suffix_pattern)
            self._rebuild_list(select_row=select_row)
        finally:
            self._loading = previous
        self._after_change()

    def _rebuild_list(self, *, select_row: int = 0) -> None:
        """Repopulate the operation rows from the working copy, in order."""
        previous = self._loading
        self._loading = True
        try:
            self._list.clear()
            for op in self._edited.ops:
                item = QListWidgetItem()
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                self._apply_item_data(item, op)
                self._list.addItem(item)
            if self._list.count():
                row = max(0, min(self._list.count() - 1, select_row))
                self._list.setCurrentRow(row)
        finally:
            self._loading = previous
        self._show_op(self._current_op())
        self._update_list_buttons()

    def _apply_item_data(self, item: QListWidgetItem, op: AugmentationOp) -> None:
        spec = op.spec
        item.setData(_ROLE_KIND, op.kind.value)
        item.setData(_ROLE_LABEL, spec.label)
        item.setData(_ROLE_GEOMETRIC, op.is_geometric)
        item.setData(_ROLE_PROBABILITY, float(op.probability))
        item.setCheckState(
            Qt.CheckState.Checked if op.enabled else Qt.CheckState.Unchecked
        )
        tooltip = f"{spec.label} - {spec.description}"
        if spec.caution:
            tooltip += f"\n\nCaution: {spec.caution}"
        item.setToolTip(tooltip)

    def _refresh_row(self, row: int) -> None:
        """Repaint one row after its op changed, without rebuilding the list."""
        item = self._list.item(row)
        if item is None or not (0 <= row < len(self._edited.ops)):
            return
        previous = self._loading
        self._loading = True
        try:
            self._apply_item_data(item, self._edited.ops[row])
        finally:
            self._loading = previous

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _current_row(self) -> int:
        row = self._list.currentRow()
        return row if 0 <= row < len(self._edited.ops) else -1

    def _current_op(self) -> AugmentationOp | None:
        """The selected operation, looked up fresh every time.

        Never cached: pydantic may hand back different instances after a list
        assignment, and a stale reference would silently edit nothing.
        """
        row = self._current_row()
        return self._edited.ops[row] if row >= 0 else None

    def _on_current_row_changed(self, _row: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            self._show_op(self._current_op())
            self._update_list_buttons()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not show that operation", exc)

    def _show_op(self, op: AugmentationOp | None) -> None:
        """Bind the middle pane to ``op``, or hide it when nothing is selected."""
        self._op_card.setVisible(op is not None)
        self._op_empty.setVisible(op is None)
        self._clear_params()
        if op is None:
            return

        spec = op.spec
        previous = self._loading
        self._loading = True
        try:
            self._op_title.setText(spec.label)
            self._op_kind_badge.set_badge(
                "geometry" if op.is_geometric else "pixels",
                "warning" if op.is_geometric else "neutral",
            )
            self._op_kind_badge.setToolTip(
                "Moves pixels, so the bounding boxes are transformed with them."
                if op.is_geometric
                else "Changes pixel values only; the boxes are untouched."
            )
            self._op_description.setText(spec.description)
            self._op_caution.set_text(spec.caution)
            with QSignalBlocker(self._op_enabled):
                self._op_enabled.setChecked(op.enabled)
            percent = int(round(op.probability * 100))
            with QSignalBlocker(self._prob_slider):
                self._prob_slider.setValue(percent)
            with QSignalBlocker(self._prob_spin):
                self._prob_spin.setValue(percent)

            for name, bounds in spec.params.items():
                row = _ParamRow(name, bounds, op.param(name), self._params_host)
                row.valueChanged.connect(self._on_param_changed)
                self._params_layout.addWidget(row)
                self._param_rows.append(row)
            self._params_host.setVisible(bool(spec.params))
        finally:
            self._loading = previous

    def _clear_params(self) -> None:
        self._param_rows.clear()
        while self._params_layout.count():
            item = self._params_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _update_list_buttons(self) -> None:
        row = self._current_row()
        count = len(self._edited.ops)
        has_selection = row >= 0
        self._remove_button.setEnabled(has_selection)
        self._up_button.setEnabled(has_selection and row > 0)
        self._down_button.setEnabled(has_selection and row < count - 1)
        self._remove_button.setToolTip(
            "Remove the selected operation from the pipeline"
            if has_selection
            else "Select an operation first."
        )
        self._up_button.setToolTip(
            "Run this operation earlier"
            if has_selection and row > 0
            else "Already first in the pipeline."
        )
        self._down_button.setToolTip(
            "Run this operation later"
            if has_selection and row < count - 1
            else "Already last in the pipeline."
        )

        missing = self._missing_kinds()
        self._add_button.setEnabled(bool(missing))
        self._add_button.setToolTip(
            "Add an operation that is not in the pipeline yet"
            if missing
            else "Every available operation is already in the pipeline."
        )

    # ------------------------------------------------------------------
    # Operation list editing
    # ------------------------------------------------------------------

    def _missing_kinds(self) -> list[AugmentationKind]:
        present = {op.kind for op in self._edited.ops}
        return [kind for kind in OP_SPECS if kind not in present]

    def _populate_add_menu(self) -> None:
        """Offer only the kinds the pipeline does not already contain."""
        self._add_menu.clear()
        missing = self._missing_kinds()
        if not missing:
            action = self._add_menu.addAction("Every operation is already added")
            action.setEnabled(False)
            return
        for section, geometric in (("Geometry", True), ("Pixels", False)):
            kinds = [kind for kind in missing if kind.is_geometric is geometric]
            if not kinds:
                continue
            self._add_menu.addSection(section)
            for kind in kinds:
                spec = OP_SPECS[kind]
                action = self._add_menu.addAction(spec.label)
                action.setToolTip(spec.description)
                action.triggered.connect(
                    lambda _checked=False, chosen=kind: self._on_add_op(chosen)
                )

    def _on_add_op(self, kind: AugmentationKind) -> None:
        if not self._ready:
            return
        try:
            if any(op.kind is kind for op in self._edited.ops):
                return
            ops = list(self._edited.ops)
            ops.append(AugmentationOp.create(kind, enabled=True, probability=0.5))
            self._edited.ops = ops
            self._rebuild_list(select_row=len(ops) - 1)
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not add that operation", exc)

    def _on_remove_op(self) -> None:
        if not self._ready:
            return
        try:
            row = self._current_row()
            if row < 0:
                return
            ops = list(self._edited.ops)
            removed = ops.pop(row)
            self._edited.ops = ops
            self._rebuild_list(select_row=min(row, len(ops) - 1))
            self._after_change()
            self._service.emit_status(
                f"{removed.spec.label} removed from the augmentation pipeline.",
                Severity.INFO,
            )
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not remove that operation", exc)

    def _move_current(self, delta: int) -> None:
        if not self._ready:
            return
        try:
            row = self._current_row()
            target = row + delta
            if row < 0 or not 0 <= target < len(self._edited.ops):
                return
            ops = list(self._edited.ops)
            ops[row], ops[target] = ops[target], ops[row]
            self._edited.ops = ops
            self._rebuild_list(select_row=target)
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not reorder the pipeline", exc)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        """The row check box toggled an operation on or off."""
        if not self._ready or self._loading:
            return
        try:
            row = self._list.row(item)
            if not 0 <= row < len(self._edited.ops):
                return
            enabled = item.checkState() == Qt.CheckState.Checked
            op = self._edited.ops[row]
            if op.enabled == enabled:
                return
            op.enabled = enabled
            if row == self._current_row():
                with QSignalBlocker(self._op_enabled):
                    self._op_enabled.setChecked(enabled)
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not change that operation", exc)

    # ------------------------------------------------------------------
    # Operation property slots
    # ------------------------------------------------------------------

    def _on_op_enabled_toggled(self, checked: bool) -> None:
        if not self._ready or self._loading:
            return
        try:
            op = self._current_op()
            if op is None or op.enabled == checked:
                return
            op.enabled = checked
            row = self._current_row()
            item = self._list.item(row)
            if item is not None:
                previous = self._loading
                self._loading = True
                try:
                    item.setCheckState(
                        Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                    )
                finally:
                    self._loading = previous
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not change that operation", exc)

    def _set_probability(self, percent: int) -> None:
        op = self._current_op()
        if op is None:
            return
        value = max(0.0, min(1.0, percent / 100.0))
        if abs(op.probability - value) < 1e-9:
            return
        op.probability = value
        self._refresh_row(self._current_row())
        self._after_change()

    def _on_probability_slider(self, value: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            with QSignalBlocker(self._prob_spin):
                self._prob_spin.setValue(value)
            self._set_probability(value)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the probability", exc)

    def _on_probability_spin(self, value: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            with QSignalBlocker(self._prob_slider):
                self._prob_slider.setValue(value)
            self._set_probability(value)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the probability", exc)

    def _on_param_changed(self, name: str, value: float) -> None:
        if not self._ready or self._loading:
            return
        try:
            op = self._current_op()
            if op is None:
                return
            params = dict(op.params)
            current = float(params.get(name, op.param(name)))
            params[name] = float(value)
            # Assign rather than mutate so pydantic validates the new mapping.
            op.params = params
            if abs(current - float(value)) >= 1e-9:
                self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error(f"Could not set {name}", exc)

    # ------------------------------------------------------------------
    # Pipeline setting slots
    # ------------------------------------------------------------------

    def _on_enabled_toggled(self, checked: bool) -> None:
        if not self._ready or self._loading:
            return
        try:
            self._edited.enabled = checked
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not change the augmentation switch", exc)

    def _on_variants_changed(self, value: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            self._edited.variants_per_image = int(value)
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the variant count", exc)

    def _on_keep_original_toggled(self, checked: bool) -> None:
        if not self._ready or self._loading:
            return
        try:
            self._edited.keep_original = checked
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not change the original-image setting", exc)

    def _set_visibility(self, percent: int) -> None:
        value = max(0.0, min(1.0, percent / 100.0))
        if abs(self._edited.min_visibility - value) < 1e-9:
            return
        self._edited.min_visibility = value
        self._after_change()

    def _on_visibility_slider(self, value: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            with QSignalBlocker(self._visibility_spin):
                self._visibility_spin.setValue(value)
            self._set_visibility(value)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the visibility threshold", exc)

    def _on_visibility_spin(self, value: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            with QSignalBlocker(self._visibility_slider):
                self._visibility_slider.setValue(value)
            self._set_visibility(value)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the visibility threshold", exc)

    def _on_seed_changed(self, value: int) -> None:
        if not self._ready or self._loading:
            return
        try:
            self._edited.seed = None if value < 0 else int(value)
            if self._edited.seed is not None:
                # A fixed seed is a promise of reproducibility: the preview has
                # to show the draw the export would make.
                self._preview_seed = int(self._edited.seed)
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the seed", exc)

    def _on_suffix_edited(self, text: str) -> None:
        if not self._ready or self._loading:
            return
        try:
            self._edited.suffix_pattern = text
            self._after_change()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not set the file name suffix", exc)

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    def _after_change(self) -> None:
        """Refresh every derived label and queue a preview."""
        try:
            self._update_summary()
            self._update_suffix_example()
            self._update_list_buttons()
            self._schedule_preview()
        except Exception as exc:  # noqa: BLE001 - never break on a label
            log_exception(logger, "Augmentation summary refresh failed", exc)

    def _update_summary(self) -> None:
        parts = [self._edited.describe()]
        if not self._edited.enabled:
            parts.append("Switched off: the export writes the dataset unchanged.")
        elif not self._edited.active_ops:
            parts.append("No operation is enabled, so nothing would be generated.")
        elif not self._service.project.export_config.copy_images:
            parts.append(
                "The export is set to reference images in place, so no augmented "
                "files can be written until it copies images."
            )
        self._summary.setText("  ·  ".join(parts))
        tone = "muted"
        if self._edited.enabled and not self._edited.active_ops:
            tone = "warning"
        set_property(self._summary, "role", tone)

    def _update_suffix_example(self) -> None:
        record = self._service.current_image
        stem = record.stem if record is not None else "image001"
        suffix = record.file_path.suffix if record is not None else ".jpg"
        suffix = suffix or ".jpg"
        example = f"{self._edited.variant_name(stem, 1)}{suffix}"
        self._suffix_example.setText(f"Example file name: {example}")

        pattern = self._edited.suffix_pattern
        problems: list[str] = []
        if not pattern.strip():
            problems.append(
                "An empty suffix gives every variant the source file's name, so "
                "they would overwrite each other and the original."
            )
        elif "{index}" not in pattern and self._edited.variants_per_image > 1:
            problems.append(
                "The pattern has no {index}, so all "
                f"{self._edited.variants_per_image} variants of an image would "
                "share one file name."
            )
        illegal = sorted({char for char in pattern if char in _ILLEGAL_NAME_CHARS})
        if illegal:
            problems.append(
                "A file name cannot contain " + " ".join(illegal) + "."
            )
        self._suffix_warning.set_text(" ".join(problems))

        count = self._service.image_count
        if count:
            total = self._edited.output_count(count)
            self._output_estimate.setText(
                f"{count} image(s) in the dataset would export as {total} file(s)."
            )
        else:
            self._output_estimate.setText("The dataset has no images yet.")

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------

    def _schedule_preview(self) -> None:
        if not self._ready:
            return
        self._preview_timer.start()

    def _on_reroll(self) -> None:
        if not self._ready:
            return
        try:
            self._preview_seed = random.randrange(1, 1_000_000)
            self._refresh_preview()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not refresh the preview", exc)

    def _on_current_image_changed(self, _record: object, _index: int) -> None:
        if not self._ready:
            return
        try:
            self._source_id = None  # force a reload of the pixels
            self._update_suffix_example()
            self._schedule_preview()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            log_exception(logger, "Augmentation preview reload failed", exc)

    def _on_annotations_changed(self, image_id: str) -> None:
        if not self._ready:
            return
        record = self._service.current_image
        if record is None or record.id != image_id:
            return
        # The pixels are unchanged; only the boxes need re-deriving.
        self._source_id = None
        self._schedule_preview()

    def _ensure_source(self, record: ImageRecord) -> bool:
        """Load and downscale the selected image once, with its boxes scaled.

        Returns ``False`` and stores a message when the file cannot be read.
        """
        if self._source_id == record.id and self._source_image is not None:
            return True
        self._source_image = None
        self._source_annotations = []
        self._source_error = ""
        try:
            image = load_image(record.file_path)
        except (OSError, ValueError) as exc:
            self._source_error = f"{record.file_name} could not be opened: {exc}"
            logger.warning("augmentation preview load failed: %s", exc)
            return False
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._source_error = f"{record.file_name} could not be opened."
            log_exception(logger, "Augmentation preview load failed", exc)
            return False

        original = (image.width, image.height)
        if max(original) > _PREVIEW_MAX_EDGE:
            image.thumbnail(
                (_PREVIEW_MAX_EDGE, _PREVIEW_MAX_EDGE), Image.Resampling.LANCZOS
            )
        scale_x = image.width / original[0] if original[0] else 1.0
        scale_y = image.height / original[1] if original[1] else 1.0

        self._source_image = image
        self._source_annotations = _scaled_annotations(
            record.annotations, scale_x, scale_y
        )
        self._source_id = record.id
        return True

    def _refresh_preview(self) -> None:
        """Render before/after for the selected image. Never raises."""
        if not self._ready:
            return
        try:
            record = self._service.current_image
            if record is None:
                self._preview_empty.set_message(
                    "No image selected",
                    "A preview needs an image: select one in the dataset browser "
                    "to see what these operations do to it and to its boxes.",
                )
                self._preview_stack.setCurrentIndex(0)
                return

            if not self._ensure_source(record):
                self._preview_empty.set_message(
                    "Preview unavailable",
                    self._source_error or "The selected image could not be read.",
                )
                self._preview_stack.setCurrentIndex(0)
                return

            self._preview_stack.setCurrentIndex(1)
            label_field = self._service.schema.label_field
            source = self._source_image
            if source is None:  # pragma: no cover - _ensure_source guarantees it
                return

            self._before_view.set_content(source, self._source_annotations, label_field)
            self._before_caption.setText(
                f"Before  ·  {record.file_name}  ·  "
                f"{len(self._source_annotations)} box(es)"
            )

            service = AugmentationService(self._edited)
            result: AugmentationResult = service.preview(
                source,
                self._source_annotations,
                seed=self._preview_seed,
                force_all=True,
            )
            self._after_view.set_content(result.image, result.annotations, label_field)
            self._after_caption.setText(
                f"After  ·  {result.image.width} x {result.image.height}  ·  "
                f"{len(result.annotations)} box(es)"
            )

            notes = [result.describe()]
            if not self._edited.active_ops:
                notes = ["No operation is enabled, so the image is unchanged."]
            elif not self._edited.enabled:
                notes.append(
                    "Augmentation is switched off for export; this is what it "
                    "would do."
                )
            else:
                notes.append("Every enabled operation is applied here, whatever its probability.")
            self._preview_note.setText("  ·  ".join(notes))

            if result.dropped_boxes:
                percent = int(round(self._edited.min_visibility * 100))
                self._preview_warning.set_text(
                    f"{result.dropped_boxes} box(es) fell outside the frame and "
                    f"were dropped for keeping less than {percent}% of their "
                    "area. Lower the minimum visibility, or soften the crop and "
                    "translate operations, to keep more of them."
                )
            else:
                self._preview_warning.set_text("")
        except Exception as exc:  # noqa: BLE001 - the preview must never break the dialog
            log_exception(logger, "Augmentation preview failed", exc)
            self._after_view.clear()
            self._preview_warning.set_text(
                f"The preview could not be rendered: {exc}"
            )

    # ------------------------------------------------------------------
    # Commit
    # ------------------------------------------------------------------

    def _has_changes(self) -> bool:
        return (
            self._edited != self._original
            or self._edited.enabled != self._original_export_flag
        )

    def _on_reset(self) -> None:
        if not self._ready:
            return
        try:
            answer = QMessageBox.question(
                self,
                "Reset augmentation?",
                "Every operation and setting in this dialog goes back to the "
                "conservative starting pipeline. Nothing is written to the "
                "project until you press Apply.",
                QMessageBox.StandardButton.Reset | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Reset:
                return
            self._edited = default_pipeline()
            self._reload_ui()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not reset the pipeline", exc)

    def _on_apply(self) -> None:
        """Write the working copy into the project, then close."""
        try:
            if self._has_changes():
                project = self._service.project
                project.augmentation = self._edited
                # The export service needs both this flag and an active
                # pipeline, so the master switch has to set both or it would
                # not do what its label says.
                project.export_config.augment_on_export = self._edited.enabled
                project.touch()
                self._applied = True
                self._service.emit_status(
                    f"Augmentation: {self._edited.describe()}.", Severity.INFO
                )
                self.pipelineApplied.emit(self._edited)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("Could not save the augmentation pipeline", exc)
            return
        self.accept()

    def reject(self) -> None:
        """Confirm before throwing away pending edits (Esc lands here too)."""
        if not self._applied and self._has_changes():
            answer = QMessageBox.question(
                self,
                "Close without applying?",
                "The augmentation settings edited here will be lost. The images "
                "and their annotations are not affected.",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                return
        super().reject()

    @property
    def was_applied(self) -> bool:
        """True once a changed pipeline has been written to the project."""
        return self._applied

    @property
    def pipeline(self) -> AugmentationPipeline:
        """The working copy, for tests and for callers that want a look."""
        return self._edited

    def _report_error(self, message: str, exc: BaseException) -> None:
        log_exception(logger, message, exc)
        QMessageBox.critical(self, "Augmentation", f"{message}.\n\n{exc}")


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------


def edit_augmentation(
    service: DatasetService,
    tokens: DesignTokens,
    parent: QWidget | None = None,
) -> bool:
    """Run the augmentation editor modally.

    Returns:
        ``True`` when a changed pipeline was written to the project, ``False``
        when the user cancelled or changed nothing.
    """
    dialog = AugmentationDialog(service, tokens, parent)
    try:
        dialog.exec()
        return dialog.was_applied
    finally:
        dialog.deleteLater()
