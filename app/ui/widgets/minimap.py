"""Navigator overlay for large images (spec 47) and the zoomed-crop viewer
(spec 46).

Both widgets are read-only views onto canvas state: they never mutate a model
object, they only ask the canvas to move.
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.models.annotation import Annotation, BBox
from app.ui.theme import DesignTokens, label_color

__all__ = ["Minimap", "CropViewer"]


class Minimap(QWidget):
    """A thumbnail of the whole image with the viewport and boxes marked.

    Only worth showing when the image is larger than the viewport; the canvas
    panel hides it otherwise.
    """

    navigateRequested = pyqtSignal(object)  # QPointF in image coordinates

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._thumbnail: QPixmap | None = None
        self._image_size = QSize()
        self._viewport = QRectF()
        self._boxes: list[tuple[QRectF, QColor]] = []
        self._dragging = False

        self.setFixedSize(170, 130)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click or drag to move the view")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)

    # -- content ------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.update()

    def set_image(self, pixmap: QPixmap | None, image_size: QSize) -> None:
        if pixmap is None or pixmap.isNull() or image_size.isEmpty():
            self._thumbnail = None
            self._image_size = QSize()
        else:
            self._image_size = image_size
            self._thumbnail = pixmap.scaled(
                self.size() - QSize(10, 10),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.update()

    def set_annotations(self, annotations: list[Annotation]) -> None:
        self._boxes = []
        for annotation in annotations:
            if annotation.bbox is None:
                continue
            rect = QRectF(
                annotation.bbox.x1,
                annotation.bbox.y1,
                annotation.bbox.width,
                annotation.bbox.height,
            )
            self._boxes.append((rect, QColor(label_color(annotation.display_label()))))
        self.update()

    def set_viewport(self, scene_rect: QRectF) -> None:
        self._viewport = scene_rect
        self.update()

    @property
    def has_content(self) -> bool:
        return self._thumbnail is not None

    # -- painting -----------------------------------------------------------

    def _content_rect(self) -> QRect:
        if self._thumbnail is None:
            return QRect()
        size = self._thumbnail.size()
        x = (self.width() - size.width()) // 2
        y = (self.height() - size.height()) // 2
        return QRect(QPoint(x, y), size)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(self._tokens.bg_overlay)))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)

            if self._thumbnail is None or self._image_size.isEmpty():
                painter.setPen(QPen(QColor(self._tokens.text_muted)))
                painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter), "No image")
                return

            content = self._content_rect()
            painter.drawPixmap(content, self._thumbnail)

            scale_x = content.width() / self._image_size.width()
            scale_y = content.height() / self._image_size.height()

            for rect, color in self._boxes:
                mapped = QRectF(
                    content.x() + rect.x() * scale_x,
                    content.y() + rect.y() * scale_y,
                    max(2.0, rect.width() * scale_x),
                    max(2.0, rect.height() * scale_y),
                )
                pen = QPen(color, 1.0)
                painter.setPen(pen)
                fill = QColor(color)
                fill.setAlpha(60)
                painter.setBrush(QBrush(fill))
                painter.drawRect(mapped)

            if not self._viewport.isEmpty():
                mapped = QRectF(
                    content.x() + self._viewport.x() * scale_x,
                    content.y() + self._viewport.y() * scale_y,
                    self._viewport.width() * scale_x,
                    self._viewport.height() * scale_y,
                )
                # Dim everything outside the current viewport so the visible
                # region reads instantly.
                shade = QColor(self._tokens.bg_base)
                shade.setAlpha(120)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(shade))
                for region in _outside_regions(QRectF(content), mapped):
                    painter.drawRect(region)

                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(self._tokens.accent), 1.6))
                painter.drawRect(mapped.intersected(QRectF(content)))

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(self._tokens.border_strong), 1))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        finally:
            painter.end()

    # -- interaction --------------------------------------------------------

    def _emit_navigation(self, position: QPointF) -> None:
        content = self._content_rect()
        if content.isEmpty() or self._image_size.isEmpty():
            return
        relative_x = (position.x() - content.x()) / max(1, content.width())
        relative_y = (position.y() - content.y()) / max(1, content.height())
        relative_x = min(max(0.0, relative_x), 1.0)
        relative_y = min(max(0.0, relative_y), 1.0)
        self.navigateRequested.emit(
            QPointF(
                relative_x * self._image_size.width(),
                relative_y * self._image_size.height(),
            )
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._emit_navigation(event.position())
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging:
            self._emit_navigation(event.position())
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = False
        super().mouseReleaseEvent(event)


def _outside_regions(outer: QRectF, inner: QRectF) -> list[QRectF]:
    """The four bands of ``outer`` not covered by ``inner``."""
    clipped = inner.intersected(outer)
    if clipped.isEmpty():
        return [outer]
    return [
        QRectF(outer.left(), outer.top(), outer.width(), clipped.top() - outer.top()),
        QRectF(outer.left(), clipped.bottom(), outer.width(), outer.bottom() - clipped.bottom()),
        QRectF(outer.left(), clipped.top(), clipped.left() - outer.left(), clipped.height()),
        QRectF(clipped.right(), clipped.top(), outer.right() - clipped.right(), clipped.height()),
    ]


class CropViewer(QWidget):
    """Magnified view of the selected object (spec 46).

    Small objects are the hardest to annotate accurately; a 4x crop beside the
    canvas removes most of the zooming back and forth.
    """

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._source: QPixmap | None = None
        self._bbox: BBox | None = None
        self._factor: float | None = 4.0  # None == fit

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._display = _CropSurface(tokens, self)
        self._display.setMinimumHeight(120)
        self._display.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._display, 1)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(6)

        self._info = QLabel("No selection", self)
        self._info.setProperty("role", "muted")
        controls.addWidget(self._info, 1)

        self._zoom_combo = QComboBox(self)
        self._zoom_combo.addItem("Fit", None)
        for factor in (2.0, 4.0, 8.0):
            self._zoom_combo.addItem(f"{factor:.0f}×", factor)
        self._zoom_combo.setCurrentIndex(2)  # 4x
        self._zoom_combo.setFixedWidth(70)
        self._zoom_combo.currentIndexChanged.connect(self._on_zoom_changed)
        controls.addWidget(self._zoom_combo)

        layout.addLayout(controls)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._display.set_tokens(tokens)

    def set_source(self, pixmap: QPixmap | None) -> None:
        self._source = pixmap
        self._refresh()

    def set_bbox(self, bbox: BBox | None, label: str = "") -> None:
        self._bbox = bbox
        if bbox is None:
            self._info.setText("No selection")
        else:
            prefix = f"{label} · " if label else ""
            self._info.setText(f"{prefix}{bbox.width:.0f} × {bbox.height:.0f} px")
        self._refresh()

    def _on_zoom_changed(self, index: int) -> None:
        self._factor = self._zoom_combo.itemData(index)
        self._refresh()

    def _refresh(self) -> None:
        if self._source is None or self._source.isNull() or self._bbox is None:
            self._display.set_content(None, 1.0)
            return
        bbox = self._bbox
        rect = QRect(
            max(0, int(bbox.x1)),
            max(0, int(bbox.y1)),
            max(1, int(round(bbox.width))),
            max(1, int(round(bbox.height))),
        )
        rect = rect.intersected(QRect(0, 0, self._source.width(), self._source.height()))
        if rect.isEmpty():
            self._display.set_content(None, 1.0)
            return
        self._display.set_content(self._source.copy(rect), self._factor)


class _CropSurface(QWidget):
    """Paints the magnified crop, nearest-neighbour above 2x.

    Smooth interpolation hides the pixel grid, which is exactly what an
    annotator zooming in wants to see.
    """

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._crop: QPixmap | None = None
        self._factor: float | None = 4.0

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.update()

    def set_content(self, crop: QPixmap | None, factor: float | None) -> None:
        self._crop = crop
        self._factor = factor
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(self._tokens.canvas_bg)))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)

            if self._crop is None or self._crop.isNull():
                painter.setPen(QPen(QColor(self._tokens.text_muted)))
                painter.drawText(
                    self.rect(),
                    int(Qt.AlignmentFlag.AlignCenter),
                    "Select an object\nto preview it here",
                )
                return

            if self._factor is None:
                scaled = self._crop.scaled(
                    self.size() - QSize(8, 8),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            else:
                target = QSize(
                    max(1, int(self._crop.width() * self._factor)),
                    max(1, int(self._crop.height() * self._factor)),
                )
                mode = (
                    Qt.TransformationMode.FastTransformation
                    if self._factor >= 2.0
                    else Qt.TransformationMode.SmoothTransformation
                )
                scaled = self._crop.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, mode)
                if scaled.width() > self.width() or scaled.height() > self.height():
                    scaled = scaled.copy(
                        QRect(
                            max(0, (scaled.width() - self.width()) // 2),
                            max(0, (scaled.height() - self.height()) // 2),
                            min(scaled.width(), self.width()),
                            min(scaled.height(), self.height()),
                        )
                    )

            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(self._tokens.border), 1))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        finally:
            painter.end()
