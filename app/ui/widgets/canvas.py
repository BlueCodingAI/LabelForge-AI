"""Interactive image canvas with editable bounding boxes.

Spec sections 9-13, 45-47.

**Coordinate contract:** the scene's coordinate system *is* original image
pixel space. The pixmap sits at the origin at native resolution and zooming
only ever changes the view's transform. A bounding box therefore stores the
same numbers whether the user is at 12% or 800% zoom, which is exactly what
section 12 requires.

Annotations are overlay items. Nothing is ever painted into the source image.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Iterable

from PyQt6.QtCore import (
    QLineF,
    QPointF,
    QRectF,
    QSize,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSceneContextMenuEvent,
    QGraphicsSceneHoverEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QStyleOptionGraphicsItem,
    QWidget,
)

from app.constants import (
    BBOX_HANDLE_SIZE,
    MIN_BBOX_SIZE,
    ZOOM_MAX,
    ZOOM_MIN,
    ZOOM_STEP,
    CanvasTool,
)
from app.models.annotation import Annotation, BBox
from app.ui.theme import DesignTokens, label_color

__all__ = ["Handle", "BBoxItem", "AnnotationScene", "ImageCanvas"]


class Handle(Enum):
    """Which part of a box the pointer has grabbed."""

    NONE = 0
    TOP_LEFT = 1
    TOP_CENTER = 2
    TOP_RIGHT = 3
    MIDDLE_LEFT = 4
    MIDDLE_RIGHT = 5
    BOTTOM_LEFT = 6
    BOTTOM_CENTER = 7
    BOTTOM_RIGHT = 8
    BODY = 9

    @property
    def cursor(self) -> Qt.CursorShape:
        return _HANDLE_CURSORS[self]


_HANDLE_CURSORS: dict[Handle, Qt.CursorShape] = {
    Handle.NONE: Qt.CursorShape.ArrowCursor,
    Handle.TOP_LEFT: Qt.CursorShape.SizeFDiagCursor,
    Handle.TOP_CENTER: Qt.CursorShape.SizeVerCursor,
    Handle.TOP_RIGHT: Qt.CursorShape.SizeBDiagCursor,
    Handle.MIDDLE_LEFT: Qt.CursorShape.SizeHorCursor,
    Handle.MIDDLE_RIGHT: Qt.CursorShape.SizeHorCursor,
    Handle.BOTTOM_LEFT: Qt.CursorShape.SizeBDiagCursor,
    Handle.BOTTOM_CENTER: Qt.CursorShape.SizeVerCursor,
    Handle.BOTTOM_RIGHT: Qt.CursorShape.SizeFDiagCursor,
    Handle.BODY: Qt.CursorShape.SizeAllCursor,
}

_RESIZE_HANDLES: tuple[Handle, ...] = (
    Handle.TOP_LEFT,
    Handle.TOP_CENTER,
    Handle.TOP_RIGHT,
    Handle.MIDDLE_LEFT,
    Handle.MIDDLE_RIGHT,
    Handle.BOTTOM_LEFT,
    Handle.BOTTOM_CENTER,
    Handle.BOTTOM_RIGHT,
)


# ---------------------------------------------------------------------------
# Bounding box item
# ---------------------------------------------------------------------------


class BBoxItem(QGraphicsObject):
    """One editable bounding box drawn over the image.

    Handles are sized in *device* pixels: the level-of-detail from the painter
    transform converts them back into scene units so a grab target stays the
    same physical size at every zoom level.
    """

    geometryChanging = pyqtSignal(str, object)   # annotation_id, BBox (live)
    geometryCommitted = pyqtSignal(str, object)  # annotation_id, BBox (on release)
    clicked = pyqtSignal(str)                    # annotation_id
    doubleClicked = pyqtSignal(str)
    contextMenuRequested = pyqtSignal(str, object)  # annotation_id, QPoint (screen)

    def __init__(
        self,
        annotation: Annotation,
        tokens: DesignTokens,
        *,
        image_size: QSize,
        parent: QGraphicsItem | None = None,
    ) -> None:
        super().__init__(parent)
        self._annotation_id = annotation.id
        self._tokens = tokens
        self._image_size = image_size
        self._rect = _rect_from_bbox(annotation.bbox)
        self._color = QColor(label_color(annotation.display_label()))
        self._badge_lines: list[str] = []
        self._is_ai = annotation.provenance.is_ai_touched
        self._reviewed = annotation.provenance.reviewed
        self._show_badge = True
        self._locked = False

        self._active_handle = Handle.NONE
        self._hover_handle = Handle.NONE
        self._drag_origin = QPointF()
        self._rect_at_press = QRectF()
        self._dragging = False

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(10.0)

    # -- identity -----------------------------------------------------------

    @property
    def annotation_id(self) -> str:
        return self._annotation_id

    def bbox(self) -> BBox:
        return BBox(
            x1=self._rect.left(),
            y1=self._rect.top(),
            x2=self._rect.right(),
            y2=self._rect.bottom(),
        )

    # -- appearance ---------------------------------------------------------

    def sync_from(self, annotation: Annotation, badge_lines: Iterable[str]) -> None:
        """Refresh geometry and styling from the model."""
        new_rect = _rect_from_bbox(annotation.bbox)
        if new_rect != self._rect:
            self.prepareGeometryChange()
            self._rect = new_rect
        self._color = QColor(label_color(annotation.display_label()))
        self._badge_lines = [line for line in badge_lines if line]
        self._is_ai = annotation.provenance.is_ai_touched
        self._reviewed = annotation.provenance.reviewed
        self.update()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.update()

    def set_badge_visible(self, visible: bool) -> None:
        if visible != self._show_badge:
            self.prepareGeometryChange()
            self._show_badge = visible
            self.update()

    def set_locked(self, locked: bool) -> None:
        """A locked box can be selected but not dragged (review mode)."""
        self._locked = locked
        self.setCursor(QCursor(Qt.CursorShape.ArrowCursor if locked else Qt.CursorShape.SizeAllCursor))

    # -- geometry -----------------------------------------------------------

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API
        """The area this item paints, in scene coordinates.

        Badges are deliberately *not* included: they are drawn by the view as a
        foreground overlay. An item may only paint inside its own bounding
        rect, and a device-space badge cannot be expressed as one -- painting it
        here left stale pixels behind whenever a box was dragged, because Qt
        never invalidated the region the badge had actually covered.
        """
        pad = BBOX_HANDLE_SIZE * 2 + 4
        return self._rect.normalized().adjusted(-pad, -pad, pad, pad)

    def shape(self) -> QPainterPath:  # noqa: N802
        """Hit area: the box interior plus a handle-sized outer margin.

        The interior is grabbable so a box can be dragged from anywhere, which
        is what annotators expect. Nested boxes stay reachable because the
        canvas assigns Z-order by area -- a small box always sits above the
        larger one enclosing it and therefore wins the click.
        """
        path = QPainterPath()
        scale = self._current_scale()
        margin = max(3.0, BBOX_HANDLE_SIZE / scale)
        path.addRect(self._rect.normalized().adjusted(-margin, -margin, margin, margin))
        return path

    def _current_scale(self) -> float:
        scene = self.scene()
        if scene is not None:
            for view in scene.views():
                transform = view.transform()
                scale = math.sqrt(abs(transform.determinant())) or 1.0
                return max(1e-6, scale)
        return 1.0

    def _handle_rect(self, handle: Handle, scale: float) -> QRectF:
        rect = self._rect.normalized()
        size = BBOX_HANDLE_SIZE / max(1e-6, scale)
        half = size / 2.0
        point = self._handle_point(handle, rect)
        return QRectF(point.x() - half, point.y() - half, size, size)

    @staticmethod
    def _handle_point(handle: Handle, rect: QRectF) -> QPointF:
        mid_x = (rect.left() + rect.right()) / 2.0
        mid_y = (rect.top() + rect.bottom()) / 2.0
        return {
            Handle.TOP_LEFT: QPointF(rect.left(), rect.top()),
            Handle.TOP_CENTER: QPointF(mid_x, rect.top()),
            Handle.TOP_RIGHT: QPointF(rect.right(), rect.top()),
            Handle.MIDDLE_LEFT: QPointF(rect.left(), mid_y),
            Handle.MIDDLE_RIGHT: QPointF(rect.right(), mid_y),
            Handle.BOTTOM_LEFT: QPointF(rect.left(), rect.bottom()),
            Handle.BOTTOM_CENTER: QPointF(mid_x, rect.bottom()),
            Handle.BOTTOM_RIGHT: QPointF(rect.right(), rect.bottom()),
        }.get(handle, QPointF(mid_x, mid_y))

    def _handle_at(self, position: QPointF) -> Handle:
        scale = self._current_scale()
        if self.isSelected() and not self._locked:
            for handle in _RESIZE_HANDLES:
                if self._handle_rect(handle, scale).contains(position):
                    return handle
        margin = max(3.0, 4.0 / scale)
        outer = self._rect.normalized().adjusted(-margin, -margin, margin, margin)
        if outer.contains(position):
            return Handle.BODY
        return Handle.NONE

    # -- painting -----------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        scale = option.levelOfDetailFromTransform(painter.worldTransform()) or 1.0
        rect = self._rect.normalized()
        selected = self.isSelected()

        line_width = (2.4 if selected else 1.6) / scale

        # A soft outer glow makes a thin box readable over busy imagery
        # without thickening the line the user is trying to place precisely.
        if selected:
            glow = QColor(self._color)
            glow.setAlpha(70)
            painter.setPen(QPen(glow, (line_width * 4), Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)

        pen = QPen(self._color, line_width)
        pen.setCosmetic(False)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        if self._is_ai and not self._reviewed:
            # Dashes distinguish an unreviewed model suggestion from a human
            # box at a glance (spec 69).
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setDashPattern([5, 3])
        painter.setPen(pen)

        fill = QColor(self._color)
        fill.setAlpha(38 if selected else 18)
        painter.setBrush(QBrush(fill))
        painter.drawRect(rect)

        if self._hover_handle is not Handle.NONE and not selected:
            hover = QColor(self._color)
            hover.setAlpha(28)
            painter.fillRect(rect, hover)

        if selected and not self._locked:
            self._paint_handles(painter, scale)

        # Badges are painted by ImageCanvas.drawForeground (see above).

    def _paint_handles(self, painter: QPainter, scale: float) -> None:
        size = BBOX_HANDLE_SIZE / max(1e-6, scale)
        painter.setPen(QPen(QColor(self._tokens.bg_base), 1.2 / scale))
        for handle in _RESIZE_HANDLES:
            is_active = handle in (self._active_handle, self._hover_handle)
            painter.setBrush(
                QBrush(QColor(self._tokens.accent if is_active else self._color))
            )
            handle_rect = self._handle_rect(handle, scale)
            radius = size * 0.28
            painter.drawRoundedRect(handle_rect, radius, radius)

    # -- badge data (rendered by the view, not by this item) -----------------

    @property
    def badge_lines(self) -> list[str]:
        return list(self._badge_lines)

    @property
    def badge_color(self) -> QColor:
        return QColor(self._color)

    @property
    def shows_ai_marker(self) -> bool:
        """True when this box is an unreviewed model suggestion."""
        return self._is_ai and not self._reviewed

    @property
    def badge_visible(self) -> bool:
        return self._show_badge and bool(self._badge_lines)

    @property
    def rect(self) -> QRectF:
        return QRectF(self._rect)

    # -- interaction --------------------------------------------------------

    def hoverMoveEvent(self, event: QGraphicsSceneHoverEvent) -> None:  # noqa: N802
        handle = self._handle_at(event.pos())
        if handle != self._hover_handle:
            self._hover_handle = handle
            self.setCursor(QCursor(handle.cursor if not self._locked else Qt.CursorShape.ArrowCursor))
            self.update()
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent) -> None:  # noqa: N802
        self._hover_handle = Handle.NONE
        self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self.clicked.emit(self._annotation_id)
        self.setSelected(True)
        if self._locked:
            event.accept()
            return
        self._active_handle = self._handle_at(event.pos())
        self._drag_origin = event.scenePos()
        self._rect_at_press = QRectF(self._rect)
        self._dragging = False
        event.accept()

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._active_handle is Handle.NONE or self._locked:
            return
        delta = event.scenePos() - self._drag_origin
        if not self._dragging:
            # Ignore sub-pixel jitter so a click does not register as a nudge.
            if abs(delta.x()) < 0.5 and abs(delta.y()) < 0.5:
                return
            self._dragging = True

        if self._active_handle is Handle.BODY:
            new_rect = self._rect_at_press.translated(delta)
            new_rect = self._constrain_translation(new_rect)
        else:
            new_rect = self._resize(self._rect_at_press, self._active_handle, delta, event)

        self.prepareGeometryChange()
        self._rect = new_rect
        self.update()
        self.geometryChanging.emit(self._annotation_id, self.bbox())

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        was_dragging = self._dragging
        self._active_handle = Handle.NONE
        self._dragging = False
        if was_dragging:
            self.geometryCommitted.emit(self._annotation_id, self.bbox())
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        self.doubleClicked.emit(self._annotation_id)
        event.accept()

    def contextMenuEvent(self, event: QGraphicsSceneContextMenuEvent) -> None:  # noqa: N802
        self.setSelected(True)
        self.clicked.emit(self._annotation_id)
        self.contextMenuRequested.emit(self._annotation_id, event.screenPos())
        event.accept()

    # -- geometry maths -----------------------------------------------------

    def _constrain_translation(self, rect: QRectF) -> QRectF:
        """Keep a moved box fully inside the image."""
        width, height = self._image_size.width(), self._image_size.height()
        if width <= 0 or height <= 0:
            return rect
        moved = QRectF(rect)
        if moved.left() < 0:
            moved.moveLeft(0)
        if moved.top() < 0:
            moved.moveTop(0)
        if moved.right() > width:
            moved.moveRight(float(width))
        if moved.bottom() > height:
            moved.moveBottom(float(height))
        return moved

    def _resize(
        self,
        base: QRectF,
        handle: Handle,
        delta: QPointF,
        event: QGraphicsSceneMouseEvent,
    ) -> QRectF:
        left, top = base.left(), base.top()
        right, bottom = base.right(), base.bottom()
        dx, dy = delta.x(), delta.y()

        if handle in (Handle.TOP_LEFT, Handle.MIDDLE_LEFT, Handle.BOTTOM_LEFT):
            left += dx
        if handle in (Handle.TOP_RIGHT, Handle.MIDDLE_RIGHT, Handle.BOTTOM_RIGHT):
            right += dx
        if handle in (Handle.TOP_LEFT, Handle.TOP_CENTER, Handle.TOP_RIGHT):
            top += dy
        if handle in (Handle.BOTTOM_LEFT, Handle.BOTTOM_CENTER, Handle.BOTTOM_RIGHT):
            bottom += dy

        width, height = self._image_size.width(), self._image_size.height()
        if width > 0 and height > 0:
            left = min(max(0.0, left), float(width))
            right = min(max(0.0, right), float(width))
            top = min(max(0.0, top), float(height))
            bottom = min(max(0.0, bottom), float(height))

        rect = QRectF(QPointF(left, top), QPointF(right, bottom)).normalized()

        # Shift constrains to a square, matching what users expect from every
        # other drawing tool.
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and handle in (
            Handle.TOP_LEFT,
            Handle.TOP_RIGHT,
            Handle.BOTTOM_LEFT,
            Handle.BOTTOM_RIGHT,
        ):
            side = max(rect.width(), rect.height())
            if handle is Handle.BOTTOM_RIGHT:
                rect.setWidth(side)
                rect.setHeight(side)
            elif handle is Handle.TOP_LEFT:
                rect.setLeft(rect.right() - side)
                rect.setTop(rect.bottom() - side)
            elif handle is Handle.TOP_RIGHT:
                rect.setRight(rect.left() + side)
                rect.setTop(rect.bottom() - side)
            else:
                rect.setLeft(rect.right() - side)
                rect.setBottom(rect.top() + side)

        if rect.width() < MIN_BBOX_SIZE:
            rect.setWidth(MIN_BBOX_SIZE)
        if rect.height() < MIN_BBOX_SIZE:
            rect.setHeight(MIN_BBOX_SIZE)
        return rect


def _rect_from_bbox(bbox: BBox | None) -> QRectF:
    if bbox is None:
        return QRectF()
    return QRectF(
        QPointF(bbox.x1, bbox.y1), QPointF(bbox.x2, bbox.y2)
    ).normalized()


def _readable_text_color(background: QColor) -> QColor:
    """Pick black or white text for contrast against ``background``."""
    luminance = (
        0.299 * background.red() + 0.587 * background.green() + 0.114 * background.blue()
    )
    return QColor("#101216") if luminance > 150 else QColor("#ffffff")


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


class AnnotationScene(QGraphicsScene):
    """Holds the image pixmap and the bounding-box overlay items."""

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._pixmap_item.setZValue(0.0)
        self.addItem(self._pixmap_item)
        self._items: dict[str, BBoxItem] = {}
        self._show_grid = False
        self.setBackgroundBrush(QBrush(QColor(tokens.canvas_bg)))

    # -- image --------------------------------------------------------------

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        if pixmap is None or pixmap.isNull():
            self._pixmap_item.setPixmap(QPixmap())
            self.setSceneRect(QRectF(0, 0, 1, 1))
            return
        self._pixmap_item.setPixmap(pixmap)
        self.setSceneRect(QRectF(0, 0, pixmap.width(), pixmap.height()))

    @property
    def image_size(self) -> QSize:
        pixmap = self._pixmap_item.pixmap()
        return QSize(pixmap.width(), pixmap.height())

    @property
    def has_image(self) -> bool:
        return not self._pixmap_item.pixmap().isNull()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.setBackgroundBrush(QBrush(QColor(tokens.canvas_bg)))
        for item in self._items.values():
            item.set_tokens(tokens)
        self.update()

    def set_grid_visible(self, visible: bool) -> None:
        self._show_grid = visible
        self.update()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        super().drawBackground(painter, rect)
        if not self._show_grid or not self.has_image:
            return
        size = self.image_size
        step = _grid_step(max(size.width(), size.height()))
        pen = QPen(QColor(self._tokens.canvas_grid), 0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        left = max(0, int(rect.left() // step) * step)
        top = max(0, int(rect.top() // step) * step)
        lines = []
        x = left
        while x <= min(rect.right(), size.width()):
            lines.append(QLineF(x, max(0, rect.top()), x, min(rect.bottom(), size.height())))
            x += step
        y = top
        while y <= min(rect.bottom(), size.height()):
            lines.append(QLineF(max(0, rect.left()), y, min(rect.right(), size.width()), y))
            y += step
        painter.drawLines(lines)

    # -- boxes --------------------------------------------------------------

    @property
    def box_items(self) -> dict[str, BBoxItem]:
        return self._items

    def item_for(self, annotation_id: str) -> BBoxItem | None:
        return self._items.get(annotation_id)

    def add_box(self, annotation: Annotation, badge_lines: Iterable[str]) -> BBoxItem:
        item = BBoxItem(annotation, self._tokens, image_size=self.image_size)
        item.sync_from(annotation, badge_lines)
        self.addItem(item)
        self._items[annotation.id] = item
        return item

    def remove_box(self, annotation_id: str) -> None:
        item = self._items.pop(annotation_id, None)
        if item is not None:
            self.removeItem(item)

    def clear_boxes(self) -> None:
        for item in list(self._items.values()):
            self.removeItem(item)
        self._items.clear()


def _grid_step(largest_edge: int) -> int:
    """Grid spacing that stays useful from thumbnails to gigapixel scans."""
    for step in (10, 25, 50, 100, 250, 500, 1000, 2500):
        if largest_edge / step <= 40:
            return step
    return 5000


# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------


class ImageCanvas(QGraphicsView):
    """Pan/zoom view hosting the annotation scene."""

    boxCreated = pyqtSignal(object)               # BBox
    boxSelected = pyqtSignal(object)              # annotation_id | None
    boxGeometryChanging = pyqtSignal(str, object)  # id, BBox (live)
    boxGeometryCommitted = pyqtSignal(str, object)  # id, BBox
    boxDoubleClicked = pyqtSignal(str)
    zoomChanged = pyqtSignal(float)
    viewportMoved = pyqtSignal(object)            # QRectF in scene coords
    cursorMoved = pyqtSignal(object)              # QPointF in image coords, or None
    boxContextMenuRequested = pyqtSignal(str, object)
    canvasContextMenuRequested = pyqtSignal(object, object)  # QPoint(screen), QPointF(scene)

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._scene = AnnotationScene(tokens, self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        # Badges are a device-space overlay whose pixels are unrelated to any
        # item's bounding rect, so the whole viewport must repaint.
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)

        self._tool = CanvasTool.SELECT
        self._zoom = 1.0
        self._space_held = False
        self._panning = False
        self._pan_origin = QPointF()
        self._creating = False
        self._create_origin = QPointF()
        self._create_item: BBoxItem | None = None
        self._create_rect = QRectF()
        self._suppress_selection_signal = False
        self._show_badges = True

        self._scene.selectionChanged.connect(self._on_scene_selection_changed)

    # -- scene access -------------------------------------------------------

    @property
    def annotation_scene(self) -> AnnotationScene:
        return self._scene

    @property
    def has_image(self) -> bool:
        return self._scene.has_image

    @property
    def image_size(self) -> QSize:
        return self._scene.image_size

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._scene.set_tokens(tokens)

    def set_grid_visible(self, visible: bool) -> None:
        self._scene.set_grid_visible(visible)

    def set_badges_visible(self, visible: bool) -> None:
        self._show_badges = visible
        for item in self._scene.box_items.values():
            item.set_badge_visible(visible)

    # -- content ------------------------------------------------------------

    def set_image(self, pixmap: QPixmap | None, *, reset_view: bool = True) -> None:
        self._scene.clear_boxes()
        self._scene.set_pixmap(pixmap)
        if reset_view:
            self.fit_to_window()

    def set_annotations(
        self,
        annotations: list[Annotation],
        badge_fields: list[str],
        *,
        selected_id: str | None = None,
    ) -> None:
        """Rebuild the overlay to match the model, reusing items where possible."""
        wanted = {a.id for a in annotations if a.bbox is not None}
        for existing in list(self._scene.box_items):
            if existing not in wanted:
                self._scene.remove_box(existing)

        for annotation in annotations:
            if annotation.bbox is None:
                continue
            badge_lines = annotation.summary_chips(badge_fields) if self._show_badges else []
            item = self._scene.item_for(annotation.id)
            if item is None:
                item = self._scene.add_box(annotation, badge_lines)
                item.set_badge_visible(self._show_badges)
                item.geometryChanging.connect(self.boxGeometryChanging)
                item.geometryCommitted.connect(self.boxGeometryCommitted)
                item.clicked.connect(self._on_item_clicked)
                item.doubleClicked.connect(self.boxDoubleClicked)
                item.contextMenuRequested.connect(self.boxContextMenuRequested)
            else:
                item.sync_from(annotation, badge_lines)

        self._restack_by_area()
        self.select_box(selected_id)

    def _restack_by_area(self) -> None:
        """Put smaller boxes on top so nested objects stay clickable."""
        items = sorted(
            self._scene.box_items.values(),
            key=lambda i: i.bbox().area,
            reverse=True,
        )
        for index, item in enumerate(items):
            item.setZValue(10.0 + index * 0.01)

    def update_annotation(self, annotation: Annotation, badge_fields: list[str]) -> None:
        item = self._scene.item_for(annotation.id)
        if item is None:
            return
        badge_lines = annotation.summary_chips(badge_fields) if self._show_badges else []
        item.sync_from(annotation, badge_lines)

    def select_box(self, annotation_id: str | None) -> None:
        """Select without re-emitting ``boxSelected`` back at the caller."""
        self._suppress_selection_signal = True
        try:
            for item_id, item in self._scene.box_items.items():
                item.setSelected(item_id == annotation_id)
            if annotation_id:
                item = self._scene.item_for(annotation_id)
                if item is not None:
                    # The selected box floats above the area-based stack so its
                    # handles are never buried under a neighbour.
                    item.setZValue(30.0)
        finally:
            self._suppress_selection_signal = False

    def ensure_box_visible(self, annotation_id: str) -> None:
        item = self._scene.item_for(annotation_id)
        if item is not None:
            self.ensureVisible(item, 60, 60)

    # -- tools --------------------------------------------------------------

    @property
    def tool(self) -> CanvasTool:
        return self._tool

    def set_tool(self, tool: CanvasTool) -> None:
        self._tool = tool
        self._apply_cursor()

    def _apply_cursor(self) -> None:
        if self._panning or self._space_held or self._tool is CanvasTool.PAN:
            shape = Qt.CursorShape.ClosedHandCursor if self._panning else Qt.CursorShape.OpenHandCursor
        elif self._tool is CanvasTool.CREATE_BOX:
            shape = Qt.CursorShape.CrossCursor
        else:
            shape = Qt.CursorShape.ArrowCursor
        self.viewport().setCursor(QCursor(shape))

    # -- zoom ---------------------------------------------------------------

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, factor: float, *, anchor_under_mouse: bool = False) -> None:
        factor = max(ZOOM_MIN, min(ZOOM_MAX, factor))
        if abs(factor - self._zoom) < 1e-6:
            return
        anchor = (
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
            if anchor_under_mouse
            else QGraphicsView.ViewportAnchor.AnchorViewCenter
        )
        previous = self.transformationAnchor()
        self.setTransformationAnchor(anchor)
        self.resetTransform()
        self.scale(factor, factor)
        self.setTransformationAnchor(previous)
        self._zoom = factor
        self.zoomChanged.emit(factor)
        self._emit_viewport()
        # Handle sizes are derived from the transform, so every box repaints.
        for item in self._scene.box_items.values():
            item.prepareGeometryChange()
            item.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / ZOOM_STEP)

    def zoom_to_actual(self) -> None:
        self.set_zoom(1.0)

    def fit_to_window(self) -> None:
        if not self._scene.has_image:
            self.resetTransform()
            self._zoom = 1.0
            self.zoomChanged.emit(1.0)
            return
        rect = self._scene.sceneRect()
        if rect.isEmpty():
            return
        viewport = self.viewport().rect()
        if viewport.width() <= 2 or viewport.height() <= 2:
            return
        scale = min(
            (viewport.width() - 8) / rect.width(),
            (viewport.height() - 8) / rect.height(),
        )
        scale = max(ZOOM_MIN, min(ZOOM_MAX, scale))
        self.resetTransform()
        self.scale(scale, scale)
        self._zoom = scale
        self.centerOn(rect.center())
        self.zoomChanged.emit(scale)
        self._emit_viewport()
        for item in self._scene.box_items.values():
            item.prepareGeometryChange()
            item.update()

    def reset_view(self) -> None:
        self.fit_to_window()

    def zoom_to_bbox(self, bbox: BBox, *, padding: float = 0.35) -> None:
        """Frame a single object, useful for reviewing small detections."""
        rect = _rect_from_bbox(bbox)
        if rect.isEmpty():
            return
        pad_x = rect.width() * padding
        pad_y = rect.height() * padding
        self.fitInView(
            rect.adjusted(-pad_x, -pad_y, pad_x, pad_y), Qt.AspectRatioMode.KeepAspectRatio
        )
        self._zoom = math.sqrt(abs(self.transform().determinant())) or 1.0
        self.zoomChanged.emit(self._zoom)
        self._emit_viewport()

    def viewport_scene_rect(self) -> QRectF:
        return self.mapToScene(self.viewport().rect()).boundingRect()

    def center_on_scene_point(self, point: QPointF) -> None:
        self.centerOn(point)
        self._emit_viewport()

    # -- events -------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Wheel zooms around the pointer; Shift+wheel scrolls horizontally.

        Plain wheel is zoom rather than scroll because on an annotation canvas
        zooming is the constant operation and scrolling the rare one.
        """
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - delta)
            self._emit_viewport()
            event.accept()
            return
        factor = ZOOM_STEP if delta > 0 else 1.0 / ZOOM_STEP
        self.set_zoom(self._zoom * factor, anchor_under_mouse=True)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        scene_pos = self.mapToScene(event.position().toPoint())

        pan_requested = (
            event.button() == Qt.MouseButton.MiddleButton
            or (event.button() == Qt.MouseButton.LeftButton and self._space_held)
            or (event.button() == Qt.MouseButton.LeftButton and self._tool is CanvasTool.PAN)
        )
        if pan_requested:
            self._panning = True
            self._pan_origin = event.position()
            self._apply_cursor()
            event.accept()
            return

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._tool is CanvasTool.CREATE_BOX
            and self._scene.has_image
        ):
            self._begin_create(scene_pos)
            event.accept()
            return

        # A left-click on bare canvas clears the selection. Checked before
        # delegating, because QGraphicsScene consumes the event either way.
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self.itemAt(event.position().toPoint())
            if not isinstance(hit, BBoxItem):
                self.select_box(None)
                self.boxSelected.emit(None)

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._panning:
            delta = event.position() - self._pan_origin
            self._pan_origin = event.position()
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - int(delta.x()))
            v_bar.setValue(v_bar.value() - int(delta.y()))
            self._emit_viewport()
            event.accept()
            return

        scene_pos = self.mapToScene(event.position().toPoint())
        if self._creating:
            self._update_create(scene_pos)
            event.accept()
            return

        if self._scene.has_image and self._scene.sceneRect().contains(scene_pos):
            self.cursorMoved.emit(scene_pos)
        else:
            self.cursorMoved.emit(None)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._panning and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            self._panning = False
            self._apply_cursor()
            self._emit_viewport()
            event.accept()
            return
        if self._creating and event.button() == Qt.MouseButton.LeftButton:
            self._finish_create()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        item = self.itemAt(event.pos())
        if isinstance(item, BBoxItem):
            super().contextMenuEvent(event)
            return
        scene_pos = self.mapToScene(event.pos())
        self.canvasContextMenuRequested.emit(event.globalPos(), scene_pos)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self._apply_cursor()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._creating:
            self._cancel_create()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            self._apply_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._emit_viewport()

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        super().scrollContentsBy(dx, dy)
        self._emit_viewport()

    # -- box creation -------------------------------------------------------

    def _begin_create(self, scene_pos: QPointF) -> None:
        size = self._scene.image_size
        x = min(max(0.0, scene_pos.x()), float(size.width()))
        y = min(max(0.0, scene_pos.y()), float(size.height()))
        self._creating = True
        self._create_origin = QPointF(x, y)
        self._create_rect = QRectF(x, y, 0, 0)
        self._scene.update()

    def _update_create(self, scene_pos: QPointF) -> None:
        size = self._scene.image_size
        x = min(max(0.0, scene_pos.x()), float(size.width()))
        y = min(max(0.0, scene_pos.y()), float(size.height()))
        self._create_rect = QRectF(self._create_origin, QPointF(x, y)).normalized()
        self.viewport().update()

    def _finish_create(self) -> None:
        rect = self._create_rect
        self._cancel_create()
        if rect.width() < MIN_BBOX_SIZE or rect.height() < MIN_BBOX_SIZE:
            return
        self.boxCreated.emit(
            BBox(x1=rect.left(), y1=rect.top(), x2=rect.right(), y2=rect.bottom())
        )

    def _cancel_create(self) -> None:
        self._creating = False
        self._create_rect = QRectF()
        self.viewport().update()

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        super().drawForeground(painter, rect)
        self._paint_badges(painter)
        if not self._creating or self._create_rect.isEmpty():
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(self._tokens.accent), 0)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        fill = QColor(self._tokens.accent)
        fill.setAlpha(40)
        painter.setBrush(QBrush(fill))
        painter.drawRect(self._create_rect)

        # Live size readout: placing a box precisely is much easier when the
        # dimensions are visible while dragging.
        painter.save()
        painter.resetTransform()
        top_right = painter.worldTransform().map(
            QPointF(self._create_rect.right(), self._create_rect.top())
        )
        text = f"{self._create_rect.width():.0f} × {self._create_rect.height():.0f}"
        font = QFont(painter.font())
        font.setPointSizeF(max(8.0, self._tokens.font_size_xs))
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        width = metrics.horizontalAdvance(text) + 10
        height = metrics.height() + 4
        box = QRectF(top_right.x() + 6, top_right.y() - height - 2, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(self._tokens.bg_overlay)))
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(QPen(QColor(self._tokens.text_primary)))
        painter.drawText(box, int(Qt.AlignmentFlag.AlignCenter), text)
        painter.restore()

    # -- badge overlay ------------------------------------------------------

    def _paint_badges(self, painter: QPainter) -> None:
        """Draw every label chip as a view-level overlay.

        Painting here rather than inside each item solves two problems at once:

        * **No repaint artifacts.** A chip is positioned in device space and can
          sit anywhere in the viewport, which no item bounding rect can describe.
          Drawn from the view, the whole viewport is the paint surface.
        * **No overlapping labels.** With every chip laid out in one pass the
          view can push colliding ones apart, so two nearby boxes no longer
          stack their text on top of each other.
        """
        if not self._show_badges or not self._scene.has_image:
            return
        items = [item for item in self._scene.box_items.values() if item.badge_visible]
        if not items:
            return

        painter.save()
        try:
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            font = QFont(self.font())
            font.setPointSizeF(max(8.0, float(self._tokens.font_size_xs)))
            font.setBold(True)
            painter.setFont(font)
            metrics = QFontMetricsF(font)

            viewport = QRectF(self.viewport().rect())
            padding_x, padding_y = 6.0, 3.0
            height = metrics.height() + padding_y * 2
            max_width = max(70.0, viewport.width() * 0.42)

            # Lay out top-to-bottom so pushed-down chips settle predictably,
            # and keep the selected box last so its chip is never displaced.
            selected_id = None
            for item_id, item in self._scene.box_items.items():
                if item.isSelected():
                    selected_id = item_id
                    break
            ordered = sorted(
                items,
                key=lambda i: (i.annotation_id == selected_id, i.rect.top(), i.rect.left()),
            )

            placed: list[QRectF] = []
            for item in ordered:
                text = "  •  ".join(item.badge_lines)
                if not text:
                    continue
                if metrics.horizontalAdvance(text) + padding_x * 2 > max_width:
                    text = metrics.elidedText(
                        text, Qt.TextElideMode.ElideRight, int(max_width - padding_x * 2)
                    )
                width = metrics.horizontalAdvance(text) + padding_x * 2
                reserved = height + 6 if item.shows_ai_marker else 0

                anchor = self.mapFromScene(item.rect.topLeft())
                chip = self._place_badge(
                    QRectF(float(anchor.x()), float(anchor.y()) - height - 3, width, height),
                    anchor_y=float(anchor.y()),
                    height=height,
                    viewport=viewport,
                    reserved=reserved,
                    placed=placed,
                )
                if chip is None:
                    continue
                placed.append(QRectF(chip).adjusted(-2, -2, reserved + 2, 2))
                self._draw_badge(painter, chip, text, item, metrics, padding_x, reserved)
        finally:
            painter.restore()

    @staticmethod
    def _place_badge(
        preferred: QRectF,
        *,
        anchor_y: float,
        height: float,
        viewport: QRectF,
        reserved: float,
        placed: list[QRectF],
    ) -> QRectF | None:
        """Find a spot for a chip that is on-screen and not already taken."""
        step = height + 3

        def clamp(candidate: QRectF) -> QRectF:
            x = min(candidate.x(), viewport.right() - candidate.width() - reserved - 2)
            x = max(x, viewport.left() + 2)
            y = min(max(candidate.y(), viewport.top() + 2), viewport.bottom() - height - 2)
            return QRectF(x, y, candidate.width(), candidate.height())

        # Above the box first, then just below its top edge, then step downward.
        candidates = [preferred, QRectF(preferred.x(), anchor_y + 3, preferred.width(), height)]
        candidates.extend(
            QRectF(preferred.x(), anchor_y + 3 + step * i, preferred.width(), height)
            for i in range(1, 8)
        )
        for candidate in candidates:
            chip = clamp(candidate)
            probe = QRectF(chip).adjusted(-2, -2, reserved + 2, 2)
            if not any(probe.intersects(taken) for taken in placed):
                return chip
        # Everything collided; draw at the clamped preferred spot rather than
        # dropping the label entirely.
        return clamp(preferred)

    def _draw_badge(
        self,
        painter: QPainter,
        chip: QRectF,
        text: str,
        item: BBoxItem,
        metrics: QFontMetricsF,
        padding_x: float,
        reserved: float,
    ) -> None:
        background = QColor(item.badge_color)
        background.setAlpha(235)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(background))
        painter.drawRoundedRect(chip, 4, 4)

        if item.isSelected():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(self._tokens.text_primary), 1.2))
            painter.drawRoundedRect(chip, 4, 4)

        painter.setPen(QPen(_readable_text_color(background)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(
            chip.adjusted(padding_x, 0, -padding_x, 0),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            text,
        )

        if reserved:
            marker = QRectF(chip.right() + 3, chip.y(), chip.height(), chip.height())
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(self._tokens.ai)))
            painter.drawRoundedRect(marker, 4, 4)
            painter.setPen(QPen(QColor("#ffffff")))
            painter.drawText(marker, int(Qt.AlignmentFlag.AlignCenter), "AI")

    # -- selection ----------------------------------------------------------

    def _on_item_clicked(self, annotation_id: str) -> None:
        self.boxSelected.emit(annotation_id)

    def _on_scene_selection_changed(self) -> None:
        if self._suppress_selection_signal:
            return
        selected = [
            item for item in self._scene.selectedItems() if isinstance(item, BBoxItem)
        ]
        self.boxSelected.emit(selected[0].annotation_id if selected else None)

    def _emit_viewport(self) -> None:
        self.viewportMoved.emit(self.viewport_scene_rect())
