"""Centre workspace: the image canvas plus its tool strip, minimap and crop
viewer.

Spec sections 9-13, 45-47. This panel owns no annotation state; it renders what
:class:`DatasetService` holds and routes every edit back through it.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QPointF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.constants import CanvasTool, ZOOM_MAX, ZOOM_MIN
from app.models.annotation import Annotation, BBox
from app.models.dataset import ImageRecord
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.canvas import ImageCanvas
from app.ui.widgets.common import (
    Card,
    EmptyState,
    IconButton,
    SectionHeader,
    ToolbarSeparator,
)
from app.ui.widgets.minimap import CropViewer, Minimap
from app.utils.image_utils import ImageAdjustments
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["CanvasPanel"]


class CanvasPanel(QWidget):
    """Assembles the canvas with its surrounding controls."""

    createBoxRequested = pyqtSignal(object)              # BBox
    canvasContextMenuRequested = pyqtSignal(object, object)
    boxContextMenuRequested = pyqtSignal(str, object)
    zoomChanged = pyqtSignal(float)
    cursorPositionChanged = pyqtSignal(object)           # QPointF | None

    def __init__(
        self,
        service: DatasetService,
        image_service: Any,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._image_service = image_service
        self._tokens = tokens
        self._record: ImageRecord | None = None
        self._source_pixmap: QPixmap | None = None
        self._adjustments = ImageAdjustments()
        self._syncing = False
        self._pending_bbox: tuple[str, BBox] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._toolbar = self._build_toolbar()
        layout.addWidget(self._toolbar)

        body = QWidget(self)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        self._canvas = ImageCanvas(tokens, body)
        body_layout.addWidget(self._canvas, 1)

        self._side = self._build_side_column()
        body_layout.addWidget(self._side)
        layout.addWidget(body, 1)

        self._empty = EmptyState(
            "No image loaded",
            self,
            icon_name="image",
            hint="Select an image in the browser, or import a folder with Ctrl+I.",
        )
        layout.addWidget(self._empty, 1)
        self._empty.setVisible(True)
        body.setVisible(False)
        self._body = body

        # A resize should re-fit only once the user stops dragging.
        self._refit_timer = QTimer(self)
        self._refit_timer.setSingleShot(True)
        self._refit_timer.setInterval(120)
        self._refit_timer.timeout.connect(self._maybe_refit)
        self._fit_on_resize = True

        self._wire()
        # Show the current image immediately rather than waiting for the
        # next navigation signal.
        self._on_image_changed(service.current_image, service.current_index)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> QWidget:
        bar = QWidget(self)
        bar.setObjectName("PanelHeader")
        bar.setFixedHeight(38)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)

        self._tool_buttons: dict[CanvasTool, IconButton] = {}
        for tool, icon_name, tooltip in (
            (CanvasTool.SELECT, "select", "Select and edit boxes (V)"),
            (CanvasTool.CREATE_BOX, "draw_box", "Draw a new bounding box (B)"),
            (CanvasTool.PAN, "pan", "Pan the image (H, or hold Space)"),
        ):
            button = IconButton(icon_name, tooltip, bar, size=17, checkable=True)
            button.clicked.connect(lambda _c=False, t=tool: self.set_tool(t))
            self._tool_buttons[tool] = button
            layout.addWidget(button)
        self._tool_buttons[CanvasTool.SELECT].setChecked(True)

        layout.addWidget(ToolbarSeparator(bar))

        for icon_name, tooltip, slot in (
            ("zoom_out", "Zoom out (Ctrl+-)", lambda: self._canvas.zoom_out()),
            ("zoom_in", "Zoom in (Ctrl++)", lambda: self._canvas.zoom_in()),
            ("fit", "Fit to window (F)", self.fit_to_window),
            ("zoom_100", "Actual size (Ctrl+1)", lambda: self._canvas.zoom_to_actual()),
        ):
            button = IconButton(icon_name, tooltip, bar, size=17)
            button.clicked.connect(lambda _c=False, s=slot: s())
            layout.addWidget(button)

        self._zoom_label = QLabel("100%", bar)
        self._zoom_label.setObjectName("StatusChip")
        self._zoom_label.setMinimumWidth(48)
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._zoom_label)

        layout.addWidget(ToolbarSeparator(bar))

        self._labels_toggle = IconButton("tag", "Show label badges", bar, size=17, checkable=True)
        self._labels_toggle.setChecked(True)
        self._labels_toggle.clicked.connect(
            lambda checked: self._canvas.set_badges_visible(checked)
        )
        layout.addWidget(self._labels_toggle)

        self._grid_toggle = IconButton("grid", "Show pixel grid", bar, size=17, checkable=True)
        self._grid_toggle.clicked.connect(lambda checked: self._canvas.set_grid_visible(checked))
        layout.addWidget(self._grid_toggle)

        self._minimap_toggle = IconButton("minimap", "Show navigator", bar, size=17, checkable=True)
        self._minimap_toggle.setChecked(True)
        self._minimap_toggle.clicked.connect(self._update_side_visibility)
        layout.addWidget(self._minimap_toggle)

        self._crop_toggle = IconButton("crop", "Show object preview", bar, size=17, checkable=True)
        self._crop_toggle.setChecked(True)
        self._crop_toggle.clicked.connect(self._update_side_visibility)
        layout.addWidget(self._crop_toggle)

        self._adjust_toggle = IconButton(
            "sliders", "Preview adjustments (never modifies the source image)", bar,
            size=17, checkable=True,
        )
        self._adjust_toggle.clicked.connect(self._update_side_visibility)
        layout.addWidget(self._adjust_toggle)

        layout.addStretch(1)

        self._cursor_label = QLabel("", bar)
        self._cursor_label.setObjectName("StatusChip")
        self._cursor_label.setMinimumWidth(90)
        layout.addWidget(self._cursor_label)
        return bar

    def _build_side_column(self) -> QWidget:
        column = QWidget(self)
        column.setFixedWidth(196)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self._minimap = Minimap(self._tokens, column)
        layout.addWidget(self._minimap, 0, Qt.AlignmentFlag.AlignHCenter)

        crop_card = Card(column, margins=(8, 8, 8, 8), spacing=6)
        crop_card.add(SectionHeader("Object Preview", crop_card))
        self._crop_viewer = CropViewer(self._tokens, crop_card)
        self._crop_viewer.setMinimumHeight(150)
        crop_card.add(self._crop_viewer)
        self._crop_card = crop_card
        layout.addWidget(crop_card)

        self._adjust_card = self._build_adjustments(column)
        layout.addWidget(self._adjust_card)
        self._adjust_card.setVisible(False)

        layout.addStretch(1)
        return column

    def _build_adjustments(self, parent: QWidget) -> Card:
        """Non-destructive preview controls (spec 45)."""
        card = Card(parent, margins=(8, 8, 8, 8), spacing=6)
        card.add(SectionHeader("Preview Adjustments", card))

        note = QLabel("Display only — source images are never modified.", card)
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        card.add(note)

        self._sliders: dict[str, QSlider] = {}
        for key, label in (("brightness", "Brightness"), ("contrast", "Contrast"), ("sharpness", "Sharpen")):
            caption = QLabel(label, card)
            caption.setProperty("role", "caption")
            card.add(caption)
            slider = QSlider(Qt.Orientation.Horizontal, card)
            slider.setRange(20, 250)  # maps to a 0.2 .. 2.5 enhancement factor
            slider.setValue(100)
            slider.setToolTip(f"{label}: 100% is unmodified")
            slider.valueChanged.connect(self._on_adjustment_changed)
            self._sliders[key] = slider
            card.add(slider)

        self._grayscale_check = QCheckBox("Grayscale preview", card)
        self._grayscale_check.toggled.connect(self._on_adjustment_changed)
        card.add(self._grayscale_check)

        reset = QPushButton("Reset", card)
        reset.setIcon(icon("refresh", size=13))
        reset.clicked.connect(self.reset_adjustments)
        card.add(reset)
        return card

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def _wire(self) -> None:
        canvas = self._canvas
        canvas.boxCreated.connect(self._on_box_created)
        canvas.boxSelected.connect(self._on_box_selected)
        canvas.boxGeometryChanging.connect(self._on_geometry_changing)
        canvas.boxGeometryCommitted.connect(self._on_geometry_committed)
        canvas.zoomChanged.connect(self._on_zoom_changed)
        canvas.viewportMoved.connect(self._minimap.set_viewport)
        canvas.cursorMoved.connect(self._on_cursor_moved)
        canvas.boxContextMenuRequested.connect(self.boxContextMenuRequested)
        canvas.canvasContextMenuRequested.connect(self.canvasContextMenuRequested)
        canvas.boxDoubleClicked.connect(self._on_box_double_clicked)

        self._minimap.navigateRequested.connect(canvas.center_on_scene_point)

        service = self._service
        service.currentImageChanged.connect(self._on_image_changed)
        service.annotationsChanged.connect(self._on_annotations_changed)
        service.annotationUpdated.connect(self._on_annotation_updated)
        service.selectionChanged.connect(self._on_selection_changed)
        service.schemaChanged.connect(lambda _s: self._refresh_annotations())

        if self._image_service is not None:
            self._image_service.fullImageReady.connect(self._on_full_image_ready)
            self._image_service.loadFailed.connect(self._on_load_failed)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._canvas.set_tokens(tokens)
        self._minimap.set_tokens(tokens)
        self._crop_viewer.set_tokens(tokens)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def canvas(self) -> ImageCanvas:
        return self._canvas

    @property
    def zoom(self) -> float:
        return self._canvas.zoom

    def set_tool(self, tool: CanvasTool) -> None:
        self._canvas.set_tool(tool)
        for candidate, button in self._tool_buttons.items():
            button.setChecked(candidate is tool)

    def fit_to_window(self) -> None:
        self._fit_on_resize = True
        self._canvas.fit_to_window()

    def zoom_to_actual(self) -> None:
        self._fit_on_resize = False
        self._canvas.zoom_to_actual()

    def zoom_in(self) -> None:
        self._fit_on_resize = False
        self._canvas.zoom_in()

    def zoom_out(self) -> None:
        self._fit_on_resize = False
        self._canvas.zoom_out()

    def zoom_to_selection(self) -> None:
        annotation = self._service.selected_annotation
        if annotation is not None and annotation.bbox is not None:
            self._fit_on_resize = False
            self._canvas.zoom_to_bbox(annotation.bbox)

    def set_minimap_visible(self, visible: bool) -> None:
        self._minimap_toggle.setChecked(visible)
        self._update_side_visibility()

    def set_crop_viewer_visible(self, visible: bool) -> None:
        self._crop_toggle.setChecked(visible)
        self._update_side_visibility()

    def set_badges_visible(self, visible: bool) -> None:
        self._labels_toggle.setChecked(visible)
        self._canvas.set_badges_visible(visible)

    def reset_adjustments(self) -> None:
        for slider in self._sliders.values():
            slider.blockSignals(True)
            slider.setValue(100)
            slider.blockSignals(False)
        self._grayscale_check.blockSignals(True)
        self._grayscale_check.setChecked(False)
        self._grayscale_check.blockSignals(False)
        self._adjustments.reset()
        self._apply_pixmap()

    # ------------------------------------------------------------------
    # Image loading
    # ------------------------------------------------------------------

    def _on_image_changed(self, record: ImageRecord | None, _index: int) -> None:
        self._record = record
        self._source_pixmap = None
        has_record = record is not None
        self._body.setVisible(has_record)
        self._empty.setVisible(not has_record)

        if record is None:
            self._canvas.set_image(None)
            self._minimap.set_image(None, QSize())
            self._crop_viewer.set_source(None)
            self._crop_viewer.set_bbox(None)
            return

        if record.load_error:
            self._empty.set_message(
                f"Cannot display {record.file_name}",
                hint=record.load_error,
            )
            self._body.setVisible(False)
            self._empty.setVisible(True)
            return

        self._fit_on_resize = True
        pixmap = None
        if self._image_service is not None:
            pixmap = self._image_service.request_full_image(record)
        if pixmap is not None:
            self._install_pixmap(record.id, pixmap)
        else:
            # Still loading; show the empty state's spinner-equivalent message.
            self._canvas.set_image(None)

    def _on_full_image_ready(self, image_id: str, pixmap: Any) -> None:
        if self._record is None or image_id != self._record.id:
            return
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            self._install_pixmap(image_id, pixmap)

    def _on_load_failed(self, image_id: str, message: str) -> None:
        if self._record is None or image_id != self._record.id:
            return
        self._body.setVisible(False)
        self._empty.set_message(f"Cannot display {self._record.file_name}", hint=message)
        self._empty.setVisible(True)

    def _install_pixmap(self, image_id: str, pixmap: QPixmap) -> None:
        record = self._record
        if record is None or record.id != image_id:
            return
        self._source_pixmap = pixmap
        self._body.setVisible(True)
        self._empty.setVisible(False)

        # Dimensions may not have been probed yet at import time.
        if not record.has_dimensions and not pixmap.isNull():
            record.width, record.height = pixmap.width(), pixmap.height()

        self._apply_pixmap()
        self._refresh_annotations()
        self._update_side_visibility()

    def _apply_pixmap(self) -> None:
        pixmap = self._source_pixmap
        if pixmap is None or pixmap.isNull():
            return
        display = pixmap
        if not self._adjustments.is_identity and self._image_service is not None:
            adjusted = self._adjusted_pixmap(pixmap)
            if adjusted is not None:
                display = adjusted
        self._canvas.set_image(display, reset_view=self._fit_on_resize)
        self._minimap.set_image(pixmap, QSize(pixmap.width(), pixmap.height()))
        self._minimap.set_viewport(self._canvas.viewport_scene_rect())
        self._crop_viewer.set_source(pixmap)

    def _adjusted_pixmap(self, pixmap: QPixmap) -> QPixmap | None:
        """Apply preview adjustments through PIL, leaving the file untouched."""
        record = self._record
        if record is None or self._image_service is None:
            return None
        try:
            from app.utils.image_utils import apply_adjustments, pil_to_qimage_args
            from PyQt6.QtGui import QImage

            image = self._image_service.load_pil(record)
            if image is None:
                return None
            adjusted = apply_adjustments(image, self._adjustments)
            data, width, height, stride, fmt = pil_to_qimage_args(adjusted)
            qimage = QImage(
                data,
                width,
                height,
                stride,
                QImage.Format.Format_RGBA8888
                if fmt == "RGBA8888"
                else QImage.Format.Format_RGB888,
            ).copy()
            return QPixmap.fromImage(qimage)
        except Exception as exc:  # noqa: BLE001 - preview must never crash the panel
            logger.warning("preview adjustment failed: %s", exc)
            return None

    def _on_adjustment_changed(self, *_args: object) -> None:
        self._adjustments.brightness = self._sliders["brightness"].value() / 100.0
        self._adjustments.contrast = self._sliders["contrast"].value() / 100.0
        self._adjustments.sharpness = self._sliders["sharpness"].value() / 100.0
        self._adjustments.grayscale = self._grayscale_check.isChecked()
        previous_fit = self._fit_on_resize
        self._fit_on_resize = False
        self._apply_pixmap()
        self._refresh_annotations()
        self._fit_on_resize = previous_fit

    # ------------------------------------------------------------------
    # Annotations
    # ------------------------------------------------------------------

    def _refresh_annotations(self) -> None:
        record = self._record
        if record is None:
            return
        self._syncing = True
        try:
            self._canvas.set_annotations(
                record.annotations,
                self._service.schema.badge_fields(),
                selected_id=self._service.selected_annotation_id,
            )
        finally:
            self._syncing = False
        self._minimap.set_annotations(record.annotations)
        self._update_crop()

    def _on_annotations_changed(self, image_id: str) -> None:
        if self._record and image_id == self._record.id:
            self._refresh_annotations()

    def _on_annotation_updated(self, image_id: str, annotation_id: str) -> None:
        if not self._record or image_id != self._record.id:
            return
        annotation = self._record.find_annotation(annotation_id)
        if annotation is None:
            self._refresh_annotations()
            return
        # Skip the item currently being dragged; it already has the geometry.
        if self._pending_bbox and self._pending_bbox[0] == annotation_id:
            return
        self._canvas.update_annotation(annotation, self._service.schema.badge_fields())
        self._minimap.set_annotations(self._record.annotations)
        if annotation_id == self._service.selected_annotation_id:
            self._update_crop()

    def _on_selection_changed(self, annotation_id: object) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._canvas.select_box(annotation_id if isinstance(annotation_id, str) else None)
        finally:
            self._syncing = False
        if isinstance(annotation_id, str):
            self._canvas.ensure_box_visible(annotation_id)
        self._update_crop()

    def _update_crop(self) -> None:
        annotation = self._service.selected_annotation
        if annotation is None or annotation.bbox is None:
            self._crop_viewer.set_bbox(None)
            return
        self._crop_viewer.set_bbox(
            annotation.bbox, annotation.display_label(self._service.schema.label_field)
        )

    # ------------------------------------------------------------------
    # Canvas events
    # ------------------------------------------------------------------

    def _on_box_created(self, bbox: object) -> None:
        if isinstance(bbox, BBox):
            self.createBoxRequested.emit(bbox)

    def _on_box_selected(self, annotation_id: object) -> None:
        if self._syncing:
            return
        self._service.select_annotation(annotation_id if isinstance(annotation_id, str) else None)

    def _on_geometry_changing(self, annotation_id: str, bbox: object) -> None:
        """Live drag: update the inspector without pushing an undo step."""
        if not isinstance(bbox, BBox):
            return
        self._pending_bbox = (annotation_id, bbox)
        self._service.set_bbox(annotation_id, bbox, mergeable=True)
        self._minimap.set_annotations(self._record.annotations if self._record else [])
        if annotation_id == self._service.selected_annotation_id:
            self._crop_viewer.set_bbox(bbox)

    def _on_geometry_committed(self, annotation_id: str, bbox: object) -> None:
        self._pending_bbox = None
        if isinstance(bbox, BBox):
            self._service.set_bbox(annotation_id, bbox, mergeable=False)
        self._update_crop()

    def _on_box_double_clicked(self, annotation_id: str) -> None:
        self._service.select_annotation(annotation_id)
        self.zoom_to_selection()

    def _on_zoom_changed(self, factor: float) -> None:
        self._zoom_label.setText(f"{factor * 100:.0f}%")
        self._minimap.set_viewport(self._canvas.viewport_scene_rect())
        self.zoomChanged.emit(factor)

    def _on_cursor_moved(self, point: object) -> None:
        if isinstance(point, QPointF):
            self._cursor_label.setText(f"x {point.x():.0f}  y {point.y():.0f}")
        else:
            self._cursor_label.setText("")
        self.cursorPositionChanged.emit(point)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _update_side_visibility(self) -> None:
        show_minimap = self._minimap_toggle.isChecked() and self._minimap.has_content
        show_crop = self._crop_toggle.isChecked()
        show_adjust = self._adjust_toggle.isChecked()
        self._minimap.setVisible(show_minimap)
        self._crop_card.setVisible(show_crop)
        self._adjust_card.setVisible(show_adjust)
        self._side.setVisible(show_minimap or show_crop or show_adjust)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refit_timer.start()

    def _maybe_refit(self) -> None:
        if self._fit_on_resize and self._canvas.has_image:
            self._canvas.fit_to_window()
        self._minimap.set_viewport(self._canvas.viewport_scene_rect())
