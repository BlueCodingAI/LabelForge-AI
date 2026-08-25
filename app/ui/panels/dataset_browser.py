"""Dataset browser: the left sidebar listing every image.

Spec sections 6 and 44.

Uses a model/view pair rather than ``QListWidget`` so the panel stays
responsive with tens of thousands of images: only the visible delegates are
painted, and thumbnails are requested lazily from
:class:`~app.services.image_service.ImageService` as rows scroll into view.
"""

from __future__ import annotations

from typing import Any, Iterable

from PyQt6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import THUMBNAIL_SIZE, BrowserFilter, ImageStatus
from app.models.dataset import ImageRecord
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import EmptyState, IconButton, PanelHeader

__all__ = ["DatasetBrowserPanel", "ImageListModel", "ImageItemDelegate"]

#: Extra data roles the delegate reads off the model.
ROLE_RECORD = int(Qt.ItemDataRole.UserRole) + 1
ROLE_THUMBNAIL = int(Qt.ItemDataRole.UserRole) + 2
ROLE_IMAGE_ID = int(Qt.ItemDataRole.UserRole) + 3

#: Badge colour per status, resolved against the active tokens at paint time.
_STATUS_TONE: dict[ImageStatus, str] = {
    ImageStatus.UNANNOTATED: "muted",
    ImageStatus.ANNOTATED: "info",
    ImageStatus.MODIFIED: "warning",
    ImageStatus.VALIDATED: "success",
    ImageStatus.NEEDS_REVIEW: "warning",
    ImageStatus.AI_GENERATED: "ai",
    ImageStatus.ERROR: "danger",
}


class ImageListModel(QAbstractListModel):
    """A flat list of the currently visible :class:`ImageRecord` objects."""

    def __init__(self, image_service: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._records: list[ImageRecord] = []
        self._image_service = image_service
        self._thumbnails: dict[str, QPixmap] = {}
        self._row_by_id: dict[str, int] = {}
        self._thumbnail_size = THUMBNAIL_SIZE
        if image_service is not None:
            image_service.thumbnailReady.connect(self._on_thumbnail_ready)

    # -- Qt model API -------------------------------------------------------

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._records)

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)) -> Any:
        if not index.isValid() or not (0 <= index.row() < len(self._records)):
            return None
        record = self._records[index.row()]

        if role == ROLE_RECORD:
            return record
        if role == ROLE_IMAGE_ID:
            return record.id
        if role == int(Qt.ItemDataRole.DisplayRole):
            return record.file_name
        if role == int(Qt.ItemDataRole.ToolTipRole):
            return self._tooltip(record)
        if role == ROLE_THUMBNAIL:
            cached = self._thumbnails.get(record.id)
            if cached is not None:
                return cached
            if self._image_service is not None:
                pixmap = self._image_service.request_thumbnail(record, self._thumbnail_size)
                if pixmap is not None:
                    self._thumbnails[record.id] = pixmap
                    return pixmap
            return None
        return None

    @staticmethod
    def _tooltip(record: ImageRecord) -> str:
        lines = [
            record.file_name,
            str(record.file_path),
            record.dimension_text,
            f"{record.annotation_count} object(s) · {record.status().label}",
        ]
        if record.tags:
            lines.append("tags: " + ", ".join(record.tags))
        if record.load_error:
            lines.append(f"error: {record.load_error}")
        elif record.error_count:
            lines.append(f"{record.error_count} validation error(s)")
        return "\n".join(lines)

    # -- content ------------------------------------------------------------

    def set_records(self, records: Iterable[ImageRecord]) -> None:
        self.beginResetModel()
        self._records = list(records)
        self._row_by_id = {record.id: row for row, record in enumerate(self._records)}
        self.endResetModel()

    def set_thumbnail_size(self, size: int) -> None:
        if size == self._thumbnail_size:
            return
        self._thumbnail_size = size
        self._thumbnails.clear()
        if self._records:
            self.dataChanged.emit(
                self.index(0), self.index(len(self._records) - 1), [ROLE_THUMBNAIL]
            )

    @property
    def thumbnail_size(self) -> int:
        return self._thumbnail_size

    def record_at(self, row: int) -> ImageRecord | None:
        return self._records[row] if 0 <= row < len(self._records) else None

    def row_for_id(self, image_id: str) -> int:
        return self._row_by_id.get(image_id, -1)

    def refresh_id(self, image_id: str) -> None:
        """Repaint one row after its state changed."""
        row = self._row_by_id.get(image_id, -1)
        if row >= 0:
            index = self.index(row)
            self.dataChanged.emit(index, index)

    def invalidate_thumbnail(self, image_id: str) -> None:
        self._thumbnails.pop(image_id, None)
        self.refresh_id(image_id)

    def _on_thumbnail_ready(self, image_id: str, pixmap: Any) -> None:
        if not isinstance(pixmap, QPixmap) or pixmap.isNull():
            return
        self._thumbnails[image_id] = pixmap
        self.refresh_id(image_id)


class ImageItemDelegate(QStyledItemDelegate):
    """Paints one browser row: thumbnail, filename, object count and badges."""

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._thumbnail_size = THUMBNAIL_SIZE
        self._padding = 8

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def set_thumbnail_size(self, size: int) -> None:
        self._thumbnail_size = size

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802
        height = max(46, int(self._thumbnail_size * 0.62) + self._padding * 2)
        return QSize(120, height)

    def paint(  # noqa: C901 - a single cohesive paint routine
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        record: ImageRecord | None = index.data(ROLE_RECORD)
        if record is None:
            super().paint(painter, option, index)
            return

        tokens = self._tokens
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = option.rect
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

            body = QRectF(rect).adjusted(4, 2, -4, -2)
            painter.setPen(Qt.PenStyle.NoPen)
            if selected:
                painter.setBrush(QColor(tokens.bg_selected))
                painter.drawRoundedRect(body, 6, 6)
                painter.setBrush(QColor(tokens.accent))
                painter.drawRoundedRect(QRectF(body.left(), body.top(), 3, body.height()), 1.5, 1.5)
            elif hovered:
                painter.setBrush(QColor(tokens.bg_hover))
                painter.drawRoundedRect(body, 6, 6)

            # -- thumbnail -------------------------------------------------
            thumb_h = int(body.height()) - 8
            thumb_w = int(thumb_h * 1.33)
            thumb_rect = QRect(int(body.left()) + 8, int(body.top()) + 4, thumb_w, thumb_h)

            pixmap: QPixmap | None = index.data(ROLE_THUMBNAIL)
            painter.setBrush(QColor(tokens.bg_input))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(QRectF(thumb_rect), 4, 4)
            if pixmap is not None and not pixmap.isNull():
                scaled = pixmap.scaled(
                    thumb_rect.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                x = thumb_rect.x() + (thumb_rect.width() - scaled.width()) // 2
                y = thumb_rect.y() + (thumb_rect.height() - scaled.height()) // 2
                painter.drawPixmap(x, y, scaled)
            else:
                glyph = "error" if record.load_error else "image"
                pm = icon(glyph, color=tokens.text_muted, size=16).pixmap(16, 16)
                painter.drawPixmap(
                    thumb_rect.center().x() - 8, thumb_rect.center().y() - 8, pm
                )

            # -- text ------------------------------------------------------
            text_left = thumb_rect.right() + 10
            text_width = int(body.right()) - text_left - 8
            if text_width < 30:
                return

            name_font = QFont(option.font)
            name_font.setBold(selected)
            painter.setFont(name_font)
            metrics = QFontMetrics(name_font)
            painter.setPen(QPen(QColor(tokens.text_primary)))
            name = metrics.elidedText(
                record.file_name, Qt.TextElideMode.ElideMiddle, text_width
            )
            name_rect = QRect(text_left, int(body.top()) + 5, text_width, metrics.height())
            painter.drawText(name_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), name)

            detail_font = QFont(option.font)
            detail_font.setPointSize(max(7, option.font.pointSize() - 1))
            painter.setFont(detail_font)
            detail_metrics = QFontMetrics(detail_font)
            painter.setPen(QPen(QColor(tokens.text_muted)))

            count = record.annotation_count
            detail = f"{count} object" + ("" if count == 1 else "s")
            if record.has_dimensions:
                detail += f"  ·  {record.width}×{record.height}"
            detail_rect = QRect(
                text_left,
                name_rect.bottom() + 1,
                text_width,
                detail_metrics.height(),
            )
            painter.drawText(
                detail_rect,
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                detail_metrics.elidedText(detail, Qt.TextElideMode.ElideRight, text_width),
            )

            # -- badges ----------------------------------------------------
            self._paint_badges(painter, record, detail_rect, detail_metrics, tokens)
        finally:
            painter.restore()

    def _paint_badges(
        self,
        painter: QPainter,
        record: ImageRecord,
        detail_rect: QRect,
        metrics: QFontMetrics,
        tokens: DesignTokens,
    ) -> None:
        badges: list[tuple[str, str]] = []
        status = record.status()
        if status is not ImageStatus.ANNOTATED:
            badges.append((status.label, _STATUS_TONE.get(status, "muted")))
        if record.error_count:
            badges.append((f"{record.error_count} err", "danger"))
        elif record.warning_count:
            badges.append((f"{record.warning_count} warn", "warning"))
        if record.is_ai_generated and status is not ImageStatus.AI_GENERATED:
            badges.append(("AI", "ai"))
        if not badges:
            return

        colors = {
            "muted": tokens.text_muted,
            "info": tokens.info,
            "warning": tokens.warning,
            "success": tokens.success,
            "danger": tokens.danger,
            "ai": tokens.ai,
        }
        x = detail_rect.left()
        y = detail_rect.bottom() + 2
        height = metrics.height() + 1
        if y + height > detail_rect.bottom() + height + 4:
            return
        for text, tone in badges[:3]:
            width = metrics.horizontalAdvance(text) + 10
            if x + width > detail_rect.right():
                break
            color = QColor(colors.get(tone, tokens.text_muted))
            chip = QRectF(x, y, width, height)
            faded = QColor(color)
            faded.setAlpha(38)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(faded)
            painter.drawRoundedRect(chip, 3, 3)
            painter.setPen(QPen(color))
            painter.drawText(chip, int(Qt.AlignmentFlag.AlignCenter), text)
            x += width + 4


class DatasetBrowserPanel(QWidget):
    """Left dock: search, filter, and the virtualized image list."""

    imageActivated = pyqtSignal(str)
    contextMenuRequested = pyqtSignal(str, object)
    importRequested = pyqtSignal()

    def __init__(
        self,
        service: DatasetService,
        image_service: Any,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SidePanel")
        self._service = service
        self._tokens = tokens
        self._filter = BrowserFilter.ALL
        self._query = ""
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._header = PanelHeader("Dataset Browser", self, icon_name="grid")
        self._header.add_tool("import", "Import images (Ctrl+I)", self.importRequested.emit)
        self._header.add_tool("refresh", "Refresh the list", self.refresh)
        layout.addWidget(self._header)

        controls = QWidget(self)
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(8, 6, 8, 6)
        controls_layout.setSpacing(6)

        self._search = QLineEdit(controls)
        self._search.setObjectName("SearchField")
        self._search.setPlaceholderText("Search filename, label, metadata, tags…")
        self._search.setClearButtonEnabled(True)
        self._search.addAction(
            icon("search", size=14, color=tokens.text_muted),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        controls_layout.addWidget(self._search)

        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(6)

        self._filter_combo = QComboBox(controls)
        for preset in BrowserFilter:
            self._filter_combo.addItem(preset.label, preset)
        self._filter_combo.setToolTip("Filter the list")
        filter_row.addWidget(self._filter_combo, 1)

        self._count = QLabel("0 images", controls)
        self._count.setProperty("role", "muted")
        filter_row.addWidget(self._count)
        controls_layout.addLayout(filter_row)
        layout.addWidget(controls)

        self._view = QListView(self)
        self._model = ImageListModel(image_service, self._view)
        self._delegate = ImageItemDelegate(tokens, self._view)
        self._view.setModel(self._model)
        self._view.setItemDelegate(self._delegate)
        self._view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._view.setUniformItemSizes(True)
        self._view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._view.setResizeMode(QListView.ResizeMode.Adjust)
        self._view.setMouseTracking(True)
        self._view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._view.setFrameShape(QListView.Shape.NoFrame)
        layout.addWidget(self._view, 1)

        self._empty = EmptyState(
            "No images yet",
            self,
            icon_name="import",
            action_text="Import Images",
            hint="Drop a folder here, or press Ctrl+I.",
        )
        self._empty.actionTriggered.connect(self.importRequested)
        layout.addWidget(self._empty, 1)

        nav = QWidget(self)
        nav_layout = QHBoxLayout(nav)
        nav_layout.setContentsMargins(8, 4, 8, 6)
        nav_layout.setSpacing(6)
        self._prev_button = IconButton("prev", "Previous image (A / ←)", nav, size=16)
        self._next_button = IconButton("next", "Next image (D / →)", nav, size=16)
        self._prev_button.clicked.connect(self.go_previous)
        self._next_button.clicked.connect(self.go_next)
        nav_layout.addWidget(self._prev_button)
        self._position = QLabel("—", nav)
        self._position.setProperty("role", "muted")
        self._position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav_layout.addWidget(self._position, 1)
        nav_layout.addWidget(self._next_button)
        layout.addWidget(nav)

        # Searching re-filters the whole dataset; debounce so typing stays smooth.
        self._search_debounce = QTimer(self)
        self._search_debounce.setSingleShot(True)
        self._search_debounce.setInterval(200)
        self._search_debounce.timeout.connect(self._apply_search)

        self._wire()
        self.refresh()

    # -- wiring -------------------------------------------------------------

    def _wire(self) -> None:
        self._search.textChanged.connect(lambda _: self._search_debounce.start())
        self._filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        self._view.selectionModel().currentChanged.connect(self._on_current_changed)
        self._view.doubleClicked.connect(self._on_double_clicked)
        self._view.customContextMenuRequested.connect(self._on_context_menu)

        service = self._service
        service.datasetChanged.connect(self.refresh)
        service.projectChanged.connect(lambda _p: self.refresh())
        service.imageUpdated.connect(self._on_image_updated)
        service.annotationsChanged.connect(self._on_image_updated)
        service.currentImageChanged.connect(self._on_current_image_changed)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._delegate.set_tokens(tokens)
        self._view.viewport().update()

    # -- state --------------------------------------------------------------

    @property
    def current_filter(self) -> BrowserFilter:
        return self._filter

    @property
    def search_query(self) -> str:
        return self._query

    def set_filter(self, preset: BrowserFilter) -> None:
        index = self._filter_combo.findData(preset)
        if index >= 0:
            self._filter_combo.setCurrentIndex(index)

    def set_search_query(self, query: str) -> None:
        self._search.setText(query)

    def set_thumbnail_size(self, size: int) -> None:
        self._model.set_thumbnail_size(size)
        self._delegate.set_thumbnail_size(size)
        self._view.reset()
        self.refresh()

    def focus_search(self) -> None:
        self._search.setFocus()
        self._search.selectAll()

    def visible_ids(self) -> list[str]:
        """Ids in display order, so navigation respects the active filter."""
        return [
            record.id
            for record in (
                self._model.record_at(row) for row in range(self._model.rowCount())
            )
            if record is not None
        ]

    def selected_ids(self) -> list[str]:
        return [
            index.data(ROLE_IMAGE_ID)
            for index in self._view.selectionModel().selectedIndexes()
            if index.data(ROLE_IMAGE_ID)
        ]

    # -- refresh ------------------------------------------------------------

    def refresh(self) -> None:
        records = self._service.visible_images(self._filter, self._query)
        self._syncing = True
        try:
            self._model.set_records(records)
        finally:
            self._syncing = False

        total = self._service.image_count
        if self._query or self._filter is not BrowserFilter.ALL:
            self._count.setText(f"{len(records):,} / {total:,}")
        else:
            self._count.setText(f"{total:,} image" + ("" if total == 1 else "s"))

        has_any = total > 0
        self._view.setVisible(has_any)
        self._empty.setVisible(not has_any)
        if has_any and not records:
            self._empty.set_message(
                "No images match this filter",
                hint="Clear the search box or switch the filter back to All.",
            )
            self._view.setVisible(False)
            self._empty.setVisible(True)
        else:
            self._empty.set_message(
                "No images yet", hint="Drop a folder here, or press Ctrl+I."
            )

        current = self._service.current_image
        if current is not None:
            self.select_image(current.id)
        self._update_position()

    def select_image(self, image_id: str) -> None:
        row = self._model.row_for_id(image_id)
        if row < 0:
            self._update_position()
            return
        index = self._model.index(row)
        self._syncing = True
        try:
            self._view.setCurrentIndex(index)
            self._view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
        finally:
            self._syncing = False
        self._update_position()

    def go_next(self) -> None:
        self._service.next_image(visible_ids=self.visible_ids())

    def go_previous(self) -> None:
        self._service.previous_image(visible_ids=self.visible_ids())

    # -- events -------------------------------------------------------------

    def _apply_search(self) -> None:
        query = self._search.text().strip()
        if query == self._query:
            return
        self._query = query
        self.refresh()

    def _on_filter_changed(self, index: int) -> None:
        preset = self._filter_combo.itemData(index)
        if isinstance(preset, BrowserFilter) and preset is not self._filter:
            self._filter = preset
            self.refresh()

    def _on_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if self._syncing or not current.isValid():
            return
        image_id = current.data(ROLE_IMAGE_ID)
        if image_id:
            self._service.set_current_image_id(image_id)

    def _on_current_image_changed(self, record: ImageRecord | None, _index: int) -> None:
        if record is not None:
            self.select_image(record.id)
        self._update_position()

    def _on_double_clicked(self, index: QModelIndex) -> None:
        image_id = index.data(ROLE_IMAGE_ID)
        if image_id:
            self.imageActivated.emit(image_id)

    def _on_context_menu(self, position) -> None:
        index = self._view.indexAt(position)
        if not index.isValid():
            return
        image_id = index.data(ROLE_IMAGE_ID)
        if image_id:
            self.contextMenuRequested.emit(image_id, self._view.mapToGlobal(position))

    def _on_image_updated(self, image_id: str) -> None:
        record = self._service.dataset.by_id(image_id)
        if record is None:
            return
        # A record that no longer matches the active filter must leave the list
        # (e.g. it was just annotated while "Unannotated" is selected).
        matches = record.matches_filter(self._filter) and record.matches_search(self._query)
        in_list = self._model.row_for_id(image_id) >= 0
        if matches != in_list:
            self.refresh()
        else:
            self._model.refresh_id(image_id)
            self._update_position()

    def _update_position(self) -> None:
        current = self._service.current_image
        total = self._service.image_count
        if current is None or total == 0:
            self._position.setText("—")
            self._prev_button.setEnabled(False)
            self._next_button.setEnabled(False)
            return
        ids = self.visible_ids()
        if current.id in ids:
            position = ids.index(current.id) + 1
            self._position.setText(f"{position:,} / {len(ids):,}")
            self._prev_button.setEnabled(position > 1)
            self._next_button.setEnabled(position < len(ids))
        else:
            index = self._service.current_index + 1
            self._position.setText(f"{index:,} / {total:,}")
            self._prev_button.setEnabled(index > 1)
            self._next_button.setEnabled(index < total)
