"""Import dialogs and the drag-and-drop helper.

Spec sections 7, 8, 60 and 61.

The dialog covers all three import modes behind one window, keeps every scan
off the GUI thread, and always routes discovered unknown fields through
:class:`UnknownFieldsDialog` before the records reach the project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import QObject, QEvent, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    IMAGE_FILE_FILTER,
    JSON_FILE_FILTER,
    SUPPORTED_ANNOTATION_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    FieldType,
    Severity,
)
from app.models.schema import DatasetSchema, FieldDefinition, infer_field_type
from app.services.dataset_service import DatasetService
from app.services.import_service import (
    ImportOptions,
    ImportResult,
    ImportService,
    build_field_definitions,
)
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Card,
    CollapsibleSection,
    IconButton,
    SectionHeader,
    Separator,
    set_property,
)
from app.utils.logging import get_logger
from app.utils.paths import human_size

logger = get_logger(__name__)

__all__ = [
    "ImportDialog",
    "UnknownFieldsDialog",
    "install_drop_zone",
    "DropZoneFilter",
    "acceptable_drop_paths",
]

_PREVIEW_ROWS = 60


# ---------------------------------------------------------------------------
# Drag and drop (spec 8)
# ---------------------------------------------------------------------------


def acceptable_drop_paths(mime: Any) -> list[Path]:
    """Local image files, folders and annotation files from a drop payload."""
    if mime is None or not mime.hasUrls():
        return []
    accepted: list[Path] = []
    allowed = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_ANNOTATION_EXTENSIONS
    for url in mime.urls():
        if not url.isLocalFile():
            continue
        path = Path(url.toLocalFile())
        try:
            if path.is_dir() or path.suffix.lower() in allowed:
                accepted.append(path)
        except OSError:
            continue
    return accepted


class DropZoneFilter(QObject):
    """Adds drag-and-drop to any widget without subclassing it.

    Installed as an event filter so panels stay independent of import concerns
    and a single overlay implementation serves the whole window.
    """

    def __init__(
        self,
        widget: QWidget,
        on_paths: Callable[[list[Path]], None],
        *,
        message: str = "Drop images, folders or JSON to import",
    ) -> None:
        super().__init__(widget)
        self._widget = widget
        self._on_paths = on_paths
        self._message = message
        self._overlay = QLabel(widget)
        self._overlay.setObjectName("DropOverlay")
        self._overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._overlay.setWordWrap(True)
        self._overlay.hide()
        widget.setAcceptDrops(True)
        widget.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is not self._widget:
            return False

        kind = event.type()
        if kind == QEvent.Type.DragEnter and isinstance(event, QDragEnterEvent):
            paths = acceptable_drop_paths(event.mimeData())
            if paths:
                self._show_overlay(paths)
                event.setDropAction(Qt.DropAction.CopyAction)
                event.acceptProposedAction()
                return True
            event.ignore()
            return True

        if kind == QEvent.Type.DragMove and isinstance(event, QDragMoveEvent):
            if acceptable_drop_paths(event.mimeData()):
                event.acceptProposedAction()
                return True

        if kind == QEvent.Type.DragLeave:
            self._overlay.hide()
            return True

        if kind == QEvent.Type.Drop and isinstance(event, QDropEvent):
            self._overlay.hide()
            paths = acceptable_drop_paths(event.mimeData())
            if paths:
                event.acceptProposedAction()
                # Let the drop finish before opening a modal dialog.
                QTimer.singleShot(0, lambda: self._on_paths(paths))
                return True

        if kind == QEvent.Type.Resize and self._overlay.isVisible():
            self._resize_overlay()

        return False

    def _show_overlay(self, paths: Sequence[Path]) -> None:
        folders = sum(1 for p in paths if p.is_dir())
        files = len(paths) - folders
        parts: list[str] = []
        if files:
            parts.append(f"{files} file" + ("" if files == 1 else "s"))
        if folders:
            parts.append(f"{folders} folder" + ("" if folders == 1 else "s"))
        self._overlay.setText(f"Drop {' and '.join(parts)} to import")
        self._resize_overlay()
        self._overlay.show()
        self._overlay.raise_()

    def _resize_overlay(self) -> None:
        margin = 12
        self._overlay.setGeometry(
            margin,
            margin,
            max(1, self._widget.width() - margin * 2),
            max(1, self._widget.height() - margin * 2),
        )


def install_drop_zone(
    widget: QWidget,
    on_paths: Callable[[list[Path]], None],
    *,
    message: str = "Drop images, folders or JSON to import",
) -> DropZoneFilter:
    """Enable drag-and-drop importing on ``widget``."""
    return DropZoneFilter(widget, on_paths, message=message)


# ---------------------------------------------------------------------------
# Unknown fields (spec 60)
# ---------------------------------------------------------------------------


class UnknownFieldsDialog(QDialog):
    """Offers to adopt fields the import found but the schema lacks.

    Declining is safe and the dialog says so explicitly: the values stay on the
    annotations and are exported either way. Only the *schema entry* is
    optional.
    """

    def __init__(
        self,
        unknown: dict[str, list[Any]],
        schema: DatasetSchema,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._unknown = unknown
        self._definitions = {d.name: d for d in build_field_definitions(unknown)}

        self.setWindowTitle("New fields found")
        self.setMinimumSize(680, 460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        heading = QLabel(
            f"The imported dataset contains {len(unknown)} field(s) that are not "
            "in the current schema.",
            self,
        )
        heading.setProperty("role", "subheading")
        heading.setWordWrap(True)
        layout.addWidget(heading)

        note = QLabel(
            "Adding a field to the schema gives it a proper editor, validation "
            "and statistics. Fields you leave unchecked are still kept on every "
            "annotation and still exported — they simply have no schema entry.",
            self,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        self._table = QTableWidget(0, 4, self)
        self._table.setHorizontalHeaderLabels(["Add", "Field", "Type", "Sample values"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._table, 1)

        self._checks: dict[str, QCheckBox] = {}
        self._combos: dict[str, QComboBox] = {}
        self._populate()

        buttons = QHBoxLayout()
        buttons.setSpacing(8)

        select_all = QPushButton("Select all", self)
        select_all.clicked.connect(lambda: self._set_all(True))
        buttons.addWidget(select_all)

        select_none = QPushButton("Select none", self)
        select_none.clicked.connect(lambda: self._set_all(False))
        buttons.addWidget(select_none)
        buttons.addStretch(1)

        ignore = QPushButton("Ignore", self)
        ignore.setToolTip("Keep the data, but add nothing to the schema")
        ignore.clicked.connect(self._on_ignore)
        buttons.addWidget(ignore)

        selected = QPushButton("Add Selected", self)
        selected.clicked.connect(self.accept)
        buttons.addWidget(selected)

        add_all = QPushButton("Import All", self)
        add_all.setProperty("variant", "primary")
        add_all.setDefault(True)
        add_all.clicked.connect(self._on_import_all)
        buttons.addWidget(add_all)

        layout.addLayout(buttons)

    def _populate(self) -> None:
        for name, samples in sorted(self._unknown.items()):
            row = self._table.rowCount()
            self._table.insertRow(row)

            check = QCheckBox(self._table)
            check.setChecked(True)
            holder = QWidget(self._table)
            holder_layout = QHBoxLayout(holder)
            holder_layout.setContentsMargins(8, 0, 8, 0)
            holder_layout.addWidget(check)
            self._table.setCellWidget(row, 0, holder)
            self._checks[name] = check

            self._table.setItem(row, 1, QTableWidgetItem(name))

            combo = QComboBox(self._table)
            for field_type in FieldType:
                if field_type is FieldType.BBOX:
                    continue
                combo.addItem(field_type.label, field_type)
            definition = self._definitions.get(name)
            if definition is not None:
                index = combo.findData(definition.type)
                if index >= 0:
                    combo.setCurrentIndex(index)
            self._table.setCellWidget(row, 2, combo)
            self._combos[name] = combo

            preview = ", ".join(_render_sample(v) for v in samples[:6])
            if len(samples) > 6:
                preview += f"  (+{len(samples) - 6} more)"
            item = QTableWidgetItem(preview)
            item.setToolTip("\n".join(_render_sample(v) for v in samples[:20]))
            self._table.setItem(row, 3, item)

    def _set_all(self, checked: bool) -> None:
        for check in self._checks.values():
            check.setChecked(checked)

    def _on_import_all(self) -> None:
        self._set_all(True)
        self.accept()

    def _on_ignore(self) -> None:
        self._set_all(False)
        self.accept()

    def selected_definitions(self) -> list[FieldDefinition]:
        """The fields the user chose to add to the schema."""
        chosen: list[FieldDefinition] = []
        for name, check in self._checks.items():
            if not check.isChecked():
                continue
            base = self._definitions.get(name)
            field_type = self._combos[name].currentData()
            options = list(base.options) if base is not None else []
            if field_type is not FieldType.ENUM:
                options = []
            elif not options:
                inferred, inferred_options = infer_field_type(
                    self._unknown.get(name, []), key=name
                )
                options = inferred_options
            try:
                definition = FieldDefinition(name=name, type=field_type, options=options)
            except ValueError as exc:  # pragma: no cover - names are pre-validated
                logger.warning("skipping unusable field '%s': %s", name, exc)
                continue
            if base is not None and base.value_type is not None:
                definition.value_type = base.value_type
            chosen.append(definition)
        return chosen

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens


def _render_sample(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(list(value)[:3]) + ("…}" if len(value) > 3 else "}")
    if isinstance(value, list):
        return f"[{len(value)} items]"
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "…"


# ---------------------------------------------------------------------------
# Import dialog
# ---------------------------------------------------------------------------


class ImportDialog(QDialog):
    """Import images, a folder, or an existing dataset."""

    MODE_IMAGES = "images"
    MODE_FOLDER = "folder"
    MODE_DATASET = "dataset"

    def __init__(
        self,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        initial_paths: Sequence[Path] | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tokens = tokens
        self._import_service = ImportService(self)
        self._result: ImportResult | None = None
        self._busy = False
        # Widgets are wired as they are built, and Qt fires toggled/textChanged
        # during construction. Slots that touch other widgets must no-op until
        # everything exists, or PyQt turns the AttributeError into an abort.
        self._ready = False

        self.setWindowTitle("Import")
        self.setMinimumSize(820, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        layout.addWidget(self._build_mode_selector())
        layout.addWidget(self._build_source_card())
        layout.addWidget(self._build_options_card())
        layout.addWidget(self._build_preview_card(), 1)
        layout.addWidget(self._build_footer())

        self._import_service.progress.connect(self._on_progress)
        self._import_service.finished.connect(self._on_finished)
        self._import_service.failed.connect(self._on_failed)

        self._ready = True
        if initial_paths:
            self._seed_from_paths(list(initial_paths))
        self._update_mode()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_mode_selector(self) -> QWidget:
        host = QWidget(self)
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self._mode_group = QButtonGroup(self)
        self._mode_buttons: dict[str, QRadioButton] = {}
        for mode, label, tip in (
            (self.MODE_IMAGES, "Images", "Pick individual image files"),
            (self.MODE_FOLDER, "Folder", "Scan a folder of images"),
            (self.MODE_DATASET, "Dataset / Manifest", "Import a JSON or JSONL dataset"),
        ):
            button = QRadioButton(label, host)
            button.setToolTip(tip)
            button.toggled.connect(lambda checked: checked and self._update_mode())
            self._mode_group.addButton(button)
            self._mode_buttons[mode] = button
            row.addWidget(button)
        self._mode_buttons[self.MODE_FOLDER].setChecked(True)
        row.addStretch(1)
        return host

    def _build_source_card(self) -> QWidget:
        card = Card(self, margins=(12, 10, 12, 10), spacing=8)

        # -- images mode ------------------------------------------------
        self._images_widget = QWidget(card)
        images_layout = QVBoxLayout(self._images_widget)
        images_layout.setContentsMargins(0, 0, 0, 0)
        images_layout.setSpacing(6)

        self._file_list = QListWidget(self._images_widget)
        self._file_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self._file_list.setMaximumHeight(120)
        images_layout.addWidget(self._file_list)

        image_buttons = QHBoxLayout()
        image_buttons.setSpacing(6)
        add = QPushButton("Add Files…", self._images_widget)
        add.setIcon(icon("add", size=14))
        add.clicked.connect(self._choose_files)
        image_buttons.addWidget(add)
        remove = QPushButton("Remove", self._images_widget)
        remove.clicked.connect(self._remove_selected_files)
        image_buttons.addWidget(remove)
        clear = QPushButton("Clear", self._images_widget)
        clear.clicked.connect(self._file_list.clear)
        image_buttons.addWidget(clear)
        image_buttons.addStretch(1)
        images_layout.addLayout(image_buttons)
        card.add(self._images_widget)

        # -- folder mode ------------------------------------------------
        self._folder_widget = QWidget(card)
        folder_layout = QVBoxLayout(self._folder_widget)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_layout.setSpacing(6)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        self._folder_edit = QLineEdit(self._folder_widget)
        self._folder_edit.setPlaceholderText("Choose a folder of images…")
        self._folder_edit.textChanged.connect(self._schedule_scan)
        folder_row.addWidget(self._folder_edit, 1)
        browse = QPushButton("Browse…", self._folder_widget)
        browse.setIcon(icon("folder", size=14))
        browse.clicked.connect(self._choose_folder)
        folder_row.addWidget(browse)
        folder_layout.addLayout(folder_row)

        self._recursive_check = QCheckBox("Include subfolders", self._folder_widget)
        self._recursive_check.setChecked(True)
        self._recursive_check.toggled.connect(self._schedule_scan)
        folder_layout.addWidget(self._recursive_check)
        card.add(self._folder_widget)

        # -- dataset mode -----------------------------------------------
        self._dataset_widget = QWidget(card)
        dataset_layout = QVBoxLayout(self._dataset_widget)
        dataset_layout.setContentsMargins(0, 0, 0, 0)
        dataset_layout.setSpacing(6)

        manifest_row = QHBoxLayout()
        manifest_row.setSpacing(6)
        self._manifest_edit = QLineEdit(self._dataset_widget)
        self._manifest_edit.setPlaceholderText("Choose a dataset.json or dataset.jsonl…")
        self._manifest_edit.textChanged.connect(self._schedule_scan)
        manifest_row.addWidget(self._manifest_edit, 1)
        manifest_browse = QPushButton("Browse…", self._dataset_widget)
        manifest_browse.setIcon(icon("open", size=14))
        manifest_browse.clicked.connect(self._choose_manifest)
        manifest_row.addWidget(manifest_browse)
        dataset_layout.addLayout(manifest_row)

        base_row = QHBoxLayout()
        base_row.setSpacing(6)
        base_label = QLabel("Images base folder", self._dataset_widget)
        base_label.setProperty("role", "muted")
        base_row.addWidget(base_label)
        self._base_edit = QLineEdit(self._dataset_widget)
        self._base_edit.setPlaceholderText("optional — defaults to the manifest's folder")
        base_row.addWidget(self._base_edit, 1)
        base_browse = QPushButton("Browse…", self._dataset_widget)
        base_browse.clicked.connect(self._choose_base_folder)
        base_row.addWidget(base_browse)
        dataset_layout.addLayout(base_row)
        card.add(self._dataset_widget)

        self._source_summary = QLabel("", card)
        self._source_summary.setProperty("role", "caption")
        self._source_summary.setWordWrap(True)
        card.add(self._source_summary)
        return card

    def _build_options_card(self) -> QWidget:
        card = Card(self, margins=(12, 10, 12, 10), spacing=6)
        card.add(SectionHeader("Options", card))

        row = QHBoxLayout()
        row.setSpacing(16)

        self._pair_check = QCheckBox("Pair <name>.json annotations", card)
        self._pair_check.setChecked(True)
        self._pair_check.setToolTip(
            "Look for a sidecar JSON next to each image, or in an 'annotations' folder.\n"
            "An image with no sidecar is imported as Unannotated."
        )
        row.addWidget(self._pair_check)

        self._hash_check = QCheckBox("Compute SHA-256 hashes", card)
        self._hash_check.setToolTip(
            "Slower, but enables exact duplicate detection later."
        )
        row.addWidget(self._hash_check)

        self._skip_check = QCheckBox("Skip images already in the project", card)
        self._skip_check.setChecked(True)
        row.addWidget(self._skip_check)
        row.addStretch(1)
        card.add_layout(row)
        return card

    def _build_preview_card(self) -> QWidget:
        card = Card(self, margins=(12, 10, 12, 10), spacing=6)
        card.add(SectionHeader("Preview", card))

        self._preview = QTableWidget(0, 4, card)
        self._preview.setHorizontalHeaderLabels(
            ["File", "Dimensions", "Objects", "Status"]
        )
        self._preview.verticalHeader().setVisible(False)
        self._preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._preview.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._preview.setAlternatingRowColors(True)
        header = self._preview.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        card.add(self._preview)

        self._issues_section = CollapsibleSection("Issues", card, expanded=False)
        self._issues_list = QListWidget(self._issues_section)
        self._issues_list.setMaximumHeight(130)
        self._issues_section.add(self._issues_list)
        self._issues_section.setVisible(False)
        card.add(self._issues_section)
        return card

    def _build_footer(self) -> QWidget:
        host = QWidget(self)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._progress = QProgressBar(host)
        self._progress.setVisible(False)
        self._progress.setTextVisible(True)
        layout.addWidget(self._progress)

        row = QHBoxLayout()
        row.setSpacing(8)
        self._status = QLabel("", host)
        self._status.setProperty("role", "muted")
        self._status.setWordWrap(True)
        row.addWidget(self._status, 1)

        self._cancel_button = QPushButton("Cancel", host)
        self._cancel_button.clicked.connect(self._on_cancel)
        row.addWidget(self._cancel_button)

        self._import_button = QPushButton("Import", host)
        self._import_button.setProperty("variant", "primary")
        self._import_button.setDefault(True)
        self._import_button.clicked.connect(self._start_import)
        row.addWidget(self._import_button)
        layout.addLayout(row)
        return host

    # ------------------------------------------------------------------
    # Mode handling
    # ------------------------------------------------------------------

    def _current_mode(self) -> str:
        for mode, button in self._mode_buttons.items():
            if button.isChecked():
                return mode
        return self.MODE_FOLDER

    def _update_mode(self) -> None:
        if not self._ready:
            return
        mode = self._current_mode()
        self._images_widget.setVisible(mode == self.MODE_IMAGES)
        self._folder_widget.setVisible(mode == self.MODE_FOLDER)
        self._dataset_widget.setVisible(mode == self.MODE_DATASET)
        self._schedule_scan()

    def _seed_from_paths(self, paths: list[Path]) -> None:
        """Pre-fill from a drag-and-drop payload."""
        folders = [p for p in paths if p.is_dir()]
        manifests = [
            p for p in paths if p.suffix.lower() in SUPPORTED_ANNOTATION_EXTENSIONS
        ]
        images = [p for p in paths if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]

        if manifests:
            self._mode_buttons[self.MODE_DATASET].setChecked(True)
            self._manifest_edit.setText(str(manifests[0]))
        elif folders:
            self._mode_buttons[self.MODE_FOLDER].setChecked(True)
            self._folder_edit.setText(str(folders[0]))
        elif images:
            self._mode_buttons[self.MODE_IMAGES].setChecked(True)
            for path in images:
                self._file_list.addItem(str(path))

    # ------------------------------------------------------------------
    # Pickers
    # ------------------------------------------------------------------

    def _choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select images", str(Path.home()), IMAGE_FILE_FILTER
        )
        for path in paths:
            self._file_list.addItem(path)
        self._schedule_scan()

    def _remove_selected_files(self) -> None:
        for item in self._file_list.selectedItems():
            self._file_list.takeItem(self._file_list.row(item))
        self._schedule_scan()

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select a folder of images", self._folder_edit.text() or str(Path.home())
        )
        if folder:
            self._folder_edit.setText(folder)

    def _choose_manifest(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a dataset file", str(Path.home()), JSON_FILE_FILTER
        )
        if path:
            self._manifest_edit.setText(path)

    def _choose_base_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select the images base folder")
        if folder:
            self._base_edit.setText(folder)

    # ------------------------------------------------------------------
    # Scanning (counts only, never blocks)
    # ------------------------------------------------------------------

    def _schedule_scan(self, *_args: Any) -> None:
        if not self._ready:
            return
        if not hasattr(self, "_scan_timer"):
            self._scan_timer = QTimer(self)
            self._scan_timer.setSingleShot(True)
            self._scan_timer.setInterval(250)
            self._scan_timer.timeout.connect(self._scan)
        self._scan_timer.start()

    def _scan(self) -> None:
        mode = self._current_mode()
        if mode == self.MODE_IMAGES:
            count = self._file_list.count()
            self._source_summary.setText(
                f"{count} file(s) selected" if count else "No files selected yet."
            )
        elif mode == self.MODE_FOLDER:
            folder = self._folder_edit.text().strip()
            if not folder or not Path(folder).is_dir():
                self._source_summary.setText("Choose a folder to scan.")
            else:
                # Counting is cheap relative to importing, but still capped so a
                # gigantic tree cannot stall the dialog while the user types.
                found = self._import_service.scan_folder(
                    Path(folder), self._options()
                )
                self._source_summary.setText(
                    f"Found {len(found):,} image(s)"
                    + (" including subfolders." if self._recursive_check.isChecked() else ".")
                )
        else:
            manifest = self._manifest_edit.text().strip()
            if not manifest or not Path(manifest).is_file():
                self._source_summary.setText("Choose a dataset JSON or JSONL file.")
            else:
                path = Path(manifest)
                self._source_summary.setText(
                    f"{path.name} · {human_size(path.stat().st_size)}"
                )
        self._import_button.setEnabled(self._has_source())

    def _has_source(self) -> bool:
        mode = self._current_mode()
        if mode == self.MODE_IMAGES:
            return self._file_list.count() > 0
        if mode == self.MODE_FOLDER:
            folder = self._folder_edit.text().strip()
            return bool(folder) and Path(folder).is_dir()
        manifest = self._manifest_edit.text().strip()
        return bool(manifest) and Path(manifest).is_file()

    def _options(self) -> ImportOptions:
        return ImportOptions(
            recursive=self._recursive_check.isChecked(),
            pair_json=self._pair_check.isChecked(),
            compute_hashes=self._hash_check.isChecked(),
            skip_duplicates=self._skip_check.isChecked(),
        )

    # ------------------------------------------------------------------
    # Running the import
    # ------------------------------------------------------------------

    def _start_import(self) -> None:
        if self._busy or not self._has_source():
            return
        options = self._options()
        existing = self._service.dataset
        mode = self._current_mode()

        if mode == self.MODE_IMAGES:
            paths = [Path(self._file_list.item(i).text()) for i in range(self._file_list.count())]
            work = lambda: self._import_service.import_images(paths, options, existing)
        elif mode == self.MODE_FOLDER:
            folder = Path(self._folder_edit.text().strip())
            work = lambda: self._import_service.import_folder(folder, options, existing)
        else:
            manifest = Path(self._manifest_edit.text().strip())
            base = self._base_edit.text().strip() or None
            work = lambda: self._import_service.import_manifest(
                manifest, options, existing, base_dir=base
            )

        self._set_busy(True)
        if not self._import_service.run_async(work):
            self._set_busy(False)
            self._status.setText("An import is already running.")

    def _on_cancel(self) -> None:
        if self._busy:
            self._import_service.cancel()
            self._status.setText("Cancelling…")
            return
        self.reject()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._progress.setVisible(busy)
        self._import_button.setEnabled(not busy and self._has_source())
        self._cancel_button.setText("Cancel" if not busy else "Stop")
        for widget in (
            self._images_widget, self._folder_widget, self._dataset_widget,
            self._pair_check, self._hash_check, self._skip_check,
        ):
            widget.setEnabled(not busy)

    def _on_progress(self, done: int, total: int, name: str) -> None:
        self._progress.setMaximum(max(1, total))
        self._progress.setValue(done)
        self._progress.setFormat(f"%v / %m — {name}")

    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        set_property(self._status, "role", "error")
        self._status.setText(f"Import failed: {message}")

    def _on_finished(self, result: object) -> None:
        self._set_busy(False)
        if not isinstance(result, ImportResult):
            return
        self._result = result
        self._populate_preview(result)

        if result.cancelled:
            self._status.setText(f"Cancelled — {result.summary()}")
            return
        if not result.records:
            set_property(self._status, "role", "warning")
            self._status.setText(
                "Nothing was imported. " + (result.summary() if result.issues else "")
            )
            return

        definitions = self._ask_about_unknown_fields(result)
        added = self._service.add_images(result.records)
        if definitions:
            self._service.add_schema_fields(definitions)

        self._service.emit_status(
            f"Imported {added:,} image(s)"
            + (f", added {len(definitions)} schema field(s)" if definitions else "")
        )
        self.accept()

    def _ask_about_unknown_fields(self, result: ImportResult) -> list[FieldDefinition]:
        unknown = {
            name: samples
            for name, samples in result.unknown_fields.items()
            if not self._service.schema.has(name)
        }
        if not unknown:
            return []
        dialog = UnknownFieldsDialog(unknown, self._service.schema, self._tokens, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return []
        return dialog.selected_definitions()

    def _populate_preview(self, result: ImportResult) -> None:
        self._preview.setRowCount(0)
        for record in result.records[:_PREVIEW_ROWS]:
            row = self._preview.rowCount()
            self._preview.insertRow(row)
            self._preview.setItem(row, 0, QTableWidgetItem(record.file_name))
            self._preview.setItem(row, 1, QTableWidgetItem(record.dimension_text))
            self._preview.setItem(row, 2, QTableWidgetItem(str(record.annotation_count)))
            status = "Error" if record.load_error else (
                "Annotated" if record.is_annotated else "Unannotated"
            )
            self._preview.setItem(row, 3, QTableWidgetItem(status))

        self._issues_list.clear()
        for issue in result.issues[:200]:
            self._issues_list.addItem(issue.render())
        has_issues = bool(result.issues)
        self._issues_section.setVisible(has_issues)
        if has_issues:
            self._issues_section.set_title(f"Issues ({len(result.issues)})")
            self._issues_section.set_expanded(result.error_count > 0)

        set_property(
            self._status,
            "role",
            "error" if result.error_count else ("warning" if result.warning_count else "muted"),
        )
        extra = ""
        if len(result.records) > _PREVIEW_ROWS:
            extra = f"  (showing the first {_PREVIEW_ROWS})"
        self._status.setText(result.summary() + extra)

    # ------------------------------------------------------------------

    @property
    def result_data(self) -> ImportResult | None:
        return self._result

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def reject(self) -> None:  # noqa: D102 - Qt override
        if self._busy:
            self._import_service.cancel()
        super().reject()
