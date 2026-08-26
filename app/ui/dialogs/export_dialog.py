"""Export dialog: pick a layout, see exactly what will be written, then write it.

Why the dialog is shaped this way:

* Export is the only place the application writes bulk data *outside* the
  project, so nothing is ever written on a guess. The right-hand panel is
  refreshed (debounced) from :meth:`ExportService.preview`, which runs the very
  same planner the real export uses - what the panel promises is what the run
  does, including filename collisions and source/destination overlaps.
* Pointing the export at the folder the images came from is the one mistake
  that can cost a user their source data. An output folder *inside* a source
  folder therefore warns, and an output folder that *is* a source folder blocks
  the Export button outright.
* The run itself goes through :meth:`ExportService.run_async` so the GUI thread
  stays free: progress, the live file name and a Cancel that actually cancels
  are only possible while the event loop keeps turning.
* Every option is bound straight to ``project.export_config`` because that
  object is persisted with the project - the next export should start where the
  last one left off.
"""

from __future__ import annotations

import inspect
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.constants import ExportFormat, Severity
from app.models.augmentation import AugmentationPipeline
from app.models.dataset import ImageRecord
from app.models.project import ExportConfig, Project
from app.services.dataset_service import DatasetService
from app.services.export_service import (
    DATASET_JSON_NAME,
    DATASET_JSONL_NAME,
    MANIFEST_FILE_NAME,
    ExportPreview,
    ExportResult,
    ExportService,
)
from app.settings import Settings
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Card,
    ElidedLabel,
    KeyValueRow,
    SectionHeader,
    StatCard,
    set_property,
)
from app.ui.widgets.json_editor import JsonEditorWidget
from app.utils.json_utils import to_jsonable
from app.utils.logging import get_logger
from app.utils.paths import human_size, is_within, same_path, sanitize_filename

logger = get_logger(__name__)

__all__ = ["ExportDialog", "run_export"]

#: Options change while the user types; re-planning on every keystroke would
#: make the dialog feel sticky on a large dataset.
_PREVIEW_DEBOUNCE_MS = 220

#: Same placeholder dialect as the export service and the prompt templates.
_PLACEHOLDER_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")

#: Objects shown in the rendered conversation example before it is truncated.
_EXAMPLE_MAX_OBJECTS = 3

#: Distinct image folders inspected when looking for source/output overlap.
#: Each one costs a filesystem ``resolve()``, so the scan is bounded; the
#: export service refuses to overwrite a source file regardless of what the
#: dialog managed to warn about.
_MAX_SCANNED_IMAGE_DIRS = 256

#: Image records inspected while collecting those folders. A dataset whose
#: images all share one parent would otherwise never reach the folder cap, so
#: opening the dialog would walk every record on the GUI thread.
_MAX_SCANNED_IMAGE_RECORDS = 5000

_VARIABLE_HELP = (
    "{{filename}} exported image name  ·  {{image_width}} / {{image_height}} pixels  ·  "
    "{{schema}} the field list from the dataset schema"
)

#: ``format -> (one-line description, tiny sample of the resulting layout)``.
_FORMAT_INFO: dict[ExportFormat, tuple[str, str]] = {
    ExportFormat.IMAGES_AND_JSON: (
        "One JSON file per image, beside a copy of the image. Easiest to diff "
        "and to hand-edit.",
        "output/\n"
        "  images/cat.jpg\n"
        "  annotations/cat.json   [ {\"bbox\": [12, 40, 220, 310], \"label\": \"cat\"} ]",
    ),
    ExportFormat.MANIFEST: (
        f"Every image and its annotations in a single {DATASET_JSON_NAME}, with "
        f"the schema embedded.",
        "output/\n"
        f"  {DATASET_JSON_NAME}\n"
        "    { \"schema\": {...},\n"
        "      \"images\": [ { \"file\": \"images/cat.jpg\", \"width\": 640,\n"
        "                    \"annotations\": [...] } ] }",
    ),
    ExportFormat.JSONL: (
        "One compact JSON object per line. Streams into training pipelines "
        "without loading the whole file.",
        "output/\n"
        f"  {DATASET_JSONL_NAME}\n"
        "    {\"file\":\"images/cat.jpg\",\"width\":640,\"height\":480,"
        "\"annotations\":[...]}\n"
        "    {\"file\":\"images/dog.jpg\", ...}",
    ),
    ExportFormat.VLM_CONVERSATION: (
        "Human/assistant turns ready for vision-language fine-tuning; the "
        "assistant turn is the annotation JSON.",
        "output/\n"
        f"  {DATASET_JSONL_NAME}\n"
        "    {\"image\":\"images/cat.jpg\",\"conversations\":[\n"
        "       {\"from\":\"human\",\"value\":\"<image>\\nAnalyze ...\"},\n"
        "       {\"from\":\"gpt\",\"value\":\"{\\\"objects\\\":[...]}\"}]}",
    ),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _substitute(text: str, variables: dict[str, Any]) -> str:
    """Replace ``{{name}}`` placeholders, leaving unknown ones visible.

    Deliberately mirrors :func:`app.services.export_service._substitute` so the
    live example in this dialog cannot disagree with the file the export
    writes; an unknown variable stays on screen instead of silently blanking.
    """

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in variables:
            value = variables[key]
            return "" if value is None else str(value)
        return match.group(0)

    return _PLACEHOLDER_RE.sub(replace, text or "")


def _compact_json(value: Any) -> str:
    """Whitespace-free JSON, matching the assistant turn the exporter writes."""
    return json.dumps(to_jsonable(value), ensure_ascii=False, separators=(",", ":"))


def _thousands(value: int) -> str:
    return f"{int(value):,}"


def _format_duration(seconds: float) -> str:
    """Readable run time; sub-minute runs read better in seconds."""
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes} m {rest:02d} s"


def _subfolder_prefix(raw: str) -> str:
    """The posix prefix a configured subfolder actually becomes on disk.

    Mirrors :func:`app.services.export_service._split_subfolder` segment for
    segment - ``sanitize_filename`` included - so the preview cannot advertise
    a folder the export would never create: ``"my:images"`` is written as
    ``my_images`` and the "already contains files" check has to look there.
    """
    segments: list[str] = []
    for part in str(raw or "").strip().replace("\\", "/").split("/"):
        part = part.strip()
        if not part or part == ".":
            continue
        cleaned = sanitize_filename(part, fallback="")
        if cleaned:
            segments.append(cleaned)
    return "/".join(segments)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class _MessageList(QWidget):
    """A titled, icon-prefixed list of conflicts, errors or warnings.

    Hides itself entirely when there is nothing to say: an empty box titled
    "Warnings" reads as a broken panel rather than a clean run.
    """

    def __init__(
        self,
        title: str,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        icon_name: str = "warning",
        tone: str = "warning",
        max_height: int = 160,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._icon_name = icon_name
        self._tone = tone
        self._messages: list[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._header = SectionHeader(title, self)
        layout.addWidget(self._header)

        self._list = QListWidget(self)
        self._list.setWordWrap(True)
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._list.setMaximumHeight(max_height)
        layout.addWidget(self._list)

        self.setVisible(False)

    def set_messages(self, messages: Sequence[str], *, title: str | None = None) -> None:
        self._messages = [str(text) for text in messages]
        if title is not None:
            self._header.setText(title.upper())
        self._rebuild()

    def messages(self) -> list[str]:
        return list(self._messages)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._rebuild()

    def _rebuild(self) -> None:
        self._list.clear()
        colour = {
            "warning": self._tokens.warning,
            "danger": self._tokens.danger,
            "error": self._tokens.danger,
            "success": self._tokens.success,
            "info": self._tokens.info,
        }.get(self._tone, self._tokens.text_secondary)
        glyph = icon(self._icon_name, color=colour, size=14)
        for text in self._messages:
            item = QListWidgetItem(glyph, text)
            item.setToolTip(text)
            self._list.addItem(item)
        self.setVisible(bool(self._messages))


class _NoticeStrip(QWidget):
    """One tinted line of "you should know this before you press Export".

    Separate from :class:`_MessageList` because the things it says are not
    problems and must not be counted as conflicts; like that widget it hides
    itself when there is nothing to say, so the options column never grows a
    permanently blank row.
    """

    def __init__(
        self,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        icon_name: str = "info",
        tone: str = "info",
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._icon_name = icon_name
        self._tone = tone

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self._glyph = QLabel(self)
        self._glyph.setFixedWidth(18)
        row.addWidget(self._glyph, 0, Qt.AlignmentFlag.AlignTop)

        self._text = QLabel("", self)
        self._text.setWordWrap(True)
        self._text.setProperty("role", "caption")
        row.addWidget(self._text, 1)

        self._apply_icon()
        self.setVisible(False)

    def set_message(self, message: str) -> None:
        self._text.setText(message)
        self.setToolTip(message)
        self.setVisible(bool(message))

    def message(self) -> str:
        return self._text.text()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._apply_icon()

    def _apply_icon(self) -> None:
        colour = {
            "info": self._tokens.info,
            "warning": self._tokens.warning,
            "danger": self._tokens.danger,
            "success": self._tokens.success,
        }.get(self._tone, self._tokens.text_secondary)
        self._glyph.setPixmap(icon(self._icon_name, size=16, color=colour).pixmap(16, 16))


class _FormatCard(QFrame):
    """A radio card for one :class:`ExportFormat`.

    A bare combo hides the difference between four layouts that produce very
    different folders; the card shows the description and a sample of the
    output so the choice can be made without reading the manual.
    """

    chosen = pyqtSignal(object)  # ExportFormat

    def __init__(
        self,
        export_format: ExportFormat,
        description: str,
        sample: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("card", "true")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._format = export_format

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(6)

        self.radio = QRadioButton(export_format.label, self)
        font = self.radio.font()
        font.setBold(True)
        self.radio.setFont(font)
        layout.addWidget(self.radio)

        self._description = QLabel(description, self)
        self._description.setWordWrap(True)
        self._description.setProperty("role", "caption")
        self._description.setIndent(22)
        layout.addWidget(self._description)

        self._sample = QLabel(sample, self)
        self._sample.setObjectName("CodeView")
        self._sample.setMargin(8)
        self._sample.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._sample.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._sample)

        self.radio.toggled.connect(self._on_toggled)

    @property
    def export_format(self) -> ExportFormat:
        return self._format

    def set_checked(self, checked: bool) -> None:
        if self.radio.isChecked() != checked:
            self.radio.setChecked(checked)
        self._apply_state(checked)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Make the whole card the hit target, not just the 15px radio dot."""
        self.radio.setChecked(True)
        super().mousePressEvent(event)

    def _on_toggled(self, checked: bool) -> None:
        self._apply_state(checked)
        if checked:
            self.chosen.emit(self._format)

    def _apply_state(self, checked: bool) -> None:
        set_property(self, "card", "elevated" if checked else "true")


# ---------------------------------------------------------------------------
# The dialog
# ---------------------------------------------------------------------------


class ExportDialog(QDialog):
    """Configure, preview and run a dataset export.

    The dialog owns no export logic of its own: it edits
    ``project.export_config`` in place, asks :class:`ExportService` what that
    configuration would produce, and hands the same object to
    :meth:`ExportService.run_async` when the user commits.
    """

    #: Emitted when the user asks for validation to be run before exporting.
    #: The main window owns the validation service; the dialog must not import
    #: it, because running validation here would block the GUI thread.
    validationRequested = pyqtSignal()

    #: Emitted with the :class:`ExportResult` once a run finishes (ok or not).
    exportFinished = pyqtSignal(object)

    _PAGE_OPTIONS = 0
    _PAGE_RUNNING = 1
    _PAGE_RESULT = 2

    def __init__(
        self,
        service: DatasetService,
        export_service: ExportService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        validation_report: Any = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._export_service = export_service
        self._tokens = tokens
        self._validation_report = validation_report
        self._validation_prompt_answered = validation_report is not None

        self._project: Project = service.project
        self._config: ExportConfig = self._project.export_config
        self._loading = True
        #: False until every widget exists. Qt fires ``toggled`` while the
        #: cards are still being assembled, and a slot that reaches a
        #: not-yet-created widget aborts the process in PyQt rather than
        #: raising something catchable.
        self._ready = False
        self._running = False
        #: True only across the ``run_async`` call, which emits ``failed``
        #: synchronously when a run is already in flight - the one failure the
        #: dialog must report before ``_running`` has been set.
        self._starting = False
        self._succeeded = False
        self._torn_down = False
        self._preview: ExportPreview | None = None
        self._last_result: ExportResult | None = None
        self._run_started_at = 0.0
        self._blocking_reasons: list[str] = []
        self._local_notices: list[str] = []

        self._source_dirs = self._collect_source_dirs()

        self.setWindowTitle("Export dataset")
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(960, 620)
        self.resize(1140, 760)

        # Timers first: building the UI wires slots that may already want to
        # schedule a preview refresh.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(_PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._update_elapsed)

        self._build_ui()
        self._ready = True
        self._load_from_config()
        self._loading = False

        self._export_service.progress.connect(self._on_progress)
        self._export_service.finished.connect(self._on_finished)
        self._export_service.failed.connect(self._on_failed)

        self._refresh_preview()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        outer.addLayout(self._build_header())

        self._pages = QStackedWidget(self)
        self._pages.addWidget(self._build_options_page())
        self._pages.addWidget(self._build_running_page())
        self._pages.addWidget(self._build_result_page())
        outer.addWidget(self._pages, 1)

        outer.addLayout(self._build_button_bar())

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)

        glyph = QLabel(self)
        glyph.setPixmap(icon("export", size=22, color=self._tokens.accent).pixmap(22, 22))
        glyph.setFixedWidth(24)
        self._header_icon = glyph
        row.addWidget(glyph, 0, Qt.AlignmentFlag.AlignTop)

        text_column = QVBoxLayout()
        text_column.setContentsMargins(0, 0, 0, 0)
        text_column.setSpacing(2)

        title = QLabel("Export dataset", self)
        title.setProperty("role", "heading")
        text_column.addWidget(title)

        self._subtitle = QLabel("", self)
        self._subtitle.setProperty("role", "caption")
        self._subtitle.setWordWrap(True)
        text_column.addWidget(self._subtitle)

        row.addLayout(text_column, 1)
        return row

    # -- options page ---------------------------------------------------

    def _build_options_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, page)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_options_column(splitter))
        splitter.addWidget(self._build_preview_column(splitter))
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([620, 460])
        layout.addWidget(splitter)
        self._splitter = splitter
        return page

    def _build_options_column(self, parent: QWidget) -> QWidget:
        scroll = QScrollArea(parent)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        host = QWidget(scroll)
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 12, 0)
        column.setSpacing(12)

        column.addWidget(self._build_destination_card(host))
        column.addWidget(self._build_format_card(host))
        column.addWidget(self._build_layout_card(host))
        column.addWidget(self._build_augmentation_card(host))
        column.addWidget(self._build_records_card(host))
        column.addWidget(self._build_conversation_card(host))
        column.addStretch(1)

        scroll.setWidget(host)
        return scroll

    def _build_destination_card(self, parent: QWidget) -> QWidget:
        card = Card(parent)
        card.body().addWidget(SectionHeader("Destination", card))

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self._folder_edit = QLineEdit(card)
        self._folder_edit.setPlaceholderText("Choose a folder to write the dataset into…")
        self._folder_edit.setClearButtonEnabled(True)
        self._folder_edit.textChanged.connect(self._on_folder_text_changed)
        row.addWidget(self._folder_edit, 1)

        browse = QPushButton("Browse…", card)
        browse.setIcon(icon("folder", size=16))
        browse.setToolTip("Pick the output folder")
        browse.clicked.connect(self._on_browse)
        row.addWidget(browse)
        card.add_layout(row)

        self._folder_notice = QLabel("", card)
        self._folder_notice.setWordWrap(True)
        self._folder_notice.setVisible(False)
        card.add(self._folder_notice)

        return card

    def _build_format_card(self, parent: QWidget) -> QWidget:
        card = Card(parent)
        card.body().addWidget(SectionHeader("Format", card))

        self._format_group = QButtonGroup(self)
        self._format_group.setExclusive(True)
        self._format_cards: dict[ExportFormat, _FormatCard] = {}

        for index, export_format in enumerate(ExportFormat):
            description, sample = _FORMAT_INFO[export_format]
            format_card = _FormatCard(export_format, description, sample, card)
            format_card.chosen.connect(self._on_format_chosen)
            self._format_group.addButton(format_card.radio, index)
            self._format_cards[export_format] = format_card
            card.add(format_card)

        return card

    def _build_layout_card(self, parent: QWidget) -> QWidget:
        card = Card(parent)
        card.body().addWidget(SectionHeader("Images", card))

        self._copy_group = QButtonGroup(self)
        self._copy_group.setExclusive(True)

        # Named for what the user gets, not for the mechanism. "Copy" vs
        # "reference" describes the implementation; "images + annotations" vs
        # "annotations only" describes the output they are choosing between.
        self._copy_radio = QRadioButton("Images + annotations", card)
        self._copy_radio.setToolTip(
            "Copies every image into the export folder alongside its annotations.\n"
            "Produces a self-contained dataset; costs disk space equal to the images."
        )
        self._reference_radio = QRadioButton("Annotations only (no image files)", card)
        self._reference_radio.setToolTip(
            "Writes only the JSON. Each record points at the original image path,\n"
            "so nothing is copied and the export is a few kilobytes."
        )
        self._copy_group.addButton(self._copy_radio, 1)
        self._copy_group.addButton(self._reference_radio, 0)
        card.add(self._copy_radio)
        card.add(self._reference_radio)
        self._copy_radio.toggled.connect(self._on_copy_images_toggled)

        self._images_subfolder = QLineEdit(card)
        self._images_subfolder.setPlaceholderText("images")
        self._images_subfolder.textChanged.connect(
            lambda text: self._set_config("images_subfolder", text)
        )
        self._images_row = self._labelled_row("Images subfolder", self._images_subfolder, card)
        card.add(self._images_row)

        self._annotations_subfolder = QLineEdit(card)
        self._annotations_subfolder.setPlaceholderText("annotations")
        self._annotations_subfolder.textChanged.connect(
            lambda text: self._set_config("annotations_subfolder", text)
        )
        self._annotations_row = self._labelled_row(
            "Annotations subfolder", self._annotations_subfolder, card
        )
        card.add(self._annotations_row)

        return card

    def _build_augmentation_card(self, parent: QWidget) -> QWidget:
        """The augmentation switch, a summary of the pipeline, and a way in.

        The pipeline itself is project data and is edited in its own dialog;
        this card only decides whether the export replays it. It still shows
        the pipeline's own description, because "generate augmented copies" is
        an unanswerable question until you can see which operations would run.
        """
        card = Card(parent)
        self._augmentation_card = card
        card.body().addWidget(SectionHeader("Augmentation", card))

        self._augment_check = self._checkbox(
            card,
            "Generate augmented copies",
            "Replay the augmentation pipeline during the export, writing extra "
            "variants of every image alongside the originals.",
            "augment_on_export",
        )
        # ``_checkbox`` already writes the flag back; this second connection
        # carries the consequences (pipeline switch, summary, preview).
        self._augment_check.toggled.connect(self._on_augment_toggled)

        self._augment_summary = QLabel("", card)
        self._augment_summary.setWordWrap(True)
        self._augment_summary.setProperty("role", "caption")
        card.add(self._augment_summary)

        self._augment_notice = _NoticeStrip(self._tokens, card)
        card.add(self._augment_notice)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self._augment_edit_button = QPushButton("Edit augmentation…", card)
        self._augment_edit_button.setIcon(icon("sliders", size=16))
        self._augment_edit_button.setToolTip(
            "Choose which operations run, tune them and preview them on a real image."
        )
        self._augment_edit_button.clicked.connect(self._on_edit_augmentation)
        row.addWidget(self._augment_edit_button)
        row.addStretch(1)
        card.add_layout(row)

        return card

    def _build_records_card(self, parent: QWidget) -> QWidget:
        card = Card(parent)
        card.body().addWidget(SectionHeader("Records", card))

        self._include_provenance = self._checkbox(
            card,
            "Include provenance _metadata",
            "Write the author, review state and AI model of every annotation into "
            "a _metadata block.",
            "include_provenance",
        )
        self._integer_bbox = self._checkbox(
            card,
            "Round bounding boxes to whole pixels",
            "Most training pipelines expect integer coordinates.",
            "integer_bbox",
        )
        self._pretty_print = self._checkbox(
            card,
            "Pretty-print JSON",
            "Indented output is readable and diffable; JSON Lines is always compact.",
            "pretty_print",
        )
        self._skip_unannotated = self._checkbox(
            card,
            "Skip images with no annotations",
            "Leaves empty images out of the export entirely.",
            "skip_unannotated",
        )
        self._only_reviewed = self._checkbox(
            card,
            "Only export reviewed or approved images",
            "Images still marked unreviewed, AI-suggested, human-edited or rejected "
            "are skipped.",
            "only_reviewed",
        )
        self._write_manifest = self._checkbox(
            card,
            f"Write {MANIFEST_FILE_NAME}",
            "A run report listing counts, renames, errors and the settings used.",
            "write_manifest",
        )
        self._block_on_errors = self._checkbox(
            card,
            "Block the export while validation errors exist",
            "Turn this off to export a dataset that still has known errors.",
            "block_on_errors",
        )
        return card

    def _build_conversation_card(self, parent: QWidget) -> QWidget:
        card = Card(parent)
        self._conversation_card = card
        card.body().addWidget(SectionHeader("VLM conversation", card))

        self._conversation_note = QLabel("", card)
        self._conversation_note.setProperty("role", "muted")
        self._conversation_note.setWordWrap(True)
        card.add(self._conversation_note)

        instruction_label = QLabel("Instruction template (the human turn)", card)
        instruction_label.setProperty("role", "caption")
        card.add(instruction_label)

        self._instruction_edit = QPlainTextEdit(card)
        self._instruction_edit.setMinimumHeight(78)
        self._instruction_edit.setPlaceholderText(
            "<image>\nAnalyze this image and return structured annotation."
        )
        self._instruction_edit.textChanged.connect(self._on_instruction_changed)
        card.add(self._instruction_edit)

        variables = QLabel(_VARIABLE_HELP, card)
        variables.setProperty("role", "muted")
        variables.setWordWrap(True)
        variables.setToolTip(
            "Unknown variables are left in the output verbatim so a typo stays visible."
        )
        card.add(variables)

        roles = QHBoxLayout()
        roles.setContentsMargins(0, 0, 0, 0)
        roles.setSpacing(8)
        self._human_role = QLineEdit(card)
        self._human_role.setPlaceholderText("human")
        self._human_role.textChanged.connect(
            lambda text: self._set_config("conversation_human_role", text)
        )
        self._assistant_role = QLineEdit(card)
        self._assistant_role.setPlaceholderText("gpt")
        self._assistant_role.textChanged.connect(
            lambda text: self._set_config("conversation_assistant_role", text)
        )
        roles.addWidget(self._labelled_row("Human role", self._human_role, card), 1)
        roles.addWidget(self._labelled_row("Assistant role", self._assistant_role, card), 1)
        card.add_layout(roles)

        # This format ignores "Images subfolder" and uses its own prefix
        # (ExportService._build_plan), so without this field the folder the
        # images land in would be uneditable and the control above would look
        # like it worked.
        self._image_prefix_edit = QLineEdit(card)
        self._image_prefix_edit.setPlaceholderText("images")
        self._image_prefix_edit.setToolTip(
            "Folder the images are copied into, and the path written into every "
            "sample's \"image\" field."
        )
        self._image_prefix_edit.textChanged.connect(
            lambda text: self._set_config("conversation_image_prefix", text)
        )
        card.add(self._labelled_row("Image path prefix", self._image_prefix_edit, card))

        system_label = QLabel("System prompt (optional)", card)
        system_label.setProperty("role", "caption")
        card.add(system_label)

        self._system_prompt = QPlainTextEdit(card)
        self._system_prompt.setMinimumHeight(56)
        self._system_prompt.setPlaceholderText(
            "Left empty, no system turn is written."
        )
        self._system_prompt.textChanged.connect(self._on_system_prompt_changed)
        card.add(self._system_prompt)

        self._example_caption = QLabel("Rendered example of one output line", card)
        self._example_caption.setProperty("role", "caption")
        card.add(self._example_caption)

        self._example_view = JsonEditorWidget(card, read_only=True)
        self._example_view.set_tokens(self._tokens)
        self._example_view.setMinimumHeight(150)
        card.add(self._example_view)

        return card

    # -- preview column -------------------------------------------------

    def _build_preview_column(self, parent: QWidget) -> QWidget:
        scroll = QScrollArea(parent)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        host = QWidget(scroll)
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)

        card = Card(host)
        card.body().addWidget(SectionHeader("Preview", card))

        stats = QHBoxLayout()
        stats.setContentsMargins(0, 0, 0, 0)
        stats.setSpacing(8)
        self._stat_images = StatCard("Images", "0", card)
        self._stat_annotations = StatCard("Annotations", "0", card)
        stats.addWidget(self._stat_images, 1)
        stats.addWidget(self._stat_annotations, 1)
        card.add_layout(stats)

        validation = QHBoxLayout()
        validation.setContentsMargins(0, 0, 0, 0)
        validation.setSpacing(8)
        self._stat_errors = StatCard("Validation errors", "0", card)
        self._stat_warnings = StatCard("Warnings", "0", card)
        validation.addWidget(self._stat_errors, 1)
        validation.addWidget(self._stat_warnings, 1)
        card.add_layout(validation)

        self._row_destination = KeyValueRow("Destination", "—", card, key_width=104)
        self._row_format = KeyValueRow("Format", "—", card, key_width=104)
        self._row_augmentation = KeyValueRow("Augmentation", "—", card, key_width=104)
        self._row_size = KeyValueRow("Estimated size", "—", card, key_width=104)
        self._row_skipped = KeyValueRow("Skipped", "—", card, key_width=104)
        for row in (
            self._row_destination,
            self._row_format,
            self._row_augmentation,
            self._row_size,
            self._row_skipped,
        ):
            card.add(row)
        # Only shown once augmentation actually changes the output; an
        # "Augmentation: —" row on every export would be noise.
        self._row_augmentation.setVisible(False)

        self._validation_note = QLabel("", card)
        self._validation_note.setWordWrap(True)
        self._validation_note.setVisible(False)
        card.add(self._validation_note)

        self._conflicts = _MessageList("Conflicts", self._tokens, card)
        card.add(self._conflicts)

        column.addWidget(card)
        column.addStretch(1)

        scroll.setWidget(host)
        return scroll

    # -- running page ---------------------------------------------------

    def _build_running_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addStretch(1)

        card = Card(page)
        card.body().addWidget(SectionHeader("Exporting", card))

        self._progress_headline = QLabel("Preparing…", card)
        self._progress_headline.setProperty("role", "subheading")
        card.add(self._progress_headline)

        self._progress_bar = QProgressBar(card)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setTextVisible(False)
        card.add(self._progress_bar)

        self._progress_file = ElidedLabel("", card)
        self._progress_file.setProperty("role", "caption")
        card.add(self._progress_file)

        self._progress_elapsed = QLabel("", card)
        self._progress_elapsed.setProperty("role", "muted")
        card.add(self._progress_elapsed)

        layout.addWidget(card)
        layout.addStretch(2)
        return page

    # -- result page ----------------------------------------------------

    def _build_result_page(self) -> QWidget:
        page = QWidget(self)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        host = QWidget(scroll)
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)

        card = Card(host)
        self._result_headline = QLabel("", card)
        self._result_headline.setProperty("role", "subheading")
        card.add(self._result_headline)

        stats = QHBoxLayout()
        stats.setContentsMargins(0, 0, 0, 0)
        stats.setSpacing(8)
        self._stat_files = StatCard("Files written", "0", card)
        self._stat_copied = StatCard("Images copied", "0", card)
        self._stat_duration = StatCard("Duration", "0 s", card)
        stats.addWidget(self._stat_files, 1)
        stats.addWidget(self._stat_copied, 1)
        stats.addWidget(self._stat_duration, 1)
        card.add_layout(stats)

        self._result_output = KeyValueRow("Output folder", "—", card, key_width=104)
        self._result_manifest = KeyValueRow("Manifest", "—", card, key_width=104)
        card.add(self._result_output)
        card.add(self._result_manifest)

        self._result_errors = _MessageList(
            "Errors", self._tokens, card, icon_name="error", tone="danger", max_height=180
        )
        card.add(self._result_errors)

        self._result_warnings = _MessageList(
            "Warnings", self._tokens, card, icon_name="warning", tone="warning", max_height=180
        )
        card.add(self._result_warnings)

        column.addWidget(card)
        column.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll)
        return page

    # -- button bar -----------------------------------------------------

    def _build_button_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(8)

        self._status_label = QLabel("", self)
        self._status_label.setWordWrap(True)
        bar.addWidget(self._status_label, 1)

        self._open_folder_button = QPushButton("Open output folder", self)
        self._open_folder_button.setIcon(icon("folder", size=16))
        self._open_folder_button.clicked.connect(self._on_open_output_folder)
        self._open_folder_button.setVisible(False)
        bar.addWidget(self._open_folder_button)

        self._back_button = QPushButton("Back to options", self)
        self._back_button.clicked.connect(self._on_back_to_options)
        self._back_button.setVisible(False)
        bar.addWidget(self._back_button)

        self._cancel_run_button = QPushButton("Cancel export", self)
        self._cancel_run_button.setProperty("variant", "danger")
        self._cancel_run_button.setIcon(icon("cancel", size=16, color=self._tokens.danger))
        self._cancel_run_button.clicked.connect(self._on_cancel_run)
        self._cancel_run_button.setVisible(False)
        bar.addWidget(self._cancel_run_button)

        self._close_button = QPushButton("Cancel", self)
        self._close_button.clicked.connect(self._on_close_clicked)
        bar.addWidget(self._close_button)

        self._export_button = QPushButton("Export", self)
        self._export_button.setProperty("variant", "primary")
        self._export_button.setDefault(True)
        self._export_button.setIcon(icon("export", size=16, color=self._tokens.accent_text))
        self._export_button.clicked.connect(self._on_export_clicked)
        bar.addWidget(self._export_button)

        return bar

    # -- construction helpers -------------------------------------------

    @staticmethod
    def _labelled_row(label: str, editor: QWidget, parent: QWidget) -> QWidget:
        host = QWidget(parent)
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        caption = QLabel(label, host)
        caption.setProperty("role", "caption")
        caption.setMinimumWidth(132)
        row.addWidget(caption)
        row.addWidget(editor, 1)
        return host

    def _checkbox(
        self, card: Card, text: str, tooltip: str, field: str
    ) -> QCheckBox:
        box = QCheckBox(text, card)
        box.setToolTip(tooltip)
        box.toggled.connect(lambda checked, name=field: self._set_config(name, checked))
        card.add(box)
        return box

    # ------------------------------------------------------------------
    # Config binding
    # ------------------------------------------------------------------

    def _load_from_config(self) -> None:
        """Populate every control from ``project.export_config``."""
        config = self._config
        folder = config.output_folder
        self._folder_edit.setText(str(folder) if folder is not None else "")

        chosen = config.format if config.format in self._format_cards else ExportFormat.IMAGES_AND_JSON
        for export_format, card in self._format_cards.items():
            card.set_checked(export_format is chosen)

        self._copy_radio.setChecked(config.copy_images)
        self._reference_radio.setChecked(not config.copy_images)
        self._images_subfolder.setText(config.images_subfolder)
        self._annotations_subfolder.setText(config.annotations_subfolder)

        self._include_provenance.setChecked(config.include_provenance)
        self._integer_bbox.setChecked(config.integer_bbox)
        self._pretty_print.setChecked(config.pretty_print)
        self._skip_unannotated.setChecked(config.skip_unannotated)
        self._only_reviewed.setChecked(config.only_reviewed)
        self._write_manifest.setChecked(config.write_manifest)
        self._block_on_errors.setChecked(config.block_on_errors)
        self._augment_check.setChecked(config.augment_on_export)

        self._instruction_edit.setPlainText(config.conversation_instruction)
        self._image_prefix_edit.setText(config.conversation_image_prefix)
        self._human_role.setText(config.conversation_human_role)
        self._assistant_role.setText(config.conversation_assistant_role)
        self._system_prompt.setPlainText(config.conversation_system_prompt)

        self._sync_dependent_controls()

    def _set_config(self, field: str, value: Any) -> None:
        """Write one option back into the project's export config.

        Never raises: a rejected value is logged and reported in the status
        strip rather than escaping a Qt slot.
        """
        if self._loading:
            return
        try:
            if getattr(self._config, field) == value:
                return
            setattr(self._config, field, value)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.warning("Rejected export option %s=%r: %s", field, value, exc)
            self._set_status(f"That value is not valid for {field}.", Severity.WARNING)
            return
        self._project.touch()
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        if self._loading:
            return
        self._preview_timer.start()

    # -- option slots ---------------------------------------------------

    def _on_folder_text_changed(self, text: str) -> None:
        cleaned = text.strip()
        self._set_config("output_folder", Path(cleaned) if cleaned else None)
        self._schedule_preview()

    def _on_browse(self) -> None:
        try:
            start = self._folder_edit.text().strip()
            if not start:
                remembered = Settings.instance().last_export_dir
                start = str(remembered) if remembered is not None else ""
            chosen = QFileDialog.getExistingDirectory(
                self, "Choose the export output folder", start
            )
            if chosen:
                self._folder_edit.setText(str(Path(chosen)))
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not open the folder chooser")
            self._set_status(f"Could not open the folder chooser: {exc}", Severity.ERROR)

    def _on_format_chosen(self, export_format: object) -> None:
        if not isinstance(export_format, ExportFormat):
            return
        for candidate, card in self._format_cards.items():
            card.set_checked(candidate is export_format)
        self._set_config("format", export_format)
        self._sync_dependent_controls()
        self._schedule_preview()

    def _on_copy_images_toggled(self, checked: bool) -> None:
        self._set_config("copy_images", bool(checked))
        self._sync_dependent_controls()

    def _on_augment_toggled(self, checked: bool) -> None:
        """Keep the pipeline's own switch in step with the export option.

        Two flags gate the same idea: ``ExportConfig.augment_on_export`` says
        the *export* should replay the pipeline, while
        ``AugmentationPipeline.enabled`` is the pipeline's master switch - and
        it is the one :meth:`AugmentationPipeline.output_count` consults.
        Ticking this box while the pipeline is switched off would therefore
        promise copies that would never be written, so ticking switches the
        pipeline on. Unticking deliberately does *not* switch it off: turning
        this export off must not quietly dismantle a pipeline the user
        assembled in the editor.
        """
        if self._loading:
            return
        try:
            pipeline = self._pipeline
            if checked and pipeline.active_ops and not pipeline.enabled:
                pipeline.enabled = True
                self._project.touch()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not switch the augmentation pipeline on")
            self._set_status(
                f"Could not switch the augmentation pipeline on: {exc}", Severity.ERROR
            )
        self._update_augmentation_controls()
        self._schedule_preview()

    def _on_edit_augmentation(self) -> None:
        """Open the augmentation editor, then re-read whatever it changed.

        The import is deliberately lazy: the editor is a sibling dialog that
        pulls in the imaging stack for its live preview, and a missing or
        broken editor must cost this dialog one disabled button, not the
        ability to export at all.
        """
        try:
            from app.ui.dialogs.augmentation_dialog import AugmentationDialog
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("The augmentation editor could not be imported")
            self._set_status(
                "The augmentation editor is not available in this build.", Severity.ERROR
            )
            QMessageBox.warning(
                self,
                "Augmentation editor unavailable",
                "The augmentation editor could not be opened.\n\n"
                f"{exc}\n\n"
                "The rest of the export is unaffected; existing augmentation "
                "settings are still used if 'Generate augmented copies' is on.",
            )
            return

        try:
            dialog = self._new_augmentation_dialog(AugmentationDialog)
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("The augmentation editor could not be constructed")
            self._set_status(
                f"Could not open the augmentation editor: {exc}", Severity.ERROR
            )
            QMessageBox.warning(
                self,
                "Augmentation editor unavailable",
                f"The augmentation editor could not be opened.\n\n{exc}",
            )
            return

        try:
            dialog.exec()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("The augmentation editor failed while open")
            self._set_status(f"The augmentation editor failed: {exc}", Severity.ERROR)
        finally:
            dialog.deleteLater()

        # The editor replaces ``project.augmentation`` outright and its master
        # switch also writes ``augment_on_export`` - so everything here is
        # re-read from the project rather than assumed unchanged. The checkbox
        # is refreshed under the loading guard so that adopting the config's
        # value cannot be mistaken for the user having clicked it.
        was_loading = self._loading
        self._loading = True
        try:
            self._augment_check.setChecked(bool(self._config.augment_on_export))
        finally:
            self._loading = was_loading
        self._update_augmentation_controls()
        self._refresh_preview()

    def _new_augmentation_dialog(self, factory: Any) -> QDialog:
        """Build the editor, tolerating a differently-ordered signature.

        The house signature is ``(service, tokens, parent)``; falling back to
        binding by parameter name means a sibling dialog that names its
        arguments differently degrades into a working editor instead of a
        TypeError raised out of a slot.
        """
        try:
            return factory(self._service, self._tokens, self)
        except TypeError:
            logger.debug("Falling back to keyword construction of %r", factory)
        candidates: dict[str, Any] = {
            "service": self._service,
            "dataset_service": self._service,
            "tokens": self._tokens,
            "parent": self,
            "pipeline": self._pipeline,
        }
        parameters = inspect.signature(factory).parameters
        return factory(**{k: v for k, v in candidates.items() if k in parameters})

    def _on_instruction_changed(self) -> None:
        self._set_config("conversation_instruction", self._instruction_edit.toPlainText())
        self._schedule_preview()

    def _on_system_prompt_changed(self) -> None:
        self._set_config("conversation_system_prompt", self._system_prompt.toPlainText())
        self._schedule_preview()

    def _sync_dependent_controls(self) -> None:
        """Enable only the controls that affect the chosen format."""
        is_conversation = self._config.format is ExportFormat.VLM_CONVERSATION
        per_image_json = self._config.format is ExportFormat.IMAGES_AND_JSON
        copying = self._config.copy_images

        # The conversation format copies into ``conversation_image_prefix``
        # instead, which has its own field in the VLM card below.
        uses_images_subfolder = copying and not is_conversation
        self._images_row.setEnabled(uses_images_subfolder)
        if uses_images_subfolder:
            images_hint = "Folder inside the export that receives the copied images."
        elif not copying:
            images_hint = "Only used when images are copied into the export."
        else:
            images_hint = (
                f"'{ExportFormat.VLM_CONVERSATION.label}' uses the image path prefix "
                f"in the VLM conversation card instead."
            )
        self._images_subfolder.setToolTip(images_hint)
        self._annotations_row.setEnabled(per_image_json)
        self._annotations_subfolder.setToolTip(
            "Folder inside the export that receives one JSON file per image."
            if per_image_json
            else f"Only used by the '{ExportFormat.IMAGES_AND_JSON.label}' format."
        )

        # Both JSONL layouts are written one compact record per line, so the
        # flag genuinely does nothing there.
        line_oriented = self._config.format in (
            ExportFormat.JSONL,
            ExportFormat.VLM_CONVERSATION,
        )
        self._pretty_print.setEnabled(not line_oriented)
        if line_oriented:
            self._pretty_print.setToolTip(
                "JSON Lines is one compact record per line by definition."
            )
        else:
            self._pretty_print.setToolTip(
                "Indented output is readable and diffable; JSON Lines is always compact."
            )

        self._conversation_card.setEnabled(is_conversation)
        self._conversation_card.setToolTip(
            ""
            if is_conversation
            else f"Only used by the '{ExportFormat.VLM_CONVERSATION.label}' format."
        )
        self._conversation_note.setText(
            "Each image becomes one sample: an optional system turn, the human "
            "instruction below, then the assistant turn holding the annotation JSON."
            if is_conversation
            else f"Choose '{ExportFormat.VLM_CONVERSATION.label}' above to edit these options."
        )

        # The augmentation card reads both the format (for the geometry
        # notice) and the image mode, so it is refreshed from here as well.
        self._update_augmentation_controls()

    # ------------------------------------------------------------------
    # Augmentation
    # ------------------------------------------------------------------

    @property
    def _pipeline(self) -> AugmentationPipeline:
        """The project's pipeline, re-read every time.

        Deliberately not cached: the augmentation editor commits by *replacing*
        ``project.augmentation``, so a reference taken when this dialog opened
        would go on describing the pipeline the user just edited away from.
        """
        return self._project.augmentation

    def _augmentation_in_effect(self) -> bool:
        """True when this export would really write augmented copies.

        All three conditions matter: the export flag, a pipeline that would do
        something, and images to do it to - ``copy_images`` off writes no image
        files at all, so there is nothing to augment however the pipeline is
        configured.
        """
        try:
            return (
                bool(self._config.augment_on_export)
                and bool(self._config.copy_images)
                and self._pipeline.is_active
            )
        except Exception:  # noqa: BLE001 - a broken pipeline must not break the dialog
            logger.exception("Could not evaluate the augmentation pipeline")
            return False

    def _written_image_count(self, image_count: int) -> int:
        """How many image files the run would write, augmentation included."""
        if not self._augmentation_in_effect():
            return image_count
        try:
            return int(self._pipeline.output_count(image_count))
        except Exception:  # noqa: BLE001 - fall back to the honest lower bound
            logger.exception("Could not compute the augmented image count")
            return image_count

    def _update_augmentation_controls(self) -> None:
        """Reflect the pipeline, the image mode and the format in the card.

        Touches only the options column: the preview panel's augmentation row
        is written by :meth:`_apply_preview`, which is the only place that
        knows how many images survived the filters.
        """
        if not self._ready:
            # Reached from _sync_dependent_controls, which a radio toggled
            # during construction can trigger before this card exists.
            return
        pipeline = self._pipeline
        configured = bool(pipeline.active_ops)
        copying = bool(self._config.copy_images)

        self._augment_check.setEnabled(configured and copying)
        if not configured:
            tooltip = (
                "No augmentation operations are configured yet. Open "
                "'Edit augmentation…' and enable at least one operation."
            )
        elif not copying:
            tooltip = (
                "'Annotations only (no image files)' writes no images, so there is "
                "nothing to augment. Choose 'Images + annotations' above first."
            )
        else:
            original = (
                "alongside the original" if pipeline.keep_original else "instead of the original"
            )
            tooltip = (
                f"Writes {pipeline.variants_per_image} augmented variant(s) of every "
                f"image {original}, with every bounding box transformed to match."
            )
        self._augment_check.setToolTip(tooltip)

        # ``describe()`` reports "No augmentation" whenever the pipeline would
        # not run, which on its own hides both the reason and the work already
        # done - so the reason is spelled out next to it.
        summary = pipeline.describe()
        if not configured:
            summary += " — add operations in the editor to enable this."
        elif not pipeline.enabled:
            summary += (
                f" — {len(pipeline.active_ops)} operation(s) are ready, but the "
                f"pipeline itself is switched off."
            )
        elif not copying:
            summary += " — not applied while 'Annotations only' is selected."
        elif not self._config.augment_on_export:
            summary += " — not applied while 'Generate augmented copies' is off."
        self._augment_summary.setText(summary)
        self._augment_summary.setToolTip(summary)

        self._augment_notice.set_message(self._augmentation_notice_text())

    def _augmentation_notice_text(self) -> str:
        """What the conversation format needs saying about moved boxes.

        A geometric operation rewrites the coordinates, and the conversation
        format bakes those coordinates into the assistant turn - so the
        payloads genuinely differ from variant to variant. That is the correct
        behaviour (boxes must follow pixels), but finding it out by diffing an
        exported JSONL is a bad way to learn it.
        """
        if self._config.format is not ExportFormat.VLM_CONVERSATION:
            return ""
        try:
            if not self._pipeline.has_geometric_ops:
                return ""
        except Exception:  # noqa: BLE001 - a broken pipeline must not break the dialog
            logger.exception("Could not inspect the augmentation pipeline")
            return ""
        tail = (
            "bounding box is transformed to match its augmented image, so each "
            "variant's assistant turn carries different coordinates from the original "
            "sample. That is intended - the boxes follow the pixels - but the "
            "conversation payloads will not be identical across variants."
        )
        if self._augmentation_in_effect():
            return (
                f"Geometric operations (flip, rotate, scale, translate, crop) will "
                f"run: every {tail}"
            )
        return (
            f"Geometric operations (flip, rotate, scale, translate, crop) are enabled "
            f"in the pipeline. Once augmented copies are switched on, every {tail}"
        )

    def _update_augmentation_row(self, source_images: int, written_images: int) -> None:
        """Spell out the multiplication in the preview panel."""
        if written_images == source_images:
            self._row_augmentation.set_value("—")
            self._row_augmentation.setToolTip("")
            self._row_augmentation.setVisible(False)
            return
        pipeline = self._pipeline
        text = (
            f"{_thousands(source_images)} → {_thousands(written_images)} image(s) · "
            f"{pipeline.variants_per_image} variant(s) per image"
            f"{' + the original' if pipeline.keep_original else ' (original not kept)'}"
        )
        self._row_augmentation.set_value(text)
        self._row_augmentation.setToolTip(f"{text}\n{pipeline.describe()}")
        self._row_augmentation.setVisible(True)

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------

    def _refresh_preview(self) -> None:
        """Re-plan the export and repaint the preview panel.

        :meth:`ExportService.preview` writes nothing and only stats a bounded
        sample, which is why it is safe to call on the GUI thread; the debounce
        keeps it off the typing path.
        """
        if self._torn_down:
            return
        try:
            preview = self._export_service.preview(
                self._project, self._config, self._validation_report
            )
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Export preview failed")
            self._preview = None
            self._set_status(f"Could not preview the export: {exc}", Severity.ERROR)
            self._update_export_button()
            return

        self._preview = preview
        self._local_notices = self._existing_export_notices(preview)
        self._apply_preview(preview)
        self._update_folder_notice()
        self._update_conversation_example()
        self._update_export_button()

    def _apply_preview(self, preview: ExportPreview) -> None:
        # Augmentation multiplies what lands on disk. The panel therefore has
        # to talk about the *written* totals, not the dataset's own counts:
        # the image figure is the one number a user checks before pressing
        # Export, and being wrong by a factor of three is not a rounding error.
        source_images = preview.image_count
        written_images = self._written_image_count(source_images)
        augmenting = written_images != source_images
        growth = (written_images / source_images) if source_images else 1.0

        if augmenting:
            self._stat_images.set_value(
                f"{_thousands(source_images)} → {_thousands(written_images)}"
            )
            self._stat_images.setToolTip(
                f"{_thousands(source_images)} source image(s) become "
                f"{_thousands(written_images)} written image(s) once the augmentation "
                f"pipeline has run."
            )
            if preview.annotation_count:
                self._stat_annotations.set_value(
                    f"{_thousands(preview.annotation_count)} → "
                    f"≈{_thousands(round(preview.annotation_count * growth))}"
                )
                self._stat_annotations.setToolTip(
                    "Approximate: a geometric operation drops any box it pushes out "
                    "of frame or shrinks below the visibility threshold, so a variant "
                    "can carry fewer boxes than the image it came from."
                )
            else:
                # "0 → ≈0" is noise; there is nothing to multiply.
                self._stat_annotations.set_value("0")
                self._stat_annotations.setToolTip("")
        else:
            self._stat_images.set_value(_thousands(source_images))
            self._stat_images.setToolTip("")
            self._stat_annotations.set_value(_thousands(preview.annotation_count))
            self._stat_annotations.setToolTip("")
        self._update_augmentation_row(source_images, written_images)
        self._stat_errors.set_value(_thousands(preview.validation_errors))
        self._stat_errors.set_tone("error" if preview.validation_errors else "success")
        self._stat_warnings.set_value(_thousands(preview.validation_warnings))
        self._stat_warnings.set_tone("warning" if preview.validation_warnings else "success")

        destination = str(preview.destination) if str(preview.destination) not in ("", ".") else "—"
        self._row_destination.set_value(destination)
        self._row_format.set_value(preview.format.label)
        if augmenting:
            grown_bytes = int(round(preview.estimated_bytes * growth))
            self._row_size.set_value(
                f"{human_size(preview.estimated_bytes)} → "
                f"≈{human_size(grown_bytes)} (augmented)"
            )
            self._row_size.setToolTip(
                "The estimate is scaled by the number of copies per image; the "
                "variants are re-encoded, so the real total will differ somewhat."
            )
        else:
            self._row_size.set_value(human_size(preview.estimated_bytes))
            self._row_size.setToolTip("")
        self._row_skipped.set_value(
            f"{_thousands(preview.skipped_images)} image(s) excluded by filters"
            if preview.skipped_images
            else "nothing excluded"
        )

        conflicts = [*preview.conflicts, *self._local_notices]
        self._conflicts.set_messages(
            conflicts,
            title=f"Conflicts ({len(conflicts)})" if conflicts else "Conflicts",
        )

        if self._validation_report is None:
            note = (
                "Counts come from the last validation run recorded on the images; "
                "validation has not been run in this session."
            )
            role = "muted"
        elif preview.validation_errors:
            note = (
                f"{_thousands(preview.validation_errors)} validation error(s) must be "
                f"fixed, or unblock the export in Records below."
            )
            role = "error"
        else:
            note = "Validation reported no errors."
            role = "success"
        self._validation_note.setText(note)
        set_property(self._validation_note, "role", role)
        self._validation_note.setVisible(True)

        if augmenting:
            self._subtitle.setText(
                f"{_thousands(source_images)} image(s) become "
                f"{_thousands(written_images)} with augmentation, written as "
                f"{preview.format.label}."
            )
        else:
            self._subtitle.setText(
                f"{_thousands(preview.image_count)} image(s) and "
                f"{_thousands(preview.annotation_count)} annotation(s) will be written as "
                f"{preview.format.label}."
            )

    def _image_prefix(self) -> str:
        """The subfolder the chosen format actually copies images into.

        Mirrors :meth:`ExportService._build_plan`: the conversation format
        prefers its own prefix so the path written into each sample matches the
        folder on disk.
        """
        if self._config.format is ExportFormat.VLM_CONVERSATION:
            return self._config.conversation_image_prefix or self._config.images_subfolder
        return self._config.images_subfolder

    def _existing_export_notices(self, preview: ExportPreview) -> list[str]:
        """Warn when the destination already holds an export.

        Re-exporting into the same folder is deliberately idempotent - the
        service overwrites rather than accumulating ``name_1`` copies - which
        means a previous export is silently replaced. The user should be told
        exactly that before pressing Export, not after.
        """
        folder = preview.destination
        if not str(folder).strip() or str(folder) == ".":
            return []
        notices: list[str] = []
        try:
            for name in (MANIFEST_FILE_NAME, DATASET_JSON_NAME, DATASET_JSONL_NAME):
                if (folder / name).is_file():
                    notices.append(
                        f"{folder / name} already exists and will be replaced."
                    )
            if self._config.copy_images:
                prefix = _subfolder_prefix(self._image_prefix())
                images_dir = folder / prefix if prefix else folder
                if prefix and images_dir.is_dir() and any(images_dir.iterdir()):
                    notices.append(
                        f"{images_dir} already contains files; images with the same "
                        f"name will be overwritten."
                    )
        except OSError:
            logger.debug("Could not inspect the destination folder", exc_info=True)
        return notices

    # -- destination analysis -------------------------------------------

    def _collect_source_dirs(self) -> list[Path]:
        """Folders the dataset was read from, for the overlap check.

        Bounded on purpose: every entry costs a filesystem ``resolve()`` in
        :func:`normalise_key`, and the export service refuses to overwrite a
        source file whether or not the dialog managed to warn about it first.
        """
        seen: dict[str, Path] = {}
        try:
            for folder in self._project.source_folders:
                seen.setdefault(str(folder.path).casefold(), Path(folder.path))
            for position, record in enumerate(self._project.dataset.images):
                if (
                    len(seen) >= _MAX_SCANNED_IMAGE_DIRS
                    or position >= _MAX_SCANNED_IMAGE_RECORDS
                ):
                    break
                parent = Path(record.file_path).parent
                seen.setdefault(str(parent).casefold(), parent)
        except Exception:  # noqa: BLE001 - a broken path must not stop the dialog
            logger.exception("Could not enumerate the dataset source folders")
        return list(seen.values())

    def _destination_problem(self) -> tuple[str, str]:
        """Return ``(severity, message)`` for the chosen output folder.

        ``severity`` is ``""`` (fine), ``"warning"`` (inside a source folder) or
        ``"error"`` (it *is* a source folder, which is refused outright).
        """
        folder = self._config.output_folder
        if folder is None or not str(folder).strip():
            return "", ""
        try:
            for source in self._source_dirs:
                if same_path(folder, source):
                    return (
                        "error",
                        f"This folder is a source folder of the dataset ({source}). "
                        f"Exporting into it would write next to - and could overwrite - "
                        f"the originals. Choose a different folder.",
                    )
            for source in self._source_dirs:
                if is_within(folder, source):
                    return (
                        "warning",
                        f"This folder sits inside the source folder {source}. "
                        f"A re-scan of that folder would import the exported copies.",
                    )
        except Exception:  # noqa: BLE001 - path comparison must not break the dialog
            logger.exception("Could not compare the output folder with the source folders")
        return "", ""

    def _update_folder_notice(self) -> None:
        severity, message = self._destination_problem()
        self._folder_notice.setText(message)
        self._folder_notice.setVisible(bool(message))
        if message:
            set_property(self._folder_notice, "role", severity)
        set_property(
            self._folder_edit, "state", "invalid" if severity == "error" else ""
        )

    # -- conversation example -------------------------------------------

    def _sample_record(self) -> ImageRecord | None:
        for record in self._project.dataset.images:
            if self._config.skip_unannotated and not record.is_annotated:
                continue
            return record
        return None

    def _update_conversation_example(self) -> None:
        """Render one real output line so the template can be judged, not guessed."""
        if self._config.format is not ExportFormat.VLM_CONVERSATION:
            # Leave the last rendering in place: blanking the editor would make
            # its validity strip report "Document is empty" for no reason.
            self._example_caption.setText("Rendered example of one output line")
            return
        try:
            record = self._sample_record()
            if record is None:
                name, width, height = "example.jpg", 640, 480
                records: list[dict[str, Any]] = [
                    {"bbox": [12, 40, 220, 310], "label": "example"}
                ]
                truncated = False
                note = " (no image in the dataset yet - showing placeholder values)"
            else:
                name = sanitize_filename(record.file_name, fallback="image_1")
                width, height = record.width, record.height
                all_records = record.to_annotation_records(
                    include_metadata=self._config.include_provenance,
                    bbox_as_int=self._config.integer_bbox,
                )
                truncated = len(all_records) > _EXAMPLE_MAX_OBJECTS
                records = all_records[:_EXAMPLE_MAX_OBJECTS]
                note = f" (from {name})"

            prefix = _subfolder_prefix(self._image_prefix())
            reference = f"{prefix}/{name}" if prefix else name

            variables: dict[str, Any] = {
                "filename": name,
                "image_width": width,
                "image_height": height,
                "schema": self._service.schema.describe_for_prompt(),
            }
            turns: list[dict[str, str]] = []
            system_prompt = (self._config.conversation_system_prompt or "").strip()
            if system_prompt:
                turns.append({"from": "system", "value": _substitute(system_prompt, variables)})
            turns.append(
                {
                    "from": self._config.conversation_human_role,
                    "value": _substitute(self._config.conversation_instruction, variables),
                }
            )
            turns.append(
                {
                    "from": self._config.conversation_assistant_role,
                    "value": _compact_json({"objects": records}),
                }
            )
            rendered = json.dumps(
                {"image": reference, "conversations": turns}, ensure_ascii=False, indent=2
            )
        except Exception as exc:  # noqa: BLE001 - preview must never break the dialog
            logger.exception("Could not render the conversation example")
            self._example_caption.setText(f"Could not render an example: {exc}")
            self._example_view.set_value({"error": str(exc)})
            return

        if truncated:
            note += f" - showing the first {_EXAMPLE_MAX_OBJECTS} object(s)"
        self._example_caption.setText(f"Rendered example of one output line{note}")
        self._example_view.set_text(rendered)

    # ------------------------------------------------------------------
    # Export gating
    # ------------------------------------------------------------------

    def _collect_blocking_reasons(self) -> list[str]:
        reasons: list[str] = []
        folder = self._config.output_folder
        if folder is None or not str(folder).strip():
            reasons.append("Choose an output folder.")
        else:
            severity, message = self._destination_problem()
            if severity == "error":
                reasons.append(message)
        if self._running:
            reasons.append("An export is already running.")
        elif self._export_service.is_running:
            reasons.append("Another export is already running in this session.")
        preview = self._preview
        if preview is not None and self._config.block_on_errors and preview.validation_errors:
            reasons.append(
                f"{_thousands(preview.validation_errors)} validation error(s) remain and "
                f"'Block the export while validation errors exist' is on."
            )
        if preview is not None and preview.image_count == 0:
            reasons.append(
                "No image would be exported - the dataset is empty or every image is "
                "excluded by the filters."
            )
        return reasons

    def _update_export_button(self) -> None:
        self._blocking_reasons = self._collect_blocking_reasons()
        can_export = not self._blocking_reasons
        self._export_button.setEnabled(can_export)
        self._export_button.setToolTip(
            "Write the dataset to the output folder."
            if can_export
            else "\n".join(f"• {reason}" for reason in self._blocking_reasons)
        )
        if self._pages.currentIndex() == self._PAGE_OPTIONS:
            if self._blocking_reasons:
                self._set_status(self._blocking_reasons[0], Severity.WARNING)
            else:
                self._set_status("")

    def _set_status(self, message: str, severity: Severity = Severity.INFO) -> None:
        self._status_label.setText(message)
        role = {
            Severity.ERROR: "error",
            Severity.WARNING: "warning",
            Severity.INFO: "muted",
        }.get(severity, "muted")
        set_property(self._status_label, "role", role)

    # ------------------------------------------------------------------
    # Validation handshake
    # ------------------------------------------------------------------

    def set_validation_report(self, report: Any) -> None:
        """Accept a report produced by the validation service.

        Called by the main window after it handled :attr:`validationRequested`;
        the dialog cannot run validation itself without blocking the GUI.
        """
        self._validation_report = report
        self._validation_prompt_answered = True
        self._refresh_preview()
        preview = self._preview
        if preview is not None:
            self._set_status(
                f"Validation: {_thousands(preview.validation_errors)} error(s), "
                f"{_thousands(preview.validation_warnings)} warning(s).",
                Severity.ERROR if preview.validation_errors else Severity.INFO,
            )

    def _wants_validation_prompt(self) -> bool:
        if self._validation_prompt_answered or self._validation_report is not None:
            return False
        try:
            return bool(Settings.instance().validate_before_export)
        except Exception:  # noqa: BLE001 - a broken settings store must not block export
            logger.exception("Could not read validate_before_export")
            return False

    def _prompt_for_validation(self) -> bool:
        """Ask about the missing validation run. True when the export may go on."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Validation has not been run")
        box.setText("This dataset has not been validated in this session.")
        box.setInformativeText(
            "The preview's error and warning counts come from the last recorded run, "
            "so they may be out of date. Export anyway, or run validation first?"
        )
        run_button = None
        # Only offer to run validation when something is actually listening for
        # the request - a button that emits into the void is worse than no button.
        if self._has_validation_listener():
            run_button = box.addButton("Run validation now", QMessageBox.ButtonRole.ActionRole)
        export_button = box.addButton("Export anyway", QMessageBox.ButtonRole.AcceptRole)
        cancel_button = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(run_button or export_button)
        box.exec()

        clicked = box.clickedButton()
        if clicked is cancel_button:
            return False
        if run_button is not None and clicked is run_button:
            self._validation_prompt_answered = True
            self._set_status("Running validation…", Severity.INFO)
            self.validationRequested.emit()
            return False
        self._validation_prompt_answered = True
        return clicked is export_button

    def _has_validation_listener(self) -> bool:
        try:
            return int(self.receivers(self.validationRequested)) > 0
        except (TypeError, RuntimeError):  # pragma: no cover - defensive
            return False

    # ------------------------------------------------------------------
    # Running the export
    # ------------------------------------------------------------------

    def _on_export_clicked(self) -> None:
        try:
            if self._blocking_reasons:
                self._set_status(self._blocking_reasons[0], Severity.WARNING)
                return
            if self._wants_validation_prompt() and not self._prompt_for_validation():
                return
            if not self._confirm_conflicts():
                return
            self._start_export()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not start the export")
            self._set_status(f"Could not start the export: {exc}", Severity.ERROR)

    def _confirm_conflicts(self) -> bool:
        """Make the user acknowledge renames and folder overlaps before writing."""
        preview = self._preview
        conflicts = [*(preview.conflicts if preview is not None else []), *self._local_notices]
        if not conflicts:
            return True
        shown = conflicts[:8]
        remainder = len(conflicts) - len(shown)
        detail = "\n".join(f"• {text}" for text in shown)
        if remainder > 0:
            detail += f"\n• … and {remainder} more"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Export with conflicts?")
        box.setText(f"{len(conflicts)} conflict(s) were found in the export plan.")
        box.setInformativeText(
            "Files may be renamed to avoid collisions, and previously exported files "
            "with the same names will be overwritten."
        )
        box.setDetailedText(detail)
        proceed = box.addButton("Export anyway", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is proceed

    def _start_export(self) -> None:
        folder = self._config.output_folder
        if folder is not None:
            try:
                Settings.instance().last_export_dir = folder
            except Exception:  # noqa: BLE001 - remembering a folder is not critical
                logger.exception("Could not remember the last export folder")

        self._progress_bar.setRange(0, 0)
        self._progress_bar.setValue(0)
        self._progress_headline.setText("Preparing…")
        self._progress_file.setText(str(folder) if folder is not None else "")
        self._progress_elapsed.setText("")
        self._cancel_run_button.setEnabled(True)
        self._cancel_run_button.setText("Cancel export")

        self._starting = True
        try:
            started = self._export_service.run_async(
                self._project, self._config, validation_report=self._validation_report
            )
        finally:
            self._starting = False
        if not started:
            # ``failed`` was emitted by the service; _on_failed reported it.
            return

        self._running = True
        self._succeeded = False
        self._last_result = None
        self._run_started_at = time.perf_counter()
        self._elapsed_timer.start()
        self._show_page(self._PAGE_RUNNING)
        self._set_status("Exporting…", Severity.INFO)

    def _on_progress(self, done: int, total: int, message: str) -> None:
        if not self._running:
            return
        try:
            if total > 0:
                self._progress_bar.setRange(0, total)
                self._progress_bar.setValue(min(done, total))
                self._progress_headline.setText(
                    f"Exporting image {min(done + 1, total):,} of {total:,}"
                )
            else:
                self._progress_bar.setRange(0, 0)
                self._progress_headline.setText("Exporting…")
            self._progress_file.setText(message)
        except Exception:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not render export progress")

    def _update_elapsed(self) -> None:
        if not self._running:
            return
        self._progress_elapsed.setText(
            f"Elapsed {_format_duration(time.perf_counter() - self._run_started_at)}"
        )

    def _on_cancel_run(self) -> None:
        try:
            self._export_service.cancel()
            self._cancel_run_button.setEnabled(False)
            self._cancel_run_button.setText("Cancelling…")
            self._progress_headline.setText("Finishing the file in flight…")
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not cancel the export")
            self._set_status(f"Could not cancel the export: {exc}", Severity.ERROR)

    def _on_finished(self, result: object) -> None:
        if not self._running:
            # The service is shared; a run this dialog did not start is not ours
            # to report.
            return
        if not isinstance(result, ExportResult):  # pragma: no cover - defensive
            logger.warning("Export finished with an unexpected payload: %r", result)
            return
        self._running = False
        self._elapsed_timer.stop()
        self._last_result = result
        self._succeeded = result.ok
        try:
            self._apply_result(result)
            self._show_page(self._PAGE_RESULT)
            self._set_status(
                result.summary_line(),
                Severity.INFO if result.ok else Severity.WARNING,
            )
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not render the export result")
            self._set_status(f"Export finished, but could not be summarised: {exc}", Severity.ERROR)
        self.exportFinished.emit(result)

    def _on_failed(self, message: str) -> None:
        if not (self._running or self._starting):
            # The service is shared; a run this dialog did not start must not
            # throw the user back to the options page with someone else's error.
            return
        self._running = False
        self._elapsed_timer.stop()
        self._show_page(self._PAGE_OPTIONS)
        self._set_status(str(message), Severity.ERROR)
        logger.error("Export failed: %s", message)

    def _apply_result(self, result: ExportResult) -> None:
        self._result_headline.setText(
            "Export complete" if result.ok else "Export finished with problems"
        )
        set_property(self._result_headline, "role", "success" if result.ok else "warning")
        self._stat_files.set_value(_thousands(result.written_files))
        self._stat_copied.set_value(_thousands(result.copied_images))
        self._stat_duration.set_value(_format_duration(result.duration_seconds))
        self._result_output.set_value(str(result.output_path))
        self._result_manifest.set_value(
            str(result.manifest_path) if result.manifest_path is not None else "not written"
        )
        self._result_errors.set_messages(
            result.errors, title=f"Errors ({len(result.errors)})" if result.errors else "Errors"
        )
        self._result_warnings.set_messages(
            result.warnings,
            title=f"Warnings ({len(result.warnings)})" if result.warnings else "Warnings",
        )

    def _on_open_output_folder(self) -> None:
        result = self._last_result
        target = result.output_path if result is not None else self._config.output_folder
        if target is None or not str(target).strip():
            self._set_status("There is no output folder to open.", Severity.WARNING)
            return
        try:
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(target))))
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            logger.exception("Could not open the output folder")
            self._set_status(f"Could not open {target}: {exc}", Severity.ERROR)
            return
        if not opened:
            self._set_status(f"The system declined to open {target}.", Severity.WARNING)

    def _on_back_to_options(self) -> None:
        self._show_page(self._PAGE_OPTIONS)
        self._refresh_preview()

    # ------------------------------------------------------------------
    # Page / button state
    # ------------------------------------------------------------------

    def _show_page(self, index: int) -> None:
        self._pages.setCurrentIndex(index)
        running = index == self._PAGE_RUNNING
        result = index == self._PAGE_RESULT
        options = index == self._PAGE_OPTIONS

        self._export_button.setVisible(options)
        self._cancel_run_button.setVisible(running)
        self._open_folder_button.setVisible(result)
        self._back_button.setVisible(result)
        self._close_button.setVisible(not running)
        self._close_button.setText("Close" if result else "Cancel")
        if options:
            self._update_export_button()

    def _on_close_clicked(self) -> None:
        if self._succeeded:
            self.accept()
        else:
            self.reject()

    # ------------------------------------------------------------------
    # Theming and teardown
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Re-render everything that reads a colour directly from the tokens."""
        self._tokens = tokens
        self._header_icon.setPixmap(
            icon("export", size=22, color=tokens.accent).pixmap(22, 22)
        )
        self._cancel_run_button.setIcon(icon("cancel", size=16, color=tokens.danger))
        self._export_button.setIcon(icon("export", size=16, color=tokens.accent_text))
        self._augment_edit_button.setIcon(icon("sliders", size=16))
        for widget in (
            self._conflicts,
            self._result_errors,
            self._result_warnings,
            self._augment_notice,
        ):
            widget.set_tokens(tokens)
        self._example_view.set_tokens(tokens)

    def set_mono_font(self, font: QFont) -> None:
        """Adopt the application's monospace family in the rendered example."""
        self._example_view.set_tokens(self._tokens, font)

    def reject(self) -> None:  # noqa: D102 - Qt API
        if self._running and not self._confirm_close_while_running():
            return
        super().reject()

    def accept(self) -> None:  # noqa: D102 - Qt API
        if self._running and not self._confirm_close_while_running():
            return
        super().accept()

    def _confirm_close_while_running(self) -> bool:
        answer = QMessageBox.question(
            self,
            "Cancel the export?",
            "An export is still running.\n\n"
            "Closing this dialog asks it to stop after the file it is writing now. "
            "Everything already written stays on disk.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return False
        try:
            self._export_service.cancel()
        except Exception:  # noqa: BLE001 - closing must not fail
            logger.exception("Could not cancel the export while closing")
        return True

    def done(self, result: int) -> None:  # noqa: D102 - Qt API
        self._teardown()
        super().done(result)

    def _teardown(self) -> None:
        """Detach from the shared service so it cannot signal a dead dialog."""
        if self._torn_down:
            return
        self._torn_down = True
        for signal, slot in (
            (self._export_service.progress, self._on_progress),
            (self._export_service.finished, self._on_finished),
            (self._export_service.failed, self._on_failed),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):  # pragma: no cover - already gone
                pass
        for timer in (self._preview_timer, self._elapsed_timer):
            try:
                timer.stop()
            except RuntimeError:  # pragma: no cover - Qt teardown
                pass

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def export_succeeded(self) -> bool:
        """True once a run finished without cancellation or per-file errors."""
        return self._succeeded

    @property
    def last_result(self) -> ExportResult | None:
        return self._last_result

    @property
    def last_preview(self) -> ExportPreview | None:
        return self._preview


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------


def run_export(
    service: DatasetService,
    export_service: ExportService,
    tokens: DesignTokens,
    parent: QWidget | None = None,
    validation_report: Any = None,
    *,
    on_validation_requested: Callable[[ExportDialog], None] | None = None,
) -> bool:
    """Show the export dialog modally; True when an export completed cleanly.

    ``on_validation_requested`` lets a caller that owns a validation service
    answer :attr:`ExportDialog.validationRequested` (it receives the dialog and
    is expected to call :meth:`ExportDialog.set_validation_report`). When it is
    omitted the dialog simply does not offer to run validation, rather than
    showing a button that would do nothing.
    """
    dialog = ExportDialog(
        service,
        export_service,
        tokens,
        parent,
        validation_report=validation_report,
    )
    if on_validation_requested is not None:
        dialog.validationRequested.connect(lambda: on_validation_requested(dialog))
    try:
        dialog.exec()
        return dialog.export_succeeded
    finally:
        dialog.deleteLater()
