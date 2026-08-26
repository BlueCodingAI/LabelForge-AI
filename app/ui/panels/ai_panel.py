"""AI assistant panel: the only place model output enters the application.

Spec sections 30, 31, 38, 39, 69.

Three rules shape this panel, and everything else follows from them:

1. **The user must always know whether the model saw the image.** A model
   without vision can still say something plausible about an annotation, and
   that answer is worth far less. The mode banner states which of the two modes
   a request will use, in words nobody can skim past, and every result carries
   the mode it actually ran in.
2. **Nothing is applied automatically.** A finished request opens the review
   dialog (single runs) or joins a review queue (batch runs). This panel never
   writes to an annotation itself.
3. **The GUI thread never waits.** Every request goes through
   :class:`~app.services.model_service.ModelService`, which answers with
   signals; the panel only renders state.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    DEFAULT_BATCH_CONCURRENCY,
    MAX_BATCH_CONCURRENCY,
    AnalysisMode,
    BrowserFilter,
    CapabilityState,
    FieldType,
    PromptKind,
    Severity,
)
from app.integrations.llama_cpp.response_parser import ParsedSuggestion
from app.models.annotation import Annotation
from app.models.dataset import ImageRecord
from app.models.model_config import (
    AIHistoryEntry,
    ModelCapabilities,
    ModelServerConfig,
    PromptTemplate,
)
from app.services.dataset_service import DatasetService
from app.services.model_service import (
    AnalysisResult,
    BatchOptions,
    ModelService,
    ParseMode,
    filter_batch_records,
)
from app.ui.dialogs.diff_dialog import (
    ModeBanner,
    SuggestionDiffDialog,
    summarise_suggestion,
)
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Badge,
    Card,
    CollapsibleSection,
    ElidedLabel,
    FlowLayout,
    IconButton,
    PanelHeader,
    SectionHeader,
    Separator,
    set_property,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["AIPanel"]

#: How many history rows the table renders. The project keeps up to
#: MAX_AI_HISTORY_ENTRIES; painting all of them buys nothing.
_HISTORY_ROWS = 200

_CAPABILITY_TONE: dict[CapabilityState, str] = {
    CapabilityState.YES: "success",
    CapabilityState.NO: "danger",
    CapabilityState.UNKNOWN: "neutral",
}

_SCOPE_SELECTED = "selected"
_SCOPE_FILTERED = "filtered"
_SCOPE_ALL = "all"


class AIPanel(QWidget):
    """Model selection, one-shot actions, batch runs and the AI history log.

    Signals:
        suggestionReady: every finished :class:`AnalysisResult`, successful or
            not, so the main window can update the status bar and the canvas.
            It is a *notification*, not a hand-off: this panel has already
            staged the result for review, so a listener that opens its own diff
            dialog produces two review windows for one request.
        configureModelsRequested: the user asked for the model manager dialog.
        editPromptsRequested: the user asked for the prompt manager dialog.
    """

    suggestionReady = pyqtSignal(object)      # AnalysisResult
    configureModelsRequested = pyqtSignal()
    editPromptsRequested = pyqtSignal()

    def __init__(
        self,
        service: DatasetService,
        model_service: ModelService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SidePanel")
        self._service = service
        self._model_service = model_service
        self._tokens = tokens

        self._capabilities: ModelCapabilities | None = None
        self._active_request: str | None = None
        self._busy_started_at = 0.0
        self._batch_running = False
        self._reviewing = False
        self._suppress_model_combo = False

        #: The review dialog currently on screen. It runs its own event loop,
        #: so a theme change can land while it is open and must reach it.
        self._review_dialog: SuggestionDiffDialog | None = None

        #: Results waiting for a human. Batch runs never open a dialog on their
        #: own -- the user steps through them when they are ready.
        self._queue: list[AnalysisResult] = []
        #: Results drained without a dialog because nothing would change.
        self._skipped_reviews = 0
        self._history_by_request: dict[str, AIHistoryEntry] = {}

        #: Fed by the main window so "Selected images" / "Filtered" scopes mean
        #: what the dataset browser is showing.
        self._selected_image_ids: list[str] = []
        self._browser_filter = BrowserFilter.ALL
        self._search_query = ""

        self._vision_buttons: dict[str, QPushButton] = {}
        self._text_buttons: dict[str, QPushButton] = {}

        #: Set when history changed while the section was collapsed.
        self._history_dirty = False

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(100)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        self._build_ui()
        self._connect_signals()
        self._on_project_changed(self._service.project)

    # ==================================================================
    # Construction
    # ==================================================================

    def _build_ui(self) -> None:
        self.setMinimumWidth(280)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._header = PanelHeader("AI Assistant", self, icon_name="ai")
        self._header.add_tool(
            "settings",
            "Configure model servers…",
            self.configureModelsRequested.emit,
        )
        outer.addWidget(self._header)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Never AlwaysOff: a dock dragged narrower than the content must scroll
        # rather than silently clip a control the user is looking for.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        content = QWidget(scroll)
        self._body = QVBoxLayout(content)
        self._body.setContentsMargins(12, 12, 12, 12)
        self._body.setSpacing(12)

        self._body.addWidget(self._build_connection_card(content))

        self._banner = ModeBanner(self._tokens, content)
        self._banner.set_mode(None, connected=False)
        self._body.addWidget(self._banner)

        self._body.addWidget(self._build_actions_card(content))
        self._body.addWidget(self._build_busy_card(content))
        self._body.addWidget(self._build_result_card(content))
        self._body.addWidget(self._build_batch_section(content))
        self._body.addWidget(self._build_history_section(content))
        self._body.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    # -- connection ---------------------------------------------------------

    def _build_connection_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(12, 10, 12, 12), spacing=8)
        card.add(SectionHeader("Model", card))

        row = QHBoxLayout()
        row.setSpacing(6)
        self._model_combo = QComboBox(card)
        self._model_combo.setToolTip("Which configured server requests are sent to.")
        self._model_combo.currentIndexChanged.connect(self._on_model_selected)
        row.addWidget(self._model_combo, 1)

        self._probe_button = IconButton(
            "refresh", "Re-probe this server's capabilities", card, size=16
        )
        self._probe_button.clicked.connect(self._on_probe_clicked)
        row.addWidget(self._probe_button)

        self._settings_button = IconButton(
            "settings", "Configure model servers…", card, size=16
        )
        self._settings_button.clicked.connect(self.configureModelsRequested.emit)
        row.addWidget(self._settings_button)
        card.add_layout(row)

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self._indicator = QLabel("●", card)
        self._indicator.setObjectName("ModelIndicator")
        self._indicator.setProperty("state", "disconnected")
        status_row.addWidget(self._indicator)

        self._model_name = ElidedLabel("No model server configured", card)
        self._model_name.setProperty("role", "caption")
        status_row.addWidget(self._model_name, 1)
        card.add_layout(status_row)

        capability_row = QHBoxLayout()
        capability_row.setSpacing(6)
        self._text_badge = Badge("Text ?", "neutral", card)
        self._vision_badge = Badge("Vision ?", "neutral", card)
        capability_row.addWidget(self._text_badge)
        capability_row.addWidget(self._vision_badge)
        capability_row.addStretch(1)
        card.add_layout(capability_row)
        return card

    # -- actions ------------------------------------------------------------

    def _build_actions_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(12, 10, 12, 12), spacing=8)
        card.add(SectionHeader("Prompt", card))

        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(6)
        self._template_combo = QComboBox(card)
        self._template_combo.setToolTip(
            "Template used by the three Analyze actions and by batch runs.\n"
            "The helper actions below always use their own built-in prompt."
        )
        prompt_row.addWidget(self._template_combo, 1)

        edit_prompts = QPushButton("Edit prompts…", card)
        edit_prompts.setProperty("variant", "ghost")
        edit_prompts.setToolTip("Open the prompt manager to edit these templates.")
        edit_prompts.clicked.connect(self.editPromptsRequested.emit)
        prompt_row.addWidget(edit_prompts)
        card.add_layout(prompt_row)

        self._instruction = QLineEdit(card)
        self._instruction.setObjectName("SearchField")
        self._instruction.setPlaceholderText("Extra instruction for this request…")
        self._instruction.setToolTip(
            "Appended to the prompt as {{custom_instruction}}.\n"
            "Example: “focus on the object in the lower left”."
        )
        self._instruction.setClearButtonEnabled(True)
        card.add(self._instruction)

        card.add(Separator(card))
        card.add(SectionHeader("Vision Actions", card))
        vision_flow, vision_host = self._flow_host(card)
        for key, label, tip, slot in [
            (
                "analyze_image", "Analyze Current Image",
                "Send the whole image and ask for one object per visible item.",
                self._run_analyze_image,
            ),
            (
                "analyze_object", "Analyze Selected Object",
                "Send a crop around the selected box and describe only that object.",
                self._run_analyze_object,
            ),
            (
                "analyze_annotation", "Analyze Current Annotation",
                "Send the image plus the selected annotation and ask for corrections.",
                self._run_analyze_annotation,
            ),
        ]:
            self._add_action(
                vision_flow, self._vision_buttons, key, label, tip, slot, vision_host
            )
        card.add(vision_host)

        card.add(SectionHeader("Text Actions", card))
        text_flow, text_host = self._flow_host(card)
        specs: list[tuple[str, str, str, Callable[[], None]]] = [
            (
                "improve", "Improve Analysis",
                "Tighten the free-text reasoning without inventing new claims.",
                self._run_improve,
            ),
            (
                "normalize", "Normalize JSON",
                "Re-shape the annotation onto the schema without changing meaning.",
                self._run_normalize,
            ),
            (
                "consistency", "Check Consistency",
                "Report contradictions between fields and reasoning. Read-only.",
                self._run_consistency,
            ),
            (
                "metadata", "Suggest Metadata",
                "Fill empty fields (uses the image when the server can see it).",
                self._run_metadata,
            ),
            (
                "rewrite", "Rewrite Description",
                "Rewrite one prose field in a neutral, factual register.",
                self._run_rewrite,
            ),
            (
                "validate", "Validate Reasoning",
                "Flag claims the fields or pixels do not support. Read-only.",
                self._run_validate,
            ),
            (
                "summarize", "Summarize Annotation",
                "Condense the annotation into a short caption-style summary.",
                self._run_summarize,
            ),
            (
                "missing", "Generate Missing Fields",
                "Complete required fields that are still empty.",
                self._run_missing,
            ),
        ]
        for key, label, tip, slot in specs:
            self._add_action(
                text_flow, self._text_buttons, key, label, tip, slot, text_host
            )
        card.add(text_host)

        self._batch_button = QPushButton("Batch Analyze…", card)
        self._batch_button.setProperty("variant", "primary")
        self._batch_button.setToolTip("Run one template across many images.")
        self._batch_button.clicked.connect(self._on_batch_requested)
        card.add(self._batch_button)
        return card

    @staticmethod
    def _flow_host(parent: QWidget) -> tuple[FlowLayout, QWidget]:
        """A widget whose buttons wrap instead of forcing the panel wider.

        A fixed grid would give the dock a minimum width of two long button
        labels; docks get dragged narrow, and clipped controls read as broken.
        """
        host = QWidget(parent)
        flow = FlowLayout(host, margin=0, spacing=6)  # installs itself on host
        return flow, host

    def _add_action(
        self,
        flow: FlowLayout,
        registry: dict[str, QPushButton],
        key: str,
        label: str,
        tooltip: str,
        slot: Callable[[], None],
        parent: QWidget,
    ) -> QPushButton:
        button = QPushButton(label, parent)
        button.setToolTip(tooltip)
        button.setProperty("baseTip", tooltip)
        button.setMinimumHeight(self._tokens.control_height)
        button.clicked.connect(slot)
        flow.addWidget(button)
        registry[key] = button
        return button

    # -- busy ---------------------------------------------------------------

    def _build_busy_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, elevated=True, margins=(12, 10, 12, 12), spacing=6)
        row = QHBoxLayout()
        row.setSpacing(8)
        title = QLabel("Analyzing…", card)
        title.setProperty("role", "subheading")
        row.addWidget(title)
        row.addStretch(1)

        self._elapsed_label = QLabel("0.0 s", card)
        self._elapsed_label.setProperty("role", "muted")
        row.addWidget(self._elapsed_label)

        self._cancel_button = QPushButton("Cancel", card)
        self._cancel_button.setProperty("variant", "danger")
        self._cancel_button.setToolTip("Stop everything currently in flight.")
        self._cancel_button.clicked.connect(self._on_cancel_clicked)
        row.addWidget(self._cancel_button)
        card.add_layout(row)

        self._busy_bar = QProgressBar(card)
        self._busy_bar.setRange(0, 0)  # indeterminate
        self._busy_bar.setTextVisible(False)
        self._busy_bar.setFixedHeight(6)
        card.add(self._busy_bar)

        self._busy_detail = ElidedLabel("", card)
        self._busy_detail.setProperty("role", "muted")
        card.add(self._busy_detail)

        self._busy_card = card
        card.setVisible(False)
        return card

    # -- result -------------------------------------------------------------

    def _build_result_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(12, 10, 12, 12), spacing=8)

        row = QHBoxLayout()
        row.setSpacing(6)
        header = QLabel("Last Result", card)
        header.setProperty("role", "sectionTitle")
        row.addWidget(header)
        row.addStretch(1)
        self._result_mode_badge = Badge("", "neutral", card)
        self._result_mode_badge.setVisible(False)
        row.addWidget(self._result_mode_badge)
        card.add_layout(row)

        self._result_summary = QLabel("", card)
        self._result_summary.setWordWrap(True)
        self._result_summary.setProperty("role", "caption")
        card.add(self._result_summary)

        self._findings = QListWidget(card)
        self._findings.setAlternatingRowColors(True)
        self._findings.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._findings.setMaximumHeight(160)
        self._findings.setVisible(False)
        self._findings.setToolTip(
            "Read-only findings. Consistency checks never change your data."
        )
        card.add(self._findings)

        self._queue_label = QLabel("", card)
        self._queue_label.setProperty("role", "muted")
        self._queue_label.setWordWrap(True)
        card.add(self._queue_label)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addStretch(1)

        self._discard_button = QPushButton("Discard queue", card)
        self._discard_button.setProperty("variant", "ghost")
        self._discard_button.setToolTip("Throw away every suggestion still waiting.")
        self._discard_button.clicked.connect(self._on_discard_queue)
        actions.addWidget(self._discard_button)

        self._review_button = QPushButton("Review suggestion…", card)
        self._review_button.setProperty("variant", "primary")
        self._review_button.setToolTip("Open the diff for the next queued suggestion.")
        self._review_button.clicked.connect(self._on_review_next)
        actions.addWidget(self._review_button)
        card.add_layout(actions)

        self._result_card = card
        card.setVisible(False)
        return card

    # -- batch --------------------------------------------------------------

    def _build_batch_section(self, parent: QWidget) -> QWidget:
        section = CollapsibleSection("Batch Analysis", parent, expanded=False)
        body = Card(section, margins=(12, 10, 12, 12), spacing=8)

        self._only_unannotated = QCheckBox("Only unannotated images", body)
        self._only_unannotated.setToolTip("Skip images that already have objects.")
        body.add(self._only_unannotated)

        self._only_missing = QCheckBox("Only images with missing fields", body)
        self._only_missing.setToolTip(
            "Skip images whose annotations already fill every schema field."
        )
        body.add(self._only_missing)

        self._skip_reviewed = QCheckBox("Do not replace human-reviewed values", body)
        self._skip_reviewed.setChecked(True)
        self._skip_reviewed.setToolTip(
            "Leave images a human has signed off on out of the run entirely.\n"
            "Turning this off is how curated data gets overwritten."
        )
        body.add(self._skip_reviewed)

        scope_row = QHBoxLayout()
        scope_row.setSpacing(6)
        scope_label = QLabel("Scope", body)
        scope_label.setProperty("role", "muted")
        scope_label.setFixedWidth(80)
        scope_row.addWidget(scope_label)
        self._scope_combo = QComboBox(body)
        self._scope_combo.setToolTip("Which images the run walks through.")
        self._scope_combo.addItem("Selected images", _SCOPE_SELECTED)
        self._scope_combo.addItem("Filtered images", _SCOPE_FILTERED)
        self._scope_combo.addItem("All images", _SCOPE_ALL)
        self._scope_combo.setCurrentIndex(1)
        scope_row.addWidget(self._scope_combo, 1)
        body.add_layout(scope_row)

        concurrency_row = QHBoxLayout()
        concurrency_row.setSpacing(6)
        concurrency_label = QLabel("Parallel", body)
        concurrency_label.setProperty("role", "muted")
        concurrency_label.setFixedWidth(80)
        concurrency_row.addWidget(concurrency_label)
        self._concurrency = QSpinBox(body)
        self._concurrency.setRange(1, MAX_BATCH_CONCURRENCY)
        self._concurrency.setValue(DEFAULT_BATCH_CONCURRENCY)
        self._concurrency.setToolTip(
            "How many requests are in flight at once."
        )
        concurrency_row.addWidget(self._concurrency)
        concurrency_row.addStretch(1)
        body.add_layout(concurrency_row)

        note = QLabel(
            "A local llama.cpp or Ollama server is usually happiest at 1 — "
            "more parallel requests mostly means more queueing.",
            body,
        )
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        body.add(note)

        self._batch_bar = QProgressBar(body)
        self._batch_bar.setRange(0, 1)
        self._batch_bar.setValue(0)
        self._batch_bar.setTextVisible(False)
        body.add(self._batch_bar)

        self._batch_status = ElidedLabel("Not running.", body)
        self._batch_status.setProperty("role", "muted")
        body.add(self._batch_status)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        buttons.addStretch(1)
        self._batch_cancel = QPushButton("Cancel", body)
        self._batch_cancel.setProperty("variant", "danger")
        self._batch_cancel.setEnabled(False)
        self._batch_cancel.setToolTip("Stop the run; queued images are skipped.")
        self._batch_cancel.clicked.connect(self._on_batch_cancel)
        buttons.addWidget(self._batch_cancel)

        self._batch_start = QPushButton("Start", body)
        self._batch_start.setProperty("variant", "primary")
        self._batch_start.clicked.connect(self._on_batch_start)
        buttons.addWidget(self._batch_start)
        body.add_layout(buttons)

        section.add(body)
        self._batch_section = section
        return section

    # -- history ------------------------------------------------------------

    def _build_history_section(self, parent: QWidget) -> QWidget:
        section = CollapsibleSection("History", parent, expanded=False)
        body = Card(section, margins=(10, 8, 10, 10), spacing=8)

        self._history_table = QTableWidget(0, 7, body)
        self._history_table.setHorizontalHeaderLabels(
            ["Time", "Image", "Model", "Template", "Duration", "Status", "Fields"]
        )
        self._history_table.verticalHeader().setVisible(False)
        self._history_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._history_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._history_table.setWordWrap(False)
        self._history_table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._history_table.setAlternatingRowColors(True)
        # An explicit minimum beats the size hint, which would otherwise grow
        # with the widest column and drag the whole dock wider.
        self._history_table.setMinimumSize(140, 160)
        self._history_table.setToolTip(
            "Double-click a row to jump to that image.\n"
            "Prompts, images and responses are never stored here."
        )
        header = self._history_table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setHighlightSections(False)
        self._history_table.itemDoubleClicked.connect(self._on_history_activated)
        body.add(self._history_table)

        row = QHBoxLayout()
        row.setSpacing(6)
        self._history_count = QLabel("No AI requests yet.", body)
        self._history_count.setProperty("role", "muted")
        self._history_count.setWordWrap(True)
        row.addWidget(self._history_count)
        row.addStretch(1)
        self._clear_history_button = QPushButton("Clear history", body)
        self._clear_history_button.setProperty("variant", "ghost")
        self._clear_history_button.setToolTip(
            "Remove every entry from this project's AI history."
        )
        self._clear_history_button.clicked.connect(self._on_clear_history)
        row.addWidget(self._clear_history_button)
        body.add_layout(row)

        section.add(body)
        self._history_section = section
        section.toggled.connect(self._on_history_toggled)
        return section

    def _on_history_toggled(self, expanded: bool) -> None:
        """Fill the table the first time it becomes visible after a change."""
        if expanded and self._history_dirty:
            self._refresh_history()

    # ==================================================================
    # Wiring
    # ==================================================================

    def _connect_signals(self) -> None:
        self._service.projectChanged.connect(self._on_project_changed)
        self._service.datasetChanged.connect(self._on_dataset_changed)
        self._service.currentImageChanged.connect(self._on_current_image_changed)
        self._service.selectionChanged.connect(self._on_selection_changed)
        self._service.annotationsChanged.connect(lambda _id: self._update_actions())

        self._model_service.capabilitiesChanged.connect(self._on_capabilities_changed)
        self._model_service.requestStarted.connect(self._on_request_started)
        self._model_service.requestFinished.connect(self._on_request_finished)
        self._model_service.requestFailed.connect(self._on_request_failed)
        self._model_service.batchProgress.connect(self._on_batch_progress)
        self._model_service.batchFinished.connect(self._on_batch_finished)
        self._model_service.busyChanged.connect(self._on_busy_changed)

    # ==================================================================
    # Public API
    # ==================================================================

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette (live theme switch)."""
        self._tokens = tokens
        self._banner.set_tokens(tokens)
        self._probe_button.refresh_icon()
        self._settings_button.refresh_icon()
        # History rows are tinted with a QBrush read from the tokens, so the
        # stylesheet cannot recolour them; repaint them here or an error row
        # keeps the previous theme's red on a light background.
        self._refresh_history()
        # The review dialog runs a nested event loop, so it is still on screen
        # while this runs and would otherwise stay in the old palette.
        if self._review_dialog is not None:
            self._review_dialog.set_tokens(tokens)

    def set_selected_images(self, image_ids: Sequence[str]) -> None:
        """Tell the panel what the dataset browser has selected."""
        self._selected_image_ids = [str(i) for i in image_ids]
        self._refresh_scope_labels()

    def set_browser_context(self, browser_filter: BrowserFilter, query: str) -> None:
        """Tell the panel which filter/search the browser is showing."""
        self._browser_filter = browser_filter
        self._search_query = query or ""
        self._refresh_scope_labels()

    @property
    def pending_review_count(self) -> int:
        """Suggestions produced but not yet reviewed."""
        return len(self._queue)

    def review_next(self) -> None:
        """Open the review dialog for the next queued suggestion, if any."""
        self._on_review_next()

    # -- menu / toolbar / inspector entry points ----------------------------
    #
    # The main window and the inspector drive these actions from outside the
    # panel (AI menu, toolbar, the inspector's per-annotation AI buttons). They
    # are named for what the user asked for, not for the private slot that
    # happens to implement it, and each one runs the identical safety path a
    # click on the matching button takes: enablement is re-checked, and nothing
    # is ever applied without the review dialog.

    def analyze_current_image(self) -> None:
        """Run the full-image analysis on whatever image is open."""
        self._run_analyze_image()

    def analyze_selected_object(self) -> None:
        """Analyse a crop around the selected object."""
        self._run_analyze_object()

    def analyze_current_annotation(self) -> None:
        """Ask for corrections to the selected annotation, image included."""
        self._run_analyze_annotation()

    def improve_analysis(self) -> None:
        """Tighten the selected annotation's free-text reasoning."""
        self._run_improve()

    def summarize_annotation(self) -> None:
        """Condense the selected annotation into a short summary."""
        self._run_summarize()

    def show_batch_options(self) -> None:
        """Reveal the batch section and focus its Start button."""
        self._on_batch_requested()

    # ==================================================================
    # Project / dataset state
    # ==================================================================

    def _on_project_changed(self, project: Any) -> None:
        try:
            self._queue.clear()
            self._history_by_request.clear()
            self._result_card.setVisible(False)
            self._model_service.set_prompt_library(self._service.project.prompts)
            self._concurrency.setValue(
                max(1, min(MAX_BATCH_CONCURRENCY, self._service.project.batch_concurrency))
            )
            self._refresh_models()
            self._refresh_templates()
            self._refresh_history()
            self._refresh_scope_labels()
            self._update_actions()
        except Exception:  # noqa: BLE001 - a slot must never raise
            logger.exception("Failed to adopt the new project in the AI panel")

    def _on_dataset_changed(self) -> None:
        self._refresh_scope_labels()
        self._update_actions()

    def _on_current_image_changed(self, _record: ImageRecord | None, _index: int) -> None:
        self._update_actions()

    def _on_selection_changed(self, _annotation_id: str | None) -> None:
        self._update_actions()

    def _refresh_models(self) -> None:
        """Rebuild the server list and re-select the project's active model."""
        project = self._service.project
        active = project.active_model()
        self._suppress_model_combo = True
        try:
            self._model_combo.clear()
            for server in project.model_servers:
                suffix = " (default)" if server.is_default else ""
                self._model_combo.addItem(f"{server.name}{suffix}", server.id)
            if not project.model_servers:
                self._model_combo.addItem("No model servers configured", None)
            if active is not None:
                index = self._model_combo.findData(active.id)
                if index >= 0:
                    self._model_combo.setCurrentIndex(index)
        finally:
            self._suppress_model_combo = False
        self._model_combo.setEnabled(bool(project.model_servers))
        self._probe_button.setEnabled(bool(project.model_servers))
        self._activate_server(active)

    def _refresh_templates(self) -> None:
        library = self._service.project.prompts
        current = self._template_combo.currentData()
        with QSignalBlocker(self._template_combo):
            self._template_combo.clear()
            self._template_combo.addItem("Auto (match the action)", "")
            for template in library.templates:
                marker = " 👁" if template.requires_vision else ""
                self._template_combo.addItem(f"{template.name}{marker}", template.id)
            index = self._template_combo.findData(current)
            self._template_combo.setCurrentIndex(max(0, index))

    def _current_server(self) -> ModelServerConfig | None:
        server_id = self._model_combo.currentData()
        if not server_id:
            return None
        return self._service.project.model_by_id(str(server_id))

    def _activate_server(self, server: ModelServerConfig | None) -> None:
        """Point the service at a server and refresh what we know about it."""
        self._model_service.set_active_server(server)
        if server is None:
            self._capabilities = None
            self._render_capabilities(None)
            return
        cached = self._model_service.capabilities(server.id)
        self._capabilities = cached
        self._render_capabilities(cached)
        if cached is None:
            # Fires capabilitiesChanged when the probe lands; never blocks here.
            self._model_service.detect_capabilities(server)

    def _on_model_selected(self, _index: int) -> None:
        if self._suppress_model_combo:
            return
        try:
            server = self._current_server()
            project = self._service.project
            chosen = server.id if server is not None else None
            if project.ui_state.active_model_id != chosen:
                project.ui_state.active_model_id = chosen
                # The choice lives in the project file; nothing else marks it.
                project.touch()
            self._activate_server(server)
        except Exception:  # noqa: BLE001
            logger.exception("Could not switch the active model server")

    def _on_probe_clicked(self) -> None:
        server = self._current_server()
        if server is None:
            self._service.emit_status(
                "Configure a model server first.", Severity.WARNING
            )
            return
        set_property(self._indicator, "state", "busy")
        self._model_name.setText(f"Probing {server.name}…")
        self._model_service.detect_capabilities(server, force=True)

    def _on_capabilities_changed(self, server_id: str, capabilities: Any) -> None:
        try:
            server = self._current_server()
            if server is None or server.id != server_id:
                return
            if not isinstance(capabilities, ModelCapabilities):
                return
            self._capabilities = capabilities
            self._render_capabilities(capabilities)
        except Exception:  # noqa: BLE001
            logger.exception("Could not render model capabilities")

    def _render_capabilities(self, capabilities: ModelCapabilities | None) -> None:
        server = self._current_server()
        if server is None:
            set_property(self._indicator, "state", "disconnected")
            self._model_name.setText("No model server configured")
            self._text_badge.set_badge("Text ?", "neutral")
            self._vision_badge.set_badge("Vision ?", "neutral")
            self._banner.set_mode(None, connected=False)
            self._update_actions()
            return

        if capabilities is None:
            set_property(self._indicator, "state", "disconnected")
            self._model_name.setText(f"{server.name} — not probed yet")
            self._text_badge.set_badge("Text ?", "neutral")
            self._vision_badge.set_badge("Vision ?", "neutral")
            self._banner.set_mode(
                None,
                connected=False,
                detail="Capabilities have not been probed yet.",
            )
            self._update_actions()
            return

        connected = bool(capabilities.connected)
        set_property(
            self._indicator, "state", "connected" if connected else "error"
        )
        self._model_name.setText(capabilities.summary_line())
        self._text_badge.set_badge(
            f"Text {capabilities.text.symbol}", _CAPABILITY_TONE[capabilities.text]
        )
        self._vision_badge.set_badge(
            f"Vision {capabilities.vision.symbol}",
            _CAPABILITY_TONE[capabilities.vision],
        )
        detail = ""
        if connected and capabilities.vision is CapabilityState.UNKNOWN:
            detail = "Vision support could not be confirmed."
        self._banner.set_mode(
            capabilities.analysis_mode if connected else None,
            connected=connected,
            detail=detail or (capabilities.error or ""),
        )
        self._update_actions()

    # ==================================================================
    # Enablement
    # ==================================================================

    def _update_actions(self) -> None:
        """Enable exactly what can run right now; explain every refusal."""
        capabilities = self._capabilities
        connected = bool(capabilities and capabilities.connected)
        vision = bool(capabilities and capabilities.supports_vision)
        busy = self._model_service.is_busy
        record = self._service.current_image
        annotation = self._service.selected_annotation

        base_reason = ""
        if not self._service.project.model_servers:
            base_reason = "No model server is configured yet."
        elif not connected:
            base_reason = "The selected model server is not connected."
        elif busy:
            base_reason = "A request is already running."
        elif record is None:
            base_reason = "No image is open."

        for key, button in self._vision_buttons.items():
            reason = base_reason
            if not reason and not vision:
                reason = (
                    "This server has no vision support, so it cannot look at the "
                    "image. Use the text actions instead."
                )
            if not reason and key in ("analyze_object", "analyze_annotation"):
                if annotation is None:
                    reason = "Select an object on the canvas first."
                elif key == "analyze_object" and annotation.bbox is None:
                    reason = "The selected object has no bounding box to crop."
            self._apply_enablement(button, reason)

        for key, button in self._text_buttons.items():
            reason = base_reason
            if not reason and record is not None and not record.annotations:
                reason = "This image has no annotations to work on."
            self._apply_enablement(button, reason)

        self._batch_button.setEnabled(connected and not busy)
        self._batch_button.setToolTip(
            "Run one template across many images."
            if connected and not busy
            else (base_reason or "Connect a model server first.")
        )
        batch_ready = connected and not self._batch_running and not busy
        self._batch_start.setEnabled(batch_ready)
        self._batch_start.setToolTip(
            "Send every image in the chosen scope through this template."
            if batch_ready
            else (base_reason or "A batch is already running.")
        )
        self._batch_cancel.setEnabled(self._batch_running)
        self._refresh_queue_ui()

    @staticmethod
    def _apply_enablement(button: QPushButton, reason: str) -> None:
        enabled = not reason
        button.setEnabled(enabled)
        base = str(button.property("baseTip") or "")
        button.setToolTip(base if enabled else f"{base}\n\nUnavailable: {reason}")

    # ==================================================================
    # Running requests
    # ==================================================================

    def _template(self, kind: PromptKind) -> PromptTemplate | None:
        """Template for an action: the explicit choice, else the built-in."""
        template_id = self._template_combo.currentData()
        if template_id:
            chosen = self._service.project.prompts.by_id(str(template_id))
            if chosen is not None:
                return chosen
        return self._model_service.template_for(kind)

    def _instruction_text(self) -> str:
        return self._instruction.text().strip()

    def _text_field(self, preferred: str) -> str:
        """Pick a prose field that actually exists in this project's schema."""
        schema = self._service.schema
        if schema.has(preferred):
            return preferred
        for definition in schema.fields:
            if definition.type is FieldType.MULTILINE_TEXT:
                return definition.name
        return preferred

    def _context(self, *, need_annotation: bool) -> tuple[ImageRecord, Annotation | None] | None:
        """Resolve the record (and object) an action should run against."""
        record = self._service.current_image
        if record is None:
            self._service.emit_status("Open an image first.", Severity.WARNING)
            return None
        annotation = self._service.selected_annotation
        if annotation is None and len(record.annotations) == 1:
            # One object is unambiguous; several without a selection is not, and
            # quietly rewriting the first one would be a nasty surprise.
            annotation = record.annotations[0]
        if need_annotation and annotation is None:
            self._service.emit_status(
                "This image has no annotations to work on."
                if not record.annotations
                else "Select the object you want to work on first.",
                Severity.WARNING,
            )
            return None
        return record, annotation

    def _launch(self, launcher: Callable[[], str], label: str) -> None:
        """Fire a request and report failures instead of raising out of a slot."""
        try:
            request_id = launcher()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not start %s", label)
            self._service.emit_status(
                f"Could not start {label}: {exc}", Severity.ERROR
            )
            return
        self._active_request = request_id
        self._busy_detail.setText(label)
        self._service.emit_status(f"{label} sent to the model…", Severity.INFO)

    # -- vision actions -----------------------------------------------------

    def _run_analyze_image(self) -> None:
        context = self._context(need_annotation=False)
        if context is None:
            return
        record, _ = context
        template = self._template(PromptKind.FULL_IMAGE_ANALYSIS)
        self._launch(
            lambda: self._model_service.analyze_image(
                record,
                self._service.schema,
                template,
                custom_instruction=self._instruction_text(),
            ),
            "Analyze Current Image",
        )

    def _run_analyze_object(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        template = self._template(PromptKind.SELECTED_OBJECT_ANALYSIS)
        self._launch(
            lambda: self._model_service.analyze_image(
                record,
                self._service.schema,
                template,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
                crop_to_bbox=True,
            ),
            "Analyze Selected Object",
        )

    def _run_analyze_annotation(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        template = self._template(PromptKind.SELECTED_OBJECT_ANALYSIS)
        self._launch(
            lambda: self._model_service.analyze_image(
                record,
                self._service.schema,
                template,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
                crop_to_bbox=False,
            ),
            "Analyze Current Annotation",
        )

    # -- text actions -------------------------------------------------------

    def _run_improve(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.improve_analysis(
                record,
                self._service.schema,
                annotation=annotation,
                field_name=self._text_field("analysis"),
                custom_instruction=self._instruction_text(),
            ),
            "Improve Analysis",
        )

    def _run_normalize(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.normalize_json(
                record,
                self._service.schema,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
            ),
            "Normalize JSON",
        )

    def _run_consistency(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.check_consistency(
                record,
                self._service.schema,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
            ),
            "Check Consistency",
        )

    def _run_metadata(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.suggest_metadata(
                record,
                self._service.schema,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
            ),
            "Suggest Metadata",
        )

    def _run_rewrite(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.rewrite_description(
                record,
                self._service.schema,
                annotation=annotation,
                field_name=self._text_field("description"),
                custom_instruction=self._instruction_text(),
            ),
            "Rewrite Description",
        )

    def _run_validate(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.validate_reasoning(
                record,
                self._service.schema,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
            ),
            "Validate Reasoning",
        )

    def _run_summarize(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.summarize_annotation(
                record,
                self._service.schema,
                annotation=annotation,
                field_name=self._text_field("summary"),
                custom_instruction=self._instruction_text(),
            ),
            "Summarize Annotation",
        )

    def _run_missing(self) -> None:
        context = self._context(need_annotation=True)
        if context is None:
            return
        record, annotation = context
        self._launch(
            lambda: self._model_service.generate_missing_fields(
                record,
                self._service.schema,
                annotation=annotation,
                custom_instruction=self._instruction_text(),
            ),
            "Generate Missing Fields",
        )

    # ==================================================================
    # Busy state
    # ==================================================================

    def _on_request_started(self, request_id: str, description: str) -> None:
        self._active_request = request_id
        if description:
            self._busy_detail.setText(description)

    def _on_busy_changed(self, busy: bool) -> None:
        try:
            self._busy_card.setVisible(busy)
            if busy:
                self._busy_started_at = time.monotonic()
                self._elapsed_label.setText("0.0 s")
                self._elapsed_timer.start()
                set_property(self._indicator, "state", "busy")
            else:
                self._elapsed_timer.stop()
                self._active_request = None
                self._render_capabilities(self._capabilities)
            self._update_actions()
        except Exception:  # noqa: BLE001
            logger.exception("Could not update the busy state")

    def _tick_elapsed(self) -> None:
        elapsed = max(0.0, time.monotonic() - self._busy_started_at)
        self._elapsed_label.setText(f"{elapsed:.1f} s")

    def _on_cancel_clicked(self) -> None:
        """Stop the current work: one request, or the whole batch behind it."""
        try:
            if self._batch_running or self._active_request is None:
                cancelled = self._model_service.cancel_all()
            else:
                cancelled = 1 if self._model_service.cancel(self._active_request) else 0
            self._service.emit_status(
                f"Cancelled {cancelled} request(s)." if cancelled
                else "Nothing left to cancel.",
                Severity.INFO,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Cancel failed")
            self._service.emit_status(f"Cancel failed: {exc}", Severity.ERROR)

    # ==================================================================
    # Results
    # ==================================================================

    def _on_request_failed(self, request_id: str, message: str) -> None:
        # requestFinished always follows with the full result; this is only
        # here so a transport failure is in the log with its request id.
        logger.warning("Inference request %s failed: %s", request_id, message)

    def _on_request_finished(self, result: Any) -> None:
        try:
            if not isinstance(result, AnalysisResult):
                return
            self._record_history(result)
            self.suggestionReady.emit(result)

            if result.cancelled:
                self._show_result(result, "Cancelled before the model answered.")
                return
            if not result.ok:
                self._show_result(
                    result, result.error or "The model request failed.", tone="error"
                )
                self._service.emit_status(
                    result.error or "The model request failed.", Severity.ERROR
                )
                return

            if result.parse_mode is ParseMode.CONSISTENCY:
                self._show_findings(result)
                return

            suggestion = self._build_suggestion(result)
            if suggestion is None or not suggestion.annotations:
                self._show_result(
                    result,
                    "The model returned nothing that can be applied. "
                    "Open the review dialog's Raw Response tab to see what it said.",
                    tone="warning",
                )
                self._service.emit_status(
                    "The model returned no reviewable objects.", Severity.WARNING
                )
                return

            if result.batch_id or self._reviewing:
                self._queue.append(result)
                self._show_result(
                    result,
                    f"{len(suggestion.annotations)} object(s) suggested — queued "
                    f"for your review.",
                )
                return

            self._show_result(
                result, f"{len(suggestion.annotations)} object(s) suggested."
            )
            self._open_review(result, suggestion)
        except Exception as exc:  # noqa: BLE001 - a slot must never raise
            logger.exception("Could not handle an inference result")
            self._service.emit_status(
                f"Could not handle the model result: {exc}", Severity.ERROR
            )

    def _build_suggestion(self, result: AnalysisResult) -> ParsedSuggestion | None:
        """Turn any result shape into something the diff dialog can review.

        Rewrite-style helpers answer with ``{field: text}`` rather than whole
        objects; those are folded onto a copy of the target annotation so the
        user reviews them through exactly the same gate.
        """
        if result.parse_mode is ParseMode.ANNOTATIONS:
            suggestion = result.suggestion
            if suggestion is not None and hasattr(suggestion, "annotations"):
                return suggestion  # type: ignore[return-value]
            return None

        if result.parse_mode is ParseMode.TEXT:
            updates = result.text_updates
            if not updates:
                return None
            record = self._service.dataset.by_id(result.image_id)
            if record is None:
                return None
            target: Annotation | None = None
            if result.annotation_id:
                target = record.find_annotation(result.annotation_id)
            if target is None and record.annotations:
                target = record.annotations[0]
            if target is None:
                return None
            proposed = target.model_copy(deep=True)
            for path, value in updates.items():
                proposed.set_field(path, value)
            return ParsedSuggestion(
                annotations=[proposed],
                warnings=list(result.warnings),
                raw=result.raw_text,
                ok=True,
            )
        return None

    def _report_no_changes(
        self,
        result: AnalysisResult,
        suggestion: ParsedSuggestion,
        summary: Any,
        image_name: str,
    ) -> None:
        """Explain an agreeing model instead of opening an empty dialog.

        Parser warnings still matter even when nothing changed -- a clamped or
        rejected bounding box says the model misjudged the image -- so they are
        surfaced here rather than being lost with the dialog that would have
        shown them.
        """
        warnings = list(getattr(suggestion, "warnings", []) or [])
        detail = f"{image_name}: {summary.describe()}"
        if warnings:
            extra = f" ({len(warnings)} parser note(s): {warnings[0]})"
            self._show_result(result, detail + extra, tone="warning")
            self._service.emit_status(detail + extra, Severity.WARNING)
        else:
            self._show_result(result, detail)
            self._service.emit_status(detail)
        self._skipped_reviews += 1

    def _open_review(self, result: AnalysisResult, suggestion: ParsedSuggestion) -> bool:
        """Show the diff dialog. Nothing is written unless the user accepts.

        Returns whether a dialog was actually shown, so draining the queue can
        skip past results whose image has since been removed instead of costing
        the user one click each.
        """
        record = self._service.dataset.by_id(result.image_id)
        if record is None:
            self._service.emit_status(
                "That image is no longer in the dataset; the suggestion was "
                "discarded.",
                Severity.WARNING,
            )
            return False
        # A dialog whose Apply buttons are both disabled is a dead end: there is
        # nothing to accept or reject, so it only costs a click to dismiss.
        summary = summarise_suggestion(record.annotations, suggestion.annotations)
        if not summary.is_actionable:
            self._report_no_changes(result, suggestion, summary, record.file_name)
            return False

        current = self._service.current_image
        if current is None or current.id != record.id:
            # Review what you can see: put the canvas on the right image first.
            self._service.set_current_image_id(record.id)

        dialog = SuggestionDiffDialog(
            self._service,
            list(record.annotations),
            suggestion,
            self._tokens,
            self,
            analysis_mode=result.analysis_mode,
            model_name=result.model_name or self._model_label(),
            image_id=record.id,
            image_name=record.file_name,
        )
        dialog.applied.connect(
            lambda paths, r=result: self._on_suggestion_applied(r, paths)
        )
        self._reviewing = True
        self._review_dialog = dialog
        try:
            dialog.exec()
        finally:
            self._reviewing = False
            self._review_dialog = None
            dialog.deleteLater()
        self._refresh_queue_ui()
        return True

    def _on_suggestion_applied(self, result: AnalysisResult, paths: Any) -> None:
        """Record what was accepted so the history says what actually changed."""
        try:
            entry = self._history_by_request.get(result.request_id)
            if entry is not None and isinstance(paths, list):
                entry.fields_changed = [str(p) for p in paths]
                self._refresh_history()
        except Exception:  # noqa: BLE001
            logger.exception("Could not update the history entry after apply")

    def _on_review_next(self) -> None:
        try:
            self._skipped_reviews = 0
            while self._queue:
                result = self._queue.pop(0)
                suggestion = self._build_suggestion(result)
                if suggestion is None or not suggestion.annotations:
                    continue
                if self._open_review(result, suggestion):
                    break
            # Draining a batch where the model agreed on many images would
            # otherwise report each one separately; say it once.
            if self._skipped_reviews > 1:
                self._service.emit_status(
                    f"Skipped {self._skipped_reviews} suggestion(s) that "
                    "matched the stored annotations."
                )
            self._refresh_queue_ui()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not open the next queued suggestion")
            self._service.emit_status(
                f"Could not open that suggestion: {exc}", Severity.ERROR
            )

    def _on_discard_queue(self) -> None:
        if not self._queue:
            return
        answer = QMessageBox.question(
            self,
            "Discard queued suggestions?",
            f"{len(self._queue)} model suggestion(s) are waiting for review.\n\n"
            f"Discarding throws the model output away. Your annotations are not "
            f"touched, but the results cannot be recovered without re-running "
            f"the analysis.",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Discard:
            return
        count = len(self._queue)
        self._queue.clear()
        self._refresh_queue_ui()
        self._service.emit_status(f"Discarded {count} suggestion(s).", Severity.INFO)

    def _show_result(
        self, result: AnalysisResult, message: str, *, tone: str = "info"
    ) -> None:
        self._result_card.setVisible(True)
        self._findings.setVisible(False)
        self._findings.clear()
        badge_tone = (
            "ai" if result.analysis_mode is AnalysisMode.IMAGE_AND_TEXT else "warning"
        )
        self._result_mode_badge.set_badge(result.analysis_mode.label, badge_tone)
        self._result_mode_badge.setVisible(True)
        role = {"error": "error", "warning": "warning"}.get(tone, "caption")
        set_property(self._result_summary, "role", role)
        name = result.image_name or "current image"
        self._result_summary.setText(
            f"{result.template_name or 'Request'} · {name} · "
            f"{result.duration_seconds:.1f}s\n{message}"
        )
        self._refresh_queue_ui()

    def _show_findings(self, result: AnalysisResult) -> None:
        """Render a consistency audit. These are never applied to the data."""
        issues = result.issues
        self._show_result(
            result,
            f"{len(issues)} finding(s). Consistency checks are read-only — "
            f"nothing here changes your annotations."
            if issues
            else "No contradictions found.",
            tone="warning" if issues else "info",
        )
        if not issues:
            return
        self._findings.clear()
        for issue in issues:
            severity = issue.get("severity")
            severity_text = getattr(severity, "value", str(severity or "info")).upper()
            field_name = str(issue.get("field") or "")
            index = issue.get("object_index")
            prefix = f"#{int(index) + 1} " if isinstance(index, int) and index >= 0 else ""
            location = f"{prefix}{field_name}".strip()
            text = str(issue.get("message") or "")
            item = QListWidgetItem(
                f"[{severity_text}] {location}: {text}" if location
                else f"[{severity_text}] {text}"
            )
            item.setToolTip(text)
            self._findings.addItem(item)
        self._findings.setVisible(True)

    def _refresh_queue_ui(self) -> None:
        count = len(self._queue)
        self._review_button.setEnabled(count > 0)
        self._review_button.setText(
            "Review suggestion…" if count <= 1 else f"Review next ({count})"
        )
        self._discard_button.setEnabled(count > 0)
        self._queue_label.setText(
            "" if count == 0 else f"{count} suggestion(s) waiting for review"
        )
        if count and not self._result_card.isVisible():
            self._result_card.setVisible(True)

    def _model_label(self) -> str:
        capabilities = self._capabilities
        if capabilities is not None and capabilities.model_name:
            return capabilities.model_name
        server = self._current_server()
        return server.model_id or server.name if server is not None else "unknown model"

    # ==================================================================
    # Batch
    # ==================================================================

    def _on_batch_requested(self) -> None:
        self._batch_section.set_expanded(True)
        self._batch_start.setFocus()

    def _scope_records(self) -> list[ImageRecord]:
        scope = self._scope_combo.currentData()
        if scope == _SCOPE_SELECTED:
            wanted = set(self._selected_image_ids)
            return [image for image in self._service.dataset if image.id in wanted]
        if scope == _SCOPE_FILTERED:
            return self._service.visible_images(self._browser_filter, self._search_query)
        return list(self._service.dataset)

    def _refresh_scope_labels(self) -> None:
        """Keep the scope counts honest; the user is about to spend GPU time."""
        try:
            selected = len(
                [
                    image
                    for image in self._service.dataset
                    if image.id in set(self._selected_image_ids)
                ]
            )
            filtered = len(
                self._service.visible_images(self._browser_filter, self._search_query)
            )
            total = self._service.image_count
            with QSignalBlocker(self._scope_combo):
                self._scope_combo.setItemText(0, f"Selected images ({selected})")
                self._scope_combo.setItemText(1, f"Filtered images ({filtered})")
                self._scope_combo.setItemText(2, f"All images ({total})")
            model = self._scope_combo.model()
            item = model.item(0) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(selected > 0)
            if selected == 0 and self._scope_combo.currentIndex() == 0:
                self._scope_combo.setCurrentIndex(1)
        except Exception:  # noqa: BLE001
            logger.exception("Could not refresh the batch scope counts")

    def _on_batch_start(self) -> None:
        try:
            server = self._current_server()
            if server is None or not (self._capabilities and self._capabilities.connected):
                self._service.emit_status(
                    "Connect a model server before starting a batch.", Severity.WARNING
                )
                return

            records = self._scope_records()
            if not records:
                self._service.emit_status(
                    "That scope contains no images.", Severity.WARNING
                )
                return

            options = BatchOptions(
                only_unannotated=self._only_unannotated.isChecked(),
                only_missing_fields=self._only_missing.isChecked(),
                skip_human_reviewed=self._skip_reviewed.isChecked(),
                concurrency=self._concurrency.value(),
                stop_on_error=False,
            )
            selected = filter_batch_records(records, self._service.schema, options)
            if not selected:
                self._service.emit_status(
                    "Every image in that scope was excluded by the batch options.",
                    Severity.WARNING,
                )
                return

            template = self._template(PromptKind.FULL_IMAGE_ANALYSIS)
            template_name = template.name if template is not None else "no template"
            mode = (
                self._capabilities.analysis_mode
                if self._capabilities
                else AnalysisMode.TEXT_ONLY
            )
            warning = ""
            if mode is AnalysisMode.TEXT_ONLY:
                warning = (
                    "\n\nThis server has no vision support: the model will NOT see "
                    "the images. Every suggestion will be inferred from existing "
                    "metadata only."
                )
            if not self._skip_reviewed.isChecked():
                warning += (
                    "\n\n“Do not replace human-reviewed values” is OFF, so images a "
                    "human already signed off on are included."
                )
            answer = QMessageBox.question(
                self,
                "Start batch analysis?",
                f"{len(selected)} image(s) will be sent to “{server.name}” using "
                f"“{template_name}”, {self._concurrency.value()} at a time."
                f"{warning}\n\nNothing is applied automatically — every result "
                f"waits in the review queue.",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Ok,
            )
            if answer != QMessageBox.StandardButton.Ok:
                return

            self._batch_running = True
            self._batch_bar.setRange(0, len(selected))
            self._batch_bar.setValue(0)
            self._batch_status.setText(f"image 0 / {len(selected)}")
            self._update_actions()
            self._model_service.start_batch(
                selected, self._service.schema, template, options
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not start the batch run")
            self._batch_running = False
            self._update_actions()
            self._service.emit_status(
                f"Could not start the batch run: {exc}", Severity.ERROR
            )

    def _on_batch_cancel(self) -> None:
        try:
            if not self._model_service.cancel_batch():
                self._service.emit_status("No batch is running.", Severity.INFO)
                return
            self._batch_status.setText("Cancelling…")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not cancel the batch run")
            self._service.emit_status(f"Could not cancel: {exc}", Severity.ERROR)

    def _on_batch_progress(self, done: int, total: int, image_name: str) -> None:
        try:
            self._batch_running = total > 0 and done < total
            self._batch_bar.setRange(0, max(1, total))
            self._batch_bar.setValue(done)
            suffix = f" · {image_name}" if image_name else ""
            self._batch_status.setText(f"image {done} / {total}{suffix}")
            self._batch_cancel.setEnabled(self._batch_running)
        except Exception:  # noqa: BLE001
            logger.exception("Could not render batch progress")

    def _on_batch_finished(self, succeeded: int, failed: int) -> None:
        try:
            self._batch_running = False
            self._batch_status.setText(
                f"Finished: {succeeded} succeeded, {failed} failed. "
                f"{len(self._queue)} waiting for review."
            )
            self._update_actions()
            self._service.emit_status(
                f"Batch finished: {succeeded} succeeded, {failed} failed. "
                f"{len(self._queue)} suggestion(s) waiting for review.",
                Severity.WARNING if failed else Severity.INFO,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not finish the batch run cleanly")

    # ==================================================================
    # History
    # ==================================================================

    def _record_history(self, result: AnalysisResult) -> None:
        """Log one request. Never stores prompts, images or responses."""
        try:
            entry = AIHistoryEntry(
                image_name=result.image_name,
                image_id=result.image_id,
                model_name=result.model_name or self._model_label(),
                template_name=result.template_name,
                analysis_mode=result.analysis_mode,
                duration_seconds=round(result.duration_seconds, 3),
                status=result.status,
                objects_suggested=result.objects_suggested,
                error=result.error,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
            project = self._service.project
            project.record_ai_history(entry)
            # ``record_ai_history`` does not touch the project, but the history
            # is serialised into the .lfproj: without this the record of which
            # model produced which suggestion is lost on close without a prompt.
            project.touch()
            self._history_by_request[result.request_id] = entry
            self._refresh_history()
        except Exception:  # noqa: BLE001
            logger.exception("Could not record an AI history entry")

    def _refresh_history(self) -> None:
        """Repaint the log.

        The table is only rebuilt while the section is open: an 850-image batch
        finishes one request at a time, and rebuilding a hidden table on every
        one of them would cost more than the inference.
        """
        history = self._service.project.ai_history
        total = len(history)
        self._history_count.setText(
            "No AI requests yet."
            if not total
            else f"{total} request(s) logged"
            + (f" · showing {min(total, _HISTORY_ROWS)}" if total > _HISTORY_ROWS else "")
        )
        self._clear_history_button.setEnabled(bool(total))
        if not self._history_section.is_expanded():
            self._history_dirty = True
            return
        self._history_dirty = False

        entries = list(history)[:_HISTORY_ROWS]
        table = self._history_table
        table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            timestamp = entry.timestamp
            try:
                stamp = timestamp.astimezone().strftime("%H:%M:%S")
            except Exception:  # noqa: BLE001 - naive datetimes exist in old files
                stamp = str(timestamp)[11:19]
            values = [
                stamp,
                entry.image_name,
                entry.model_name,
                entry.template_name,
                f"{entry.duration_seconds:.1f}s",
                entry.status,
                str(len(entry.fields_changed)) if entry.fields_changed else "—",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, entry.image_id)
                tip = entry.error or entry.summary()
                if column == 6 and entry.fields_changed:
                    tip = ", ".join(entry.fields_changed)
                item.setToolTip(str(tip))
                if entry.status != "ok":
                    item.setForeground(self._status_brush(entry.status))
                table.setItem(row, column, item)
        table.resizeColumnsToContents()

    def _status_brush(self, status: str) -> QBrush:
        """Tint a non-ok row. Read from tokens so a theme switch stays correct."""
        colour = self._tokens.danger if status == "error" else self._tokens.warning
        return QBrush(QColor(colour))

    def _on_history_activated(self, item: QTableWidgetItem) -> None:
        try:
            row_item = self._history_table.item(item.row(), 0)
            image_id = row_item.data(Qt.ItemDataRole.UserRole) if row_item else None
            if not image_id:
                return
            if not self._service.set_current_image_id(str(image_id)):
                self._service.emit_status(
                    "That image is no longer in the dataset.", Severity.WARNING
                )
        except Exception:  # noqa: BLE001
            logger.exception("Could not navigate from the AI history")

    def _on_clear_history(self) -> None:
        total = len(self._service.project.ai_history)
        if not total:
            return
        answer = QMessageBox.question(
            self,
            "Clear AI history?",
            f"This permanently removes all {total} history entries from the "
            f"project.\n\nYour annotations, images and schema are not affected, "
            f"but the record of which model produced which suggestion is lost "
            f"and cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self._service.project.clear_ai_history()
            self._history_by_request.clear()
            self._refresh_history()
            self._service.emit_status("AI history cleared.", Severity.INFO)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not clear the AI history")
            self._service.emit_status(
                f"Could not clear the history: {exc}", Severity.ERROR
            )
