"""Model server manager: configure, probe and choose inference endpoints.

Spec sections 26 (server editor), 27 (capability summary), 28 (defaults),
35 (async probing), 36 (connection report) and 66 (base-URL normalisation).

The dialog edits **copies** of the project's :class:`ModelServerConfig` objects
and only writes them back through ``Project.upsert_model`` / ``remove_model``
when the user presses Save. That is what makes Cancel meaningful: a half-typed
address or a deleted preset never reaches the project until it is confirmed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.constants import ApiType, CapabilityState, Severity
from app.models.annotation import new_id
from app.models.model_config import (
    ConnectionTestReport,
    ModelCapabilities,
    ModelServerConfig,
    normalize_base_url,
)
from app.services.dataset_service import DatasetService
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Badge,
    Card,
    EmptyState,
    IconButton,
    SectionHeader,
    Separator,
    set_property,
)
from app.ui.widgets.json_editor import JsonEditorWidget
from app.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a runtime dependency
    from app.services.model_service import ModelService

logger = get_logger(__name__)

__all__ = ["ModelManagerDialog", "manage_models"]


#: ``force_vision`` is a genuine tri-state: "unset" is not the same as "off",
#: because "unset" means *trust the probe* while "off" means *override it*.
_FORCE_VISION_OPTIONS: Final[tuple[tuple[str, bool | None, str], ...]] = (
    (
        "Auto — trust the probe",
        None,
        "Send images only when the capability probe confirmed the server "
        "accepts them.",
    ),
    (
        "Force on — always attach images",
        True,
        "Attach the image even when the probe said no. Use this for a server "
        "that supports vision but does not advertise it.",
    ),
    (
        "Force off — never attach images",
        False,
        "Never put pixels on the wire for this server, even if the probe said "
        "vision works. Every request becomes a text-only analysis.",
    ),
)

_UNKNOWN_CAPABILITY_TOOLTIP: Final[str] = (
    "The probe was inconclusive — the server neither accepted nor clearly "
    "rejected the test request, so this is unverified rather than supported."
)


def _mono_font(tokens: DesignTokens) -> QFont:
    """A fixed-pitch font sized from the tokens.

    :class:`DesignTokens` carries metrics but not families (the family lives on
    the ``ThemeManager``, which dialogs do not receive), so the platform's own
    fixed font is the honest choice here.
    """
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setPointSize(max(8, int(tokens.font_size_sm)))
    return font


def _form_label(text: str, parent: QWidget | None = None) -> QLabel:
    """A right-hand form caption styled through the global sheet."""
    label = QLabel(text, parent)
    label.setProperty("role", "caption")
    return label


# ---------------------------------------------------------------------------
# Server list row
# ---------------------------------------------------------------------------


class _ServerRow(QWidget):
    """One row of the server list: status dot, name, model and default badge."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)

        self._dot = QLabel("●", self)
        self._dot.setObjectName("ModelIndicator")
        self._dot.setFixedWidth(12)
        self._dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignTop)

        text_column = QVBoxLayout()
        text_column.setContentsMargins(0, 0, 0, 0)
        text_column.setSpacing(1)

        self._name = QLabel("", self)
        self._name.setProperty("role", "subheading")
        text_column.addWidget(self._name)

        self._model = QLabel("", self)
        self._model.setProperty("role", "muted")
        text_column.addWidget(self._model)

        layout.addLayout(text_column, 1)

        self._badge = Badge("DEFAULT", "info", self)
        self._badge.setVisible(False)
        layout.addWidget(self._badge, 0, Qt.AlignmentFlag.AlignTop)

    def update_from(
        self, config: ModelServerConfig, state: str, status_tooltip: str
    ) -> None:
        """Repaint the row from the working copy of ``config``."""
        self._name.setText(config.name or "Unnamed server")
        subtitle = config.model_id.strip() or "no model pinned"
        address = config.base_url or "no address"
        self._model.setText(f"{subtitle} · {address}")
        self._badge.setVisible(config.is_default)
        set_property(self._dot, "state", state)
        self._dot.setToolTip(status_tooltip)
        self.setToolTip(config.describe())


# ---------------------------------------------------------------------------
# Connection report
# ---------------------------------------------------------------------------


class ConnectionReportView(QWidget):
    """Renders a :class:`ConnectionTestReport` as one aligned line per step.

    A grid of labels rather than pre-formatted text, so the tick/cross can take
    its colour from the palette and a long diagnostic can wrap instead of
    forcing a horizontal scrollbar.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._message = QLabel("", self)
        self._message.setProperty("role", "muted")
        self._message.setWordWrap(True)
        layout.addWidget(self._message)

        self._progress = QProgressBar(self)
        self._progress.setRange(0, 0)  # indeterminate
        self._progress.setTextVisible(False)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        self._grid_host = QWidget(self)
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(4)
        self._grid.setColumnStretch(2, 1)
        layout.addWidget(self._grid_host)

        self._footer = QLabel("", self)
        self._footer.setProperty("role", "muted")
        self._footer.setVisible(False)
        layout.addWidget(self._footer)

        layout.addStretch(1)

    # -- state --------------------------------------------------------------

    def show_idle(self, message: str) -> None:
        self._clear_grid()
        self._progress.setVisible(False)
        self._footer.setVisible(False)
        self._message.setText(message)
        self._message.setVisible(True)

    def show_busy(self, message: str) -> None:
        self._clear_grid()
        self._footer.setVisible(False)
        self._message.setText(message)
        self._message.setVisible(True)
        self._progress.setVisible(True)

    def show_report(self, report: ConnectionTestReport) -> None:
        self._clear_grid()
        self._progress.setVisible(False)
        self._message.setVisible(False)

        for row, step in enumerate(report.steps):
            symbol = QLabel(step.symbol, self._grid_host)
            if step.skipped:
                symbol.setProperty("role", "muted")
            else:
                symbol.setProperty("role", "success" if step.ok else "error")
            symbol.setFixedWidth(14)
            self._grid.addWidget(symbol, row, 0, Qt.AlignmentFlag.AlignTop)

            name = QLabel(step.name, self._grid_host)
            if step.skipped:
                name.setProperty("role", "muted")
            self._grid.addWidget(name, row, 1, Qt.AlignmentFlag.AlignTop)

            detail = QLabel(step.detail or "", self._grid_host)
            detail.setProperty("role", "muted")
            detail.setWordWrap(True)
            detail.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            self._grid.addWidget(detail, row, 2, Qt.AlignmentFlag.AlignTop)

        self._footer.setText(
            f"Finished in {report.duration_seconds:.2f} s"
            if report.duration_seconds
            else "Finished"
        )
        self._footer.setVisible(True)

    def _clear_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()


# ---------------------------------------------------------------------------
# Capability summary
# ---------------------------------------------------------------------------


class _CapabilityRow(QWidget):
    """A key/value line whose value can carry its own tooltip.

    ``KeyValueRow`` from the shared widgets overwrites its value tooltip with
    the full text, and the "probe was inconclusive" explanation must survive.
    """

    def __init__(self, key: str, parent: QWidget | None = None, *, key_width: int = 76) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        label = QLabel(key, self)
        label.setProperty("role", "muted")
        label.setFixedWidth(key_width)
        layout.addWidget(label)

        self._value = QLabel("—", self)
        self._value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._value, 1)

    def set_value(self, text: str, *, tooltip: str = "", role: str | None = None) -> None:
        self._value.setText(text or "—")
        self._value.setToolTip(tooltip)
        set_property(self._value, "role", role)


class CapabilitySummaryCard(Card):
    """The "what can this server actually do" card of spec section 27."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, elevated=True, margins=(14, 12, 14, 12), spacing=6)

        self._title = QLabel("No server selected", self)
        self._title.setProperty("role", "subheading")
        self.add(self._title)

        status_row = QWidget(self)
        status_layout = QHBoxLayout(status_row)
        status_layout.setContentsMargins(0, 0, 0, 0)
        status_layout.setSpacing(6)
        self._dot = QLabel("●", status_row)
        self._dot.setObjectName("ModelIndicator")
        status_layout.addWidget(self._dot)
        self._status = QLabel("Not tested", status_row)
        status_layout.addWidget(self._status, 1)
        self.add(status_row)

        self.add(Separator(self))

        self._rows: dict[str, _CapabilityRow] = {}
        for key, caption in (
            ("model", "Model:"),
            ("text", "Text:"),
            ("vision", "Vision:"),
            ("json", "JSON:"),
            ("context", "Context:"),
            ("server", "Server:"),
        ):
            row = _CapabilityRow(caption, self)
            self._rows[key] = row
            self.add(row)

    def show_capabilities(
        self, server_name: str, capabilities: ModelCapabilities | None
    ) -> None:
        """Render ``capabilities``; ``None`` means "never probed"."""
        self._title.setText(server_name or "No server selected")

        if capabilities is None:
            set_property(self._dot, "state", "disconnected")
            self._status.setText("Not tested")
            self._status.setToolTip(
                "Press Test Connection to find out what this server supports."
            )
            for row in self._rows.values():
                row.set_value("—")
            return

        if capabilities.connected:
            set_property(self._dot, "state", "connected")
            self._status.setText("Connected")
            self._status.setToolTip(capabilities.detail or "")
        else:
            set_property(self._dot, "state", "error")
            self._status.setText("Not connected")
            self._status.setToolTip(capabilities.error or "The probe failed.")

        self._rows["model"].set_value(capabilities.model_name or "not reported")
        self._set_state_row("text", capabilities.text)
        self._set_state_row("vision", capabilities.vision)
        self._set_state_row("json", capabilities.json_schema_support)
        self._rows["context"].set_value(
            str(capabilities.context_length)
            if capabilities.context_length
            else "not reported"
        )
        self._rows["server"].set_value(capabilities.server_kind or "unknown")

    def _set_state_row(self, key: str, state: CapabilityState) -> None:
        """Never upgrade UNKNOWN to a tick — an unverified claim is a bug."""
        row = self._rows[key]
        if state is CapabilityState.UNKNOWN:
            row.set_value("?", tooltip=_UNKNOWN_CAPABILITY_TOOLTIP, role="warning")
            return
        role = "success" if state is CapabilityState.YES else "error"
        row.set_value(f"{state.symbol}  {state.label}", role=role)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class ModelManagerDialog(QDialog):
    """Add, edit, probe and choose the project's inference servers."""

    #: Emitted after the working set has been written back to the project.
    serversChanged = pyqtSignal()

    def __init__(
        self,
        service: DatasetService,
        model_service: "ModelService | None",
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._model_service = model_service
        self._tokens = tokens

        #: Suppresses commit-on-change while the editor is being repopulated.
        self._loading = False
        self._dirty = False

        #: The server currently being probed. Cleared on cancel, which is what
        #: makes a late report from an abandoned probe get dropped instead of
        #: overwriting the panel the user has moved on from.
        self._testing_id: str | None = None
        self._last_report: ConnectionTestReport | None = None

        self._configs: list[ModelServerConfig] = [
            config.model_copy(deep=True) for config in service.project.model_servers
        ]
        self._removed_ids: list[str] = []
        self._capabilities: dict[str, ModelCapabilities] = {}
        if model_service is not None:
            for config in self._configs:
                try:
                    cached = model_service.capabilities(config.id)
                except Exception:  # noqa: BLE001 - a cache read must never block the dialog
                    cached = None
                if cached is not None:
                    self._capabilities[config.id] = cached

        self.setWindowTitle("Model Servers")
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(QSize(900, 620))
        self.resize(QSize(1080, 720))

        self._build_ui()
        self._wire()
        self.set_tokens(tokens)
        self._reload_list(select_id=self._initial_selection_id())

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _initial_selection_id(self) -> str | None:
        active = self._service.project.active_model()
        if active is not None and any(c.id == active.id for c in self._configs):
            return active.id
        return self._configs[0].id if self._configs else None

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_detail())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 780])
        self._splitter = splitter

        outer.addWidget(Separator(self))

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)

        self._footer_hint = QLabel("", self)
        self._footer_hint.setProperty("role", "muted")
        self._footer_hint.setWordWrap(True)
        footer.addWidget(self._footer_hint, 1)

        self._cancel_button = QPushButton("Cancel", self)
        self._cancel_button.setAutoDefault(False)
        footer.addWidget(self._cancel_button)

        self._save_button = QPushButton("Save", self)
        self._save_button.setProperty("variant", "primary")
        self._save_button.setAutoDefault(False)
        self._save_button.setToolTip("Write every change back into the project.")
        footer.addWidget(self._save_button)

        outer.addLayout(footer)

    def _build_sidebar(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(SectionHeader("Configured servers", panel))

        self._list = QListWidget(panel)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setUniformItemSizes(False)
        self._list.setAlternatingRowColors(False)
        layout.addWidget(self._list, 1)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)

        self._add_button = QPushButton("Add", panel)
        self._add_button.setToolTip("Create a new empty server preset.")
        self._duplicate_button = QPushButton("Duplicate", panel)
        self._duplicate_button.setToolTip(
            "Copy the selected preset, so a second model on the same host is "
            "one edit away."
        )
        self._delete_button = QPushButton("Delete", panel)
        self._delete_button.setProperty("variant", "danger")
        self._default_button = QPushButton("Set Default", panel)
        self._default_button.setToolTip(
            "Make this the server the AI panel uses when nothing else is chosen."
        )
        for button in (
            self._add_button,
            self._duplicate_button,
            self._delete_button,
            self._default_button,
        ):
            button.setAutoDefault(False)
            buttons.addWidget(button)

        layout.addLayout(buttons)
        return panel

    def _build_detail(self) -> QWidget:
        self._stack = QStackedWidget(self)

        self._empty = EmptyState(
            "No server configured",
            self._stack,
            icon_name="server",
            hint=(
                "Add the address of your llama.cpp, vLLM or Ollama server to "
                "let the AI panel reach a model."
            ),
            action_text="Add server",
        )
        self._stack.addWidget(self._empty)

        detail = QSplitter(Qt.Orientation.Vertical, self._stack)
        detail.setChildrenCollapsible(False)
        detail.addWidget(self._build_editor())
        detail.addWidget(self._build_test_panel())
        detail.setStretchFactor(0, 3)
        detail.setStretchFactor(1, 2)
        detail.setSizes([420, 280])
        self._detail_splitter = detail
        self._stack.addWidget(detail)
        return self._stack

    def _build_editor(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        body = QWidget(scroll)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 0, 4, 8)
        layout.setSpacing(12)

        layout.addWidget(self._build_connection_card(body))
        layout.addWidget(self._build_request_card(body))
        layout.addWidget(self._build_advanced_card(body))
        layout.addStretch(1)

        scroll.setWidget(body)
        return scroll

    def _build_connection_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(14, 12, 14, 14), spacing=8)
        card.add(SectionHeader("Connection", card))

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._name_edit = QLineEdit(card)
        self._name_edit.setPlaceholderText("Qwen Local")
        self._name_edit.setToolTip("How this preset is labelled everywhere else.")
        form.addRow(_form_label("Name", card), self._name_edit)

        self._url_edit = QLineEdit(card)
        self._url_edit.setPlaceholderText("http://192.168.130.162:8080")
        self._url_edit.setToolTip(
            "Host and port of the server. The OpenAI path is appended for you."
        )
        form.addRow(_form_label("Base URL", card), self._url_edit)

        self._url_preview = QLabel("", card)
        self._url_preview.setProperty("role", "muted")
        self._url_preview.setWordWrap(True)
        self._url_preview.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow(_form_label("", card), self._url_preview)

        self._api_type_combo = QComboBox(card)
        for api_type in ApiType:
            self._api_type_combo.addItem(api_type.label, api_type.value)
        self._api_type_combo.setToolTip(
            "Request dialect. Only the OpenAI-compatible transport is "
            "implemented today; llama.cpp, vLLM and Ollama all speak it."
        )
        form.addRow(_form_label("API type", card), self._api_type_combo)

        key_row = QWidget(card)
        key_layout = QHBoxLayout(key_row)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.setSpacing(6)
        self._key_edit = QLineEdit(key_row)
        self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_edit.setPlaceholderText("(none — most local servers need no key)")
        key_layout.addWidget(self._key_edit, 1)
        self._reveal_button = IconButton(
            "eye", "Show the key in clear text", key_row, size=16, checkable=True
        )
        key_layout.addWidget(self._reveal_button)
        form.addRow(_form_label("API key", card), key_row)

        self._key_note = QLabel(
            "Stored in your local settings only — never written into the "
            "project file, so a shared .lfproj carries no credential.",
            card,
        )
        self._key_note.setProperty("role", "muted")
        self._key_note.setWordWrap(True)
        form.addRow(_form_label("", card), self._key_note)

        self._model_combo = QComboBox(card)
        self._model_combo.setEditable(True)
        self._model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._model_combo.setToolTip(
            "The model id sent with every request. The list fills in with the "
            "models the server reports after a successful connection test."
        )
        form.addRow(_form_label("Model", card), self._model_combo)

        self._model_note = QLabel("", card)
        self._model_note.setProperty("role", "muted")
        self._model_note.setWordWrap(True)
        form.addRow(_form_label("", card), self._model_note)

        card.add_layout(form)
        return card

    def _build_request_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(14, 12, 14, 14), spacing=8)
        card.add(SectionHeader("Request settings", card))

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._timeout_spin = QDoubleSpinBox(card)
        self._timeout_spin.setRange(1.0, 3600.0)
        self._timeout_spin.setDecimals(0)
        self._timeout_spin.setSingleStep(5.0)
        self._timeout_spin.setSuffix(" s")
        self._timeout_spin.setToolTip(
            "How long to wait for one completion. A vision request on a CPU-only "
            "server legitimately takes minutes."
        )
        form.addRow(_form_label("Timeout", card), self._timeout_spin)

        self._temperature_spin = QDoubleSpinBox(card)
        self._temperature_spin.setRange(0.0, 2.0)
        self._temperature_spin.setDecimals(2)
        self._temperature_spin.setSingleStep(0.05)
        self._temperature_spin.setToolTip(
            "Sampling randomness. Keep it low for structured annotation output."
        )
        form.addRow(_form_label("Temperature", card), self._temperature_spin)

        self._max_tokens_spin = QSpinBox(card)
        self._max_tokens_spin.setRange(1, 1_048_576)
        self._max_tokens_spin.setSingleStep(256)
        self._max_tokens_spin.setToolTip(
            "Upper bound on the response length. Too small truncates the JSON "
            "and the parse fails."
        )
        form.addRow(_form_label("Max tokens", card), self._max_tokens_spin)

        card.add_layout(form)
        return card

    def _build_advanced_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(14, 12, 14, 14), spacing=8)
        card.add(SectionHeader("Capabilities & transport", card))

        self._verify_tls_check = QCheckBox("Verify TLS certificates", card)
        self._verify_tls_check.setToolTip(
            "Turn this off only for a self-signed certificate on a network you "
            "trust; it disables certificate checking for this server."
        )
        card.add(self._verify_tls_check)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._force_vision_combo = QComboBox(card)
        for label, value, tooltip in _FORCE_VISION_OPTIONS:
            self._force_vision_combo.addItem(label, value)
            index = self._force_vision_combo.count() - 1
            self._force_vision_combo.setItemData(
                index, tooltip, Qt.ItemDataRole.ToolTipRole
            )
        self._force_vision_combo.setToolTip(
            "Overrides the vision capability probe when a server misreports "
            "what it can do."
        )
        form.addRow(_form_label("Force vision", card), self._force_vision_combo)
        card.add_layout(form)

        card.add(SectionHeader("Extra request body", card))
        extra_note = QLabel(
            "Merged into every chat-completions body, last — your escape hatch "
            "for server knobs this application does not model "
            "(cache_prompt, grammar, chat_template_kwargs).",
            card,
        )
        extra_note.setProperty("role", "muted")
        extra_note.setWordWrap(True)
        card.add(extra_note)

        self._extra_body_editor = JsonEditorWidget(card)
        self._extra_body_editor.editor.setMinimumHeight(110)
        card.add(self._extra_body_editor)
        return card

    def _build_test_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 8, 4, 0)
        layout.setSpacing(10)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        header.addWidget(SectionHeader("Connection test", panel))
        header.addStretch(1)

        self._copy_report_button = QPushButton("Copy report", panel)
        self._copy_report_button.setProperty("variant", "ghost")
        self._copy_report_button.setAutoDefault(False)
        self._copy_report_button.setEnabled(False)
        self._copy_report_button.setToolTip(
            "Copy the report text so it can be pasted into a bug report."
        )
        header.addWidget(self._copy_report_button)

        self._cancel_test_button = QPushButton("Cancel test", panel)
        self._cancel_test_button.setAutoDefault(False)
        self._cancel_test_button.setEnabled(False)
        self._cancel_test_button.setToolTip("Stop waiting for this probe.")
        header.addWidget(self._cancel_test_button)

        self._test_button = QPushButton("Test Connection", panel)
        self._test_button.setProperty("variant", "primary")
        self._test_button.setAutoDefault(False)
        header.addWidget(self._test_button)
        layout.addLayout(header)

        columns = QHBoxLayout()
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(12)

        report_card = Card(panel, margins=(14, 12, 14, 12), spacing=8)
        self._report_view = ConnectionReportView(report_card)
        report_card.add(self._report_view)
        columns.addWidget(report_card, 3)

        self._summary_card = CapabilitySummaryCard(panel)
        self._summary_card.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        columns.addWidget(self._summary_card, 2)

        layout.addLayout(columns, 1)
        return panel

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def _wire(self) -> None:
        self._list.currentItemChanged.connect(self._on_selection_changed)

        self._add_button.clicked.connect(self._on_add)
        self._duplicate_button.clicked.connect(self._on_duplicate)
        self._delete_button.clicked.connect(self._on_delete)
        self._default_button.clicked.connect(self._on_set_default)
        self._empty.actionTriggered.connect(self._on_add)

        self._name_edit.textChanged.connect(self._on_text_typed)
        self._name_edit.editingFinished.connect(self._on_editor_committed)
        self._url_edit.textChanged.connect(self._on_url_typed)
        self._url_edit.editingFinished.connect(self._on_editor_committed)
        self._key_edit.textChanged.connect(self._on_text_typed)
        self._key_edit.editingFinished.connect(self._on_editor_committed)
        self._reveal_button.toggled.connect(self._on_reveal_toggled)

        self._api_type_combo.currentIndexChanged.connect(self._on_editor_committed)
        self._model_combo.currentTextChanged.connect(self._on_editor_committed)
        self._timeout_spin.valueChanged.connect(self._on_editor_committed)
        self._temperature_spin.valueChanged.connect(self._on_editor_committed)
        self._max_tokens_spin.valueChanged.connect(self._on_editor_committed)
        self._verify_tls_check.toggled.connect(self._on_editor_committed)
        self._force_vision_combo.currentIndexChanged.connect(self._on_editor_committed)
        self._extra_body_editor.applied.connect(self._on_extra_body_applied)

        self._test_button.clicked.connect(self._on_test_connection)
        self._cancel_test_button.clicked.connect(self._on_cancel_test)
        self._copy_report_button.clicked.connect(self._on_copy_report)

        self._save_button.clicked.connect(self._on_save)
        self._cancel_button.clicked.connect(self.reject)

        if self._model_service is not None:
            self._model_service.connectionTested.connect(self._on_connection_tested)
            self._model_service.capabilitiesChanged.connect(
                self._on_capabilities_changed
            )
        else:
            self._test_button.setEnabled(False)
            self._test_button.setToolTip(
                "The inference service is unavailable in this session, so no "
                "server can be probed."
            )

    # ------------------------------------------------------------------
    # Theming
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette so a live theme switch reaches this dialog."""
        self._tokens = tokens
        self._extra_body_editor.set_tokens(tokens, _mono_font(tokens))
        self._reveal_button.refresh_icon()

    # ------------------------------------------------------------------
    # List handling
    # ------------------------------------------------------------------

    def _reload_list(self, *, select_id: str | None = None) -> None:
        """Rebuild the sidebar from the working set, keeping the selection."""
        target = select_id if select_id is not None else self._current_id()
        blocked = self._list.blockSignals(True)
        try:
            self._list.clear()
            for config in self._configs:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, config.id)
                self._list.addItem(item)
                row = _ServerRow(self._list)
                state, tooltip = self._status_for(config)
                row.update_from(config, state, tooltip)
                item.setSizeHint(row.sizeHint())
                self._list.setItemWidget(item, row)
        finally:
            self._list.blockSignals(blocked)

        index = self._index_of(target)
        if index < 0 and self._configs:
            index = 0
        if index >= 0:
            self._list.setCurrentRow(index)
        else:
            self._load_editor(None)
        self._update_buttons()

    def _refresh_row(self, config_id: str) -> None:
        index = self._index_of(config_id)
        if index < 0:
            return
        item = self._list.item(index)
        row = self._list.itemWidget(item)
        config = self._config_by_id(config_id)
        if isinstance(row, _ServerRow) and config is not None:
            state, tooltip = self._status_for(config)
            row.update_from(config, state, tooltip)
            item.setSizeHint(row.sizeHint())

    def _refresh_all_rows(self) -> None:
        for config in self._configs:
            self._refresh_row(config.id)

    def _status_for(self, config: ModelServerConfig) -> tuple[str, str]:
        """The ``ModelIndicator`` state and its tooltip for one server."""
        if self._testing_id == config.id:
            return "busy", "Probing this server…"
        capabilities = self._capabilities.get(config.id)
        if capabilities is None:
            return "disconnected", "Not tested yet."
        if capabilities.connected:
            return "connected", capabilities.summary_line()
        return "error", capabilities.error or "The last probe failed."

    def _index_of(self, config_id: str | None) -> int:
        if not config_id:
            return -1
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == config_id:
                return row
        return -1

    def _current_id(self) -> str | None:
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _config_by_id(self, config_id: str | None) -> ModelServerConfig | None:
        if not config_id:
            return None
        for config in self._configs:
            if config.id == config_id:
                return config
        return None

    def selected_config(self) -> ModelServerConfig | None:
        """The working copy currently shown in the editor."""
        return self._config_by_id(self._current_id())

    # ------------------------------------------------------------------
    # Editor population
    # ------------------------------------------------------------------

    def _on_selection_changed(
        self, current: QListWidgetItem | None, previous: QListWidgetItem | None
    ) -> None:
        try:
            if previous is not None:
                self._commit_editor(
                    previous.data(Qt.ItemDataRole.UserRole), silent=True
                )
            self._load_editor(
                self._config_by_id(
                    current.data(Qt.ItemDataRole.UserRole) if current else None
                )
            )
            self._update_buttons()
        except Exception as exc:  # noqa: BLE001 - a slot must never raise
            logger.exception("Failed to switch model server selection")
            self._service.emit_status(
                f"Could not open that server preset: {exc}", Severity.ERROR
            )

    def _load_editor(self, config: ModelServerConfig | None) -> None:
        self._stack.setCurrentIndex(1 if config is not None else 0)
        if config is None:
            self._summary_card.show_capabilities("", None)
            self._report_view.show_idle("Select a server to test it.")
            self._copy_report_button.setEnabled(False)
            self._last_report = None
            return

        self._loading = True
        try:
            self._name_edit.setText(config.name)
            self._url_edit.setText(config.base_url)
            self._update_url_preview(config.base_url)
            self._api_type_combo.setCurrentIndex(
                max(0, self._api_type_combo.findData(config.api_type.value))
            )
            self._key_edit.setText(config.api_key)
            self._reveal_button.setChecked(False)
            self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)

            self._populate_models(config)

            self._timeout_spin.setValue(float(config.timeout_seconds))
            self._temperature_spin.setValue(float(config.temperature))
            self._max_tokens_spin.setValue(int(config.max_tokens))
            self._verify_tls_check.setChecked(config.verify_tls)
            self._force_vision_combo.setCurrentIndex(
                max(0, self._force_vision_combo.findData(config.force_vision))
            )
            self._extra_body_editor.set_value(config.extra_body or {})
        finally:
            self._loading = False

        self._last_report = None
        self._copy_report_button.setEnabled(False)
        capabilities = self._capabilities.get(config.id)
        self._summary_card.show_capabilities(config.name, capabilities)
        if self._testing_id == config.id:
            self._report_view.show_busy(f"Probing {config.name}…")
        elif capabilities is None:
            self._report_view.show_idle(
                "Not tested yet — press Test Connection to probe this server."
            )
        else:
            self._report_view.show_idle(capabilities.summary_line())

    def _populate_models(self, config: ModelServerConfig) -> None:
        """Fill the editable combo with whatever the last probe discovered."""
        capabilities = self._capabilities.get(config.id)
        discovered = list(capabilities.available_models) if capabilities else []
        blocked = self._model_combo.blockSignals(True)
        try:
            self._model_combo.clear()
            self._model_combo.addItems(discovered)
            self._model_combo.setEditText(config.model_id)
        finally:
            self._model_combo.blockSignals(blocked)
        if discovered:
            self._model_note.setText(
                f"{len(discovered)} model(s) discovered on this server."
            )
        else:
            self._model_note.setText(
                "No model list yet. Leave this empty to let the server choose "
                "— llama.cpp ignores the field entirely."
            )

    def _update_url_preview(self, raw: str) -> None:
        normalised = normalize_base_url(raw)
        if not normalised:
            self._url_preview.setText(
                "Requests go to <host>/v1/chat/completions once an address is set."
            )
            return
        if normalised == (raw or "").strip():
            self._url_preview.setText(f"Requests go to  {normalised}/chat/completions")
        else:
            self._url_preview.setText(
                f"Normalised to  {normalised}   "
                f"(requests go to {normalised}/chat/completions)"
            )

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def _on_text_typed(self) -> None:
        if self._loading:
            return
        self._mark_dirty()
        set_property(
            self._name_edit,
            "state",
            "invalid" if not self._name_edit.text().strip() else None,
        )

    def _on_url_typed(self, text: str) -> None:
        if self._loading:
            return
        self._update_url_preview(text)
        self._mark_dirty()

    def _on_reveal_toggled(self, revealed: bool) -> None:
        self._key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if revealed else QLineEdit.EchoMode.Password
        )
        self._reveal_button.set_icon_name("eye_off" if revealed else "eye")
        self._reveal_button.setToolTip(
            "Hide the key" if revealed else "Show the key in clear text"
        )

    def _on_editor_committed(self, *_args: Any) -> None:
        if self._loading:
            return
        try:
            self._commit_editor(self._current_id(), silent=True)
        except Exception:  # noqa: BLE001 - a slot must never raise
            logger.exception("Failed to apply a model server edit")

    def _on_extra_body_applied(self, value: object) -> None:
        if self._loading:
            return
        config = self.selected_config()
        if config is None:
            return
        if not isinstance(value, dict):
            QMessageBox.warning(
                self,
                "Extra request body",
                "The extra request body must be a JSON object, for example "
                '{"cache_prompt": true}.',
            )
            return
        config.extra_body = dict(value)
        self._mark_dirty()

    def _commit_editor(self, config_id: str | None, *, silent: bool) -> list[str]:
        """Copy every widget value into the working config; report problems.

        Reading the whole editor in one pass (rather than one slot per field)
        keeps the widget and the model from drifting apart when a control is
        added later.
        """
        config = self._config_by_id(config_id)
        if config is None:
            return []

        problems: list[str] = []

        name = self._name_edit.text().strip()
        if name:
            config.name = name
        else:
            problems.append("The server needs a name.")

        config.base_url = self._url_edit.text().strip()
        api_type = self._api_type_combo.currentData()
        if api_type:
            config.api_type = ApiType(api_type)
        config.api_key = self._key_edit.text()
        config.model_id = self._model_combo.currentText().strip()
        config.timeout_seconds = float(self._timeout_spin.value())
        config.temperature = float(self._temperature_spin.value())
        config.max_tokens = int(self._max_tokens_spin.value())
        config.verify_tls = self._verify_tls_check.isChecked()
        config.force_vision = self._force_vision_combo.currentData()

        value, error = self._extra_body_editor.parsed_value()
        if error is not None:
            text = self._extra_body_editor.text().strip()
            if text in ("", "{}"):
                config.extra_body = {}
            else:
                problems.append(f"Extra request body: {error}")
        elif isinstance(value, dict):
            config.extra_body = value
        else:
            problems.append("Extra request body must be a JSON object.")

        self._refresh_row(config.id)
        if problems and not silent:
            QMessageBox.warning(self, "Check this server", "\n".join(problems))
        return problems

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._footer_hint.setText("Unsaved changes.")

    # ------------------------------------------------------------------
    # List actions
    # ------------------------------------------------------------------

    def _on_add(self) -> None:
        try:
            self._commit_editor(self._current_id(), silent=True)
            config = ModelServerConfig(
                name=self._unique_name("New server"),
                is_default=not self._configs,
            )
            self._configs.append(config)
            self._enforce_single_default(config.id if config.is_default else None)
            self._mark_dirty()
            self._reload_list(select_id=config.id)
            self._name_edit.setFocus()
            self._name_edit.selectAll()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not add a model server")
            self._service.emit_status(f"Could not add a server: {exc}", Severity.ERROR)

    def _on_duplicate(self) -> None:
        try:
            self._commit_editor(self._current_id(), silent=True)
            source = self.selected_config()
            if source is None:
                return
            clone = source.model_copy(deep=True)
            clone.id = new_id()
            clone.name = self._unique_name(f"{source.name} copy")
            clone.is_default = False
            self._configs.insert(self._configs.index(source) + 1, clone)
            self._mark_dirty()
            self._reload_list(select_id=clone.id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not duplicate a model server")
            self._service.emit_status(
                f"Could not duplicate that server: {exc}", Severity.ERROR
            )

    def _on_delete(self) -> None:
        try:
            config = self.selected_config()
            if config is None:
                return
            confirmed = QMessageBox.question(
                self,
                "Delete server",
                f"Delete '{config.name}'?\n\n"
                f"Its address ({config.base_url or 'not set'}), pinned model, "
                "request settings, extra request body and stored API key are "
                "removed from this project when you save. This cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if confirmed != QMessageBox.StandardButton.Yes:
                return
            was_default = config.is_default
            self._configs.remove(config)
            self._capabilities.pop(config.id, None)
            self._removed_ids.append(config.id)
            if self._testing_id == config.id:
                # Otherwise the whole panel stays in its "a probe is running"
                # state forever, with Test and Add disabled for every server.
                self._testing_id = None
            if was_default and self._configs:
                self._configs[0].is_default = True
            self._mark_dirty()
            self._reload_list()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not delete a model server")
            self._service.emit_status(
                f"Could not delete that server: {exc}", Severity.ERROR
            )

    def _on_set_default(self) -> None:
        try:
            config = self.selected_config()
            if config is None or config.is_default:
                return
            self._enforce_single_default(config.id)
            self._mark_dirty()
            self._refresh_all_rows()
            self._update_buttons()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not change the default model server")
            self._service.emit_status(
                f"Could not set the default server: {exc}", Severity.ERROR
            )

    def _enforce_single_default(self, default_id: str | None) -> None:
        """Exactly one default while any server exists."""
        chosen = default_id
        if chosen is None:
            existing = [c for c in self._configs if c.is_default]
            chosen = existing[0].id if existing else (
                self._configs[0].id if self._configs else None
            )
        for config in self._configs:
            config.is_default = config.id == chosen

    def _unique_name(self, base: str) -> str:
        taken = {config.name for config in self._configs}
        if base not in taken:
            return base
        index = 2
        while f"{base} {index}" in taken:
            index += 1
        return f"{base} {index}"

    def _update_buttons(self) -> None:
        config = self.selected_config()
        has_selection = config is not None
        self._duplicate_button.setEnabled(has_selection)
        self._delete_button.setEnabled(has_selection)
        self._default_button.setEnabled(has_selection and not config.is_default)
        if has_selection and config.is_default:
            self._default_button.setToolTip("This is already the default server.")
        else:
            self._default_button.setToolTip(
                "Make this the server the AI panel uses when nothing else is chosen."
            )
        testing = self._testing_id is not None
        self._test_button.setEnabled(
            has_selection and not testing and self._model_service is not None
        )
        self._cancel_test_button.setEnabled(testing)
        self._add_button.setEnabled(not testing)

    # ------------------------------------------------------------------
    # Connection test
    # ------------------------------------------------------------------

    def _on_test_connection(self) -> None:
        try:
            config = self.selected_config()
            if config is None or self._model_service is None:
                return
            problems = self._commit_editor(config.id, silent=False)
            if problems:
                return
            if not config.base_url:
                QMessageBox.information(
                    self,
                    "No address",
                    "Enter the server's host and port before testing it.",
                )
                self._url_edit.setFocus()
                return

            self._testing_id = config.id
            self._report_view.show_busy(
                f"Probing {config.name} at {config.base_url}…"
            )
            self._copy_report_button.setEnabled(False)
            self._refresh_row(config.id)
            self._update_buttons()
            self._model_service.test_connection(config)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not start the connection test")
            self._testing_id = None
            self._update_buttons()
            self._report_view.show_idle(f"Could not start the test: {exc}")

    def _on_cancel_test(self) -> None:
        """Abandon the probe.

        The probe itself keeps running on the worker loop (the service exposes
        no per-test handle), but its result is dropped instead of landing in a
        panel the user has moved on from.
        """
        if self._testing_id is None:
            return
        stale = self._testing_id
        self._testing_id = None
        self._refresh_row(stale)
        self._update_buttons()
        self._report_view.show_idle("Test cancelled — no result was recorded.")

    def _on_connection_tested(self, server_id: str, report: object) -> None:
        try:
            if server_id != self._testing_id:
                return  # cancelled, or a probe someone else started
            self._testing_id = None
            if not isinstance(report, ConnectionTestReport):
                logger.warning("Ignoring a connection report of type %r", type(report))
                self._update_buttons()
                return

            self._last_report = report
            self._capabilities[server_id] = report.capabilities
            config = self._config_by_id(server_id)

            if self._current_id() == server_id:
                self._report_view.show_report(report)
                self._copy_report_button.setEnabled(True)
                self._summary_card.show_capabilities(
                    config.name if config else report.server_name, report.capabilities
                )
                if config is not None:
                    self._loading = True
                    try:
                        self._populate_models(config)
                    finally:
                        self._loading = False
            self._refresh_row(server_id)
            self._update_buttons()
        except Exception:  # noqa: BLE001 - a slot must never raise
            logger.exception("Failed to render the connection report")
            self._testing_id = None
            self._update_buttons()

    def _on_capabilities_changed(self, server_id: str, capabilities: object) -> None:
        """Adopt a probe someone else (the AI panel) started."""
        try:
            if not isinstance(capabilities, ModelCapabilities):
                return
            if self._config_by_id(server_id) is None:
                return
            self._capabilities[server_id] = capabilities
            self._refresh_row(server_id)
            if self._current_id() == server_id and self._testing_id is None:
                config = self._config_by_id(server_id)
                self._summary_card.show_capabilities(
                    config.name if config else "", capabilities
                )
                if config is not None:
                    self._loading = True
                    try:
                        self._populate_models(config)
                    finally:
                        self._loading = False
        except Exception:  # noqa: BLE001
            logger.exception("Failed to apply a capability update")

    def _on_copy_report(self) -> None:
        report = self._last_report
        if report is None:
            return
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        header = f"{report.server_name} — {report.base_url}"
        clipboard.setText(f"{header}\n{report.render()}")
        self._service.emit_status("Connection report copied.", Severity.INFO)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _on_save(self) -> None:
        try:
            problems = self._commit_editor(self._current_id(), silent=False)
            if problems:
                return
            incomplete = [c.name for c in self._configs if not c.base_url]
            if incomplete:
                names = ", ".join(f"'{name}'" for name in incomplete)
                answer = QMessageBox.question(
                    self,
                    "Server without an address",
                    f"{names} has no address and cannot be used until one is "
                    "set.\n\nSave anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return

            self._enforce_single_default(None)
            project = self._service.project

            for removed_id in self._removed_ids:
                project.remove_model(removed_id)

            # Written in sidebar order so the list the user arranged survives
            # the round trip (a newly added server is appended, and appending
            # out of order would silently reshuffle the list behind them).
            # ``upsert_model`` promotes ``servers[0]`` whenever a write would
            # leave the project with no default at all, so the real default is
            # re-asserted afterwards to undo any such stop-gap promotion.
            for config in self._configs:
                project.upsert_model(config)
            default = next((c for c in self._configs if c.is_default), None)
            if default is not None:
                project.upsert_model(default)

            project.touch()
            self._removed_ids.clear()
            self._dirty = False

            if self._model_service is not None:
                active = project.active_model()
                if active is not None:
                    self._model_service.set_active_server(active)

            self.serversChanged.emit()
            self._service.emit_status(
                f"Saved {len(self._configs)} model server(s).", Severity.INFO
            )
            self.accept()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not save the model servers")
            QMessageBox.critical(
                self,
                "Could not save",
                f"The server list was not written to the project:\n\n{exc}",
            )

    def reject(self) -> None:  # noqa: D102 - Qt API
        try:
            self._commit_editor(self._current_id(), silent=True)
            if self._dirty:
                answer = QMessageBox.question(
                    self,
                    "Discard changes",
                    "Close without saving?\n\n"
                    "Every edit made here — added, renamed, deleted servers and "
                    "their settings — is discarded.",
                    QMessageBox.StandardButton.Discard
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Discard:
                    return
        except Exception:  # noqa: BLE001
            logger.exception("Failed while closing the model manager")
        super().reject()

    def done(self, result: int) -> None:  # noqa: D102 - Qt API
        """Stop listening to the service before the dialog goes away.

        Callers keep the dialog parented to the main window and simply let it
        fall out of scope after ``exec()``, so the C++ object outlives its last
        Python reference. Without this, every closed dialog stays subscribed to
        ``capabilitiesChanged`` and keeps repainting an invisible panel each
        time anything else probes a server.
        """
        try:
            self._disconnect_service_signals()
        except Exception:  # noqa: BLE001 - closing must never raise
            logger.exception("Failed to detach the model manager from the service")
        super().done(result)

    def _disconnect_service_signals(self) -> None:
        service = self._model_service
        if service is None:
            return
        # Dropping the reference too keeps the detached dialog honest: Test
        # Connection is disabled rather than silently doing nothing.
        self._model_service = None
        self._testing_id = None
        for signal, slot in (
            (service.connectionTested, self._on_connection_tested),
            (service.capabilitiesChanged, self._on_capabilities_changed),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                # Already disconnected, or the service went away first.
                pass
        self._update_buttons()


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------


def manage_models(
    service: DatasetService,
    model_service: "ModelService | None",
    tokens: DesignTokens,
    parent: QWidget | None = None,
) -> bool:
    """Open the model manager modally. ``True`` when the user saved."""
    dialog = ModelManagerDialog(service, model_service, tokens, parent)
    try:
        return dialog.exec() == QDialog.DialogCode.Accepted
    finally:
        # A parented dialog outlives its last Python reference, so ask Qt to
        # reclaim the widget tree instead of leaving one behind per open.
        dialog.deleteLater()
