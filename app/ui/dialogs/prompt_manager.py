"""Prompt template manager with a live, fully substituted preview.

Spec section 34.

The preview is the point of this dialog. A prompt template is only correct in
terms of what the model finally receives, so the editor renders the template
against the real selected image and annotation through
:func:`app.integrations.llama_cpp.request_builder.build_prompt_variables` — the
same function the request path uses — rather than approximating it.

Like the model manager, this edits copies and writes back to
``project.prompts`` only on Save.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import FieldType, PromptKind, Severity
from app.integrations.llama_cpp.request_builder import build_prompt_variables
from app.models.annotation import Annotation, BBox, new_id
from app.models.dataset import ImageRecord
from app.models.model_config import (
    TEMPLATE_VARIABLES,
    PromptTemplate,
    default_prompt_library,
)
from app.models.schema import DatasetSchema, FieldDefinition
from app.services.dataset_service import DatasetService
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Badge,
    Card,
    EmptyState,
    FlowLayout,
    SectionHeader,
    Separator,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["PromptManagerDialog", "edit_prompts"]


#: What each ``{{variable}}`` expands to, shown as the chip's tooltip. Keyed by
#: the names in :data:`app.models.model_config.TEMPLATE_VARIABLES`; a name
#: missing here still gets a chip, just with a generic tooltip.
_VARIABLE_HELP: Final[dict[str, str]] = {
    "schema": (
        "The dataset schema written out for the model: every field, its type, "
        "whether it is required and its allowed values."
    ),
    "existing_annotation": (
        "The current annotations as compact JSON — narrowed to the selected "
        "object when one is selected. Provenance metadata is stripped."
    ),
    "image_width": "Pixel width of the image, or 'unknown' if it was never probed.",
    "image_height": "Pixel height of the image, or 'unknown' if it was never probed.",
    "filename": "File name of the image being analysed, without its folder.",
    "selected_bbox": (
        "[x1, y1, x2, y2] of the selected object in image pixels. Empty when "
        "no object is selected."
    ),
    "custom_instruction": (
        "The free-text instruction typed into the AI panel for this run. Empty "
        "when the user typed nothing."
    ),
    "label_values": (
        "Comma-separated vocabulary for the label field: its enum options, or "
        "the labels already used on this image when the field is free text."
    ),
    "object_count": "How many objects the image currently has.",
    "json_schema": (
        "The JSON Schema the response must satisfy, as compact JSON. Use it "
        "when the server has no structured-output support."
    ),
}

#: Rough tokens-per-character. Good enough to warn about a prompt that will not
#: fit; never presented as exact.
_CHARS_PER_TOKEN: Final[float] = 4.0

_PREVIEW_INSTRUCTION: Final[str] = "(the extra instruction typed in the AI panel)"


def _mono_font(tokens: DesignTokens) -> QFont:
    """A fixed-pitch font sized from the tokens.

    ``DesignTokens`` carries metrics but not families (those live on the
    ``ThemeManager``, which dialogs do not receive), so the platform's own
    fixed font is used.
    """
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setPointSize(max(8, int(tokens.font_size_sm)))
    return font


def _estimate_tokens(text: str) -> int:
    return max(0, round(len(text) / _CHARS_PER_TOKEN))


# ---------------------------------------------------------------------------
# Placeholder sample used when nothing is selected
# ---------------------------------------------------------------------------


def _sample_value(definition: FieldDefinition) -> Any:
    """A representative value so the preview is never a wall of empty strings."""
    if definition.options:
        return definition.options[0]
    default = definition.default_value()
    if default not in (None, "", [], {}):
        return default
    if definition.type is FieldType.INTEGER:
        return 1
    if definition.type is FieldType.FLOAT:
        return 0.85
    if definition.type is FieldType.BOOLEAN:
        return True
    if definition.type is FieldType.LIST:
        return ["example"]
    if definition.type is FieldType.OBJECT:
        return {"example": "value"}
    if definition.type is FieldType.MULTILINE_TEXT:
        return f"Example {definition.name.replace('_', ' ')} written out in a sentence."
    return f"example {definition.name.replace('_', ' ')}"


def sample_image_record(schema: DatasetSchema) -> ImageRecord:
    """A throwaway record used to preview a template with no image selected.

    Never added to the dataset — it exists only so the preview shows real
    substitution instead of a template full of raw ``{{placeholders}}``.
    """
    fields = {definition.name: _sample_value(definition) for definition in schema.fields}
    annotation = Annotation(bbox=BBox(x1=128, y1=96, x2=512, y2=640), fields=fields)
    return ImageRecord(
        file_path=Path("sample_0042.jpg"),
        width=1920,
        height=1080,
        annotations=[annotation],
    )


# ---------------------------------------------------------------------------
# Editors
# ---------------------------------------------------------------------------


class _PromptEdit(QPlainTextEdit):
    """A prompt text area that announces when it takes focus.

    The variables palette inserts at the caret of whichever editor the user
    touched last, so the editor has to say so.
    """

    focusGained = pyqtSignal(object)  # the editor itself

    def __init__(self, placeholder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CodeView")
        self.setPlaceholderText(placeholder)
        self.setTabChangesFocus(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802 - Qt API
        super().focusInEvent(event)
        self.focusGained.emit(self)

    def insert_variable(self, name: str) -> None:
        """Insert ``{{name}}`` at the caret, replacing any selection."""
        cursor = self.textCursor()
        cursor.insertText("{{" + name + "}}")
        self.setTextCursor(cursor)
        self.setFocus()


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class PromptManagerDialog(QDialog):
    """Create, edit and preview the project's prompt templates."""

    #: Emitted after the working set has been written back to the project.
    promptsChanged = pyqtSignal()

    def __init__(
        self,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tokens = tokens

        self._loading = False
        self._dirty = False
        #: Set by :meth:`_wire` while the dataset subscriptions are live, and
        #: cleared by :meth:`done` so a closed dialog stops following the
        #: dataset. Declared here so closing is safe even if wiring fails.
        self._service_signals_owner: DatasetService | None = None

        self._templates: list[PromptTemplate] = [
            template.model_copy(deep=True)
            for template in service.project.prompts.templates
        ]
        self._removed_ids: list[str] = []

        self.setWindowTitle("Prompt Templates")
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(1040, 660)
        self.resize(1240, 780)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self._build_ui()
        self._wire()
        self.set_tokens(tokens)
        self._reload_tree(
            select_id=self._templates[0].id if self._templates else None
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_editor())
        splitter.addWidget(self._build_preview())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([260, 520, 420])
        outer.addWidget(splitter, 1)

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
        self._save_button.setToolTip("Write every template back into the project.")
        footer.addWidget(self._save_button)

        outer.addLayout(footer)

    def _build_sidebar(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(SectionHeader("Templates", panel))

        self._tree = QTreeWidget(panel)
        self._tree.setHeaderHidden(True)
        self._tree.setUniformRowHeights(True)
        self._tree.setRootIsDecorated(True)
        self._tree.setExpandsOnDoubleClick(True)
        layout.addWidget(self._tree, 1)

        grid = QVBoxLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self._new_button = QPushButton("New", panel)
        self._new_button.setToolTip(
            "Add a template to the selected group, or a Custom one when no "
            "group is selected."
        )
        self._duplicate_button = QPushButton("Duplicate", panel)
        self._duplicate_button.setToolTip("Copy the selected template.")
        top_row.addWidget(self._new_button)
        top_row.addWidget(self._duplicate_button)
        grid.addLayout(top_row)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(6)
        self._delete_button = QPushButton("Delete", panel)
        self._delete_button.setProperty("variant", "danger")
        self._reset_button = QPushButton("Reset to Default", panel)
        bottom_row.addWidget(self._delete_button)
        bottom_row.addWidget(self._reset_button)
        grid.addLayout(bottom_row)

        for button in (
            self._new_button,
            self._duplicate_button,
            self._delete_button,
            self._reset_button,
        ):
            button.setAutoDefault(False)
        layout.addLayout(grid)
        return panel

    def _build_editor(self) -> QWidget:
        self._editor_stack = QStackedWidget(self)

        self._empty = EmptyState(
            "No template selected",
            self._editor_stack,
            icon_name="ai",
            hint=(
                "Pick a template on the left, or press New to add one to a "
                "prompt group."
            ),
            action_text="New template",
        )
        self._editor_stack.addWidget(self._empty)

        panel = QWidget(self._editor_stack)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        header = Card(panel, margins=(14, 12, 14, 12), spacing=8)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._name_edit = QLineEdit(header)
        self._name_edit.setPlaceholderText("Full Image Analysis")
        name_label = QLabel("Name", header)
        name_label.setProperty("role", "caption")
        form.addRow(name_label, self._name_edit)

        self._kind_combo = QComboBox(header)
        for kind in PromptKind:
            self._kind_combo.addItem(kind.label, kind.value)
        self._kind_combo.setToolTip(
            "Which action in the AI panel uses this template. The first "
            "template of a kind is the one that runs."
        )
        kind_label = QLabel("Kind", header)
        kind_label.setProperty("role", "caption")
        form.addRow(kind_label, self._kind_combo)
        header.add_layout(form)

        flags = QHBoxLayout()
        flags.setContentsMargins(0, 0, 0, 0)
        flags.setSpacing(16)
        self._vision_check = QCheckBox("Requires vision", header)
        self._vision_check.setToolTip(
            "The template only makes sense with pixels attached. A server "
            "without vision falls back to a text-only run and says so."
        )
        self._json_check = QCheckBox("Expects JSON", header)
        self._json_check.setToolTip(
            "Ask the server for structured output and parse the reply as JSON. "
            "Turn it off for a template whose answer is prose."
        )
        flags.addWidget(self._vision_check)
        flags.addWidget(self._json_check)
        flags.addStretch(1)
        self._shadowed_badge = Badge("NOT USED", "warning", header)
        self._shadowed_badge.setVisible(False)
        flags.addWidget(self._shadowed_badge)
        header.add_layout(flags)

        self._shadowed_note = QLabel("", header)
        self._shadowed_note.setProperty("role", "muted")
        self._shadowed_note.setWordWrap(True)
        self._shadowed_note.setVisible(False)
        header.add(self._shadowed_note)

        layout.addWidget(header)

        editors = QSplitter(Qt.Orientation.Vertical, panel)
        editors.setChildrenCollapsible(False)

        system_card = Card(editors, margins=(14, 12, 14, 12), spacing=6)
        system_card.add(SectionHeader("System prompt", system_card))
        self._system_edit = _PromptEdit(
            "Instructions that frame the whole conversation.", system_card
        )
        system_card.add(self._system_edit)
        editors.addWidget(system_card)

        user_card = Card(editors, margins=(14, 12, 14, 12), spacing=6)
        user_card.add(SectionHeader("User prompt", user_card))
        self._user_edit = _PromptEdit(
            "The request itself. Use {{schema}}, {{existing_annotation}} and "
            "the other variables below.",
            user_card,
        )
        user_card.add(self._user_edit)
        editors.addWidget(user_card)

        editors.setStretchFactor(0, 1)
        editors.setStretchFactor(1, 2)
        editors.setSizes([150, 300])
        layout.addWidget(editors, 1)

        layout.addWidget(self._build_palette(panel))

        self._editor_stack.addWidget(panel)
        return self._editor_stack

    def _build_palette(self, parent: QWidget) -> QWidget:
        card = Card(parent, margins=(14, 10, 14, 12), spacing=6)
        card.add(SectionHeader("Variables", card))

        hint = QLabel(
            "Click a variable to insert it where the caret is.", card
        )
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        card.add(hint)

        chips_host = QWidget(card)
        flow = FlowLayout(chips_host, margin=0, spacing=6)
        for name in TEMPLATE_VARIABLES:
            chip = QPushButton("{{" + name + "}}", chips_host)
            chip.setProperty("variant", "ghost")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            # No focus, so the caret stays in the editor being written into.
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            chip.setAutoDefault(False)
            chip.setToolTip(
                _VARIABLE_HELP.get(name, "Substituted when the request is built.")
            )
            chip.clicked.connect(lambda _checked=False, key=name: self._insert_variable(key))
            flow.addWidget(chip)
        card.add(chips_host)

        self._unknown_label = QLabel("", card)
        self._unknown_label.setProperty("role", "warning")
        self._unknown_label.setWordWrap(True)
        self._unknown_label.setVisible(False)
        card.add(self._unknown_label)
        return card

    def _build_preview(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(SectionHeader("Live preview", panel))

        self._preview_source = QLabel("", panel)
        self._preview_source.setProperty("role", "muted")
        self._preview_source.setWordWrap(True)
        layout.addWidget(self._preview_source)

        self._preview_edit = QPlainTextEdit(panel)
        self._preview_edit.setObjectName("CodeView")
        self._preview_edit.setReadOnly(True)
        self._preview_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self._preview_edit, 1)

        self._preview_counts = QLabel("", panel)
        self._preview_counts.setProperty("role", "caption")
        self._preview_counts.setWordWrap(True)
        layout.addWidget(self._preview_counts)
        return panel

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def _wire(self) -> None:
        self._tree.currentItemChanged.connect(self._on_tree_selection)

        self._new_button.clicked.connect(self._on_new)
        self._duplicate_button.clicked.connect(self._on_duplicate)
        self._delete_button.clicked.connect(self._on_delete)
        self._reset_button.clicked.connect(self._on_reset)
        self._empty.actionTriggered.connect(self._on_new)

        self._name_edit.textChanged.connect(self._on_name_changed)
        self._kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self._vision_check.toggled.connect(self._on_flag_changed)
        self._json_check.toggled.connect(self._on_flag_changed)

        self._system_edit.textChanged.connect(self._on_prompt_text_changed)
        self._user_edit.textChanged.connect(self._on_prompt_text_changed)
        self._system_edit.focusGained.connect(self._on_editor_focused)
        self._user_edit.focusGained.connect(self._on_editor_focused)
        self._active_editor: _PromptEdit = self._user_edit

        self._save_button.clicked.connect(self._on_save)
        self._cancel_button.clicked.connect(self.reject)

        service = self._service
        service.currentImageChanged.connect(self._on_context_changed)
        service.selectionChanged.connect(self._on_context_changed)
        service.schemaChanged.connect(self._on_context_changed)
        self._service_signals_owner = service

    # ------------------------------------------------------------------
    # Theming
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette so a live theme switch reaches this dialog."""
        self._tokens = tokens
        mono = _mono_font(tokens)
        for editor in (self._system_edit, self._user_edit, self._preview_edit):
            editor.setFont(mono)

    # ------------------------------------------------------------------
    # Tree
    # ------------------------------------------------------------------

    def _reload_tree(self, *, select_id: str | None = None) -> None:
        """Rebuild the grouped tree, restoring the selection where possible."""
        target = select_id if select_id is not None else self._current_template_id()
        blocked = self._tree.blockSignals(True)
        try:
            self._tree.clear()
            for kind in PromptKind:
                members = [t for t in self._templates if t.kind is kind]
                group = QTreeWidgetItem(self._tree)
                group.setText(
                    0, kind.label if members else f"{kind.label} — none"
                )
                group.setData(0, Qt.ItemDataRole.UserRole, None)
                group.setData(0, Qt.ItemDataRole.UserRole + 1, kind.value)
                group.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                )
                group.setToolTip(
                    0,
                    f"{len(members)} template(s). The first one is what the AI "
                    "panel runs for this action.",
                )
                for template in members:
                    child = QTreeWidgetItem(group)
                    child.setText(0, template.name or "Untitled")
                    child.setData(0, Qt.ItemDataRole.UserRole, template.id)
                    child.setData(0, Qt.ItemDataRole.UserRole + 1, kind.value)
                group.setExpanded(True)
        finally:
            self._tree.blockSignals(blocked)

        item = self._item_for(target)
        if item is None:
            item = self._first_template_item()
        if item is not None:
            self._tree.setCurrentItem(item)
        else:
            self._load_editor(None)
        self._update_buttons()

    def _item_for(self, template_id: str | None) -> QTreeWidgetItem | None:
        if not template_id:
            return None
        for index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(index)
            for child_index in range(group.childCount()):
                child = group.child(child_index)
                if child.data(0, Qt.ItemDataRole.UserRole) == template_id:
                    return child
        return None

    def _first_template_item(self) -> QTreeWidgetItem | None:
        for index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(index)
            if group.childCount():
                return group.child(0)
        return None

    def _current_template_id(self) -> str | None:
        item = self._tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None

    def _current_kind(self) -> PromptKind:
        item = self._tree.currentItem()
        if item is not None:
            raw = item.data(0, Qt.ItemDataRole.UserRole + 1)
            if raw:
                try:
                    return PromptKind(raw)
                except ValueError:
                    pass
        return PromptKind.CUSTOM

    def _template_by_id(self, template_id: str | None) -> PromptTemplate | None:
        if not template_id:
            return None
        for template in self._templates:
            if template.id == template_id:
                return template
        return None

    def selected_template(self) -> PromptTemplate | None:
        """The working copy currently shown in the editor."""
        return self._template_by_id(self._current_template_id())

    # ------------------------------------------------------------------
    # Editor population
    # ------------------------------------------------------------------

    def _on_tree_selection(
        self, current: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None
    ) -> None:
        try:
            template_id = (
                current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
            )
            self._load_editor(self._template_by_id(template_id))
            self._update_buttons()
        except Exception as exc:  # noqa: BLE001 - a slot must never raise
            logger.exception("Failed to open a prompt template")
            self._service.emit_status(
                f"Could not open that template: {exc}", Severity.ERROR
            )

    def _load_editor(self, template: PromptTemplate | None) -> None:
        self._editor_stack.setCurrentIndex(1 if template is not None else 0)
        if template is None:
            self._preview_edit.setPlainText("")
            self._preview_counts.setText("")
            self._preview_source.setText("")
            self._unknown_label.setVisible(False)
            return

        self._loading = True
        try:
            self._name_edit.setText(template.name)
            self._kind_combo.setCurrentIndex(
                max(0, self._kind_combo.findData(template.kind.value))
            )
            self._vision_check.setChecked(template.requires_vision)
            self._json_check.setChecked(template.expects_json)
            self._system_edit.setPlainText(template.system_prompt)
            self._user_edit.setPlainText(template.user_prompt)
        finally:
            self._loading = False

        self._update_shadow_note(template)
        self._update_unknown_variables(template)
        self._refresh_preview()

    def _update_shadow_note(self, template: PromptTemplate) -> None:
        """Warn when an earlier template of the same kind wins.

        ``PromptLibrary.for_kind`` returns the first match, so a second
        template of the same kind is dead weight unless it is moved first.
        """
        same_kind = [t for t in self._templates if t.kind is template.kind]
        shadowed = bool(same_kind) and same_kind[0].id != template.id
        self._shadowed_badge.setVisible(shadowed)
        self._shadowed_note.setVisible(shadowed)
        if shadowed:
            self._shadowed_note.setText(
                f"'{same_kind[0].name}' comes first in this group, so it is the "
                f"template the AI panel runs for {template.kind.label}. Delete "
                "or re-kind that one to use this instead."
            )

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def _on_name_changed(self, text: str) -> None:
        if self._loading:
            return
        template = self.selected_template()
        if template is None:
            return
        try:
            name = text.strip()
            if not name:
                # Pydantic accepts an empty template name, but the tree would
                # then show a blank row; fall back to a visible placeholder.
                template.name = "Untitled"
            else:
                template.name = name
            item = self._tree.currentItem()
            if item is not None:
                item.setText(0, template.name)
            self._mark_dirty()
        except Exception:  # noqa: BLE001
            logger.exception("Could not rename a prompt template")

    def _on_kind_changed(self, _index: int) -> None:
        if self._loading:
            return
        template = self.selected_template()
        if template is None:
            return
        try:
            raw = self._kind_combo.currentData()
            kind = PromptKind(raw) if raw else PromptKind.CUSTOM
            if kind is template.kind:
                return
            template.kind = kind
            self._mark_dirty()
            self._reload_tree(select_id=template.id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not change a prompt template kind")
            self._service.emit_status(
                f"Could not change the template kind: {exc}", Severity.ERROR
            )

    def _on_flag_changed(self, _checked: bool) -> None:
        if self._loading:
            return
        template = self.selected_template()
        if template is None:
            return
        try:
            template.requires_vision = self._vision_check.isChecked()
            template.expects_json = self._json_check.isChecked()
            self._mark_dirty()
            self._preview_timer.start()
        except Exception:  # noqa: BLE001
            logger.exception("Could not update prompt template flags")

    def _on_prompt_text_changed(self) -> None:
        if self._loading:
            return
        template = self.selected_template()
        if template is None:
            return
        try:
            template.system_prompt = self._system_edit.toPlainText()
            template.user_prompt = self._user_edit.toPlainText()
            self._mark_dirty()
            self._update_unknown_variables(template)
            self._preview_timer.start()
        except Exception:  # noqa: BLE001
            logger.exception("Could not update prompt template text")

    def _on_editor_focused(self, editor: object) -> None:
        if isinstance(editor, _PromptEdit):
            self._active_editor = editor

    def _insert_variable(self, name: str) -> None:
        try:
            if self.selected_template() is None:
                return
            editor = self._active_editor
            if editor is None or not editor.isVisible():
                editor = self._user_edit
            editor.insert_variable(name)
        except Exception:  # noqa: BLE001
            logger.exception("Could not insert the variable %r", name)

    def _update_unknown_variables(self, template: PromptTemplate) -> None:
        unknown = template.unknown_variables()
        if not unknown:
            self._unknown_label.setVisible(False)
            return
        rendered = ", ".join("{{" + name + "}}" for name in unknown)
        self._unknown_label.setText(
            f"Unknown variable(s): {rendered} — nothing replaces these when the "
            "request is built, so they reach the model verbatim."
        )
        self._unknown_label.setVisible(True)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._footer_hint.setText("Unsaved changes.")

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------

    def _on_context_changed(self, *_args: Any) -> None:
        """The selected image/annotation/schema moved; re-render the preview."""
        try:
            self._preview_timer.start()
        except Exception:  # noqa: BLE001
            logger.exception("Could not schedule a prompt preview refresh")

    def _refresh_preview(self) -> None:
        template = self.selected_template()
        if template is None:
            return
        try:
            schema = self._service.schema
            record = self._service.current_image
            annotation = self._service.selected_annotation
            if record is None:
                record = sample_image_record(schema)
                annotation = record.annotations[0] if record.annotations else None
                source = (
                    "No image selected — previewing against representative "
                    "placeholder values."
                )
            elif annotation is not None:
                source = f"{record.file_name} · selected object"
            else:
                source = f"{record.file_name} · all {record.annotation_count} object(s)"

            variables = build_prompt_variables(
                schema, record, annotation, _PREVIEW_INSTRUCTION
            )
            system, user = template.render(variables)
        except Exception as exc:  # noqa: BLE001 - a broken preview must not close the dialog
            logger.exception("Could not render the prompt preview")
            self._preview_source.setText("Preview unavailable")
            self._preview_edit.setPlainText(
                f"The template could not be rendered:\n\n{exc}"
            )
            self._preview_counts.setText("")
            return

        body = (
            "===== SYSTEM =====\n"
            f"{system.strip() or '(empty)'}\n\n"
            "===== USER =====\n"
            f"{user.strip() or '(empty)'}\n"
        )
        self._preview_source.setText(source)
        self._preview_edit.setPlainText(body)

        total_characters = len(system) + len(user)
        estimated_tokens = _estimate_tokens(system + user)
        vision_note = (
            "image attached" if template.requires_vision else "text only"
        )
        self._preview_counts.setText(
            f"System {len(system):,} · User {len(user):,} · "
            f"{total_characters:,} characters ≈ {estimated_tokens:,} tokens "
            f"(rough estimate) · {vision_note}"
        )

    # ------------------------------------------------------------------
    # Template actions
    # ------------------------------------------------------------------

    def _on_new(self) -> None:
        try:
            kind = self._current_kind()
            template = PromptTemplate(
                kind=kind,
                name=self._unique_name(f"{kind.label} prompt"),
                system_prompt="",
                user_prompt="",
                requires_vision=kind
                in (PromptKind.FULL_IMAGE_ANALYSIS, PromptKind.SELECTED_OBJECT_ANALYSIS),
            )
            self._templates.append(template)
            self._mark_dirty()
            self._reload_tree(select_id=template.id)
            self._name_edit.setFocus()
            self._name_edit.selectAll()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not create a prompt template")
            self._service.emit_status(
                f"Could not create a template: {exc}", Severity.ERROR
            )

    def _on_duplicate(self) -> None:
        try:
            source = self.selected_template()
            if source is None:
                return
            clone = source.model_copy(deep=True)
            clone.id = new_id()
            clone.name = self._unique_name(f"{source.name} copy")
            self._templates.insert(self._templates.index(source) + 1, clone)
            self._mark_dirty()
            self._reload_tree(select_id=clone.id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not duplicate a prompt template")
            self._service.emit_status(
                f"Could not duplicate that template: {exc}", Severity.ERROR
            )

    def _on_delete(self) -> None:
        try:
            template = self.selected_template()
            if template is None:
                return
            same_kind = [t for t in self._templates if t.kind is template.kind]
            extra = ""
            if len(same_kind) == 1:
                extra = (
                    f"\n\nThis is the only {template.kind.label} template. Until "
                    "another one exists the AI panel falls back to the built-in "
                    "default for that action."
                )
            answer = QMessageBox.question(
                self,
                "Delete template",
                f"Delete '{template.name}'?\n\n"
                "Its system prompt and user prompt are removed from this "
                f"project when you save. This cannot be undone.{extra}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._templates.remove(template)
            self._removed_ids.append(template.id)
            self._mark_dirty()
            self._reload_tree()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not delete a prompt template")
            self._service.emit_status(
                f"Could not delete that template: {exc}", Severity.ERROR
            )

    def _on_reset(self) -> None:
        """Restore the built-in text for the selected template's kind."""
        try:
            template = self.selected_template()
            kind = template.kind if template is not None else self._current_kind()
            builtin = default_prompt_library().for_kind(kind)
            if builtin is None:
                QMessageBox.information(
                    self,
                    "No built-in default",
                    f"There is no built-in template for {kind.label}.",
                )
                return

            if template is None:
                builtin.id = new_id()
                builtin.name = self._unique_name(builtin.name)
                self._templates.append(builtin)
                self._mark_dirty()
                self._reload_tree(select_id=builtin.id)
                return

            answer = QMessageBox.question(
                self,
                "Reset to default",
                f"Replace '{template.name}' with the built-in "
                f"{kind.label} template?\n\n"
                "Its current name, system prompt, user prompt and both "
                "checkboxes are overwritten. Your edits to this template are "
                "lost.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

            template.name = builtin.name
            template.system_prompt = builtin.system_prompt
            template.user_prompt = builtin.user_prompt
            template.requires_vision = builtin.requires_vision
            template.expects_json = builtin.expects_json
            self._mark_dirty()
            self._reload_tree(select_id=template.id)
            self._load_editor(template)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not reset a prompt template")
            self._service.emit_status(
                f"Could not reset that template: {exc}", Severity.ERROR
            )

    def _unique_name(self, base: str) -> str:
        taken = {template.name for template in self._templates}
        if base not in taken:
            return base
        index = 2
        while f"{base} {index}" in taken:
            index += 1
        return f"{base} {index}"

    def _update_buttons(self) -> None:
        template = self.selected_template()
        has_template = template is not None
        self._duplicate_button.setEnabled(has_template)
        self._delete_button.setEnabled(has_template)
        self._reset_button.setEnabled(True)
        kind = template.kind if template is not None else self._current_kind()
        if has_template:
            self._reset_button.setToolTip(
                f"Replace this template with the built-in {kind.label} text."
            )
        else:
            self._reset_button.setToolTip(
                f"Recreate the built-in {kind.label} template."
            )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _on_save(self) -> None:
        try:
            library = self._service.project.prompts
            for removed_id in self._removed_ids:
                library.remove(removed_id)
            for template in self._templates:
                library.upsert(template)
            self._service.project.touch()

            self._removed_ids.clear()
            self._dirty = False
            self._footer_hint.setText("")

            self.promptsChanged.emit()
            self._service.emit_status(
                f"Saved {len(self._templates)} prompt template(s).", Severity.INFO
            )
            self.accept()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not save the prompt templates")
            QMessageBox.critical(
                self,
                "Could not save",
                f"The templates were not written to the project:\n\n{exc}",
            )

    def reject(self) -> None:  # noqa: D102 - Qt API
        try:
            if self._dirty:
                answer = QMessageBox.question(
                    self,
                    "Discard changes",
                    "Close without saving?\n\n"
                    "Every edit made here — new, renamed, reset and deleted "
                    "templates and their prompt text — is discarded.",
                    QMessageBox.StandardButton.Discard
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Discard:
                    return
        except Exception:  # noqa: BLE001
            logger.exception("Failed while closing the prompt manager")
        super().reject()

    def done(self, result: int) -> None:  # noqa: D102 - Qt API
        """Stop following the dataset before the dialog goes away.

        Callers keep the dialog parented to the main window and let it fall out
        of scope after ``exec()``, so the C++ object outlives its last Python
        reference. Left connected, every closed dialog would re-render its
        invisible preview — schema description, annotation JSON and all — on
        the GUI thread on every image the user navigates to afterwards.
        """
        try:
            self._disconnect_service_signals()
        except Exception:  # noqa: BLE001 - closing must never raise
            logger.exception("Failed to detach the prompt manager from the service")
        super().done(result)

    def _disconnect_service_signals(self) -> None:
        self._preview_timer.stop()
        service = self._service_signals_owner
        if service is None:
            return
        self._service_signals_owner = None
        for signal in (
            service.currentImageChanged,
            service.selectionChanged,
            service.schemaChanged,
        ):
            try:
                signal.disconnect(self._on_context_changed)
            except (TypeError, RuntimeError):
                # Already disconnected, or the service went away first.
                pass


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------


def edit_prompts(
    service: DatasetService,
    tokens: DesignTokens,
    parent: QWidget | None = None,
) -> bool:
    """Open the prompt manager modally. ``True`` when the user saved."""
    dialog = PromptManagerDialog(service, tokens, parent)
    try:
        return dialog.exec() == QDialog.DialogCode.Accepted
    finally:
        # A parented dialog outlives its last Python reference, so ask Qt to
        # reclaim the widget tree instead of leaving one behind per open.
        dialog.deleteLater()
