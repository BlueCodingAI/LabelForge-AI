"""Annotation inspector: object list, dynamic form and raw JSON editor.

Spec sections 13, 14, 16, 17, 18, 19, 40, 41, 69.

The form is generated entirely from the active :class:`DatasetSchema`. Fields
present in the data but absent from the schema are rendered too, in their own
section, so that imported data is always visible and editable even before the
user adopts it into the schema.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    ANNOTATION_ID_KEY,
    BBOX_KEY,
    METADATA_KEY,
    RESERVED_ANNOTATION_KEYS,
    AuthorKind,
    FieldType,
    ReviewState,
    Severity,
)
from app.models.annotation import Annotation, BBox
from app.models.dataset import ImageRecord
from app.models.schema import DatasetSchema, FieldDefinition, infer_field_type
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens, label_color
from app.ui.widgets.common import (
    Badge,
    Card,
    CollapsibleSection,
    EmptyState,
    IconButton,
    KeyValueRow,
    PanelHeader,
    SectionHeader,
    Separator,
    set_property,
)
from app.ui.widgets.field_editors import (
    BBoxFieldEditor,
    FieldEditor,
    FieldRow,
    MultilineFieldEditor,
    ObjectFieldEditor,
    create_field_editor,
)
from app.ui.widgets.json_editor import JsonEditorWidget
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["InspectorPanel", "ObjectListWidget", "AnnotationForm"]

#: QDialog result code meaning "the user pressed Delete field" -- distinct
#: from Accepted/Rejected so one dialog can carry three outcomes.
_DELETE_RESULT = 1001


#: Synthetic definition for the always-present bounding box. ``bbox`` is a
#: reserved key so it cannot be a schema field; the editor's emitted path is
#: overridden to the reserved name instead.
def _bbox_definition() -> FieldDefinition:
    return FieldDefinition(
        name="bounding_box",
        type=FieldType.BBOX,
        description="Pixel coordinates in the original image: x1, y1, x2, y2.",
    )


# ---------------------------------------------------------------------------
# Object list
# ---------------------------------------------------------------------------


class ObjectListWidget(QWidget):
    """The ``#1 ObjectTypeA  Genuine`` list from spec 13.

    Selection here and selection on the canvas are two views of one piece of
    state; both route through :class:`DatasetService`.
    """

    objectSelected = pyqtSignal(object)   # annotation_id | None
    addRequested = pyqtSignal()
    deleteRequested = pyqtSignal(str)
    duplicateRequested = pyqtSignal(str)
    contextMenuRequested = pyqtSignal(str, object)

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._suppress = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(8, 4, 6, 0)
        header.setSpacing(6)
        self._title = SectionHeader("Objects", self)
        header.addWidget(self._title)
        header.addStretch(1)

        self._add_button = IconButton("add", "Add object (draw on canvas with B)", self, size=14)
        self._add_button.clicked.connect(self.addRequested)
        header.addWidget(self._add_button)

        self._duplicate_button = IconButton("duplicate", "Duplicate selected (Ctrl+D)", self, size=14)
        self._duplicate_button.clicked.connect(self._on_duplicate)
        header.addWidget(self._duplicate_button)

        self._delete_button = IconButton("delete", "Delete selected (Del)", self, size=14)
        self._delete_button.clicked.connect(self._on_delete)
        header.addWidget(self._delete_button)
        layout.addLayout(header)

        self._list = QListWidget(self)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setAlternatingRowColors(True)
        self._list.setUniformItemSizes(False)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.setMinimumHeight(70)
        self._list.setMaximumHeight(200)
        self._list.currentItemChanged.connect(self._on_current_changed)
        self._list.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self._list)

        self._empty = QLabel("No objects on this image", self)
        self._empty.setProperty("role", "muted")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setContentsMargins(0, 12, 0, 12)
        layout.addWidget(self._empty)

        self._update_buttons()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    # -- content ------------------------------------------------------------

    def set_annotations(
        self, annotations: list[Annotation], schema: DatasetSchema, selected_id: str | None
    ) -> None:
        self._suppress = True
        try:
            self._list.clear()
            badge_fields = schema.badge_fields()
            for index, annotation in enumerate(annotations, start=1):
                item = QListWidgetItem(self._format_row(index, annotation, badge_fields))
                item.setData(Qt.ItemDataRole.UserRole, annotation.id)
                item.setToolTip(self._tooltip(annotation))
                color = label_color(annotation.display_label(schema.label_field))
                item.setIcon(icon("box", color=color, size=14))
                if annotation.provenance.is_ai_touched and not annotation.provenance.reviewed:
                    font = QFont(item.font())
                    font.setItalic(True)
                    item.setFont(font)
                self._list.addItem(item)
            self._select_id(selected_id)
        finally:
            self._suppress = False
        has_items = bool(annotations)
        self._list.setVisible(has_items)
        self._empty.setVisible(not has_items)
        self._title.setText(f"OBJECTS ({len(annotations)})" if annotations else "OBJECTS")
        self._update_buttons()

    def _format_row(
        self, index: int, annotation: Annotation, badge_fields: list[str]
    ) -> str:
        chips = annotation.summary_chips(badge_fields)
        primary = chips[0] if chips else "Unlabeled"
        rest = "  ·  ".join(chips[1:]) if len(chips) > 1 else ""
        marker = ""
        if annotation.review_state is ReviewState.APPROVED:
            marker = "  ✓"
        elif annotation.review_state is ReviewState.REJECTED:
            marker = "  ✕"
        elif annotation.provenance.is_ai_touched and not annotation.provenance.reviewed:
            marker = "  AI"
        return f"#{index}  {primary}{('   ' + rest) if rest else ''}{marker}"

    @staticmethod
    def _tooltip(annotation: Annotation) -> str:
        lines = [f"id: {annotation.id}"]
        if annotation.bbox is not None:
            lines.append(f"bbox: {annotation.bbox}")
            lines.append(f"size: {annotation.bbox.width:.0f} × {annotation.bbox.height:.0f}")
        lines.append(f"review: {annotation.review_state.label}")
        lines.append(f"author: {annotation.provenance.last_modified_by.label}")
        return "\n".join(lines)

    def select(self, annotation_id: str | None) -> None:
        self._suppress = True
        try:
            self._select_id(annotation_id)
        finally:
            self._suppress = False
        self._update_buttons()

    def _select_id(self, annotation_id: str | None) -> None:
        if annotation_id is None:
            self._list.setCurrentItem(None)
            self._list.clearSelection()
            return
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == annotation_id:
                self._list.setCurrentItem(item)
                self._list.scrollToItem(item)
                return
        self._list.setCurrentItem(None)

    def current_id(self) -> str | None:
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    # -- events -------------------------------------------------------------

    def _on_current_changed(self, current: QListWidgetItem | None, _previous) -> None:
        self._update_buttons()
        if self._suppress:
            return
        self.objectSelected.emit(
            current.data(Qt.ItemDataRole.UserRole) if current else None
        )

    def _on_delete(self) -> None:
        current = self.current_id()
        if current:
            self.deleteRequested.emit(current)

    def _on_duplicate(self) -> None:
        current = self.current_id()
        if current:
            self.duplicateRequested.emit(current)

    def _on_context_menu(self, position) -> None:
        item = self._list.itemAt(position)
        if item is None:
            return
        annotation_id = item.data(Qt.ItemDataRole.UserRole)
        self.contextMenuRequested.emit(annotation_id, self._list.mapToGlobal(position))

    def _update_buttons(self) -> None:
        has_selection = self.current_id() is not None
        self._delete_button.setEnabled(has_selection)
        self._duplicate_button.setEnabled(has_selection)


# ---------------------------------------------------------------------------
# Annotation form
# ---------------------------------------------------------------------------


class AnnotationForm(QWidget):
    """Schema-driven editor for a single annotation."""

    fieldEdited = pyqtSignal(str, object)   # path, value
    bboxEdited = pyqtSignal(object)         # BBox
    fieldCleared = pyqtSignal(str)
    reviewStateChanged = pyqtSignal(object)  # ReviewState
    aiActionRequested = pyqtSignal(str)      # "improve" | "regenerate" | "summarize"
    adoptFieldRequested = pyqtSignal(str)    # unknown field name -> add to schema
    addFieldRequested = pyqtSignal()         # create a brand-new schema field
    editFieldRequested = pyqtSignal(str)     # edit this field's definition
    manageSchemaRequested = pyqtSignal()     # open the full Schema Manager

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._schema: DatasetSchema | None = None
        self._annotation: Annotation | None = None
        self._image: ImageRecord | None = None
        self._rows: dict[str, FieldRow] = {}
        self._editors: dict[str, FieldEditor] = {}
        self._bbox_editor: BBoxFieldEditor | None = None
        self._unknown_section: CollapsibleSection | None = None
        self._built_signature: tuple[Any, ...] | None = None
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._provenance = QLabel("", self)
        self._provenance.setObjectName("ProvenanceBanner")
        self._provenance.setVisible(False)
        self._provenance.setWordWrap(True)
        outer.addWidget(self._provenance)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll, 1)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(10, 8, 10, 12)
        self._content_layout.setSpacing(10)
        self._content_layout.addStretch(1)
        self._scroll.setWidget(self._content)

        self._review_bar = self._build_review_bar()
        outer.addWidget(self._review_bar)

    # -- review bar ---------------------------------------------------------

    def _build_review_bar(self) -> QWidget:
        bar = QWidget(self)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(6)

        caption = QLabel("Review", bar)
        caption.setProperty("role", "muted")
        layout.addWidget(caption)
        layout.addStretch(1)

        # Order matches the 1 / 2 / 3 shortcuts from spec 41.
        self._review_buttons: dict[ReviewState, QPushButton] = {}
        for state, text, tooltip, variant in (
            (ReviewState.APPROVED, "Approve", "Approve this object (1)", "primary"),
            (ReviewState.UNREVIEWED, "Needs review", "Flag for a second look (2)", ""),
            (ReviewState.REJECTED, "Reject", "Reject this object (3)", "danger"),
        ):
            button = QPushButton(text, bar)
            if variant:
                button.setProperty("variant", variant)
            button.setToolTip(tooltip)
            button.setCheckable(True)
            button.clicked.connect(
                lambda _checked=False, s=state: self.reviewStateChanged.emit(s)
            )
            self._review_buttons[state] = button
            layout.addWidget(button)
        return bar

    # -- state --------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def clear(self) -> None:
        self._annotation = None
        self._built_signature = None
        self._clear_rows()
        self._provenance.setVisible(False)
        self._review_bar.setVisible(False)

    def set_annotation(
        self,
        annotation: Annotation | None,
        schema: DatasetSchema,
        image: ImageRecord | None,
    ) -> None:
        """Load an annotation, rebuilding widgets only when the shape changed.

        Rebuilding on every keystroke-triggered refresh would steal focus and
        reset the caret, so the widget set is keyed by a signature of the
        schema plus the annotation's own key set.
        """
        self._schema = schema
        self._image = image
        self._annotation = annotation

        if annotation is None:
            self.clear()
            return

        signature = self._signature(annotation, schema)
        if signature != self._built_signature:
            self._rebuild(annotation, schema)
            self._built_signature = signature
        self._load_values(annotation)
        self._update_provenance(annotation)
        self._update_review_buttons(annotation)
        self._review_bar.setVisible(True)

    @staticmethod
    def _signature(annotation: Annotation, schema: DatasetSchema) -> tuple[Any, ...]:
        schema_part = tuple(
            (
                f.name,
                f.type.value,
                tuple(f.options),
                f.required,
                f.widget.value,
                tuple((c.name, c.type.value, c.widget.value) for c in f.children),
            )
            for f in schema.fields
        )
        unknown = tuple(
            sorted(
                key
                for key in annotation.fields
                if key not in schema.field_names and key not in RESERVED_ANNOTATION_KEYS
            )
        )
        return (schema_part, unknown, annotation.bbox is not None)

    # -- building -----------------------------------------------------------

    def _clear_rows(self) -> None:
        self._rows.clear()
        self._editors.clear()
        self._bbox_editor = None
        self._unknown_section = None
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            widget = item.widget() if item else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild(self, annotation: Annotation, schema: DatasetSchema) -> None:
        self._clear_rows()

        # -- identity ------------------------------------------------------
        identity = Card(self._content, margins=(10, 8, 10, 8), spacing=4)
        identity.add(SectionHeader("Object", identity))
        self._id_row = KeyValueRow("Object ID", annotation.id, identity, key_width=76)
        identity.add(self._id_row)
        self._author_row = KeyValueRow("Author", "", identity, key_width=76)
        identity.add(self._author_row)
        self._content_layout.addWidget(identity)

        # -- bounding box --------------------------------------------------
        if annotation.bbox is not None:
            bbox_card = Card(self._content, margins=(10, 8, 10, 8), spacing=6)
            bbox_card.add(SectionHeader("Bounding Box", bbox_card))
            editor = BBoxFieldEditor(_bbox_definition(), bbox_card)
            editor.set_path(BBOX_KEY)
            if self._image is not None and self._image.has_dimensions:
                editor.set_image_size(self._image.width, self._image.height)
            editor.bboxEdited.connect(self._on_bbox_edited)
            self._bbox_editor = editor
            bbox_card.add(editor)
            self._content_layout.addWidget(bbox_card)

        # -- schema fields --------------------------------------------------
        fields_card = Card(self._content, margins=(10, 8, 10, 8), spacing=10)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        header.addWidget(SectionHeader("Fields", fields_card))
        header.addStretch(1)

        manage = IconButton(
            "schema", "Open the Dataset Schema Manager", fields_card, size=13
        )
        manage.clicked.connect(lambda: self.manageSchemaRequested.emit())
        header.addWidget(manage)

        add_field = IconButton(
            "add", "Add a new field to the dataset schema", fields_card, size=13
        )
        add_field.clicked.connect(lambda: self.addFieldRequested.emit())
        header.addWidget(add_field)
        fields_card.add_layout(header)

        if schema.fields:
            for definition in schema.fields:
                if definition.type is FieldType.BBOX:
                    continue
                row = self._add_field_row(definition, fields_card.body(), fields_card)
                # Every schema field can be renamed, retyped or removed from
                # here; the gear opens the field editor for that one field.
                row.set_field_editable(True)
                row.menu_button.clicked.connect(
                    lambda _c=False, n=definition.name: self.editFieldRequested.emit(n)
                )
        else:
            empty = QLabel(
                "This schema has no fields yet. Use ＋ to add one.", fields_card
            )
            empty.setProperty("role", "muted")
            empty.setWordWrap(True)
            fields_card.add(empty)

        self._content_layout.addWidget(fields_card)

        # -- unknown fields -------------------------------------------------
        unknown_names = [
            key
            for key in annotation.fields
            if key not in schema.field_names and key not in RESERVED_ANNOTATION_KEYS
        ]
        if unknown_names:
            section = CollapsibleSection(
                f"Additional fields ({len(unknown_names)})", self._content, expanded=True
            )
            hint = QLabel(
                "These fields are in the data but not in the schema. They are "
                "preserved on export. Use the ⊕ button to adopt one into the schema.",
                section,
            )
            hint.setProperty("role", "muted")
            hint.setWordWrap(True)
            section.add(hint)
            for name in unknown_names:
                inferred_type, options = infer_field_type(
                    [annotation.get_field(name)], key=name
                )
                definition = FieldDefinition(
                    name=name if _valid_name(name) else "unnamed",
                    type=inferred_type,
                    options=options,
                    description="Not in the current schema.",
                )
                row = self._add_field_row(definition, section.body(), section, path=name)
                adopt = IconButton("add", f"Add '{name}' to the dataset schema", row, size=12)
                adopt.clicked.connect(lambda _c=False, n=name: self.adoptFieldRequested.emit(n))
                row.layout().itemAt(0).layout().insertWidget(2, adopt)
            self._unknown_section = section
            self._content_layout.addWidget(section)

        self._content_layout.addStretch(1)

    def _add_field_row(
        self,
        definition: FieldDefinition,
        layout,
        parent: QWidget,
        *,
        path: str | None = None,
    ) -> FieldRow:
        editor = create_field_editor(definition, parent)
        effective_path = path or definition.name
        editor.set_path(effective_path)
        editor.valueEdited.connect(self._on_field_edited)

        if isinstance(editor, ObjectFieldEditor):
            editor.keyRemoved.connect(lambda p, k: None)  # handled via valueEdited

        row = FieldRow(definition, editor, parent)
        if not definition.required:
            row.set_clearable(True)
            row.clear_button.clicked.connect(
                lambda _c=False, p=effective_path: self.fieldCleared.emit(p)
            )

        if isinstance(editor, MultilineFieldEditor):
            self._attach_text_actions(editor)

        layout.addWidget(row)
        self._rows[effective_path] = row
        self._editors[effective_path] = editor
        return row

    def _attach_text_actions(self, editor: MultilineFieldEditor) -> None:
        """Regenerate / Improve / Summarize buttons (spec 17)."""
        for action, label, tooltip in (
            ("regenerate", "Regenerate", "Ask the model to write this text from scratch"),
            ("improve", "Improve", "Ask the model to tighten the existing wording"),
            ("summarize", "Summarize", "Ask the model to shorten this text"),
        ):
            button = QPushButton(label, editor)
            button.setProperty("variant", "ghost")
            button.setToolTip(tooltip + " (previewed before it is applied)")
            button.clicked.connect(lambda _c=False, a=action: self.aiActionRequested.emit(a))
            editor.add_action(button)

    # -- loading ------------------------------------------------------------

    def _load_values(self, annotation: Annotation) -> None:
        self._loading = True
        try:
            if self._bbox_editor is not None and annotation.bbox is not None:
                if self._image is not None and self._image.has_dimensions:
                    self._bbox_editor.set_image_size(self._image.width, self._image.height)
                self._bbox_editor.set_value(annotation.bbox.to_list())

            focused = self.focusWidget()
            for path, editor in self._editors.items():
                # Never overwrite the field the user is currently typing into.
                if focused is not None and editor.isAncestorOf(focused):
                    continue
                editor.set_value(annotation.get_field(path))

            self._update_field_indicators(annotation)
            self._id_row.set_value(annotation.id)
            self._author_row.set_value(
                f"{annotation.provenance.last_modified_by.label}"
                + (f" · {annotation.provenance.ai_model}" if annotation.provenance.ai_model else "")
            )
        finally:
            self._loading = False

    def _update_field_indicators(self, annotation: Annotation) -> None:
        if self._schema is None:
            return
        for path, row in self._rows.items():
            definition = self._schema.get(path)
            if definition is None:
                row.set_indicator("not in schema", "warning")
                row.set_problem("")
                continue
            value = annotation.get_field(path)
            problems = definition.issues_for(value)
            row.set_problem(problems[0] if problems else "")
            if definition.required and (value is None or value == ""):
                row.set_indicator("required", "danger")
            else:
                row.set_indicator("", "neutral")

    def _update_provenance(self, annotation: Annotation) -> None:
        """The banner that keeps a suggestion from reading as ground truth."""
        provenance = annotation.provenance
        if provenance.is_ai_touched and not provenance.reviewed:
            model = provenance.ai_model or "model"
            self._provenance.setText(f"  MODEL SUGGESTION — generated by {model}, not yet verified")
            set_property(self._provenance, "tone", "ai")
            self._provenance.setVisible(True)
        elif provenance.reviewed:
            self._provenance.setText("  HUMAN VERIFIED")
            set_property(self._provenance, "tone", "human")
            self._provenance.setVisible(True)
        elif provenance.last_modified_by is AuthorKind.AI_THEN_HUMAN:
            self._provenance.setText("  AI SUGGESTED · HUMAN EDITED")
            set_property(self._provenance, "tone", "human")
            self._provenance.setVisible(True)
        else:
            self._provenance.setVisible(False)

    def _update_review_buttons(self, annotation: Annotation) -> None:
        for state, button in self._review_buttons.items():
            with QSignalBlocker(button):
                button.setChecked(annotation.review_state is state)

    # -- events -------------------------------------------------------------

    def _on_field_edited(self, path: str, value: Any) -> None:
        if not self._loading:
            self.fieldEdited.emit(path, value)

    def _on_bbox_edited(self, coords: list[float]) -> None:
        if self._loading or len(coords) != 4:
            return
        try:
            self.bboxEdited.emit(BBox.from_sequence(coords))
        except ValueError:
            logger.debug("ignoring invalid bbox from inspector: %r", coords)

    def flush_pending_edits(self) -> None:
        """Commit debounced text edits before navigation or save."""
        for editor in self._editors.values():
            if isinstance(editor, MultilineFieldEditor):
                editor.flush()


def _valid_name(name: str) -> bool:
    from app.models.schema import is_valid_field_name

    return is_valid_field_name(name)


# ---------------------------------------------------------------------------
# New-object defaults
# ---------------------------------------------------------------------------


class NewObjectDefaultsForm(QWidget):
    """Pre-set the field values that the *next* drawn box will carry.

    Without this, every new box starts on the schema's defaults and has to be
    corrected by hand. When a run of boxes shares most of its metadata --
    which is the normal case -- setting the values once here turns each new
    annotation into a single drag.
    """

    def __init__(
        self,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tokens = tokens
        self._editors: dict[str, FieldEditor] = {}
        self._rows: dict[str, FieldRow] = {}
        self._built_signature: tuple[Any, ...] | None = None
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._banner = QLabel("", self)
        self._banner.setObjectName("ProvenanceBanner")
        self._banner.setWordWrap(True)
        outer.addWidget(self._banner)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll, 1)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(10, 8, 10, 12)
        self._content_layout.setSpacing(10)
        self._scroll.setWidget(self._content)

        footer = QWidget(self)
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(10, 6, 10, 8)
        footer_layout.setSpacing(6)

        self._copy_button = QPushButton("Copy from selected", footer)
        self._copy_button.setIcon(icon("copy", size=13))
        self._copy_button.setToolTip(
            "Take the values from the currently selected object and use them "
            "for the next boxes you draw."
        )
        self._copy_button.clicked.connect(self._copy_from_selection)
        footer_layout.addWidget(self._copy_button)

        self._clear_button = QPushButton("Clear all", footer)
        self._clear_button.setIcon(icon("refresh", size=13))
        self._clear_button.setToolTip("Fall back to the schema's own defaults.")
        self._clear_button.clicked.connect(service.clear_new_annotation_defaults)
        footer_layout.addWidget(self._clear_button)
        footer_layout.addStretch(1)
        outer.addWidget(footer)

        service.newAnnotationDefaultsChanged.connect(lambda _d: self.reload())
        service.schemaChanged.connect(lambda _s: self.rebuild())
        service.selectionChanged.connect(lambda _a: self._update_buttons())

    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def rebuild(self) -> None:
        """Regenerate the form from the schema, then load current defaults."""
        schema = self._service.schema
        signature = tuple(
            (f.name, f.type.value, tuple(f.options), f.widget.value)
            for f in schema.fields
        )
        if signature != self._built_signature:
            self._build(schema)
            self._built_signature = signature
        self.reload()

    def _build(self, schema: DatasetSchema) -> None:
        self._editors.clear()
        self._rows.clear()
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            widget = item.widget() if item else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        card = Card(self._content, margins=(10, 8, 10, 8), spacing=10)
        card.add(SectionHeader("Values for new objects", card))

        explanation = QLabel(
            "These are applied to every box you draw from now on. Leave a field "
            "blank to use the schema's own default. Nothing here changes any "
            "object that already exists.",
            card,
        )
        explanation.setProperty("role", "muted")
        explanation.setWordWrap(True)
        card.add(explanation)

        if not schema.fields:
            empty = QLabel("This schema has no fields yet.", card)
            empty.setProperty("role", "muted")
            card.add(empty)
        for definition in schema.fields:
            if definition.type is FieldType.BBOX:
                continue
            editor = create_field_editor(definition, card)
            editor.set_path(definition.name)
            editor.valueEdited.connect(self._on_edited)
            row = FieldRow(definition, editor, card)
            row.set_clearable(True)
            row.clear_button.setToolTip(
                f"Stop pre-setting '{definition.name}' for new objects"
            )
            row.clear_button.clicked.connect(
                lambda _c=False, n=definition.name: self._service.set_new_annotation_default(
                    n, None
                )
            )
            card.add(row)
            self._editors[definition.name] = editor
            self._rows[definition.name] = row

        self._content_layout.addWidget(card)
        self._content_layout.addStretch(1)

    def reload(self) -> None:
        defaults = self._service.new_annotation_defaults
        self._loading = True
        try:
            for name, editor in self._editors.items():
                if name in defaults:
                    editor.set_value(defaults[name])
                else:
                    definition = self._service.schema.get(name)
                    editor.set_value(definition.default_value() if definition else None)
                row = self._rows.get(name)
                if row is not None:
                    row.set_indicator("preset" if name in defaults else "", "info")
        finally:
            self._loading = False

        count = len(defaults)
        if count:
            self._banner.setText(
                f"  NEW OBJECT DEFAULTS — {count} field(s) pre-set for the next box"
            )
            set_property(self._banner, "tone", "human")
        else:
            self._banner.setText("  NEW OBJECT DEFAULTS — using the schema's defaults")
            set_property(self._banner, "tone", "")
        self._update_buttons()

    def _update_buttons(self) -> None:
        self._copy_button.setEnabled(self._service.selected_annotation is not None)
        self._clear_button.setEnabled(bool(self._service.new_annotation_defaults))

    def _on_edited(self, path: str, value: Any) -> None:
        if not self._loading:
            self._service.set_new_annotation_default(path, value)

    def _copy_from_selection(self) -> None:
        annotation_id = self._service.selected_annotation_id
        if not annotation_id:
            return
        copied = self._service.adopt_defaults_from(annotation_id)
        self._service.emit_status(
            f"Copied {copied} value(s) — new boxes will use them"
            if copied
            else "That object has no values to copy"
        )


# ---------------------------------------------------------------------------
# Inspector panel
# ---------------------------------------------------------------------------


class InspectorPanel(QWidget):
    """Right-hand dock: object list on top, form/JSON tabs below."""

    aiActionRequested = pyqtSignal(str, object)  # action, annotation_id | None
    objectContextMenuRequested = pyqtSignal(str, object)
    manageSchemaRequested = pyqtSignal()

    def __init__(
        self,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self._service = service
        self._tokens = tokens
        self._current_image: ImageRecord | None = None
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._header = PanelHeader("Annotation Inspector", self, icon_name="form")
        layout.addWidget(self._header)

        self._splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._splitter.setChildrenCollapsible(False)

        self._object_list = ObjectListWidget(tokens, self._splitter)
        self._splitter.addWidget(self._object_list)

        self._tabs = QTabWidget(self._splitter)
        self._tabs.setDocumentMode(True)

        # The Form tab shows the selected object's fields, or -- when nothing
        # is selected -- the values that the next drawn box will inherit.
        self._form_stack = QStackedWidget(self._tabs)
        self._form = AnnotationForm(tokens, self._form_stack)
        self._form_stack.addWidget(self._form)
        self._defaults_form = NewObjectDefaultsForm(service, tokens, self._form_stack)
        self._form_stack.addWidget(self._defaults_form)
        self._tabs.addTab(self._form_stack, icon("form", size=14), "Form")

        self._json_editor = JsonEditorWidget(self._tabs)
        self._tabs.addTab(self._json_editor, icon("code", size=14), "JSON")

        self._image_tab = _ImageMetadataTab(service, tokens, self._tabs)
        self._tabs.addTab(self._image_tab, icon("image", size=14), "Image")

        self._splitter.addWidget(self._tabs)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setSizes([150, 600])
        layout.addWidget(self._splitter, 1)

        self._empty = EmptyState(
            "No image selected",
            self,
            icon_name="image",
            hint="Import a folder or pick an image from the browser.",
        )
        layout.addWidget(self._empty)
        self._empty.setVisible(False)

        self._wire()
        # Adopt whatever the service already holds. Without this a panel
        # constructed after a project is loaded stays blank until the user
        # happens to navigate.
        self._on_image_changed(self._service.current_image, self._service.current_index)

    # -- wiring -------------------------------------------------------------

    def _wire(self) -> None:
        service = self._service
        service.currentImageChanged.connect(self._on_image_changed)
        service.annotationsChanged.connect(self._on_annotations_changed)
        service.annotationUpdated.connect(self._on_annotation_updated)
        service.selectionChanged.connect(self._on_selection_changed)
        service.schemaChanged.connect(self._on_schema_changed)

        self._object_list.objectSelected.connect(service.select_annotation)
        self._object_list.addRequested.connect(self._on_add_object)
        self._object_list.deleteRequested.connect(self._on_delete_object)
        self._object_list.duplicateRequested.connect(service.duplicate_annotation)
        self._object_list.contextMenuRequested.connect(self.objectContextMenuRequested)

        self._form.fieldEdited.connect(self._on_field_edited)
        self._form.bboxEdited.connect(self._on_bbox_edited)
        self._form.fieldCleared.connect(self._on_field_cleared)
        self._form.reviewStateChanged.connect(self._on_review_state)
        self._form.aiActionRequested.connect(self._on_ai_action)
        self._form.adoptFieldRequested.connect(self._on_adopt_field)
        self._form.addFieldRequested.connect(self.add_field)
        self._form.editFieldRequested.connect(self.edit_field)
        self._form.manageSchemaRequested.connect(self.manageSchemaRequested)

        self._json_editor.applied.connect(self._on_json_applied)
        self._tabs.currentChanged.connect(self._on_tab_changed)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._object_list.set_tokens(tokens)
        self._form.set_tokens(tokens)
        self._defaults_form.set_tokens(tokens)
        self._image_tab.set_tokens(tokens)
        self._json_editor.set_tokens(tokens)

    def set_mono_font(self, font: QFont) -> None:
        self._json_editor.set_tokens(self._tokens, font)

    # -- refresh ------------------------------------------------------------

    def _on_image_changed(self, record: ImageRecord | None, _index: int) -> None:
        self._current_image = record
        self._empty.setVisible(record is None)
        self._splitter.setVisible(record is not None)
        if record is None:
            self._object_list.set_annotations([], self._service.schema, None)
            self._form.clear()
            self._json_editor.set_value([])
            return
        self._header.set_title(f"Inspector · {record.file_name}")
        self._image_tab.set_image(record)
        self._refresh_objects()
        # Navigating clears the selection, so the Form tab has to swap to the
        # new-object defaults rather than keeping the previous object's fields.
        self._refresh_form()
        self._refresh_json()

    def _on_annotations_changed(self, image_id: str) -> None:
        if self._current_image and image_id == self._current_image.id:
            self._refresh_objects()
            self._refresh_json()

    def _on_annotation_updated(self, image_id: str, annotation_id: str) -> None:
        if not self._current_image or image_id != self._current_image.id:
            return
        self._refresh_objects()
        if annotation_id == self._service.selected_annotation_id:
            self._refresh_form()
        if self._tabs.currentIndex() == 1:
            self._refresh_json()

    def _on_selection_changed(self, annotation_id: object) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._object_list.select(annotation_id if isinstance(annotation_id, str) else None)
        finally:
            self._syncing = False
        self._refresh_form()

    def _on_schema_changed(self, _schema: DatasetSchema) -> None:
        self._refresh_objects()
        self._refresh_form()

    def _refresh_objects(self) -> None:
        record = self._current_image
        annotations = record.annotations if record else []
        self._syncing = True
        try:
            self._object_list.set_annotations(
                annotations, self._service.schema, self._service.selected_annotation_id
            )
        finally:
            self._syncing = False

    def _refresh_form(self) -> None:
        annotation = self._service.selected_annotation
        if annotation is None:
            self._defaults_form.rebuild()
            self._form_stack.setCurrentWidget(self._defaults_form)
            self._tabs.setTabText(0, "Defaults")
            self._tabs.setTabToolTip(
                0, "No object selected — set the values new boxes will start with"
            )
            return
        self._form.set_annotation(annotation, self._service.schema, self._current_image)
        self._form_stack.setCurrentWidget(self._form)
        self._tabs.setTabText(0, "Form")
        self._tabs.setTabToolTip(0, "Fields of the selected object")

    def _refresh_json(self) -> None:
        record = self._current_image
        if record is None:
            self._json_editor.set_value([])
            return
        self._json_editor.set_value(record.to_annotation_records(include_metadata=False))

    def _on_tab_changed(self, index: int) -> None:
        if index == 1:
            self._form.flush_pending_edits()
            self._refresh_json()

    # -- edits --------------------------------------------------------------

    def _on_field_edited(self, path: str, value: Any) -> None:
        annotation_id = self._service.selected_annotation_id
        if annotation_id:
            self._service.set_field(annotation_id, path, value)

    def _on_field_cleared(self, path: str) -> None:
        annotation_id = self._service.selected_annotation_id
        if annotation_id:
            self._service.set_field(annotation_id, path, None, mergeable=False)

    def _on_bbox_edited(self, bbox: BBox) -> None:
        annotation_id = self._service.selected_annotation_id
        if annotation_id:
            self._service.set_bbox(annotation_id, bbox, mergeable=True)

    def _on_review_state(self, state: ReviewState) -> None:
        annotation_id = self._service.selected_annotation_id
        if annotation_id:
            self._service.set_annotation_review_state(annotation_id, state)

    def _on_ai_action(self, action: str) -> None:
        self.aiActionRequested.emit(action, self._service.selected_annotation_id)

    def _on_adopt_field(self, name: str) -> None:
        record = self._current_image
        if record is None:
            return
        values = [
            a.get_field(name) for a in record.annotations if a.has_field(name)
        ]
        field_type, options = infer_field_type(values, key=name)
        try:
            definition = FieldDefinition(name=name, type=field_type, options=options)
        except ValueError as exc:
            self._service.emit_status(f"Cannot adopt '{name}': {exc}")
            return
        if self._service.add_schema_fields([definition]):
            self._service.emit_status(f"Added '{name}' to the schema")

    # ------------------------------------------------------------------
    # Schema editing from the inspector
    # ------------------------------------------------------------------

    def _collect_field_values(self, name: str) -> list[str]:
        """Distinct values this field already holds across the dataset.

        Backs the field editor's "Collect from data" button, which is the
        fastest way to turn a freshly imported text field into a proper choice
        list without typing the vocabulary out by hand.
        """
        found: list[str] = []
        seen: set[str] = set()
        for record in self._service.dataset.images:
            for annotation in record.annotations:
                value = annotation.get_field(name)
                if value is None or isinstance(value, (dict, list)):
                    continue
                text = str(value).strip()
                if text and text not in seen:
                    seen.add(text)
                    found.append(text)
        return sorted(found)

    def add_field(self) -> None:
        """Create a new schema field from the inspector."""
        from app.ui.dialogs.field_editor_dialog import edit_field_definition

        result = edit_field_definition(
            None,
            self._tokens,
            self,
            existing_names=self._service.schema.field_names,
            collect_values=self._collect_field_values,
        )
        if result is None:
            return
        definition, _ = result
        schema = self._service.schema.model_copy(deep=True)
        try:
            schema.add_field(definition)
        except ValueError as exc:
            self._service.emit_status(str(exc), severity=Severity.ERROR)
            return
        self._service.apply_schema(schema)
        self._service.emit_status(f"Added field '{definition.name}'")

    def edit_field(self, name: str) -> None:
        """Rename / retype / restyle / delete one field, with impact warnings."""
        from PyQt6.QtWidgets import QDialog, QMessageBox

        from app.ui.dialogs.field_editor_dialog import FieldEditorDialog

        schema = self._service.schema
        definition = schema.get(name)
        if definition is None:
            return

        dialog = FieldEditorDialog(
            definition,
            self._tokens,
            self,
            existing_names=schema.field_names,
            collect_values=self._collect_field_values,
        )
        # A delete affordance belongs on the same dialog as the edit.
        delete_button = QPushButton("Delete field…", dialog)
        delete_button.setProperty("variant", "danger")
        delete_button.clicked.connect(
            lambda: (dialog.done(_DELETE_RESULT))
        )
        dialog.layout().addWidget(delete_button)

        outcome = dialog.exec()
        if outcome == _DELETE_RESULT:
            self.delete_field(name)
            return
        if outcome != QDialog.DialogCode.Accepted:
            return

        updated = dialog.definition()
        renamed = updated.name != name
        retyped = updated.type is not definition.type

        if retyped:
            impact = self._service.schema_change_impact(name, "Change type")
            if impact.affected_annotations and not self._confirm_impact(
                "Change field type",
                f"Changing '{name}' from {definition.type.label} to "
                f"{updated.type.label} may not fit the values already stored.",
                impact,
            ):
                return

        new_schema = schema.model_copy(deep=True)
        new_schema.replace_field(name, updated)
        self._service.apply_schema(
            new_schema, field_migrations={name: updated.name} if renamed else None
        )
        if renamed:
            self._service.emit_status(f"Renamed '{name}' to '{updated.name}'")
        else:
            self._service.emit_status(f"Updated field '{updated.name}'")

    def delete_field(self, name: str) -> None:
        """Remove a field from the schema, after showing what it would cost."""
        impact = self._service.schema_change_impact(name, "Delete")
        if impact.affected_annotations and not self._confirm_impact(
            "Delete field",
            f"Delete the field '{name}' from the schema?",
            impact,
        ):
            return
        schema = self._service.schema.model_copy(deep=True)
        if not schema.remove_field(name):
            return
        self._service.apply_schema(schema, removed_fields=[name])
        self._service.emit_status(f"Deleted field '{name}' (Ctrl+Z to undo)")

    def _confirm_impact(self, title: str, message: str, impact: Any) -> bool:
        from PyQt6.QtWidgets import QMessageBox

        samples = ""
        if impact.sample_values:
            samples = "\n\nExample values that would be affected:\n" + "\n".join(
                f"  • {value}" for value in impact.sample_values
            )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(message)
        box.setInformativeText(
            f"{impact.describe()}\n\nThis can be undone with Ctrl+Z.{samples}"
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return box.exec() == QMessageBox.StandardButton.Yes

    def _on_add_object(self) -> None:
        record = self._current_image
        if record is None:
            return
        # A button-created box lands in the middle at a workable size; the user
        # then drags it. Drawing directly with the B tool is the other path.
        width = record.width or 640
        height = record.height or 480
        size_x, size_y = width * 0.25, height * 0.25
        bbox = BBox(
            x1=(width - size_x) / 2,
            y1=(height - size_y) / 2,
            x2=(width + size_x) / 2,
            y2=(height + size_y) / 2,
        )
        self._service.create_annotation(bbox)

    def _on_delete_object(self, annotation_id: str) -> None:
        self._service.delete_annotation(annotation_id)

    def _on_json_applied(self, value: Any) -> None:
        """Apply a hand-edited JSON document back onto the image."""
        record = self._current_image
        if record is None:
            return
        records = value if isinstance(value, list) else [value]
        if not all(isinstance(item, dict) for item in records):
            self._service.emit_status(
                "JSON must be an array of annotation objects", severity=Severity.ERROR
            )
            return
        annotations: list[Annotation] = []
        for index, item in enumerate(records):
            try:
                annotations.append(Annotation.from_record(item))
            except Exception as exc:  # noqa: BLE001 - report, do not crash
                self._service.emit_status(
                    f"Object #{index + 1} is not a valid annotation: {exc}",
                    severity=Severity.ERROR,
                )
                return
        # Preserve provenance for objects the user did not structurally change.
        existing = {a.id: a for a in record.annotations}
        for annotation in annotations:
            previous = existing.get(annotation.id)
            if previous is not None:
                annotation.provenance = previous.provenance.model_copy(deep=True)
                annotation.review_state = previous.review_state
            annotation.provenance.mark_human_edit()
        self._service.replace_annotations(annotations, text="Edit JSON")
        self._service.emit_status(f"Applied JSON · {len(annotations)} object(s)")

    def flush_pending_edits(self) -> None:
        self._form.flush_pending_edits()


class _ImageMetadataTab(QWidget):
    """Image-level metadata, tags and file facts."""

    def __init__(
        self, service: DatasetService, tokens: DesignTokens, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tokens = tokens
        self._record: ImageRecord | None = None

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        content = QWidget()
        self._layout = QVBoxLayout(content)
        self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.setSpacing(10)
        scroll.setWidget(content)

        info = Card(content, margins=(10, 8, 10, 8), spacing=4)
        info.add(SectionHeader("File", info))
        self._rows = {
            key: KeyValueRow(label, "—", info, key_width=92)
            for key, label in (
                ("name", "Filename"),
                ("path", "Path"),
                ("size", "Dimensions"),
                ("objects", "Objects"),
                ("status", "Status"),
                ("hash", "SHA-256"),
            )
        }
        for row in self._rows.values():
            info.add(row)
        self._layout.addWidget(info)

        tags_card = Card(content, margins=(10, 8, 10, 8), spacing=6)
        tags_card.add(SectionHeader("Tags", tags_card))
        from app.ui.widgets.field_editors import ListFieldEditor

        self._tags_editor = ListFieldEditor(
            FieldDefinition(name="tags", type=FieldType.LIST), tags_card
        )
        self._tags_editor.valueEdited.connect(self._on_tags_edited)
        tags_card.add(self._tags_editor)
        self._layout.addWidget(tags_card)

        meta_card = Card(content, margins=(10, 8, 10, 8), spacing=6)
        meta_card.add(SectionHeader("Image Metadata", meta_card))
        self._metadata_editor = ObjectFieldEditor(
            FieldDefinition(name="metadata", type=FieldType.OBJECT), meta_card
        )
        self._metadata_editor.valueEdited.connect(self._on_metadata_edited)
        meta_card.add(self._metadata_editor)
        self._layout.addWidget(meta_card)

        self._layout.addStretch(1)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def set_image(self, record: ImageRecord | None) -> None:
        self._record = record
        if record is None:
            for row in self._rows.values():
                row.set_value("—")
            return
        self._rows["name"].set_value(record.file_name)
        self._rows["path"].set_value(str(record.file_path))
        self._rows["size"].set_value(record.dimension_text)
        self._rows["objects"].set_value(str(record.annotation_count))
        self._rows["status"].set_value(record.status().label)
        self._rows["hash"].set_value((record.sha256 or "not computed")[:24])
        self._tags_editor.set_value(list(record.tags))
        self._metadata_editor.set_value(dict(record.metadata))

    def _on_tags_edited(self, _path: str, value: Any) -> None:
        if self._record is not None and isinstance(value, list):
            self._service.set_image_tags([str(v) for v in value], image_id=self._record.id)

    def _on_metadata_edited(self, _path: str, value: Any) -> None:
        if self._record is None or not isinstance(value, dict):
            return
        for key, item in value.items():
            self._service.set_image_metadata(key, item, image_id=self._record.id)
