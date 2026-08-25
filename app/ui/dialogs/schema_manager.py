"""Dataset Schema Manager (spec section 15).

The schema is the contract every other panel obeys: the inspector builds its
form from it, the canvas colours boxes by it, statistics group by it and the
model prompt is generated from it. Editing it therefore has to be *safe*.

Two rules shape this module:

* The whole edit happens on a deep copy. Nothing reaches the project until the
  user presses Apply, and then it goes through exactly one
  :meth:`DatasetService.apply_schema` call so a single Ctrl+Z reverses the
  entire edit (spec 15).
* Anything that would destroy annotation data is costed out with
  :meth:`DatasetService.schema_change_impact` and confirmed with real numbers
  and sample values before it happens (spec 42). Renames are *not* destructive:
  they are collected into a ``field_migrations`` map so the data follows the
  field to its new name.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from uuid import uuid4

from pydantic import ValidationError
from PyQt6.QtCore import QModelIndex, QSignalBlocker, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    JSON_FILE_FILTER,
    RESERVED_ANNOTATION_KEYS,
    FieldType,
    Severity,
    WidgetStyle,
)
from app.models.annotation import Annotation, BBox
from app.models.schema import (
    DatasetSchema,
    FieldDefinition,
    SchemaChangeImpact,
    infer_schema_from_records,
    is_valid_field_name,
)
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Badge,
    BadgeRow,
    Card,
    EmptyState,
    IconButton,
    SectionHeader,
    Separator,
    set_property,
)
from app.ui.widgets.field_editors import FieldEditor, FieldRow, create_field_editor
from app.utils.json_utils import JsonError, read_json_safe, write_json_atomic
from app.utils.logging import get_logger, log_exception
from app.utils.paths import sanitize_filename

logger = get_logger(__name__)

__all__ = [
    "SchemaManagerDialog",
    "SchemaImpactDialog",
    "InferredFieldsDialog",
    "CollectValuesDialog",
    "edit_schema",
]

# Item-data roles used by the field list and its delegate.
_ROLE_UID = int(Qt.ItemDataRole.UserRole)
_ROLE_NAME = _ROLE_UID + 1
_ROLE_TYPE = _ROLE_UID + 2
_ROLE_REQUIRED = _ROLE_UID + 3
_ROLE_MARKER = _ROLE_UID + 4
_ROLE_IS_LABEL = _ROLE_UID + 5

#: Change marker -> the token attribute used to tint its edge bar.
_MARKER_TONES: dict[str, str] = {
    "new": "success",
    "renamed": "info",
    "retyped": "warning",
    "edited": "accent",
}

#: Value types the object table editor actually understands.
_VALUE_TYPE_CHOICES: tuple[FieldType, ...] = (
    FieldType.STRING,
    FieldType.INTEGER,
    FieldType.FLOAT,
    FieldType.BOOLEAN,
)

#: Cap on distinct values offered by "Collect from data" so a free-text field
#: cannot open a dialog with ten thousand rows.
_MAX_COLLECTED_VALUES = 200


def _validation_message(exc: ValidationError) -> str:
    """First human-readable reason out of a pydantic error."""
    for error in exc.errors():
        message = str(error.get("msg", "")).replace("Value error, ", "").strip()
        if message:
            return message
    return "That value is not allowed."


def _name_problem(name: str, *, taken: Iterable[str]) -> str:
    """Why ``name`` cannot be used, or an empty string when it is fine."""
    text = name.strip()
    if not text:
        return "A field needs a name."
    if text in RESERVED_ANNOTATION_KEYS:
        return f"'{text}' is reserved by the application and cannot be a field."
    if not is_valid_field_name(text):
        return (
            "Start with a letter or underscore, then use letters, digits, "
            "underscores or hyphens only."
        )
    if text in set(taken):
        return f"Another field is already called '{text}'."
    return ""


def _unique_name(base: str, taken: Iterable[str]) -> str:
    """``label`` -> ``label_2`` when ``label`` is already used."""
    existing = set(taken)
    if base not in existing:
        return base
    index = 2
    while f"{base}_{index}" in existing:
        index += 1
    return f"{base}_{index}"


def _render_sample(value: Any, limit: int = 48) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\n", " ").strip()
    return text[:limit] + ("…" if len(text) > limit else "")


# ---------------------------------------------------------------------------
# Working state
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _FieldEntry:
    """One row of the working copy.

    ``original`` is the definition as it exists in the live schema, or ``None``
    for a field added inside the dialog. Keeping it is what lets the dialog
    tell a rename (safe: migrate the data) from a delete plus an add
    (destructive), which a name-keyed model could never do.
    """

    uid: str
    definition: FieldDefinition
    original: FieldDefinition | None = None

    @property
    def original_name(self) -> str | None:
        return self.original.name if self.original is not None else None

    @property
    def is_new(self) -> bool:
        return self.original is None

    @property
    def is_renamed(self) -> bool:
        return self.original is not None and self.original.name != self.definition.name

    @property
    def is_retyped(self) -> bool:
        return self.original is not None and self.original.type is not self.definition.type

    def marker(self) -> str:
        if self.is_new:
            return "new"
        if self.is_retyped:
            return "retyped"
        if self.is_renamed:
            return "renamed"
        if self.original is not None and self.original != self.definition:
            return "edited"
        return ""

    def marker_tooltip(self) -> str:
        marker = self.marker()
        if marker == "new":
            return "Added in this dialog; it will be created when you apply."
        if marker == "retyped" and self.original is not None:
            renamed = f" and renamed from '{self.original.name}'" if self.is_renamed else ""
            return (
                f"Type changes from {self.original.type.label} to "
                f"{self.definition.type.label}{renamed}."
            )
        if marker == "renamed" and self.original is not None:
            return f"Renamed from '{self.original.name}'; existing values move with it."
        if marker == "edited":
            return "Settings changed; annotation values are untouched."
        return ""


# ---------------------------------------------------------------------------
# Field list delegate
# ---------------------------------------------------------------------------


class _FieldItemDelegate(QStyledItemDelegate):
    """Paints ``name | required | type pill`` rows for the field list.

    A delegate rather than ``setItemWidget`` because drag-to-reorder moves rows,
    not embedded widgets: item widgets would be left behind by an InternalMove.
    """

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802
        return QSize(160, self._tokens.row_height + 12)

    def paint(  # noqa: N802 - Qt API
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        t = self._tokens
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = option.rect.adjusted(2, 1, -2, -1)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected or hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t.bg_selected if selected else t.bg_hover))
            painter.drawRoundedRect(rect, t.radius_md, t.radius_md)

        marker = str(index.data(_ROLE_MARKER) or "")
        if marker:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(getattr(t, _MARKER_TONES.get(marker, "accent"), t.accent)))
            painter.drawRoundedRect(
                rect.left(), rect.top() + 3, 3, rect.height() - 6, 1.5, 1.5
            )

        is_label = bool(index.data(_ROLE_IS_LABEL))
        name = str(index.data(_ROLE_NAME) or "")
        type_text = str(index.data(_ROLE_TYPE) or "")
        required = bool(index.data(_ROLE_REQUIRED))

        name_font = QFont(option.font)
        name_font.setBold(is_label)
        pill_font = QFont(option.font)
        pill_font.setPointSize(max(7, t.font_size_xs))
        pill_metrics = QFontMetrics(pill_font)
        pill_height = pill_metrics.height() + 2
        pill_top = rect.center().y() - pill_height // 2

        right = rect.right() - t.space_sm
        pill_width = pill_metrics.horizontalAdvance(type_text) + 2 * t.space_sm
        pill_left = right - pill_width
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.bg_active))
        # Square corners, matching every other badge in the application
        # (QLabel[badge="true"] uses radius_sm). A pill here looked out of
        # place next to them.
        painter.drawRoundedRect(
            pill_left, pill_top, pill_width, pill_height, t.radius_sm, t.radius_sm
        )
        painter.setFont(pill_font)
        painter.setPen(QColor(t.text_secondary))
        painter.drawText(
            pill_left,
            pill_top,
            pill_width,
            pill_height,
            int(Qt.AlignmentFlag.AlignCenter),
            type_text,
        )
        right = pill_left - t.space_xs

        if is_label:
            caption = "LABEL"
            width = pill_metrics.horizontalAdvance(caption) + 2 * t.space_sm
            left = right - width
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t.accent_muted))
            painter.drawRoundedRect(
                left, pill_top, width, pill_height, t.radius_sm, t.radius_sm
            )
            painter.setFont(pill_font)
            painter.setPen(QColor(t.accent))
            painter.drawText(
                left,
                pill_top,
                width,
                pill_height,
                int(Qt.AlignmentFlag.AlignCenter),
                caption,
            )
            right = left - t.space_xs

        text_left = rect.left() + t.space_md
        available = max(24, right - text_left - (10 if required else 0))
        metrics = QFontMetrics(name_font)
        elided = metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, available)
        painter.setFont(name_font)
        painter.setPen(QColor(t.text_primary))
        painter.drawText(
            text_left,
            rect.top(),
            available,
            rect.height(),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            elided,
        )
        if required:
            painter.setPen(QColor(t.danger))
            painter.drawText(
                text_left + metrics.horizontalAdvance(elided) + 3,
                rect.top(),
                12,
                rect.height(),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                "*",
            )
        painter.restore()


# ---------------------------------------------------------------------------
# Confirmation dialogs
# ---------------------------------------------------------------------------


class SchemaImpactDialog(QDialog):
    """Shows exactly what a destructive schema edit costs before it happens."""

    def __init__(
        self,
        impacts: Sequence[SchemaChangeImpact],
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._impacts = list(impacts)
        self.setWindowTitle("Review schema changes")
        self.setMinimumSize(560, 380)
        self.resize(640, 470)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        heading = QLabel("These changes touch existing annotation data", self)
        heading.setProperty("role", "subheading")
        layout.addWidget(heading)

        subtitle = QLabel(
            "Applying the schema will change the annotations listed below. The whole "
            "edit is one undo step, so Ctrl+Z puts everything back.",
            self,
        )
        subtitle.setProperty("role", "caption")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 8, 0)
        content_layout.setSpacing(8)

        self._needs_gate = False
        for impact in self._impacts:
            content_layout.addWidget(self._build_card(impact, content))
            if self._is_data_loss(impact):
                self._needs_gate = True
        content_layout.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        self._gate = QCheckBox("Yes, delete the annotation values listed above", self)
        self._gate.setVisible(self._needs_gate)
        self._gate.toggled.connect(lambda _checked: self._update_buttons())
        layout.addWidget(self._gate)

        buttons = QDialogButtonBox(self)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._apply = buttons.addButton(
            "Apply changes", QDialogButtonBox.ButtonRole.AcceptRole
        )
        # Buttons made by QDialogButtonBox are already polished, so the variant
        # only takes effect through the unpolish/polish helper.
        set_property(self._apply, "variant", "danger" if self._needs_gate else "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._update_buttons()

    @staticmethod
    def _is_data_loss(impact: SchemaChangeImpact) -> bool:
        """Only a delete actually removes values; a retype keeps them.

        The operation string is whatever the caller passed to
        :meth:`DatasetService.schema_change_impact`, so both spellings that
        service treats as destructive are recognised here.
        """
        return impact.operation.lower() in ("delete", "remove") and impact.affected_annotations > 0

    def _build_card(self, impact: SchemaChangeImpact, parent: QWidget) -> QWidget:
        card = Card(parent, elevated=True, spacing=6)
        destructive = self._is_data_loss(impact)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel(f"{impact.operation} '{impact.field_name}'", card)
        title.setProperty("role", "subheading")
        header.addWidget(title)
        header.addStretch(1)
        if destructive:
            tone, caption = "danger", "DATA REMOVED"
        elif impact.affected_annotations == 0:
            tone, caption = "success", "NO DATA LOST"
        else:
            tone, caption = "warning", "VALUES KEPT"
        header.addWidget(Badge(caption, tone, card))
        card.add_layout(header)

        summary = QLabel(impact.describe(), card)
        summary.setWordWrap(True)
        summary.setProperty("role", "caption")
        card.add(summary)

        consequence = QLabel(self._consequence(impact), card)
        consequence.setWordWrap(True)
        consequence.setProperty("role", "warning" if destructive else "muted")
        card.add(consequence)

        if impact.sample_values:
            samples = QLabel(
                "Examples: " + ", ".join(repr(value) for value in impact.sample_values),
                card,
            )
            samples.setWordWrap(True)
            samples.setProperty("role", "muted")
            card.add(samples)
        return card

    @staticmethod
    def _consequence(impact: SchemaChangeImpact) -> str:
        if impact.affected_annotations == 0:
            return "Nothing is stored under this name, so nothing can be lost."
        if impact.operation.lower() in ("delete", "remove"):
            return (
                f"{impact.affected_annotations} stored value(s) will be deleted from the "
                "annotations, and exports written afterwards will not contain them."
            )
        return (
            "Existing values are kept exactly as they are, but they may no longer match "
            "the new type and validation will report them until you fix them."
        )

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def _update_buttons(self) -> None:
        allowed = self._gate.isChecked() if self._needs_gate else True
        self._apply.setEnabled(allowed)
        self._apply.setToolTip(
            "" if allowed else "Tick the confirmation box to allow the deletion."
        )


class InferredFieldsDialog(QDialog):
    """Preview of the fields an inference pass would add to the schema."""

    def __init__(
        self,
        fields: Sequence[FieldDefinition],
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        title: str = "Fields found in the dataset",
        intro: str = "",
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._fields = list(fields)
        self.setWindowTitle(title)
        self.setMinimumSize(480, 340)
        self.resize(580, 440)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        heading = QLabel(title, self)
        heading.setProperty("role", "subheading")
        layout.addWidget(heading)

        caption = QLabel(
            intro
            or (
                "These keys appear in the annotations but not in the schema. Tick the "
                "ones to add — nothing changes until you apply the schema."
            ),
            self,
        )
        caption.setProperty("role", "caption")
        caption.setWordWrap(True)
        layout.addWidget(caption)

        self._list = QListWidget(self)
        self._list.setAlternatingRowColors(True)
        for definition in self._fields:
            item = QListWidgetItem(self._describe(definition), self._list)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            if definition.options:
                item.setToolTip("Choices: " + ", ".join(definition.options))
            self._list.addItem(item)
        layout.addWidget(self._list, 1)

        tools = QHBoxLayout()
        tools.setSpacing(6)
        select_all = QPushButton("Select all", self)
        select_all.setProperty("variant", "ghost")
        select_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        tools.addWidget(select_all)
        select_none = QPushButton("Select none", self)
        select_none.setProperty("variant", "ghost")
        select_none.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        tools.addWidget(select_none)
        tools.addStretch(1)
        layout.addLayout(tools)

        buttons = QDialogButtonBox(self)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        add = buttons.addButton("Add selected", QDialogButtonBox.ButtonRole.AcceptRole)
        set_property(add, "variant", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _describe(definition: FieldDefinition) -> str:
        text = f"{definition.name}   —   {definition.type.label}"
        if definition.options:
            preview = ", ".join(definition.options[:4])
            more = "…" if len(definition.options) > 4 else ""
            text += f"   ({preview}{more})"
        elif definition.value_type is not None:
            text += f"   (values: {definition.value_type.label})"
        return text

    def _set_all(self, state: Qt.CheckState) -> None:
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item is not None:
                item.setCheckState(state)

    def selected_fields(self) -> list[FieldDefinition]:
        """The ticked definitions, in list order."""
        chosen: list[FieldDefinition] = []
        for row, definition in enumerate(self._fields):
            item = self._list.item(row)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                chosen.append(definition)
        return chosen

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens


class CollectValuesDialog(QDialog):
    """Distinct values found in the data that are missing from a choice list."""

    def __init__(
        self,
        values: Sequence[tuple[str, int]],
        field_name: str,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._values = list(values)
        self.setWindowTitle(f"Collect choices for '{field_name}'")
        self.setMinimumSize(420, 320)
        self.resize(500, 420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        heading = QLabel(f"Values found for '{field_name}'", self)
        heading.setProperty("role", "subheading")
        layout.addWidget(heading)

        caption = QLabel(
            f"{len(self._values)} value(s) appear in the annotations but are not in the "
            "choice list. The number in brackets is how many annotations use each one.",
            self,
        )
        caption.setProperty("role", "caption")
        caption.setWordWrap(True)
        layout.addWidget(caption)

        self._list = QListWidget(self)
        self._list.setAlternatingRowColors(True)
        for value, count in self._values:
            item = QListWidgetItem(f"{value}   ({count})", self._list)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setToolTip(value)
            self._list.addItem(item)
        layout.addWidget(self._list, 1)

        buttons = QDialogButtonBox(self)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        add = buttons.addButton("Add to choices", QDialogButtonBox.ButtonRole.AcceptRole)
        set_property(add, "variant", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_values(self) -> list[str]:
        """The ticked values, in list order."""
        chosen: list[str] = []
        for row, (value, _count) in enumerate(self._values):
            item = self._list.item(row)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                chosen.append(value)
        return chosen

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens


# ---------------------------------------------------------------------------
# Live preview
# ---------------------------------------------------------------------------


class _SchemaPreview(QWidget):
    """Renders the inspector form the working schema would produce.

    Built from the very same widgets the inspector uses, so what the user sees
    here is what they will get; every editor is read-only because this pane
    describes the schema, it does not edit an annotation.
    """

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._rows: list[FieldRow] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(SectionHeader("Inspector preview", self))

        self._source = QLabel("", self)
        self._source.setProperty("role", "muted")
        self._source.setWordWrap(True)
        layout.addWidget(self._source)

        self._badges = BadgeRow(self)
        layout.addWidget(self._badges)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self._scroll, 1)

        self._content = QWidget(self._scroll)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(10, 8, 10, 12)
        self._content_layout.setSpacing(10)
        self._content_layout.addStretch(1)
        self._scroll.setWidget(self._content)

        self._empty = EmptyState(
            "No fields yet",
            self,
            icon_name="form",
            hint="Add a field on the left to see the inspector form it produces.",
        )
        layout.addWidget(self._empty)
        self._empty.setVisible(False)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens

    def render_schema(
        self,
        schema: DatasetSchema,
        values: dict[str, Any],
        source_text: str,
        badges: Sequence[tuple[str, str]],
    ) -> None:
        """Rebuild the form. Cheap enough to run on a debounced edit."""
        self._source.setText(source_text)
        self._badges.set_badges(badges)
        self._badges.setVisible(bool(badges))
        self._clear()

        empty = not schema.fields
        self._empty.setVisible(empty)
        self._scroll.setVisible(not empty)
        if empty:
            return

        for definition in schema.fields:
            editor = create_field_editor(definition, self._content)
            row = FieldRow(definition, editor, self._content)
            try:
                editor.set_value(values.get(definition.name, definition.default_value()))
            except Exception as exc:  # noqa: BLE001 - a preview must never crash
                log_exception(logger, "Preview editor rejected a value", exc,
                              field=definition.name)
            editor.set_read_only(True)
            if definition.description:
                row.setToolTip(definition.description)
            self._rows.append(row)
            self._content_layout.insertWidget(self._content_layout.count() - 1, row)

    def _clear(self) -> None:
        self._rows.clear()
        while self._content_layout.count() > 1:
            item = self._content_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()


def _iter_scalar_texts(value: Any) -> Iterator[str]:
    """Yield the printable scalar values inside ``value``.

    Lists are flattened one level so a ``tags`` style field can still feed the
    "collect from data" helper; objects are skipped because their keys, not
    their values, are the vocabulary.
    """
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (str, int, float, bool)):
                text = str(item).strip()
                if text:
                    yield text
        return
    if isinstance(value, dict):
        return
    text = str(value).strip()
    if text:
        yield text


# ---------------------------------------------------------------------------
# The Schema Manager
# ---------------------------------------------------------------------------


class SchemaManagerDialog(QDialog):
    """Edit the dataset schema on a deep copy and commit it in one undo step.

    Nothing here writes to the project: every control mutates the working
    entries, and only :meth:`_on_apply` calls the service.
    """

    #: Emitted with the new :class:`DatasetSchema` once it has been applied.
    schemaApplied = pyqtSignal(object)

    def __init__(
        self,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tokens = tokens

        self._entries: list[_FieldEntry] = []
        self._image_fields: list[FieldDefinition] = []
        self._label_uid: str | None = None
        self._loading = False
        self._applied = False
        self._applying = False
        self._name_error_text = ""
        self._default_editor: FieldEditor | None = None
        self._external_change = False

        self.setWindowTitle("Dataset Schema")
        self.setMinimumSize(980, 620)
        self.resize(1180, 760)
        self.setSizeGripEnabled(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        root.addWidget(self._build_header())

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.addWidget(self._build_fields_pane())
        self._splitter.addWidget(self._build_editor_pane())
        self._preview = _SchemaPreview(tokens, self._splitter)
        self._preview.setMinimumWidth(260)
        self._splitter.addWidget(self._preview)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setStretchFactor(2, 1)
        self._splitter.setSizes([270, 470, 380])
        root.addWidget(self._splitter, 1)

        root.addWidget(Separator(self))
        root.addLayout(self._build_footer())

        # Rebuilding a dozen editors on every keystroke would be wasteful, so
        # the preview coalesces a burst of edits into a single rebuild.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self._service.schemaChanged.connect(self._on_external_schema_change)
        self._load_from_service()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_header(self) -> QWidget:
        card = Card(self, elevated=True, margins=(14, 12, 14, 12), spacing=10)

        top = QHBoxLayout()
        top.setSpacing(10)
        glyph = QLabel(card)
        glyph.setPixmap(icon("schema", size=22).pixmap(22, 22))
        top.addWidget(glyph, 0, Qt.AlignmentFlag.AlignTop)

        titles = QVBoxLayout()
        titles.setSpacing(1)
        heading = QLabel("Dataset schema", card)
        heading.setProperty("role", "subheading")
        titles.addWidget(heading)
        caption = QLabel(
            "Fields drive the inspector form, the canvas badges, the statistics "
            "and the JSON the model is asked for.",
            card,
        )
        caption.setProperty("role", "muted")
        caption.setWordWrap(True)
        titles.addWidget(caption)
        top.addLayout(titles, 1)

        self._infer_button = QPushButton("Infer from dataset", card)
        self._infer_button.setIcon(icon("brain", size=15))
        self._infer_button.setToolTip(
            "Read the annotations and offer the fields the schema does not have yet."
        )
        self._infer_button.clicked.connect(self._on_infer)
        top.addWidget(self._infer_button)

        self._import_button = QPushButton("Import JSON…", card)
        self._import_button.setIcon(icon("import", size=15))
        self._import_button.setToolTip("Replace the fields being edited with a schema file.")
        self._import_button.clicked.connect(self._on_import)
        top.addWidget(self._import_button)

        self._export_button = QPushButton("Export JSON…", card)
        self._export_button.setIcon(icon("export", size=15))
        self._export_button.setToolTip("Write the schema being edited to a .json file.")
        self._export_button.clicked.connect(self._on_export)
        top.addWidget(self._export_button)
        card.add_layout(top)

        row = QHBoxLayout()
        row.setSpacing(16)

        name_form = QFormLayout()
        name_form.setContentsMargins(0, 0, 0, 0)
        name_form.setSpacing(6)
        name_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._schema_name_edit = QLineEdit(card)
        self._schema_name_edit.setPlaceholderText("Dataset schema")
        self._schema_name_edit.setToolTip("A name for this schema; stored in the project file.")
        self._schema_name_edit.textEdited.connect(self._on_schema_name_edited)
        name_form.addRow("Schema name", self._schema_name_edit)
        row.addLayout(name_form, 1)

        label_form = QFormLayout()
        label_form.setContentsMargins(0, 0, 0, 0)
        label_form.setSpacing(6)
        label_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._label_combo = QComboBox(card)
        self._label_combo.setToolTip(
            "The field that names an object: it colours the bounding boxes and groups "
            "the statistics."
        )
        self._label_combo.currentIndexChanged.connect(self._on_label_field_changed)
        label_form.addRow("Label field", self._label_combo)
        row.addLayout(label_form, 1)
        card.add_layout(row)
        return card

    def _build_fields_pane(self) -> QWidget:
        panel = QWidget(self._splitter)
        panel.setMinimumWidth(220)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(6)
        layout.addWidget(SectionHeader("Fields", panel))

        self._list = QListWidget(panel)
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setMouseTracking(True)
        self._list.setToolTip("Drag to reorder; the inspector form follows this order.")
        self._delegate = _FieldItemDelegate(self._tokens, self._list)
        self._list.setItemDelegate(self._delegate)
        self._list.currentItemChanged.connect(self._on_current_item_changed)
        model = self._list.model()
        if model is not None:
            model.rowsMoved.connect(self._on_rows_moved)
        layout.addWidget(self._list, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        self._add_button = QPushButton("Add field", panel)
        self._add_button.setIcon(icon("add", size=15))
        self._add_button.setProperty("variant", "primary")
        self._add_button.clicked.connect(self._on_add_field)
        buttons.addWidget(self._add_button)
        buttons.addStretch(1)

        self._duplicate_button = IconButton("duplicate", "Duplicate the selected field", panel)
        self._duplicate_button.clicked.connect(self._on_duplicate_field)
        buttons.addWidget(self._duplicate_button)

        self._delete_button = IconButton("delete", "Delete the selected field", panel)
        self._delete_button.clicked.connect(self._on_delete_field)
        buttons.addWidget(self._delete_button)

        self._up_button = IconButton("chevron_up", "Move the selected field up", panel)
        self._up_button.clicked.connect(lambda: self._move_current(-1))
        buttons.addWidget(self._up_button)

        self._down_button = IconButton("chevron_down", "Move the selected field down", panel)
        self._down_button.clicked.connect(lambda: self._move_current(1))
        buttons.addWidget(self._down_button)
        layout.addLayout(buttons)
        return panel

    def _build_editor_pane(self) -> QWidget:
        panel = QWidget(self._splitter)
        panel.setMinimumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(6)
        layout.addWidget(SectionHeader("Field properties", panel))

        self._editor_empty = EmptyState(
            "No field selected",
            panel,
            icon_name="sliders",
            hint="Pick a field on the left, or add one, to edit its properties.",
        )
        layout.addWidget(self._editor_empty)

        self._editor_scroll = QScrollArea(panel)
        self._editor_scroll.setWidgetResizable(True)
        # Let the property fields compress to the pane width rather than
        # growing a horizontal scrollbar, which reads as a layout bug.
        self._editor_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._editor_scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        body = QWidget(self._editor_scroll)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 8, 0)
        body_layout.setSpacing(10)

        body_layout.addWidget(self._build_basics_card(body))
        self._default_card = self._build_default_card(body)
        body_layout.addWidget(self._default_card)
        self._options_card = self._build_options_card(body)
        body_layout.addWidget(self._options_card)
        self._range_card = self._build_range_card(body)
        body_layout.addWidget(self._range_card)
        self._object_card = self._build_object_card(body)
        body_layout.addWidget(self._object_card)
        body_layout.addStretch(1)

        self._editor_scroll.setWidget(body)
        layout.addWidget(self._editor_scroll, 1)
        return panel

    def _build_basics_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._name_edit = QLineEdit(card)
        self._name_edit.setPlaceholderText("field_name")
        self._name_edit.setToolTip(
            "The JSON key this field is stored under. Renaming it moves existing "
            "values across when you apply."
        )
        self._name_edit.textEdited.connect(self._on_name_edited)
        form.addRow("Name", self._name_edit)

        self._name_error = QLabel("", card)
        self._name_error.setProperty("role", "error")
        self._name_error.setWordWrap(True)
        self._name_error.setVisible(False)
        form.addRow("", self._name_error)

        self._type_combo = QComboBox(card)
        for field_type in FieldType:
            self._type_combo.addItem(field_type.label, field_type.value)
        self._type_combo.setToolTip("Decides which editor the inspector shows for this field.")
        self._type_combo.currentIndexChanged.connect(self._on_type_changed)
        form.addRow("Type", self._type_combo)

        self._widget_combo = QComboBox(card)
        self._widget_combo.setToolTip(
            "How the field is drawn. Presentation only — changing it never "
            "changes the stored value."
        )
        self._widget_combo.currentIndexChanged.connect(self._on_widget_changed)
        form.addRow("Shown as", self._widget_combo)

        self._widget_hint = QLabel("", card)
        self._widget_hint.setProperty("role", "muted")
        self._widget_hint.setWordWrap(True)
        form.addRow("", self._widget_hint)

        self._description_edit = QLineEdit(card)
        self._description_edit.setPlaceholderText("What does this field mean?")
        self._description_edit.setToolTip(
            "Shown as a tooltip in the inspector and sent to the model as guidance."
        )
        self._description_edit.textEdited.connect(self._on_description_edited)
        form.addRow("Description", self._description_edit)
        card.add_layout(form)

        self._required_check = QCheckBox("Required", card)
        self._required_check.setToolTip("Validation reports an error when this field is empty.")
        self._required_check.toggled.connect(self._on_required_toggled)
        card.add(self._required_check)

        self._badge_check = QCheckBox("Show on canvas badge", card)
        self._badge_check.setToolTip("Print this value next to the box on the image canvas.")
        self._badge_check.toggled.connect(self._on_badge_toggled)
        card.add(self._badge_check)

        self._collapsed_check = QCheckBox("Collapsed in inspector by default", card)
        self._collapsed_check.setToolTip(
            "Useful for long text fields that would otherwise dominate the panel."
        )
        self._collapsed_check.toggled.connect(self._on_collapsed_toggled)
        card.add(self._collapsed_check)

        # Sub-fields give an object field a fixed shape; the dedicated field
        # editor already knows how to edit a nested definition list, so reuse
        # it rather than growing a second implementation here.
        self._subfields_button = QPushButton("Edit sub-fields…", card)
        self._subfields_button.setToolTip(
            "Give this object a fixed set of named sub-fields, each with its own "
            "type and widget."
        )
        self._subfields_button.clicked.connect(self._on_edit_subfields)
        self._subfields_button.setVisible(False)
        card.add(self._subfields_button)
        return card

    # -- widget style / sub-fields ------------------------------------------

    def _refresh_widget_combo(self, entry: "_FieldEntry | None") -> None:
        """Repopulate the style list for the selected field's type."""
        definition = entry.definition if entry is not None else None
        self._widget_combo.blockSignals(True)
        self._widget_combo.clear()
        if definition is not None:
            for style in WidgetStyle.for_type(definition.type):
                if style is WidgetStyle.SLIDER and (
                    definition.minimum is None or definition.maximum is None
                ):
                    continue  # a slider needs both bounds to be meaningful
                self._widget_combo.addItem(style.label, style.value)
            index = self._widget_combo.findData(definition.widget.value)
            self._widget_combo.setCurrentIndex(index if index >= 0 else 0)
        self._widget_combo.blockSignals(False)

        raw = self._widget_combo.currentData()
        try:
            self._widget_hint.setText(WidgetStyle(str(raw)).hint if raw else "")
        except ValueError:
            self._widget_hint.setText("")

        is_object = definition is not None and definition.type is FieldType.OBJECT
        self._subfields_button.setVisible(is_object)
        if is_object:
            count = len(definition.children)
            self._subfields_button.setText(
                f"Edit sub-fields…  ({count})" if count else "Add sub-fields…"
            )

    def _on_widget_changed(self, _index: int) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        raw = self._widget_combo.currentData()
        if not raw:
            return
        try:
            style = WidgetStyle(str(raw))
        except ValueError:
            return
        if entry.definition.widget is style:
            return
        error = self._update_definition(entry, widget=style)
        if error:
            QMessageBox.warning(self, "Style not changed", error)
            return
        self._widget_hint.setText(style.hint)

    def _on_edit_subfields(self) -> None:
        """Edit an object field's fixed sub-field list.

        The dedicated field editor already knows how to manage a nested
        definition list, so it is reused rather than reimplemented here.
        """
        entry = self._current_entry()
        if entry is None or entry.definition.type is not FieldType.OBJECT:
            return
        from app.ui.dialogs.field_editor_dialog import FieldEditorDialog

        dialog = FieldEditorDialog(
            entry.definition,
            self._tokens,
            self,
            existing_names=[
                e.definition.name for e in self._entries if e is not entry
            ],
        )
        dialog.setWindowTitle(f"Sub-fields of '{entry.definition.name}'")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        updated = dialog.definition()
        changes: dict[str, Any] = {
            "children": [c.model_copy(deep=True) for c in updated.children],
            "value_type": updated.value_type,
        }
        if updated.children and entry.definition.widget is WidgetStyle.AUTO:
            changes["widget"] = WidgetStyle.SUB_FIELDS
        error = self._update_definition(entry, **changes)
        if error:
            QMessageBox.warning(self, "Sub-fields not changed", error)
            return
        self._refresh_widget_combo(entry)

    def _build_default_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)
        card.add(SectionHeader("Default value", card))

        self._default_check = QCheckBox("Give new objects an explicit default", card)
        self._default_check.setToolTip(
            "Without one, a new object starts from the empty value for the type."
        )
        self._default_check.toggled.connect(self._on_default_enabled)
        card.add(self._default_check)

        self._default_host = QWidget(card)
        host_layout = QVBoxLayout(self._default_host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(0)
        card.add(self._default_host)
        return card

    def _build_options_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)
        card.add(SectionHeader("Choices", card))

        hint = QLabel("The values the inspector offers in the drop-down.", card)
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        card.add(hint)

        self._options_list = QListWidget(card)
        self._options_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._options_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._options_list.setMinimumHeight(120)
        self._options_list.setToolTip("Double-click to rename; drag to reorder.")
        self._options_list.itemChanged.connect(self._on_option_item_changed)
        self._options_list.currentRowChanged.connect(lambda _row: self._update_option_buttons())
        options_model = self._options_list.model()
        if options_model is not None:
            options_model.rowsMoved.connect(self._on_options_moved)
        card.add(self._options_list)

        row = QHBoxLayout()
        row.setSpacing(4)
        self._option_add = QPushButton("Add choice", card)
        self._option_add.setIcon(icon("add", size=14))
        self._option_add.clicked.connect(self._on_add_option)
        row.addWidget(self._option_add)

        self._option_collect = QPushButton("Collect from data", card)
        self._option_collect.setIcon(icon("search", size=14))
        self._option_collect.setToolTip(
            "Scan every annotation for values this field already uses and offer the "
            "ones missing from the list."
        )
        self._option_collect.clicked.connect(self._on_collect_values)
        row.addWidget(self._option_collect)
        row.addStretch(1)

        self._option_remove = IconButton("remove", "Remove the selected choice", card)
        self._option_remove.clicked.connect(self._on_remove_option)
        row.addWidget(self._option_remove)

        self._option_up = IconButton("chevron_up", "Move the selected choice up", card)
        self._option_up.clicked.connect(lambda: self._move_option(-1))
        row.addWidget(self._option_up)

        self._option_down = IconButton("chevron_down", "Move the selected choice down", card)
        self._option_down.clicked.connect(lambda: self._move_option(1))
        row.addWidget(self._option_down)
        card.add_layout(row)
        return card

    def _build_range_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)
        card.add(SectionHeader("Allowed range", card))

        hint = QLabel(
            "Validation reports values outside the range; the spin box clamps to it.", card
        )
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        card.add(hint)

        minimum_row = QHBoxLayout()
        minimum_row.setSpacing(8)
        self._min_check = QCheckBox("Minimum", card)
        self._min_check.toggled.connect(self._on_range_changed)
        minimum_row.addWidget(self._min_check)
        self._min_spin = QDoubleSpinBox(card)
        self._min_spin.setRange(-1e12, 1e12)
        self._min_spin.setKeyboardTracking(False)
        self._min_spin.valueChanged.connect(lambda _value: self._on_range_changed())
        minimum_row.addWidget(self._min_spin, 1)
        card.add_layout(minimum_row)

        maximum_row = QHBoxLayout()
        maximum_row.setSpacing(8)
        self._max_check = QCheckBox("Maximum", card)
        self._max_check.toggled.connect(self._on_range_changed)
        maximum_row.addWidget(self._max_check)
        self._max_spin = QDoubleSpinBox(card)
        self._max_spin.setRange(-1e12, 1e12)
        self._max_spin.setKeyboardTracking(False)
        self._max_spin.valueChanged.connect(lambda _value: self._on_range_changed())
        maximum_row.addWidget(self._max_spin, 1)
        card.add_layout(maximum_row)

        self._range_error = QLabel("", card)
        self._range_error.setProperty("role", "error")
        self._range_error.setWordWrap(True)
        self._range_error.setVisible(False)
        card.add(self._range_error)
        return card

    def _build_object_card(self, parent: QWidget) -> QWidget:
        card = Card(parent, spacing=8)
        card.add(SectionHeader("Object values", card))

        hint = QLabel(
            "How the key/value table reads what is typed into it: a checklist of "
            "integers and a table of scores behave differently.",
            card,
        )
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        card.add(hint)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._value_type_combo = QComboBox(card)
        self._value_type_combo.addItem("Guess for each entry", "")
        for field_type in _VALUE_TYPE_CHOICES:
            self._value_type_combo.addItem(field_type.label, field_type.value)
        self._value_type_combo.currentIndexChanged.connect(self._on_value_type_changed)
        form.addRow("Value type", self._value_type_combo)
        card.add_layout(form)
        return card

    def _build_footer(self) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setSpacing(10)

        self._summary = QLabel("", self)
        self._summary.setProperty("role", "muted")
        self._summary.setWordWrap(True)
        footer.addWidget(self._summary, 1)

        buttons = QDialogButtonBox(self)
        self._revert_button = buttons.addButton("Revert", QDialogButtonBox.ButtonRole.ResetRole)
        self._revert_button.setIcon(icon("undo", size=15))
        self._revert_button.setToolTip("Throw away the edits made in this dialog.")
        self._revert_button.clicked.connect(self._on_revert)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._apply_button = buttons.addButton(
            "Apply changes", QDialogButtonBox.ButtonRole.AcceptRole
        )
        set_property(self._apply_button, "variant", "primary")
        buttons.accepted.connect(self._on_apply)
        buttons.rejected.connect(self.reject)
        # Enter belongs to the field being typed into, not to "commit the whole
        # schema": nothing here is a default button.
        for button in buttons.buttons():
            button.setAutoDefault(False)
            button.setDefault(False)
        footer.addWidget(buttons)
        return footer

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette so a live theme switch reaches this dialog."""
        self._tokens = tokens
        self._delegate.set_tokens(tokens)
        self._preview.set_tokens(tokens)
        for button in (
            self._duplicate_button,
            self._delete_button,
            self._up_button,
            self._down_button,
            self._option_remove,
            self._option_up,
            self._option_down,
        ):
            button.refresh_icon()
        self._list.viewport().update()

    # ------------------------------------------------------------------
    # Loading the working copy
    # ------------------------------------------------------------------

    def _load_from_service(self) -> None:
        """Take a deep copy of the live schema; the dialog never touches it."""
        live = self._service.schema
        self._entries = [
            _FieldEntry(
                uid=uuid4().hex,
                definition=field.model_copy(deep=True),
                original=field.model_copy(deep=True),
            )
            for field in live.fields
        ]
        self._image_fields = [field.model_copy(deep=True) for field in live.image_fields]
        self._label_uid = self._uid_for_name(live.label_field)
        self._external_change = False
        self._name_error_text = ""

        with QSignalBlocker(self._schema_name_edit):
            self._schema_name_edit.setText(live.name)
        self._rebuild_list(select_uid=self._entries[0].uid if self._entries else None)

    def _adopt_fields(self, fields: Sequence[FieldDefinition], label_field: str) -> None:
        """Replace the working fields, e.g. after a JSON import.

        Fields whose name matches a live one keep that field as their
        ``original`` so the edit is still understood as a modification rather
        than a delete plus an add.
        """
        live = self._service.schema
        self._entries = []
        for field in fields:
            existing = live.get(field.name)
            self._entries.append(
                _FieldEntry(
                    uid=uuid4().hex,
                    definition=field.model_copy(deep=True),
                    original=existing.model_copy(deep=True) if existing is not None else None,
                )
            )
        self._label_uid = self._uid_for_name(label_field)
        self._rebuild_list(select_uid=self._entries[0].uid if self._entries else None)

    def _uid_for_name(self, name: str) -> str | None:
        for entry in self._entries:
            if entry.definition.name == name:
                return entry.uid
        return None

    # ------------------------------------------------------------------
    # Field list plumbing
    # ------------------------------------------------------------------

    def _rebuild_list(self, *, select_uid: str | None = None) -> None:
        keep = select_uid if select_uid is not None else self._current_uid()
        self._loading = True
        try:
            self._list.clear()
            for entry in self._entries:
                item = QListWidgetItem()
                item.setFlags(
                    Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsDragEnabled
                )
                self._apply_item_data(item, entry)
                self._list.addItem(item)
        finally:
            self._loading = False

        row = self._row_for_uid(keep)
        if row < 0 and self._entries:
            row = 0
        self._list.setCurrentRow(row)
        if row < 0:
            self._show_entry(None)
        self._after_structure_change()

    def _apply_item_data(self, item: QListWidgetItem, entry: _FieldEntry) -> None:
        definition = entry.definition
        item.setData(_ROLE_UID, entry.uid)
        item.setData(_ROLE_NAME, definition.name)
        item.setData(_ROLE_TYPE, definition.type.label)
        item.setData(_ROLE_REQUIRED, definition.required)
        item.setData(_ROLE_MARKER, entry.marker())
        item.setData(_ROLE_IS_LABEL, entry.uid == self._label_uid)
        lines = [text for text in (definition.description, entry.marker_tooltip()) if text]
        item.setToolTip("\n".join(lines))

    def _row_for_uid(self, uid: str | None) -> int:
        if uid is None:
            return -1
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item is not None and item.data(_ROLE_UID) == uid:
                return row
        return -1

    def _index_for_uid(self, uid: str | None) -> int:
        for index, entry in enumerate(self._entries):
            if entry.uid == uid:
                return index
        return -1

    def _current_uid(self) -> str | None:
        item = self._list.currentItem()
        return None if item is None else str(item.data(_ROLE_UID))

    def _current_entry(self) -> _FieldEntry | None:
        index = self._index_for_uid(self._current_uid())
        return self._entries[index] if index >= 0 else None

    def _on_current_item_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if self._loading:
            return
        uid = None if current is None else str(current.data(_ROLE_UID))
        index = self._index_for_uid(uid)
        self._show_entry(self._entries[index] if index >= 0 else None)

    def _on_rows_moved(self, *_args: Any) -> None:
        """Re-derive the working order after a drag, keyed by the row uids."""
        if self._loading:
            return
        order: list[str] = []
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item is not None:
                order.append(str(item.data(_ROLE_UID)))
        by_uid = {entry.uid: entry for entry in self._entries}
        reordered = [by_uid[uid] for uid in order if uid in by_uid]
        if len(reordered) == len(self._entries):
            self._entries = reordered
        self._after_structure_change()

    def _after_structure_change(self) -> None:
        self._refresh_label_combo()
        self._update_list_buttons()
        self._update_summary()
        self._update_apply_state()
        self._schedule_preview()

    def _update_list_buttons(self) -> None:
        entry = self._current_entry()
        has_selection = entry is not None
        index = self._index_for_uid(entry.uid) if entry is not None else -1
        for button, enabled, reason in (
            (self._duplicate_button, has_selection, "Select a field to duplicate it."),
            (self._delete_button, has_selection, "Select a field to delete it."),
            (self._up_button, index > 0, "The first field cannot move up."),
            (
                self._down_button,
                0 <= index < len(self._entries) - 1,
                "The last field cannot move down.",
            ),
        ):
            button.setEnabled(bool(enabled))
            if not enabled:
                button.setToolTip(reason if has_selection else "Select a field first.")
        if has_selection:
            self._duplicate_button.setToolTip("Duplicate the selected field")
            self._delete_button.setToolTip("Delete the selected field")
            if index > 0:
                self._up_button.setToolTip("Move the selected field up")
            if 0 <= index < len(self._entries) - 1:
                self._down_button.setToolTip("Move the selected field down")

    # ------------------------------------------------------------------
    # Add / duplicate / delete / move
    # ------------------------------------------------------------------

    def _on_add_field(self) -> None:
        try:
            taken = [entry.definition.name for entry in self._entries]
            definition = FieldDefinition(name=_unique_name("new_field", taken))
            entry = _FieldEntry(uid=uuid4().hex, definition=definition)
            index = self._index_for_uid(self._current_uid())
            position = len(self._entries) if index < 0 else index + 1
            self._entries.insert(position, entry)
            self._rebuild_list(select_uid=entry.uid)
            self._name_edit.setFocus()
            self._name_edit.selectAll()
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("The field could not be added", exc)

    def _on_duplicate_field(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        try:
            taken = [item.definition.name for item in self._entries]
            copy = entry.definition.model_copy(deep=True)
            copy.name = _unique_name(f"{entry.definition.name}_copy", taken)
            duplicate = _FieldEntry(uid=uuid4().hex, definition=copy)
            self._entries.insert(self._index_for_uid(entry.uid) + 1, duplicate)
            self._rebuild_list(select_uid=duplicate.uid)
        except Exception as exc:  # noqa: BLE001
            self._report_error("The field could not be duplicated", exc)

    def _on_delete_field(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        name = entry.definition.name
        detail = ""
        if entry.original is not None:
            try:
                impact = self._service.schema_change_impact(entry.original.name, "Delete")
                if impact.affected_annotations:
                    detail = (
                        f"\n\n{impact.describe()} Those values are deleted when you apply."
                    )
            except Exception as exc:  # noqa: BLE001 - a count must never block a delete
                log_exception(logger, "Schema impact scan failed", exc, field=name)

        answer = QMessageBox.question(
            self,
            "Delete field?",
            f"Remove '{name}' from the schema?{detail}\n\n"
            "Nothing is written to the project until you press Apply changes.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        index = self._index_for_uid(entry.uid)
        del self._entries[index]
        if self._label_uid == entry.uid:
            self._label_uid = None
        following = self._entries[min(index, len(self._entries) - 1)] if self._entries else None
        self._rebuild_list(select_uid=following.uid if following else None)

    def _move_current(self, delta: int) -> None:
        uid = self._current_uid()
        index = self._index_for_uid(uid)
        target = index + delta
        if index < 0 or not 0 <= target < len(self._entries):
            return
        self._entries.insert(target, self._entries.pop(index))
        self._rebuild_list(select_uid=uid)

    # ------------------------------------------------------------------
    # Property editor
    # ------------------------------------------------------------------

    def _show_entry(self, entry: _FieldEntry | None) -> None:
        self._editor_scroll.setVisible(entry is not None)
        self._editor_empty.setVisible(entry is None)
        self._update_list_buttons()
        if entry is None:
            self._clear_default_editor()
            self._set_name_error("")
            return

        self._loading = True
        try:
            self._name_edit.setText(entry.definition.name)
            self._description_edit.setText(entry.definition.description)
            index = self._type_combo.findData(entry.definition.type.value)
            self._type_combo.setCurrentIndex(max(0, index))
            self._required_check.setChecked(entry.definition.required)
            self._badge_check.setChecked(entry.definition.show_in_badge)
            self._collapsed_check.setChecked(entry.definition.collapsed)
            self._default_check.setChecked(entry.definition.default is not None)
            self._update_conditional_cards(entry)
            self._refresh_widget_combo(entry)
            self._rebuild_default_editor(entry)
            self._refresh_options_list(entry)
            self._load_range(entry)
            self._load_value_type(entry)
        finally:
            self._loading = False
        self._set_name_error("")

    def _update_conditional_cards(self, entry: _FieldEntry) -> None:
        field_type = entry.definition.type
        self._options_card.setVisible(field_type is FieldType.ENUM)
        self._range_card.setVisible(field_type.is_numeric)
        self._object_card.setVisible(field_type is FieldType.OBJECT)

    def _update_definition(self, entry: _FieldEntry, **changes: Any) -> str:
        """Validate a change against the model before adopting it.

        Going through ``model_validate`` rather than attribute assignment keeps
        every rejection in one place, so an impossible edit shows an inline
        message instead of raising out of a slot.
        """
        data = entry.definition.model_dump()
        data.update(changes)
        try:
            entry.definition = FieldDefinition.model_validate(data)
        except ValidationError as exc:
            return _validation_message(exc)
        self._after_field_change(entry)
        return ""

    def _after_field_change(self, entry: _FieldEntry) -> None:
        row = self._row_for_uid(entry.uid)
        item = self._list.item(row) if row >= 0 else None
        if item is not None:
            self._apply_item_data(item, entry)
            self._list.viewport().update()
        self._refresh_label_combo()
        self._update_summary()
        self._schedule_preview()

    def _set_name_error(self, message: str) -> None:
        self._name_error_text = message
        self._name_error.setText(message)
        self._name_error.setVisible(bool(message))
        set_property(self._name_edit, "state", "invalid" if message else "")
        self._update_apply_state()

    def _update_apply_state(self) -> None:
        problem = self._name_error_text or self._rename_chain_problem()
        self._apply_button.setEnabled(not problem)
        self._apply_button.setToolTip(
            problem or "Write the schema to the project as a single undo step."
        )

    def _on_name_edited(self, text: str) -> None:
        if self._loading:
            return
        entry = self._current_entry()
        if entry is None:
            return
        taken = [
            item.definition.name for item in self._entries if item.uid != entry.uid
        ]
        problem = _name_problem(text, taken=taken)
        if problem:
            self._set_name_error(problem)
            return
        error = self._update_definition(entry, name=text.strip())
        self._set_name_error(error)

    def _on_description_edited(self, text: str) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        self._update_definition(entry, description=text)

    def _on_required_toggled(self, checked: bool) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        self._update_definition(entry, required=checked)

    def _on_badge_toggled(self, checked: bool) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        self._update_definition(entry, show_in_badge=checked)

    def _on_collapsed_toggled(self, checked: bool) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        self._update_definition(entry, collapsed=checked)

    def _on_type_changed(self, _index: int) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        raw = self._type_combo.currentData()
        try:
            new_type = FieldType(str(raw))
        except ValueError:
            return
        if new_type is entry.definition.type:
            return

        changes: dict[str, Any] = {"type": new_type}
        if entry.definition.default is not None:
            # A default that cannot survive the new type would make the field
            # permanently invalid, so drop it rather than carry it over.
            probe = entry.definition.model_copy(update={"type": new_type})
            try:
                changes["default"] = probe.coerce(entry.definition.default)
            except (ValueError, TypeError):
                changes["default"] = None
        error = self._update_definition(entry, **changes)
        if error:
            QMessageBox.warning(self, "Type not changed", error)
            self._show_entry(entry)
            return

        self._loading = True
        try:
            self._default_check.setChecked(entry.definition.default is not None)
            self._update_conditional_cards(entry)
            self._rebuild_default_editor(entry)
            self._refresh_options_list(entry)
            self._load_range(entry)
            self._load_value_type(entry)
            self._refresh_widget_combo(entry)
        finally:
            self._loading = False

    # -- default value ------------------------------------------------------

    def _clear_default_editor(self) -> None:
        layout = self._default_host.layout()
        if layout is not None:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget() if item is not None else None
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
        self._default_editor = None

    def _rebuild_default_editor(self, entry: _FieldEntry) -> None:
        """Swap in the editor that matches the field's current type."""
        self._clear_default_editor()
        definition = entry.definition
        editor = create_field_editor(definition, self._default_host)
        editor.valueEdited.connect(self._on_default_edited)
        layout = self._default_host.layout()
        if layout is not None:
            layout.addWidget(editor)
        self._default_editor = editor

        value = definition.default if definition.default is not None else definition.default_value()
        try:
            editor.set_value(value)
        except Exception as exc:  # noqa: BLE001 - never let a stored value crash the dialog
            log_exception(logger, "Default editor rejected a value", exc, field=definition.name)

        is_bbox = definition.type is FieldType.BBOX
        self._default_check.setEnabled(not is_bbox)
        self._default_check.setToolTip(
            "A box is drawn on the canvas, so it has no default value."
            if is_bbox
            else "Without one, a new object starts from the empty value for the type."
        )
        editor.setEnabled(self._default_check.isChecked() and not is_bbox)

    def _on_default_enabled(self, checked: bool) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        if self._default_editor is not None:
            self._default_editor.setEnabled(checked)
        if checked:
            value = (
                self._default_editor.value()
                if self._default_editor is not None
                else entry.definition.default_value()
            )
            error = self._update_definition(entry, default=value)
        else:
            error = self._update_definition(entry, default=None)
        if error:
            QMessageBox.warning(self, "Default not set", error)

    def _on_default_edited(self, _path: str, value: Any) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        if not self._default_check.isChecked():
            return
        error = self._update_definition(entry, default=value)
        if error:
            QMessageBox.warning(self, "Default not set", error)

    # -- choices ------------------------------------------------------------

    def _refresh_options_list(self, entry: _FieldEntry) -> None:
        with QSignalBlocker(self._options_list):
            self._options_list.clear()
            for option in entry.definition.options:
                item = QListWidgetItem(option)
                item.setFlags(
                    item.flags() | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsDragEnabled
                )
                self._options_list.addItem(item)
        self._update_option_buttons()

    def _update_option_buttons(self) -> None:
        row = self._options_list.currentRow()
        count = self._options_list.count()
        selected = row >= 0
        self._option_remove.setEnabled(selected)
        self._option_remove.setToolTip(
            "Remove the selected choice" if selected else "Select a choice first."
        )
        self._option_up.setEnabled(row > 0)
        self._option_up.setToolTip(
            "Move the selected choice up" if row > 0 else "Already at the top."
        )
        self._option_down.setEnabled(0 <= row < count - 1)
        self._option_down.setToolTip(
            "Move the selected choice down"
            if 0 <= row < count - 1
            else "Already at the bottom."
        )

    def _options_from_list(self) -> list[str]:
        values: list[str] = []
        for row in range(self._options_list.count()):
            item = self._options_list.item(row)
            if item is None:
                continue
            text = item.text().strip()
            if text and text not in values:
                values.append(text)
        return values

    def _write_options(self, entry: _FieldEntry, values: Sequence[str]) -> None:
        error = self._update_definition(entry, options=list(values))
        if error:
            QMessageBox.warning(self, "Choices not updated", error)
        self._refresh_options_list(entry)

    def _on_option_item_changed(self, _item: QListWidgetItem) -> None:
        if self._loading or self._current_entry() is None:
            return
        # Normalising the list rebuilds its items, which would delete the item
        # this signal is still travelling through: do it on the next turn.
        QTimer.singleShot(0, self._commit_options_edit)

    def _on_options_moved(self, *_args: Any) -> None:
        if self._loading or self._current_entry() is None:
            return
        QTimer.singleShot(0, self._commit_options_edit)

    def _commit_options_edit(self) -> None:
        """Adopt whatever the choice list now shows (trimmed and de-duplicated)."""
        entry = self._current_entry()
        if entry is None or entry.definition.type is not FieldType.ENUM:
            return
        values = self._options_from_list()
        if values == list(entry.definition.options):
            return
        self._write_options(entry, values)

    def _on_add_option(self) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        values = list(entry.definition.options)
        values.append(_unique_name("choice", values))
        self._write_options(entry, values)
        row = self._options_list.count() - 1
        if row >= 0:
            self._options_list.setCurrentRow(row)
            item = self._options_list.item(row)
            if item is not None:
                self._options_list.editItem(item)

    def _on_remove_option(self) -> None:
        entry = self._current_entry()
        row = self._options_list.currentRow()
        if entry is None or row < 0:
            return
        values = list(entry.definition.options)
        if row >= len(values):
            return
        del values[row]
        self._write_options(entry, values)
        if values:
            self._options_list.setCurrentRow(min(row, len(values) - 1))

    def _move_option(self, delta: int) -> None:
        entry = self._current_entry()
        row = self._options_list.currentRow()
        if entry is None or row < 0:
            return
        values = list(entry.definition.options)
        target = row + delta
        if not 0 <= target < len(values):
            return
        values.insert(target, values.pop(row))
        self._write_options(entry, values)
        self._options_list.setCurrentRow(target)

    def _on_collect_values(self) -> None:
        """Offer the distinct values the data already uses for this field.

        Right after an import this is the fastest way to turn a free-text key
        into a proper choice list without typing the vocabulary out by hand.
        """
        entry = self._current_entry()
        if entry is None:
            return
        key = entry.original_name or entry.definition.name
        try:
            counts: Counter[str] = Counter()
            for record in self._service.dataset.images:
                for annotation in record.annotations:
                    if not annotation.has_field(key):
                        continue
                    for text in _iter_scalar_texts(annotation.get_field(key)):
                        counts[text] += 1
        except Exception as exc:  # noqa: BLE001
            self._report_error("The dataset could not be scanned", exc)
            return

        if not counts:
            QMessageBox.information(
                self,
                "Nothing to collect",
                f"No annotation stores a value for '{key}' yet.",
            )
            return

        existing = set(entry.definition.options)
        missing = [(value, count) for value, count in counts.most_common() if value not in existing]
        if not missing:
            QMessageBox.information(
                self,
                "Nothing to collect",
                f"All {len(counts)} distinct value(s) found for '{key}' are already choices.",
            )
            return

        truncated = len(missing) > _MAX_COLLECTED_VALUES
        dialog = CollectValuesDialog(
            missing[:_MAX_COLLECTED_VALUES], entry.definition.name, self._tokens, self
        )
        if truncated:
            dialog.setWindowTitle(
                f"Collect choices for '{entry.definition.name}' "
                f"(showing the {_MAX_COLLECTED_VALUES} most common)"
            )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dialog.selected_values()
        if chosen:
            self._write_options(entry, list(entry.definition.options) + chosen)

    # -- range and object values -------------------------------------------

    def _load_range(self, entry: _FieldEntry) -> None:
        definition = entry.definition
        is_integer = definition.type is FieldType.INTEGER
        with QSignalBlocker(self._min_check), QSignalBlocker(self._min_spin), QSignalBlocker(
            self._max_check
        ), QSignalBlocker(self._max_spin):
            for spin in (self._min_spin, self._max_spin):
                spin.setDecimals(0 if is_integer else 3)
                spin.setSingleStep(1.0 if is_integer else 0.1)
            self._min_check.setChecked(definition.minimum is not None)
            self._min_spin.setValue(float(definition.minimum or 0.0))
            self._max_check.setChecked(definition.maximum is not None)
            self._max_spin.setValue(float(definition.maximum or 0.0))
        self._min_spin.setEnabled(definition.minimum is not None)
        self._max_spin.setEnabled(definition.maximum is not None)
        self._range_error.setVisible(False)

    def _on_range_changed(self, *_args: Any) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        self._min_spin.setEnabled(self._min_check.isChecked())
        self._max_spin.setEnabled(self._max_check.isChecked())
        minimum = self._min_spin.value() if self._min_check.isChecked() else None
        maximum = self._max_spin.value() if self._max_check.isChecked() else None
        if minimum is not None and maximum is not None and minimum > maximum:
            self._range_error.setText("The minimum must not be above the maximum.")
            self._range_error.setVisible(True)
            return
        error = self._update_definition(entry, minimum=minimum, maximum=maximum)
        self._range_error.setText(error)
        self._range_error.setVisible(bool(error))

    def _load_value_type(self, entry: _FieldEntry) -> None:
        value_type = entry.definition.value_type
        with QSignalBlocker(self._value_type_combo):
            index = self._value_type_combo.findData(
                value_type.value if value_type is not None else ""
            )
            self._value_type_combo.setCurrentIndex(max(0, index))

    def _on_value_type_changed(self, _index: int) -> None:
        entry = self._current_entry()
        if self._loading or entry is None:
            return
        raw = str(self._value_type_combo.currentData() or "")
        try:
            value_type = FieldType(raw) if raw else None
        except ValueError:
            return
        error = self._update_definition(entry, value_type=value_type)
        if error:
            QMessageBox.warning(self, "Value type not changed", error)

    # ------------------------------------------------------------------
    # Label field, summary, preview
    # ------------------------------------------------------------------

    def _refresh_label_combo(self) -> None:
        with QSignalBlocker(self._label_combo):
            self._label_combo.clear()
            self._label_combo.addItem("(no label field)", "")
            for entry in self._entries:
                self._label_combo.addItem(entry.definition.name, entry.uid)
            index = self._label_combo.findData(self._label_uid or "")
            self._label_combo.setCurrentIndex(max(0, index))

    def _on_label_field_changed(self, _index: int) -> None:
        if self._loading:
            return
        data = self._label_combo.currentData()
        self._label_uid = str(data) if data else None
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item is None:
                continue
            item.setData(_ROLE_IS_LABEL, item.data(_ROLE_UID) == self._label_uid)
        self._list.viewport().update()
        self._update_summary()
        self._schedule_preview()

    def _on_schema_name_edited(self, _text: str) -> None:
        if self._loading:
            return
        self._update_summary()

    def _label_field_name(self) -> str:
        index = self._index_for_uid(self._label_uid)
        return self._entries[index].definition.name if index >= 0 else ""

    def _schema_name(self) -> str:
        return self._schema_name_edit.text().strip() or "Dataset schema"

    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    def _refresh_preview(self) -> None:
        try:
            schema = self._build_schema()
            sample, source = self._sample_annotation()
            values = self._preview_values(sample)
            badges: list[tuple[str, str]] = []
            label = self._label_field_name()
            for name in schema.badge_fields():
                text = _render_sample(values.get(name), 22)
                if text:
                    badges.append((text, "info" if name == label else "neutral"))
            self._preview.render_schema(schema, values, source, badges)
        except Exception as exc:  # noqa: BLE001 - the preview must never break the dialog
            log_exception(logger, "Schema preview failed", exc)

    def _sample_annotation(self) -> tuple[Annotation, str]:
        """The first real annotation, or a synthetic one to render defaults."""
        for record in self._service.dataset.images:
            for annotation in record.annotations:
                return annotation, f"Sample: {record.file_name}"
        synthetic = Annotation(bbox=BBox(x1=24.0, y1=18.0, x2=196.0, y2=132.0))
        return synthetic, "No annotations yet - showing what a new object would look like."

    def _preview_values(self, sample: Annotation) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for entry in self._entries:
            definition = entry.definition
            key = entry.original_name or definition.name
            value: Any = None
            if definition.type is FieldType.BBOX:
                value = sample.bbox.to_list() if sample.bbox is not None else None
            elif sample.has_field(key):
                value = sample.get_field(key)
            if value is None:
                value = definition.default_value()
            else:
                try:
                    value = definition.coerce(value)
                except (ValueError, TypeError):
                    value = definition.default_value()
            values[definition.name] = value
        return values

    def _update_summary(self) -> None:
        changes = self._pending_changes()
        count = len(self._entries)
        noun = "field" if count == 1 else "fields"
        detail = ", ".join(changes) if changes else "no pending changes"
        text = f"{count} {noun} - {detail}"
        if self._external_change:
            # The warning has to survive every later edit, or the next keystroke
            # would quietly hide the fact that the project moved underneath us.
            text += "   |   The project schema changed elsewhere - revert to load it."
        set_property(self._summary, "role", "warning" if self._external_change else "muted")
        self._summary.setText(text)
        self._revert_button.setEnabled(bool(changes))
        self._revert_button.setToolTip(
            "Throw away the edits made in this dialog."
            if changes
            else "Nothing has been changed yet."
        )

    def _pending_changes(self) -> list[str]:
        """Human-readable list of what Apply would do, used by the footer."""
        live = self._service.schema
        migrations, removed, retyped = self._diff()
        added = sum(1 for entry in self._entries if entry.is_new)
        edited = sum(1 for entry in self._entries if entry.marker() == "edited")

        changes: list[str] = []
        if added:
            changes.append(f"{added} added")
        if migrations:
            changes.append(f"{len(migrations)} renamed")
        if retyped:
            changes.append(f"{len(retyped)} retyped")
        if removed:
            changes.append(f"{len(removed)} removed")
        if edited:
            changes.append(f"{edited} edited")
        if self._order_changed():
            changes.append("reordered")
        if self._label_field_name() != live.label_field:
            changes.append("label field changed")
        if self._schema_name() != live.name:
            changes.append("schema renamed")
        # Not editable here, but an imported file brings its own set along, and
        # Apply writes them: an unreported change would make Revert and the
        # close-confirmation think there is nothing to lose.
        if self._image_fields != list(live.image_fields):
            changes.append("image fields changed")
        return changes

    def _order_changed(self) -> bool:
        """True when the surviving fields are no longer in their live order."""
        kept = [entry.original.name for entry in self._entries if entry.original is not None]
        kept_set = set(kept)
        expected = [field.name for field in self._service.schema.fields if field.name in kept_set]
        return kept != expected

    # ------------------------------------------------------------------
    # Diff and commit
    # ------------------------------------------------------------------

    def _diff(self) -> tuple[dict[str, str], list[str], list[tuple[str, str, str]]]:
        """``(renames, removed field names, retyped fields)`` against the live schema."""
        live = self._service.schema
        migrations: dict[str, str] = {}
        retyped: list[tuple[str, str, str]] = []
        kept: set[str] = set()

        for entry in self._entries:
            if entry.original is None:
                continue
            kept.add(entry.original.name)
            if entry.is_renamed:
                migrations[entry.original.name] = entry.definition.name
            if entry.is_retyped:
                retyped.append(
                    (
                        entry.original.name,
                        entry.original.type.label,
                        entry.definition.type.label,
                    )
                )

        new_names = {entry.definition.name for entry in self._entries}
        removed = [
            field.name
            for field in live.fields
            if field.name not in kept
            # Deleted and re-created under the same name: the data still fits,
            # so dropping it would be a surprise rather than a service.
            and field.name not in new_names
            # A rename target: removals run after migrations, so removing this
            # name would delete the values the rename just moved into it.
            and field.name not in migrations.values()
        ]
        return migrations, removed, retyped

    def _build_schema(self) -> DatasetSchema:
        live = self._service.schema
        return DatasetSchema(
            version=live.version,
            name=self._schema_name(),
            fields=[entry.definition.model_copy(deep=True) for entry in self._entries],
            label_field=self._label_field_name(),
            image_fields=[field.model_copy(deep=True) for field in self._image_fields],
        )

    def _structural_problem(self) -> str:
        """First reason the working copy cannot become a schema."""
        seen: set[str] = set()
        for entry in self._entries:
            name = entry.definition.name
            problem = _name_problem(name, taken=seen)
            if problem:
                return f"'{name or '(unnamed)'}': {problem}"
            seen.add(name)
        return ""

    def _rename_chain_problem(self) -> str:
        """Why the pending renames cannot be migrated in a single command.

        ``SetSchemaCommand`` walks ``field_migrations`` in order and undo walks
        the *same* order, so a rename whose target is itself being renamed away
        ('a'->'b' together with 'b'->'c') destroys one field's values on redo and
        cannot restore them on undo, whichever order the map is built in. Two
        separate applies are safe, so ask for that instead of losing data.
        """
        migrations, _removed, _retyped = self._diff()
        chained = sorted(set(migrations) & set(migrations.values()))
        if not chained:
            return ""
        target = chained[0]
        source = next(old for old, new in migrations.items() if new == target)
        return (
            f"'{source}' is being renamed to '{target}', but '{target}' is itself being "
            f"renamed to '{migrations[target]}'. Moving both sets of values at once would "
            f"overwrite one of them, so apply the '{target}' rename on its own first."
        )

    def _on_apply(self) -> None:
        if self._name_error_text:
            QMessageBox.warning(self, "Field name is not valid", self._name_error_text)
            self._name_edit.setFocus()
            return
        problem = self._structural_problem()
        if problem:
            QMessageBox.warning(self, "Schema is not valid", problem)
            return
        chain = self._rename_chain_problem()
        if chain:
            QMessageBox.warning(self, "Renames overlap", chain)
            return

        try:
            changes = self._pending_changes()
            new_schema = self._build_schema()
            migrations, removed, retyped = self._diff()
            impacts: list[SchemaChangeImpact] = [
                self._service.schema_change_impact(name, "Delete") for name in removed
            ]
            impacts.extend(
                self._service.schema_change_impact(name, "Change type")
                for name, _old, _new in retyped
            )
            overwrites = [
                self._service.schema_change_impact(name, "Overwrite")
                for name in migrations.values()
                if name in set(self._service.schema.field_names)
            ]
        except Exception as exc:  # noqa: BLE001 - a slot must not raise
            self._report_error("The schema could not be prepared", exc)
            return

        # Renaming onto the name of a field deleted in this dialog writes the
        # migrated values on top of whatever is stored there. That name cannot
        # go into ``removed_fields`` (removals run after the migration and would
        # delete the values it just moved), so the old values would be lost with
        # no way for undo to bring them back. Refuse instead of half-doing it.
        clobbered = next((i for i in overwrites if i.affected_annotations > 0), None)
        if clobbered is not None:
            source = next(
                old for old, new in migrations.items() if new == clobbered.field_name
            )
            QMessageBox.warning(
                self,
                "Rename would overwrite stored values",
                f"'{source}' is being renamed to '{clobbered.field_name}', and "
                f"{clobbered.affected_annotations} annotation(s) still store a value "
                f"under '{clobbered.field_name}'.\n\nThose values would be replaced and "
                "could not be brought back by undo. Apply the deletion of "
                f"'{clobbered.field_name}' on its own first, then rename.",
            )
            return

        if impacts:
            confirmation = SchemaImpactDialog(impacts, self._tokens, self)
            if confirmation.exec() != QDialog.DialogCode.Accepted:
                return

        try:
            self._applying = True
            self._service.apply_schema(
                new_schema, field_migrations=migrations, removed_fields=removed
            )
        except Exception as exc:  # noqa: BLE001
            self._report_error("The schema could not be applied", exc)
            return
        finally:
            self._applying = False

        self._applied = True
        detail = ", ".join(changes) if changes else "no field changes"
        logger.info("Applied schema: %s", detail)
        self._service.emit_status(f"Schema updated ({detail}).", Severity.INFO)
        self.schemaApplied.emit(new_schema)
        self.accept()

    def _on_revert(self) -> None:
        if self._pending_changes():
            answer = QMessageBox.question(
                self,
                "Discard schema edits?",
                "Every change made in this dialog is thrown away and the project's "
                "current schema is reloaded. The images and annotations are untouched.",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                return
        self._load_from_service()

    def reject(self) -> None:
        """Confirm before throwing away pending edits (Esc lands here too)."""
        if not self._applied and self._pending_changes():
            answer = QMessageBox.question(
                self,
                "Close without applying?",
                "The schema edits made here will be lost. The images and their "
                "annotations are not affected.",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                return
        super().reject()

    @property
    def was_applied(self) -> bool:
        """True once the edit has been committed through the service."""
        return self._applied

    def _report_error(self, message: str, exc: BaseException) -> None:
        log_exception(logger, message, exc)
        QMessageBox.critical(self, "Schema Manager", f"{message}.\n\n{exc}")

    def _on_external_schema_change(self, _schema: object) -> None:
        """Another part of the app changed the schema while this dialog is open."""
        if self._applying or self._applied:
            return
        if not self._pending_changes():
            self._load_from_service()
            return
        self._external_change = True
        self._update_summary()

    # ------------------------------------------------------------------
    # Import / export / infer
    # ------------------------------------------------------------------

    def _default_directory(self) -> Path:
        project_dir = self._service.project.project_dir
        return project_dir if project_dir is not None else Path.home()

    def _on_export(self) -> None:
        problem = self._name_error_text or self._structural_problem()
        if problem:
            QMessageBox.warning(self, "Schema is not valid", f"Fix this first: {problem}")
            return
        suggested = self._default_directory() / f"{sanitize_filename(self._schema_name())}.json"
        path_text, _selected = QFileDialog.getSaveFileName(
            self, "Export schema", str(suggested), JSON_FILE_FILTER
        )
        if not path_text:
            return
        target = Path(path_text)
        try:
            write_json_atomic(target, self._build_schema().model_dump(mode="json"))
        except (OSError, JsonError, TypeError, ValueError) as exc:
            self._report_error("The schema could not be written", exc)
            return
        QMessageBox.information(
            self, "Schema exported", f"The schema being edited was written to:\n{target}"
        )

    def _on_import(self) -> None:
        path_text, _selected = QFileDialog.getOpenFileName(
            self, "Import schema", str(self._default_directory()), JSON_FILE_FILTER
        )
        if not path_text:
            return
        source = Path(path_text)
        data, error = read_json_safe(source)
        if error:
            QMessageBox.critical(
                self, "Schema not imported", f"{source.name} could not be read.\n\n{error}"
            )
            return
        # Every DatasetSchema field has a default and pydantic ignores unknown
        # keys, so *any* JSON object validates into an empty schema. Without
        # this shape check, importing an unrelated file would silently wipe the
        # field list instead of reporting that the file is not a schema.
        if not isinstance(data, dict) or not isinstance(data.get("fields"), list):
            QMessageBox.critical(
                self,
                "Schema not imported",
                f"{source.name} is not a dataset schema.\n\nA schema file is a JSON "
                "object with a 'fields' list; export one from this dialog to see the "
                "shape it expects.",
            )
            return

        try:
            imported = DatasetSchema.model_validate(data)
        except ValidationError as exc:
            QMessageBox.critical(
                self,
                "Schema not imported",
                f"{source.name} is not a dataset schema.\n\n{_validation_message(exc)}",
            )
            return

        if self._pending_changes():
            answer = QMessageBox.question(
                self,
                "Replace the fields being edited?",
                f"{source.name} defines {len(imported.fields)} field(s). The edits made "
                "in this dialog will be replaced by them.\n\nThe project schema is only "
                "changed when you apply.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        self._image_fields = [field.model_copy(deep=True) for field in imported.image_fields]
        with QSignalBlocker(self._schema_name_edit):
            self._schema_name_edit.setText(imported.name)
        self._adopt_fields(imported.fields, imported.label_field)

    def _annotation_records(self) -> Iterator[dict[str, Any]]:
        """Stream annotation records so inference can stop at its sample limit."""
        for record in self._service.dataset.images:
            for annotation in record.annotations:
                yield annotation.to_record(include_metadata=False)

    def _on_infer(self) -> None:
        try:
            inferred = infer_schema_from_records(
                self._annotation_records(), name="Inferred schema"
            )
        except Exception as exc:  # noqa: BLE001
            self._report_error("The dataset could not be inspected", exc)
            return

        if not inferred.fields:
            QMessageBox.information(
                self,
                "Nothing to infer",
                "There are no annotations to learn a schema from yet.",
            )
            return

        # A renamed field's old key is still sitting in the annotations, but
        # offering it back would resurrect the field the user just renamed.
        existing = {entry.definition.name for entry in self._entries}
        existing.update(
            name for name in (entry.original_name for entry in self._entries) if name
        )
        missing = [field for field in inferred.fields if field.name not in existing]
        if not missing:
            QMessageBox.information(
                self,
                "Nothing to add",
                "Every key found in the annotations is already a field in this schema.",
            )
            return

        dialog = InferredFieldsDialog(
            missing,
            self._tokens,
            self,
            title="Fields found in the dataset",
            intro=(
                f"{len(missing)} key(s) appear in the annotations but not in the schema. "
                "Types and choices are guessed from the values; tick the ones to add."
            ),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dialog.selected_fields()
        if not chosen:
            return

        last_uid: str | None = None
        for definition in chosen:
            entry = _FieldEntry(uid=uuid4().hex, definition=definition.model_copy(deep=True))
            self._entries.append(entry)
            last_uid = entry.uid
        self._rebuild_list(select_uid=last_uid)


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------


def edit_schema(
    service: DatasetService,
    tokens: DesignTokens,
    parent: QWidget | None = None,
) -> bool:
    """Run the Schema Manager modally.

    Returns:
        ``True`` when a new schema was applied to the project (one undo step),
        ``False`` when the user cancelled or changed nothing.
    """
    dialog = SchemaManagerDialog(service, tokens, parent)
    try:
        dialog.exec()
        return dialog.was_applied
    finally:
        dialog.deleteLater()
