"""Create or edit one schema field.

The full Schema Manager is the right place to reorganise a whole schema. This
is the fast path: the annotator is looking at a field in the inspector, wants
it renamed, retyped or shown as radio buttons, and should not have to leave the
form to do it.

It is also used recursively to edit the sub-fields of an ``object`` field.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.constants import FieldType, WidgetStyle
from app.models.schema import FieldDefinition, is_valid_field_name
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import Card, IconButton, SectionHeader, set_property
from app.ui.widgets.field_editors import FieldRow, create_field_editor
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["FieldEditorDialog", "edit_field_definition"]


class FieldEditorDialog(QDialog):
    """Edit a single :class:`FieldDefinition`.

    Works on a deep copy; :meth:`definition` returns the edited field only
    after the dialog is accepted, so cancelling can never half-apply a change.
    """

    def __init__(
        self,
        definition: FieldDefinition | None,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        existing_names: Sequence[str] = (),
        collect_values: Callable[[str], list[str]] | None = None,
        title: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._creating = definition is None
        self._original_name = definition.name if definition else ""
        self._definition = (
            definition.model_copy(deep=True)
            if definition
            else FieldDefinition(name=_unused_name(existing_names))
        )
        self._existing = {n for n in existing_names if n != self._original_name}
        self._collect_values = collect_values
        self._default_editor: Any = None
        self._ready = False

        self.setWindowTitle(title or ("Add field" if self._creating else "Edit field"))
        self.setMinimumSize(560, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(10)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget(scroll)
        self._body = QVBoxLayout(body)
        self._body.setContentsMargins(0, 0, 8, 0)
        self._body.setSpacing(10)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)

        self._build_basics()
        self._build_appearance()
        self._build_choices()
        self._build_numeric()
        self._build_children()
        self._build_default()
        self._body.addStretch(1)

        self._error = QLabel("", self)
        self._error.setProperty("role", "error")
        self._error.setWordWrap(True)
        self._error.setVisible(False)
        layout.addWidget(self._error)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            "Add field" if self._creating else "Save"
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty("variant", "primary")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._ready = True
        self._load()
        self._refresh_visibility()

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------

    def _build_basics(self) -> None:
        card = Card(None, margins=(12, 10, 12, 10), spacing=8)
        card.add(SectionHeader("Field", card))

        self._name_edit = QLineEdit(card)
        self._name_edit.setPlaceholderText("field_name")
        self._name_edit.textChanged.connect(self._validate_name)
        card.add(_labelled("Name", self._name_edit, card))

        self._name_hint = QLabel("", card)
        self._name_hint.setProperty("role", "muted")
        self._name_hint.setWordWrap(True)
        card.add(self._name_hint)

        self._type_combo = QComboBox(card)
        for field_type in FieldType:
            if field_type is FieldType.BBOX:
                continue  # bbox is a reserved key, not a user-definable field
            self._type_combo.addItem(field_type.label, field_type)
        self._type_combo.currentIndexChanged.connect(self._on_type_changed)
        card.add(_labelled("Type", self._type_combo, card))

        self._description_edit = QLineEdit(card)
        self._description_edit.setPlaceholderText("Shown as a tooltip and sent to the model")
        card.add(_labelled("Description", self._description_edit, card))

        self._required_check = QCheckBox("Required — validation flags this when empty", card)
        card.add(self._required_check)

        self._badge_check = QCheckBox("Show on the canvas badge next to the box", card)
        card.add(self._badge_check)

        self._body.addWidget(card)

    def _build_appearance(self) -> None:
        self._appearance_card = Card(None, margins=(12, 10, 12, 10), spacing=6)
        self._appearance_card.add(SectionHeader("Appearance", self._appearance_card))

        self._widget_combo = QComboBox(self._appearance_card)
        self._widget_combo.currentIndexChanged.connect(self._on_widget_changed)
        self._appearance_card.add(
            _labelled("Shown as", self._widget_combo, self._appearance_card)
        )

        self._widget_hint = QLabel("", self._appearance_card)
        self._widget_hint.setProperty("role", "muted")
        self._widget_hint.setWordWrap(True)
        self._appearance_card.add(self._widget_hint)

        self._collapsed_check = QCheckBox(
            "Collapsed in the inspector by default", self._appearance_card
        )
        self._appearance_card.add(self._collapsed_check)
        self._body.addWidget(self._appearance_card)

    def _build_choices(self) -> None:
        self._choices_card = Card(None, margins=(12, 10, 12, 10), spacing=6)
        self._choices_card.add(SectionHeader("Choices", self._choices_card))

        note = QLabel(
            "The values the annotator can pick. Double-click to rename one.",
            self._choices_card,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        self._choices_card.add(note)

        self._choices_list = QListWidget(self._choices_card)
        self._choices_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._choices_list.setMaximumHeight(150)
        self._choices_list.itemChanged.connect(lambda _i: self._sync_default_editor())
        self._choices_card.add(self._choices_list)

        row = QHBoxLayout()
        row.setSpacing(6)
        self._choice_entry = QLineEdit(self._choices_card)
        self._choice_entry.setPlaceholderText("Add a choice and press Enter…")
        self._choice_entry.returnPressed.connect(self._add_choice)
        row.addWidget(self._choice_entry, 1)

        add = QPushButton("Add", self._choices_card)
        add.setIcon(icon("add", size=13))
        add.clicked.connect(self._add_choice)
        row.addWidget(add)

        remove = QPushButton("Remove", self._choices_card)
        remove.setIcon(icon("remove", size=13))
        remove.clicked.connect(self._remove_choice)
        row.addWidget(remove)

        self._collect_button = QPushButton("Collect from data", self._choices_card)
        self._collect_button.setToolTip(
            "Scan the dataset for values this field already holds and offer the "
            "ones that are missing from this list."
        )
        self._collect_button.clicked.connect(self._collect_from_data)
        row.addWidget(self._collect_button)
        self._choices_card.add_layout(row)

        self._body.addWidget(self._choices_card)

    def _build_numeric(self) -> None:
        self._numeric_card = Card(None, margins=(12, 10, 12, 10), spacing=6)
        self._numeric_card.add(SectionHeader("Range", self._numeric_card))

        self._min_check = QCheckBox("Minimum", self._numeric_card)
        self._min_spin = QDoubleSpinBox(self._numeric_card)
        self._min_spin.setRange(-1e12, 1e12)
        self._min_spin.setDecimals(4)
        self._max_check = QCheckBox("Maximum", self._numeric_card)
        self._max_spin = QDoubleSpinBox(self._numeric_card)
        self._max_spin.setRange(-1e12, 1e12)
        self._max_spin.setDecimals(4)

        for check, spin in ((self._min_check, self._min_spin), (self._max_check, self._max_spin)):
            line = QHBoxLayout()
            line.setSpacing(8)
            line.addWidget(check)
            line.addWidget(spin, 1)
            check.toggled.connect(spin.setEnabled)
            check.toggled.connect(lambda _c: self._refresh_widget_choices())
            spin.setEnabled(False)
            self._numeric_card.add_layout(line)

        hint = QLabel(
            "Setting both a minimum and a maximum lets the field be shown as a slider.",
            self._numeric_card,
        )
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        self._numeric_card.add(hint)
        self._body.addWidget(self._numeric_card)

    def _build_children(self) -> None:
        self._children_card = Card(None, margins=(12, 10, 12, 10), spacing=6)
        self._children_card.add(SectionHeader("Sub-fields", self._children_card))

        note = QLabel(
            "Give this object a fixed shape: each sub-field gets its own name, "
            "type and widget. Leave the list empty to keep a free-form key/value "
            "table instead, which suits arbitrary score sets.",
            self._children_card,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        self._children_card.add(note)

        self._children_list = QListWidget(self._children_card)
        self._children_list.setMaximumHeight(160)
        self._children_list.itemDoubleClicked.connect(lambda _i: self._edit_child())
        self._children_card.add(self._children_list)

        row = QHBoxLayout()
        row.setSpacing(6)
        for text, icon_name, handler in (
            ("Add", "add", self._add_child),
            ("Edit", "edit", self._edit_child),
            ("Remove", "remove", self._remove_child),
            ("Up", "chevron_up", lambda: self._move_child(-1)),
            ("Down", "chevron_down", lambda: self._move_child(1)),
        ):
            button = QPushButton(text, self._children_card)
            button.setIcon(icon(icon_name, size=13))
            button.clicked.connect(handler)
            row.addWidget(button)
        row.addStretch(1)
        self._children_card.add_layout(row)

        self._value_type_combo = QComboBox(self._children_card)
        self._value_type_combo.addItem("Any", None)
        for field_type in (
            FieldType.INTEGER, FieldType.FLOAT, FieldType.BOOLEAN, FieldType.STRING
        ):
            self._value_type_combo.addItem(field_type.label, field_type)
        self._children_card.add(
            _labelled(
                "Table value type", self._value_type_combo, self._children_card
            )
        )
        self._body.addWidget(self._children_card)

    def _build_default(self) -> None:
        self._default_card = Card(None, margins=(12, 10, 12, 10), spacing=6)
        self._default_card.add(SectionHeader("Default value", self._default_card))

        self._default_check = QCheckBox(
            "Give newly created objects an explicit default", self._default_card
        )
        self._default_check.toggled.connect(self._on_default_toggled)
        self._default_card.add(self._default_check)

        self._default_host = QWidget(self._default_card)
        self._default_layout = QVBoxLayout(self._default_host)
        self._default_layout.setContentsMargins(0, 0, 0, 0)
        self._default_host.setVisible(False)
        self._default_card.add(self._default_host)
        self._body.addWidget(self._default_card)

    # ------------------------------------------------------------------
    # Load / collect
    # ------------------------------------------------------------------

    def _load(self) -> None:
        definition = self._definition
        self._name_edit.setText(definition.name)
        index = self._type_combo.findData(definition.type)
        self._type_combo.setCurrentIndex(max(0, index))
        self._description_edit.setText(definition.description)
        self._required_check.setChecked(definition.required)
        self._badge_check.setChecked(definition.show_in_badge)
        self._collapsed_check.setChecked(definition.collapsed)

        self._choices_list.clear()
        for option in definition.options:
            self._add_choice_item(option)

        if definition.minimum is not None:
            self._min_check.setChecked(True)
            self._min_spin.setValue(definition.minimum)
        if definition.maximum is not None:
            self._max_check.setChecked(True)
            self._max_spin.setValue(definition.maximum)

        self._children = [c.model_copy(deep=True) for c in definition.children]
        self._refresh_children_list()
        value_index = self._value_type_combo.findData(definition.value_type)
        self._value_type_combo.setCurrentIndex(max(0, value_index))

        self._refresh_widget_choices()
        widget_index = self._widget_combo.findData(definition.widget)
        self._widget_combo.setCurrentIndex(max(0, widget_index))

        self._default_check.setChecked(definition.default is not None)
        self._sync_default_editor()
        self._validate_name()

    def _collect(self) -> FieldDefinition | None:
        """Build a definition from the form, or ``None`` when invalid."""
        name = self._name_edit.text().strip()
        if not is_valid_field_name(name):
            self._show_error(
                f"'{name}' is not a usable field name. Use letters, digits, "
                "underscores or hyphens, starting with a letter or underscore."
            )
            return None
        if name in self._existing:
            self._show_error(f"A field named '{name}' already exists.")
            return None

        field_type: FieldType = self._type_combo.currentData()
        options = [
            self._choices_list.item(i).text().strip()
            for i in range(self._choices_list.count())
            if self._choices_list.item(i).text().strip()
        ]
        minimum = self._min_spin.value() if self._min_check.isChecked() else None
        maximum = self._max_spin.value() if self._max_check.isChecked() else None
        if minimum is not None and maximum is not None and minimum > maximum:
            self._show_error("The minimum must not be greater than the maximum.")
            return None

        default: Any = None
        if self._default_check.isChecked() and self._default_editor is not None:
            default = self._default_editor.value()

        try:
            return FieldDefinition(
                name=name,
                type=field_type,
                required=self._required_check.isChecked(),
                options=options,
                default=default,
                description=self._description_edit.text().strip(),
                show_in_badge=self._badge_check.isChecked(),
                minimum=minimum,
                maximum=maximum,
                value_type=self._value_type_combo.currentData(),
                children=[c.model_copy(deep=True) for c in self._children],
                widget=self._widget_combo.currentData() or WidgetStyle.AUTO,
                collapsed=self._collapsed_check.isChecked(),
            )
        except Exception as exc:  # noqa: BLE001 - surface pydantic's message
            self._show_error(str(exc))
            return None

    def definition(self) -> FieldDefinition:
        """The edited field. Only meaningful after the dialog was accepted."""
        return self._definition

    @property
    def original_name(self) -> str:
        return self._original_name

    @property
    def was_renamed(self) -> bool:
        return bool(self._original_name) and self._definition.name != self._original_name

    # ------------------------------------------------------------------
    # Reactions
    # ------------------------------------------------------------------

    def _on_type_changed(self, _index: int) -> None:
        if not self._ready:
            return
        self._refresh_widget_choices()
        self._refresh_visibility()
        self._sync_default_editor()

    def _on_widget_changed(self, _index: int) -> None:
        style = self._widget_combo.currentData()
        self._widget_hint.setText(style.hint if isinstance(style, WidgetStyle) else "")
        if self._ready:
            self._refresh_visibility()

    def _refresh_widget_choices(self) -> None:
        field_type: FieldType = self._type_combo.currentData() or FieldType.STRING
        current = self._widget_combo.currentData()
        self._widget_combo.blockSignals(True)
        self._widget_combo.clear()
        for style in WidgetStyle.for_type(field_type):
            # A slider is meaningless without both bounds; don't offer it.
            if style is WidgetStyle.SLIDER and not (
                self._min_check.isChecked() and self._max_check.isChecked()
            ):
                continue
            self._widget_combo.addItem(style.label, style)
        index = self._widget_combo.findData(current)
        self._widget_combo.setCurrentIndex(index if index >= 0 else 0)
        self._widget_combo.blockSignals(False)
        self._on_widget_changed(self._widget_combo.currentIndex())

    def _refresh_visibility(self) -> None:
        field_type: FieldType = self._type_combo.currentData() or FieldType.STRING
        self._choices_card.setVisible(field_type is FieldType.ENUM)
        self._numeric_card.setVisible(field_type in (FieldType.INTEGER, FieldType.FLOAT))
        self._children_card.setVisible(field_type is FieldType.OBJECT)
        self._collect_button.setEnabled(self._collect_values is not None)

    def _validate_name(self) -> None:
        name = self._name_edit.text().strip()
        if not name:
            message, ok = "A field needs a name.", False
        elif not is_valid_field_name(name):
            message, ok = (
                "Use letters, digits, underscores or hyphens; start with a letter.",
                False,
            )
        elif name in self._existing:
            message, ok = f"'{name}' is already used by another field.", False
        else:
            message, ok = "This is the key written into the exported JSON.", True
        self._name_hint.setText(message)
        self._name_hint.setProperty("role", "muted" if ok else "error")
        set_property(self._name_edit, "state", "" if ok else "invalid")
        style = self._name_hint.style()
        if style is not None:
            style.unpolish(self._name_hint)
            style.polish(self._name_hint)

    # ------------------------------------------------------------------
    # Choices
    # ------------------------------------------------------------------

    def _add_choice_item(self, text: str) -> QListWidgetItem:
        item = QListWidgetItem(text)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        self._choices_list.addItem(item)
        return item

    def _add_choice(self) -> None:
        text = self._choice_entry.text().strip()
        if not text:
            return
        existing = {
            self._choices_list.item(i).text() for i in range(self._choices_list.count())
        }
        for part in (p.strip() for p in text.split(",")):
            if part and part not in existing:
                self._add_choice_item(part)
                existing.add(part)
        self._choice_entry.clear()
        self._sync_default_editor()

    def _remove_choice(self) -> None:
        for item in self._choices_list.selectedItems():
            self._choices_list.takeItem(self._choices_list.row(item))
        self._sync_default_editor()

    def _collect_from_data(self) -> None:
        if self._collect_values is None:
            return
        name = self._name_edit.text().strip() or self._original_name
        found = self._collect_values(name)
        existing = {
            self._choices_list.item(i).text() for i in range(self._choices_list.count())
        }
        missing = [value for value in found if value and value not in existing]
        if not missing:
            QMessageBox.information(
                self,
                "Collect from data",
                f"No values outside the current choice list were found for '{name}'.",
            )
            return
        preview = "\n".join(f"  • {v}" for v in missing[:15])
        if len(missing) > 15:
            preview += f"\n  … and {len(missing) - 15} more"
        confirm = QMessageBox.question(
            self,
            "Collect from data",
            f"Add {len(missing)} value(s) found in the dataset?\n\n{preview}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            for value in missing:
                self._add_choice_item(value)
            self._sync_default_editor()

    # ------------------------------------------------------------------
    # Sub-fields
    # ------------------------------------------------------------------

    def _refresh_children_list(self) -> None:
        self._children_list.clear()
        for child in self._children:
            item = QListWidgetItem(f"{child.name}   ({child.type.label})")
            item.setIcon(icon("form", size=13))
            self._children_list.addItem(item)

    def _selected_child(self) -> int:
        return self._children_list.currentRow()

    def _add_child(self) -> None:
        dialog = FieldEditorDialog(
            None,
            self._tokens,
            self,
            existing_names=[c.name for c in self._children],
            title="Add sub-field",
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._children.append(dialog.definition())
            self._refresh_children_list()
            self._children_list.setCurrentRow(len(self._children) - 1)

    def _edit_child(self) -> None:
        index = self._selected_child()
        if not (0 <= index < len(self._children)):
            return
        dialog = FieldEditorDialog(
            self._children[index],
            self._tokens,
            self,
            existing_names=[c.name for c in self._children],
            title="Edit sub-field",
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._children[index] = dialog.definition()
            self._refresh_children_list()
            self._children_list.setCurrentRow(index)

    def _remove_child(self) -> None:
        index = self._selected_child()
        if 0 <= index < len(self._children):
            self._children.pop(index)
            self._refresh_children_list()

    def _move_child(self, delta: int) -> None:
        index = self._selected_child()
        target = index + delta
        if 0 <= index < len(self._children) and 0 <= target < len(self._children):
            self._children[index], self._children[target] = (
                self._children[target],
                self._children[index],
            )
            self._refresh_children_list()
            self._children_list.setCurrentRow(target)

    # ------------------------------------------------------------------
    # Default value
    # ------------------------------------------------------------------

    def _on_default_toggled(self, checked: bool) -> None:
        self._default_host.setVisible(checked)
        if checked:
            self._sync_default_editor()

    def _sync_default_editor(self) -> None:
        """Rebuild the default-value editor to match the current type."""
        if not self._ready:
            return
        while self._default_layout.count():
            item = self._default_layout.takeAt(0)
            widget = item.widget() if item else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._default_editor = None
        if not self._default_check.isChecked():
            return

        preview = self._collect_preview_definition()
        if preview is None:
            return
        previous = self._definition.default
        editor = create_field_editor(preview, self._default_host)
        editor.set_value(previous if previous is not None else preview.default_value())
        self._default_layout.addWidget(editor)
        self._default_editor = editor

    def _collect_preview_definition(self) -> FieldDefinition | None:
        """A throwaway definition used to build the default-value editor."""
        try:
            return FieldDefinition(
                name="preview",
                type=self._type_combo.currentData() or FieldType.STRING,
                options=[
                    self._choices_list.item(i).text()
                    for i in range(self._choices_list.count())
                ],
                minimum=self._min_spin.value() if self._min_check.isChecked() else None,
                maximum=self._max_spin.value() if self._max_check.isChecked() else None,
                children=[c.model_copy(deep=True) for c in self._children],
                widget=self._widget_combo.currentData() or WidgetStyle.AUTO,
            )
        except Exception:  # noqa: BLE001 - a half-edited form is expected
            return None

    # ------------------------------------------------------------------

    def _show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(True)

    def _on_accept(self) -> None:
        collected = self._collect()
        if collected is None:
            return
        self._definition = collected
        self.accept()


# ---------------------------------------------------------------------------


def _labelled(text: str, widget: QWidget, parent: QWidget | None = None) -> QWidget:
    """A ``label: widget`` row with a consistent label column."""
    host = QWidget(parent)
    layout = QHBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    label = QLabel(text, host)
    label.setProperty("role", "muted")
    label.setFixedWidth(96)
    layout.addWidget(label)
    layout.addWidget(widget, 1)
    return host


def _unused_name(existing: Iterable[str]) -> str:
    taken = set(existing)
    index = 1
    while f"new_field_{index}" in taken:
        index += 1
    return f"new_field_{index}"


def edit_field_definition(
    definition: FieldDefinition | None,
    tokens: DesignTokens,
    parent: QWidget | None = None,
    *,
    existing_names: Sequence[str] = (),
    collect_values: Callable[[str], list[str]] | None = None,
) -> tuple[FieldDefinition, str] | None:
    """Run the dialog. Returns ``(definition, original_name)`` or ``None``."""
    dialog = FieldEditorDialog(
        definition,
        tokens,
        parent,
        existing_names=existing_names,
        collect_values=collect_values,
    )
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.definition(), dialog.original_name
