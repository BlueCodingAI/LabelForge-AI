"""Widgets that render one schema field each.

Spec section 14: the inspector picks a widget from the field's declared type --
combo for enums, checkbox for booleans, spin boxes for numbers, a plain text
area for long strings, and dedicated table editors for the nested ``object``
fields that hold checklists and scores.

Every editor exposes the same tiny protocol so the inspector can drive them
uniformly:

* ``value()`` -> the current Python value
* ``set_value(value)`` -> load without emitting
* ``valueEdited(str, object)`` -> emitted on a *user* edit only
* ``set_indicator(text, tone)`` -> provenance / validation marker

The "user edit only" part matters: reloading a field programmatically must not
look like a human edit, or every navigation would dirty the dataset.
"""

from __future__ import annotations

from typing import Any, Iterable

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import FieldType, WidgetStyle
from app.models.schema import FieldDefinition
from app.ui.icons import icon
from app.ui.widgets.common import Badge, FlowLayout, IconButton, set_property

__all__ = [
    "FieldEditor",
    "StringFieldEditor",
    "MultilineFieldEditor",
    "IntegerFieldEditor",
    "FloatFieldEditor",
    "BooleanFieldEditor",
    "EnumFieldEditor",
    "RadioFieldEditor",
    "SegmentedFieldEditor",
    "ToggleFieldEditor",
    "SliderFieldEditor",
    "TagsFieldEditor",
    "SubFieldsEditor",
    "ListFieldEditor",
    "ObjectFieldEditor",
    "BBoxFieldEditor",
    "create_field_editor",
    "FieldRow",
]

#: Numeric bounds that comfortably exceed any realistic annotation value while
#: staying inside the C++ int range Qt's spin boxes use.
_INT_MIN, _INT_MAX = -2_000_000_000, 2_000_000_000
_FLOAT_MIN, _FLOAT_MAX = -1e12, 1e12


class FieldEditor(QWidget):
    """Base class for all field editors."""

    valueEdited = pyqtSignal(str, object)  # field path, new value

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._definition = definition
        self._path = definition.name
        self._loading = False

    @property
    def definition(self) -> FieldDefinition:
        return self._definition

    @property
    def path(self) -> str:
        return self._path

    def set_path(self, path: str) -> None:
        """Override the emitted path (used for nested editors)."""
        self._path = path

    # -- to be implemented --------------------------------------------------

    def value(self) -> Any:
        raise NotImplementedError

    def set_value(self, value: Any) -> None:
        raise NotImplementedError

    def set_read_only(self, read_only: bool) -> None:
        self.setEnabled(not read_only)

    def focus_editor(self) -> None:
        self.setFocus()

    # -- helpers ------------------------------------------------------------

    def _emit(self, value: Any) -> None:
        if not self._loading:
            self.valueEdited.emit(self._path, value)

    def _loading_guard(self) -> "_LoadingGuard":
        return _LoadingGuard(self)


class _LoadingGuard:
    """Context manager suppressing ``valueEdited`` while loading a value."""

    __slots__ = ("_editor",)

    def __init__(self, editor: FieldEditor) -> None:
        self._editor = editor

    def __enter__(self) -> None:
        self._editor._loading = True

    def __exit__(self, *exc: object) -> None:
        self._editor._loading = False


# ---------------------------------------------------------------------------
# Scalar editors
# ---------------------------------------------------------------------------


class StringFieldEditor(FieldEditor):
    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._edit = QLineEdit(self)
        self._edit.setPlaceholderText(definition.description or definition.name)
        self._edit.textEdited.connect(self._emit)
        layout.addWidget(self._edit)

    def value(self) -> Any:
        return self._edit.text()

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._edit):
                self._edit.setText("" if value is None else str(value))

    def set_read_only(self, read_only: bool) -> None:
        self._edit.setReadOnly(read_only)

    def focus_editor(self) -> None:
        self._edit.setFocus()
        self._edit.selectAll()


class MultilineFieldEditor(FieldEditor):
    """Long-text editor with a live character count (spec 17).

    Edits are debounced so that typing a paragraph produces a handful of undo
    steps rather than one per keystroke.
    """

    def __init__(
        self,
        definition: FieldDefinition,
        parent: QWidget | None = None,
        *,
        min_height: int = 90,
    ) -> None:
        super().__init__(definition, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self._edit = QPlainTextEdit(self)
        self._edit.setPlaceholderText(definition.description or definition.name)
        self._edit.setMinimumHeight(min_height)
        self._edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._edit.textChanged.connect(self._on_text_changed)
        layout.addWidget(self._edit)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(6)
        self._counter = QLabel("0 characters", self)
        self._counter.setProperty("role", "muted")
        footer.addWidget(self._counter)
        footer.addStretch(1)
        self._actions = QHBoxLayout()
        self._actions.setContentsMargins(0, 0, 0, 0)
        self._actions.setSpacing(4)
        footer.addLayout(self._actions)
        layout.addLayout(footer)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(450)
        self._debounce.timeout.connect(lambda: self._emit(self.value()))

    def add_action(self, widget: QWidget) -> QWidget:
        """Attach a button (Regenerate / Improve / Summarize) to the footer."""
        self._actions.addWidget(widget)
        return widget

    def value(self) -> Any:
        return self._edit.toPlainText()

    def set_value(self, value: Any) -> None:
        text = "" if value is None else str(value)
        if text == self._edit.toPlainText():
            self._update_counter()
            return
        with self._loading_guard():
            with QSignalBlocker(self._edit):
                cursor = self._edit.textCursor()
                position = cursor.position()
                self._edit.setPlainText(text)
                cursor = self._edit.textCursor()
                cursor.setPosition(min(position, len(text)))
                self._edit.setTextCursor(cursor)
        self._update_counter()

    def set_read_only(self, read_only: bool) -> None:
        self._edit.setReadOnly(read_only)

    def focus_editor(self) -> None:
        self._edit.setFocus()

    def flush(self) -> None:
        """Emit any pending debounced edit immediately (on blur/navigation)."""
        if self._debounce.isActive():
            self._debounce.stop()
            self._emit(self.value())

    def _on_text_changed(self) -> None:
        self._update_counter()
        if not self._loading:
            self._debounce.start()

    def _update_counter(self) -> None:
        text = self._edit.toPlainText()
        words = len(text.split())
        self._counter.setText(f"{len(text):,} characters · {words:,} words")


class IntegerFieldEditor(FieldEditor):
    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._spin = QSpinBox(self)
        self._spin.setRange(
            int(definition.minimum) if definition.minimum is not None else _INT_MIN,
            int(definition.maximum) if definition.maximum is not None else _INT_MAX,
        )
        self._spin.setKeyboardTracking(False)
        self._spin.valueChanged.connect(self._emit)
        layout.addWidget(self._spin)
        layout.addStretch(1)

    def value(self) -> Any:
        return self._spin.value()

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._spin):
                try:
                    self._spin.setValue(int(round(float(value))) if value is not None else 0)
                except (TypeError, ValueError):
                    self._spin.setValue(0)

    def set_read_only(self, read_only: bool) -> None:
        self._spin.setReadOnly(read_only)
        self._spin.setButtonSymbols(
            QSpinBox.ButtonSymbols.NoButtons if read_only else QSpinBox.ButtonSymbols.UpDownArrows
        )


class FloatFieldEditor(FieldEditor):
    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._spin = QDoubleSpinBox(self)
        self._spin.setDecimals(4)
        self._spin.setSingleStep(0.1)
        self._spin.setRange(
            float(definition.minimum) if definition.minimum is not None else _FLOAT_MIN,
            float(definition.maximum) if definition.maximum is not None else _FLOAT_MAX,
        )
        self._spin.setKeyboardTracking(False)
        self._spin.valueChanged.connect(self._emit)
        layout.addWidget(self._spin)
        layout.addStretch(1)

    def value(self) -> Any:
        return self._spin.value()

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._spin):
                try:
                    self._spin.setValue(float(value) if value is not None else 0.0)
                except (TypeError, ValueError):
                    self._spin.setValue(0.0)

    def set_read_only(self, read_only: bool) -> None:
        self._spin.setReadOnly(read_only)


class BooleanFieldEditor(FieldEditor):
    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._check = QCheckBox(definition.description or "", self)
        self._check.toggled.connect(self._emit)
        layout.addWidget(self._check)
        layout.addStretch(1)

    def value(self) -> Any:
        return self._check.isChecked()

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._check):
                self._check.setChecked(bool(value))

    def set_read_only(self, read_only: bool) -> None:
        self._check.setEnabled(not read_only)


class EnumFieldEditor(FieldEditor):
    """Combo box over the field's allowed values.

    A value that is not in the list (imported data, or a model suggestion) is
    added as a marked entry rather than being silently dropped -- losing an
    unexpected value would violate the project's preserve-everything rule.
    """

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._combo = QComboBox(self)
        self._combo.setEditable(False)
        self._combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContentsOnFirstShow)
        self._rebuild_options(definition.options)
        self._combo.currentIndexChanged.connect(self._on_index_changed)
        layout.addWidget(self._combo, 1)

    def _rebuild_options(self, options: Iterable[str]) -> None:
        with QSignalBlocker(self._combo):
            self._combo.clear()
            if not self._definition.required:
                self._combo.addItem("— not set —", None)
            for option in options:
                self._combo.addItem(option, option)

    def set_options(self, options: Iterable[str]) -> None:
        current = self.value()
        self._rebuild_options(options)
        self.set_value(current)

    def value(self) -> Any:
        return self._combo.currentData()

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._combo):
                if value is None or value == "":
                    index = self._combo.findData(None)
                    self._combo.setCurrentIndex(index if index >= 0 else 0)
                    return
                text = str(value)
                index = self._combo.findData(text)
                if index < 0:
                    self._combo.addItem(f"{text}  (not in schema)", text)
                    index = self._combo.count() - 1
                self._combo.setCurrentIndex(index)

    def set_read_only(self, read_only: bool) -> None:
        self._combo.setEnabled(not read_only)

    def _on_index_changed(self, _index: int) -> None:
        self._emit(self.value())


class RadioFieldEditor(FieldEditor):
    """All choices shown at once as radio buttons.

    Preferable to a drop-down for a short vocabulary: the annotator sees every
    option without opening anything, and switching is one click instead of two.
    """

    def __init__(
        self,
        definition: FieldDefinition,
        parent: QWidget | None = None,
        *,
        columns: int = 2,
    ) -> None:
        super().__init__(definition, parent)
        self._buttons: dict[str, QRadioButton] = {}
        self._columns = max(1, columns)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.buttonToggled.connect(self._on_toggled)

        self._grid_host = QWidget(self)
        self._grid = FlowLayout(self._grid_host, spacing=8)
        self._layout.addWidget(self._grid_host)

        self._extra_label = QLabel("", self)
        self._extra_label.setProperty("role", "warning")
        self._extra_label.setWordWrap(True)
        self._extra_label.setVisible(False)
        self._layout.addWidget(self._extra_label)

        self._value: Any = None
        self.set_options(definition.options)

    def set_options(self, options: Iterable[str]) -> None:
        current = self._value
        for button in list(self._buttons.values()):
            self._group.removeButton(button)
        self._grid.clear()
        self._buttons.clear()

        entries = list(options)
        if not self._definition.required:
            entries = ["— not set —", *entries]

        for option in entries:
            button = QRadioButton(option, self._grid_host)
            button.setMinimumWidth(96)
            self._grid.addWidget(button)
            self._group.addButton(button)
            self._buttons[option] = button
        self.set_value(current)

    def value(self) -> Any:
        return self._value

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            self._value = None if value in (None, "") else str(value)
            placeholder = "— not set —"
            target = self._value if self._value is not None else placeholder

            if self._value is not None and target not in self._buttons:
                # An imported or model-supplied value outside the schema is kept
                # and shown, rather than silently snapping to another choice.
                self._extra_label.setText(
                    f"Current value '{self._value}' is not one of the choices."
                )
                self._extra_label.setVisible(True)
                for button in self._buttons.values():
                    with QSignalBlocker(button):
                        button.setChecked(False)
                return

            self._extra_label.setVisible(False)
            for option, button in self._buttons.items():
                with QSignalBlocker(button):
                    button.setChecked(option == target)

    def set_read_only(self, read_only: bool) -> None:
        for button in self._buttons.values():
            button.setEnabled(not read_only)

    def _on_toggled(self, button: QRadioButton, checked: bool) -> None:
        if not checked or self._loading:
            return
        text = button.text()
        self._value = None if text == "— not set —" else text
        self._extra_label.setVisible(False)
        self._emit(self._value)


class SegmentedFieldEditor(FieldEditor):
    """A single row of mutually exclusive buttons.

    The most compact way to show 2-4 short choices while keeping them all
    visible and one click away.
    """

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        self._buttons: dict[str, QPushButton] = {}
        self._value: Any = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)

        self._row_host = QWidget(self)
        self._row = FlowLayout(self._row_host, spacing=4)
        outer.addWidget(self._row_host)

        self._extra_label = QLabel("", self)
        self._extra_label.setProperty("role", "warning")
        self._extra_label.setWordWrap(True)
        self._extra_label.setVisible(False)
        outer.addWidget(self._extra_label)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.set_options(definition.options)

    def set_options(self, options: Iterable[str]) -> None:
        current = self._value
        for button in list(self._buttons.values()):
            self._group.removeButton(button)
        self._row.clear()
        self._buttons.clear()

        entries = list(options)
        if not self._definition.required:
            entries = ["—", *entries]

        for option in entries:
            button = QPushButton(option, self._row_host)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _c=False, o=option: self._on_clicked(o))
            self._group.addButton(button)
            self._row.addWidget(button)
            self._buttons[option] = button
        self.set_value(current)

    def value(self) -> Any:
        return self._value

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            self._value = None if value in (None, "") else str(value)
            target = self._value if self._value is not None else "—"
            unknown = self._value is not None and target not in self._buttons
            self._extra_label.setText(
                f"Current value '{self._value}' is not one of the choices."
                if unknown
                else ""
            )
            self._extra_label.setVisible(unknown)
            for option, button in self._buttons.items():
                with QSignalBlocker(button):
                    button.setChecked(not unknown and option == target)

    def set_read_only(self, read_only: bool) -> None:
        for button in self._buttons.values():
            button.setEnabled(not read_only)

    def _on_clicked(self, option: str) -> None:
        if self._loading:
            return
        self._value = None if option == "—" else option
        self._extra_label.setVisible(False)
        self._emit(self._value)


class ToggleFieldEditor(FieldEditor):
    """Yes/No buttons for a boolean.

    A checkbox is ambiguous at a glance when unchecked -- it could mean "false"
    or "not answered". Two explicit buttons remove that ambiguity, which matters
    for fields that feed a training set.
    """

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        self._value: bool | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[bool, QPushButton] = {}
        for state, text in ((True, "Yes"), (False, "No")):
            button = QPushButton(text, self)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setMinimumWidth(64)
            button.clicked.connect(lambda _c=False, v=state: self._on_clicked(v))
            self._group.addButton(button)
            self._buttons[state] = button
            layout.addWidget(button)
        layout.addStretch(1)

    def value(self) -> Any:
        return self._value

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            self._value = None if value is None else bool(value)
            for state, button in self._buttons.items():
                with QSignalBlocker(button):
                    button.setChecked(self._value is not None and state == self._value)

    def set_read_only(self, read_only: bool) -> None:
        for button in self._buttons.values():
            button.setEnabled(not read_only)

    def _on_clicked(self, state: bool) -> None:
        if self._loading:
            return
        self._value = state
        self._emit(state)


class SliderFieldEditor(FieldEditor):
    """A slider paired with a spin box, for bounded numeric fields."""

    #: Sliders are integer-only in Qt, so a float field is scaled by this.
    _STEPS = 1000

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        self._is_float = definition.type is FieldType.FLOAT
        self._minimum = float(definition.minimum if definition.minimum is not None else 0.0)
        self._maximum = float(definition.maximum if definition.maximum is not None else 1.0)
        if self._maximum <= self._minimum:
            self._maximum = self._minimum + 1.0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setRange(0, self._STEPS if self._is_float else int(self._maximum - self._minimum))
        self._slider.valueChanged.connect(self._on_slider)
        layout.addWidget(self._slider, 1)

        if self._is_float:
            self._spin: QDoubleSpinBox | QSpinBox = QDoubleSpinBox(self)
            self._spin.setDecimals(3)
            self._spin.setSingleStep((self._maximum - self._minimum) / 100.0)
        else:
            self._spin = QSpinBox(self)
        self._spin.setRange(self._minimum, self._maximum) if self._is_float else self._spin.setRange(
            int(self._minimum), int(self._maximum)
        )
        self._spin.setKeyboardTracking(False)
        self._spin.setMinimumWidth(76)
        self._spin.setMaximumWidth(110)
        self._spin.valueChanged.connect(self._on_spin)
        layout.addWidget(self._spin)

    def value(self) -> Any:
        return float(self._spin.value()) if self._is_float else int(self._spin.value())

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            try:
                number = float(value) if value is not None else self._minimum
            except (TypeError, ValueError):
                number = self._minimum
            number = min(max(self._minimum, number), self._maximum)
            with QSignalBlocker(self._spin):
                self._spin.setValue(number if self._is_float else int(round(number)))
            with QSignalBlocker(self._slider):
                self._slider.setValue(self._to_slider(number))

    def set_read_only(self, read_only: bool) -> None:
        self._slider.setEnabled(not read_only)
        self._spin.setReadOnly(read_only)

    def _to_slider(self, number: float) -> int:
        if not self._is_float:
            return int(round(number - self._minimum))
        span = self._maximum - self._minimum
        return int(round((number - self._minimum) / span * self._STEPS)) if span else 0

    def _from_slider(self, position: int) -> float:
        if not self._is_float:
            return self._minimum + position
        span = self._maximum - self._minimum
        return self._minimum + (position / self._STEPS) * span

    def _on_slider(self, position: int) -> None:
        if self._loading:
            return
        number = self._from_slider(position)
        with QSignalBlocker(self._spin):
            self._spin.setValue(number if self._is_float else int(round(number)))
        self._emit(self.value())

    def _on_spin(self, _value: Any) -> None:
        if self._loading:
            return
        with QSignalBlocker(self._slider):
            self._slider.setValue(self._to_slider(float(self._spin.value())))
        self._emit(self.value())


class TagsFieldEditor(FieldEditor):
    """List field rendered as removable chips with an add box."""

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        self._values: list[Any] = []
        self._structured = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._chip_host = QWidget(self)
        self._chips = FlowLayout(self._chip_host, spacing=4)
        layout.addWidget(self._chip_host)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self._entry = QLineEdit(self)
        self._entry.setPlaceholderText("Add a value and press Enter…")
        self._entry.returnPressed.connect(self._add_from_entry)
        row.addWidget(self._entry, 1)
        add = IconButton("add", "Add value", self, size=14)
        add.clicked.connect(self._add_from_entry)
        row.addWidget(add)
        layout.addLayout(row)

        if definition.options:
            self._entry.setToolTip("Suggested: " + ", ".join(definition.options))

    def value(self) -> Any:
        return list(self._values)

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            self._values = list(value) if isinstance(value, list) else []
            self._structured = any(isinstance(v, (dict, list)) for v in self._values)
            self._rebuild()

    def set_read_only(self, read_only: bool) -> None:
        self._entry.setEnabled(not read_only)
        self._chip_host.setEnabled(not read_only)

    def _rebuild(self) -> None:
        self._chips.clear()
        if self._structured:
            label = QLabel(
                f"{len(self._values)} structured item(s) — edit in the JSON tab",
                self._chip_host,
            )
            label.setProperty("role", "muted")
            self._chips.addWidget(label)
            self._entry.setEnabled(False)
            return
        self._entry.setEnabled(True)
        if not self._values:
            empty = QLabel("No values yet", self._chip_host)
            empty.setProperty("role", "muted")
            self._chips.addWidget(empty)
            return
        for index, item in enumerate(self._values):
            self._chips.addWidget(self._make_chip(str(item), index))

    def _make_chip(self, text: str, index: int) -> QWidget:
        chip = QFrame(self._chip_host)
        chip.setProperty("card", "elevated")
        chip_layout = QHBoxLayout(chip)
        chip_layout.setContentsMargins(8, 2, 4, 2)
        chip_layout.setSpacing(4)
        label = QLabel(text, chip)
        chip_layout.addWidget(label)
        remove = IconButton("close", f"Remove '{text}'", chip, size=11)
        remove.clicked.connect(lambda _c=False, i=index: self._remove(i))
        chip_layout.addWidget(remove)
        return chip

    def _add_from_entry(self) -> None:
        text = self._entry.text().strip()
        if not text or self._structured:
            return
        # One box can add several at once; pasting a comma list is common.
        added = [part.strip() for part in text.split(",") if part.strip()]
        for item in added:
            if item not in self._values:
                self._values.append(item)
        self._entry.clear()
        self._rebuild()
        self._emit(list(self._values))

    def _remove(self, index: int) -> None:
        if 0 <= index < len(self._values):
            self._values.pop(index)
            self._rebuild()
            self._emit(list(self._values))


class SubFieldsEditor(FieldEditor):
    """A nested form: one child editor per declared sub-field.

    Unlike the free-form key/value table, the shape here is fixed by the schema,
    so each sub-field gets its own type and widget -- a checklist can mix a
    boolean, a choice and a note.
    """

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        self._editors: dict[str, FieldEditor] = {}
        self._extra: dict[str, Any] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 0, 4)
        layout.setSpacing(8)

        for child in definition.children:
            editor = create_field_editor(child, self)
            editor.set_path(f"{definition.name}.{child.name}")
            editor.valueEdited.connect(self._on_child_edited)
            row = FieldRow(child, editor, self)
            row.set_clearable(False)
            layout.addWidget(row)
            self._editors[child.name] = editor

        self._extra_label = QLabel("", self)
        self._extra_label.setProperty("role", "muted")
        self._extra_label.setWordWrap(True)
        self._extra_label.setVisible(False)
        layout.addWidget(self._extra_label)

    def value(self) -> Any:
        # Keys the schema does not declare are carried through untouched.
        result: dict[str, Any] = dict(self._extra)
        for name, editor in self._editors.items():
            result[name] = editor.value()
        return result

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            data = dict(value) if isinstance(value, dict) else {}
            for name, editor in self._editors.items():
                editor.set_value(data.get(name, self._default_for(name)))
            self._extra = {k: v for k, v in data.items() if k not in self._editors}
            if self._extra:
                self._extra_label.setText(
                    f"{len(self._extra)} extra key(s) not in the schema are preserved: "
                    + ", ".join(list(self._extra)[:6])
                )
            self._extra_label.setVisible(bool(self._extra))

    def _default_for(self, name: str) -> Any:
        child = self._definition.child(name)
        return child.default_value() if child is not None else None

    def set_read_only(self, read_only: bool) -> None:
        for editor in self._editors.values():
            editor.set_read_only(read_only)

    def _on_child_edited(self, _path: str, _value: Any) -> None:
        if not self._loading:
            self._emit(self.value())


class ListFieldEditor(FieldEditor):
    """Comma-separated editor for simple list fields (tags and similar)."""

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._edit = QLineEdit(self)
        self._edit.setPlaceholderText("comma, separated, values")
        self._edit.textEdited.connect(lambda _: self._emit(self.value()))
        layout.addWidget(self._edit)

        self._hint = QLabel("", self)
        self._hint.setProperty("role", "muted")
        self._hint.setVisible(False)
        layout.addWidget(self._hint)

        self._non_scalar: list[Any] | None = None

    def value(self) -> Any:
        if self._non_scalar is not None:
            return self._non_scalar
        text = self._edit.text().strip()
        if not text:
            return []
        return [part.strip() for part in text.split(",") if part.strip()]

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._edit):
                if not isinstance(value, list):
                    self._non_scalar = None
                    self._edit.setText("")
                    return
                # A list of dicts cannot round-trip through a comma string;
                # show it read-only rather than corrupting it.
                if any(isinstance(item, (dict, list)) for item in value):
                    self._non_scalar = value
                    self._edit.setText(f"[{len(value)} structured items]")
                    self._edit.setReadOnly(True)
                    self._hint.setText("Edit structured lists in the JSON tab.")
                    self._hint.setVisible(True)
                    return
                self._non_scalar = None
                self._edit.setReadOnly(False)
                self._hint.setVisible(False)
                self._edit.setText(", ".join(str(item) for item in value))

    def set_read_only(self, read_only: bool) -> None:
        self._edit.setReadOnly(read_only or self._non_scalar is not None)


class BBoxFieldEditor(FieldEditor):
    """Four spin boxes showing live bounding-box coordinates (spec 11)."""

    bboxEdited = pyqtSignal(object)  # list[float]

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._spins: dict[str, QDoubleSpinBox] = {}
        for row_labels in (("x1", "y1"), ("x2", "y2")):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            for name in row_labels:
                caption = QLabel(name, self)
                caption.setProperty("role", "muted")
                caption.setFixedWidth(16)
                row.addWidget(caption)
                spin = QDoubleSpinBox(self)
                spin.setDecimals(1)
                spin.setRange(0.0, 1_000_000.0)
                spin.setKeyboardTracking(False)
                spin.setSingleStep(1.0)
                # Four coordinate boxes have to share a narrow dock; without an
                # explicit small minimum they claim more width than the panel
                # has and the right-hand pair gets clipped.
                spin.setMinimumWidth(58)
                spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                spin.valueChanged.connect(lambda _v: self._on_changed())
                self._spins[name] = spin
                row.addWidget(spin, 1)
            layout.addLayout(row)

        self._size_label = QLabel("—", self)
        self._size_label.setProperty("role", "muted")
        self._size_label.setWordWrap(True)
        layout.addWidget(self._size_label)

    def set_image_size(self, width: int, height: int) -> None:
        """Bound the spin boxes so a typed value can never leave the image."""
        for name in ("x1", "x2"):
            self._spins[name].setMaximum(float(max(1, width)))
        for name in ("y1", "y2"):
            self._spins[name].setMaximum(float(max(1, height)))

    def value(self) -> Any:
        return [self._spins[name].value() for name in ("x1", "y1", "x2", "y2")]

    def set_value(self, value: Any) -> None:
        with self._loading_guard():
            coords = [0.0, 0.0, 0.0, 0.0]
            if isinstance(value, (list, tuple)) and len(value) == 4:
                try:
                    coords = [float(v) for v in value]
                except (TypeError, ValueError):
                    coords = [0.0, 0.0, 0.0, 0.0]
            for name, coord in zip(("x1", "y1", "x2", "y2"), coords):
                with QSignalBlocker(self._spins[name]):
                    self._spins[name].setValue(coord)
            self._update_size_label()

    def set_read_only(self, read_only: bool) -> None:
        for spin in self._spins.values():
            spin.setReadOnly(read_only)

    def _on_changed(self) -> None:
        self._update_size_label()
        if not self._loading:
            self.bboxEdited.emit(self.value())
            self._emit(self.value())

    def _update_size_label(self) -> None:
        coords = self.value()
        width = abs(coords[2] - coords[0])
        height = abs(coords[3] - coords[1])
        self._size_label.setText(f"{width:.0f} × {height:.0f} px  ·  area {width * height:,.0f}")


# ---------------------------------------------------------------------------
# Nested object editor (checklists and scores)
# ---------------------------------------------------------------------------


class ObjectFieldEditor(FieldEditor):
    """Key/value table for nested ``object`` fields.

    Backs both the checklist editor (spec 18) and the arbitrary scores editor
    (spec 19); neither is limited to a fixed number of entries.
    """

    keyRenamed = pyqtSignal(str, str, str)  # field path, old key, new key
    keyRemoved = pyqtSignal(str, str)       # field path, key

    def __init__(self, definition: FieldDefinition, parent: QWidget | None = None) -> None:
        super().__init__(definition, parent)
        self._data: dict[str, Any] = {}
        self._value_type = definition.value_type

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._table = QTableWidget(0, 2, self)
        self._table.setHorizontalHeaderLabels(["Field", "Value"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._table.setAlternatingRowColors(True)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.setMinimumHeight(90)
        layout.addWidget(self._table)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(4)

        self._add_button = QPushButton("Add", self)
        self._add_button.setIcon(icon("add", size=14))
        self._add_button.clicked.connect(self._add_row)
        buttons.addWidget(self._add_button)

        self._remove_button = QPushButton("Remove", self)
        self._remove_button.setIcon(icon("remove", size=14))
        self._remove_button.clicked.connect(self._remove_selected)
        buttons.addWidget(self._remove_button)

        self._sum_label = QLabel("", self)
        self._sum_label.setProperty("role", "muted")
        buttons.addWidget(self._sum_label)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    def value(self) -> Any:
        return dict(self._data)

    def set_value(self, value: Any) -> None:
        self._data = dict(value) if isinstance(value, dict) else {}
        self._rebuild()

    def set_read_only(self, read_only: bool) -> None:
        self._table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
            if read_only
            else QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._add_button.setEnabled(not read_only)
        self._remove_button.setEnabled(not read_only)

    # -- table plumbing -----------------------------------------------------

    def _rebuild(self) -> None:
        with self._loading_guard():
            with QSignalBlocker(self._table):
                self._table.setRowCount(0)
                for key, value in self._data.items():
                    row = self._table.rowCount()
                    self._table.insertRow(row)
                    key_item = QTableWidgetItem(str(key))
                    key_item.setData(Qt.ItemDataRole.UserRole, str(key))
                    self._table.setItem(row, 0, key_item)
                    value_item = QTableWidgetItem(_render_scalar(value))
                    value_item.setData(Qt.ItemDataRole.UserRole, value)
                    if isinstance(value, (dict, list)):
                        # Nested containers are shown but not inline-editable;
                        # the JSON tab handles them.
                        value_item.setFlags(value_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        value_item.setToolTip("Edit nested structures in the JSON tab")
                    self._table.setItem(row, 1, value_item)
        self._update_summary()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        row = item.row()
        key_item = self._table.item(row, 0)
        value_item = self._table.item(row, 1)
        if key_item is None or value_item is None:
            return

        original_key = key_item.data(Qt.ItemDataRole.UserRole)
        new_key = key_item.text().strip()

        if item.column() == 0:
            if not new_key:
                with QSignalBlocker(self._table):
                    key_item.setText(str(original_key))
                return
            if new_key != original_key and new_key in self._data:
                with QSignalBlocker(self._table):
                    key_item.setText(str(original_key))
                return
            rebuilt: dict[str, Any] = {}
            for existing_key, existing_value in self._data.items():
                if existing_key == original_key:
                    rebuilt[new_key] = existing_value
                else:
                    rebuilt[existing_key] = existing_value
            self._data = rebuilt
            key_item.setData(Qt.ItemDataRole.UserRole, new_key)
            self.keyRenamed.emit(self._path, str(original_key), new_key)
        else:
            self._data[new_key] = self._coerce_value(value_item.text())
            with QSignalBlocker(self._table):
                value_item.setText(_render_scalar(self._data[new_key]))

        self._update_summary()
        self._emit(dict(self._data))

    def _coerce_value(self, text: str) -> Any:
        """Convert typed text using the declared value type, then guesswork."""
        raw = text.strip()
        if self._value_type is FieldType.INTEGER:
            try:
                return int(round(float(raw)))
            except ValueError:
                return 0
        if self._value_type is FieldType.FLOAT:
            try:
                return float(raw)
            except ValueError:
                return 0.0
        if self._value_type is FieldType.BOOLEAN:
            return raw.lower() in ("true", "1", "yes", "on")
        if self._value_type is FieldType.STRING:
            return raw
        # No declared type: infer, because a checklist of 0/1 answers typed as
        # strings would be useless for statistics.
        lowered = raw.lower()
        if lowered in ("true", "false"):
            return lowered == "true"
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            pass
        return raw

    def _add_row(self) -> None:
        base = "field"
        index = len(self._data) + 1
        key = f"{base}_{index}"
        while key in self._data:
            index += 1
            key = f"{base}_{index}"
        default: Any = 0
        if self._value_type is FieldType.FLOAT:
            default = 0.0
        elif self._value_type is FieldType.BOOLEAN:
            default = False
        elif self._value_type is FieldType.STRING:
            default = ""
        self._data[key] = default
        self._rebuild()
        self._emit(dict(self._data))
        row = self._table.rowCount() - 1
        if row >= 0:
            self._table.setCurrentCell(row, 0)
            self._table.editItem(self._table.item(row, 0))

    def _remove_selected(self) -> None:
        rows = sorted({index.row() for index in self._table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        removed: list[str] = []
        for row in rows:
            key_item = self._table.item(row, 0)
            if key_item is None:
                continue
            key = key_item.data(Qt.ItemDataRole.UserRole) or key_item.text()
            if key in self._data:
                del self._data[key]
                removed.append(str(key))
        self._rebuild()
        for key in removed:
            self.keyRemoved.emit(self._path, key)
        self._emit(dict(self._data))

    def _update_summary(self) -> None:
        numbers = [
            v for v in self._data.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if numbers:
            total = sum(numbers)
            self._sum_label.setText(f"{len(self._data)} entries · sum {total:g}")
        else:
            self._sum_label.setText(f"{len(self._data)} entries")


def _render_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return f"{{{len(value)} keys}}"
    if isinstance(value, list):
        return f"[{len(value)} items]"
    return str(value)


# ---------------------------------------------------------------------------
# Row wrapper
# ---------------------------------------------------------------------------


class FieldRow(QWidget):
    """A label + editor pair with validation and provenance indicators."""

    def __init__(
        self,
        definition: FieldDefinition,
        editor: FieldEditor,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._definition = definition
        self._editor = editor

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        caption = QLabel(_humanise(definition.name), self)
        font = QFont(caption.font())
        font.setBold(True)
        caption.setFont(font)
        header.addWidget(caption)

        if definition.required:
            required = QLabel("*", self)
            required.setProperty("role", "error")
            required.setToolTip("Required field")
            header.addWidget(required)

        header.addStretch(1)

        self._indicator = Badge("", "neutral", self)
        self._indicator.setVisible(False)
        header.addWidget(self._indicator)

        # Edits the *field definition* (rename, retype, choices, delete).
        self._menu_button = IconButton(
            "settings", f"Edit the '{definition.name}' field…", self, size=12
        )
        self._menu_button.setVisible(False)
        header.addWidget(self._menu_button)

        # Clears the *value* on this annotation. Named explicitly because a
        # bare X next to a field reads as "delete the field" otherwise.
        self._clear_button = IconButton(
            "close", f"Clear the value of '{definition.name}' on this object", self, size=12
        )
        self._clear_button.setVisible(False)
        header.addWidget(self._clear_button)

        self._header_layout = header
        layout.addLayout(header)
        layout.addWidget(editor)

        self._problem = QLabel("", self)
        self._problem.setProperty("role", "error")
        self._problem.setWordWrap(True)
        self._problem.setVisible(False)
        layout.addWidget(self._problem)

        if definition.description:
            self.setToolTip(definition.description)

    @property
    def editor(self) -> FieldEditor:
        return self._editor

    @property
    def clear_button(self) -> IconButton:
        """Clears this annotation's *value*; does not touch the schema."""
        return self._clear_button

    @property
    def menu_button(self) -> IconButton:
        """Opens the field-definition menu (rename / retype / delete)."""
        return self._menu_button

    @property
    def header_layout(self) -> QHBoxLayout:
        return self._header_layout

    def set_field_editable(self, editable: bool) -> None:
        """Show the schema-editing affordance for this row."""
        self._menu_button.setVisible(editable)

    def set_indicator(self, text: str, tone: str = "neutral") -> None:
        self._indicator.set_badge(text, tone)

    def set_problem(self, message: str) -> None:
        self._problem.setText(message)
        self._problem.setVisible(bool(message))
        set_property(self, "state", "invalid" if message else "")

    def set_clearable(self, clearable: bool) -> None:
        self._clear_button.setVisible(clearable)


def _humanise(name: str) -> str:
    """``checklist_reasoning`` -> ``Checklist Reasoning``."""
    return name.replace("_", " ").replace("-", " ").strip().title()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_field_editor(
    definition: FieldDefinition, parent: QWidget | None = None
) -> FieldEditor:
    """Build the editor for ``definition``.

    Dispatch is on the *resolved widget style* rather than the type alone, so
    the same ``enum`` field can be drawn as a drop-down, a radio group or a
    segmented row purely by changing its presentation. Anything unrecognised
    falls back to the type's default editor, which keeps an older project file
    (written before widget styles existed) working unchanged.
    """
    style = definition.resolved_widget()

    match style:
        case WidgetStyle.RADIO:
            return RadioFieldEditor(definition, parent)
        case WidgetStyle.SEGMENTED:
            return SegmentedFieldEditor(definition, parent)
        case WidgetStyle.DROPDOWN:
            return EnumFieldEditor(definition, parent)
        case WidgetStyle.TOGGLE_BUTTONS:
            return ToggleFieldEditor(definition, parent)
        case WidgetStyle.CHECKBOX:
            return BooleanFieldEditor(definition, parent)
        case WidgetStyle.MULTILINE:
            return MultilineFieldEditor(definition, parent)
        case WidgetStyle.LINE:
            return StringFieldEditor(definition, parent)
        case WidgetStyle.SLIDER:
            return SliderFieldEditor(definition, parent)
        case WidgetStyle.SPINBOX:
            return (
                IntegerFieldEditor(definition, parent)
                if definition.type is FieldType.INTEGER
                else FloatFieldEditor(definition, parent)
            )
        case WidgetStyle.TAGS:
            return TagsFieldEditor(definition, parent)
        case WidgetStyle.COMMA_LIST:
            return ListFieldEditor(definition, parent)
        case WidgetStyle.SUB_FIELDS:
            return SubFieldsEditor(definition, parent)
        case WidgetStyle.KEY_VALUE_TABLE:
            return ObjectFieldEditor(definition, parent)

    # Fallback: the type's canonical editor.
    match definition.type:
        case FieldType.MULTILINE_TEXT:
            return MultilineFieldEditor(definition, parent)
        case FieldType.INTEGER:
            return IntegerFieldEditor(definition, parent)
        case FieldType.FLOAT:
            return FloatFieldEditor(definition, parent)
        case FieldType.BOOLEAN:
            return BooleanFieldEditor(definition, parent)
        case FieldType.ENUM:
            return EnumFieldEditor(definition, parent)
        case FieldType.LIST:
            return ListFieldEditor(definition, parent)
        case FieldType.OBJECT:
            return ObjectFieldEditor(definition, parent)
        case FieldType.BBOX:
            return BBoxFieldEditor(definition, parent)
        case _:
            return StringFieldEditor(definition, parent)
