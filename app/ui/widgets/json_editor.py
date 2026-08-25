"""Raw JSON editor with syntax highlighting and live validation.

Spec section 16: the FORM/JSON tab pair. Editing here must be safe -- the text
is parsed and validated before anything reaches the model, and the error
message points at the offending line.
"""

from __future__ import annotations

import json
from typing import Any

from PyQt6.QtCore import QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
)
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.ui.theme import DesignTokens
from app.ui.widgets.common import set_property
from app.utils.json_utils import describe_json_error, dumps

__all__ = ["JsonHighlighter", "JsonTextEdit", "JsonEditorWidget"]


class JsonHighlighter(QSyntaxHighlighter):
    """Colours JSON tokens.

    A hand-rolled scanner rather than a regex soup, because the interesting
    distinction -- a string used as a *key* versus as a *value* -- needs the
    lookahead that regexes make awkward.
    """

    def __init__(self, document: QTextDocument, tokens: DesignTokens) -> None:
        super().__init__(document)
        self._formats: dict[str, QTextCharFormat] = {}
        self.set_tokens(tokens)

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Rebuild formats after a theme change."""

        def make(color: str, *, bold: bool = False, italic: bool = False) -> QTextCharFormat:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            if bold:
                fmt.setFontWeight(QFont.Weight.DemiBold)
            fmt.setFontItalic(italic)
            return fmt

        self._formats = {
            "key": make(tokens.accent, bold=True),
            "string": make(tokens.success),
            "number": make(tokens.warning),
            "keyword": make(tokens.ai, bold=True),
            "punct": make(tokens.text_muted),
            "error": make(tokens.danger, italic=True),
        }
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API
        if not text:
            return
        index = 0
        length = len(text)
        while index < length:
            char = text[index]

            if char == '"':
                end = self._string_end(text, index)
                token = text[index:end]
                # A string followed (after whitespace) by ':' is a key.
                lookahead = end
                while lookahead < length and text[lookahead].isspace():
                    lookahead += 1
                is_key = lookahead < length and text[lookahead] == ":"
                self.setFormat(
                    index, len(token), self._formats["key" if is_key else "string"]
                )
                index = end
                continue

            if char.isdigit() or (
                char == "-" and index + 1 < length and text[index + 1].isdigit()
            ):
                end = index + 1
                while end < length and (text[end].isdigit() or text[end] in ".eE+-"):
                    end += 1
                self.setFormat(index, end - index, self._formats["number"])
                index = end
                continue

            for keyword in ("true", "false", "null", "NaN", "Infinity"):
                if text.startswith(keyword, index):
                    fmt = self._formats[
                        "error" if keyword in ("NaN", "Infinity") else "keyword"
                    ]
                    self.setFormat(index, len(keyword), fmt)
                    index += len(keyword)
                    break
            else:
                if char in "{}[],:":
                    self.setFormat(index, 1, self._formats["punct"])
                index += 1

    @staticmethod
    def _string_end(text: str, start: int) -> int:
        index = start + 1
        while index < len(text):
            if text[index] == "\\":
                index += 2
                continue
            if text[index] == '"':
                return index + 1
            index += 1
        return len(text)


class _LineNumberArea(QWidget):
    """Gutter painted by the owning editor."""

    def __init__(self, editor: "JsonTextEdit") -> None:
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._editor.line_number_area_width(), 0)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        self._editor.paint_line_numbers(event)


class JsonTextEdit(QPlainTextEdit):
    """Plain-text editor with a line-number gutter and bracket-aware editing."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("JsonEditor")
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabStopDistance(28.0)
        self._gutter = _LineNumberArea(self)
        self._tokens: DesignTokens | None = None
        self._error_line = -1

        self.blockCountChanged.connect(lambda _: self._update_gutter_width())
        self.updateRequest.connect(self._on_update_request)
        self.cursorPositionChanged.connect(self._highlight_current_line)
        self._update_gutter_width()

    # -- theming ------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._highlight_current_line()
        self._gutter.update()

    def set_error_line(self, line: int) -> None:
        """Highlight ``line`` (1-based) as the parse-failure location."""
        self._error_line = line
        self._gutter.update()
        self._highlight_current_line()

    # -- gutter -------------------------------------------------------------

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 12 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_gutter_width(self) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _on_update_request(self, rect: QRect, dy: int) -> None:
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, rect.y(), self._gutter.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_gutter_width()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        contents = self.contentsRect()
        self._gutter.setGeometry(
            QRect(contents.left(), contents.top(), self.line_number_area_width(), contents.height())
        )

    def paint_line_numbers(self, event: QPaintEvent) -> None:
        tokens = self._tokens
        painter = QPainter(self._gutter)
        try:
            if tokens is not None:
                painter.fillRect(event.rect(), QColor(tokens.bg_surface))
                normal = QColor(tokens.text_muted)
                error = QColor(tokens.danger)
            else:
                normal = QColor("#777777")
                error = QColor("#e06c6c")

            block = self.firstVisibleBlock()
            number = block.blockNumber() + 1
            top = round(
                self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
            )
            bottom = top + round(self.blockBoundingRect(block).height())

            while block.isValid() and top <= event.rect().bottom():
                if block.isVisible() and bottom >= event.rect().top():
                    painter.setPen(error if number == self._error_line else normal)
                    painter.drawText(
                        0,
                        top,
                        self._gutter.width() - 6,
                        self.fontMetrics().height(),
                        int(Qt.AlignmentFlag.AlignRight),
                        str(number),
                    )
                block = block.next()
                top = bottom
                bottom = top + round(self.blockBoundingRect(block).height())
                number += 1
        finally:
            painter.end()

    def _highlight_current_line(self) -> None:
        if self._tokens is None:
            return
        selections: list[QTextEdit.ExtraSelection] = []

        selection = QTextEdit.ExtraSelection()
        selection.format.setBackground(QColor(self._tokens.bg_hover))
        selection.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
        selection.cursor = self.textCursor()
        selection.cursor.clearSelection()
        selections.append(selection)

        if self._error_line > 0:
            block = self.document().findBlockByNumber(self._error_line - 1)
            if block.isValid():
                error_selection = QTextEdit.ExtraSelection()
                error_selection.format.setBackground(QColor(self._tokens.danger_bg))
                error_selection.format.setProperty(
                    QTextFormat.Property.FullWidthSelection, True
                )
                cursor = QTextCursor(block)
                cursor.clearSelection()
                error_selection.cursor = cursor
                selections.append(error_selection)

        self.setExtraSelections(selections)

    # -- editing conveniences ----------------------------------------------

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        # Auto-indent inside braces; the alternative is retyping four spaces on
        # every line of a nested checklist object.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            cursor = self.textCursor()
            text = cursor.block().text()
            indent = len(text) - len(text.lstrip(" "))
            extra = 2 if text.rstrip().endswith(("{", "[")) else 0
            super().keyPressEvent(event)
            self.insertPlainText(" " * (indent + extra))
            return
        if event.key() == Qt.Key.Key_Tab and not self.textCursor().hasSelection():
            self.insertPlainText("  ")
            return
        super().keyPressEvent(event)


class JsonEditorWidget(QWidget):
    """A JSON editor with a validity strip and Apply/Revert/Format actions."""

    applied = pyqtSignal(object)      # parsed value
    validityChanged = pyqtSignal(bool)
    dirtyChanged = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None, *, read_only: bool = False) -> None:
        super().__init__(parent)
        self._original_text = ""
        self._valid = True
        self._dirty = False
        self._tokens: DesignTokens | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.editor = JsonTextEdit(self)
        self.editor.setReadOnly(read_only)
        self._highlighter: JsonHighlighter | None = None
        layout.addWidget(self.editor, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)

        self._status = QLabel("Valid JSON", self)
        self._status.setProperty("role", "muted")
        self._status.setWordWrap(True)
        footer.addWidget(self._status, 1)

        self._format_button = QPushButton("Format", self)
        self._format_button.setToolTip("Re-indent the document")
        self._format_button.clicked.connect(self.format_document)
        footer.addWidget(self._format_button)

        self._revert_button = QPushButton("Revert", self)
        self._revert_button.clicked.connect(self.revert)
        footer.addWidget(self._revert_button)

        self._apply_button = QPushButton("Apply", self)
        self._apply_button.setProperty("variant", "primary")
        self._apply_button.clicked.connect(self.apply_changes)
        footer.addWidget(self._apply_button)

        layout.addLayout(footer)

        if read_only:
            self._format_button.hide()
            self._revert_button.hide()
            self._apply_button.hide()

        # Validation is debounced: re-parsing a 200-line document on every
        # keystroke is wasted work and makes typing feel sticky.
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(220)
        self._debounce.timeout.connect(self._validate)
        self.editor.textChanged.connect(self._on_text_changed)

        self._update_buttons()

    # -- theming ------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens, mono_font: QFont | None = None) -> None:
        self._tokens = tokens
        if mono_font is not None:
            self.editor.setFont(mono_font)
        if self._highlighter is None:
            self._highlighter = JsonHighlighter(self.editor.document(), tokens)
        else:
            self._highlighter.set_tokens(tokens)
        self.editor.set_tokens(tokens)

    # -- content ------------------------------------------------------------

    def set_value(self, value: Any, *, mark_clean: bool = True) -> None:
        """Load a Python value, pretty-printed."""
        text = dumps(value, indent=2)
        self.set_text(text, mark_clean=mark_clean)

    def set_text(self, text: str, *, mark_clean: bool = True) -> None:
        blocked = self.editor.blockSignals(True)
        self.editor.setPlainText(text)
        self.editor.blockSignals(blocked)
        if mark_clean:
            self._original_text = text
            self._set_dirty(False)
        self._validate()

    def text(self) -> str:
        return self.editor.toPlainText()

    def parsed_value(self) -> tuple[Any, str | None]:
        """``(value, error)`` for the current text without applying it."""
        raw = self.text().strip()
        if not raw:
            return None, "Document is empty"
        try:
            return json.loads(raw), None
        except json.JSONDecodeError as exc:
            return None, describe_json_error(exc)

    @property
    def is_valid(self) -> bool:
        return self._valid

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    def set_read_only(self, read_only: bool) -> None:
        self.editor.setReadOnly(read_only)
        for button in (self._apply_button, self._revert_button, self._format_button):
            button.setVisible(not read_only)

    # -- actions ------------------------------------------------------------

    def apply_changes(self) -> bool:
        value, error = self.parsed_value()
        if error is not None:
            self._show_error(error)
            return False
        self._original_text = self.text()
        self._set_dirty(False)
        self.applied.emit(value)
        return True

    def revert(self) -> None:
        self.set_text(self._original_text, mark_clean=True)

    def format_document(self) -> bool:
        value, error = self.parsed_value()
        if error is not None:
            self._show_error(error)
            return False
        cursor_line = self.editor.textCursor().blockNumber()
        self.set_text(dumps(value, indent=2), mark_clean=False)
        cursor = self.editor.textCursor()
        block = self.editor.document().findBlockByNumber(
            min(cursor_line, self.editor.blockCount() - 1)
        )
        if block.isValid():
            cursor.setPosition(block.position())
            self.editor.setTextCursor(cursor)
        return True

    # -- internals ----------------------------------------------------------

    def _on_text_changed(self) -> None:
        self._set_dirty(self.text() != self._original_text)
        self._debounce.start()

    def _validate(self) -> None:
        raw = self.text().strip()
        if not raw:
            self._set_valid(False, "Document is empty")
            return
        try:
            json.loads(raw)
        except json.JSONDecodeError as exc:
            self.editor.set_error_line(exc.lineno)
            self._set_valid(False, describe_json_error(exc))
            return
        self.editor.set_error_line(-1)
        self._set_valid(True, "Valid JSON")

    def _show_error(self, message: str) -> None:
        self._set_valid(False, message)

    def _set_valid(self, valid: bool, message: str) -> None:
        self._status.setText(message)
        self._status.setProperty("role", "muted" if valid else "error")
        style = self._status.style()
        if style is not None:
            style.unpolish(self._status)
            style.polish(self._status)
        set_property(self.editor, "state", "valid" if valid else "invalid")
        if valid != self._valid:
            self._valid = valid
            self.validityChanged.emit(valid)
        self._update_buttons()

    def _set_dirty(self, dirty: bool) -> None:
        if dirty != self._dirty:
            self._dirty = dirty
            self.dirtyChanged.emit(dirty)
        self._update_buttons()

    def _update_buttons(self) -> None:
        self._apply_button.setEnabled(self._valid and self._dirty)
        self._revert_button.setEnabled(self._dirty)
