"""Reusable presentation widgets.

These carry the visual language of the application: cards, section headers,
badges, empty states, stat tiles. Every one of them styles itself through the
global stylesheet (via ``objectName`` or dynamic properties from
:mod:`app.ui.theme`) rather than embedding colours, so a theme switch needs no
per-widget work.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFontMetrics, QMouseEvent, QResizeEvent
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.ui.icons import icon

__all__ = [
    "Card",
    "SectionHeader",
    "PanelHeader",
    "Badge",
    "BadgeRow",
    "Separator",
    "ElidedLabel",
    "EmptyState",
    "StatCard",
    "CollapsibleSection",
    "IconButton",
    "FlowLayout",
    "ToolbarSeparator",
    "KeyValueRow",
    "set_property",
]


def set_property(widget: QWidget, name: str, value: object) -> None:
    """Set a dynamic QSS property and force a restyle.

    Qt does not re-evaluate style rules when a dynamic property changes, so the
    unpolish/polish dance is mandatory. Wrapped here because forgetting it is
    the single most common styling bug.
    """
    widget.setProperty(name, value)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------


class Card(QFrame):
    """A rounded surface used to group related controls."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        elevated: bool = False,
        margins: tuple[int, int, int, int] = (12, 12, 12, 12),
        spacing: int = 8,
    ) -> None:
        super().__init__(parent)
        self.setProperty("card", "elevated" if elevated else "true")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(*margins)
        self._layout.setSpacing(spacing)

    def body(self) -> QVBoxLayout:
        return self._layout

    def add(self, widget: QWidget) -> QWidget:
        self._layout.addWidget(widget)
        return widget

    def add_layout(self, layout: QLayout) -> QLayout:
        self._layout.addLayout(layout)
        return layout

    def add_stretch(self, factor: int = 1) -> None:
        self._layout.addStretch(factor)


class Separator(QFrame):
    """A one-pixel divider line."""

    def __init__(self, parent: QWidget | None = None, *, vertical: bool = False) -> None:
        super().__init__(parent)
        self.setProperty("role", "vseparator" if vertical else "separator")
        if vertical:
            self.setFixedWidth(1)
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        else:
            self.setFixedHeight(1)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


class ToolbarSeparator(Separator):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, vertical=True)
        self.setFixedHeight(20)


# ---------------------------------------------------------------------------
# Headers
# ---------------------------------------------------------------------------


class SectionHeader(QLabel):
    """Small uppercase caption introducing a group of fields."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text.upper(), parent)
        self.setProperty("role", "sectionTitle")


class PanelHeader(QWidget):
    """The title strip at the top of a dock panel.

    Holds a title plus an optional row of trailing tool buttons.
    """

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        icon_name: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PanelHeader")
        self.setFixedHeight(34)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 6, 0)
        layout.setSpacing(6)

        if icon_name:
            glyph = QLabel(self)
            glyph.setPixmap(icon(icon_name, size=14).pixmap(14, 14))
            layout.addWidget(glyph)

        self._title = QLabel(title.upper(), self)
        self._title.setObjectName("PanelHeaderTitle")
        layout.addWidget(self._title)
        layout.addStretch(1)

        self._actions = QHBoxLayout()
        self._actions.setContentsMargins(0, 0, 0, 0)
        self._actions.setSpacing(2)
        layout.addLayout(self._actions)

    def set_title(self, text: str) -> None:
        self._title.setText(text.upper())

    def add_action(self, button: QWidget) -> QWidget:
        self._actions.addWidget(button)
        return button

    def add_tool(
        self,
        icon_name: str,
        tooltip: str,
        callback: Callable[[], None],
        *,
        checkable: bool = False,
    ) -> QToolButton:
        button = IconButton(icon_name, tooltip, self, size=16, checkable=checkable)
        button.clicked.connect(lambda *_: callback())
        self._actions.addWidget(button)
        return button


# ---------------------------------------------------------------------------
# Badges
# ---------------------------------------------------------------------------


class Badge(QLabel):
    """A small coloured pill communicating state.

    ``tone`` maps onto the palette: ``success``, ``warning``, ``danger``,
    ``info``, ``ai`` or ``neutral``.
    """

    def __init__(
        self,
        text: str = "",
        tone: str = "neutral",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self.setProperty("badge", True)
        self.setProperty("tone", tone)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_tone(self, tone: str) -> None:
        set_property(self, "tone", tone)

    def set_badge(self, text: str, tone: str | None = None) -> None:
        self.setText(text)
        if tone is not None:
            self.set_tone(tone)
        self.setVisible(bool(text))


class BadgeRow(QWidget):
    """A horizontal strip of badges rebuilt in one call."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = 4) -> None:
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(spacing)
        self._layout.addStretch(1)

    def set_badges(self, badges: Sequence[tuple[str, str]]) -> None:
        """Replace the row. ``badges`` is a sequence of ``(text, tone)``."""
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget() if item else None
            if widget is not None:
                widget.deleteLater()
        for text, tone in badges:
            self._layout.addWidget(Badge(text, tone, self))
        self._layout.addStretch(1)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class ElidedLabel(QLabel):
    """A label that shortens its text with an ellipsis instead of clipping.

    Used for file paths in narrow panels, where the tail is the useful part.
    """

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight,
    ) -> None:
        super().__init__(parent)
        self._full_text = text
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        self._update_elided()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_elided()

    def _update_elided(self) -> None:
        metrics = QFontMetrics(self.font())
        available = max(16, self.width() - 2)
        super().setText(metrics.elidedText(self._full_text, self._mode, available))


class KeyValueRow(QWidget):
    """A label/value pair aligned in a row, for detail panes."""

    def __init__(
        self,
        key: str,
        value: str = "",
        parent: QWidget | None = None,
        *,
        key_width: int = 96,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._key = QLabel(key, self)
        self._key.setProperty("role", "muted")
        self._key.setFixedWidth(key_width)
        layout.addWidget(self._key)

        self._value = ElidedLabel(value, self)
        layout.addWidget(self._value, 1)

    def set_value(self, value: str) -> None:
        self._value.setText(value)

    def set_key(self, key: str) -> None:
        self._key.setText(key)


# ---------------------------------------------------------------------------
# Buttons
# ---------------------------------------------------------------------------


class IconButton(QToolButton):
    """A compact, borderless icon button."""

    def __init__(
        self,
        icon_name: str,
        tooltip: str = "",
        parent: QWidget | None = None,
        *,
        size: int = 18,
        checkable: bool = False,
        color: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._color = color
        self._icon_size = size
        self.setIcon(icon(icon_name, size=size, color=color))
        self.setIconSize(QSize(size, size))
        self.setToolTip(tooltip)
        self.setCheckable(checkable)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def refresh_icon(self, color: str | None = None) -> None:
        """Re-render after a theme change."""
        self._color = color if color is not None else self._color
        self.setIcon(icon(self._icon_name, size=self._icon_size, color=self._color))

    def set_icon_name(self, name: str) -> None:
        self._icon_name = name
        self.refresh_icon()


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


class EmptyState(QWidget):
    """Centred placeholder shown when a panel has nothing to display.

    An empty panel with a sentence explaining what to do next reads as
    finished; a blank grey rectangle reads as broken.
    """

    actionTriggered = pyqtSignal()

    def __init__(
        self,
        message: str,
        parent: QWidget | None = None,
        *,
        icon_name: str = "info",
        action_text: str = "",
        hint: str = "",
    ) -> None:
        super().__init__(parent)
        self.setObjectName("EmptyState")

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(10)
        layout.addStretch(1)

        glyph = QLabel(self)
        glyph.setPixmap(icon(icon_name, size=44).pixmap(44, 44))
        glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(glyph)

        self._message = QLabel(message, self)
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message.setWordWrap(True)
        self._message.setProperty("role", "caption")
        layout.addWidget(self._message)

        self._hint = QLabel(hint, self)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setWordWrap(True)
        self._hint.setProperty("role", "muted")
        self._hint.setVisible(bool(hint))
        layout.addWidget(self._hint)

        if action_text:
            row = QHBoxLayout()
            row.addStretch(1)
            button = QPushButton(action_text, self)
            button.setProperty("variant", "primary")
            button.clicked.connect(lambda: self.actionTriggered.emit())
            row.addWidget(button)
            row.addStretch(1)
            layout.addLayout(row)

        layout.addStretch(1)

    def set_message(self, message: str, hint: str = "") -> None:
        self._message.setText(message)
        self._hint.setText(hint)
        self._hint.setVisible(bool(hint))


class StatCard(QFrame):
    """A single figure with a caption, used by the statistics dashboard."""

    clicked = pyqtSignal()

    def __init__(
        self,
        label: str,
        value: str = "0",
        parent: QWidget | None = None,
        *,
        tone: str | None = None,
        clickable: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("StatCard")
        self._clickable = clickable
        if clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(2)

        self._value = QLabel(value, self)
        self._value.setObjectName("StatCardValue")
        layout.addWidget(self._value)

        self._label = QLabel(label.upper(), self)
        self._label.setObjectName("StatCardLabel")
        self._label.setWordWrap(True)
        layout.addWidget(self._label)

        if tone:
            self._value.setProperty("role", tone)

    def set_value(self, value: object) -> None:
        self._value.setText(str(value))

    def set_tone(self, tone: str) -> None:
        set_property(self._value, "role", tone)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._clickable and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class CollapsibleSection(QWidget):
    """A titled section the user can fold away.

    The inspector uses these so a schema with thirty fields stays navigable.
    """

    toggled = pyqtSignal(bool)

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        expanded: bool = True,
        badge_text: str = "",
    ) -> None:
        super().__init__(parent)
        self._expanded = expanded

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._header = QToolButton(self)
        self._header.setText(title)
        self._header.setCheckable(True)
        self._header.setChecked(expanded)
        self._header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._header.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self._header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._header.setProperty("variant", "ghost")
        self._header.setCursor(Qt.CursorShape.PointingHandCursor)
        self._header.clicked.connect(self._on_header_clicked)
        outer.addWidget(self._header)

        self._badge = Badge(badge_text, "neutral", self)
        self._badge.setVisible(bool(badge_text))

        self._content = QWidget(self)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 4, 0, 8)
        self._content_layout.setSpacing(8)
        self._content.setVisible(expanded)
        outer.addWidget(self._content)

    def body(self) -> QVBoxLayout:
        return self._content_layout

    def add(self, widget: QWidget) -> QWidget:
        self._content_layout.addWidget(widget)
        return widget

    def add_layout(self, layout: QLayout) -> QLayout:
        self._content_layout.addLayout(layout)
        return layout

    def set_expanded(self, expanded: bool) -> None:
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self._header.setChecked(expanded)
        self._header.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self._content.setVisible(expanded)
        self.toggled.emit(expanded)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_title(self, title: str) -> None:
        self._header.setText(title)

    def _on_header_clicked(self) -> None:
        self.set_expanded(self._header.isChecked())


# ---------------------------------------------------------------------------
# Flow layout
# ---------------------------------------------------------------------------


class FlowLayout(QLayout):
    """A layout that wraps its children onto new rows as space runs out.

    Qt ships no such layout; tag chips and filter pills need one.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        margin: int = 0,
        spacing: int = 6,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:  # pragma: no cover - Qt teardown
        while self._items:
            self._items.pop()

    # -- QLayout API --------------------------------------------------------

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._layout(width, apply=False)

    def setGeometry(self, rect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._layout(rect.width(), apply=True, origin=rect)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(
            margins.left() + margins.right(), margins.top() + margins.bottom()
        )

    def clear(self) -> None:
        """Remove and delete every child widget."""
        while self._items:
            item = self._items.pop()
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    # -- internals ----------------------------------------------------------

    def _layout(self, width: int, *, apply: bool, origin=None) -> int:
        margins = self.contentsMargins()
        left = (origin.x() if origin else 0) + margins.left()
        top = (origin.y() if origin else 0) + margins.top()
        right_limit = (origin.x() if origin else 0) + width - margins.right()

        x, y, row_height = left, top, 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._spacing
            if next_x - self._spacing > right_limit and row_height > 0:
                x = left
                y += row_height + self._spacing
                next_x = x + hint.width() + self._spacing
                row_height = 0
            if apply:
                from PyQt6.QtCore import QRect  # local import keeps the header light

                item.setGeometry(QRect(x, y, hint.width(), hint.height()))
            x = next_x
            row_height = max(row_height, hint.height())
        return y + row_height - top + margins.bottom()


def add_widgets(layout: QLayout, widgets: Iterable[QWidget]) -> None:
    """Append several widgets to a layout in order."""
    for widget in widgets:
        layout.addWidget(widget)
