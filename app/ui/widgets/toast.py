"""Non-intrusive toast notifications.

Spec section 65 asks for feedback without modal dialogs. Toasts stack in the
bottom-right of the host widget, fade in, hold, and fade out. They are purely
informational: anything the user must decide still gets a real dialog.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import (
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.constants import Severity
from app.ui.icons import icon
from app.ui.widgets.common import IconButton

__all__ = ["Toast", "ToastManager", "ToastRequest"]

_TONE_ICONS = {
    "success": "success",
    "info": "info",
    "warning": "warning",
    "error": "error",
}

_SEVERITY_TO_TONE = {
    Severity.INFO.value: "info",
    Severity.WARNING.value: "warning",
    Severity.ERROR.value: "error",
}


@dataclass(slots=True)
class ToastRequest:
    """A queued notification."""

    message: str
    tone: str = "info"
    duration_ms: int = 3500
    action_text: str = ""
    action: Callable[[], None] | None = None


class Toast(QWidget):
    """One notification card."""

    dismissed = pyqtSignal(object)

    def __init__(self, request: ToastRequest, parent: QWidget) -> None:
        super().__init__(parent)
        self._request = request
        self.setObjectName("Toast")
        self.setProperty("tone", request.tone)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 8, 10)
        layout.setSpacing(10)

        glyph = QLabel(self)
        glyph.setPixmap(icon(_TONE_ICONS.get(request.tone, "info"), size=16).pixmap(16, 16))
        glyph.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(glyph)

        text = QLabel(request.message, self)
        text.setObjectName("ToastText")
        text.setWordWrap(True)
        text.setMaximumWidth(340)
        layout.addWidget(text, 1)

        if request.action_text and request.action is not None:
            action_button = QPushButton(request.action_text, self)
            action_button.setProperty("variant", "ghost")
            action_button.setCursor(Qt.CursorShape.PointingHandCursor)
            action_button.clicked.connect(self._on_action)
            layout.addWidget(action_button)

        close = IconButton("close", "Dismiss", self, size=13)
        close.clicked.connect(self.dismiss)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignTop)

        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(0.0)
        self.setGraphicsEffect(self._effect)

        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(160)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._hold = QTimer(self)
        self._hold.setSingleShot(True)
        self._hold.timeout.connect(self.dismiss)

        self.adjustSize()

    @property
    def request(self) -> ToastRequest:
        return self._request

    def show_toast(self) -> None:
        self.show()
        self.raise_()
        self._fade.stop()
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(1.0)
        self._fade.start()
        if self._request.duration_ms > 0:
            self._hold.start(self._request.duration_ms)

    def dismiss(self) -> None:
        self._hold.stop()
        self._fade.stop()
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(0.0)
        try:
            self._fade.finished.disconnect()
        except TypeError:
            pass
        self._fade.finished.connect(self._finish)
        self._fade.start()

    def _finish(self) -> None:
        self.dismissed.emit(self)
        self.hide()
        self.deleteLater()

    def _on_action(self) -> None:
        callback = self._request.action
        self._hold.stop()
        self.dismiss()
        if callback is not None:
            callback()

    def enterEvent(self, event: QEvent) -> None:  # noqa: N802
        # Pause the countdown while the pointer rests on the toast so a user
        # reading a long message is not cut off mid-sentence.
        self._hold.stop()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802
        if self._request.duration_ms > 0:
            self._hold.start(max(1200, self._request.duration_ms // 2))
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.dismiss()
        super().mouseReleaseEvent(event)


class ToastManager(QObject):
    """Owns the stack of toasts shown over a host widget."""

    def __init__(self, host: QWidget, *, max_visible: int = 4) -> None:
        super().__init__(host)
        self._host = host
        self._max_visible = max_visible
        self._toasts: list[Toast] = []
        self._enabled = True
        self._default_duration = 3500
        host.installEventFilter(self)

    # -- configuration ------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self.clear()

    def set_default_duration(self, milliseconds: int) -> None:
        self._default_duration = max(800, milliseconds)

    # -- posting ------------------------------------------------------------

    def show(
        self,
        message: str,
        tone: str = "info",
        *,
        duration_ms: int | None = None,
        action_text: str = "",
        action: Callable[[], None] | None = None,
    ) -> Toast | None:
        """Post a toast. Returns ``None`` when notifications are disabled."""
        if not self._enabled or not message:
            return None
        request = ToastRequest(
            message=message,
            tone=tone,
            duration_ms=self._default_duration if duration_ms is None else duration_ms,
            action_text=action_text,
            action=action,
        )
        toast = Toast(request, self._host)
        toast.dismissed.connect(self._on_dismissed)
        self._toasts.append(toast)

        while len(self._toasts) > self._max_visible:
            oldest = self._toasts[0]
            oldest.dismiss()
            break

        self._reposition()
        toast.show_toast()
        return toast

    def success(self, message: str, **kwargs: object) -> Toast | None:
        return self.show(message, "success", **kwargs)  # type: ignore[arg-type]

    def info(self, message: str, **kwargs: object) -> Toast | None:
        return self.show(message, "info", **kwargs)  # type: ignore[arg-type]

    def warning(self, message: str, **kwargs: object) -> Toast | None:
        return self.show(message, "warning", duration_ms=5000, **kwargs)  # type: ignore[arg-type]

    def error(self, message: str, **kwargs: object) -> Toast | None:
        return self.show(message, "error", duration_ms=7000, **kwargs)  # type: ignore[arg-type]

    def from_severity(self, message: str, severity: str) -> Toast | None:
        tone = _SEVERITY_TO_TONE.get(severity, "info")
        duration = {"error": 7000, "warning": 5000}.get(tone)
        return self.show(message, tone, duration_ms=duration)

    def clear(self) -> None:
        for toast in list(self._toasts):
            toast.dismiss()

    # -- layout -------------------------------------------------------------

    def _on_dismissed(self, toast: Toast) -> None:
        if toast in self._toasts:
            self._toasts.remove(toast)
        self._reposition()

    def _reposition(self) -> None:
        margin = 16
        spacing = 8
        bottom = self._host.height() - margin
        for toast in reversed(self._toasts):
            toast.adjustSize()
            width = toast.width()
            height = toast.height()
            x = self._host.width() - width - margin
            y = bottom - height
            toast.move(QPoint(max(margin, x), max(margin, y)))
            toast.raise_()
            bottom = y - spacing

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._host and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
        ):
            self._reposition()
        return False
