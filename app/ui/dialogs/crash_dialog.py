"""Last-resort error reporting.

An unhandled exception in a Qt slot does not stop the event loop, so the
application usually keeps running with one broken interaction. That is far
better than exiting, but it must not be silent: the user has to know something
went wrong, has to be able to hand the details to someone who can fix it, and
has to be told whether their work is safe.

Everything here is written on the assumption that the application is already in
a bad state, so it never raises: :func:`show_crash_dialog` degrades to printing
the traceback when Qt itself cannot be used.
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime
from types import TracebackType

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.constants import APP_NAME, APP_VERSION
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import Card, Separator
from app.utils.logging import get_logger, log_file_path, redact
from app.utils.paths import ensure_dir

logger = get_logger(__name__)

__all__ = ["CrashDialog", "show_crash_dialog", "format_traceback"]

#: The one-line summary is a headline, not the whole story; the rest is in
#: View Details.
_SUMMARY_LIMIT = 240


def format_traceback(
    exc_type: type[BaseException] | None,
    exc_value: BaseException | None,
    exc_traceback: TracebackType | None,
) -> str:
    """Full formatted traceback, credential- and payload-redacted.

    A traceback can carry an exception message containing a base URL with an
    embedded key, so it goes through the same redaction as the log before it is
    shown or copied.
    """
    try:
        if exc_type is None and exc_value is None:
            return "No exception information is available."
        lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
        return redact("".join(lines).rstrip())
    except Exception as exc:  # noqa: BLE001 - formatting must never fail here
        return f"The traceback could not be formatted: {exc!r}"


def _summarise(
    exc_type: type[BaseException] | None, exc_value: BaseException | None
) -> str:
    """One line naming the exception, safe against a broken ``__str__``."""
    name = getattr(exc_type, "__name__", None) or type(exc_value).__name__
    try:
        detail = str(exc_value).strip()
    except Exception:  # noqa: BLE001 - a custom __str__ may itself raise
        detail = "<the exception could not be rendered>"
    text = f"{name}: {detail}" if detail else str(name)
    text = redact(" ".join(text.split()))
    if len(text) > _SUMMARY_LIMIT:
        text = text[: _SUMMARY_LIMIT - 1] + "…"
    return text


def _autosave_note() -> str:
    """A truthful sentence about the safety of the user's work.

    The reassurance is only worth printing if autosave is actually on, so the
    stored preference is consulted rather than assumed.
    """
    try:
        from app.settings import Settings  # local: keep the crash path shallow

        settings = Settings.instance()
        if settings.autosave_enabled:
            seconds = settings.autosave_interval_seconds
            return (
                f"Autosave is on ({seconds}s), so your annotations were written "
                "to the recovery file recently. Save the project now to be sure."
            )
        return (
            "Autosave is currently off, so anything changed since your last "
            "save exists only in this window. Save the project before you quit."
        )
    except Exception:  # noqa: BLE001 - never let diagnostics break the report
        return (
            "If autosave is on, your recent annotations were written to the "
            "recovery file. Save the project before you quit to be sure."
        )


class CrashDialog(QDialog):
    """Reports one unhandled exception and lets the user decide what to do.

    Continue is the default: an exception raised inside one panel rarely means
    the whole session is unusable, and quitting is the option that loses work.
    """

    def __init__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._should_quit = False
        self._summary = _summarise(exc_type, exc_value)
        self._traceback = format_traceback(exc_type, exc_value, exc_traceback)

        self.setWindowTitle(f"{APP_NAME} - unexpected error")
        self.setModal(True)
        self.setMinimumSize(560, 320)
        self.resize(680, 360)

        self._build_ui()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def should_quit(self) -> bool:
        """True when the user asked to close the application."""
        return self._should_quit

    @property
    def report_text(self) -> str:
        """The full report as it would land on the clipboard."""
        return self._report()

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette after a live theme switch."""
        self._tokens = tokens
        self._glyph.setPixmap(
            icon("warning", size=28, color=self._tokens.danger).pixmap(28, 28)
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        try:
            from app.ui.branding import app_icon

            self.setWindowIcon(app_icon())
        except Exception:  # noqa: BLE001 - a crash dialog must never crash
            pass
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(12)
        self._glyph = QLabel(self)
        self._glyph.setPixmap(
            icon("warning", size=28, color=self._tokens.danger).pixmap(28, 28)
        )
        self._glyph.setAlignment(Qt.AlignmentFlag.AlignTop)
        header.addWidget(self._glyph, 0)

        titles = QVBoxLayout()
        titles.setSpacing(4)
        heading = QLabel("An unexpected error occurred.", self)
        heading.setProperty("role", "subheading")
        heading.setWordWrap(True)
        titles.addWidget(heading)

        blurb = QLabel(
            "The application is still running. If the panel you were using "
            "stops responding correctly, save your work and restart.",
            self,
        )
        blurb.setProperty("role", "muted")
        blurb.setWordWrap(True)
        titles.addWidget(blurb)
        header.addLayout(titles, 1)
        layout.addLayout(header)

        summary_card = Card(self, margins=(14, 12, 14, 12), spacing=6)
        summary = QLabel(self._summary, summary_card)
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_card.add(summary)
        layout.addWidget(summary_card)

        note = QLabel(_autosave_note(), self)
        note.setProperty("role", "caption")
        note.setWordWrap(True)
        layout.addWidget(note)

        self._details = QPlainTextEdit(self)
        self._details.setObjectName("CodeView")
        self._details.setReadOnly(True)
        self._details.setPlainText(self._traceback)
        self._details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._details.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        self._details.setMinimumHeight(180)
        self._details.setVisible(False)
        layout.addWidget(self._details, 1)

        self._copy_status = QLabel("", self)
        self._copy_status.setProperty("role", "success")
        self._copy_status.setVisible(False)
        layout.addWidget(self._copy_status)

        layout.addWidget(Separator(self))

        buttons = QHBoxLayout()
        buttons.setSpacing(8)

        self._details_button = QPushButton("View Details", self)
        self._details_button.setCheckable(True)
        self._details_button.setProperty("variant", "ghost")
        self._details_button.setToolTip("Show the full traceback.")
        self._details_button.toggled.connect(self._on_toggle_details)
        buttons.addWidget(self._details_button)

        copy_button = QPushButton("Copy Error", self)
        copy_button.setToolTip(
            "Copy the traceback and version information to the clipboard."
        )
        copy_button.clicked.connect(self._on_copy)
        buttons.addWidget(copy_button)

        log_button = QPushButton("Open Log Folder", self)
        log_button.setToolTip(f"Open {log_file_path().parent}")
        log_button.clicked.connect(self._on_open_log_folder)
        buttons.addWidget(log_button)

        buttons.addStretch(1)

        quit_button = QPushButton("Quit", self)
        quit_button.setProperty("variant", "danger")
        quit_button.setToolTip("Close the application.")
        quit_button.clicked.connect(self._on_quit)
        buttons.addWidget(quit_button)

        continue_button = QPushButton("Continue", self)
        continue_button.setProperty("variant", "primary")
        continue_button.setDefault(True)
        continue_button.setAutoDefault(True)
        continue_button.setToolTip("Dismiss this report and keep working.")
        continue_button.clicked.connect(self._on_continue)
        buttons.addWidget(continue_button)

        layout.addLayout(buttons)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_toggle_details(self, shown: bool) -> None:
        try:
            self._details.setVisible(shown)
            self._details_button.setText("Hide Details" if shown else "View Details")
            if shown:
                self.resize(max(self.width(), 760), max(self.height(), 560))
            else:
                self.adjustSize()
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Could not toggle the crash details: %s", exc)

    def _on_copy(self) -> None:
        try:
            clipboard = QGuiApplication.clipboard()
            if clipboard is None:
                self._flash("The clipboard is unavailable on this system.", ok=False)
                return
            clipboard.setText(self._report())
            self._flash("Error report copied to the clipboard.", ok=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not copy the crash report: %s", exc)
            self._flash(f"Could not copy the report: {exc}", ok=False)

    def _on_open_log_folder(self) -> None:
        try:
            folder = log_file_path().parent
            ensure_dir(folder)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self._flash(f"Could not open {folder}", ok=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not open the log folder: %s", exc)
            self._flash(f"Could not open the log folder: {exc}", ok=False)

    def _on_continue(self) -> None:
        self._should_quit = False
        self.accept()

    def _on_quit(self) -> None:
        """Quit, after saying plainly what is at stake."""
        try:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Quit now?")
            box.setText("Quit the application?")
            box.setInformativeText(
                "Any annotation changes made since the last save or autosave "
                "will be lost. Choosing Continue instead lets you save first."
            )
            confirm = box.addButton("Quit", QMessageBox.ButtonRole.DestructiveRole)
            cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(cancel)
            box.exec()
            if box.clickedButton() is not confirm:
                return
        except Exception as exc:  # noqa: BLE001 - if the prompt fails, honour Quit
            logger.warning("Quit confirmation failed: %s", exc)
        self._should_quit = True
        self.reject()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _report(self) -> str:
        try:
            from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

            qt_line = f"Qt {QT_VERSION_STR} / PyQt {PYQT_VERSION_STR}"
        except Exception:  # noqa: BLE001
            qt_line = "Qt version unavailable"
        header = "\n".join(
            [
                f"{APP_NAME} {APP_VERSION}",
                f"Time     : {datetime.now().astimezone().isoformat(timespec='seconds')}",
                f"Python   : {sys.version.split()[0]} ({sys.platform})",
                f"Qt       : {qt_line}",
                f"Log file : {log_file_path()}",
                "",
            ]
        )
        return f"{header}{self._traceback}\n"

    def _flash(self, message: str, *, ok: bool) -> None:
        self._copy_status.setText(message)
        self._copy_status.setProperty("role", "success" if ok else "error")
        style = self._copy_status.style()
        if style is not None:
            style.unpolish(self._copy_status)
            style.polish(self._copy_status)
        self._copy_status.setVisible(True)


def show_crash_dialog(
    exc_type: type[BaseException] | None,
    exc_value: BaseException | None,
    tb: TracebackType | None,
    tokens: DesignTokens | None = None,
    parent: QWidget | None = None,
) -> bool:
    """Report a crash and return True when the user asked to quit.

    Safe to call straight from ``sys.excepthook``: it logs first, never raises,
    and falls back to printing the traceback when there is no usable
    ``QApplication`` (headless start-up failures, or a crash during shutdown
    after the widgets are gone).
    """
    text = format_traceback(exc_type, exc_value, tb)
    try:
        logger.critical("Unhandled exception:\n%s", text)
    except Exception:  # noqa: BLE001 - logging is best effort in this path
        pass

    try:
        if QApplication.instance() is None:
            _print_fallback(text)
            return False

        resolved = tokens
        if resolved is None:
            from app.ui.theme import DARK_TOKENS  # local: only needed as a fallback

            resolved = DARK_TOKENS

        dialog = CrashDialog(exc_type, exc_value, tb, resolved, parent)
        dialog.exec()
        return bool(dialog.should_quit)
    except Exception as exc:  # noqa: BLE001 - the reporter itself must not crash
        try:
            logger.critical("The crash dialog could not be shown: %r", exc)
        except Exception:  # noqa: BLE001
            pass
        _print_fallback(text)
        return False


def _print_fallback(text: str) -> None:
    """Write the report to stderr when no GUI is available."""
    try:
        stream = sys.stderr
        if stream is None:  # a windowed build has no console at all
            return
        stream.write(f"\n{APP_NAME} {APP_VERSION} - unhandled exception\n")
        stream.write(text + "\n")
        stream.flush()
    except Exception:  # noqa: BLE001
        pass
