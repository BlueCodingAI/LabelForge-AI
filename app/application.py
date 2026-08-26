"""QApplication subclass: process-wide setup, theming and crash handling.

Owns the three things that must exist before any window does -- logging, the
theme, and a global exception hook that keeps an unexpected error from taking
the whole session down with it (spec 52).
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from types import TracebackType
from typing import Any, Sequence

from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtGui import QPixmapCache
from PyQt6.QtWidgets import QApplication

from app.constants import (
    APP_NAME,
    APP_VERSION,
    PROJECT_EXTENSIONS,
    ORG_DOMAIN,
    ORG_NAME,
    PIXMAP_CACHE_KB,
)
from app.settings import Settings
from app.ui.branding import apply_app_identity
from app.ui.icons import set_default_icon_color
from app.ui.theme import ThemeManager
from app.utils.logging import configure_logging, get_logger, log_file_path

logger = get_logger(__name__)

__all__ = ["StudioApplication", "run"]


class StudioApplication(QApplication):
    """The application object.

    Holds the :class:`Settings` and :class:`ThemeManager` singletons so that
    any widget can reach them via ``QApplication.instance()`` without a global.
    """

    def __init__(self, argv: Sequence[str]) -> None:
        super().__init__(list(argv))

        self.setApplicationName(APP_NAME)
        self.setApplicationVersion(APP_VERSION)
        self.setOrganizationName(ORG_NAME)
        self.setOrganizationDomain(ORG_DOMAIN)
        self.setDesktopFileName(APP_NAME)

        # Window icon and taskbar identity, before any window exists: Windows
        # reads the app-user-model id when the first top-level window appears.
        apply_app_identity(self)

        # Qt disables this by default; annotation work involves a lot of
        # hovering over toolbar buttons whose meaning is not obvious.
        self.setAttribute(Qt.ApplicationAttribute.AA_DontShowIconsInMenus, False)

        self.settings = Settings.instance()
        self.theme = ThemeManager(
            mode=self.settings.theme_mode, scale=self.settings.ui_scale
        )
        self.theme.apply(self)
        set_default_icon_color(self.theme.tokens.text_secondary)

        QPixmapCache.setCacheLimit(PIXMAP_CACHE_KB)

        self._main_window: Any = None
        self._handling_exception = False

    # ------------------------------------------------------------------

    @property
    def main_window(self) -> Any:
        return self._main_window

    def create_main_window(self) -> Any:
        from app.ui.main_window import MainWindow

        window = MainWindow(self.theme, self.settings)
        self._main_window = window
        return window

    # ------------------------------------------------------------------
    # Crash handling
    # ------------------------------------------------------------------

    def install_exception_hook(self) -> None:
        """Route uncaught exceptions to a recoverable dialog instead of exit."""
        sys.excepthook = self._handle_exception

    def _handle_exception(
        self,
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_traceback: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger.critical(
            "unhandled exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

        # A crash inside the crash handler must not recurse forever.
        if self._handling_exception:
            traceback.print_exception(exc_type, exc_value, exc_traceback)
            return
        self._handling_exception = True
        try:
            should_quit = self._show_crash_dialog(exc_type, exc_value, exc_traceback)
            if should_quit:
                self.quit()
        except Exception:  # noqa: BLE001 - last-resort reporting
            traceback.print_exception(exc_type, exc_value, exc_traceback)
        finally:
            self._handling_exception = False

    def _show_crash_dialog(
        self,
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_traceback: TracebackType | None,
    ) -> bool:
        try:
            from app.ui.dialogs.crash_dialog import show_crash_dialog

            return bool(
                show_crash_dialog(
                    exc_type, exc_value, exc_traceback, self.theme.tokens, self._main_window
                )
            )
        except Exception:  # noqa: BLE001 - fall back to a plain message box
            from PyQt6.QtWidgets import QMessageBox

            details = "".join(
                traceback.format_exception(exc_type, exc_value, exc_traceback)
            )
            box = QMessageBox(self._main_window)
            box.setIcon(QMessageBox.Icon.Critical)
            box.setWindowTitle("Unexpected error")
            box.setText("An unexpected error occurred.")
            box.setInformativeText(f"{exc_type.__name__}: {exc_value}")
            box.setDetailedText(f"{details}\n\nLog file: {log_file_path()}")
            box.setStandardButtons(
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Close
            )
            box.button(QMessageBox.StandardButton.Ok).setText("Continue")
            box.button(QMessageBox.StandardButton.Close).setText("Quit")
            return box.exec() == QMessageBox.StandardButton.Close


def run(argv: Sequence[str] | None = None) -> int:
    """Build the application, show the window and enter the event loop."""
    argv = list(sys.argv if argv is None else argv)

    settings = Settings.instance()
    log_path = configure_logging(level=settings.log_level)
    logger.info("%s %s starting", APP_NAME, APP_VERSION)
    logger.info("logging to %s", log_path)

    application = StudioApplication(argv)
    application.install_exception_hook()

    window = application.create_main_window()
    window.show()

    _open_startup_project(window, application, argv)

    return application.exec()


def _open_startup_project(window: Any, application: StudioApplication, argv: Sequence[str]) -> None:
    """Open a project named on the command line, or optionally the last one.

    Anything that fails here is logged and skipped rather than shown: the very
    first thing a user sees on launch must not be an error about a file they
    did not ask for. A project named explicitly on the command line is the one
    exception -- there the user did ask, so a failure is worth reporting.
    """
    for arg in argv[1:]:
        if arg.startswith("-"):
            continue
        candidate = Path(arg)
        if candidate.suffix.lower() not in PROJECT_EXTENSIONS:
            continue
        if not candidate.exists():
            logger.warning("project named on the command line not found: %s", candidate)
            continue
        window.open_project(candidate)
        return

    # Off by default; the app otherwise starts on a clean, empty project.
    if not application.settings.restore_last_project:
        return

    for recent in application.settings.recent_projects():
        try:
            if not recent.exists():
                continue
        except OSError:
            continue
        try:
            window.open_project(recent, report_errors=False)
        except Exception as exc:  # noqa: BLE001 - never block startup
            logger.warning("could not restore %s: %s", recent, exc)
            continue
        return
