"""The about box.

Small on purpose. It answers three questions and nothing else: what is this,
which versions am I running, and where do I find the log when something goes
wrong.
"""

from __future__ import annotations

import platform
import sys

from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR, QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    APP_NAME,
    APP_VERSION,
    PROJECT_FORMAT_VERSION,
    SCHEMA_FORMAT_VERSION,
)
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import Card, KeyValueRow, SectionHeader, Separator
from app.utils.logging import get_logger, log_file_path
from app.utils.paths import ensure_dir

logger = get_logger(__name__)

__all__ = ["AboutDialog"]

_DESCRIPTION = (
    "A desktop workbench for building and reviewing vision-language datasets. "
    "Import images with whatever JSON you already have, draw and correct "
    "bounding boxes against a schema you define, ask a local vision model for "
    "suggestions, and keep a provenance trail of what a human wrote versus what "
    "a model proposed - then export in the shape your training run expects."
)


class AboutDialog(QDialog):
    """Identity, versions and the log location."""

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens

        self.setWindowTitle(f"About {APP_NAME}")
        self.setModal(True)
        # Tall enough that the wrapped description cannot squeeze the version
        # rows: a QLabel with word wrap reports a very small minimum height, so
        # the layout would happily crush everything below it.
        self.setMinimumSize(460, 470)
        self.resize(520, 500)

        self._build_ui()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette after a live theme switch."""
        self._tokens = tokens
        self._glyph.setPixmap(
            icon("box", size=36, color=self._tokens.accent).pixmap(36, 36)
        )
        self._log_button.setIcon(
            icon("link", size=15, color=self._tokens.accent)
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 16)
        layout.setSpacing(16)

        header = QHBoxLayout()
        header.setSpacing(14)
        self._glyph = QLabel(self)
        self._glyph.setPixmap(
            icon("box", size=36, color=self._tokens.accent).pixmap(36, 36)
        )
        self._glyph.setAlignment(Qt.AlignmentFlag.AlignTop)
        header.addWidget(self._glyph, 0)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        name = QLabel(APP_NAME, self)
        name.setProperty("role", "heading")
        titles.addWidget(name)
        version = QLabel(f"Version {APP_VERSION}", self)
        version.setProperty("role", "muted")
        titles.addWidget(version)
        header.addLayout(titles, 1)
        layout.addLayout(header)

        blurb = QLabel(_DESCRIPTION, self)
        blurb.setProperty("role", "caption")
        blurb.setWordWrap(True)
        layout.addWidget(blurb)

        layout.addWidget(Separator(self))

        details = Card(self, margins=(16, 8, 16, 14), spacing=4)
        details.add(SectionHeader("Environment", details))
        for key, value in self._environment_rows():
            details.add(KeyValueRow(key, value, details, key_width=130))
        layout.addWidget(details)

        log_row = QHBoxLayout()
        log_row.setSpacing(8)
        log_label = QLabel("Log file", self)
        log_label.setProperty("role", "muted")
        log_label.setFixedWidth(130)
        log_row.addWidget(log_label)

        self._log_button = QPushButton(str(log_file_path()), self)
        self._log_button.setProperty("variant", "ghost")
        self._log_button.setIcon(icon("link", size=15, color=self._tokens.accent))
        self._log_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._log_button.setToolTip(f"Open {log_file_path().parent}")
        self._log_button.clicked.connect(self._on_open_log_folder)
        log_row.addWidget(self._log_button, 1)
        layout.addLayout(log_row)

        self._status = QLabel("", self)
        self._status.setProperty("role", "error")
        self._status.setWordWrap(True)
        self._status.setVisible(False)
        layout.addWidget(self._status)

        layout.addStretch(1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close = QPushButton("Close", self)
        close.setProperty("variant", "primary")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    @staticmethod
    def _environment_rows() -> list[tuple[str, str]]:
        """The versions a bug report needs, resolved defensively."""
        try:
            python = f"{platform.python_version()} ({platform.python_implementation()})"
        except Exception:  # noqa: BLE001
            python = sys.version.split()[0]
        try:
            system = f"{platform.system()} {platform.release()}"
        except Exception:  # noqa: BLE001
            system = sys.platform
        return [
            ("Python", python),
            ("Qt", QT_VERSION_STR),
            ("PyQt", PYQT_VERSION_STR),
            ("System", system),
            ("Project format", f"v{PROJECT_FORMAT_VERSION}"),
            ("Schema format", f"v{SCHEMA_FORMAT_VERSION}"),
        ]

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_open_log_folder(self) -> None:
        try:
            folder = log_file_path().parent
            ensure_dir(folder)
            if QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self._status.setVisible(False)
                return
            self._show_error(f"Could not open {folder}")
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Could not open the log folder: %s", exc)
            self._show_error(f"Could not open the log folder: {exc}")

    def _show_error(self, message: str) -> None:
        self._status.setText(message)
        self._status.setVisible(True)
