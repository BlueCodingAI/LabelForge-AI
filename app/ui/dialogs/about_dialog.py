"""The about box.

Answers the two questions a user of a finished product actually has: what does
this application do, and who do I contact about it. Build environment belongs
in a bug report, not in front of the person using the software, so it is not
shown here -- Help -> Open Log Folder is where a support conversation starts.
"""

from __future__ import annotations

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QDesktopServices, QGuiApplication
from PyQt6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    COPYRIGHT,
    DEVELOPER_EMAIL,
    DEVELOPER_NAME,
    DEVELOPER_TELEGRAM,
    DEVELOPER_WHATSAPP,
    DEVELOPER_WHATSAPP_DISPLAY,
)
from app.ui.branding import app_icon, logo_pixmap
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import Card, IconButton, SectionHeader, Separator
from app.utils.logging import get_logger

logger = get_logger(__name__)

#: The About box is the one place the full artwork is shown at size.
_LOGO_SIZE = 64

__all__ = ["AboutDialog"]

_DESCRIPTION = (
    "LabelForge AI is a workbench for building and reviewing the datasets that "
    "vision-language models are trained on. It brings the whole loop into one "
    "window: bring in the images and whatever annotations you already have, "
    "correct them against a schema you define yourself, and export in the exact "
    "shape your training run expects."
)

#: What the product does, in the user's terms. Deliberately capability-led
#: rather than a technology list.
_CAPABILITIES: tuple[tuple[str, str, str], ...] = (
    (
        "import",
        "Bring your data as it is",
        "Folders, sidecar JSON, manifests and JSONL — unknown fields kept.",
    ),
    (
        "draw_box",
        "Annotate precisely",
        "Zoomable canvas, eight-handle boxes, magnified view for small objects.",
    ),
    (
        "schema",
        "Define your own fields",
        "Choices, numbers, checklists and nested sub-fields you can rename.",
    ),
    (
        "ai",
        "Ask a local model",
        "Connect your own vision model; every suggestion is reviewed first.",
    ),
    (
        "human",
        "Keep the audit trail",
        "Every value records whether a human or a model wrote it.",
    ),
    (
        "export",
        "Export for training",
        "Per-image JSON, a manifest, JSON Lines or an instruction dataset.",
    ),
)


class AboutDialog(QDialog):
    """What the product does, and who to contact about it."""

    def __init__(self, tokens: DesignTokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._contact_buttons: list[tuple[IconButton, str]] = []

        self.setWindowTitle(f"About {APP_NAME}")
        self.setModal(True)
        # Word-wrapped labels report a tiny minimum height, so without a floor
        # the layout will happily crush the sections below them.
        self.setMinimumSize(540, 690)
        self.resize(580, 720)

        self._build_ui()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette after a live theme switch."""
        self._tokens = tokens
        self._glyph.setPixmap(logo_pixmap(_LOGO_SIZE))
        for button, glyph in self._contact_buttons:
            button.refresh_icon(tokens.accent)
            del glyph  # names kept for readability at the call site

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setWindowIcon(app_icon())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 16)
        layout.setSpacing(14)

        layout.addLayout(self._build_header())
        layout.addWidget(self._build_description())
        layout.addWidget(Separator(self))
        layout.addWidget(self._build_capabilities())
        layout.addWidget(self._build_developer())

        self._status = QLabel("", self)
        self._status.setProperty("role", "muted")
        self._status.setWordWrap(True)
        self._status.setVisible(False)
        layout.addWidget(self._status)

        layout.addStretch(1)
        layout.addLayout(self._build_footer())

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(14)

        self._glyph = QLabel(self)
        self._glyph.setPixmap(logo_pixmap(_LOGO_SIZE))
        self._glyph.setFixedSize(_LOGO_SIZE, _LOGO_SIZE)
        self._glyph.setScaledContents(True)
        self._glyph.setAlignment(Qt.AlignmentFlag.AlignTop)
        header.addWidget(self._glyph, 0)

        titles = QVBoxLayout()
        titles.setSpacing(2)

        name = QLabel(APP_NAME, self)
        name.setProperty("role", "heading")
        titles.addWidget(name)

        tagline = QLabel(APP_TAGLINE, self)
        tagline.setProperty("role", "caption")
        tagline.setWordWrap(True)
        titles.addWidget(tagline)

        version = QLabel(f"Version {APP_VERSION}", self)
        version.setProperty("role", "muted")
        titles.addWidget(version)

        header.addLayout(titles, 1)
        return header

    def _build_description(self) -> QWidget:
        blurb = QLabel(_DESCRIPTION, self)
        blurb.setProperty("role", "caption")
        blurb.setWordWrap(True)
        return blurb

    def _build_capabilities(self) -> QWidget:
        card = Card(self, margins=(16, 10, 16, 14), spacing=8)
        card.add(SectionHeader("What it does", card))

        for glyph, title, detail in _CAPABILITIES:
            row = QHBoxLayout()
            row.setSpacing(10)

            mark = QLabel(card)
            mark.setPixmap(icon(glyph, size=16, color=self._tokens.accent).pixmap(16, 16))
            mark.setFixedWidth(18)
            mark.setAlignment(Qt.AlignmentFlag.AlignTop)
            row.addWidget(mark, 0)

            text = QVBoxLayout()
            text.setSpacing(2)

            heading = QLabel(title, card)
            heading.setProperty("role", "subheading")
            # A word-wrapped label reports a near-zero minimum height, so
            # without a floor the layout crushes these two into each other.
            heading.setMinimumHeight(heading.fontMetrics().height() + 2)
            text.addWidget(heading)

            body = QLabel(detail, card)
            body.setProperty("role", "muted")
            body.setWordWrap(True)
            body.setMinimumHeight(body.fontMetrics().height() + 2)
            text.addWidget(body)

            row.addLayout(text, 1)

            card.add_layout(row)
        return card

    def _build_developer(self) -> QWidget:
        """Name plus one-click contact routes.

        Each row opens the appropriate handler and offers a copy button, since
        a support conversation usually starts by pasting an address somewhere
        else entirely.
        """
        card = Card(self, margins=(16, 10, 16, 14), spacing=6)
        card.add(SectionHeader("Developer", card))

        name = QLabel(DEVELOPER_NAME, card)
        name.setProperty("role", "subheading")
        card.add(name)

        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        contacts = (
            ("Email", DEVELOPER_EMAIL, f"mailto:{DEVELOPER_EMAIL}", "link"),
            (
                "Telegram",
                DEVELOPER_TELEGRAM,
                f"https://t.me/{DEVELOPER_TELEGRAM.lstrip('@')}",
                "link",
            ),
            (
                "WhatsApp",
                DEVELOPER_WHATSAPP_DISPLAY,
                f"https://wa.me/{_digits(DEVELOPER_WHATSAPP)}",
                "link",
            ),
        )

        for row, (label_text, value, url, glyph) in enumerate(contacts):
            label = QLabel(label_text, card)
            label.setProperty("role", "muted")
            label.setFixedWidth(80)
            grid.addWidget(label, row, 0)

            open_button = QPushButton(value, card)
            open_button.setProperty("variant", "ghost")
            open_button.setIcon(icon(glyph, size=14, color=self._tokens.accent))
            open_button.setCursor(Qt.CursorShape.PointingHandCursor)
            open_button.setToolTip(f"Open {url}")
            open_button.setStyleSheet("text-align: left;")
            open_button.clicked.connect(lambda _c=False, u=url: self._open(u))
            grid.addWidget(open_button, row, 1)

            copy_button = IconButton(
                "copy", f"Copy {label_text.lower()}", card, size=13,
                color=self._tokens.text_muted,
            )
            copy_button.clicked.connect(
                lambda _c=False, v=value, n=label_text: self._copy(v, n)
            )
            grid.addWidget(copy_button, row, 2)
            self._contact_buttons.append((copy_button, glyph))

        card.add_layout(grid)
        return card

    def _build_footer(self) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setSpacing(8)

        notice = QLabel(COPYRIGHT, self)
        notice.setProperty("role", "muted")
        footer.addWidget(notice, 1)

        close = QPushButton("Close", self)
        close.setProperty("variant", "primary")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        return footer

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _open(self, url: str) -> None:
        try:
            if QDesktopServices.openUrl(QUrl(url)):
                self._status.setVisible(False)
                return
            self._note(f"Could not open {url}", error=True)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Could not open %s: %s", url, exc)
            self._note(f"Could not open {url}", error=True)

    def _copy(self, value: str, what: str) -> None:
        try:
            clipboard = QGuiApplication.clipboard()
            if clipboard is None:
                self._note("No clipboard is available.", error=True)
                return
            clipboard.setText(value)
            self._note(f"{what} copied to the clipboard.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not copy %s: %s", what, exc)
            self._note(f"Could not copy the {what.lower()}.", error=True)

    def _note(self, message: str, *, error: bool = False) -> None:
        self._status.setText(message)
        self._status.setProperty("role", "error" if error else "muted")
        style = self._status.style()
        if style is not None:
            style.unpolish(self._status)
            style.polish(self._status)
        self._status.setVisible(True)


def _digits(number: str) -> str:
    """Strip a phone number down to the digits a wa.me link needs."""
    return "".join(character for character in number if character.isdigit())
