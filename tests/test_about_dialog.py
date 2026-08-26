"""The About box: what the product is, and who to contact about it."""

from __future__ import annotations

from typing import Any

import pytest

from app.constants import (
    APP_NAME,
    APP_VERSION,
    DEVELOPER_EMAIL,
    DEVELOPER_NAME,
    DEVELOPER_TELEGRAM,
    DEVELOPER_WHATSAPP,
    DEVELOPER_WHATSAPP_DISPLAY,
)


@pytest.fixture
def about(qapp: Any, theme: Any) -> Any:
    from app.ui.dialogs.about_dialog import AboutDialog

    dialog = AboutDialog(theme.tokens)
    yield dialog
    dialog.close()


def _all_text(widget: Any) -> str:
    """Every visible string in the dialog, flattened."""
    from PyQt6.QtWidgets import QLabel, QPushButton

    parts: list[str] = []
    for child in widget.findChildren(QLabel):
        parts.append(child.text())
    for child in widget.findChildren(QPushButton):
        parts.append(child.text())
    return "\n".join(parts)


class TestIdentity:
    def test_shows_the_product_name_and_version(self, about: Any) -> None:
        text = _all_text(about)
        assert APP_NAME in text
        assert APP_VERSION in text

    def test_explains_what_the_app_does(self, about: Any) -> None:
        """Every declared capability must actually reach the screen."""
        from app.ui.dialogs.about_dialog import _CAPABILITIES

        text = _all_text(about)
        assert "dataset" in text.lower()
        for _glyph, title, detail in _CAPABILITIES:
            assert title in text, f"capability '{title}' is not rendered"
            assert detail in text, f"detail for '{title}' is not rendered"

    def test_covers_the_whole_workflow(self, about: Any) -> None:
        """The blurb should describe the loop, not just one feature."""
        text = _all_text(about).lower()
        for idea in ("annotation", "schema", "model", "export"):
            assert idea in text, f"the description never mentions {idea}"

    def test_shows_the_logo(self, about: Any) -> None:
        pixmap = about._glyph.pixmap()
        assert pixmap is not None and not pixmap.isNull()


class TestDeveloper:
    def test_shows_the_developer_name(self, about: Any) -> None:
        assert DEVELOPER_NAME in _all_text(about)

    @pytest.mark.parametrize(
        "value",
        [DEVELOPER_EMAIL, DEVELOPER_TELEGRAM, DEVELOPER_WHATSAPP_DISPLAY],
    )
    def test_shows_every_contact_route(self, about: Any, value: str) -> None:
        assert value in _all_text(about)

    def test_contacts_open_the_right_handlers(self, about: Any, monkeypatch: Any) -> None:
        """Each row must launch the correct scheme, not just display text."""
        from PyQt6.QtWidgets import QPushButton

        opened: list[str] = []
        monkeypatch.setattr(about, "_open", lambda url: opened.append(url))

        for button in about.findChildren(QPushButton):
            if button.text() in (
                DEVELOPER_EMAIL,
                DEVELOPER_TELEGRAM,
                DEVELOPER_WHATSAPP_DISPLAY,
            ):
                button.click()

        assert f"mailto:{DEVELOPER_EMAIL}" in opened
        assert any(
            url.startswith("https://t.me/") and DEVELOPER_TELEGRAM.lstrip("@") in url
            for url in opened
        )
        assert any(url.startswith("https://wa.me/") for url in opened)

    def test_whatsapp_link_uses_bare_digits(self, about: Any) -> None:
        """wa.me rejects '+' and spaces."""
        from app.ui.dialogs.about_dialog import _digits

        digits = _digits(DEVELOPER_WHATSAPP)
        assert digits.isdigit()
        assert "+" not in digits and " " not in digits
        assert digits == "15404436640"

    def test_copy_puts_the_value_on_the_clipboard(self, about: Any) -> None:
        from PyQt6.QtGui import QGuiApplication

        about._copy(DEVELOPER_EMAIL, "Email")
        clipboard = QGuiApplication.clipboard()
        assert clipboard is not None
        assert clipboard.text() == DEVELOPER_EMAIL

    def test_a_failed_open_is_reported_not_raised(
        self, about: Any, monkeypatch: Any
    ) -> None:
        from PyQt6.QtGui import QDesktopServices

        monkeypatch.setattr(
            QDesktopServices, "openUrl", staticmethod(lambda _url: False)
        )
        about._open("mailto:nobody@example.com")  # must not raise
        assert about._status.isVisibleTo(about)


class TestNoBuildEnvironment:
    """A finished product does not show its interpreter to the user."""

    @pytest.mark.parametrize(
        "term", ["Python", "PyQt", "CPython", "Qt 6", "Schema format", "Project format"]
    )
    def test_environment_details_are_not_shown(self, about: Any, term: str) -> None:
        assert term not in _all_text(about), f"'{term}' should not be in the About box"

    def test_the_log_folder_is_still_reachable_from_help(self) -> None:
        """Removing it from About must not lose the support path entirely."""
        import inspect

        from app.ui import main_window

        source = inspect.getsource(main_window)
        assert "open_logs" in source
        assert "Open &Log Folder" in source or "Open Log Folder" in source
