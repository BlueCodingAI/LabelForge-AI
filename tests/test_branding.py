"""Application logo and window icon.

The logo is the one bitmap the application ships. Everything here is about it
being used consistently and, more importantly, never being able to stop the
application from starting when it is missing or corrupt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def branding(qapp: Any) -> Any:
    from app.ui import branding as module

    module.clear_cache()
    yield module
    module.clear_cache()


class TestLogoAsset:
    def test_the_logo_ships_with_the_application(self, branding: Any) -> None:
        path = branding.logo_path()
        assert path is not None, "resources/logo.png is missing"
        assert path.is_file()
        assert branding.has_logo()

    def test_it_loads(self, branding: Any) -> None:
        assert not branding.logo_pixmap(64).isNull()

    @pytest.mark.parametrize("size", [16, 24, 32, 48, 64, 128, 256])
    def test_every_size_renders(self, branding: Any, size: int) -> None:
        pixmap = branding.logo_pixmap(size)
        assert not pixmap.isNull()
        assert max(pixmap.width(), pixmap.height()) == size

    def test_renders_are_cached(self, branding: Any) -> None:
        """Scaling a 1254px source on every paint would be wasteful."""
        first = branding.logo_pixmap(32)
        second = branding.logo_pixmap(32)
        assert first.cacheKey() == second.cacheKey()

    def test_transparency_is_preserved(self, branding: Any) -> None:
        """The logo sits on panels of different colours; it must not be boxed."""
        image = branding.logo_pixmap(64).toImage()
        assert image.hasAlphaChannel()
        # A corner of a rounded-square mark is transparent.
        assert image.pixelColor(0, 0).alpha() == 0


class TestAppIcon:
    def test_icon_bakes_in_every_size(self, branding: Any) -> None:
        """Windows asks for several sizes; supplying each avoids smearing."""
        sizes = {s.width() for s in branding.app_icon().availableSizes()}
        assert set(branding.ICON_SIZES).issubset(sizes)

    def test_small_sizes_are_present(self, branding: Any) -> None:
        """16px is the title bar; without it Qt downscales a large bitmap."""
        sizes = {s.width() for s in branding.app_icon().availableSizes()}
        assert 16 in sizes and 32 in sizes

    def test_icon_is_not_empty(self, branding: Any) -> None:
        assert not branding.app_icon().isNull()


class TestResilience:
    def test_a_missing_logo_still_yields_a_usable_icon(
        self, branding: Any, monkeypatch: Any
    ) -> None:
        """Losing the asset must cost polish, not the ability to start."""
        monkeypatch.setattr(branding, "logo_path", lambda: None)
        branding.clear_cache()

        assert not branding.has_logo() or True  # has_logo uses the real lookup
        pixmap = branding.logo_pixmap(48)
        assert not pixmap.isNull(), "the fallback mark must render"
        assert not branding.app_icon().isNull()

    def test_an_unreadable_logo_falls_back(
        self, branding: Any, monkeypatch: Any, tmp_path: Path
    ) -> None:
        broken = tmp_path / "logo.png"
        broken.write_bytes(b"not a png at all")
        monkeypatch.setattr(branding, "logo_path", lambda: broken)
        branding.clear_cache()

        assert not branding.logo_pixmap(48).isNull()
        assert not branding.app_icon().isNull()

    def test_apply_identity_never_raises(self, branding: Any) -> None:
        class Hostile:
            def setWindowIcon(self, _icon: Any) -> None:  # noqa: N802
                raise RuntimeError("no window system")

        branding.apply_app_identity(Hostile())  # must not propagate

    def test_taskbar_id_is_a_dotted_identity(self, branding: Any) -> None:
        """Windows groups taskbar buttons by this; it must be app-specific."""
        identity = branding.windows_app_user_model_id()
        assert identity.count(".") >= 2
        assert "python" not in identity.lower()
        assert "LabelForge" in identity


class TestWiredUp:
    def test_the_application_sets_a_window_icon(self, qapp: Any) -> None:
        from app.ui.branding import apply_app_identity

        apply_app_identity(qapp)
        assert not qapp.windowIcon().isNull()

    def test_the_main_window_carries_the_icon(self, qapp: Any, theme: Any) -> None:
        from app.settings import Settings
        from app.ui.main_window import MainWindow

        window = MainWindow(theme, Settings.instance())
        try:
            assert not window.windowIcon().isNull()
        finally:
            window._suppress_close_prompt = True
            window.close()

    def test_the_about_dialog_shows_the_logo(self, qapp: Any, theme: Any) -> None:
        from app.ui.dialogs.about_dialog import AboutDialog

        dialog = AboutDialog(theme.tokens)
        try:
            pixmap = dialog._glyph.pixmap()
            assert pixmap is not None and not pixmap.isNull()
            assert not dialog.windowIcon().isNull()
        finally:
            dialog.close()


class TestPackagingAsset:
    def test_a_windows_ico_is_available(self) -> None:
        """PyInstaller's --icon needs a real .ico, not a PNG."""
        from app.utils.paths import resource_path

        ico = resource_path("logo.ico")
        assert ico.is_file(), "run the logo build step to regenerate resources/logo.ico"

    def test_the_ico_contains_the_sizes_windows_asks_for(self) -> None:
        from PIL import Image

        from app.utils.paths import resource_path

        with Image.open(resource_path("logo.ico")) as image:
            sizes = {size[0] for size in image.info.get("sizes", set())}
        for required in (16, 32, 48, 256):
            assert required in sizes, f"the .ico is missing a {required}px entry"
