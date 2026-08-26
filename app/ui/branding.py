"""Application identity: the logo, the window icon and the taskbar identity.

The logo is the one bitmap the application ships (everything else is drawn at
runtime from :mod:`app.ui.icons`). It is loaded once, rendered into the sizes
Windows and Qt actually ask for, and cached.

Nothing here raises: a missing or unreadable logo degrades to a mark drawn from
the theme's accent colour, because losing an asset should cost the application
its polish, not its ability to start.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPen, QPixmap

from app.constants import APP_NAME, APP_SHORT_NAME, APP_VERSION, ORG_NAME
from app.utils.logging import get_logger
from app.utils.paths import resource_path

logger = get_logger(__name__)

__all__ = [
    "logo_path",
    "logo_pixmap",
    "app_icon",
    "has_logo",
    "apply_app_identity",
    "windows_app_user_model_id",
]

#: Sizes baked into the window icon. Windows asks for several of these at
#: different moments (title bar, Alt-Tab, taskbar, the large icon in the
#: task-switcher), and supplying each avoids Qt smearing one scaled bitmap.
ICON_SIZES: tuple[int, ...] = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)

_LOGO_FILENAMES: tuple[str, ...] = ("logo.png", "logo.ico", "icon.png")


def logo_path() -> Path | None:
    """Locate the shipped logo, or ``None`` when it is absent."""
    for name in _LOGO_FILENAMES:
        candidate = resource_path(name)
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def has_logo() -> bool:
    return logo_path() is not None


@lru_cache(maxsize=1)
def _source_pixmap() -> QPixmap | None:
    """The logo at its native resolution, loaded once."""
    path = logo_path()
    if path is None:
        logger.warning(
            "no logo found in %s; falling back to a drawn mark", resource_path("")
        )
        return None
    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        logger.warning("logo at %s could not be decoded", path)
        return None
    return pixmap


@lru_cache(maxsize=32)
def logo_pixmap(size: int) -> QPixmap:
    """The logo rendered square at ``size`` device pixels.

    Falls back to a drawn mark when no usable logo is present, so callers never
    have to handle a null pixmap.
    """
    source = _source_pixmap()
    if source is None:
        return _fallback_pixmap(size)
    return source.scaled(
        QSize(size, size),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


@lru_cache(maxsize=1)
def app_icon() -> QIcon:
    """The window/taskbar icon, with every size in :data:`ICON_SIZES` baked in."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(logo_pixmap(size))
    return icon


def windows_app_user_model_id() -> str:
    """The identity Windows groups taskbar buttons by.

    Without setting this, a Python-hosted application inherits the interpreter's
    identity and the taskbar shows the generic Python icon instead of ours.
    """
    return f"{ORG_NAME}.{APP_SHORT_NAME}.App.{APP_VERSION.split('.')[0]}"


def apply_app_identity(application: object) -> None:
    """Install the window icon and, on Windows, the taskbar identity.

    Call once, before any window is created: Windows reads the app-user-model
    id when the first top-level window appears, and setting it afterwards has
    no effect on that session's taskbar button.
    """
    _set_windows_app_user_model_id()
    try:
        application.setWindowIcon(app_icon())  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - branding must never block startup
        logger.warning("could not set the application icon: %s", exc)


def _set_windows_app_user_model_id() -> None:
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(  # type: ignore[attr-defined]
            windows_app_user_model_id()
        )
    except Exception as exc:  # noqa: BLE001 - cosmetic; never fatal
        logger.debug("could not set the taskbar identity: %s", exc)


def _fallback_pixmap(size: int) -> QPixmap:
    """A simple wordmark used when the logo file is missing.

    Deliberately plain: it exists so the application still has *an* identity in
    the title bar, not to imitate the real artwork.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        radius = size * 0.22
        body = QRectF(size * 0.06, size * 0.06, size * 0.88, size * 0.88)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#14213d")))
        painter.drawRoundedRect(body, radius, radius)

        painter.setPen(QPen(QColor("#2f81f7"), max(1.0, size * 0.035)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(body, radius, radius)

        if size >= 24:
            font = QFont(painter.font())
            font.setPixelSize(int(size * 0.58))
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QPen(QColor("#2f81f7")))
            painter.drawText(pixmap.rect(), int(Qt.AlignmentFlag.AlignCenter), "L")
    finally:
        painter.end()
    return pixmap


def clear_cache() -> None:
    """Drop cached renders (used by tests and after replacing the logo file)."""
    _source_pixmap.cache_clear()
    logo_pixmap.cache_clear()
    app_icon.cache_clear()
