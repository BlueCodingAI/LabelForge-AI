"""Vector icon set drawn at runtime.

Icons are painted from path data rather than loaded from PNG files. That keeps
the repository free of binary assets, makes every icon crisp at any DPI, and
lets the same glyph recolour itself when the theme changes -- none of which is
true of a shipped bitmap.

Usage::

    button.setIcon(icon("save"))
    button.setIcon(icon("delete", color=tokens.danger))
"""

from __future__ import annotations

from typing import Final

from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

__all__ = ["icon", "icon_names", "clear_icon_cache", "set_default_icon_color"]

#: All glyphs are authored on a 24x24 grid and scaled from there.
_GRID: Final[float] = 24.0

_DEFAULT_COLOR = "#a8b0bd"

_CACHE: dict[tuple[str, str, int, float], QIcon] = {}


# ---------------------------------------------------------------------------
# Path data
# ---------------------------------------------------------------------------
#
# Each entry is a list of subpaths. A subpath is either:
#   ("line",   [(x, y), ...])                 -- polyline
#   ("poly",   [(x, y), ...])                 -- closed polygon (stroked)
#   ("fill",   [(x, y), ...])                 -- closed polygon (filled)
#   ("rect",   (x, y, w, h, radius))          -- rounded rectangle
#   ("circle", (cx, cy, r))                   -- circle (stroked)
#   ("dot",    (cx, cy, r))                   -- circle (filled)
#   ("arc",    (x, y, w, h, start_deg, span_deg))

_ICONS: Final[dict[str, list[tuple[str, object]]]] = {
    # --- files / project -------------------------------------------------
    "new": [
        ("line", [(13, 3), (6, 3), (6, 21), (18, 21), (18, 8)]),
        ("line", [(13, 3), (18, 8), (13, 8), (13, 3)]),
    ],
    "open": [
        ("line", [(3, 7), (10, 7), (12, 9), (21, 9), (21, 19), (3, 19), (3, 7)]),
    ],
    "save": [
        ("line", [(4, 4), (16, 4), (20, 8), (20, 20), (4, 20), (4, 4)]),
        ("line", [(8, 4), (8, 10), (15, 10), (15, 4)]),
        ("rect", (8, 14, 8, 6, 1.0)),
    ],
    "save_as": [
        ("line", [(4, 4), (14, 4), (18, 8), (18, 14)]),
        ("line", [(4, 4), (4, 20), (12, 20)]),
        ("line", [(15, 21), (21, 15), (19, 13), (13, 19), (13, 21), (15, 21)]),
    ],
    "project": [
        ("rect", (3, 5, 18, 15, 2.0)),
        ("line", [(3, 10), (21, 10)]),
        ("line", [(9, 5), (9, 10)]),
    ],
    "import": [
        ("line", [(12, 3), (12, 15)]),
        ("line", [(7, 10), (12, 15), (17, 10)]),
        ("line", [(4, 19), (20, 19)]),
    ],
    "export": [
        ("line", [(12, 16), (12, 4)]),
        ("line", [(7, 9), (12, 4), (17, 9)]),
        ("line", [(4, 20), (20, 20)]),
    ],
    "folder": [
        ("line", [(3, 6), (10, 6), (12, 8), (21, 8), (21, 19), (3, 19), (3, 6)]),
    ],
    "image": [
        ("rect", (3, 5, 18, 14, 2.0)),
        ("dot", (8.5, 10, 1.6)),
        ("line", [(4, 17), (10, 11), (14, 15), (17, 12), (20, 15)]),
    ],
    # --- navigation ------------------------------------------------------
    "prev": [("line", [(15, 5), (8, 12), (15, 19)])],
    "next": [("line", [(9, 5), (16, 12), (9, 19)])],
    "first": [("line", [(16, 5), (9, 12), (16, 19)]), ("line", [(7, 5), (7, 19)])],
    "last": [("line", [(8, 5), (15, 12), (8, 19)]), ("line", [(17, 5), (17, 19)])],
    "chevron_down": [("line", [(6, 9), (12, 15), (18, 9)])],
    "chevron_right": [("line", [(9, 6), (15, 12), (9, 18)])],
    "chevron_up": [("line", [(6, 15), (12, 9), (18, 15)])],
    # --- editing ---------------------------------------------------------
    "undo": [
        ("line", [(4, 11), (9, 6)]),
        ("line", [(4, 11), (9, 16)]),
        ("line", [(4, 11), (14, 11)]),
        ("arc", (10, 11, 10, 9, 90, -180)),
        ("line", [(20, 15), (20, 19), (10, 19)]),
    ],
    "redo": [
        ("line", [(20, 11), (15, 6)]),
        ("line", [(20, 11), (15, 16)]),
        ("line", [(20, 11), (10, 11)]),
        ("arc", (4, 11, 10, 9, 90, 180)),
        ("line", [(4, 15), (4, 19), (14, 19)]),
    ],
    "copy": [("rect", (9, 3, 12, 12, 2.0)), ("line", [(15, 18), (3, 18), (3, 6)])],
    "paste": [
        ("rect", (5, 5, 14, 16, 2.0)),
        ("rect", (9, 2, 6, 5, 1.0)),
    ],
    "duplicate": [("rect", (4, 4, 12, 12, 2.0)), ("rect", (9, 9, 11, 11, 2.0))],
    "delete": [
        ("line", [(4, 6), (20, 6)]),
        ("line", [(9, 6), (9, 3), (15, 3), (15, 6)]),
        ("line", [(6, 6), (7, 21), (17, 21), (18, 6)]),
        ("line", [(10, 10), (10, 17)]),
        ("line", [(14, 10), (14, 17)]),
    ],
    "add": [("line", [(12, 5), (12, 19)]), ("line", [(5, 12), (19, 12)])],
    "remove": [("line", [(5, 12), (19, 12)])],
    "edit": [
        ("line", [(4, 20), (4, 16), (16, 4), (20, 8), (8, 20), (4, 20)]),
        ("line", [(14, 6), (18, 10)]),
    ],
    # --- canvas tools ----------------------------------------------------
    "select": [("fill", [(5, 3), (5, 19), (10, 14), (13, 21), (16, 20), (13, 13), (19, 13)])],
    "draw_box": [
        ("rect", (5, 5, 14, 14, 1.0)),
        ("dot", (5, 5, 2.0)),
        ("dot", (19, 5, 2.0)),
        ("dot", (5, 19, 2.0)),
        ("dot", (19, 19, 2.0)),
    ],
    "pan": [
        ("line", [(12, 3), (12, 21)]),
        ("line", [(3, 12), (21, 12)]),
        ("line", [(9, 6), (12, 3), (15, 6)]),
        ("line", [(9, 18), (12, 21), (15, 18)]),
        ("line", [(6, 9), (3, 12), (6, 15)]),
        ("line", [(18, 9), (21, 12), (18, 15)]),
    ],
    "zoom_in": [
        ("circle", (10.5, 10.5, 6.5)),
        ("line", [(15.5, 15.5), (21, 21)]),
        ("line", [(10.5, 7.5), (10.5, 13.5)]),
        ("line", [(7.5, 10.5), (13.5, 10.5)]),
    ],
    "zoom_out": [
        ("circle", (10.5, 10.5, 6.5)),
        ("line", [(15.5, 15.5), (21, 21)]),
        ("line", [(7.5, 10.5), (13.5, 10.5)]),
    ],
    "fit": [
        ("line", [(3, 8), (3, 3), (8, 3)]),
        ("line", [(16, 3), (21, 3), (21, 8)]),
        ("line", [(21, 16), (21, 21), (16, 21)]),
        ("line", [(8, 21), (3, 21), (3, 16)]),
    ],
    "zoom_100": [
        ("rect", (3, 5, 18, 14, 2.0)),
        ("line", [(8, 10), (10, 9), (10, 15)]),
        ("line", [(13, 9), (16, 9), (16, 15), (13, 15), (13, 9)]),
    ],
    "minimap": [("rect", (3, 3, 18, 18, 2.0)), ("rect", (6, 6, 8, 7, 1.0))],
    "crop": [
        ("line", [(6, 2), (6, 18), (22, 18)]),
        ("line", [(2, 6), (18, 6), (18, 22)]),
    ],
    # --- annotation / review --------------------------------------------
    "box": [("rect", (4, 6, 16, 12, 1.5))],
    "tag": [
        ("line", [(3, 3), (11, 3), (21, 13), (13, 21), (3, 11), (3, 3)]),
        ("dot", (7, 7, 1.4)),
    ],
    "check": [("line", [(4, 12), (10, 18), (20, 6)])],
    "close": [("line", [(5, 5), (19, 19)]), ("line", [(19, 5), (5, 19)])],
    "approve": [("circle", (12, 12, 9)), ("line", [(8, 12), (11, 15), (16, 9)])],
    "reject": [("circle", (12, 12, 9)), ("line", [(8.5, 8.5), (15.5, 15.5)]), ("line", [(15.5, 8.5), (8.5, 15.5)])],
    "review": [
        ("circle", (12, 12, 9)),
        ("line", [(12, 7), (12, 13)]),
        ("dot", (12, 16.5, 1.2)),
    ],
    "eye": [
        ("line", [(2, 12), (6, 7), (12, 5), (18, 7), (22, 12), (18, 17), (12, 19), (6, 17), (2, 12)]),
        ("circle", (12, 12, 3.2)),
    ],
    "eye_off": [
        ("line", [(2, 12), (6, 7), (12, 5), (18, 7), (22, 12), (18, 17), (12, 19), (6, 17), (2, 12)]),
        ("line", [(4, 20), (20, 4)]),
    ],
    # --- model / AI ------------------------------------------------------
    "ai": [
        ("line", [(12, 3), (14, 9), (20, 11), (14, 13), (12, 19), (10, 13), (4, 11), (10, 9), (12, 3)]),
        ("dot", (18.5, 4.5, 1.4)),
        ("dot", (5.5, 17.5, 1.2)),
    ],
    "brain": [
        ("circle", (12, 12, 8.5)),
        ("line", [(12, 3.5), (12, 20.5)]),
        ("line", [(6, 8), (12, 10), (18, 8)]),
        ("line", [(6, 16), (12, 14), (18, 16)]),
    ],
    "server": [
        ("rect", (3, 4, 18, 6, 1.5)),
        ("rect", (3, 14, 18, 6, 1.5)),
        ("dot", (7, 7, 1.2)),
        ("dot", (7, 17, 1.2)),
    ],
    "plug": [
        ("line", [(9, 2), (9, 8)]),
        ("line", [(15, 2), (15, 8)]),
        ("line", [(6, 8), (18, 8), (18, 13), (12, 18), (6, 13), (6, 8)]),
        ("line", [(12, 18), (12, 22)]),
    ],
    "refresh": [
        ("arc", (4, 4, 16, 16, 60, 250)),
        ("line", [(20, 4), (20, 10), (14, 10)]),
    ],
    "cancel": [("circle", (12, 12, 9)), ("line", [(6, 18), (18, 6)])],
    "play": [("fill", [(7, 4), (20, 12), (7, 20)])],
    "diff": [
        ("line", [(4, 4), (10, 4), (10, 20), (4, 20), (4, 4)]),
        ("line", [(14, 4), (20, 4), (20, 20), (14, 20), (14, 4)]),
        ("line", [(6, 9), (8, 9)]),
        ("line", [(16, 9), (18, 9)]),
        ("line", [(16, 13), (18, 13)]),
    ],
    "history": [
        ("arc", (3, 3, 18, 18, 40, 280)),
        ("line", [(3, 4), (3, 10), (9, 10)]),
        ("line", [(12, 8), (12, 12), (15, 14)]),
    ],
    # --- dataset / tools -------------------------------------------------
    "search": [("circle", (10.5, 10.5, 6.5)), ("line", [(15.5, 15.5), (21, 21)])],
    "filter": [("line", [(3, 5), (21, 5), (14, 13), (14, 20), (10, 18), (10, 13), (3, 5)])],
    "validate": [
        ("line", [(6, 3), (18, 3), (18, 21), (6, 21), (6, 3)]),
        ("line", [(9, 11), (11, 13), (15, 8)]),
        ("line", [(9, 17), (15, 17)]),
    ],
    "stats": [
        ("line", [(4, 20), (20, 20)]),
        ("rect", (5, 12, 3.5, 8, 0.6)),
        ("rect", (10.5, 7, 3.5, 13, 0.6)),
        ("rect", (16, 14, 3.5, 6, 0.6)),
    ],
    "schema": [
        ("rect", (3, 3, 8, 6, 1.2)),
        ("rect", (13, 15, 8, 6, 1.2)),
        ("rect", (3, 15, 8, 6, 1.2)),
        ("line", [(7, 9), (7, 12), (17, 12), (17, 15)]),
        ("line", [(7, 12), (7, 15)]),
    ],
    "list": [
        ("line", [(8, 6), (21, 6)]),
        ("line", [(8, 12), (21, 12)]),
        ("line", [(8, 18), (21, 18)]),
        ("dot", (4, 6, 1.3)),
        ("dot", (4, 12, 1.3)),
        ("dot", (4, 18, 1.3)),
    ],
    "grid": [
        ("rect", (3, 3, 8, 8, 1.2)),
        ("rect", (13, 3, 8, 8, 1.2)),
        ("rect", (3, 13, 8, 8, 1.2)),
        ("rect", (13, 13, 8, 8, 1.2)),
    ],
    "settings": [
        ("circle", (12, 12, 3.2)),
        ("line", [(12, 2), (12, 5)]),
        ("line", [(12, 19), (12, 22)]),
        ("line", [(2, 12), (5, 12)]),
        ("line", [(19, 12), (22, 12)]),
        ("line", [(5, 5), (7.2, 7.2)]),
        ("line", [(16.8, 16.8), (19, 19)]),
        ("line", [(19, 5), (16.8, 7.2)]),
        ("line", [(7.2, 16.8), (5, 19)]),
    ],
    "keyboard": [
        ("rect", (2, 6, 20, 12, 2.0)),
        ("line", [(6, 10), (6, 10.1)]),
        ("line", [(10, 10), (10, 10.1)]),
        ("line", [(14, 10), (14, 10.1)]),
        ("line", [(18, 10), (18, 10.1)]),
        ("line", [(8, 14), (16, 14)]),
    ],
    "theme": [
        ("circle", (12, 12, 8)),
        ("fill", [(12, 4), (12, 20), (12, 20)]),
        ("arc", (4, 4, 16, 16, 90, 180)),
    ],
    "info": [("circle", (12, 12, 9)), ("dot", (12, 7.5, 1.2)), ("line", [(12, 11), (12, 17)])],
    "warning": [
        ("line", [(12, 3), (22, 20), (2, 20), (12, 3)]),
        ("line", [(12, 9), (12, 14)]),
        ("dot", (12, 17, 1.1)),
    ],
    "error": [
        ("circle", (12, 12, 9)),
        ("line", [(12, 7), (12, 13)]),
        ("dot", (12, 16.5, 1.2)),
    ],
    "success": [("circle", (12, 12, 9)), ("line", [(7.5, 12), (10.5, 15), (16.5, 8.5)])],
    "help": [
        ("circle", (12, 12, 9)),
        ("arc", (9, 6.5, 6, 6, 200, -250)),
        ("line", [(12, 12.5), (12, 14.5)]),
        ("dot", (12, 17, 1.1)),
    ],
    "link": [
        ("line", [(10, 14), (14, 10)]),
        ("arc", (2.5, 9.5, 11, 11, 45, 180)),
        ("arc", (10.5, 3.5, 11, 11, 225, 180)),
    ],
    "code": [
        ("line", [(8, 6), (3, 12), (8, 18)]),
        ("line", [(16, 6), (21, 12), (16, 18)]),
        ("line", [(13.5, 4), (10.5, 20)]),
    ],
    "form": [
        ("rect", (3, 3, 18, 18, 2.0)),
        ("line", [(7, 8), (17, 8)]),
        ("line", [(7, 12), (17, 12)]),
        ("line", [(7, 16), (13, 16)]),
    ],
    "sliders": [
        ("line", [(4, 8), (20, 8)]),
        ("line", [(4, 16), (20, 16)]),
        ("dot", (9, 8, 2.4)),
        ("dot", (15, 16, 2.4)),
    ],
    "human": [
        ("circle", (12, 8, 4)),
        ("arc", (4, 13, 16, 16, 0, 180)),
    ],
    "sort": [
        ("line", [(6, 4), (6, 20)]),
        ("line", [(3, 17), (6, 20), (9, 17)]),
        ("line", [(13, 6), (21, 6)]),
        ("line", [(13, 12), (19, 12)]),
        ("line", [(13, 18), (17, 18)]),
    ],
}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def set_default_icon_color(color: str) -> None:
    """Set the colour used when :func:`icon` is called without one."""
    global _DEFAULT_COLOR
    if color != _DEFAULT_COLOR:
        _DEFAULT_COLOR = color
        clear_icon_cache()


def clear_icon_cache() -> None:
    """Drop rendered pixmaps, e.g. after a theme change."""
    _CACHE.clear()


def icon_names() -> list[str]:
    return sorted(_ICONS)


def icon(
    name: str,
    *,
    color: str | None = None,
    size: int = 20,
    stroke: float = 1.7,
) -> QIcon:
    """Return a themed icon.

    Unknown names render an empty icon rather than raising, so a typo degrades
    to a blank button instead of crashing the window.
    """
    resolved_color = color or _DEFAULT_COLOR
    key = (name, resolved_color, size, stroke)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    result = QIcon()
    for scale in (1, 2):
        result.addPixmap(_render(name, resolved_color, size * scale, stroke * scale))
    _CACHE[key] = result
    return result


def _render(name: str, color: str, size: int, stroke: float) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    shapes = _ICONS.get(name)
    if not shapes:
        return pixmap

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        scale = size / _GRID
        painter.scale(scale, scale)

        qcolor = QColor(color)
        pen = QPen(qcolor)
        # Stroke width is expressed in grid units, so it scales with the icon
        # and stays visually consistent from 16px toolbar buttons to 48px
        # empty-state glyphs.
        pen.setWidthF(stroke)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        for kind, data in shapes:
            _draw_shape(painter, kind, data, qcolor, pen)
    finally:
        painter.end()
    return pixmap


def _draw_shape(painter: QPainter, kind: str, data: object, color: QColor, pen: QPen) -> None:
    if kind in ("line", "poly", "fill"):
        points = data  # type: ignore[assignment]
        if not points or len(points) < 2:  # type: ignore[arg-type]
            return
        path = QPainterPath()
        path.moveTo(points[0][0], points[0][1])  # type: ignore[index]
        for x, y in points[1:]:  # type: ignore[misc]
            path.lineTo(x, y)
        if kind in ("poly", "fill"):
            path.closeSubpath()
        if kind == "fill":
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(path)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        else:
            painter.drawPath(path)
    elif kind == "rect":
        x, y, w, h, radius = data  # type: ignore[misc]
        painter.drawRoundedRect(QRectF(x, y, w, h), radius, radius)
    elif kind == "circle":
        cx, cy, r = data  # type: ignore[misc]
        painter.drawEllipse(QRectF(cx - r, cy - r, r * 2, r * 2))
    elif kind == "dot":
        cx, cy, r = data  # type: ignore[misc]
        painter.setBrush(color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(cx - r, cy - r, r * 2, r * 2))
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "arc":
        x, y, w, h, start, span = data  # type: ignore[misc]
        painter.drawArc(QRectF(x, y, w, h), int(start * 16), int(span * 16))


def icon_pixmap(name: str, *, color: str | None = None, size: int = 20, stroke: float = 1.7) -> QPixmap:
    """Direct pixmap access for painting into custom widgets."""
    return _render(name, color or _DEFAULT_COLOR, size, stroke)


def available_size(size: int) -> QSize:
    return QSize(size, size)
