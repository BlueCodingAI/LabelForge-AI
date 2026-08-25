"""Centralised design system.

Every colour, radius, spacing step and font size in the application comes from
:class:`DesignTokens`. Widgets must not embed literal colours in local
stylesheets — they set an ``objectName`` or a dynamic property and let the
global sheet built here style them. That is the only way a dark/light switch
can stay consistent across a hundred widgets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Final

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette

from app.constants import BBOX_PALETTE, ThemeMode

__all__ = [
    "DesignTokens",
    "ThemeManager",
    "DARK_TOKENS",
    "LIGHT_TOKENS",
    "label_color",
    "severity_color",
]


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DesignTokens:
    """A complete visual palette plus the metrics that go with it."""

    mode: ThemeMode

    # Surfaces, from furthest back to nearest front
    bg_base: str
    bg_surface: str
    bg_elevated: str
    bg_overlay: str
    bg_input: str
    bg_hover: str
    bg_active: str
    bg_selected: str

    # Lines
    border: str
    border_strong: str
    border_focus: str
    separator: str

    # Text
    text_primary: str
    text_secondary: str
    text_muted: str
    text_disabled: str
    text_inverse: str

    # Accents
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_muted: str
    accent_text: str

    # Semantic
    success: str
    warning: str
    danger: str
    info: str
    ai: str
    human: str

    # Semantic surfaces (badge backgrounds)
    success_bg: str
    warning_bg: str
    danger_bg: str
    info_bg: str
    ai_bg: str

    # Canvas
    canvas_bg: str
    canvas_grid: str

    # Metrics
    radius_sm: int = 4
    radius_md: int = 8
    radius_lg: int = 12
    radius_pill: int = 999

    space_xs: int = 4
    space_sm: int = 8
    space_md: int = 12
    space_lg: int = 16
    space_xl: int = 24

    font_size_xs: int = 10
    font_size_sm: int = 11
    font_size_md: int = 12
    font_size_lg: int = 14
    font_size_xl: int = 18

    control_height: int = 28
    control_height_sm: int = 22
    toolbar_height: int = 40
    row_height: int = 26

    def with_scale(self, scale: float) -> "DesignTokens":
        """Return a copy with all metrics multiplied (accessibility zoom)."""
        if abs(scale - 1.0) < 0.01:
            return self

        def s(value: int) -> int:
            return max(1, int(round(value * scale)))

        return replace(
            self,
            space_xs=s(self.space_xs),
            space_sm=s(self.space_sm),
            space_md=s(self.space_md),
            space_lg=s(self.space_lg),
            space_xl=s(self.space_xl),
            font_size_xs=s(self.font_size_xs),
            font_size_sm=s(self.font_size_sm),
            font_size_md=s(self.font_size_md),
            font_size_lg=s(self.font_size_lg),
            font_size_xl=s(self.font_size_xl),
            control_height=s(self.control_height),
            control_height_sm=s(self.control_height_sm),
            toolbar_height=s(self.toolbar_height),
            row_height=s(self.row_height),
        )


DARK_TOKENS: Final[DesignTokens] = DesignTokens(
    mode=ThemeMode.DARK,
    bg_base="#14161a",
    bg_surface="#1a1d23",
    bg_elevated="#22262e",
    bg_overlay="#282d36",
    bg_input="#101216",
    bg_hover="#2a2f39",
    bg_active="#323844",
    bg_selected="#1e3a5f",
    border="#2c313a",
    border_strong="#3a4150",
    border_focus="#4f8cc9",
    separator="#24282f",
    text_primary="#e6e9ef",
    text_secondary="#a8b0bd",
    text_muted="#78818f",
    text_disabled="#565e6b",
    text_inverse="#14161a",
    accent="#4f8cc9",
    accent_hover="#5d9bd8",
    accent_pressed="#3f7ab5",
    accent_muted="#2a4360",
    accent_text="#ffffff",
    success="#5cb87a",
    warning="#e0a355",
    danger="#e06c6c",
    info="#5aa9d6",
    ai="#a58ce0",
    human="#5cb87a",
    success_bg="#1e3326",
    warning_bg="#3a2f1c",
    danger_bg="#3a2124",
    info_bg="#1c303c",
    ai_bg="#2c2540",
    canvas_bg="#0d0f12",
    canvas_grid="#1c1f25",
)

LIGHT_TOKENS: Final[DesignTokens] = DesignTokens(
    mode=ThemeMode.LIGHT,
    bg_base="#f4f5f7",
    bg_surface="#ffffff",
    bg_elevated="#ffffff",
    bg_overlay="#ffffff",
    bg_input="#ffffff",
    bg_hover="#eceef1",
    bg_active="#e1e4e9",
    bg_selected="#d8e6f5",
    border="#dcdfe4",
    border_strong="#c3c8d0",
    border_focus="#2f6fb0",
    separator="#e7e9ec",
    text_primary="#1c1f25",
    text_secondary="#4d5560",
    text_muted="#767e8a",
    text_disabled="#a8aeb8",
    text_inverse="#ffffff",
    accent="#2f6fb0",
    accent_hover="#3b7ec1",
    accent_pressed="#265b93",
    accent_muted="#cfe0f2",
    accent_text="#ffffff",
    success="#2f8f52",
    warning="#b47512",
    danger="#c34141",
    info="#2b7fae",
    ai="#7a58c9",
    human="#2f8f52",
    success_bg="#e4f3e9",
    warning_bg="#faf0dd",
    danger_bg="#fbe7e7",
    info_bg="#e2f0f8",
    ai_bg="#efe9fb",
    canvas_bg="#e8eaed",
    canvas_grid="#dadde2",
)


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------


def label_color(label: str) -> str:
    """Deterministic bounding-box colour for a label value.

    The same label always gets the same colour, across sessions and machines.
    """
    if not label:
        return BBOX_PALETTE[0]
    digest = hashlib.md5(label.encode("utf-8", "replace")).digest()
    return BBOX_PALETTE[digest[0] % len(BBOX_PALETTE)]


def severity_color(severity: str, tokens: DesignTokens) -> str:
    return {
        "error": tokens.danger,
        "warning": tokens.warning,
        "info": tokens.info,
        "success": tokens.success,
    }.get(str(severity).lower(), tokens.text_secondary)


def mix(color_a: str, color_b: str, ratio: float) -> str:
    """Blend two hex colours; ``ratio`` 0 gives ``color_a``, 1 gives ``color_b``."""
    a, b = QColor(color_a), QColor(color_b)
    ratio = max(0.0, min(1.0, ratio))
    return QColor(
        int(a.red() + (b.red() - a.red()) * ratio),
        int(a.green() + (b.green() - a.green()) * ratio),
        int(a.blue() + (b.blue() - a.blue()) * ratio),
    ).name()


def with_alpha(color: str, alpha: int) -> QColor:
    result = QColor(color)
    result.setAlpha(max(0, min(255, alpha)))
    return result


# ---------------------------------------------------------------------------
# Theme manager
# ---------------------------------------------------------------------------


class ThemeManager(QObject):
    """Builds and applies the global stylesheet.

    Held as a singleton on the application object; widgets read
    :attr:`tokens` for painting values they cannot express in QSS (canvas
    overlays, custom-painted badges).
    """

    themeChanged = pyqtSignal(object)  # DesignTokens

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, scale: float = 1.0) -> None:
        super().__init__()
        self._mode = mode
        self._scale = scale
        self._tokens = self._resolve_tokens()
        self._ui_font_family = "Segoe UI"
        self._mono_font_family = "Consolas"

    # -- state --------------------------------------------------------------

    @property
    def tokens(self) -> DesignTokens:
        return self._tokens

    @property
    def mode(self) -> ThemeMode:
        return self._mode

    @property
    def ui_font_family(self) -> str:
        return self._ui_font_family

    @property
    def mono_font_family(self) -> str:
        return self._mono_font_family

    def _resolve_tokens(self) -> DesignTokens:
        base = DARK_TOKENS if self._mode is ThemeMode.DARK else LIGHT_TOKENS
        return base.with_scale(self._scale)

    def set_mode(self, mode: ThemeMode) -> None:
        if mode is self._mode:
            return
        self._mode = mode
        self._tokens = self._resolve_tokens()
        self.themeChanged.emit(self._tokens)

    def set_scale(self, scale: float) -> None:
        scale = max(0.75, min(2.0, scale))
        if abs(scale - self._scale) < 0.01:
            return
        self._scale = scale
        self._tokens = self._resolve_tokens()
        self.themeChanged.emit(self._tokens)

    def toggle_mode(self) -> None:
        self.set_mode(
            ThemeMode.LIGHT if self._mode is ThemeMode.DARK else ThemeMode.DARK
        )

    # -- fonts --------------------------------------------------------------

    def resolve_fonts(self) -> None:
        """Pick the best available UI and monospace families."""
        available = set(QFontDatabase.families())
        for candidate in ("Segoe UI Variable Text", "Segoe UI", "Inter", "Noto Sans", "Arial"):
            if candidate in available:
                self._ui_font_family = candidate
                break
        for candidate in ("Cascadia Mono", "Consolas", "JetBrains Mono", "Menlo", "Courier New"):
            if candidate in available:
                self._mono_font_family = candidate
                break

    def ui_font(self, size: int | None = None, *, bold: bool = False) -> QFont:
        font = QFont(self._ui_font_family, size or self._tokens.font_size_md)
        font.setBold(bold)
        return font

    def mono_font(self, size: int | None = None) -> QFont:
        return QFont(self._mono_font_family, size or self._tokens.font_size_sm)

    # -- application --------------------------------------------------------

    def apply(self, app: QObject) -> None:
        """Apply palette, base font and global stylesheet to a QApplication."""
        self.resolve_fonts()
        tokens = self._tokens
        try:
            app.setStyle("Fusion")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - style may be unavailable
            pass
        try:
            app.setPalette(self.build_palette())  # type: ignore[attr-defined]
            app.setFont(self.ui_font())  # type: ignore[attr-defined]
            app.setStyleSheet(self.build_stylesheet())  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

    def build_palette(self) -> QPalette:
        """A QPalette matching the tokens, for widgets QSS cannot reach."""
        t = self._tokens
        palette = QPalette()
        roles = {
            QPalette.ColorRole.Window: t.bg_base,
            QPalette.ColorRole.WindowText: t.text_primary,
            QPalette.ColorRole.Base: t.bg_input,
            QPalette.ColorRole.AlternateBase: t.bg_surface,
            QPalette.ColorRole.ToolTipBase: t.bg_overlay,
            QPalette.ColorRole.ToolTipText: t.text_primary,
            QPalette.ColorRole.Text: t.text_primary,
            QPalette.ColorRole.Button: t.bg_elevated,
            QPalette.ColorRole.ButtonText: t.text_primary,
            QPalette.ColorRole.BrightText: t.danger,
            QPalette.ColorRole.Link: t.accent,
            QPalette.ColorRole.Highlight: t.accent,
            QPalette.ColorRole.HighlightedText: t.accent_text,
            QPalette.ColorRole.PlaceholderText: t.text_muted,
        }
        for role, color in roles.items():
            palette.setColor(role, QColor(color))
        for role in (
            QPalette.ColorRole.WindowText,
            QPalette.ColorRole.Text,
            QPalette.ColorRole.ButtonText,
        ):
            palette.setColor(
                QPalette.ColorGroup.Disabled, role, QColor(t.text_disabled)
            )
        return palette

    # -- stylesheet ---------------------------------------------------------

    def build_stylesheet(self) -> str:
        """Compose the global QSS from tokens.

        Kept as one function so that every rule in the application is visible
        in a single place and cannot drift.
        """
        t = self._tokens
        ui = self._ui_font_family
        mono = self._mono_font_family
        return "\n".join(
            [
                self._qss_base(t, ui),
                self._qss_buttons(t),
                self._qss_inputs(t),
                self._qss_lists(t),
                self._qss_containers(t),
                self._qss_scrollbars(t),
                self._qss_menus(t),
                self._qss_custom(t, mono),
            ]
        )

    @staticmethod
    def _qss_base(t: DesignTokens, ui: str) -> str:
        return f"""
/* ---------- base ---------- */
QWidget {{
    background-color: {t.bg_base};
    color: {t.text_primary};
    font-family: "{ui}";
    font-size: {t.font_size_md}px;
}}
QWidget:disabled {{ color: {t.text_disabled}; }}
QMainWindow, QDialog {{ background-color: {t.bg_base}; }}
QToolTip {{
    background-color: {t.bg_overlay};
    color: {t.text_primary};
    border: 1px solid {t.border_strong};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px {t.space_sm}px;
}}
QLabel {{ background: transparent; }}
QLabel[role="heading"] {{
    font-size: {t.font_size_xl}px;
    font-weight: 600;
    color: {t.text_primary};
}}
QLabel[role="subheading"] {{
    font-size: {t.font_size_lg}px;
    font-weight: 600;
    color: {t.text_primary};
}}
QLabel[role="caption"] {{
    font-size: {t.font_size_sm}px;
    color: {t.text_secondary};
}}
QLabel[role="muted"] {{
    font-size: {t.font_size_sm}px;
    color: {t.text_muted};
}}
QLabel[role="sectionTitle"] {{
    font-size: {t.font_size_xs}px;
    font-weight: 700;
    color: {t.text_muted};
    letter-spacing: 1px;
    padding: {t.space_sm}px {t.space_sm}px {t.space_xs}px {t.space_sm}px;
}}
QLabel[role="error"] {{ color: {t.danger}; }}
QLabel[role="warning"] {{ color: {t.warning}; }}
QLabel[role="success"] {{ color: {t.success}; }}
"""

    @staticmethod
    def _qss_buttons(t: DesignTokens) -> str:
        return f"""
/* ---------- buttons ---------- */
QPushButton {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border};
    border-radius: {t.radius_md}px;
    padding: {t.space_xs}px {t.space_md}px;
    min-height: {t.control_height}px;
    font-weight: 500;
}}
QPushButton:hover {{ background-color: {t.bg_hover}; border-color: {t.border_strong}; }}
QPushButton:pressed {{ background-color: {t.bg_active}; }}
QPushButton:disabled {{
    background-color: {t.bg_surface};
    color: {t.text_disabled};
    border-color: {t.separator};
}}
QPushButton:focus {{ border-color: {t.border_focus}; outline: none; }}
QPushButton[variant="primary"] {{
    background-color: {t.accent};
    color: {t.accent_text};
    border-color: {t.accent};
}}
QPushButton[variant="primary"]:hover {{ background-color: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton[variant="primary"]:pressed {{ background-color: {t.accent_pressed}; }}
QPushButton[variant="primary"]:disabled {{
    background-color: {t.accent_muted}; color: {t.text_disabled}; border-color: {t.accent_muted};
}}
QPushButton[variant="danger"] {{
    background-color: transparent; color: {t.danger}; border-color: {t.danger};
}}
QPushButton[variant="danger"]:hover {{ background-color: {t.danger_bg}; }}
QPushButton[variant="ghost"] {{
    background-color: transparent; border-color: transparent; color: {t.text_secondary};
}}
QPushButton[variant="ghost"]:hover {{ background-color: {t.bg_hover}; color: {t.text_primary}; }}
QPushButton[variant="ghost"]:checked {{ background-color: {t.accent_muted}; color: {t.text_primary}; }}
QPushButton:checked {{ background-color: {t.accent_muted}; border-color: {t.accent}; }}

QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {t.radius_md}px;
    padding: {t.space_xs}px {t.space_sm}px;
    color: {t.text_secondary};
    min-height: {t.control_height_sm}px;
}}
QToolButton:hover {{ background-color: {t.bg_hover}; color: {t.text_primary}; }}
QToolButton:pressed {{ background-color: {t.bg_active}; }}
QToolButton:checked {{ background-color: {t.accent_muted}; color: {t.text_primary}; border-color: {t.accent}; }}
QToolButton:disabled {{ color: {t.text_disabled}; }}
QToolButton::menu-indicator {{ image: none; width: 0px; }}
"""

    @staticmethod
    def _qss_inputs(t: DesignTokens) -> str:
        return f"""
/* ---------- inputs ---------- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    border: 1px solid {t.border};
    border-radius: {t.radius_md}px;
    padding: {t.space_xs}px {t.space_sm}px;
    selection-background-color: {t.accent};
    selection-color: {t.accent_text};
    min-height: {t.control_height_sm}px;
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: {t.border_strong};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {t.border_focus};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled,
QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: {t.bg_surface}; color: {t.text_disabled};
}}
QLineEdit[state="invalid"], QPlainTextEdit[state="invalid"] {{ border-color: {t.danger}; }}
QLineEdit[state="modified"] {{ border-color: {t.warning}; }}

QComboBox::drop-down {{
    border: none; width: 20px; subcontrol-origin: padding; subcontrol-position: center right;
}}
QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {t.text_secondary};
    width: 0; height: 0; margin-right: {t.space_sm}px;
}}
QComboBox QAbstractItemView {{
    background-color: {t.bg_overlay};
    border: 1px solid {t.border_strong};
    border-radius: {t.radius_md}px;
    selection-background-color: {t.accent_muted};
    selection-color: {t.text_primary};
    padding: {t.space_xs}px;
    outline: none;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background-color: transparent; border: none; width: 16px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: none;
    border-left: 3px solid transparent; border-right: 3px solid transparent;
    border-bottom: 4px solid {t.text_secondary}; width: 0; height: 0;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: none;
    border-left: 3px solid transparent; border-right: 3px solid transparent;
    border-top: 4px solid {t.text_secondary}; width: 0; height: 0;
}}

QCheckBox, QRadioButton {{ spacing: {t.space_sm}px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px; height: 15px;
    border: 1px solid {t.border_strong};
    background-color: {t.bg_input};
}}
QCheckBox::indicator {{ border-radius: {t.radius_sm}px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked {{
    background-color: {t.accent}; border-color: {t.accent};
    image: none;
}}
QRadioButton::indicator:checked {{
    background-color: {t.accent}; border-color: {t.accent};
}}
QCheckBox::indicator:indeterminate {{ background-color: {t.accent_muted}; border-color: {t.accent}; }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    background-color: {t.bg_surface}; border-color: {t.separator};
}}

QSlider::groove:horizontal {{
    height: 4px; background: {t.bg_active}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {t.accent}; width: 14px; height: 14px;
    margin: -6px 0; border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{ background: {t.accent_hover}; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}

QProgressBar {{
    background-color: {t.bg_input};
    border: none; border-radius: {t.radius_sm}px;
    height: 6px; text-align: center; color: {t.text_secondary};
}}
QProgressBar::chunk {{ background-color: {t.accent}; border-radius: {t.radius_sm}px; }}
"""

    @staticmethod
    def _qss_lists(t: DesignTokens) -> str:
        return f"""
/* ---------- lists, tables, trees ---------- */
QListView, QTreeView, QTableView, QListWidget, QTreeWidget, QTableWidget {{
    background-color: {t.bg_surface};
    alternate-background-color: {t.bg_base};
    border: 1px solid {t.border};
    border-radius: {t.radius_md}px;
    outline: none;
    selection-background-color: {t.bg_selected};
    selection-color: {t.text_primary};
}}
QListView::item, QTreeView::item, QTableView::item {{
    padding: {t.space_xs}px {t.space_sm}px;
    border: none;
    min-height: {t.row_height}px;
}}
QListView::item:hover, QTreeView::item:hover, QTableView::item:hover {{
    background-color: {t.bg_hover};
}}
QListView::item:selected, QTreeView::item:selected, QTableView::item:selected {{
    background-color: {t.bg_selected};
    color: {t.text_primary};
}}
QTreeView::branch {{ background: transparent; }}
QHeaderView::section {{
    background-color: {t.bg_elevated};
    color: {t.text_secondary};
    border: none;
    border-bottom: 1px solid {t.border};
    border-right: 1px solid {t.separator};
    padding: {t.space_xs}px {t.space_sm}px;
    font-size: {t.font_size_sm}px;
    font-weight: 600;
}}
QHeaderView::section:hover {{ background-color: {t.bg_hover}; }}
QTableView {{ gridline-color: {t.separator}; }}
QTableCornerButton::section {{ background-color: {t.bg_elevated}; border: none; }}
"""

    @staticmethod
    def _qss_containers(t: DesignTokens) -> str:
        return f"""
/* ---------- containers ---------- */
QSplitter::handle {{ background-color: {t.separator}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QSplitter::handle:hover {{ background-color: {t.accent}; }}

QTabWidget::pane {{
    border: 1px solid {t.border};
    border-radius: {t.radius_md}px;
    background-color: {t.bg_surface};
    top: -1px;
}}
QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
QTabBar::tab {{
    background-color: transparent;
    color: {t.text_secondary};
    border: 1px solid transparent;
    border-top-left-radius: {t.radius_md}px;
    border-top-right-radius: {t.radius_md}px;
    padding: {t.space_sm}px {t.space_lg}px;
    margin-right: 2px;
    font-weight: 500;
}}
QTabBar::tab:hover {{ background-color: {t.bg_hover}; color: {t.text_primary}; }}
QTabBar::tab:selected {{
    background-color: {t.bg_surface};
    color: {t.text_primary};
    border-color: {t.border};
    border-bottom-color: {t.bg_surface};
}}

QGroupBox {{
    background-color: {t.bg_surface};
    border: 1px solid {t.border};
    border-radius: {t.radius_lg}px;
    margin-top: {t.space_md}px;
    padding-top: {t.space_md}px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: {t.space_md}px;
    padding: 0 {t.space_xs}px;
    color: {t.text_secondary};
    font-size: {t.font_size_sm}px;
}}

QToolBar {{
    background-color: {t.bg_surface};
    border: none;
    border-bottom: 1px solid {t.border};
    spacing: {t.space_xs}px;
    padding: {t.space_xs}px {t.space_sm}px;
}}
QToolBar::separator {{
    background-color: {t.separator};
    width: 1px; margin: {t.space_xs}px {t.space_sm}px;
}}

QStatusBar {{
    background-color: {t.bg_surface};
    border-top: 1px solid {t.border};
    color: {t.text_secondary};
    font-size: {t.font_size_sm}px;
}}
QStatusBar::item {{ border: none; }}

QDockWidget {{ color: {t.text_secondary}; titlebar-close-icon: none; }}
QDockWidget::title {{
    background-color: {t.bg_elevated};
    padding: {t.space_sm}px;
    border-bottom: 1px solid {t.border};
}}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
"""

    @staticmethod
    def _qss_scrollbars(t: DesignTokens) -> str:
        return f"""
/* ---------- scrollbars ---------- */
QScrollBar:vertical {{
    background: transparent; width: 10px; margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {t.border_strong}; border-radius: 5px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: {t.text_muted}; }}
QScrollBar:horizontal {{
    background: transparent; height: 10px; margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {t.border_strong}; border-radius: 5px; min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{ background: {t.text_muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""

    @staticmethod
    def _qss_menus(t: DesignTokens) -> str:
        return f"""
/* ---------- menus ---------- */
QMenuBar {{
    background-color: {t.bg_surface};
    border-bottom: 1px solid {t.border};
    padding: 2px {t.space_xs}px;
}}
QMenuBar::item {{
    background: transparent;
    padding: {t.space_xs}px {t.space_md}px;
    border-radius: {t.radius_sm}px;
    color: {t.text_secondary};
}}
QMenuBar::item:selected {{ background-color: {t.bg_hover}; color: {t.text_primary}; }}
QMenuBar::item:pressed {{ background-color: {t.bg_active}; }}

QMenu {{
    background-color: {t.bg_overlay};
    border: 1px solid {t.border_strong};
    border-radius: {t.radius_md}px;
    padding: {t.space_xs}px;
}}
QMenu::item {{
    padding: {t.space_xs}px {t.space_xl}px {t.space_xs}px {t.space_md}px;
    border-radius: {t.radius_sm}px;
    color: {t.text_primary};
}}
QMenu::item:selected {{ background-color: {t.accent_muted}; }}
QMenu::item:disabled {{ color: {t.text_disabled}; }}
QMenu::separator {{ height: 1px; background: {t.separator}; margin: {t.space_xs}px {t.space_sm}px; }}
QMenu::icon {{ padding-left: {t.space_sm}px; }}
"""

    @staticmethod
    def _qss_custom(t: DesignTokens, mono: str) -> str:
        return f"""
/* ---------- application-specific ---------- */
QFrame[card="true"] {{
    background-color: {t.bg_surface};
    border: 1px solid {t.border};
    border-radius: {t.radius_lg}px;
}}
QFrame[card="elevated"] {{
    background-color: {t.bg_elevated};
    border: 1px solid {t.border};
    border-radius: {t.radius_lg}px;
}}
QFrame[role="separator"] {{ background-color: {t.separator}; border: none; max-height: 1px; }}
QFrame[role="vseparator"] {{ background-color: {t.separator}; border: none; max-width: 1px; }}

#PanelHeader {{
    background-color: {t.bg_surface};
    border-bottom: 1px solid {t.border};
}}
#PanelHeaderTitle {{
    font-size: {t.font_size_xs}px;
    font-weight: 700;
    color: {t.text_muted};
    letter-spacing: 1px;
}}
#SidePanel, #InspectorPanel {{
    background-color: {t.bg_surface};
    border: none;
}}

#SearchField {{
    background-color: {t.bg_input};
    border: 1px solid {t.border};
    border-radius: {t.radius_pill}px;
    padding: {t.space_xs}px {t.space_md}px;
}}
#SearchField:focus {{ border-color: {t.border_focus}; }}

QLabel[badge="true"] {{
    border-radius: {t.radius_sm}px;
    padding: 1px {t.space_sm}px;
    font-size: {t.font_size_xs}px;
    font-weight: 600;
}}
QLabel[badge="true"][tone="success"] {{ background-color: {t.success_bg}; color: {t.success}; }}
QLabel[badge="true"][tone="warning"] {{ background-color: {t.warning_bg}; color: {t.warning}; }}
QLabel[badge="true"][tone="danger"] {{ background-color: {t.danger_bg}; color: {t.danger}; }}
QLabel[badge="true"][tone="info"] {{ background-color: {t.info_bg}; color: {t.info}; }}
QLabel[badge="true"][tone="ai"] {{ background-color: {t.ai_bg}; color: {t.ai}; }}
QLabel[badge="true"][tone="neutral"] {{ background-color: {t.bg_active}; color: {t.text_secondary}; }}

#ProvenanceBanner[tone="ai"] {{
    background-color: {t.ai_bg}; color: {t.ai};
    border: 1px solid {t.ai}; border-radius: {t.radius_md}px;
    padding: {t.space_xs}px {t.space_sm}px; font-weight: 600;
}}
#ProvenanceBanner[tone="human"] {{
    background-color: {t.success_bg}; color: {t.success};
    border: 1px solid {t.success}; border-radius: {t.radius_md}px;
    padding: {t.space_xs}px {t.space_sm}px; font-weight: 600;
}}

#Toast {{
    background-color: {t.bg_overlay};
    border: 1px solid {t.border_strong};
    border-radius: {t.radius_lg}px;
}}
#Toast[tone="success"] {{ border-left: 3px solid {t.success}; }}
#Toast[tone="warning"] {{ border-left: 3px solid {t.warning}; }}
#Toast[tone="error"] {{ border-left: 3px solid {t.danger}; }}
#Toast[tone="info"] {{ border-left: 3px solid {t.info}; }}
#ToastText {{ color: {t.text_primary}; font-size: {t.font_size_md}px; }}

#JsonEditor, #CodeView {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    font-family: "{mono}";
    font-size: {t.font_size_sm}px;
    border: 1px solid {t.border};
    border-radius: {t.radius_md}px;
    selection-background-color: {t.accent};
}}
#JsonEditor[state="invalid"] {{ border-color: {t.danger}; }}
#JsonEditor[state="valid"] {{ border-color: {t.success}; }}

#StatusChip {{
    color: {t.text_secondary};
    padding: 0 {t.space_sm}px;
    font-size: {t.font_size_sm}px;
}}
#StatusChip[tone="danger"] {{ color: {t.danger}; }}
#StatusChip[tone="warning"] {{ color: {t.warning}; }}
#StatusChip[tone="success"] {{ color: {t.success}; }}

#ModelIndicator[state="connected"] {{ color: {t.success}; }}
#ModelIndicator[state="disconnected"] {{ color: {t.text_muted}; }}
#ModelIndicator[state="error"] {{ color: {t.danger}; }}
#ModelIndicator[state="busy"] {{ color: {t.warning}; }}

#StatCard {{
    background-color: {t.bg_elevated};
    border: 1px solid {t.border};
    border-radius: {t.radius_lg}px;
}}
#StatCardValue {{ font-size: {t.font_size_xl}px; font-weight: 700; color: {t.text_primary}; }}
#StatCardLabel {{ font-size: {t.font_size_xs}px; color: {t.text_muted}; letter-spacing: 0.5px; }}

#DropOverlay {{
    background-color: {t.accent_muted};
    border: 2px dashed {t.accent};
    border-radius: {t.radius_lg}px;
    color: {t.text_primary};
    font-size: {t.font_size_lg}px;
    font-weight: 600;
}}

#DiffTable QTableView::item[change="added"] {{ color: {t.success}; }}
QTableView[role="diff"] {{ gridline-color: {t.separator}; }}

#EmptyState {{ color: {t.text_muted}; font-size: {t.font_size_lg}px; }}
"""
